"""Zero-init vertical bottleneck residual columns hooked into decoder layers."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn

DEFAULT_LAYER_INDICES: Tuple[int, ...] = (14, 21, 27)  # Qwen3-0.6B (28 layers)
DEFAULT_RANK = 64


def resolve_layer_indices(
    num_layers: int, default: Sequence[int] = DEFAULT_LAYER_INDICES
) -> List[int]:
    """Scale/clamp the default layer set onto a model with ``num_layers`` layers."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    last = num_layers - 1
    scaled = {max(0, min(last, int(round(i * last / DEFAULT_LAYER_INDICES[-1])))) for i in default}
    return sorted(scaled)


def decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the transformer decoder ``ModuleList`` (Qwen2/Qwen3-style layouts)."""
    for path in ("model.layers", "transformer.h", "layers", "h"):
        mod: object = model
        for part in path.split("."):
            if not hasattr(mod, part):
                mod = None
                break
            mod = getattr(mod, part)
        if isinstance(mod, nn.ModuleList):
            return mod
    raise AttributeError("could not locate decoder layers on model")


class Bottleneck(nn.Module):
    """Col_{c,l}(h) = W_up(act(W_down(LN(h)))) with W_up zero-initialized."""

    def __init__(self, hidden_size: int, rank: int = DEFAULT_RANK):
        super().__init__()
        self.ln = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, rank, bias=False)
        self.up = nn.Linear(rank, hidden_size, bias=True)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)
        self.ln.requires_grad_(False)

    def forward(self, h: Tensor) -> Tensor:
        out_dtype = h.dtype
        h = h.to(self.up.weight.dtype)
        delta = self.up(torch.nn.functional.silu(self.down(self.ln(h))))
        return delta.to(out_dtype)


class ResidualColumn(nn.Module):
    """One vertical residual column (Col 1, Col 2, ...) with per-layer bottlenecks."""

    def __init__(
        self,
        col_id: int,
        layer_indices: Iterable[int],
        hidden_size: int,
        rank: int = DEFAULT_RANK,
        ancestors: Iterable[int] = (),
    ):
        super().__init__()
        self.col_id = int(col_id)
        self.layer_indices = sorted({int(i) for i in layer_indices})
        self.layers = nn.ModuleDict({str(i): Bottleneck(hidden_size, rank) for i in self.layer_indices})
        # Frozen ancestor columns this column may read laterally (one-way, no_grad).
        self.ancestors: Tuple[int, ...] = tuple(int(a) for a in ancestors)
        self.lateral_alphas = nn.ParameterDict(
            {
                f"{layer}_{anc}": nn.Parameter(torch.zeros(()))
                for layer in self.layer_indices
                for anc in self.ancestors
            }
        )
        self.frozen = False

    def lateral_alpha(self, layer_idx: int, ancestor_id: int) -> Tensor:
        return self.lateral_alphas[f"{int(layer_idx)}_{int(ancestor_id)}"]

    def lateral_alphas_dict(self) -> Dict[int, Dict[int, float]]:
        return {
            layer: {anc: float(self.lateral_alpha(layer, anc).detach()) for anc in self.ancestors}
            for layer in self.layer_indices
        }

    def forward(self, layer_idx: int, h: Tensor, ancestor_deltas=None) -> Tensor:
        key = str(layer_idx)
        if key not in self.layers:
            return h
        h_in = h
        if self.ancestors and ancestor_deltas is not None:
            if len(ancestor_deltas) != len(self.ancestors):
                raise ValueError(
                    f"col {self.col_id} needs {len(self.ancestors)} ancestor deltas, "
                    f"got {len(ancestor_deltas)}"
                )
            for anc, delta in zip(self.ancestors, ancestor_deltas):
                h_in = h_in + self.lateral_alpha(layer_idx, anc) * delta
        return h_in + self.layers[key](h_in)

    def freeze(self) -> None:
        """Stop all gradient updates for this column (weights stay applied)."""
        self.requires_grad_(False)
        self.frozen = True

    def trainable_parameters(self):
        if self.frozen:
            return []
        return [p for p in self.parameters() if p.requires_grad]


class ResidualColumnBank:
    """Owns parallel columns + their forward hooks; cleans up handles safely."""

    def __init__(
        self,
        model: nn.Module,
        hidden_size: Optional[int] = None,
        rank: int = DEFAULT_RANK,
        layer_indices: Optional[Sequence[int]] = None,
    ):
        self.model = model
        self.layers = decoder_layers(model)
        self.layer_indices = list(
            layer_indices if layer_indices is not None else resolve_layer_indices(len(self.layers))
        )
        if hidden_size is None:
            hidden_size = _infer_hidden_size(model)
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.columns: Dict[int, ResidualColumn] = {}
        self.handles: List[torch.utils.hooks.RemovableHandle] = []
        self.enabled = True
        # None = every registered column executes; a set = only those ids execute
        # as outputs, while the full registry stays readable for lateral reads.
        self.active_columns: Optional[set] = None

    def add_column(self, col_id: int, ancestors: Iterable[int] = ()) -> ResidualColumn:
        col_id = int(col_id)
        if col_id in self.columns:
            raise ValueError(f"column {col_id} already exists")
        ancestors = tuple(int(a) for a in ancestors)
        unknown = [a for a in ancestors if a not in self.columns]
        if unknown:
            raise ValueError(f"ancestors {unknown} are not registered columns")
        col = ResidualColumn(
            col_id, self.layer_indices, self.hidden_size, self.rank, ancestors=ancestors
        ).to(next(self.model.parameters()).device)
        self.columns[col_id] = col
        if not self.handles:
            self._register_hooks()
        return col

    def get_column(self, col_id: int) -> ResidualColumn:
        return self.columns[int(col_id)]

    def freeze_column(self, col_id: int) -> None:
        self.get_column(col_id).freeze()

    def _register_hooks(self) -> None:
        for idx in self.layer_indices:
            layer = self.layers[idx]
            handle = layer.register_forward_hook(self._make_hook(idx))
            self.handles.append(handle)

    def _make_hook(self, idx: int):
        def hook(module: nn.Module, inputs, output):
            if not self.enabled:
                return output
            is_tuple = isinstance(output, (tuple, list))
            h = output[0] if is_tuple else output
            if self.active_columns is None:
                active_ids = sorted(self.columns)
            else:
                active_ids = sorted(cid for cid in self.active_columns if cid in self.columns)
            for cid in active_ids:
                col = self.columns[cid]
                deltas = None
                if col.ancestors:
                    with torch.no_grad():
                        deltas = [self._ancestor_delta(a, idx, h) for a in col.ancestors]
                h = col(idx, h, ancestor_deltas=deltas)
            if is_tuple:
                return (h,) + tuple(output[1:])
            return h

        return hook

    def _ancestor_delta(self, ancestor_id: int, idx: int, h: Tensor) -> Tensor:
        """Frozen ancestor's residual delta at this layer (caller runs under no_grad)."""
        anc = self.columns[int(ancestor_id)]
        deltas = None
        if anc.ancestors:
            deltas = [self._ancestor_delta(a, idx, h) for a in anc.ancestors]
        return (anc(idx, h, ancestor_deltas=deltas) - h).detach()

    @contextmanager
    def disabled(self):
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    def close(self) -> None:
        """Remove every forward hook, tolerating already-removed handles."""
        while self.handles:
            handle = self.handles.pop()
            try:
                handle.remove()
            except Exception:
                pass

    def __enter__(self) -> "ResidualColumnBank":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _infer_hidden_size(model: nn.Module) -> int:
    cfg = getattr(model, "config", None)
    hidden = getattr(cfg, "hidden_size", None)
    if hidden is None:
        hidden = getattr(cfg, "n_embd", None)
    if hidden is None:
        raise AttributeError("cannot infer hidden_size from model.config")
    return int(hidden)
