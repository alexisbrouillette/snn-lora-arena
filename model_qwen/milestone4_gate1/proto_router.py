"""Prototype-key router over frozen Col 0 embedding space (EMA keys + surprise fallback)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
from torch import Tensor, nn


def _sha256(t: Tensor) -> str:
    flat = t.detach().to("cpu").contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def _as_cpu(v: Tensor) -> Tensor:
    """Detach to float32 host RAM so frozen keys never occupy VRAM or mix devices."""
    return torch.as_tensor(v).detach().float().cpu()


@dataclass
class RouteResult:
    column: int  # 0 = Col 0 fallback
    cosine: float
    surprise: float  # EMA surprise s_t
    novel: bool  # True when s_t > tau_novel


class ProtoKeyRouter(nn.Module):
    """m in [2,4] L2-normalized centroid keys K_c per column, EMA-updated while plastic."""

    def __init__(
        self,
        dim: int,
        m_keys: int = 2,
        tau_novel: float = 0.3,
        ema_beta: float = 0.5,
        key_ema: float = 0.1,
    ):
        super().__init__()
        if not 2 <= m_keys <= 4:
            raise ValueError(f"m_keys must be in [2, 4], got {m_keys}")
        self.dim = int(dim)
        self.m_keys = int(m_keys)
        self.tau_novel = float(tau_novel)
        self.ema_beta = float(ema_beta)
        self.key_ema = float(key_ema)
        self.keys: Dict[int, Tensor] = {}
        self.ema_surprise: Dict[int, float] = {}
        self.frozen: set[int] = set()

    # -- key lifecycle -----------------------------------------------------
    def init_col(self, col_id: int, turn_embeddings: Tensor) -> None:
        """Seed K_c from the first-m *diverse* turn embeddings (greedy farthest point)."""
        col_id = int(col_id)
        if col_id in self.frozen:
            raise RuntimeError(f"column {col_id} is frozen; keys cannot be re-initialized")
        embs = _as_cpu(turn_embeddings)
        if embs.dim() == 1:
            embs = embs.unsqueeze(0)
        if embs.shape[0] < self.m_keys:
            raise ValueError(f"need >= {self.m_keys} turn embeddings, got {embs.shape[0]}")
        picked = _diverse_indices(embs, self.m_keys)
        self.keys[col_id] = _l2_normalize(embs[picked])
        self.ema_surprise.setdefault(col_id, 0.0)

    def has_keys(self, col_id: int) -> bool:
        return int(col_id) in self.keys

    def freeze_col(self, col_id: int) -> None:
        col_id = int(col_id)
        if col_id not in self.keys:
            raise KeyError(f"column {col_id} has no keys to freeze")
        self.frozen.add(col_id)

    def col_key_hash(self, col_id: int) -> str:
        """SHA-256 over the frozen-ready key block of one column."""
        col_id = int(col_id)
        if col_id not in self.keys:
            raise KeyError(f"column {col_id} has no keys")
        return _sha256(self.keys[col_id])

    def rank_ancestors(self, turn_embeddings: Tensor, top_k: int = 2) -> tuple:
        """Frozen columns ranked by mean max-cosine to the given embeddings (desc)."""
        embs = _as_cpu(turn_embeddings)
        if embs.dim() == 1:
            embs = embs.unsqueeze(0)
        if embs.shape[0] == 0:
            return ()
        # Per-row normalize (not _l2_normalize: on 2D it scales by one Frobenius norm).
        embs = torch.nn.functional.normalize(embs, dim=-1)
        scored = []
        for col_id in sorted(self.frozen):
            if col_id not in self.keys:
                continue
            keys = torch.nn.functional.normalize(self.keys[col_id], dim=-1)
            cos = torch.max(keys @ embs.T, dim=0).values
            scored.append((float(cos.mean()), col_id))
        scored.sort(key=lambda s: (-s[0], s[1]))
        return tuple(cid for _score, cid in scored[:top_k])

    # -- online update -----------------------------------------------------
    def observe(self, col_id: int, turn_embedding: Tensor) -> float:
        """EMA-update K_c and the surprise trace while the column is plastic."""
        col_id = int(col_id)
        if col_id not in self.keys:
            raise KeyError(f"column {col_id} has no keys")
        emb = _l2_normalize(_as_cpu(turn_embedding).reshape(-1))
        cos = self.keys[col_id] @ emb
        best = int(torch.argmax(cos))
        s_inst = float(1.0 - cos[best])
        s_t = self.ema_beta * self.ema_surprise[col_id] + (1.0 - self.ema_beta) * s_inst
        self.ema_surprise[col_id] = s_t
        if col_id not in self.frozen:
            key = self.keys[col_id]
            updated = key.clone()
            updated[best] = _l2_normalize(
                (1.0 - self.key_ema) * key[best] + self.key_ema * emb
            )
            self.keys[col_id] = updated
        return s_t

    # -- turn-0 retrieval --------------------------------------------------
    def route(self, turn_embedding: Tensor) -> RouteResult:
        """Top-1 cosine lookup; EMA surprise s_t > tau_novel falls back to Col 0."""
        if not self.keys:
            return RouteResult(column=0, cosine=0.0, surprise=0.0, novel=False)
        emb = _l2_normalize(_as_cpu(turn_embedding).reshape(-1))
        best_col, best_cos = 0, -1.0
        for col_id in sorted(self.keys):
            cos = float(torch.max(self.keys[col_id] @ emb))
            if cos > best_cos:
                best_col, best_cos = col_id, cos
        s_inst = 1.0 - best_cos
        s_t = self.ema_beta * self.ema_surprise.get(best_col, 0.0) + (1.0 - self.ema_beta) * s_inst
        self.ema_surprise[best_col] = s_t
        novel = s_t > self.tau_novel
        return RouteResult(
            column=0 if novel else best_col,
            cosine=best_cos,
            surprise=s_t,
            novel=novel,
        )


def _l2_normalize(v: Tensor) -> Tensor:
    return v / v.norm(p=2).clamp_min(1e-12)


def _diverse_indices(embs: Tensor, m: int) -> List[int]:
    """Greedy farthest-point selection of m diverse rows."""
    mean = embs.mean(dim=0)
    first = int(torch.argmax(torch.norm(embs - mean, dim=1)))
    picked = [first]
    while len(picked) < m:
        d = torch.cdist(embs, embs[picked]).min(dim=1).values
        d[picked] = -1.0
        picked.append(int(torch.argmax(d)))
    return picked
