"""Stage 2 column pilot: zero-init gated side-network column on pack_frame.

Architecture (from milestone4_gate1/residual_col.py Bottleneck design):
  * Frozen base weights (requires_grad_(False)); per-tensor base SHA checked.
  * One GatedSideColumn = per-layer Bottleneck(hidden, rank=64) at resolved
    layer indices (14,21,27 for Qwen3-1.7B), up projection zero-init, plus a
    scalar learnable gate (init 1.0 so initial delta == 0 == base).
  * Position mask: the column delta is applied to hidden positions p >= L0,
    where L0 is the index of the first answer token (the OUT:/ERR: decision
    token).  Logits at positions 0..L0-1 (prompt + decision token) therefore
    stay bit-identical to base; tokens strictly after the decision token get
    the column delta.  At generation time the mask turns on after the first
    generated (decision) token via the colct past-length.

Training/eval reuse (same data as Stage 1A):
  train rows   phase_b2_repair_step1._build_train_variants -> train_b
               (20 OUT + 10 library_error + 10 malformed_call)
  val rows     phase_b1r5_probes.jsonl pack_frame (own-topic held-out)
  replay       phase_b2_sleep.ensure_pool + select_replay(40, seed 1000),
               cached base logits prefix "phase_b2"
  loss         CE(new, EOS-free span == eval NLL span)
               + ce_replay_w=2 * CE(replay) + kl_w=2 * KL(col || base, replay)
  dev eval     phase_b2_soak_fresh_{probes,retention}.jsonl pack_frame,
               split OUT / library_error / malformed_call via _split_metrics
  noise floor  3 random-init gated columns (same arch, random up+down, gate=1)
  OFF=null     trained column with gate=0 must give 0 prediction flips vs base
Outputs: runs/b2fix_stage2_*, adapters/b2fix_stage2_pack_frame.pt.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

HERE = Path(__file__).resolve().parent
MILESTONE4 = HERE.parent / "milestone4_gate1"
for _p in (str(HERE), str(MILESTONE4)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from residual_col import Bottleneck, decoder_layers, resolve_layer_indices  # noqa: E402
from phase_b1r3 import compute_kl_loss  # noqa: E402
from phase_b1r4 import ADAPTERS_DIR, DEFAULT_MODEL, RUNS  # noqa: E402
from phase_b1r5 import base_safetensors_sha256, read_jsonl  # noqa: E402
from phase_b_sleep import (  # noqa: E402
    _wrap_chat,
    append_jsonl,
    build_predict_prompt,
    collate_sleep_batch,
)
from sponge_idle_loop import parse_prediction, real_generate_batch  # noqa: E402
from phase_b2_repair_step1 import _build_train_variants, _dev_sets, _split_metrics  # noqa: E402
from phase_b2_sleep import ensure_pool, precompute_base_logits, select_replay  # noqa: E402
from b2fix_stage1a import (  # noqa: E402
    _gain_block,
    ce_sum_and_count,
    encode_answer_only,
)

PREFIX = "b2fix_stage2"
COLUMN_PATH = ADAPTERS_DIR / "b2fix_stage2_pack_frame.pt"
RANK = 64
LR = 1e-3
CE_REPLAY_W = 2.0
KL_W = 2.0
EPOCHS = 4
PATIENCE = 2
SEED = 42
N_STEPS = 8
EOS_FREE = True


# ---------------------------------------------------------------------------
# Safety helpers
# ---------------------------------------------------------------------------

def _mem_disk_check() -> None:
    out = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout
    line = next((l for l in out.splitlines() if l.lower().startswith("mem:")), "")
    avail = int(line.split()[6]) if line else 0
    free_disk = shutil.disk_usage(HERE).free
    print(f"MEM free -m available={avail}MiB disk_free={free_disk / 1e9:.1f}GB", flush=True)
    if (HERE.parents[1] / "LOWMEM").exists() or (HERE.parent / "LOWMEM").exists():
        raise SystemExit("LOWMEM marker present: abort")
    if avail < 3000:
        raise SystemExit(f"Not enough RAM: {avail}MiB available (<3000)")
    if free_disk < 20 * 1024 ** 3:
        raise SystemExit(f"Not enough disk: {free_disk / 1e9:.1f}GB free (<20GB)")


def _free_tensor() -> None:
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _complete(path: Path, n: int) -> bool:
    return path.exists() and len(read_jsonl(path)) == n


# ---------------------------------------------------------------------------
# Gated position-masked side column (reuses milestone4 Bottleneck)
# ---------------------------------------------------------------------------

def compute_position_mask(prompt_lens, seq_len: int, past_len: int = 0, device=None):
    """mask[b, t] = (past_len + t) >= prompt_lens[b]; bool mask (B, T)."""
    import torch

    if not torch.is_tensor(prompt_lens):
        prompt_lens = torch.tensor(prompt_lens, dtype=torch.long)
    if prompt_lens.dim() == 0:
        prompt_lens = prompt_lens.reshape(1)
    positions = torch.arange(seq_len, device=prompt_lens.device) + int(past_len)
    mask = positions.unsqueeze(0) >= prompt_lens.unsqueeze(1)
    if device is not None:
        mask = mask.to(device)
    return mask


class GatedSideColumn:
    """Zero-init gated vertical column: delta = gate * sum(Bottleneck_l(h))."""

    def __init__(self, hidden_size: int, rank: int = RANK, layer_indices=None):
        import torch
        from torch import nn

        if layer_indices is None:
            layer_indices = [14, 21, 27]
        self.hidden_size = int(hidden_size)
        self.rank = int(rank)
        self.layer_indices = sorted({int(i) for i in layer_indices})
        self._module = _GatedColumnModule(self.hidden_size, self.rank, self.layer_indices)

    @property
    def module(self):
        return self._module

    @property
    def gate(self):
        return self._module.gate

    def to(self, device):
        self._module.to(device)
        return self

    def train(self, mode: bool = True):
        self._module.train(mode)
        return self

    def eval(self):
        self._module.eval()
        return self

    def parameters(self):
        return self._module.parameters()

    def trainable_parameters(self):
        return [p for p in self._module.parameters() if p.requires_grad]

    def state_dict(self):
        return self._module.state_dict()

    def load_state_dict(self, state):
        self._module.load_state_dict(state)

    def config(self) -> dict:
        return {
            "architecture": "milestone4_bottleneck_zero_init_gated_position_mask",
            "model_id": DEFAULT_MODEL,
            "hidden_size": self.hidden_size,
            "rank": self.rank,
            "layer_indices": list(self.layer_indices),
        }


class _GatedColumnModule:
    """Builds the nn.Module holding gate + per-layer Bottleneck modules."""

    def __new__(cls, hidden_size, rank, layer_indices):
        import torch
        from torch import nn

        class _M(nn.Module):
            def __init__(self):
                super().__init__()
                self.gate = nn.Parameter(torch.ones(()))
                self.bottlenecks = nn.ModuleDict(
                    {str(i): Bottleneck(hidden_size, rank) for i in layer_indices}
                )

            def delta(self, layer_idx: int, h, mask):
                key = str(int(layer_idx))
                if key not in self.bottlenecks:
                    return None
                out = self.bottlenecks[key](h)
                gate = self.gate.to(out.dtype)
                m = mask.to(out.dtype)
                if m.dim() == 2:
                    m = m.unsqueeze(-1)
                return out * gate * m

        return _M()


class ColumnBridge:
    """Hooks the gated column into decoder layer outputs with a position mask."""

    def __init__(self, model, column: GatedSideColumn):
        self.model = model
        self.column = column
        self.layers = decoder_layers(model)
        for idx in column.layer_indices:
            if idx < 0 or idx >= len(self.layers):
                raise ValueError(f"layer index {idx} out of range for {len(self.layers)} layers")
        self.enabled = True
        self._explicit_lens = None
        self._gen_l0 = None
        self._gen_past = 0
        self._gen_lens = None
        self._gen_pos = None
        self._model_handle = model.register_forward_pre_hook(self._pre_hook, with_kwargs=True)
        self._layer_handles = []
        for idx in column.layer_indices:
            self._layer_handles.append(
                self.layers[idx].register_forward_hook(self._make_layer_hook(idx))
            )

    def _pre_hook(self, module, args, kwargs):
        if self._explicit_lens is not None:
            return
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args and getattr(args[0], "dim", lambda: 0)() == 2:
            input_ids = args[0]
        if input_ids is None:
            return
        pos = kwargs.get("position_ids")
        cache = kwargs.get("cache")
        if cache is None:
            cache = kwargs.get("past_key_values")
        past = None
        if cache is not None:
            try:
                past = int(cache.get_seq_length())
            except Exception:
                past = None
        if past is None:
            attn = kwargs.get("attention_mask")
            if attn is not None and attn.dim() == 2 and attn.shape[-1] >= input_ids.shape[-1]:
                past = int(attn.shape[-1] - input_ids.shape[-1])
            else:
                cp = kwargs.get("cache_position")
                if cp is not None and getattr(cp, "numel", lambda: 0)() > 0:
                    try:
                        past = int(cp[0].item())
                    except Exception:
                        past = 0
                else:
                    past = 0
        self._gen_past = int(past)
        if self._gen_past == 0:
            if pos is not None and getattr(pos, "dim", lambda: 0)() == 2:
                self._gen_lens = (pos.max(dim=1).values + 1).detach().clone()
                self._gen_l0 = None
            else:
                self._gen_lens = None
                self._gen_l0 = int(input_ids.shape[-1])
        self._gen_pos = pos.detach().clone() if pos is not None else None

    def _make_layer_hook(self, idx: int):
        def hook(module, inputs, output):
            import torch

            if not self.enabled:
                return output
            is_tuple = isinstance(output, (tuple, list))
            h = output[0] if is_tuple else output
            if not hasattr(h, "dim") or h.dim() != 3:
                return output
            b, t = int(h.shape[0]), int(h.shape[1])
            if self._explicit_lens is not None:
                pl = self._explicit_lens
                if not hasattr(pl, "device"):
                    pl = torch.tensor(pl, dtype=torch.long)
                if pl.dim() == 0:
                    pl = pl.reshape(1).expand(b)
                elif pl.numel() == 1 and b > 1:
                    pl = pl.expand(b)
                pl = pl.to(h.device)
                mask = compute_position_mask(pl, t, 0, device=h.device)
            else:
                pos = getattr(self, "_gen_pos", None)
                lens = getattr(self, "_gen_lens", None)
                if pos is not None and lens is not None:
                    p = pos.to(h.device)
                    if p.dim() != 2:
                        p = p.reshape(b, t)
                    if p.shape[0] == 1 and b > 1:
                        p = p.expand(b, -1)
                    ln = lens.to(h.device)
                    if ln.numel() == 1 and b > 1:
                        ln = ln.expand(b)
                    if p.shape[1] == t:
                        mask = p >= ln.unsqueeze(1)
                    else:
                        positions = torch.arange(t, device=h.device) + self._gen_past
                        mask = positions.unsqueeze(0) >= ln.unsqueeze(1)
                else:
                    if self._gen_l0 is None:
                        return output
                    mask = compute_position_mask([self._gen_l0] * b, t, self._gen_past,
                                                 device=h.device)
            if not bool(mask.any()):
                return output
            delta = self.column.module.delta(idx, h, mask)
            if delta is None:
                return output
            h_new = h + delta
            if is_tuple:
                return (h_new,) + tuple(output[1:])
            return h_new

        return hook

    @contextmanager
    def prompt_lengths(self, lens):
        prev = self._explicit_lens
        import torch

        if torch.is_tensor(lens):
            self._explicit_lens = lens.detach().to("cpu").long()
        elif isinstance(lens, (list, tuple)):
            self._explicit_lens = torch.tensor(list(lens), dtype=torch.long)
        else:
            self._explicit_lens = torch.tensor([int(lens)], dtype=torch.long)
        try:
            yield
        finally:
            self._explicit_lens = prev

    @contextmanager
    def disabled(self):
        prev = self.enabled
        self.enabled = False
        try:
            yield
        finally:
            self.enabled = prev

    def close(self) -> None:
        try:
            self._model_handle.remove()
        except Exception:
            pass
        while self._layer_handles:
            h = self._layer_handles.pop()
            try:
                h.remove()
            except Exception:
                pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def build_column_for_model(model, rank: int = RANK, layer_indices=None, device=None):
    cfg = getattr(model, "config", None)
    hidden = int(getattr(cfg, "hidden_size", None))
    n_layers = len(decoder_layers(model))
    if layer_indices is None:
        layer_indices = resolve_layer_indices(n_layers)
    else:
        layer_indices = [int(i) for i in layer_indices if int(i) < n_layers]
    col = GatedSideColumn(hidden, rank=rank, layer_indices=layer_indices)
    if device is not None:
        col.to(device)
    return col


def randomize_column(col: GatedSideColumn, seed: int, std: float = 0.02) -> None:
    """Random-init baseline: nonzero random bottleneck up proj + gate=1."""
    import torch
    from torch import nn

    device = col.gate.device
    gen = torch.Generator(device=device).manual_seed(int(seed))
    with torch.no_grad():
        for b in col.module.bottlenecks.values():
            b.down.weight.normal_(0.0, std, generator=gen)
            b.up.weight.normal_(0.0, std, generator=gen)
            b.up.bias.normal_(0.0, std, generator=gen)
        col.gate.fill_(1.0)


def save_column(path: Path, col: GatedSideColumn, extra: dict | None = None) -> None:
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"state_dict": col.state_dict(), "config": col.config()}
    if extra:
        payload["meta"] = extra
    torch.save(payload, path)


def load_column_state(path: Path, col: GatedSideColumn) -> dict:
    import torch

    ck = torch.load(str(path), map_location="cpu", weights_only=True)
    col.load_state_dict(ck["state_dict"])
    return ck.get("config", {})


# ---------------------------------------------------------------------------
# Gated evaluation (greedy + EOS-free NLL, same protocol as stage 1A)
# ---------------------------------------------------------------------------

def _gated_nll(model, tok, device, bridge, context: str, target: str) -> float:
    """Per-token NLL over target with column active only after decision token."""
    import torch

    full_text = context + target
    start_idx = None
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
    except Exception:
        enc = tok(full_text, add_special_tokens=False)
        offsets = None
    ids = enc["input_ids"]
    if offsets:
        cands = [j for j, (a, _b) in enumerate(offsets) if a >= len(context)]
        if cands:
            start_idx = cands[0]
    if start_idx is None:
        target_ids = tok(target, add_special_tokens=False)["input_ids"]
        if not target_ids or not ids or len(target_ids) > len(ids):
            return 0.0
        start_idx = len(ids) - len(target_ids)
    if start_idx <= 0 or start_idx >= len(ids):
        return 0.0
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    cm = (bridge.prompt_lengths([int(start_idx)]) if bridge is not None else nullcontext())
    with cm:
        with torch.no_grad():
            logits = model(input_ids=input_ids).logits[0]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
    token_lp = log_probs[torch.arange(len(targets), device=device), targets]
    sel_lp = token_lp[start_idx - 1:]
    if sel_lp.numel() == 0:
        return 0.0
    return float(-sel_lp.mean().item())


def eval_predict_set_gated(model, tok, device, bridge, rows, out_jsonl: Path,
                           label: str, batch_size: int = 8,
                           max_new_tokens: int = 48, resume: bool = False):
    """Greedy prediction + gated NLL, flushed per item with resume (same as r5)."""
    out_jsonl = Path(out_jsonl)
    existing = read_jsonl(out_jsonl) if (resume and out_jsonl.exists()) else []
    done_n = len(existing)
    if not resume and out_jsonl.exists():
        out_jsonl.unlink()
        existing = []
        done_n = 0
    results = list(existing)
    total = len(rows)
    if model is not None and hasattr(model, "eval"):
        model.eval()
    if bridge is not None:
        bridge.column.eval()
    for start in range(done_n, total, batch_size):
        chunk = rows[start:start + batch_size]
        prompts = [build_predict_prompt(r["code"]) for r in chunk]
        raws = real_generate_batch(
            model, tok, device, prompts, max_new_tokens=max_new_tokens, temperature=0.0,
            stop_after_first_prediction=False,
        )
        for offset, (r, raw) in enumerate(zip(chunk, raws)):
            idx = start + offset
            pred = parse_prediction(raw)
            actual = r["canonical_output"]
            ctx = _wrap_chat(tok, prompts[offset])
            nll = float(_gated_nll(model, tok, device, bridge, ctx, actual))
            rec = {
                "idx": idx,
                "topic": r["topic"],
                "code": r["code"],
                "actual": actual,
                "predicted": pred,
                "raw_tail": (raw or "")[:200],
                "exact_match": bool(pred == actual),
                "nll": round(nll, 6),
            }
            if "function" in r:
                rec["function"] = r["function"]
            if "source" in r:
                rec["source"] = r["source"]
            if "split" in r:
                rec["split"] = r["split"]
            if "parent_code" in r:
                rec["parent_code"] = r["parent_code"]
            append_jsonl(out_jsonl, rec)
            results.append(rec)
        n_ok = sum(1 for x in results if x["exact_match"])
        print(f"  STEP SUBSTEP {label} {len(results)}/{total} exact={n_ok}/{len(results)} "
              f"({100.0 * n_ok / max(1, len(results)):.1f}%)", flush=True)
    return results


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def masked_ce(logits, labels):
    import torch.nn.functional as F

    return F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
    )


def evaluate_val_nll_column(model, bridge, val_enc, pad_id: int, device: str,
                            batch_size: int = 4) -> float:
    import torch

    was_training = model.training
    model.eval()
    bridge.column.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_enc), batch_size):
            chunk = val_enc[i:i + batch_size]
            batch = {k: v.to(device) for k, v in collate_sleep_batch(chunk, pad_id).items()}
            lens = [int(x["prompt_len"]) for x in chunk]
            with bridge.prompt_lengths(lens):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               use_cache=False).logits
            s, n = ce_sum_and_count(logits, batch["labels"])
            total_loss += s
            total_tokens += n
    if was_training:
        model.train()
        bridge.column.train()
    return total_loss / max(1, total_tokens)


def train_stage2_column(train_rows, val_rows, replay_rows, replay_logit_paths,
                        column_path: Path, log_jsonl: Path, summary_json: Path,
                        *, unit: str, device: str) -> dict:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(SEED)
    torch.manual_seed(SEED)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()
    assert len(replay_logit_paths) == len(replay_rows)
    column_path.parent.mkdir(parents=True, exist_ok=True)
    if log_jsonl.exists():
        log_jsonl.unlink()
    micro_batch, grad_accum = 2, 4
    dtype = (torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported())
             else (torch.float16 if use_cuda else torch.float32))
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.requires_grad_(False)
    model = model.to(device)
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    torch.manual_seed(SEED)
    column = build_column_for_model(model, rank=RANK, device=device)
    bridge = ColumnBridge(model, column)
    trainable = column.trainable_parameters()
    save_column(column_path, column, extra={"epoch": 0, "unit": unit})

    train_enc = [encode_answer_only(tok, r["code"], r["canonical_output"], 512) for r in train_rows]
    val_enc = [encode_answer_only(tok, r["code"], r["canonical_output"], 512) for r in val_rows]
    replay_enc = [encode_answer_only(tok, r["code"], r["canonical_output"], 512) for r in replay_rows]
    steps_per_epoch = max(1, math.ceil(len(train_enc) / (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(total_steps * 0.10)))
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cache: dict = {}

    def get_base(ridx):
        if ridx not in cache:
            cache[ridx] = torch.load(replay_logit_paths[ridx], map_location="cpu",
                                     weights_only=True).float()
        return cache[ridx]

    base_val_nll = evaluate_val_nll_column(model, bridge, val_enc, pad_id, device)
    best_val_nll, best_epoch, no_improve = base_val_nll, 0, 0
    val_by_epoch = [round(base_val_nll, 6)]
    stopped_early = hard_cap_hit = False
    global_step = epoch = 0
    append_jsonl(log_jsonl, {"event": "val", "epoch": 0, "step": 0,
                             "val_nll": round(base_val_nll, 6),
                             "base_val_nll": round(base_val_nll, 6),
                             "gate": float(column.gate.detach().cpu()),
                             "elapsed_s": round(time.time() - t0, 2)})
    print(f"STEP {unit} epoch0 held-out NLL={base_val_nll:.4f}", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        column.train()
        order = list(range(len(train_enc)))
        random.Random(SEED + epoch * 17).shuffle(order)
        rep_order = list(range(len(replay_enc)))
        random.Random(SEED + epoch * 31 + 7).shuffle(rep_order)
        optimizer.zero_grad(set_to_none=True)
        accum = [0.0, 0.0, 0.0, 0.0, 0]
        n_batches = math.ceil(len(order) / micro_batch)
        rep_per_step = max(micro_batch, math.ceil(len(rep_order) / max(1, n_batches)))
        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch:(b_idx + 1) * micro_batch]
            chunk = [train_enc[j] for j in idxs]
            batch = {k: v.to(device) for k, v in collate_sleep_batch(chunk, pad_id).items()}
            lens = [int(x["prompt_len"]) for x in chunk]
            with bridge.prompt_lengths(lens):
                logits_new = model(input_ids=batch["input_ids"],
                                   attention_mask=batch["attention_mask"],
                                   use_cache=False).logits
            ce_new = masked_ce(logits_new, batch["labels"])

            step_ridxs = [rep_order[(b_idx * rep_per_step + j) % len(rep_order)]
                          for j in range(rep_per_step)]
            rep_chunks = [step_ridxs[s:s + micro_batch] for s in range(0, len(step_ridxs), micro_batch)]
            ce_rep_parts, kl_parts = [], []
            for ridxs in rep_chunks:
                rchunk = [replay_enc[j] for j in ridxs]
                rep_batch = {k: v.to(device) for k, v in collate_sleep_batch(rchunk, pad_id).items()}
                rlens = [int(x["prompt_len"]) for x in rchunk]
                with bridge.prompt_lengths(rlens):
                    rep_logits = model(input_ids=rep_batch["input_ids"],
                                       attention_mask=rep_batch["attention_mask"],
                                       use_cache=False).logits
                rlabels = rep_batch["labels"]
                ce_rep_parts.append(masked_ce(rep_logits, rlabels))
                a_parts, b_parts = [], []
                for bi, ridx in enumerate(ridxs):
                    active = (rlabels[bi] != -100).nonzero(as_tuple=False).flatten()
                    if active.numel() == 0:
                        continue
                    bt = get_base(ridx)
                    n = int(active.numel())
                    assert bt.shape[0] in (n, n + 1), (unit, ridx, bt.shape[0], n)
                    bt = bt[:n]
                    a_parts.append(rep_logits[bi].index_select(0, active - 1).float())
                    b_parts.append(bt)
                if a_parts:
                    kl_parts.append(compute_kl_loss(torch.cat(a_parts).to(device),
                                                    torch.cat(b_parts).to(device)))
            ce_rep = torch.stack(ce_rep_parts).mean()
            kl = torch.stack(kl_parts).mean() if kl_parts else ce_new.new_zeros(())

            loss = ce_new + CE_REPLAY_W * ce_rep + KL_W * kl
            accum[0] += float(loss.item())
            accum[1] += float(ce_new.item())
            accum[2] += float(ce_rep.item())
            accum[3] += float(kl.item())
            accum[4] += 1
            window_start = (b_idx // grad_accum) * grad_accum
            window_len = min(grad_accum, n_batches - window_start)
            (loss / window_len).backward()
            if accum[4] == window_len:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                append_jsonl(log_jsonl,
                             {"event": "train", "epoch": epoch, "step": global_step,
                              "train_loss": round(accum[0] / max(1, accum[4]), 6),
                              "ce_new": round(accum[1] / max(1, accum[4]), 6),
                              "ce_replay": round(accum[2] / max(1, accum[4]), 6),
                              "kl": round(accum[3] / max(1, accum[4]), 6),
                              "gate": float(column.gate.detach().cpu()),
                              "ce_replay_w": CE_REPLAY_W, "kl_w": KL_W,
                              "lr": float(scheduler.get_last_lr()[0]),
                              "grad_norm": round(grad_norm, 4),
                              "elapsed_s": round(time.time() - t0, 2)})
                if global_step % 5 == 0 or b_idx == n_batches - 1:
                    print(f"STEP {unit} epoch={epoch}/{EPOCHS} step={global_step}/{total_steps} "
                          f"loss={accum[0]/max(1,accum[4]):.4f} ce_new={accum[1]/max(1,accum[4]):.4f} "
                          f"ce_rep={accum[2]/max(1,accum[4]):.4f} kl={accum[3]/max(1,accum[4]):.4f} "
                          f"gate={float(column.gate.detach().cpu()):.4f}", flush=True)
                accum = [0.0, 0.0, 0.0, 0.0, 0]

        val_nll = evaluate_val_nll_column(model, bridge, val_enc, pad_id, device)
        val_by_epoch.append(round(val_nll, 6))
        improved = val_nll < (best_val_nll - 1e-4)
        if improved:
            best_val_nll, best_epoch, no_improve = val_nll, epoch, 0
            save_column(column_path, column, extra={"epoch": epoch, "unit": unit,
                                                    "val_nll": round(val_nll, 6)})
        else:
            no_improve += 1
        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
        append_jsonl(log_jsonl,
                     {"event": "val", "epoch": epoch, "step": global_step,
                      "val_nll": round(val_nll, 6), "base_val_nll": round(base_val_nll, 6),
                      "best_val_nll": round(best_val_nll, 6), "improved": improved,
                      "gate": float(column.gate.detach().cpu()),
                      "peak_vram_mib": peak, "elapsed_s": round(time.time() - t0, 2)})
        print(f"STEP {unit} {epoch}/{EPOCHS} held-out NLL={val_nll:.4f} "
              f"epoch0={base_val_nll:.4f} best={best_val_nll:.4f}(ep{best_epoch}) "
              f"gate={float(column.gate.detach().cpu()):.4f} vram={peak}MiB", flush=True)
        if val_nll > base_val_nll:
            hard_cap_hit = stopped_early = True
            print(f"STEP {unit} HARD CAP epoch {epoch}: held-out NLL above epoch0; "
                  f"keeping best epoch {best_epoch}", flush=True)
            break
        if no_improve >= PATIENCE:
            stopped_early = True
            print(f"STEP {unit} EARLY STOP epoch {epoch} (best ep{best_epoch})", flush=True)
            break
        _free_tensor()

    peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
    summary = {
        "unit": unit, "model_id": DEFAULT_MODEL, "architecture": column.config(),
        "rank": RANK, "lr": LR, "gate_final": float(column.gate.detach().cpu()),
        "loss": "CE(new, EOS-free) + 2.0*CE(replay) + 2.0*KL(column||base, replay)",
        "eos_in_loss": False,
        "eval_span_match": "train/val span == answer tokens scored by eval NLL",
        "position_mask": "column delta applied only at hidden positions p >= first answer token index",
        "column_init": "Bottleneck up zero-init, gate init 1.0 (initial delta == base)",
        "ce_replay_w": CE_REPLAY_W, "kl_w": KL_W,
        "early_stop_metric": "own-topic held-out probe NLL, EOS-free (epoch0 == base)",
        "hard_cap": "stop epoch if held-out NLL > epoch0 NLL",
        "n_train_new": len(train_enc), "n_val_probes": len(val_enc),
        "n_replay": len(replay_enc), "epochs_max": EPOCHS, "epochs_ran": epoch,
        "best_epoch": best_epoch, "base_val_nll": round(base_val_nll, 6),
        "best_val_nll": round(best_val_nll, 6), "val_nll_by_epoch": val_by_epoch,
        "hard_cap_hit": hard_cap_hit, "stopped_early": stopped_early,
        "patience": PATIENCE, "seed": SEED, "peak_vram_mib": peak,
        "wall_s": round(time.time() - t0, 2), "column_path": str(column_path),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    bridge.close()
    del bridge, column, model
    _free_tensor()
    return summary


# ---------------------------------------------------------------------------
# CPU unit tests (--unit-test): tiny Qwen3, no GPU, no large weights
# ---------------------------------------------------------------------------

def run_unit_test() -> int:
    import torch
    from col0_loader import build_tiny, hashes_identical, sha256_state_dict

    sha_before = base_safetensors_sha256()

    # ---- tiny model + column ----
    torch.manual_seed(7)
    base_model = build_tiny().eval()
    base_model.requires_grad_(False)
    hidden = int(base_model.config.hidden_size)
    layer_indices = [1, len(decoder_layers(base_model)) - 1]
    column = GatedSideColumn(hidden, rank=8, layer_indices=layer_indices)
    randomize_column(column, seed=123, std=0.2)  # nonzero weights for mask tests
    base_hashes_before = sha256_state_dict(base_model)

    torch.manual_seed(11)
    sample_ids = torch.randint(1, 250, (3, 9), dtype=torch.long)
    sample_attn = torch.ones_like(sample_ids)
    with torch.no_grad():
        base_logits_seq = base_model(input_ids=sample_ids, attention_mask=sample_attn).logits.clone()

    bridge = ColumnBridge(base_model, column)

    # (1) gate closed == base (bit-identical logits)
    with torch.no_grad():
        column.gate.fill_(0.0)
        column.eval()
        with bridge.prompt_lengths([4, 5, 6]):
            closed_logits = base_model(input_ids=sample_ids,
                                       attention_mask=sample_attn).logits
    assert torch.equal(closed_logits, base_logits_seq), "gate closed != base (bit-identical)"
    max_diff = float((closed_logits - base_logits_seq).abs().max().item())
    assert max_diff == 0.0, f"gate closed max diff {max_diff}"
    print("PASS (1) gate closed (gate=0, nonzero col weights): logits bit-identical to base on 3x9 batch, max_diff=0.0")

    # (2) position mask on 5 hand-checked sequences
    seqs = [
        # (prompt_len L0 = index of first answer token, full ids)
        (3, [11, 12, 13, 180, 21, 22]),
        (1, [181, 30, 31, 32, 33]),
        (5, [5, 6, 7, 8, 9, 190, 40, 41, 42]),
        (2, [17, 18, 195, 50, 51, 52]),
        (4, [2, 3, 4, 5, 200, 60, 61]),
    ]
    with torch.no_grad():
        column.gate.fill_(1.0)
        for si, (l0, ids) in enumerate(seqs):
            t = torch.tensor([ids], dtype=torch.long)
            attn = torch.ones_like(t)
            base_l = base_model(input_ids=t, attention_mask=attn).logits.clone()
            # base without column contribution via fresh no-hook forward is cached above
            # (base_model now has hooks; use bridge.disabled for pure base reference)
            with bridge.disabled():
                ref_l = base_model(input_ids=t, attention_mask=attn).logits
            assert torch.equal(base_l, ref_l)
            with bridge.prompt_lengths([l0]):
                open_l = base_model(input_ids=t, attention_mask=attn).logits
            pre = slice(0, l0)           # logits for prompt + decision token predictions
            post = slice(l0, len(ids))   # hidden positions >= L0 -> tokens after decision
            assert torch.equal(open_l[:, pre], ref_l[:, pre]), (
                f"seq{si} L0={l0}: prompt/decision logits changed")
            diff_post = float((open_l[:, post] - ref_l[:, post]).abs().max().item())
            assert diff_post > 0.0, f"seq{si} L0={l0}: no column delta after decision token"
            print(f"PASS (2.{si + 1}) seq len={len(ids)} decision@idx={l0}: "
                  f"logits[0:{l0}] bit-identical, max|delta| logits[{l0}:]={diff_post:.5f}")

    # (3) generation path: first generated (decision) token == base bit-identical
    gen_prompt = torch.tensor([[7, 8, 9, 10]], dtype=torch.long)
    gen_attn = torch.ones_like(gen_prompt)
    captured = []

    def _cap(module, inputs, output):
        if hasattr(output, "logits") and output.logits is not None:
            captured.append(output.logits.detach().clone())
        return None

    handle = base_model.register_forward_hook(_cap)
    with torch.no_grad():
        try:
            with bridge.disabled():
                base_gen = base_model.generate(input_ids=gen_prompt, attention_mask=gen_attn,
                                               max_new_tokens=4, do_sample=False,
                                               pad_token_id=0, eos_token_id=None)
            base_step_logits = list(captured)
            captured.clear()
            column.gate.fill_(1.0)
            open_gen = base_model.generate(input_ids=gen_prompt, attention_mask=gen_attn,
                                           max_new_tokens=4, do_sample=False,
                                           pad_token_id=0, eos_token_id=None)
            open_step_logits = list(captured)
        finally:
            handle.remove()
    assert int(base_gen[0, 4]) == int(open_gen[0, 4]), (
        f"first generated token changed: {int(base_gen[0,4])} vs {int(open_gen[0,4])}")
    assert len(base_step_logits) >= 2 and len(open_step_logits) >= 2, "generate steps not captured"
    assert torch.equal(open_step_logits[0], base_step_logits[0]), "prefill logits changed"
    step1_diff = float((open_step_logits[1] - base_step_logits[1]).abs().max().item())
    assert step1_diff > 0.0, "post-decision generate logits did not change"
    # teacher-forced check on generated continuation: decision token prob unchanged, later changed
    gen_l0 = 4
    with torch.no_grad():
        with bridge.disabled():
            g_ref = base_model(input_ids=open_gen, attention_mask=torch.ones_like(open_gen)).logits
        with bridge.prompt_lengths([gen_l0]):
            g_open = base_model(input_ids=open_gen, attention_mask=torch.ones_like(open_gen)).logits
    assert torch.equal(g_open[:, :gen_l0], g_ref[:, :gen_l0])
    assert float((g_open[:, gen_l0:] - g_ref[:, gen_l0:]).abs().max().item()) > 0.0
    print(f"PASS (3) generation mask: first generated token {int(open_gen[0,4])} unchanged; "
          f"prefill logits bit-identical; decode-step max|delta|={step1_diff:.5f}")

    # (4) save/load round-trip
    tmp_path = RUNS / f"{PREFIX}_unit_col.pt"
    save_column(tmp_path, column)
    col2 = GatedSideColumn(hidden, rank=8, layer_indices=layer_indices)
    load_column_state(tmp_path, col2)
    bridge.close()
    tmp_path.unlink(missing_ok=True)
    for k, v in column.state_dict().items():
        assert torch.equal(v, col2.state_dict()[k]), f"round-trip mismatch {k}"
    print("PASS (4) save/load column state round-trip exact")

    # (5) frozen tiny base weights unchanged + base safetensors SHA unchanged
    base_hashes_after = sha256_state_dict(base_model)
    assert hashes_identical(base_hashes_before, base_hashes_after), "tiny base weights modified"
    sha_after = base_safetensors_sha256()
    assert sha_after == sha_before, "base safetensors SHA changed"
    print(f"PASS (5) base weights unchanged (tiny state hashes identical); "
          f"base_safetensors_sha256 unchanged ({len(sha_after)} shard(s))")

    print("UNIT TEST PASS (all)")
    return 0


# ---------------------------------------------------------------------------
# Main GPU pipeline
# ---------------------------------------------------------------------------

def _flips(off_rows, base_rows) -> int:
    by_idx = {int(r["idx"]): r["predicted"] for r in base_rows}
    assert len(by_idx) == len(off_rows), (len(by_idx), len(off_rows))
    return sum(1 for r in off_rows if r["predicted"] != by_idx[int(r["idx"])])


def main(device: str = "cuda") -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    _mem_disk_check()
    sha_before = base_safetensors_sha256()
    print(f"STEP 1/{N_STEPS} safety+data: base_sha256_files={len(sha_before)} "
          f"first={next(iter(sorted(sha_before.values())), '')[:16]}...", flush=True)
    dev_pr, dev_ret = _dev_sets()
    _, train_b = _build_train_variants(dev_pr, dev_ret)
    n_out = sum(1 for r in train_b if not str(r["canonical_output"]).startswith("ERR:"))
    n_lib = sum(1 for r in train_b if r.get("error_class") == "library_error")
    n_mal = sum(1 for r in train_b if r.get("error_class") == "malformed_call")
    assert (n_out, n_lib, n_mal) == (20, 10, 10), (n_out, n_lib, n_mal)
    assert n_mal <= 0.5 * (n_lib + n_mal), "malformed_call must be <=50% of ERR"
    val_rows = [r for r in read_jsonl(RUNS / "phase_b1r5_probes.jsonl")
                if r["topic"] == "pack_frame"]
    print(f"  STEP SUBSTEP data train OUT={n_out} library_error={n_lib} malformed_call={n_mal} "
          f"val={len(val_rows)} dev_pr={len(dev_pr)} dev_ret={len(dev_ret)}", flush=True)

    print(f"STEP 2/{N_STEPS} replay pool + cached base logits (prefix phase_b2)", flush=True)
    pool = ensure_pool(device, resume=True)
    man = precompute_base_logits(pool, prefix="phase_b2", device=device, out_dir=RUNS, resume=True)
    logit_paths = man["logit_paths"]
    rep_idx = select_replay(pool, "pack_frame", 40, random.Random(1000))
    rep_rows = [pool[i] for i in rep_idx]
    rep_logits = [logit_paths[i] for i in rep_idx]

    # ----- shared base model loader for eval (no column / with column) -----
    def load_base_tokenizer():
        tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        return tok

    def load_base_model():
        use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
        dtype = (torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported())
                 else (torch.float16 if use_cuda else torch.float32))
        m = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, torch_dtype=dtype)
        m.requires_grad_(False)
        m = m.to(device)
        m.eval()
        return m

    print(f"STEP 3/{N_STEPS} base eval on dev set", flush=True)
    base_pr_p = RUNS / f"{PREFIX}_base_pr.jsonl"
    base_ret_p = RUNS / f"{PREFIX}_base_ret.jsonl"
    if _complete(base_pr_p, len(dev_pr)) and _complete(base_ret_p, len(dev_ret)):
        base_pr, base_ret = read_jsonl(base_pr_p), read_jsonl(base_ret_p)
        print("  STEP SUBSTEP base eval cached", flush=True)
    else:
        bm = load_base_model()
        bt = load_base_tokenizer()
        base_pr = eval_predict_set_gated(bm, bt, device, None, dev_pr, base_pr_p,
                                         label="b2fix_s2_base_pr", batch_size=8, resume=True)
        base_ret = eval_predict_set_gated(bm, bt, device, None, dev_ret, base_ret_p,
                                          label="b2fix_s2_base_ret", batch_size=8, resume=True)
        del bm, bt
        _free_tensor()

    print(f"STEP 4/{N_STEPS} train pack_frame column ONCE (kl_w={KL_W})", flush=True)
    train_summary_p = RUNS / f"{PREFIX}_train_summary.json"
    if train_summary_p.exists() and COLUMN_PATH.exists():
        train_summary = json.loads(train_summary_p.read_text())
        print("  STEP SUBSTEP train already saved, skipping train", flush=True)
    else:
        _mem_disk_check()
        train_summary = train_stage2_column(
            train_b, val_rows, rep_rows, rep_logits, COLUMN_PATH,
            RUNS / f"{PREFIX}_train_log.jsonl", train_summary_p,
            unit=PREFIX, device=device)
    sha_after_train = base_safetensors_sha256()
    assert sha_after_train == sha_before, "base SHA changed during training"

    print(f"STEP 5/{N_STEPS} eval trained column on dev set", flush=True)
    pr_p = RUNS / f"{PREFIX}_pr.jsonl"
    ret_p = RUNS / f"{PREFIX}_ret.jsonl"
    model = load_base_model()
    tok = load_base_tokenizer()
    column = build_column_for_model(model, rank=RANK, device=device)
    load_column_state(COLUMN_PATH, column)
    bridge = ColumnBridge(model, column)
    trained_gate = float(column.gate.detach().cpu())
    if _complete(pr_p, len(dev_pr)) and _complete(ret_p, len(dev_ret)):
        ev_pr, ev_ret = read_jsonl(pr_p), read_jsonl(ret_p)
    else:
        ev_pr = eval_predict_set_gated(model, tok, device, bridge, dev_pr, pr_p,
                                       label="b2fix_s2_pr", batch_size=8, resume=True)
        ev_ret = eval_predict_set_gated(model, tok, device, bridge, dev_ret, ret_p,
                                        label="b2fix_s2_ret", batch_size=8, resume=True)
    trained_metrics = {
        "dev_probes": _split_metrics(dev_pr, ev_pr, base_pr),
        "dev_ret": _split_metrics(dev_ret, ev_ret, base_ret),
    }

    print(f"STEP 6/{N_STEPS} noise floor: 3 random-init gated columns on dev set", flush=True)
    trained_state = {k: v.detach().clone() for k, v in column.state_dict().items()}
    noise = {}
    for i in range(3):
        npr_p = RUNS / f"{PREFIX}_noise_rand{i}_pr.jsonl"
        nret_p = RUNS / f"{PREFIX}_noise_rand{i}_ret.jsonl"
        if _complete(npr_p, len(dev_pr)) and _complete(nret_p, len(dev_ret)):
            n_pr, n_ret = read_jsonl(npr_p), read_jsonl(nret_p)
            print(f"  STEP SUBSTEP noise rand{i} cached", flush=True)
        else:
            column.load_state_dict(trained_state)
            randomize_column(column, seed=1000 + i)
            n_pr = eval_predict_set_gated(model, tok, device, bridge, dev_pr, npr_p,
                                          label=f"b2fix_s2_noise{i}_pr", batch_size=8, resume=True)
            n_ret = eval_predict_set_gated(model, tok, device, bridge, dev_ret, nret_p,
                                           label=f"b2fix_s2_noise{i}_ret", batch_size=8, resume=True)
        noise[f"rand{i}"] = {
            "dev_probes": _split_metrics(dev_pr, n_pr, base_pr),
            "dev_ret": _split_metrics(dev_ret, n_ret, base_ret),
        }

    print(f"STEP 7/{N_STEPS} OFF=null check (trained column gate=0 vs base) + base SHA",
          flush=True)
    off_pr_p = RUNS / f"{PREFIX}_off_pr.jsonl"
    off_ret_p = RUNS / f"{PREFIX}_off_ret.jsonl"
    if _complete(off_pr_p, len(dev_pr)) and _complete(off_ret_p, len(dev_ret)):
        off_pr, off_ret = read_jsonl(off_pr_p), read_jsonl(off_ret_p)
    else:
        column.load_state_dict(trained_state)
        with torch.no_grad():
            column.gate.zero_()
        off_pr = eval_predict_set_gated(model, tok, device, bridge, dev_pr, off_pr_p,
                                        label="b2fix_s2_off_pr", batch_size=8, resume=True)
        off_ret = eval_predict_set_gated(model, tok, device, bridge, dev_ret, off_ret_p,
                                         label="b2fix_s2_off_ret", batch_size=8, resume=True)
    off_flips = _flips(off_pr, base_pr) + _flips(off_ret, base_ret)
    bridge.close()
    del bridge, column, model, tok
    _free_tensor()
    sha_after = base_safetensors_sha256()
    sha_ok = (sha_after == sha_before == sha_after_train)

    print(f"STEP 8/{N_STEPS} summary -> runs/{PREFIX}_summary.json", flush=True)
    noise_pr_blocks = [noise[f"rand{i}"]["dev_probes"] for i in range(3)]
    noise_ret_blocks = [noise[f"rand{i}"]["dev_ret"] for i in range(3)]
    gain_pr = _gain_block(trained_metrics["dev_probes"], noise_pr_blocks)
    gain_ret = _gain_block(trained_metrics["dev_ret"], noise_ret_blocks)
    summary = {
        "prefix": PREFIX,
        "config": {
            "topic": "pack_frame",
            "data": "b_mix (20 OUT + 10 library_error + 10 malformed_call)",
            "architecture": "zero-init gated side-network column (milestone4 Bottleneck), "
                            "position mask active only after OUT:/ERR: decision token",
            "rank": RANK, "layer_indices": train_summary.get("architecture", {}).get("layer_indices"),
            "gate_init": 1.0, "gate_final": trained_gate,
            "lr": LR, "kl_w": KL_W, "ce_replay_w": CE_REPLAY_W,
            "epochs_max": EPOCHS, "patience": PATIENCE, "seed": SEED,
            "eos_in_loss": False,
            "position_mask": "hidden positions p >= index of first answer token; "
                             "logits at positions 0..L0-1 (prompt + decision token) are base",
            "noise_baseline": "3 random-init gated columns (same arch, random up/down, gate=1), "
                              "seeds 1000/1001/1002, NLL-free exact measured on dev",
        },
        "train_counts": {"OUT": n_out, "library_error": n_lib, "malformed_call": n_mal},
        "train_summary": train_summary,
        "dev_probes": gain_pr,
        "dev_retention": gain_ret,
        "noise_floor": noise,
        "off_check": {
            "total_flips_vs_base": off_flips,
            "pass_equal_base": off_flips == 0,
            "method": "trained column with gate=0, same gated eval on dev probes+retention "
                      "vs fresh base rows",
        },
        "base_sha256_before": sha_before,
        "base_sha256_after_train": sha_after_train,
        "base_sha256_after": sha_after,
        "sha_ok": sha_ok,
        "gate_dev": {
            "dev_probes_gain_pp_vs_noise_ALL": gain_pr["ALL"]["gain_pp_trained_minus_noise"],
            "malformed_call_err_to_out_on_dev_retention":
                trained_metrics["dev_ret"]["malformed_call"]["err_to_out"],
            "off_pass": off_flips == 0,
            "sha_ok": sha_ok,
            "note": "retention ERR rows carry no error_class; _split_metrics buckets "
                    "them as malformed_call (Step-1 convention)",
        },
        "column_path": str(COLUMN_PATH),
        "files": [
            f"runs/{PREFIX}_base_pr.jsonl", f"runs/{PREFIX}_base_ret.jsonl",
            f"runs/{PREFIX}_train_log.jsonl", f"runs/{PREFIX}_train_summary.json",
            f"runs/{PREFIX}_pr.jsonl", f"runs/{PREFIX}_ret.jsonl",
            f"runs/{PREFIX}_noise_rand{{0,1,2}}_{{pr,ret}}.jsonl",
            f"runs/{PREFIX}_off_{{pr,ret}}.jsonl", f"runs/{PREFIX}_summary.json",
            "adapters/b2fix_stage2_pack_frame.pt",
        ],
    }
    (RUNS / f"{PREFIX}_summary.json").write_text(json.dumps(summary, indent=2) + "\n",
                                                 encoding="utf-8")
    assert sha_ok, "base SHA changed during run"
    print(json.dumps({"dev_probes_ALL": summary["dev_probes"]["ALL"],
                      "dev_retention_malformed_call": summary["dev_retention"]["malformed_call"],
                      "off_pass": off_flips == 0, "sha_ok": sha_ok}, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 2 gated column pilot (pack_frame)")
    ap.add_argument("--unit-test", action="store_true",
                    help="CPU-only tiny-model gate/mask/SHA unit tests, then exit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.unit_test:
        raise SystemExit(run_unit_test())
    main(device=args.device)
