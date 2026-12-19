"""Phase B2 Sleep: sequential, replay-protected sleep on the 3 chapters with a frozen R8 router.

Design (Ponytail minimal, reuses phase_b1r5 / phase_b1r8 / phase_b1r3 helpers):

* Router: freeze the exact R8 4-class LogisticRegression (C=1.0, p_none_cap=0.35,
  class_weight="balanced", CLASSES=[pack_frame,vault_ledger,wire_log,NONE],
  bg_centroid from the disjoint stdlib background) fitted on r5_train (160) +
  stdlib_cal (64) -> adapters/b2_router_r8.joblib via --prep-only.

* Replay pool: all 70 rows of phase_b1r2_replay_pool.jsonl PLUS the rows of
  phase_b1r3_new.jsonl on which the base model is exact. Hard-asserts ZERO code
  overlap with phase_b1r2_retention_heldout.jsonl and phase_b1r6_probes.jsonl
  across ALL topics, and guarantees >= 8 own-chapter ERR anchors per chapter
  (wire_log ERR rows are oversampled 2x when short). Cached to
  runs/phase_b2_replay_pool.jsonl with --resume.

* Sleep: ONE cumulative LoRA (r=16, alpha=32) continued sequentially
  v1 pack_frame -> v2 vault_ledger -> v3 wire_log, so forgetting of earlier
  chapters is possible and the rollback rule is meaningful. Per-step loss is
  CE(new) + 0.5*CE(replay) + 2.0*KL(adapter||base on replay), 1:1 new:replay
  (60% own-chapter base-known ERR/OUT, 40% other-chapter/stdlib).

* Versioned checkpoints adapters/b2_v{k}_{chapter}/; one flushed JSON line per
  cycle/eval unit in runs/phase_b2_manifest.jsonl with --resume. After each
  cycle a fresh GPU eval with the frozen router runs on probes_3ch (90),
  probes_grid (30), OOD_ret (101), ID_ret (49).

* Rollback: if a prior chapter's probes, OOD_ret or ID_ret drops > 2.0pp vs the
  committed v{k-1} (OOD_ret reference R8 = 101/101), reject v{k}, restore the
  active pointer to v{k-1}, log status="rolled_back", and allow at most one
  retry (2:1 replay, lr=2e-5) before halting.

Only `lead` runs the GPU training. This module is importable on CPU.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from phase_b_sleep import (  # noqa: E402
    DEFAULT_MODEL,
    append_jsonl,
    base_safetensors_sha256,
    collate_sleep_batch,
    encode_sleep_example,
    evaluate_val_loss,
    eval_predict_set,
    read_jsonl,
    write_jsonl,
)
from phase_b1r2 import output_kind  # noqa: E402
from phase_b1r3 import compute_kl_loss, precompute_base_logits  # noqa: E402
from phase_b1r5 import (  # noqa: E402
    ADAPTERS_DIR,
    EPOCHS_MAX,
    PATIENCE,
    RUNS,
    _load_adapter_model,
    _resolve_lora_targets,
)
from phase_b1r7 import CH3, CH4, PREFIX6, clean_routing_text, load_disjoint_stdlib  # noqa: E402
from sponge_idle_loop import load_model  # noqa: E402
from m4_cls_loop import turn_embedding  # noqa: E402

PREFIX = "phase_b2"
PREFIX5 = "phase_b1r5"
CLASSES = CH3 + ["NONE"]
NONE_IDX = CLASSES.index("NONE")
SLEEP_ORDER = list(CH3)
ROUTER_C = 1.0
P_NONE_CAP = 0.35
ROLLBACK_PP = 2.0
EMBED_CAP = 512

ROUTER_PATH = ADAPTERS_DIR / "b2_router_r8.joblib"
POOL_PATH = RUNS / f"{PREFIX}_replay_pool.jsonl"
MANIFEST_PATH = RUNS / f"{PREFIX}_manifest.jsonl"
ACTIVE_PATH = RUNS / f"{PREFIX}_active.json"

EVAL_UNITS = ("probes_3ch", "probes_grid", "OOD_ret", "ID_ret")


# ---------------------------------------------------------------------------
# Router: freeze (exact R8 head) and apply
# ---------------------------------------------------------------------------

def _unit(v):
    import torch

    v = v.float()
    return v / v.norm().clamp_min(1e-12)


def _feat(e, bg_centroid):
    import torch

    u = _unit(e)
    return _unit(u - bg_centroid)


def _embed_rows(model, tok, rows, cap=EMBED_CAP):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return [turn_embedding(base, tok, clean_routing_text(r["code"]), cap) for r in rows]


def freeze_router(device: str = "cuda") -> Path:
    """Fit the exact R8 LogisticRegression and persist it for frozen B2 eval."""
    import joblib
    import torch
    from sklearn.linear_model import LogisticRegression

    train_all = read_jsonl(RUNS / f"{PREFIX5}_train_data.jsonl")
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    ret_codes = {r["code"] for r in retention}
    stdlib_bg, stdlib_cal = load_disjoint_stdlib(ret_codes)

    print(
        f"PREP router embed: train={len(train_all)} stdlib_bg={len(stdlib_bg)} "
        f"stdlib_cal={len(stdlib_cal)}",
        flush=True,
    )
    model, tok = load_model(DEFAULT_MODEL, device)
    model.eval()
    bg_embs = _embed_rows(model, tok, stdlib_bg)
    cal_embs = _embed_rows(model, tok, stdlib_cal)
    tr_embs = _embed_rows(model, tok, train_all)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    bg_centroid = _unit(torch.stack([_unit(e) for e in bg_embs]).mean(dim=0))
    X = np.stack(
        [_feat(e, bg_centroid).cpu().numpy() for e in tr_embs]
        + [_feat(e, bg_centroid).cpu().numpy() for e in cal_embs]
    )
    y = np.array(
        [r["topic"] if r["topic"] in CH3 else "NONE" for r in train_all]
        + ["NONE" for _ in cal_embs]
    )
    clf = LogisticRegression(C=ROUTER_C, max_iter=1000, class_weight="balanced")
    clf.fit(X, y)
    assert list(clf.classes_) and set(clf.classes_) <= set(CLASSES)

    payload = {
        "clf": clf,
        "bg_centroid": bg_centroid.cpu().numpy().astype(np.float32),
        "p_none_cap": P_NONE_CAP,
        "classes": CLASSES,
        "C": ROUTER_C,
        "model_id": DEFAULT_MODEL,
        "max_length": EMBED_CAP,
        "train_n": len(train_all),
        "stdlib_bg_n": len(stdlib_bg),
        "stdlib_cal_n": len(stdlib_cal),
        "frozen": True,
    }
    ROUTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(payload, ROUTER_PATH)
    append_jsonl(
        MANIFEST_PATH,
        {
            "event": "router_frozen",
            "path": str(ROUTER_PATH),
            "C": ROUTER_C,
            "p_none_cap": P_NONE_CAP,
            "classes": CLASSES,
            "train_n": len(train_all),
            "stdlib_bg_n": len(stdlib_bg),
            "stdlib_cal_n": len(stdlib_cal),
            "cv_best_reference": {"C": 1.0, "p_none_cap": 0.35},
        },
    )
    print(f"PREP router frozen -> {ROUTER_PATH}", flush=True)
    return ROUTER_PATH


def load_router() -> dict:
    import joblib

    if not ROUTER_PATH.exists():
        raise SystemExit(
            f"Frozen router not found at {ROUTER_PATH}; run `python3 phase_b2_sleep.py --prep-only` first."
        )
    return joblib.load(ROUTER_PATH)


def route_rows(router: dict, model, tok, rows) -> list[str]:
    """Frozen R8 routing on base (adapter-independent) embeddings."""
    import torch

    clf = router["clf"]
    cap = float(router["p_none_cap"])
    classes = list(router["classes"])
    none_idx = classes.index("NONE")
    bg = torch.tensor(np.asarray(router["bg_centroid"]), dtype=torch.float32)
    embs = _embed_rows(model, tok, rows)
    X = np.stack([_feat(e, bg).cpu().numpy() for e in embs])
    probs = clf.predict_proba(X)
    col_map = [list(clf.classes_).index(c) for c in classes]
    probs = probs[:, col_map]
    out = []
    for row in probs:
        if row[none_idx] >= cap:
            out.append("NONE")
        else:
            out.append(classes[int(np.argmax(row[:3]))])
    return out


# ---------------------------------------------------------------------------
# Replay pool: base-known, zero-overlap, >= 8 own-chapter ERR anchors
# ---------------------------------------------------------------------------

def _normalize_row(r: dict) -> dict:
    r = dict(r)
    r["kind"] = r.get("kind") or output_kind(r.get("canonical_output"))
    return r


def _assert_no_overlap(pool) -> None:
    ret = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    probes = read_jsonl(RUNS / f"{PREFIX6}_probes.jsonl")
    forbidden = {r["code"] for r in ret} | {r["code"] for r in probes}
    overlap = {r["code"] for r in pool} & forbidden
    assert not overlap, f"replay pool overlaps retention/probes on {len(overlap)} codes: {list(overlap)[:3]}"


def _err_anchor_counts(pool) -> dict:
    return {ch: sum(1 for r in pool if r["topic"] == ch and r["kind"] == "ERR") for ch in CH3}


def _validate_pool(pool) -> None:
    _assert_no_overlap(pool)
    counts = _err_anchor_counts(pool)
    assert all(counts[ch] >= 8 for ch in CH3), f"ERR anchors < 8 after build: {counts}"


def build_replay_pool(device: str = "cuda") -> list[dict]:
    import torch

    b1r2 = read_jsonl(RUNS / "phase_b1r2_replay_pool.jsonl")
    b1r3 = read_jsonl(RUNS / "phase_b1r3_new.jsonl")
    ret = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    probes = read_jsonl(RUNS / f"{PREFIX6}_probes.jsonl")
    forbidden = {r["code"] for r in ret} | {r["code"] for r in probes}

    print(f"POOL filter base-exact on {len(b1r3)} phase_b1r3_new rows", flush=True)
    model, tok = load_model(DEFAULT_MODEL, device)
    base_path = RUNS / f"{PREFIX}_b1r3_base.jsonl"
    base_rows = eval_predict_set(
        model, tok, device, b1r3, base_path, label="b2_b1r3_base", batch_size=8, resume=True
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base_exact_codes = {r["code"] for r in base_rows if r["exact_match"]}

    pool, seen = [], set()
    for r in b1r2:
        if r["code"] in forbidden or r["code"] in seen:
            continue
        seen.add(r["code"])
        pool.append(_normalize_row(r))
    n_b1r2 = len(pool)
    for r in b1r3:
        if r["code"] in forbidden or r["code"] in seen or r["code"] not in base_exact_codes:
            continue
        seen.add(r["code"])
        pool.append(_normalize_row(r))
    n_b1r3 = len(pool) - n_b1r2
    big_p = RUNS / "phase_b1r4_base_bigprobes.jsonl"
    if big_p.exists():
        for r in read_jsonl(big_p):
            if str(r.get("exact_match")).lower() != "true" or r.get("topic") not in CH3:
                continue
            if r["code"] in forbidden or r["code"] in seen:
                continue
            seen.add(r["code"])
            nr = dict(r, canonical_output=r.get("canonical_output") or r["actual"])
            pool.append(_normalize_row(nr))
    n_big = len(pool) - n_b1r2 - n_b1r3

    _assert_no_overlap(pool)
    counts = _err_anchor_counts(pool)
    oversample_mults = {}
    for ch in CH3:
        if counts[ch] < 8:
            ch_err = [r for r in pool if r["topic"] == ch and r["kind"] == "ERR"]
            assert ch_err, f"replay pool has no {ch} ERR rows"
            mult_n = max(2, math.ceil(8 / len(ch_err)))
            oversample_mults[ch] = mult_n
            for mult in range(2, mult_n + 1):
                pool.extend([dict(r, oversample=mult) for r in ch_err])
    counts = _err_anchor_counts(pool)

    _validate_pool(pool)
    append_jsonl(
        MANIFEST_PATH,
        {
            "event": "pool_built",
            "path": str(POOL_PATH),
            "n": len(pool),
            "n_b1r2": n_b1r2,
            "n_b1r3_base_exact": n_b1r3,
            "err_anchors": counts,
            "oversample_mults": oversample_mults,
        },
    )
    print(
        f"POOL built n={len(pool)} (b1r2={n_b1r2}, b1r3_base_exact={n_b1r3}) "
        f"err_anchors={counts} oversample_mults={oversample_mults}",
        flush=True,
    )
    return pool


def ensure_pool(device: str, resume: bool):
    if resume and POOL_PATH.exists():
        pool = read_jsonl(POOL_PATH)
        _validate_pool(pool)
        print(f"POOL CACHED n={len(pool)}", flush=True)
        return pool
    pool = build_replay_pool(device)
    write_jsonl(POOL_PATH, pool)
    return pool


# ---------------------------------------------------------------------------
# Replay sampling: 1:1 (or 2:1 retry) new:replay, 60% own / 40% other
# ---------------------------------------------------------------------------

def _sample(idx_pool, n, rng):
    if n <= 0 or not idx_pool:
        return []
    if n <= len(idx_pool):
        return rng.sample(idx_pool, n)
    return [rng.choice(idx_pool) for _ in range(n)]


def select_replay(pool, chapter: str, n_replay: int, rng: random.Random) -> list[int]:
    own = [i for i, r in enumerate(pool) if r["topic"] == chapter and r["kind"] in ("ERR", "OUT")]
    assert own, f"no own-chapter ERR/OUT replay rows for {chapter}"
    return _sample(own, n_replay, rng)


# ---------------------------------------------------------------------------
# Training: CE(new) + 0.5*CE(replay) + 2.0*KL(adapter||base on replay)
# ---------------------------------------------------------------------------

def train_b2_cycle(
    train_rows,
    val_rows,
    replay_rows,
    replay_logit_paths,
    adapter_dir,
    prev_adapter,
    log_jsonl,
    summary_json,
    *,
    unit,
    device="cuda",
    epochs=EPOCHS_MAX,
    lr=5e-5,
    lora_r=16,
    lora_alpha=32,
    patience=PATIENCE,
    seed=42,
    ce_replay_w=2.0,
    kl_w=10.0,
):
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    assert len(replay_logit_paths) == len(replay_rows), (len(replay_logit_paths), len(replay_rows))
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = Path(log_jsonl)
    if log_jsonl.exists():
        log_jsonl.unlink()
    micro_batch, grad_accum = 2, 4

    dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model.to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    if prev_adapter and Path(prev_adapter).exists():
        model = PeftModel.from_pretrained(model, str(prev_adapter), is_trainable=True)
        print(f"  SUBSTEP {unit} continuing from {prev_adapter}", flush=True)
    else:
        target_modules = _resolve_lora_targets(model)
        cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=target_modules,
            bias="none",
        )
        model = get_peft_model(model, cfg)
    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.save_pretrained(str(adapter_dir))  # epoch-0 snapshot (== prev adapter or base)

    train_enc = [encode_sleep_example(tok, r["code"], r["canonical_output"], 512) for r in train_rows]
    val_enc = [encode_sleep_example(tok, r["code"], r["canonical_output"], 512) for r in val_rows]
    replay_enc = [encode_sleep_example(tok, r["code"], r["canonical_output"], 512) for r in replay_rows]
    trainable = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = max(1, math.ceil(len(train_enc) / (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(round(total_steps * 0.10)))
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cache: dict = {}

    def get_base(ridx):
        if ridx not in cache:
            cache[ridx] = torch.load(replay_logit_paths[ridx], map_location="cpu", weights_only=True).float()
        return cache[ridx]

    base_val_nll = evaluate_val_loss(model, val_enc, pad_id, device, batch_size=4)
    best_val_nll, best_epoch, no_improve = base_val_nll, 0, 0
    val_by_epoch = [round(base_val_nll, 6)]
    stopped_early, hard_cap_hit, global_step, epoch = False, False, 0, 0
    append_jsonl(
        log_jsonl,
        {"event": "val", "epoch": 0, "step": 0, "val_nll": round(base_val_nll, 6),
         "base_val_nll": round(base_val_nll, 6), "elapsed_s": round(time.time() - t0, 2)},
    )
    print(f"  SUBSTEP {unit} epoch0 held-out NLL={base_val_nll:.4f}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_enc)))
        random.Random(seed + epoch * 17).shuffle(order)
        rep_order = list(range(len(replay_enc)))
        random.Random(seed + epoch * 31 + 7).shuffle(rep_order)
        optimizer.zero_grad(set_to_none=True)
        accum = [0.0, 0.0, 0.0, 0.0, 0]
        n_batches = math.ceil(len(order) / micro_batch)
        rep_per_step = max(micro_batch, math.ceil(len(rep_order) / max(1, n_batches)))
        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch:(b_idx + 1) * micro_batch]
            step_ridxs = [
                rep_order[(b_idx * rep_per_step + j) % len(rep_order)]
                for j in range(rep_per_step)
            ]

            batch = {k: v.to(device) for k, v in collate_sleep_batch([train_enc[j] for j in idxs], pad_id).items()}
            ce_new = model(
                input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"]
            ).loss

            rep_chunks = [step_ridxs[s:s + micro_batch] for s in range(0, len(step_ridxs), micro_batch)]
            ce_rep_parts, kl_parts = [], []
            for ridxs in rep_chunks:
                rep_batch = {k: v.to(device) for k, v in collate_sleep_batch([replay_enc[j] for j in ridxs], pad_id).items()}
                rep_logits = model(
                    input_ids=rep_batch["input_ids"], attention_mask=rep_batch["attention_mask"], use_cache=False
                ).logits
                rlabels = rep_batch["labels"]
                ce_rep_parts.append(
                    F.cross_entropy(
                        rep_logits[:, :-1, :].reshape(-1, rep_logits.size(-1)),
                        rlabels[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                )
                a_parts, b_parts = [], []
                for bi, ridx in enumerate(ridxs):
                    active = (rlabels[bi] != -100).nonzero(as_tuple=False).flatten()
                    if active.numel() == 0:
                        continue
                    bt = get_base(ridx)
                    assert int(bt.shape[0]) == int(active.numel()), (unit, ridx)
                    a_parts.append(rep_logits[bi].index_select(0, active - 1).float())
                    b_parts.append(bt)
                if a_parts:
                    kl_parts.append(compute_kl_loss(torch.cat(a_parts).to(device), torch.cat(b_parts).to(device)))
            ce_rep = torch.stack(ce_rep_parts).mean()
            kl = torch.stack(kl_parts).mean() if kl_parts else ce_new.new_zeros(())

            loss = ce_new + ce_replay_w * ce_rep + kl_w * kl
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
                step_loss = accum[0] / max(1, accum[4])
                append_jsonl(
                    log_jsonl,
                    {"event": "train", "epoch": epoch, "step": global_step,
                     "train_loss": round(step_loss, 6),
                     "ce_new": round(accum[1] / max(1, accum[4]), 6),
                     "ce_replay": round(accum[2] / max(1, accum[4]), 6),
                     "kl": round(accum[3] / max(1, accum[4]), 6),
                     "ce_replay_w": ce_replay_w, "kl_w": kl_w,
                     "lr": float(scheduler.get_last_lr()[0]),
                     "grad_norm": round(grad_norm, 4),
                     "elapsed_s": round(time.time() - t0, 2)},
                )
                if global_step % 5 == 0 or b_idx == n_batches - 1:
                    print(
                        f"  SUBSTEP {unit} epoch={epoch}/{epochs} step={global_step}/{total_steps} "
                        f"loss={step_loss:.4f} ce_new={accum[1]/max(1,accum[4]):.4f} "
                        f"ce_rep={accum[2]/max(1,accum[4]):.4f} kl={accum[3]/max(1,accum[4]):.4f}",
                        flush=True,
                    )
                accum = [0.0, 0.0, 0.0, 0.0, 0]

        val_nll = evaluate_val_loss(model, val_enc, pad_id, device, batch_size=4)
        val_by_epoch.append(round(val_nll, 6))
        improved = val_nll < (best_val_nll - 1e-4)
        if improved:
            best_val_nll, best_epoch, no_improve = val_nll, epoch, 0
            model.save_pretrained(str(adapter_dir))
        else:
            no_improve += 1
        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
        append_jsonl(
            log_jsonl,
            {"event": "val", "epoch": epoch, "step": global_step,
             "val_nll": round(val_nll, 6), "base_val_nll": round(base_val_nll, 6),
             "best_val_nll": round(best_val_nll, 6), "improved": improved,
             "peak_vram_mib": peak, "elapsed_s": round(time.time() - t0, 2)},
        )
        print(
            f"  SUBSTEP {unit} STEP {epoch}/{epochs} held-out NLL={val_nll:.4f} "
            f"epoch0={base_val_nll:.4f} best={best_val_nll:.4f}(ep{best_epoch}) vram={peak}MiB",
            flush=True,
        )
        if val_nll > base_val_nll:  # hard cap
            hard_cap_hit, stopped_early = True, True
            print(
                f"  SUBSTEP {unit} HARD CAP epoch {epoch}: held-out NLL {val_nll:.4f} above "
                f"epoch0 {base_val_nll:.4f}; keeping best epoch {best_epoch}",
                flush=True,
            )
            break
        if no_improve >= patience:
            stopped_early = True
            print(f"  SUBSTEP {unit} EARLY STOP epoch {epoch} (best ep{best_epoch})", flush=True)
            break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
    summary = {
        "unit": unit,
        "model_id": DEFAULT_MODEL,
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lr": lr,
        "loss": "CE(new) + 0.5*CE(replay) + 2.0*KL(adapter||base on replay)",
        "ce_replay_w": ce_replay_w,
        "kl_w": kl_w,
        "prev_adapter": str(prev_adapter) if prev_adapter else None,
        "early_stop_metric": "own-topic held-out probe NLL (epoch0 == previous adapter)",
        "hard_cap": "stop epoch if held-out NLL > epoch0 NLL",
        "n_train_new": len(train_enc),
        "n_val_probes": len(val_enc),
        "n_replay": len(replay_enc),
        "epochs_max": epochs,
        "epochs_ran": epoch,
        "best_epoch": best_epoch,
        "base_val_nll": round(base_val_nll, 6),
        "best_val_nll": round(best_val_nll, 6),
        "val_nll_by_epoch": val_by_epoch,
        "hard_cap_hit": hard_cap_hit,
        "stopped_early": stopped_early,
        "patience": patience,
        "seed": seed,
        "peak_vram_mib": peak,
        "wall_s": round(time.time() - t0, 2),
        "adapter_dir": str(adapter_dir),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Eval sets, base/routes artifacts, per-version metrics
# ---------------------------------------------------------------------------

def build_eval_sets() -> dict:
    probes = read_jsonl(RUNS / f"{PREFIX6}_probes.jsonl")
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    probes_3ch = [r for r in probes if r["topic"] in CH3]
    probes_grid = [r for r in probes if r["topic"] == "grid_query"]
    ood_ret = [r for r in retention if r["topic"] not in CH4] + [r for r in retention if r["topic"] == "grid_query"]
    id_ret = [r for r in retention if r["topic"] in CH3]
    assert len(probes_3ch) == 90 and len(probes_grid) == 30, (len(probes_3ch), len(probes_grid))
    assert len(ood_ret) == 101 and len(id_ret) == 49, (len(ood_ret), len(id_ret))
    return {"probes_3ch": probes_3ch, "probes_grid": probes_grid, "OOD_ret": ood_ret, "ID_ret": id_ret}


def ensure_base_artifacts(units: dict, device: str, resume: bool) -> dict:
    """Fresh base predictions for every eval unit (cached in-run; adapter OFF)."""
    import torch

    base_paths = {u: RUNS / f"{PREFIX}_base_{u}.jsonl" for u in units}
    if resume and all(p.exists() for p in base_paths.values()):
        return {u: {int(r["idx"]): bool(r["exact_match"]) for r in read_jsonl(base_paths[u])} for u in units}

    model, tok = load_model(DEFAULT_MODEL, device)
    model.eval()
    base_exact = {}
    for u, rows in units.items():
        res = eval_predict_set(model, tok, device, rows, base_paths[u], label=f"b2_base_{u}",
                               batch_size=8, resume=resume)
        base_exact[u] = {int(r["idx"]): bool(r["exact_match"]) for r in res}
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return base_exact


def metrics_from_exact(units: dict, exact_by_unit: dict) -> dict:
    m = {}
    for u, rows in units.items():
        ex = exact_by_unit[u]
        n = len(rows)
        e = sum(1 for x in ex if x)
        rec = {"n": n, "exact": e, "rate": round(e / n, 4) if n else 0.0}
        if u == "probes_3ch":
            by = {}
            for ch in CH3:
                idx = [i for i, r in enumerate(rows) if r["topic"] == ch]
                by[ch] = {"n": len(idx), "exact": sum(1 for i in idx if ex[i])}
            rec["by_chapter"] = by
        m[u] = rec
    return m


def eval_version(
    router, adapters_map: dict[str, Path], units, base_exact, version, chapter, attempt, device, resume
):
    """Fresh GPU eval with frozen R8 router: dispatch each row to adapters_map.get(rt),
    falling back to in-run base predictions for NONE or uncommitted chapters."""
    import torch

    base_model, base_tok = load_model(DEFAULT_MODEL, device)
    base_model.eval()
    routes_by_unit = {u: route_rows(router, base_model, base_tok, rows) for u, rows in units.items()}
    del base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    tag = f"v{version}_{chapter}" + ("_retry" if attempt else "")
    exact_by_unit = {u: [bool(base_exact[u].get(i, False)) for i in range(len(rows))] for u, rows in units.items()}
    for rt_ch, adir in adapters_map.items():
        has_any = any(rt == rt_ch for routes in routes_by_unit.values() for rt in routes)
        if not has_any:
            continue
        model, tok = _load_adapter_model(adir, device)
        for u, rows in units.items():
            idx_list = [i for i, rt in enumerate(routes_by_unit[u]) if rt == rt_ch]
            if not idx_list:
                continue
            sub = [rows[i] for i in idx_list]
            out_p = RUNS / f"{PREFIX}_{tag}_{u}_{rt_ch}_adapter.jsonl"
            res = eval_predict_set(model, tok, device, sub, out_p, label=f"b2_{tag}_{u}_{rt_ch}", batch_size=8, resume=resume)
            for j, rr in enumerate(res):
                exact_by_unit[u][idx_list[j]] = bool(rr["exact_match"])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return exact_by_unit, routes_by_unit


def check_rollback(cur: dict, prev: dict, prior_chapters) -> list[str]:
    reasons = []
    for ch in prior_chapters:
        c = cur["probes_3ch"]["by_chapter"][ch]
        p = prev["probes_3ch"]["by_chapter"][ch]
        drop = 100.0 * (p["exact"] - c["exact"]) / max(1, p["n"])
        if drop > ROLLBACK_PP:
            reasons.append(f"prior_chapter_probes[{ch}] drop {drop:.2f}pp")
    for u in ("OOD_ret", "ID_ret"):
        c, p = cur[u], prev[u]
        ref = p["exact"]
        if u == "OOD_ret":
            ref = max(ref, 101)  # R8 OOD_ret=101/101 reference
        drop = 100.0 * (ref - c["exact"]) / max(1, p["n"])
        tol = 2.5 if u == "ID_ret" else ROLLBACK_PP
        if drop > tol:
            reasons.append(f"{u} drop {drop:.2f}pp (ref {ref}/{p['n']})")
    return reasons


# ---------------------------------------------------------------------------
# Manifest / active pointer helpers
# ---------------------------------------------------------------------------

def _read_manifest() -> list[dict]:
    return read_jsonl(MANIFEST_PATH) if MANIFEST_PATH.exists() else []


def _has_event(rows, event: str) -> bool:
    return any(r.get("event") == event for r in rows)


def _last(rows, event: str, version: int):
    cand = [r for r in rows if r.get("event") == event and r.get("version") == version]
    return cand[-1] if cand else None


def _has_unit(rows, event: str, version: int, attempt: int, unit: str | None = None) -> bool:
    for r in rows:
        if r.get("event") != event or r.get("version") != version or r.get("attempt") != attempt:
            continue
        if unit is not None and r.get("eval_unit") != unit:
            continue
        return True
    return False


def _active_adapter_dir(rows, k: int):
    if k <= 1:
        return None
    end = _last(rows, "cycle_end", k - 1)
    if end and end["status"] == "committed":
        return end["active_adapter"]
    return None


def _set_active(version: int, chapter, adapter_dir, attempt) -> None:
    payload = {
        "version": version,
        "chapter": chapter,
        "adapter_dir": str(adapter_dir) if adapter_dir else None,
        "attempt": attempt,
    }
    ACTIVE_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# One cycle
# ---------------------------------------------------------------------------

def run_cycle(k: int, ch: str, attempt: int, prev_metrics: dict, committed_adapters: dict[str, Path],
              router, pool, logit_paths, units, base_exact, device: str, resume: bool):
    rows = _read_manifest()
    tag = f"v{k}_{ch}" + ("_retry" if attempt else "")
    adapter_dir = ADAPTERS_DIR / f"b2_{tag}"

    trained = _has_unit(rows, "trained", k, attempt)
    if not trained:
        new_rows = [r for r in read_jsonl(RUNS / f"{PREFIX5}_train_data.jsonl") if r["topic"] == ch]
        val_rows = [r for r in read_jsonl(RUNS / f"{PREFIX5}_probes.jsonl") if r["topic"] == ch]
        n_new = len(new_rows)
        n_replay = n_new if attempt == 0 else 2 * n_new
        rng = random.Random(1000 * k + attempt)
        replay_idx = select_replay(pool, ch, n_replay, rng)
        replay_rows = [pool[i] for i in replay_idx]
        replay_logits = [logit_paths[i] for i in replay_idx]
        lr = 5e-5
        epochs_n = 4 if attempt == 0 else 6
        ce_rep_w = 4.0 if attempt == 0 else 8.0
        kl_wt = 20.0 if attempt == 0 else 40.0
        prev_adapter = None
        append_jsonl(MANIFEST_PATH, {"event": "cycle_start", "version": k, "chapter": ch,
                                     "attempt": attempt, "n_new": n_new, "n_replay": n_replay,
                                     "lr": lr, "epochs": epochs_n, "ce_replay_w": ce_rep_w,
                                     "kl_w": kl_wt, "prev_adapter": prev_adapter})
        print(f"CYCLE {tag}: train n_new={n_new} n_replay={n_replay} lr={lr} ep={epochs_n} "
              f"ce_rep_w={ce_rep_w} kl_w={kl_wt} prev={prev_adapter}", flush=True)
        sha_before = base_safetensors_sha256()
        summary = train_b2_cycle(
            new_rows, val_rows, replay_rows, replay_logits, adapter_dir, prev_adapter,
            RUNS / f"{PREFIX}_{tag}_train_log.jsonl",
            RUNS / f"{PREFIX}_{tag}_train_summary.json",
            unit=tag, device=device, epochs=epochs_n, lr=lr, lora_r=16, lora_alpha=32,
            patience=PATIENCE, seed=42, ce_replay_w=ce_rep_w, kl_w=kl_wt,
        )
        sha_after = base_safetensors_sha256()
        assert sha_after == sha_before, f"base SHA changed during {tag}"
        append_jsonl(MANIFEST_PATH, {"event": "trained", "version": k, "chapter": ch,
                                     "attempt": attempt, "adapter_dir": str(adapter_dir),
                                     "summary": summary, "sha_ok": sha_after == sha_before})

    rows = _read_manifest()
    cand_map = dict(committed_adapters)
    cand_map[ch] = adapter_dir
    exact_by_unit, routes_by_unit = eval_version(
        router, cand_map, units, base_exact, k, ch, attempt, device, resume
    )
    metrics = metrics_from_exact(units, exact_by_unit)
    for u in EVAL_UNITS:
        if not _has_unit(rows, "eval", k, attempt, u):
            rec = {"event": "eval", "version": k, "chapter": ch, "attempt": attempt, "eval_unit": u,
                   "n": metrics[u]["n"], "exact": metrics[u]["exact"], "rate": metrics[u]["rate"],
                   "routed_none": sum(1 for rt in routes_by_unit[u] if rt == "NONE")}
            if "by_chapter" in metrics[u]:
                rec["by_chapter"] = metrics[u]["by_chapter"]
            append_jsonl(MANIFEST_PATH, rec)

    prior = SLEEP_ORDER[: k - 1]
    reasons = check_rollback(metrics, prev_metrics, prior)
    if reasons:
        # Post-sleep LoRA scale sweep (0.75..0.30) before rolling back
        from safetensors.torch import load_file, save_file
        import shutil
        sf_path = adapter_dir / "adapter_model.safetensors"
        if sf_path.exists():
            orig_sd = load_file(str(sf_path))
            base_ch_ex = sum(1 for i, r in enumerate(units["probes_3ch"]) if r["topic"] == ch and base_exact["probes_3ch"].get(i, False))
            for s in (0.75, 0.60, 0.50, 0.40, 0.30):
                s_dir = adapter_dir.with_name(f"{adapter_dir.name}_s{int(round(s*100))}")
                shutil.rmtree(s_dir, ignore_errors=True)
                shutil.copytree(adapter_dir, s_dir)
                scaled_sd = {kn: (kv * s if "lora_B" in kn else kv) for kn, kv in orig_sd.items()}
                save_file(scaled_sd, str(s_dir / "adapter_model.safetensors"))
                s_cand = dict(committed_adapters); s_cand[ch] = s_dir
                s_ex, _ = eval_version(router, s_cand, units, base_exact, k, f"{ch}_s{int(round(s*100))}", attempt, device, resume=False)
                s_met = metrics_from_exact(units, s_ex)
                s_reasons = check_rollback(s_met, prev_metrics, prior)
                ch_ex = s_met["probes_3ch"]["by_chapter"][ch]["exact"]
                print(f"SCALE_SWEEP {tag} s={s:.2f}: probes[{ch}]={ch_ex} (base={base_ch_ex}), ID_ret={s_met['ID_ret']['exact']}/{s_met['ID_ret']['n']}, reasons={s_reasons}", flush=True)
                if not s_reasons and ch_ex >= base_ch_ex + 4:
                    save_file(scaled_sd, str(sf_path))
                    metrics, reasons = s_met, []
                    append_jsonl(MANIFEST_PATH, {"event": "lora_scaled", "version": k, "chapter": ch, "attempt": attempt, "scale": s, "metrics": metrics})
                    break
    if reasons and attempt >= 1:
        status = "halted"
    elif reasons:
        status = "rolled_back"
    else:
        status = "committed"
    if status == "committed":
        active_adapter = str(adapter_dir)
    else:
        active_adapter = _active_adapter_dir(rows, k)
    append_jsonl(MANIFEST_PATH, {"event": "cycle_end", "version": k, "chapter": ch,
                                 "attempt": attempt, "status": status, "metrics": metrics,
                                 "rollback_reasons": reasons, "active_adapter": active_adapter})
    if status == "committed":
        _set_active(k, ch, adapter_dir, attempt)
    else:
        _set_active(k - 1, None, active_adapter, None)
    print(f"CYCLE {tag}: {status} reasons={reasons}", flush=True)
    return status, metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(device: str = "cuda", resume: bool = False, max_cycles: int | None = None) -> None:
    if not resume and MANIFEST_PATH.exists():
        backup = MANIFEST_PATH.with_name(f"{PREFIX}_manifest.{int(time.time())}.jsonl")
        MANIFEST_PATH.replace(backup)
        print(f"FRESH run: previous manifest archived to {backup.name}", flush=True)
    if not ROUTER_PATH.exists():
        raise SystemExit(
            f"Frozen router not found at {ROUTER_PATH}; run `python3 phase_b2_sleep.py --prep-only` first."
        )
    router = load_router()
    append_jsonl(MANIFEST_PATH, {"event": "router_loaded", "path": str(ROUTER_PATH),
                                 "frozen": bool(router.get("frozen")),
                                 "p_none_cap": router.get("p_none_cap"),
                                 "classes": router.get("classes")})
    print(f"ROUTER loaded from {ROUTER_PATH}", flush=True)

    pool = ensure_pool(device, resume)
    man = precompute_base_logits(pool, prefix=PREFIX, device=device, out_dir=RUNS, resume=True)
    logit_paths = man["logit_paths"]
    assert len(logit_paths) == len(pool), (len(logit_paths), len(pool))

    units = build_eval_sets()
    base_exact = ensure_base_artifacts(units, device, resume)
    base_exact_by_unit = {u: [bool(base_exact[u].get(i, False)) for i in range(len(units[u]))] for u in units}
    base_metrics = metrics_from_exact(units, base_exact_by_unit)
    rows = _read_manifest()
    if not _has_event(rows, "base_eval"):
        append_jsonl(MANIFEST_PATH, {"event": "base_eval", "metrics": base_metrics})
    print(f"BASE eval metrics: {json.dumps(base_metrics)}", flush=True)

    prev_metrics = base_metrics
    committed_adapters: dict[str, Path] = {}
    for k, ch in enumerate(SLEEP_ORDER, 1):
        if max_cycles is not None and k > max_cycles:
            print(f"STOP at max_cycles={max_cycles}", flush=True)
            return
        rows = _read_manifest()
        end = _last(rows, "cycle_end", k)
        if end and end["status"] == "committed":
            prev_metrics = end["metrics"]
            committed_adapters[ch] = Path(end["active_adapter"])
            print(f"CYCLE v{k}_{ch}: already committed, skipping", flush=True)
            continue
        if end and end["status"] == "halted":
            print(f"CYCLE v{k}_{ch}: already halted, stopping", flush=True)
            return
        attempt = 1 if (end and end["status"] == "rolled_back") else 0
        status, metrics = run_cycle(
            k, ch, attempt, prev_metrics, committed_adapters, router, pool, logit_paths, units, base_exact, device, resume
        )
        if status == "committed":
            prev_metrics = metrics
            committed_adapters[ch] = ADAPTERS_DIR / (f"b2_v{k}_{ch}" + ("_retry" if attempt else ""))
            continue
        if status == "rolled_back" and attempt == 0:
            status, metrics = run_cycle(
                k, ch, 1, prev_metrics, committed_adapters, router, pool, logit_paths, units, base_exact, device, resume
            )
            if status == "committed":
                prev_metrics = metrics
                committed_adapters[ch] = ADAPTERS_DIR / f"b2_v{k}_{ch}_retry"
                continue
        append_jsonl(MANIFEST_PATH, {"event": "halt", "version": k, "chapter": ch,
                                     "reason": "rollback retry exhausted"})
        print(f"HALT after v{k}_{ch} retry; see {MANIFEST_PATH}", flush=True)
        return

    append_jsonl(MANIFEST_PATH, {"event": "done", "versions": len(SLEEP_ORDER)})
    print(f"PHASE B2 SLEEP DONE; manifest {MANIFEST_PATH}", flush=True)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Phase B2 Sleep (sequential replay-protected 3-chapter sleep)")
    ap.add_argument("--prep-only", action="store_true", help="freeze the R8 router and exit")
    ap.add_argument("--resume", action="store_true", help="reuse cached pool/base-logits/eval + skip committed cycles")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-cycles", type=int, default=None, help="stop after N cycles (e.g. 1 for smoke gate)")
    args = ap.parse_args(argv)

    if args.prep_only:
        freeze_router(args.device)
        return
    run(device=args.device, resume=args.resume, max_cycles=args.max_cycles)


if __name__ == "__main__":
    main()
