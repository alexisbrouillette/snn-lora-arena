#!/usr/bin/env python3
"""CANARY WORLD eval: gated side-column vs in-context vs output prior.

Learns a zero-init gated vertical column (same recipe as
``b2fix_stage2_column.py`` / ``b2fix_cl_part_cd.py``) on the 20 train examples
of half of the base functions ("slept") and evaluates it on held-out inputs and
on held-out composition functions.  Controls: base zero-shot, base in-context
(20 train examples in the prompt), per-function output prior, 3 random-init
noise columns.

Reused pipeline pieces (imported lazily, the GPU path only):
  * ``b2fix_stage2_column``: GatedSideColumn / ColumnBridge /
    build_column_for_model / randomize_column / save_column /
    load_column_state / masked_ce
  * ``b2fix_cl_part_cd``: mask_decision_labels / cl_column_len
  * ``b2fix_stage1a``: ce_sum_and_count
  * ``phase_b_sleep``: append_jsonl / collate_sleep_batch
  * ``phase_b1r5``: base_safetensors_sha256 / read_jsonl
  * ``sponge_idle_loop``: _wrap_chat / real_generate_batch

Run modes:
  * ``--dry-run``  : synthetic CPU tests (no data, no model, writes nothing)
  * (default)      : full GPU job (lead launches it)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from contextlib import nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"
ADAPTERS = ROOT / "adapters"

DATA_ROWS = RUNS / "canary_world_rows.jsonl"
DATA_FUNCS = RUNS / "canary_world_functions.json"
DATA_HASHES = RUNS / "canary_world_hashes.json"
ROWS_OUT = RUNS / "canary_world_eval_rows.jsonl"
SUMMARY_OUT = RUNS / "canary_world_eval_summary.json"
DOC_OUT = DOCS / "canary_world_eval.md"
COLUMN_PATH = ADAPTERS / "canary_world_column.pt"

RANK = 64
LR = 1e-3
EPOCHS = 4
PATIENCE = 2
SEED = 42
MICRO_BATCH = 2
GRAD_ACCUM = 4
INNER_VAL_PER_FUNC = 2
NOISE_SEEDS = (1000, 1001, 1002)
N_BOOT = 1000
MAX_NEW_TOKENS = 16
GATE_DEPTH1 = 0.70
GATE_SMH = 0.30

METHODS = ["base_zs", "in_context", "prior", "column",
           "noise_1000", "noise_1001", "noise_1002"]


# ============================================================================
# Pure helpers (stdlib only: used by --dry-run and the GPU path)
# ============================================================================

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_hashes() -> dict:
    manifest = json.loads(DATA_HASHES.read_text())
    got = {}
    for name in ("canary_world_functions.json", "canary_world_rows.jsonl"):
        p = RUNS / name
        if not p.exists():
            raise FileNotFoundError(f"missing data file {p}")
        got[name] = sha256_file(p)
        if got[name] != manifest.get(name):
            raise ValueError(f"hash mismatch for {name}: {got[name]} != {manifest.get(name)}")
    return got


def load_world():
    verify_hashes()
    functions = json.loads(DATA_FUNCS.read_text())
    rows = [json.loads(line) for line in DATA_ROWS.read_text().splitlines() if line.strip()]
    return functions, rows


def group_by_function(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["function_id"]].append(r)
    return by


def example_rows(func_rows, is_comp):
    split = "comp_prompt" if is_comp else "train"
    return [r for r in func_rows if r["split"] == split]


def function_split(functions, seed=SEED):
    """Deterministic half of the base functions as slept/hold, stratified by
    (family, depth).  Composition functions are never included."""
    strata = defaultdict(list)
    for f in functions:
        if f.get("is_comp"):
            continue
        strata[(f["family"], int(f["depth"]))].append(f["id"])
    rng = random.Random(seed)
    slept, hold = [], []
    flip = 0
    for key in sorted(strata):
        ids = sorted(strata[key])
        rng.shuffle(ids)
        for i, fid in enumerate(ids):
            (slept if (i + flip) % 2 == 0 else hold).append(fid)
        if len(ids) % 2 == 1:
            flip ^= 1
    return sorted(slept), sorted(hold)


def split_counts(functions, slept, hold):
    meta = {f["id"]: f for f in functions}
    out = {"slept": {}, "hold": {}}
    for name, ids in (("slept", slept), ("hold", hold)):
        c = Counter((meta[i]["family"], int(meta[i]["depth"])) for i in ids)
        out[name] = {f"{fam}/d{d}": c[(fam, d)]
                     for fam, d in sorted(c)}
    out["n_slept"] = len(slept)
    out["n_hold"] = len(hold)
    return out


def build_prompt_text(func_code, input_expr, examples=None):
    lines = ["Here is a Python function:", func_code]
    if examples:
        lines.append("Examples:")
        for inp, out in examples:
            lines.append(f"f({inp}) -> {out}")
    lines.append(f"What does f({input_expr}) return? Reply with only the value.")
    lines.append("ANSWER:")
    return "\n".join(lines)


def output_prior(train_rows):
    if not train_rows:
        return None
    c = Counter(r["canonical_output"] for r in train_rows)
    return c.most_common(1)[0][0]


def parse_answer(text):
    """First non-empty line, backticks / `ANSWER:` prefix removed."""
    if not text:
        return ""
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        s = s.strip("`").strip()
        m = re.match(r"(?i)^answer\s*:\s*(.*)$", s)
        if m:
            s = m.group(1).strip()
        return s
    return ""


def exact_match(pred, canonical):
    """Trimmed one-line string equality (per task spec)."""
    return str(pred).strip() == str(canonical).strip()


# ---- metrics ---------------------------------------------------------------

def _mean(vals):
    return sum(vals) / len(vals) if vals else 0.0


def _pct(vals, q):
    if not vals:
        return None
    s = sorted(vals)
    k = (len(s) - 1) * q / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return s[int(k)]
    return s[lo] * (hi - k) + s[hi] * (k - lo)


def _mean_boot(vals, n_boot=N_BOOT, seed=SEED):
    point = _mean(vals)
    if not vals:
        return point, None, None
    rng = random.Random(seed)
    n = len(vals)
    out = []
    for _ in range(n_boot):
        out.append(_mean([vals[rng.randrange(n)] for _ in range(n)]))
    return point, _pct(out, 2.5), _pct(out, 97.5)


def _diff_boot(a_vals, b_vals, n_boot=N_BOOT, seed=SEED):
    point = _mean(a_vals) - _mean(b_vals)
    if not a_vals or not b_vals:
        return point, None, None
    rng = random.Random(seed)
    na, nb = len(a_vals), len(b_vals)
    out = []
    for _ in range(n_boot):
        sa = [a_vals[rng.randrange(na)] for _ in range(na)]
        sb = [b_vals[rng.randrange(nb)] for _ in range(nb)]
        out.append(_mean(sa) - _mean(sb))
    return point, _pct(out, 2.5), _pct(out, 97.5)


def _paired_boot(col_means, ref_means, n_boot=N_BOOT, seed=SEED):
    ids = sorted(set(col_means) & set(ref_means))
    diffs = [col_means[i] - ref_means[i] for i in ids]
    if not diffs:
        return 0.0, None, None
    rng = random.Random(seed)
    n = len(diffs)
    out = []
    for _ in range(n_boot):
        out.append(_mean([diffs[rng.randrange(n)] for _ in range(n)]))
    return _mean(diffs), _pct(out, 2.5), _pct(out, 97.5)


def func_means(rows, method, eval_set):
    by = defaultdict(list)
    for r in rows:
        if r["method"] == method and r["eval_set"] == eval_set:
            by[r["function_id"]].append(1 if r["correct"] else 0)
    return {f: _mean(v) for f, v in by.items()}


def _rate(sel):
    return (sum(1 for r in sel if r["correct"]) / len(sel)) if sel else None


def _block(rows, method, eval_set, n_boot=N_BOOT, seed=SEED):
    sel = [r for r in rows if r["method"] == method and r["eval_set"] == eval_set]
    by_fam, by_dep = defaultdict(list), defaultdict(list)
    for r in sel:
        by_fam[r["family"]].append(1 if r["correct"] else 0)
        by_dep[str(r["depth"])].append(1 if r["correct"] else 0)
    means = func_means(rows, method, eval_set)
    _pt, lo, hi = _mean_boot(list(means.values()), n_boot, seed)
    return {
        "n": len(sel),
        "exact": _rate(sel),
        "exact_ci95_function_boot": [lo, hi],
        "by_family": {f: {"n": len(v), "exact": _mean(v)} for f, v in sorted(by_fam.items())},
        "by_depth": {d: {"n": len(v), "exact": _mean(v)} for d, v in sorted(by_dep.items())},
    }


def slept_minus_hold(rows, method, slept, hold, n_boot=N_BOOT, seed=SEED):
    m = func_means(rows, method, "heldout_inputs")
    sv = [m[f] for f in slept if f in m]
    hv = [m[f] for f in hold if f in m]
    point, lo, hi = _diff_boot(sv, hv, n_boot, seed)
    return {
        "method": method,
        "definition": "mean exact(column ON, slept funcs) - mean exact(column ON, hold funcs), held-out inputs",
        "slept_exact": _mean(sv), "hold_exact": _mean(hv),
        "diff": point, "ci95_function_boot": [lo, hi],
        "n_slept": len(sv), "n_hold": len(hv),
    }


def delta_in_delta(rows, slept, hold, n_boot=N_BOOT, seed=SEED):
    cm = func_means(rows, "column", "heldout_inputs")
    bm = func_means(rows, "base_zs", "heldout_inputs")
    d = {f: cm[f] - bm[f] for f in cm if f in bm}
    sv = [d[f] for f in slept if f in d]
    hv = [d[f] for f in hold if f in d]
    point, lo, hi = _diff_boot(sv, hv, n_boot, seed)
    return {
        "definition": "(column-base) on slept - (column-base) on hold, held-out inputs",
        "delta_slept": _mean(sv), "delta_hold": _mean(hv),
        "did": point, "ci95_function_boot": [lo, hi],
    }


def flips(rows):
    b = {r["row_id"]: r["correct"] for r in rows if r["method"] == "base_zs"}
    c = {r["row_id"]: r["correct"] for r in rows if r["method"] == "column"}
    ids = set(b) & set(c)
    out = {"n": len(ids), "both_correct": 0, "base_only": 0,
           "column_only": 0, "both_wrong": 0}
    for i in ids:
        if b[i] and c[i]:
            out["both_correct"] += 1
        elif b[i]:
            out["base_only"] += 1
        elif c[i]:
            out["column_only"] += 1
        else:
            out["both_wrong"] += 1
    return out


def gate_check(depth1_exact, smh_diff, smh_ci_lo,
               depth1_threshold=GATE_DEPTH1, smh_threshold=GATE_SMH):
    d1_pass = depth1_exact is not None and depth1_exact >= depth1_threshold
    smh_pass = (smh_diff is not None and smh_diff >= smh_threshold
                and smh_ci_lo is not None and smh_ci_lo > 0)
    return {
        "depth1_column_exact": depth1_exact,
        "depth1_threshold": depth1_threshold,
        "depth1_pass": d1_pass,
        "slept_minus_hold": smh_diff,
        "slept_minus_hold_ci95_lo": smh_ci_lo,
        "smh_threshold": smh_threshold,
        "smh_pass": smh_pass,
        "pass": bool(d1_pass and smh_pass),
    }


# ============================================================================
# GPU path
# ============================================================================

def _gpu_imports():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return torch, AutoModelForCausalLM, AutoTokenizer


def load_base(device):
    from phase_b_sleep import DEFAULT_MODEL

    torch, AM, AT = _gpu_imports()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    if use_cuda and torch.cuda.is_bf16_supported():
        dtype = torch.bfloat16
    elif use_cuda:
        dtype = torch.float16
    else:
        dtype = torch.float32
    model = AM.from_pretrained(DEFAULT_MODEL, torch_dtype=dtype)
    tok = AT.from_pretrained(DEFAULT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model.requires_grad_(False)
    model = model.to(device)
    model.eval()
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return model, tok, pad_id


def encode_ctx_answer(tok, prompt_text, answer, max_length=512):
    """EOS-free answer-only encode for an arbitrary prompt.

    Mirrors ``b2fix_stage1a.encode_answer_only`` (offsets -> prompt_len,
    labels masked before the answer) but uses the CANARY prompt instead of
    ``build_predict_prompt(code)``.
    """
    from sponge_idle_loop import _wrap_chat

    ctx = _wrap_chat(tok, prompt_text)
    full_text = ctx + answer
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
    except Exception:
        enc = tok(full_text, add_special_tokens=False)
        offsets = None
    ids = list(enc["input_ids"])
    start = None
    if offsets:
        cands = [j for j, (a, _b) in enumerate(offsets) if a >= len(ctx)]
        if cands:
            start = cands[0]
    if start is None:
        start = len(tok(ctx, add_special_tokens=False)["input_ids"])
    if len(ids) > max_length:
        ids = ids[:max_length]
    start = min(start, len(ids))
    labels = [-100] * start + list(ids[start:])
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": labels, "prompt_len": start, "target_len": len(ids) - start}


def _val_nll(torch, model, bridge, column, val_enc, pad_id, device, batch_size=4):
    from b2fix_stage1a import ce_sum_and_count
    from phase_b_sleep import collate_sleep_batch

    was = model.training
    model.eval()
    column.eval()
    total, ntok = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_enc), batch_size):
            chunk = val_enc[i:i + batch_size]
            batch = {k: v.to(device) for k, v in collate_sleep_batch(chunk, pad_id).items()}
            with bridge.prompt_lengths([c["column_len"] for c in chunk]):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               use_cache=False).logits
            s, n = ce_sum_and_count(logits, batch["labels"])
            total += s
            ntok += n
    if was:
        model.train()
        column.train()
    return total / max(1, ntok)


def train_column(model, tok, pad_id, device, train_rows, val_rows, column_path):
    from b2fix_cl_part_cd import cl_column_len, mask_decision_labels
    from b2fix_stage2_column import ColumnBridge, build_column_for_model, masked_ce, save_column
    from phase_b_sleep import append_jsonl, collate_sleep_batch

    torch, _AM, _AT = _gpu_imports()
    torch.manual_seed(SEED)
    random.seed(SEED)
    column = build_column_for_model(model, rank=RANK, device=device)
    bridge = ColumnBridge(model, column)
    trainable = column.trainable_parameters()

    def enc(r):
        e = encode_ctx_answer(tok, build_prompt_text(r["func_code"], r["input_expr"]),
                              r["canonical_output"])
        e["labels"] = mask_decision_labels(e["labels"], e["prompt_len"])
        e["column_len"] = cl_column_len(e["prompt_len"])
        return e

    train_enc = [enc(r) for r in train_rows]
    val_enc = [enc(r) for r in val_rows]
    n_batches = math.ceil(len(train_enc) / MICRO_BATCH)
    steps_per_epoch = max(1, math.ceil(n_batches / GRAD_ACCUM))
    total_steps = steps_per_epoch * EPOCHS
    warmup = max(1, int(round(total_steps * 0.10)))
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = float(step - warmup) / float(max(1, total_steps - warmup))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    log_path = RUNS / "canary_world_column_train.jsonl"
    if log_path.exists():
        log_path.unlink()

    base_nll = _val_nll(torch, model, bridge, column, val_enc, pad_id, device)
    best_nll, best_epoch, no_improve = base_nll, 0, 0
    history = [round(base_nll, 6)]
    save_column(column_path, column, extra={"epoch": 0})
    print(f"STEP train epoch0 val_nll={base_nll:.4f} n_train={len(train_enc)} "
          f"n_val={len(val_enc)}", flush=True)
    append_jsonl(log_path, {"event": "val", "epoch": 0, "val_nll": round(base_nll, 6)})

    gstep = 0
    epochs_ran = 0
    for epoch in range(1, EPOCHS + 1):
        epochs_ran = epoch
        model.train()
        column.train()
        order = list(range(len(train_enc)))
        random.Random(SEED + epoch * 17).shuffle(order)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        for b in range(n_batches):
            idxs = order[b * MICRO_BATCH:(b + 1) * MICRO_BATCH]
            chunk = [train_enc[j] for j in idxs]
            batch = {k: v.to(device) for k, v in collate_sleep_batch(chunk, pad_id).items()}
            with bridge.prompt_lengths([c["column_len"] for c in chunk]):
                logits = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"],
                               use_cache=False).logits
            loss = masked_ce(logits, batch["labels"])
            (loss / GRAD_ACCUM).backward()
            pending += 1
            if pending == GRAD_ACCUM or b == n_batches - 1:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                pending = 0
                gstep += 1
        val_nll = _val_nll(torch, model, bridge, column, val_enc, pad_id, device)
        history.append(round(val_nll, 6))
        improved = val_nll < (best_nll - 1e-4)
        if improved:
            best_nll, best_epoch, no_improve = val_nll, epoch, 0
            save_column(column_path, column,
                        extra={"epoch": epoch, "val_nll": round(val_nll, 6)})
        else:
            no_improve += 1
        gate = float(column.gate.detach().cpu())
        print(f"STEP train epoch={epoch}/{EPOCHS} val_nll={val_nll:.4f} "
              f"best={best_nll:.4f}(ep{best_epoch}) gate={gate:.4f}", flush=True)
        append_jsonl(log_path, {"event": "val", "epoch": epoch, "step": gstep,
                                "val_nll": round(val_nll, 6), "improved": improved,
                                "gate": gate})
        if val_nll > base_nll:
            print(f"STEP train HARD CAP epoch {epoch}: val_nll above epoch0", flush=True)
            break
        if no_improve >= PATIENCE:
            print(f"STEP train EARLY STOP epoch {epoch}", flush=True)
            break

    bridge.close()
    out = {
        "column_path": str(column_path),
        "n_train": len(train_enc), "n_val": len(val_enc),
        "inner_val_rule": f"held out {INNER_VAL_PER_FUNC} of each slept function's 20 train examples (indices 0 and 10 of id-sorted)",
        "base_val_nll": round(base_nll, 6), "best_val_nll": round(best_nll, 6),
        "best_epoch": best_epoch, "epochs_ran": epochs_ran,
        "val_nll_by_epoch": history,
        "lr": LR, "epochs": EPOCHS, "patience": PATIENCE, "seed": SEED,
        "micro_batch": MICRO_BATCH, "grad_accum": GRAD_ACCUM,
        "loss": "masked CE on answer tokens, decision (first answer) token masked; column delta only at positions >= decision+1",
        "replay_kl": "omitted (no replay pool in CANARY WORLD; column trained on slept functions only)",
    }
    (RUNS / "canary_world_column_train_summary.json").write_text(
        json.dumps(out, indent=2) + "\n")
    return out


def attach_bridge(model, column):
    from b2fix_stage2_column import ColumnBridge
    return ColumnBridge(model, column)


def run_evals(model, tok, pad_id, device, bridge, column, noise_cols,
              rows_by_func, eval_rows, args):
    from phase_b1r5 import read_jsonl
    from phase_b_sleep import append_jsonl
    from sponge_idle_loop import real_generate_batch

    torch, _AM, _AT = _gpu_imports()
    model.eval()
    existing = read_jsonl(ROWS_OUT) if (args.resume and ROWS_OUT.exists()) else []
    if not args.resume and ROWS_OUT.exists():
        ROWS_OUT.unlink()
    all_rows = list(existing)
    done = {(r["method"], r["row_id"]) for r in all_rows}

    method_objs = [("base_zs", None), ("in_context", None), ("prior", None),
                   ("column", column)] + [(f"noise_{s}", c) for s, c in noise_cols]

    for mname, col in method_objs:
        pending = [er for er in eval_rows if (mname, er["row_id"]) not in done]
        total = len(pending)
        if not pending:
            print(f"STEP {mname} resume: all {len(eval_rows)} rows done", flush=True)
            continue
        batchable = mname in ("base_zs", "in_context")
        bs = args.batch_size if batchable else 1
        if col is not None:
            bridge.column = col
            col.eval()
        for start in range(0, total, bs):
            chunk = pending[start:start + bs]
            prompts = [_prompt_for(er, mname, rows_by_func) for er in chunk]
            if mname == "prior":
                raws = [""] * len(chunk)
                preds = [output_prior(example_rows(rows_by_func[er["function_id"]],
                                                  er["is_comp"])) for er in chunk]
            else:
                ctx = bridge.disabled() if col is None else nullcontext()
                with ctx:
                    with torch.no_grad():
                        raws = real_generate_batch(
                            model, tok, device, prompts,
                            max_new_tokens=MAX_NEW_TOKENS, temperature=0.0,
                            stop_after_first_prediction=False)
                preds = [parse_answer(raw) for raw in raws]
            for er, raw, pred in zip(chunk, raws, preds):
                rec = {
                    "method": mname,
                    "row_id": er["row_id"],
                    "function_id": er["function_id"],
                    "family": er["family"],
                    "depth": er["depth"],
                    "is_comp": er["is_comp"],
                    "eval_set": er["eval_set"],
                    "input_expr": er["input_expr"],
                    "canonical_output": er["canonical_output"],
                    "predicted": pred,
                    "raw_tail": (raw or "")[:120],
                    "correct": bool(exact_match(pred, er["canonical_output"])),
                }
                append_jsonl(ROWS_OUT, rec)
                all_rows.append(rec)
                done.add((mname, er["row_id"]))
            if (start // bs) % 25 == 0 or start + bs >= total:
                n_ok = sum(1 for r in all_rows if r["method"] == mname and r["correct"])
                n_tot = sum(1 for r in all_rows if r["method"] == mname)
                print(f"STEP {mname} {min(start + bs, total)}/{total} "
                      f"exact={n_ok}/{n_tot}", flush=True)
        # per-method checkpoint
        ck = {"method": mname,
              "n_done": sum(1 for r in all_rows if r["method"] == mname)}
        (RUNS / f"canary_world_eval_ckpt_{mname}.json").write_text(
            json.dumps(ck, indent=2) + "\n")
    return all_rows


def _prompt_for(er, mname, rows_by_func):
    if mname == "in_context":
        ex = [(r["input_expr"], r["canonical_output"])
              for r in example_rows(rows_by_func[er["function_id"]], er["is_comp"])]
        return build_prompt_text(er["func_code"], er["input_expr"], ex)
    return build_prompt_text(er["func_code"], er["input_expr"])


def _build_eval_rows(rows_by_func):
    out = []
    for fid, frows in rows_by_func.items():
        is_comp = bool(frows[0]["is_comp"])
        split = "comp_heldout" if is_comp else "heldout"
        for r in frows:
            if r["split"] != split:
                continue
            out.append({
                "row_id": r["id"], "function_id": fid, "family": r["family"],
                "depth": int(r["depth"]), "is_comp": is_comp,
                "eval_set": "heldout_comps" if is_comp else "heldout_inputs",
                "func_code": r["func_code"], "input_expr": r["input_expr"],
                "canonical_output": r["canonical_output"],
            })
    out.sort(key=lambda x: x["row_id"])
    return out


def _assemble_summary(all_rows, functions, slept, hold, col_summary,
                      sha_map, args):
    methods = {}
    for m in METHODS:
        methods[m] = {
            "heldout_inputs": _block(all_rows, m, "heldout_inputs", args.n_boot),
            "heldout_comps": _block(all_rows, m, "heldout_comps", args.n_boot),
        }

    smh = {"column": slept_minus_hold(all_rows, "column", slept, hold, args.n_boot),
           "base_zs": slept_minus_hold(all_rows, "base_zs", slept, hold, args.n_boot),
           "heldout_comps": "not applicable: comp functions are never trained, so there is no slept/hold split for them"}
    did = delta_in_delta(all_rows, slept, hold, args.n_boot)

    col_means_hi = func_means(all_rows, "column", "heldout_inputs")
    col_means_hc = func_means(all_rows, "column", "heldout_comps")
    noise_vs = {}
    for s in NOISE_SEEDS:
        nm = f"noise_{s}"
        noise_vs[nm] = {}
        for eset, cm in (("heldout_inputs", col_means_hi),
                         ("heldout_comps", col_means_hc)):
            point, lo, hi = _paired_boot(cm, func_means(all_rows, nm, eset),
                                         args.n_boot)
            noise_vs[nm][eset] = {"column_minus_noise": point, "ci95": [lo, hi]}

    d1_sel = [r for r in all_rows if r["method"] == "column"
              and r["eval_set"] == "heldout_inputs"
              and not r["is_comp"] and r["depth"] == 1]
    d1_exact = _rate(d1_sel)
    gate = gate_check(d1_exact, smh["column"]["diff"], smh["column"]["ci95_function_boot"][0])
    ic_d1 = _rate([r for r in all_rows if r["method"] == "in_context"
                   and r["eval_set"] == "heldout_inputs"
                   and not r["is_comp"] and r["depth"] == 1])
    gate["depth1_in_context_ceiling"] = ic_d1
    gate["depth1_n"] = len(d1_sel)
    gate["in_context_ceiling"] = {
        "heldout_inputs": methods["in_context"]["heldout_inputs"]["exact"],
        "heldout_comps": methods["in_context"]["heldout_comps"]["exact"],
    }
    gate["column_mechanism"] = {
        "heldout_inputs": methods["column"]["heldout_inputs"]["exact"],
        "heldout_comps": methods["column"]["heldout_comps"]["exact"],
    }

    summary = {
        "task": "canary_world_eval",
        "status": "PASS" if gate["pass"] else "FAIL",
        "config": {
            "rank": RANK, "lr": LR, "epochs": EPOCHS, "patience": PATIENCE,
            "seed": SEED, "micro_batch": MICRO_BATCH, "grad_accum": GRAD_ACCUM,
            "noise_seeds": list(NOISE_SEEDS), "n_boot": args.n_boot,
            "max_new_tokens": MAX_NEW_TOKENS,
            "prompt_template": ("Here is a Python function:\\n{func_code}\\n"
                                "{optional examples}\\nWhat does f({input_expr}) return? "
                                "Reply with only the value.\\nANSWER:\\n"),
            "exact_match": "first non-empty line, backticks/ANSWER: stripped, .strip() equality with canonical_output.strip()",
        },
        "data_hashes": sha_map,
        "function_split": {**split_counts(functions, slept, hold),
                           "slept": slept, "hold": hold,
                           "rule": "deterministic stratified half of base functions by (family, depth), seed 42; comp functions never trained"},
        "column_training": col_summary,
        "base_safetensors_sha256": {
            "before": col_summary.get("base_sha_before"),
            "after": col_summary.get("base_sha_after"),
            "unchanged": col_summary.get("base_sha_before") == col_summary.get("base_sha_after"),
        },
        "methods": methods,
        "slept_minus_hold": smh,
        "delta_in_delta": did,
        "column_vs_noise": noise_vs,
        "gate": gate,
        "flips_base_vs_column": flips(all_rows),
        "n_eval_rows": len(all_rows),
    }
    return summary


def write_docs(summary):
    g = summary["gate"]
    sp = summary["function_split"]
    ct = summary["column_training"]
    na = "n/a"
    lines = [
        "# CANARY WORLD eval: gated column vs in-context vs prior",
        "",
        "`canary_world_eval.py` learns a zero-init gated vertical column on half of",
        "the base functions (`slept`) and measures exact match on held-out inputs",
        "and held-out compositions.  Comp functions are never trained.",
        "",
        "## Function split",
        "",
        f"- slept: {sp['n_slept']} base functions; hold: {sp['n_hold']} controls",
        f"- rule: {sp['rule']}",
        "",
        "## Prompt (one template for every method)",
        "",
        "```",
        "Here is a Python function:",
        "{func_code}",
        "{optional examples}   # only for the in-context baseline",
        "What does f({input_expr}) return? Reply with only the value.",
        "ANSWER:",
        "```",
        "- wrapped with `_wrap_chat` from `sponge_idle_loop`.",
        "- in-context baseline inserts the function's 20 train examples",
        "  (`f(input_expr) -> canonical_output`); comp functions use `comp_prompt`.",
        "- column / base / prior use the no-examples template.",
        "",
        "## Column learner",
        "",
        f"- `GatedSideColumn` rank={RANK} (Bottleneck layers, gate) + `ColumnBridge`;",
        "  delta applied only at positions >= decision+1 (decision = first answer token).",
        "- loss: masked CE over answer tokens, decision token masked",
        "  (`mask_decision_labels` + `cl_column_len`).",
        f"- lr={ct.get('lr', na)}, epochs={ct.get('epochs', na)}, "
        f"patience={ct.get('patience', na)}, seed={ct.get('seed', na)},",
        f"  micro_batch={ct.get('micro_batch', na)}, grad_accum={ct.get('grad_accum', na)}.",
        f"- inner val: {ct.get('inner_val_rule', na)}.",
        f"- replay/KL: {ct.get('replay_kl', na)}.",
        f"- val NLL: base {ct.get('base_val_nll', na)} -> best "
        f"{ct.get('best_val_nll', na)} (epoch {ct.get('best_epoch', na)}).",
        f"- resumed column: {ct.get('resumed', False)}",
        f"- base safetensors unchanged: {summary['base_safetensors_sha256']['unchanged']}",
        "",
        "## Methods",
        "",
        "- `base_zs`: base model, column OFF, no examples.",
        "- `in_context`: base model, column OFF, 20 train examples in the prompt (ceiling).",
        "- `prior`: most frequent train output of the function.",
        "- `column`: trained column ON, no examples.",
        "- `noise_1000..1002`: random-init same architecture.",
        "",
        "## Exact match",
        "",
        "| method | held-out inputs | held-out comps |",
        "|---|---|---|",
    ]
    for m in METHODS:
        hi = summary["methods"][m]["heldout_inputs"]["exact"]
        hc = summary["methods"][m]["heldout_comps"]["exact"]
        fmt = lambda v: "n/a" if v is None else f"{100 * v:.1f}%"  # noqa: E731
        lines.append(f"| {m} | {fmt(hi)} | {fmt(hc)} |")
    smh = summary["slept_minus_hold"]["column"]
    lines += [
        "",
        "## Slept minus hold (column ON, held-out inputs)",
        "",
        f"- slept {smh['slept_exact']:.3f} - hold {smh['hold_exact']:.3f} = "
        f"**{smh['diff']:+.3f}**  95% CI "
        f"[{smh['ci95_function_boot'][0]}, {smh['ci95_function_boot'][1]}] "
        f"(function-cluster bootstrap, n_boot={summary['config']['n_boot']})",
        "- held-out compositions: slept/hold not applicable (comp functions are",
        "  never trained); column exact and column-vs-noise CIs are still bootstrapped there.",
        "",
        "## Gate (mechanism check)",
        "",
        f"- column exact depth-1 held-out inputs: {g['depth1_column_exact']} "
        f"(>= {g['depth1_threshold']}) -> {'PASS' if g['depth1_pass'] else 'FAIL'}",
        f"  (in-context ceiling depth-1: {g['depth1_in_context_ceiling']})",
        f"- slept-minus-hold {g['slept_minus_hold']:+.3f} "
        f"(>= {g['smh_threshold']} and CI lo > 0, lo={g['slept_minus_hold_ci95_lo']}) "
        f"-> {'PASS' if g['smh_pass'] else 'FAIL'}",
        f"- **GATE: {'PASS' if g['pass'] else 'FAIL'}**",
        "",
        "## Caveats",
        "",
        "- no replay pool / KL in this world: the column is trained on slept",
        "  functions only, so forgetting controls are the hold functions.",
        "- column/noise generation runs batch size 1: `ColumnBridge` derives the",
        "  position mask from the prefill length, which is exact only without",
        "  left padding; base / in-context / prior are batched.",
        "- `max_new_tokens=16`: long canonical outputs may be truncated.",
        "- exact match trims whitespace, so leading/trailing spaces in string",
        "  outputs are not penalised.",
        "",
    ]
    DOC_OUT.write_text("\n".join(lines))


def main_gpu(args):
    from phase_b1r5 import base_safetensors_sha256
    from b2fix_stage2_column import build_column_for_model, load_column_state, randomize_column

    torch, _AM, _AT = _gpu_imports()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"STEP start device={device}", flush=True)

    sha_map = verify_hashes()
    functions, rows = load_world()
    rows_by_func = group_by_function(rows)
    slept, hold = function_split(functions)
    print(f"STEP split slept={len(slept)} hold={len(hold)} "
          f"comp={sum(1 for f in functions if f.get('is_comp'))}", flush=True)

    model, tok, pad_id = load_base(device)
    base_sha_before = base_safetensors_sha256()

    column = build_column_for_model(model, rank=RANK, device=device)
    if args.resume and COLUMN_PATH.exists():
        load_column_state(COLUMN_PATH, column)
        prev_path = RUNS / "canary_world_column_train_summary.json"
        prev = json.loads(prev_path.read_text()) if prev_path.exists() else {}
        col_summary = {**prev, "column_path": str(COLUMN_PATH), "resumed": True,
                       "base_sha_before": base_sha_before,
                       "base_sha_after": base_sha_before}
        print(f"STEP resume: loaded column from {COLUMN_PATH}", flush=True)
    else:
        train_rows, val_rows = [], []
        for fid in slept:
            ex = sorted(example_rows(rows_by_func[fid], False), key=lambda r: r["id"])
            for k, r in enumerate(ex):
                (val_rows if k in (0, 10) else train_rows).append(r)
        col_summary = train_column(model, tok, pad_id, device, train_rows, val_rows,
                                   COLUMN_PATH)
        col_summary["base_sha_before"] = base_sha_before
        col_summary["base_sha_after"] = base_safetensors_sha256()
        if col_summary["base_sha_before"] != col_summary["base_sha_after"]:
            raise RuntimeError("base model safetensors changed during column training")
        print(f"STEP column saved {COLUMN_PATH} "
              f"base_sha_unchanged={col_summary['base_sha_before'] == col_summary['base_sha_after']}",
              flush=True)

    noise_cols = []
    for s in NOISE_SEEDS:
        c = build_column_for_model(model, rank=RANK, device=device)
        randomize_column(c, s)
        c.eval()
        noise_cols.append((s, c))

    bridge = attach_bridge(model, column)
    eval_rows = _build_eval_rows(rows_by_func)
    all_rows = run_evals(model, tok, pad_id, device, bridge, column, noise_cols,
                         rows_by_func, eval_rows, args)
    bridge.close()

    summary = _assemble_summary(all_rows, functions, slept, hold, col_summary,
                                sha_map, args)
    SUMMARY_OUT.write_text(json.dumps(summary, indent=2) + "\n")
    write_docs(summary)
    g = summary["gate"]
    print(f"STEP done gate={'PASS' if g['pass'] else 'FAIL'} "
          f"depth1_col={g['depth1_column_exact']} smh={g['slept_minus_hold']} "
          f"smh_lo={g['slept_minus_hold_ci95_lo']}", flush=True)
    return 0


# ============================================================================
# CPU dry-run
# ============================================================================

def run_dry_run() -> int:
    fams = ["string", "arith", "list"]
    funcs = [{"id": f"b{i}", "family": fams[i % 3], "depth": 1 + i % 3, "is_comp": False}
             for i in range(12)]
    funcs += [{"id": f"c{i}", "family": fams[i % 3], "depth": 2, "is_comp": True}
              for i in range(2)]

    slept, hold = function_split(funcs)
    assert set(slept).isdisjoint(hold), "slept/hold overlap"
    assert not (set(slept) | set(hold)) & {"c0", "c1"}, "comp leaked into split"
    assert len(slept) + len(hold) == 12, "base functions lost"
    assert abs(len(slept) - len(hold)) <= 1, "split not balanced"
    assert function_split(funcs) == (slept, hold), "split not deterministic"
    print(f"PASS split deterministic/disjoint/balanced slept={len(slept)} hold={len(hold)}")

    p = build_prompt_text("def f(x):\n    return x", "'a'")
    assert "def f(x):" in p and "f('a')" in p and "Examples:" not in p
    assert p.endswith("ANSWER:")
    ex = [("1", "2"), ("3", "4")]
    p2 = build_prompt_text("def f(x):\n    return x", "5", ex)
    assert "Examples:" in p2 and "f(1) -> 2" in p2 and "f(3) -> 4" in p2
    print("PASS prompt template (with/without examples)")

    rows = [{"id": f"t{j:02d}", "function_id": "b0", "split": "train",
             "input_expr": str(j), "canonical_output": str(j)} for j in range(20)]
    rows.append({"id": "h0", "function_id": "b0", "split": "heldout",
                 "input_expr": "x", "canonical_output": "y"})
    exs = example_rows(rows, False)
    assert len(exs) == 20, "in-context examples != 20"
    assert "Examples:" in build_prompt_text("def f(x):\n    return x", "x",
                                           [(r["input_expr"], r["canonical_output"]) for r in exs])
    print("PASS in-context prompt has 20 train examples")

    assert output_prior(rows) == "0", "prior should be most frequent (all tied -> first)"
    assert output_prior([{"canonical_output": "a"}, {"canonical_output": "b"},
                         {"canonical_output": "b"}]) == "b"
    print("PASS output prior")

    assert parse_answer("ANSWER: foo\nbar") == "foo"
    assert parse_answer("  `baz`  ") == "baz"
    assert parse_answer("") == ""
    assert exact_match(" foo ", "foo") and not exact_match("foo", "bar")
    print("PASS parse/trim + exact match")

    er = []
    for gi, group in enumerate((slept, hold)):
        for i, f in enumerate(group):
            for k in range(3):
                ok = (k <= (1 + i % 2)) if gi == 0 else (k < (i % 2))
                er.append({"method": "column", "function_id": f,
                           "eval_set": "heldout_inputs", "correct": bool(ok),
                           "family": "string", "depth": 1, "is_comp": False,
                           "row_id": f"{f}:{k}"})
    smh = slept_minus_hold(er, "column", slept, hold, n_boot=200, seed=42)
    cm = func_means(er, "column", "heldout_inputs")
    manual = _mean([cm[f] for f in slept]) - _mean([cm[f] for f in hold])
    assert abs(smh["diff"] - manual) < 1e-12, smh["diff"]
    lo, hi = smh["ci95_function_boot"]
    assert lo is not None and lo <= smh["diff"] <= hi + 1e-12, (lo, smh["diff"], hi)
    assert hi > lo, "bootstrap CI should be non-degenerate"
    print(f"PASS slept-minus-hold + function-cluster bootstrap "
          f"(diff={smh['diff']:+.3f} CI=[{lo:.3f}, {hi:.3f}])")

    g_pass = gate_check(0.80, 0.40, 0.10)
    g_d1 = gate_check(0.50, 0.40, 0.10)
    g_ci = gate_check(0.80, 0.40, -0.10)
    g_low = gate_check(0.80, 0.20, 0.05)
    assert g_pass["pass"] and not g_d1["pass"] and not g_ci["pass"] and not g_low["pass"]
    print("PASS gate logic (pass + 3 fail modes)")

    er_did = []
    for gi, group in enumerate((slept, hold)):
        for i, f in enumerate(group):
            for k in range(3):
                col_ok = k < ((2 if i % 2 == 0 else 1) if gi == 0 else 1)
                base_ok = k < 1
                for m, ok in (("column", col_ok), ("base_zs", base_ok)):
                    er_did.append({"method": m, "function_id": f,
                                   "eval_set": "heldout_inputs", "correct": bool(ok),
                                   "family": "string", "depth": 1,
                                   "is_comp": False, "row_id": f"{f}:{k}"})
    did = delta_in_delta(er_did, slept, hold, n_boot=200, seed=42)
    lo, hi = did["ci95_function_boot"]
    assert lo is not None and lo <= did["did"] <= hi + 1e-12
    print(f"PASS delta-in-delta (did={did['did']:+.3f} CI=[{lo:.3f}, {hi:.3f}])")

    print("DRY-RUN PASS")
    return 0


# ============================================================================
# CLI
# ============================================================================

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="synthetic CPU tests (no data, no model; writes nothing)")
    ap.add_argument("--resume", action="store_true",
                    help="skip eval rows already in runs/canary_world_eval_rows.jsonl and reuse a saved column")
    ap.add_argument("--device", default=None)
    ap.add_argument("--batch-size", type=int, default=8,
                    help="batch size for base/in-context/prior generation")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args(argv)
    if args.dry_run:
        return run_dry_run()
    return main_gpu(args)


if __name__ == "__main__":
    sys.exit(main())
