"""B2 REPAIR Step 1: pack_frame ablation (r16, lr 5e-5, scale 1.0).

Compares on the SAME 20 OUT train rows:
  (a) current ERR data (20 library_error), kl_w=2.0
  (b1) 10 malformed_call + 10 library_error, kl_w=2.0
  (b2) 10 malformed_call + 10 library_error, kl_w=5.0
Evaluates on dev (phase_b2_soak_fresh_probes + phase_b2_soak_fresh_retention)
with greedy exact and NLL margin, split by OUT / library_error / malformed_call.
"""

from __future__ import annotations

import gc
import json
import random
import subprocess
from pathlib import Path

from phase_b1r4 import ADAPTERS_DIR, DEFAULT_MODEL, RUNS, load_model
from phase_b1r5 import base_safetensors_sha256, eval_predict_set, normalized_code_key, read_jsonl
from phase_b1r6 import _load_adapter_model
from phase_b2_sleep import (
    ensure_pool,
    precompute_base_logits,
    select_replay,
    train_b2_cycle,
)

DOCS = Path(__file__).resolve().parent / "docs"
PREFIX = "phase_b2_r1_ablation"


def _mem_check() -> None:
    out = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout
    line = next((l for l in out.splitlines() if l.lower().startswith("mem:")), "")
    avail = int(line.split()[6]) if line else 0
    print(f"MEM free -m available={avail}MiB", flush=True)
    if (Path(__file__).resolve().parents[2] / "LOWMEM").exists():
        raise SystemExit("LOWMEM marker present: abort")
    if avail < 3000:
        raise SystemExit(f"Not enough RAM: {avail}MiB available (<3000)")


def _complete(path: Path, n: int) -> bool:
    return path.exists() and len(read_jsonl(path)) == n


def _dev_sets() -> tuple[list[dict], list[dict]]:
    pr = [r for r in read_jsonl(RUNS / "phase_b2_soak_fresh_probes.jsonl") if r["topic"] == "pack_frame"]
    ret = [r for r in read_jsonl(RUNS / "phase_b2_soak_fresh_retention.jsonl") if r["topic"] == "pack_frame"]
    return pr, ret


def _build_train_variants(dev_pr: list[dict], dev_ret: list[dict]):
    r5_tr = [r for r in read_jsonl(RUNS / "phase_b1r5_train_data.jsonl") if r["topic"] == "pack_frame"]
    out_rows = [r for r in r5_tr if not str(r["canonical_output"]).startswith("ERR:")]
    lib_rows = [r for r in r5_tr if str(r["canonical_output"]).startswith("ERR:")]
    assert len(out_rows) == 20 and len(lib_rows) == 20, (len(out_rows), len(lib_rows))

    forb = set()
    for fn in (
        "phase_b1r6_probes.jsonl",
        "phase_b1r5_probes.jsonl",
        "phase_b1r2_retention_heldout.jsonl",
        "phase_b2_soak_fresh_probes.jsonl",
        "phase_b2_soak_fresh_retention.jsonl",
    ):
        for r in read_jsonl(RUNS / fn):
            for f in ("code", "parent_code"):
                if r.get(f):
                    forb.add(normalized_code_key(r[f]))
    for r in dev_pr + dev_ret:
        for f in ("code", "parent_code"):
            if r.get(f):
                forb.add(normalized_code_key(r[f]))

    cands = [
        c for c in read_jsonl(RUNS / "phase_b1r5_candidates.jsonl")
        if c.get("accepted") and c["topic"] == "pack_frame" and c.get("error_class") == "malformed_call"
    ]
    mal_pool = []
    seen_p = set()
    for c in cands:
        ck = normalized_code_key(c["code"])
        pk = normalized_code_key(c["parent_code"])
        if ck in forb or pk in forb or pk in seen_p:
            continue
        seen_p.add(pk)
        mal_pool.append(c)
    assert len(mal_pool) >= 10, f"need >=10 malformed_call cands, got {len(mal_pool)}"
    rng = random.Random(42)
    rng.shuffle(mal_pool)
    mal_10 = mal_pool[:10]
    lib_10 = lib_rows[:10]

    train_a = list(out_rows) + list(lib_rows)
    train_b = list(out_rows) + list(lib_10) + list(mal_10)
    return train_a, train_b


def _split_metrics(rows_meta: list[dict], eval_rows: list[dict], base_eval: list[dict]) -> dict:
    buckets: dict[str, list[tuple[dict, dict]]] = {"OUT": [], "library_error": [], "malformed_call": []}
    for m, ev, bv in zip(rows_meta, eval_rows, base_eval):
        out_str = str(m.get("canonical_output") or m.get("actual") or "")
        if not out_str.startswith("ERR:"):
            k = "OUT"
        else:
            ec = m.get("error_class")
            k = ec if ec in ("library_error", "malformed_call") else "malformed_call"
        buckets[k].append((ev, bv))
    res = {}
    for k, pairs in buckets.items():
        if not pairs:
            res[k] = {"n": 0, "exact": 0, "base_exact": 0, "dnll": 0.0, "err_to_out": 0}
            continue
        n = len(pairs)
        ex = sum(1 for e, _ in pairs if e["exact_match"])
        bex = sum(1 for _, b in pairs if b["exact_match"])
        dnll = sum(float(e["nll"]) - float(b["nll"]) for e, b in pairs) / n
        e2o = sum(
            1 for e, _ in pairs
            if str(e.get("actual", "")).startswith("ERR:") and str(e.get("predicted", "")).startswith("OUT:")
        )
        res[k] = {"n": n, "exact": ex, "base_exact": bex, "dnll": round(dnll, 4), "err_to_out": e2o}
    tot_n = len(eval_rows)
    res["ALL"] = {
        "n": tot_n,
        "exact": sum(1 for e in eval_rows if e["exact_match"]),
        "base_exact": sum(1 for b in base_eval if b["exact_match"]),
        "dnll": round(sum(float(e["nll"]) - float(b["nll"]) for e, b in zip(eval_rows, base_eval)) / max(1, tot_n), 4),
    }
    return res


def main(device: str = "cuda") -> None:
    import torch

    _mem_check()
    sha_before = base_safetensors_sha256()

    dev_pr, dev_ret = _dev_sets()
    train_a, train_b = _build_train_variants(dev_pr, dev_ret)
    val_rows = [r for r in read_jsonl(RUNS / "phase_b1r5_probes.jsonl") if r["topic"] == "pack_frame"]

    pool = ensure_pool(device, resume=True)
    man = precompute_base_logits(pool, prefix="phase_b2", device=device, out_dir=RUNS, resume=True)
    logit_paths = man["logit_paths"]
    rep_idx = select_replay(pool, "pack_frame", 40, random.Random(1000))
    rep_rows = [pool[i] for i in rep_idx]
    rep_logits = [logit_paths[i] for i in rep_idx]

    # Base eval on dev_pr and dev_ret
    base_pr_p = RUNS / f"{PREFIX}_base_pr.jsonl"
    base_ret_p = RUNS / f"{PREFIX}_base_ret.jsonl"
    if not (base_pr_p.exists() and base_ret_p.exists()):
        bm, bt = load_model(DEFAULT_MODEL, device)
        base_pr = eval_predict_set(bm, bt, device, dev_pr, base_pr_p, label="r1_base_pr", batch_size=8, resume=False)
        base_ret = eval_predict_set(bm, bt, device, dev_ret, base_ret_p, label="r1_base_ret", batch_size=8, resume=False)
        del bm, bt
        gc.collect()
        torch.cuda.empty_cache()
    else:
        base_pr = read_jsonl(base_pr_p)
        base_ret = read_jsonl(base_ret_p)

    configs = [
        ("a_lib_kl2", train_a, 2.0),
        ("b_mix_kl2", train_b, 2.0),
        ("b_mix_kl5", train_b, 5.0),
    ]
    results = {}
    for i, (name, tr_rows, kl_w) in enumerate(configs, 1):
        adir = ADAPTERS_DIR / f"{PREFIX}_{name}"
        summary_p = RUNS / f"{PREFIX}_{name}_train_summary.json"
        pr_p = RUNS / f"{PREFIX}_{name}_pr.jsonl"
        ret_p = RUNS / f"{PREFIX}_{name}_ret.jsonl"
        result_p = RUNS / f"{PREFIX}_{name}_result.json"

        if result_p.exists():
            results[name] = json.loads(result_p.read_text())
            print(f"STEP {i}/{len(configs)} {name}: already done, skipping", flush=True)
            continue

        _mem_check()
        if summary_p.exists() and adir.exists():
            print(f"STEP {i}/{len(configs)} {name}: train already saved, skipping train", flush=True)
        else:
            print(f"STEP {i}/{len(configs)} {name}: training (kl_w={kl_w})", flush=True)
            train_b2_cycle(
                tr_rows, val_rows, rep_rows, rep_logits, adir, None,
                RUNS / f"{PREFIX}_{name}_train_log.jsonl",
                summary_p,
                unit=name, device=device, epochs=4, lr=5e-5, lora_r=16, lora_alpha=32,
                patience=2, seed=42, ce_replay_w=2.0, kl_w=kl_w,
            )
            gc.collect()
            torch.cuda.empty_cache()

        if _complete(pr_p, len(dev_pr)) and _complete(ret_p, len(dev_ret)):
            ev_pr = read_jsonl(pr_p)
            ev_ret = read_jsonl(ret_p)
            print(f"STEP {i}/{len(configs)} {name}: eval already saved, skipping eval", flush=True)
        else:
            model, tok = _load_adapter_model(adir, device)
            ev_pr = eval_predict_set(model, tok, device, dev_pr, pr_p, label=f"{name}_pr", batch_size=8, resume=True)
            ev_ret = eval_predict_set(model, tok, device, dev_ret, ret_p, label=f"{name}_ret", batch_size=8, resume=True)
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()

        sha_after = base_safetensors_sha256()
        assert sha_after == sha_before, f"base SHA changed during {name}"
        results[name] = {
            "dev_probes": _split_metrics(dev_pr, ev_pr, base_pr),
            "dev_ret": _split_metrics(dev_ret, ev_ret, base_ret),
            "sha_ok": sha_after == sha_before,
        }
        result_p.write_text(json.dumps(results[name], indent=2))

    (RUNS / f"{PREFIX}_summary.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
