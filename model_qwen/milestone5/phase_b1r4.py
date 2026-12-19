"""Phase B1 round 4 (n354): routed adapters.

Steps: 1 NLL-margin on b1diag adapters (stored per-row NLL, no GPU),
2 one fresh LoRA per chapter (grid_query/pack_frame/vault_ledger/wire_log)
  on that chapter's balanced phase_b1r3_new data, r16 lr5e-5 lam=2,
  4 epochs max with early stop, KL replay reusing the b1r3 base-logit cache,
3 eval each adapter ON its chapter big probes and the full adapter x dataset
  matrix (big80/retention150/control24); adapter OFF = plain base, verified
  against stored diag null/before rows with the same eval code,
4 router check with the existing ProtoKeyRouter (milestone4) on base-Qwen
  turn embeddings of routing_text(code), purity-style column->chapter naming,
5 report.

Base SHA is checked before and after every Sleep (train_sleep_kl call).
All outputs are phase_b1r4_*; earlier rounds' files are never touched.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
M4 = HERE.parent / "milestone4_gate1"
if str(M4) not in sys.path:
    sys.path.insert(0, str(M4))

from phase_b_sleep import (  # noqa: E402
    DEFAULT_EXAMPLES_PATH,
    DEFAULT_MODEL,
    DEFAULT_RUNS_DIR,
    append_jsonl,
    base_safetensors_sha256,
    eval_predict_set,
    load_example_calls,
    read_jsonl,
    write_jsonl,
)
from phase_b1r2 import _stratified_split_exact_n, output_kind  # noqa: E402
from phase_b1r3 import (  # noqa: E402
    _balanced_indices,
    prepare_b1r3_sleep_data,
    train_sleep_kl,
)
from sponge_idle_loop import load_model  # noqa: E402

PREFIX = "phase_b1r4"
CHAPTERS = ["grid_query", "pack_frame", "vault_ledger", "wire_log"]
ADAPTERS_DIR = HERE / "adapters"
DOCS_DIR = HERE / "docs"
RUNS = DEFAULT_RUNS_DIR


def _rate(rows: Sequence[dict]) -> dict:
    n = len(rows)
    ex = sum(1 for r in rows if r.get("exact_match"))
    return {"n": n, "exact": ex, "rate": round(ex / n, 4) if n else 0.0}


def _pp(a: float, b: float) -> float:
    return round(100.0 * (a - b), 2)


# ---------------------------------------------------------------------------
# Step 1: NLL margin from stored per-row NLL (diag eval already stores nll)
# ---------------------------------------------------------------------------

def step_nll() -> Path:
    tags = [
        ("base", "phase_b1diag_null_retention.jsonl"),
        ("l0", "phase_b1diag_l0_after_retention.jsonl"),
        ("l05", "phase_b1diag_l05_after_retention.jsonl"),
        ("l2", "phase_b1diag_l2_after_retention.jsonl"),
        ("l10", "phase_b1diag_l10_after_retention.jsonl"),
        ("l50", "phase_b1diag_l50_after_retention.jsonl"),
        ("rand0", "phase_b1diag_rand0_after_retention.jsonl"),
        ("rand1", "phase_b1diag_rand1_after_retention.jsonl"),
        ("rand2", "phase_b1diag_rand2_after_retention.jsonl"),
    ]
    loaded: dict[str, dict[int, dict]] = {}
    for tag, fname in tags:
        rows = read_jsonl(RUNS / fname)
        assert rows and all("nll" in r for r in rows), f"{fname}: missing per-row nll"
        loaded[tag] = {int(r["idx"]): r for r in rows}
    base = loaded["base"]
    for tag, _ in tags:
        assert set(loaded[tag]) == set(base), f"{tag}: idx set != base"
        for i, r in loaded[tag].items():
            assert r["code"] == base[i]["code"] and r["actual"] == base[i]["actual"], (
                f"{tag} idx {i}: row mismatch vs base"
            )

    retention_src = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    eval_sets = json.loads((RUNS / "phase_b1r3_eval_sets.json").read_text(encoding="utf-8"))
    bal_idx = set(_balanced_indices(eval_sets, "retention", retention_src))
    assert len(bal_idx) == 84, bal_idx

    def subset(idxs, kind=None, balanced=False):
        out = []
        for i in sorted(idxs):
            if balanced and i not in bal_idx:
                continue
            r = base[i]
            if kind and output_kind(r["actual"]) != kind:
                continue
            out.append(i)
        return out

    subsets = [
        ("all150", subset(base.keys())),
        ("balanced84", subset(base.keys(), balanced=True)),
        ("all_ERR", subset(base.keys(), "ERR")),
        ("all_OUT", subset(base.keys(), "OUT")),
        ("bal_ERR", subset(base.keys(), "ERR", balanced=True)),
        ("bal_OUT", subset(base.keys(), "OUT", balanced=True)),
    ]
    out_path = RUNS / f"{PREFIX}_nll_margin.jsonl"
    lines = []
    print(f"STEP 1 nll-margin: retention n=150 balanced={len(bal_idx)}", flush=True)
    for tag, _ in tags:
        rows_by_idx = loaded[tag]
        for sname, idxs in subsets:
            b_nll = sum(base[i]["nll"] for i in idxs) / len(idxs)
            a_nll = sum(rows_by_idx[i]["nll"] for i in idxs) / len(idxs)
            b_ex = sum(1 for i in idxs if base[i]["exact_match"]) / len(idxs)
            a_ex = sum(1 for i in idxs if rows_by_idx[i]["exact_match"]) / len(idxs)
            rec = {
                "tag": tag,
                "subset": sname,
                "n": len(idxs),
                "mean_nll_base": round(b_nll, 6),
                "mean_nll_adapter": round(a_nll, 6),
                "delta_nll_vs_base": round(a_nll - b_nll, 6),
                "exact_base": round(b_ex, 4),
                "exact_adapter": round(a_ex, 4),
                "exact_drop_pp": _pp(b_ex, a_ex),
                "source": "stored per-row nll in phase_b1diag_*_after_retention.jsonl (teacher-forced, eval_predict_set)",
            }
            lines.append(rec)
            print(
                f"  SUBSTEP {tag} {sname} n={len(idxs)} nll {b_nll:.4f}->{a_nll:.4f} "
                f"delta={a_nll - b_nll:+.4f} exact {b_ex:.3f}->{a_ex:.3f}",
                flush=True,
            )
    write_jsonl(out_path, lines)
    print(f"STEP 1 DONE wrote {out_path} ({len(lines)} lines)", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Step 2: per-chapter adapters
# ---------------------------------------------------------------------------

def step_train(chapters: Sequence[str] = CHAPTERS, device: str = "cuda") -> Path:
    out_jsonl = RUNS / f"{PREFIX}_train.jsonl"
    done = {}
    if out_jsonl.exists():
        done = {r["chapter"]: r for r in read_jsonl(out_jsonl)}

    data = prepare_b1r3_sleep_data(runs_dir=RUNS, seed=42)
    replay_rows = data["replay_rows"]
    manifest = json.loads((RUNS / "phase_b1r3_base_logits" / "manifest.json").read_text(encoding="utf-8"))
    logit_paths = [str(p) for p in manifest["logit_paths"]]
    assert len(logit_paths) == len(replay_rows) == 268, (len(logit_paths), len(replay_rows))
    new_rows = data["new_rows"]

    sha_initial = base_safetensors_sha256()
    print(f"STEP 2 base SHA initial: {json.dumps(sha_initial, sort_keys=True)}", flush=True)

    for ci, chapter in enumerate(chapters, 1):
        if chapter in done:
            print(f"STEP train {ci}/{len(chapters)} {chapter}: already in {out_jsonl.name}, skipping", flush=True)
            continue
        rows_c = [r for r in new_rows if r.get("topic") == chapter]
        kinds = Counter(output_kind(r["canonical_output"]) for r in rows_c)
        assert kinds.get("OUT", 0) == kinds.get("ERR", 0) and kinds["OUT"] > 0, (chapter, kinds)
        n_val = max(1, int(round(len(rows_c) * 0.10)))
        val_rows, train_rows = _stratified_split_exact_n(rows_c, n_val, seed=42)
        replay_c = list(replay_rows[: len(rows_c)])
        logits_c = logit_paths[: len(rows_c)]

        sha_before = base_safetensors_sha256()
        assert sha_before == sha_initial, f"SHA mismatch before {chapter}"
        print(
            f"STEP train {ci}/{len(chapters)} {chapter}: n={len(rows_c)} OUT={kinds['OUT']} ERR={kinds['ERR']} "
            f"train={len(train_rows)} val={len(val_rows)} replay={len(replay_c)} (first-N of b1r3 seed42 replay, "
            f"aligned b1r3 base logits) r16 lr5e-5 lam=2.0 epochs<=4 patience=2",
            flush=True,
        )
        adapter_dir = ADAPTERS_DIR / f"{PREFIX}_{chapter}"
        ts = train_sleep_kl(
            train_new_rows=train_rows,
            val_new_rows=val_rows,
            replay_rows=replay_c,
            base_logit_paths=logits_c,
            adapter_dir=adapter_dir,
            log_jsonl=RUNS / f"{PREFIX}_{chapter}_train_log.jsonl",
            summary_json=RUNS / f"{PREFIX}_{chapter}_train_summary.json",
            lam=2.0,
            device=device,
            epochs=4,
            lr=5e-5,
            lora_r=16,
            lora_alpha=32,
            patience=2,
            seed=42,
        )
        sha_after = base_safetensors_sha256()
        sha_ok = sha_after == sha_initial
        rec = {
            "chapter": chapter,
            "n": len(rows_c),
            "OUT": kinds["OUT"],
            "ERR": kinds["ERR"],
            "n_train_new": len(train_rows),
            "n_val_new": len(val_rows),
            "n_replay": len(replay_c),
            "replay_note": "first-N rows of prepare_b1r3_sleep_data seed42 replay sample, b1r3 cached base logits",
            "lam": 2.0, "lr": 5e-5, "lora_r": 16, "lora_alpha": 32, "epochs_max": 4,
            "best_epoch": ts["best_epoch"],
            "epochs_ran": ts["epochs_ran"],
            "stopped_early": ts["stopped_early"],
            "best_val_loss": ts["best_val_loss"],
            "peak_vram_mib": ts["peak_vram_mib"],
            "adapter_dir": str(adapter_dir),
            "sha_before": sha_before,
            "sha_after": sha_after,
            "sha_ok": sha_ok,
        }
        assert sha_ok, f"BASE SHA CHANGED after {chapter}"
        append_jsonl(out_jsonl, rec)
        print(f"  SUBSTEP {chapter} DONE best_epoch={ts['best_epoch']} epochs_ran={ts['epochs_ran']} sha_ok={sha_ok}", flush=True)
    print(f"STEP 2 DONE {out_jsonl}", flush=True)
    return out_jsonl


# ---------------------------------------------------------------------------
# Step 3: eval matrix. OFF (base) run first and checked vs stored diag rows.
# ---------------------------------------------------------------------------

DATASETS = {
    "bigprobes": "phase_b1diag_probes_big.jsonl",
    "retention": "phase_b1r2_retention_heldout.jsonl",
    "control": "phase_b1r2_control_probes_frozen.jsonl",
}


def _eval_unit(unit: str, adapter_path: Optional[str], device: str) -> dict:
    import torch

    summary_path = RUNS / f"{PREFIX}_eval_summary.jsonl"
    done = {r["unit"]: r for r in read_jsonl(summary_path)} if summary_path.exists() else {}
    if unit in done:
        print(f"  SUBSTEP eval {unit}: already in summary, checking row counts", flush=True)
        ok = True
        for ds, fname in DATASETS.items():
            want = len(read_jsonl(RUNS / fname))
            got_path = RUNS / f"{PREFIX}_{unit}_{ds}.jsonl"
            if not got_path.exists() or len(read_jsonl(got_path)) != want:
                ok = False
        if ok:
            return done[unit]

    calls = load_example_calls(Path(DEFAULT_EXAMPLES_PATH))
    model, tok = load_model(DEFAULT_MODEL, device)
    if adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    rec: dict = {"unit": unit, "adapter_path": adapter_path, "sets": {}}
    for ds, fname in DATASETS.items():
        rows = read_jsonl(RUNS / fname)
        out = RUNS / f"{PREFIX}_{unit}_{ds}.jsonl"
        res = eval_predict_set(
            model, tok, device, rows, out,
            label=f"{unit}_{ds}", batch_size=8, resume=True,
            calls_by_topic=calls if ds == "bigprobes" else None,
        )
        assert len(res) == len(rows), (unit, ds, len(res), len(rows))
        rec["sets"][ds] = _rate(res)
        print(f"  SUBSTEP eval {unit}/{ds}: {_rate(res)}", flush=True)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        rec["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if unit not in done:
        append_jsonl(summary_path, rec)
    return rec


def _null_check() -> dict:
    pairs = [
        ("retention", RUNS / f"{PREFIX}_base_retention.jsonl", RUNS / "phase_b1diag_null_retention.jsonl"),
        ("bigprobes", RUNS / f"{PREFIX}_base_bigprobes.jsonl", RUNS / "phase_b1diag_bigprobe_before.jsonl"),
    ]
    out: dict = {}
    for name, mine_path, ref_path in pairs:
        mine = {int(r["idx"]): r for r in read_jsonl(mine_path)}
        ref = {int(r["idx"]): r for r in read_jsonl(ref_path)}
        assert set(mine) == set(ref), (name, len(mine), len(ref))
        pred_mismatch = sum(1 for i in mine if mine[i]["predicted"] != ref[i]["predicted"])
        exact_mismatch = sum(1 for i in mine if bool(mine[i]["exact_match"]) != bool(ref[i]["exact_match"]))
        out[name] = {
            "n": len(mine),
            "predicted_mismatch_vs_diag_base": pred_mismatch,
            "exact_mismatch_vs_diag_base": exact_mismatch,
            "ref_file": str(ref_path),
            "mine_file": str(mine_path),
        }
    total_mismatch = sum(v["predicted_mismatch_vs_diag_base"] for v in out.values())
    out["total_predicted_mismatch"] = total_mismatch
    out["pass_equal_base"] = total_mismatch == 0
    (RUNS / f"{PREFIX}_nullcheck.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def step_eval(device: str = "cuda") -> Path:
    print("STEP 3 eval base (OFF path) first; null check vs stored diag base rows must be exact", flush=True)
    _eval_unit("base", None, device)
    nc = _null_check()
    print(f"  SUBSTEP nullcheck: {json.dumps(nc, sort_keys=True)}", flush=True)
    if not nc["pass_equal_base"]:
        raise SystemExit(f"STOP: adapter-OFF base does not equal stored base exactly: {nc}")
    for ci, chapter in enumerate(CHAPTERS, 1):
        print(f"STEP 3 eval adapter {chapter} ({ci}/{len(CHAPTERS)}) on bigprobes+retention+control", flush=True)
        _eval_unit(chapter, str(ADAPTERS_DIR / f"{PREFIX}_{chapter}"), device)
    print("STEP 3 DONE", flush=True)
    return RUNS / f"{PREFIX}_nullcheck.json"


# ---------------------------------------------------------------------------
# Step 4: prototype router (existing ProtoKeyRouter on base-Qwen embeddings)
# ---------------------------------------------------------------------------

def _run_router(embs, labels):
    """Replicates m5_sponge_loop.router_purity_offline loop exactly."""
    from proto_router import ProtoKeyRouter

    import torch

    router = ProtoKeyRouter(int(embs[0].shape[0]), m_keys=2, tau_novel=0.3)
    assignments, cosines = [], []
    next_col = 1
    for emb in embs:
        route = router.route(emb)
        cosines.append(route.cosine)
        if route.column == 0:
            col = next_col
            next_col += 1
            router.init_col(col, torch.stack([emb] * router.m_keys))
        else:
            col = route.column
            router.observe(col, emb)
        assignments.append(col)
    by_col: dict[int, Counter] = defaultdict(Counter)
    for col, lab in zip(assignments, labels):
        by_col[col][lab] += 1
    col_to_chapter = {
        col: sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0] for col, c in by_col.items()
    }
    correct = sum(c.most_common(1)[0][1] for c in by_col.values())
    return router, assignments, cosines, col_to_chapter, correct


def step_router(device: str = "cuda") -> Path:
    import torch
    from m4_cls_loop import turn_embedding
    from m5_code_bench import routing_text

    big = read_jsonl(RUNS / "phase_b1diag_probes_big.jsonl")
    probes_ch = [r for r in big if r.get("topic") in CHAPTERS]
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")

    print(f"STEP 4 router: embedding {len(probes_ch)} chapter probes + {len(retention)} retention rows with base Qwen", flush=True)
    model, tok = load_model(DEFAULT_MODEL, device)
    model.eval()

    def embed(rows):
        return [turn_embedding(model, tok, routing_text(r["code"]), 512) for r in rows]

    probe_embs = embed(probes_ch)
    ret_embs = embed(retention)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    base_big = {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_base_bigprobes.jsonl")}
    adapter_big = {
        ch: {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_{ch}_bigprobes.jsonl")}
        for ch in CHAPTERS
    }
    base_ret = {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_base_retention.jsonl")}
    adapter_ret = {
        ch: {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_{ch}_retention.jsonl")}
        for ch in CHAPTERS
    }
    labels = [r["topic"] for r in probes_ch]
    probe_global_idx = [big.index(r) if False else i for i, r in enumerate(big) if r.get("topic") in CHAPTERS]

    def gain_composite(mapped_chapters):
        base_ex = oracle_ex = routed_ex = 0
        for pos, gidx in enumerate(probe_global_idx):
            base_ex += bool(base_big[gidx]["exact_match"])
            oracle_ex += bool(adapter_big[labels[pos]][gidx]["exact_match"])
            routed_ex += bool(adapter_big[mapped_chapters[pos]][gidx]["exact_match"])
        n = len(probe_global_idx)
        return {
            "n": n,
            "base_exact": base_ex,
            "oracle_exact": oracle_ex,
            "routed_exact": routed_ex,
            "oracle_gain_pp": _pp(oracle_ex / n, base_ex / n),
            "routed_gain_pp": _pp(routed_ex / n, base_ex / n),
            "router_induced_loss_pp": round(_pp(oracle_ex / n, base_ex / n) - _pp(routed_ex / n, base_ex / n), 2),
        }

    records = []
    routing_rows = []
    for order_name, order in [
        ("file_order", list(range(len(probes_ch)))),
        ("seed42_shuffle", random.Random(42).sample(range(len(probes_ch)), len(probes_ch))),
    ]:
        embs_o = [probe_embs[i] for i in order]
        labels_o = [labels[i] for i in order]
        router, assignments, cosines, col_map, correct = _run_router(embs_o, labels_o)
        mapped_o = [col_map[c] for c in assignments]
        mapped = [None] * len(probes_ch)
        for pos, oi in enumerate(order):
            mapped[oi] = mapped_o[pos]
        comp = gain_composite(mapped)
        rec = {
            "unit": f"probes_{order_name}",
            "n": len(probes_ch),
            "n_columns": len(col_map),
            "column_to_chapter_majority": {str(k): v for k, v in sorted(col_map.items())},
            "router_accuracy_purity": round(correct / len(probes_ch), 4),
            "correct_by_majority": correct,
            **comp,
            "note": "unsupervised ProtoKeyRouter (m4 proto_router, m_keys=2 tau=0.3) on base-Qwen turn embeddings of routing_text(code); columns named by majority true chapter for scoring only, as in router_purity_offline",
        }
        records.append(rec)
        print(f"  SUBSTEP router probes {order_name}: acc={rec['router_accuracy_purity']} cols={len(col_map)} {comp}", flush=True)
        if order_name == "file_order":
            for pos, gidx in enumerate(probe_global_idx):
                oi = order.index(pos)
                routing_rows.append({
                    "bigprobe_idx": gidx,
                    "topic_true": labels[pos],
                    "column": assignments[oi],
                    "chapter_mapped": mapped[pos],
                    "cosine": round(float(cosines[oi]), 4),
                    "correct": mapped[pos] == labels[pos],
                })
            # retention routed with the frozen-after-probes router (primary order)
            ret_mapped, ret_cols = [], []
            for emb in ret_embs:
                route = router.route(emb)
                ret_cols.append(route.column)
                ret_mapped.append(col_map.get(route.column))  # None = Col0/off -> base
            routed_ex = oracle_ex = base_ex = 0
            wrong_on = oracle_on = 0
            for i, r in enumerate(retention):
                base_ex += bool(base_ret[i]["exact_match"])
                true_ch = r["topic"] if r["topic"] in CHAPTERS else None
                oracle_ex += bool(adapter_ret[true_ch][i]["exact_match"]) if true_ch else bool(base_ret[i]["exact_match"])
                oracle_on += int(true_ch is not None)
                if ret_mapped[i]:
                    routed_ex += bool(adapter_ret[ret_mapped[i]][i]["exact_match"])
                    wrong_on += int(ret_mapped[i] != true_ch)
                else:
                    routed_ex += bool(base_ret[i]["exact_match"])
            n = len(retention)
            records.append({
                "unit": "retention_routed_file_order",
                "n": n,
                "base_exact": base_ex,
                "oracle_exact": oracle_ex,
                "routed_exact": routed_ex,
                "base_rate": round(base_ex / n, 4),
                "oracle_rate": round(oracle_ex / n, 4),
                "routed_rate": round(routed_ex / n, 4),
                "routed_drop_pp_vs_base": _pp(base_ex / n, routed_ex / n),
                "oracle_drop_pp_vs_base": _pp(base_ex / n, oracle_ex / n),
                "wrong_adapter_on_rows": wrong_on,
                "note": "retention rows routed by probe-trained router (route only, no observe); Col0 = adapter off = base; stdlib rows have no oracle adapter so oracle = base there",
            })
            print(f"  SUBSTEP router retention routed: base {base_ex}/{n} oracle {oracle_ex}/{n} routed {routed_ex}/{n}", flush=True)

    out_jsonl = RUNS / f"{PREFIX}_router.jsonl"
    write_jsonl(out_jsonl, records)
    write_jsonl(RUNS / f"{PREFIX}_routing.jsonl", routing_rows)
    print(f"STEP 4 DONE {out_jsonl}", flush=True)
    return out_jsonl


# ---------------------------------------------------------------------------
# Step 5: report (recomputed from raw persisted jsonl)
# ---------------------------------------------------------------------------

def step_report() -> Path:
    nll = read_jsonl(RUNS / f"{PREFIX}_nll_margin.jsonl")
    train = {r["chapter"]: r for r in read_jsonl(RUNS / f"{PREFIX}_train.jsonl")}
    nullcheck = json.loads((RUNS / f"{PREFIX}_nullcheck.json").read_text(encoding="utf-8"))
    router = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX}_router.jsonl")}

    def load(unit, ds):
        return {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_{unit}_{ds}.jsonl")}

    base_big = load("base", "bigprobes")
    base_ctrl = load("base", "control")
    base_ret = load("base", "retention")
    big_src = read_jsonl(RUNS / "phase_b1diag_probes_big.jsonl")

    # random-text per-chapter noise floor from stored diag bigprobe evals
    rand_big = {
        t: {int(r["idx"]): r for r in read_jsonl(RUNS / f"phase_b1diag_bigprobe_{t}.jsonl")}
        for t in ("rand0", "rand1", "rand2")
    }
    diag_before = {int(r["idx"]): r for r in read_jsonl(RUNS / "phase_b1diag_bigprobe_before.jsonl")}

    rows_out = []
    for ch in CHAPTERS:
        ch_idx = [i for i, r in enumerate(big_src) if r.get("topic") == ch]
        ad = load(ch, "bigprobes")
        ad_ctrl = load(ch, "control")
        n = len(ch_idx)
        b_rate = sum(bool(base_big[i]["exact_match"]) for i in ch_idx) / n
        a_rate = sum(bool(ad[i]["exact_match"]) for i in ch_idx) / n
        gain = _pp(a_rate, b_rate)
        # cross-check our base vs diag before on this chapter
        assert all(base_big[i]["predicted"] == diag_before[i]["predicted"] for i in ch_idx)
        ctrl_gain = _pp(
            sum(bool(r["exact_match"]) for r in ad_ctrl.values()) / len(ad_ctrl),
            sum(bool(r["exact_match"]) for r in base_ctrl.values()) / len(base_ctrl),
        )
        rand_gains = []
        for t, rr in rand_big.items():
            rb = sum(bool(rr[i]["exact_match"]) for i in ch_idx) / n
            rand_gains.append(_pp(rb, b_rate))
        rows_out.append({
            "chapter": ch,
            "n_probes": n,
            "n_out_probes": sum(1 for i in ch_idx if output_kind(big_src[i]["canonical_output"]) == "OUT"),
            "n_err_probes": sum(1 for i in ch_idx if output_kind(big_src[i]["canonical_output"]) == "ERR"),
            "base_exact": sum(bool(base_big[i]["exact_match"]) for i in ch_idx),
            "adapter_exact": sum(bool(ad[i]["exact_match"]) for i in ch_idx),
            "base_rate": round(b_rate, 4),
            "adapter_rate": round(a_rate, 4),
            "gain_pp": gain,
            "gain_minus_floor8p3_pp": round(gain - 8.33, 2),
            "trained_minus_control_pp": round(gain - ctrl_gain, 2),
            "control_gain_pp_this_adapter": ctrl_gain,
            "rand_perchapter_gains_pp": {t: g for t, g in zip(rand_big, rand_gains)},
            "max_rand_perchapter_gain_pp": max(rand_gains),
            "gain_minus_maxrand_pp": round(gain - max(rand_gains), 2),
            "gate_ge10_over_floor8p3": (gain - 8.33) >= 10.0,
            "out_base": sum(bool(base_big[i]["exact_match"]) for i in ch_idx if output_kind(big_src[i]["canonical_output"]) == "OUT"),
            "out_adapter": sum(bool(ad[i]["exact_match"]) for i in ch_idx if output_kind(big_src[i]["canonical_output"]) == "OUT"),
            "err_base": sum(bool(base_big[i]["exact_match"]) for i in ch_idx if output_kind(big_src[i]["canonical_output"]) == "ERR"),
            "err_adapter": sum(bool(ad[i]["exact_match"]) for i in ch_idx if output_kind(big_src[i]["canonical_output"]) == "ERR"),
            "train": train.get(ch, {}),
        })

    def nll_line(tag, subset):
        for r in nll:
            if r["tag"] == tag and r["subset"] == subset:
                return r
        return {}

    p_router = router.get("probes_file_order", {})
    ret_router = router.get("retention_routed_file_order", {})

    lines = []
    lines.append("# Phase B1 round 4 report (n354): routed adapters\n")
    lines.append("Code `phase_b1r4.py` reusing `phase_b1r3.train_sleep_kl` / `run_b1r3_eval` data builders and `phase_b_sleep.eval_predict_set` (closed-book greedy, same eval code before/after). Base SHA checked before AND after every Sleep (step-2 train jsonl, `sha_ok`). Probes/control/retention were never in Sleep data (b1r3_new builder exclusions; chapter adapters train only on phase_b1r3_new rows of their chapter).\n")

    lines.append("## ONE table (gate)\n")
    lines.append("| chapter | probes n (OUT/ERR) | base exact | adapter exact (own chapter) | gain pp | gain - 8.33 floor | trained-control pp | gate >=10 over floor |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in rows_out:
        lines.append(
            f"| {r['chapter']} | {r['n_probes']} ({r['n_out_probes']}/{r['n_err_probes']}) | "
            f"{r['base_exact']} ({100*r['base_rate']:.1f}%) | {r['adapter_exact']} ({100*r['adapter_rate']:.1f}%) | "
            f"{r['gain_pp']:+.2f} | {r['gain_minus_floor8p3_pp']:+.2f} | {r['trained_minus_control_pp']:+.2f} | "
            f"{'PASS' if r['gate_ge10_over_floor8p3'] else 'FAIL'} |"
        )
    lines.append("")
    lines.append("Noise floor: b1diag rand0-2 control gains 0 / +8.33 / 0 pp (n=24), floor = max = 8.33pp. Per-chapter rand big-probe gains (stored diag evals, same rows):")
    for r in rows_out:
        g = r["rand_perchapter_gains_pp"]
        lines.append(f"- {r['chapter']}: rand0 {g['rand0']:+.2f}pp rand1 {g['rand1']:+.2f}pp rand2 {g['rand2']:+.2f}pp (max {r['max_rand_perchapter_gain_pp']:+.2f}pp; gain-maxrand {r['gain_minus_maxrand_pp']:+.2f}pp)")
    lines.append("")

    lines.append("## Step 1 verdict (NLL margin, stored per-row NLL, no new GPU eval)\n")
    for tag in ("l0", "l05", "l2", "l10", "l50", "rand0", "rand1", "rand2"):
        a = nll_line(tag, "all150"); e = nll_line(tag, "all_ERR"); o = nll_line(tag, "all_OUT"); b = nll_line(tag, "balanced84")
        lines.append(
            f"- {tag}: delta NLL all150 {a.get('delta_nll_vs_base', 0):+.4f} (ERR {e.get('delta_nll_vs_base', 0):+.4f}, OUT {o.get('delta_nll_vs_base', 0):+.4f}, balanced84 {b.get('delta_nll_vs_base', 0):+.4f}); exact drop all {a.get('exact_drop_pp', 0):.2f}pp ERR {e.get('exact_drop_pp', 0):.2f}pp OUT {o.get('exact_drop_pp', 0):.2f}pp"
        )
    l50 = nll_line("l50", "all150")
    rands = [nll_line(f"rand{i}", "all150").get("delta_nll_vs_base", 0) for i in range(3)]
    sep = min(rands) > 5 * max(l50.get("delta_nll_vs_base", 1e-9), 0) and min(rands) > l50.get("delta_nll_vs_base", 0) + 0.5
    lines.append(f"- Verdict: {'YES' if sep else 'NO'} - mean delta NLL separates random-text damage (min rand {min(rands):+.4f}) from lambda=50 ({l50.get('delta_nll_vs_base', 0):+.4f}); see jsonl for ERR/OUT/balanced splits. Delta > 0 = adapter worse than base.\n")

    lines.append("## Step 2 verdict (per-chapter adapters)\n")
    for r in rows_out:
        t = r["train"]
        lines.append(
            f"- {r['chapter']}: train data n={t.get('n')} (OUT {t.get('OUT')}/ERR {t.get('ERR')}), train_new={t.get('n_train_new')} val_new={t.get('n_val_new')} replay={t.get('n_replay')}, "
            f"best_epoch={t.get('best_epoch')} epochs_ran={t.get('epochs_ran')} stopped_early={t.get('stopped_early')} best_val={t.get('best_val_loss')} peak_vram_mib={t.get('peak_vram_mib')} sha_ok={t.get('sha_ok')}"
        )
    lines.append("- All: fresh LoRA r16 alpha32 lr5e-5 lambda=2.0, epochs<=4 patience=2 (early stop on val CE), replay = first-N of the b1r3 seed42 1:1 replay sample with its cached base logits (same anchor construction as r3/diag). best_epoch=0 would mean val never improved and the final-epoch adapter was saved (train_sleep_kl behaviour) - check above.\n")

    lines.append("## Step 3 verdict (ON own chapter; OFF = plain base)\n")
    lines.append(
        f"- OFF/null check: fresh base run vs stored diag base rows - retention predicted mismatches {nullcheck['retention']['predicted_mismatch_vs_diag_base']}/{nullcheck['retention']['n']}, "
        f"bigprobes {nullcheck['bigprobes']['predicted_mismatch_vs_diag_base']}/{nullcheck['bigprobes']['n']}, pass_equal_base={nullcheck['pass_equal_base']}. "
        "Adapter-off on other chapters and on retention is plain base (no adapter loaded), so its predictions are exactly these base rows: retention drop 0 by construction and verified against two independent stored base evals."
    )
    for r in rows_out:
        lines.append(f"- {r['chapter']}: ON own big probes n={r['n_probes']} base {r['base_exact']} -> adapter {r['adapter_exact']} (gain {r['gain_pp']:+.2f}pp); this adapter control gain {r['control_gain_pp_this_adapter']:+.2f}pp so trained-minus-control {r['trained_minus_control_pp']:+.2f}pp. Split: OUT base {r['out_base']} -> adapter {r['out_adapter']}; ERR base {r['err_base']} -> adapter {r['err_adapter']} (base gets almost all its exacts on ERR and ~0 on OUT; adapters that flip ERR->OUT lose net).")
    lines.append("")

    lines.append("## Step 4 verdict (router)\n")
    if p_router:
        lines.append(
            f"- Probes (file order): router accuracy (purity) {p_router.get('router_accuracy_purity')} over n={p_router.get('n')}, columns={p_router.get('n_columns')} mapped {p_router.get('column_to_chapter_majority')}; "
            f"oracle gain {p_router.get('oracle_gain_pp')}pp, routed gain {p_router.get('routed_gain_pp')}pp, router-induced loss {p_router.get('router_induced_loss_pp')}pp."
        )
    s_router = router.get("probes_seed42_shuffle", {})
    if s_router:
        lines.append(f"- Probes (seed42 shuffle sensitivity): accuracy {s_router.get('router_accuracy_purity')}, routed gain {s_router.get('routed_gain_pp')}pp, router-induced loss {s_router.get('router_induced_loss_pp')}pp - router is order-dependent (online spawn/observe).")
    if ret_router:
        lines.append(
            f"- Retention routed: base {ret_router.get('base_exact')}/{ret_router.get('n')} ({ret_router.get('base_rate')}), oracle {ret_router.get('oracle_exact')} ({ret_router.get('oracle_rate')}), routed {ret_router.get('routed_exact')} ({ret_router.get('routed_rate')}); "
            f"routed drop vs base {ret_router.get('routed_drop_pp_vs_base')}pp, oracle drop {ret_router.get('oracle_drop_pp_vs_base')}pp, wrong-adapter-on rows {ret_router.get('wrong_adapter_on_rows')}."
        )
    lines.append("- Router = existing ProtoKeyRouter (milestone4 proto_router.py, m_keys=2 tau_novel=0.3) on base-Qwen turn embeddings (mean input embedding, cap512) of routing_text(code), processed in probe order with spawn-on-route0 + observe, exactly as m5_sponge_loop.router_purity_offline; columns named by majority chapter only for scoring. Adapter-off (Col0) = base.\n")

    lines.append("## Overall gate verdict\n")
    gate_all = all(r["gate_ge10_over_floor8p3"] for r in rows_out)
    lines.append(
        f"- Per-chapter gain >=10pts over 8.33pp noise floor: {'PASS all chapters' if gate_all else 'FAIL (see table)'}; "
        f"adapter-off retention drop 0: {'PASS' if nullcheck['pass_equal_base'] else 'FAIL'}; "
        f"router-induced loss (probes, file order): {p_router.get('router_induced_loss_pp')}pp."
    )
    lines.append("- Caveats: per-chapter probe n is small (wire_log n=8: one row = 12.5pp); wire_log train data is only n=12; big-probe ERR rows are mostly TypeError-style argument errors by construction; router column naming uses majority labels (purity convention) and the router is order-dependent; if best_epoch=0 for a chapter its adapter is the final epoch despite val never improving.\n")

    out = DOCS_DIR / f"{PREFIX}_report.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"STEP 5 DONE wrote {out}", flush=True)
    return out


def main(argv: Optional[Sequence[str]] = None):
    ap = argparse.ArgumentParser(description="Phase B1 round4 routed adapters")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("nll")
    pt = sub.add_parser("train"); pt.add_argument("--device", default="cuda")
    pe = sub.add_parser("eval"); pe.add_argument("--device", default="cuda")
    pr = sub.add_parser("router"); pr.add_argument("--device", default="cuda")
    sub.add_parser("report")
    args = ap.parse_args(argv)
    t0 = time.time()
    if args.cmd == "nll":
        step_nll()
    elif args.cmd == "train":
        step_train(device=args.device)
    elif args.cmd == "eval":
        step_eval(device=args.device)
    elif args.cmd == "router":
        step_router(device=args.device)
    elif args.cmd == "report":
        step_report()
    print(f"DONE {args.cmd} wall_s={round(time.time()-t0,1)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
