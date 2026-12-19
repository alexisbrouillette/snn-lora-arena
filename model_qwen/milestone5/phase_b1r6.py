"""Phase B1 round 6 (n359): FRESH CONFIRMATION + grid_query diagnosis/retrain + ROUTER.

Steps (same eval code as r5 throughout; base SHA before/after every Sleep):
1 build-probes/confirm  fresh probes 15 OUT + 15 ERR per chapter, parent_codes
   disjoint from ALL train data (r3_new + r5 train) AND r5 probes AND
   retention/r4d/exclude files (strict: parent key and code key both checked
   against every forbidden file). Built from the r5 candidate pool
   (sandbox-verified at r5 build time, same generators), ERR picks prefer
   library_error then fill with other ERR classes (counts disclosed).
   Evaluate FROZEN r5 adapters (trained + 3 random-text per chapter) on the
   fresh probes; OFF (disable_adapter) must equal base exactly (0 flips).
   Fresh probes are NEVER used for early stopping (no training in step 1).
2 grid2x                diagnose grid_query ERR 7->1 from stored r5 rows
   (per-item NLL margins), then retrain grid_query ONCE with ERR train items
   duplicated (2x weight), r16 lr5e-5 lam=2, early stop on the SAME r5 probes
   as r5 training used (not the fresh probes). Evaluate on fresh + r5 probes.
3 router                diagnose R4 1-column collapse from stored rows, then
   a supervised per-chapter prototype (centroid) router: prototypes are mean
   base-Qwen turn embeddings (m4 turn_embedding on routing_text(code), cap512)
   of the r5 training entries per chapter; route = argmax cosine. Reports
   routing accuracy by chapter on fresh probes, routed vs oracle probe gain,
   and routed retention (adapter ON for the routed chapter) vs base retention.
4 report                docs/phase_b1r6_report.md: one table, one verdict per step.

All outputs phase_b1r6_*. No B2 either way.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
_M4 = HERE.parent / "milestone4_gate1"
if str(_M4) not in sys.path:
    sys.path.insert(0, str(_M4))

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
from phase_b1r2 import output_kind  # noqa: E402
from phase_b1r3 import prepare_b1r3_sleep_data  # noqa: E402
from phase_b1r5 import (  # noqa: E402
    CHAPTERS,
    EPOCHS_MAX,
    PATIENCE,
    PREFIX as PREFIX5,
    _excluded_keys,
    _load_adapter_model,
    _mean,
    _pp,
    _subset_metrics,
    train_r5_kl,
)
from sponge_idle_loop import load_model, normalized_code_key  # noqa: E402

PREFIX = "phase_b1r6"
ADAPTERS_DIR = HERE / "adapters"
DOCS_DIR = HERE / "docs"
RUNS = DEFAULT_RUNS_DIR
SEED = 643
PROBE_PER_KIND = 15
PASSING_R5 = ["pack_frame", "vault_ledger", "wire_log"]


# ---------------------------------------------------------------------------
# Step 1a: fresh probes (CPU, deterministic rebuild)
# ---------------------------------------------------------------------------

# files whose codes AND parent_codes are all forbidden (strict reading of
# "parent_codes DISJOINT from ALL train data (r3+r5) AND from round-5 probes
# (and retention/r4d/exclude files)")
FORBID_FILES = [
    "phase_b1r5_train_data.jsonl",          # r5 train
    "phase_b1r5_probes.jsonl",              # round-5 probes
    "phase_b1r3_new.jsonl",                 # r3 train (codes; no parent_code field)
    "phase_b1r2_retention_heldout.jsonl",  # retention
    "phase_a_r4d_probes.jsonl",             # r4d
    "phase_a_r4c_probes.jsonl",
    "phase_b1r2_trained_probes.jsonl",
    "phase_b1r2_control_probes_frozen.jsonl",
    "phase_b1r2_replay_pool.jsonl",
    "phase_b1diag_probes_big.jsonl",
    "phase_b1r4_base_bigprobes.jsonl",
    "phase_a_r4b_smoke_probes.jsonl",
]


def _forbidden_sets():
    code_keys, parent_keys = set(), set()
    per_file = {}
    for fname in FORBID_FILES:
        p = RUNS / fname
        n = 0
        if p.exists():
            for r in read_jsonl(p):
                n += 1
                for f in ("code", "parent_code"):
                    if r.get(f):
                        k = normalized_code_key(r[f])
                        code_keys.add(k)
                        parent_keys.add(k)
        per_file[fname] = n
    excl = _excluded_keys()  # r5 EXCLUDE_FILES codes+parents (superset check)
    code_keys |= excl
    parent_keys |= excl
    specific = {}
    for label, fname in [("r5_train", "phase_b1r5_train_data.jsonl"),
                         ("r5_probes", "phase_b1r5_probes.jsonl"),
                         ("r3_train", "phase_b1r3_new.jsonl"),
                         ("retention", "phase_b1r2_retention_heldout.jsonl"),
                         ("r4d", "phase_a_r4d_probes.jsonl")]:
        pk, ck = set(), set()
        for r in read_jsonl(RUNS / fname):
            if r.get("parent_code"):
                pk.add(normalized_code_key(r["parent_code"]))
            if r.get("code"):
                ck.add(normalized_code_key(r["code"]))
        specific[label] = {"parent_keys": pk, "code_keys": ck}
    return code_keys, parent_keys, per_file, specific


def step_build_probes() -> Path:
    code_keys, parent_keys, per_file, specific = _forbidden_sets()
    cands = read_jsonl(RUNS / f"{PREFIX5}_candidates.jsonl")
    pool = [c for c in cands if c["accepted"]
            and normalized_code_key(c["parent_code"]) not in parent_keys
            and normalized_code_key(c["code"]) not in code_keys]
    print(f"STEP 1 build-probes: forbidden_files={per_file} pool={len(pool)} "
          f"pool_by={dict(Counter((c['topic'], c['probe_kind']) for c in pool))}", flush=True)

    rng = random.Random(SEED)
    probe_rows, per_chapter = [], {}
    for ch in CHAPTERS:
        def pick(kind, n):
            sub = [c for c in pool if c["topic"] == ch and c["probe_kind"] == kind]
            if kind == "ERR":
                # same preference as r5: library_error first when enough
                lib = [c for c in sub if c.get("error_class") == "library_error"]
                sub = lib if len(lib) >= n else sub
            rng.shuffle(sub)
            chosen, per_parent = [], Counter()
            for cap in (2, 3, 99):
                for r in sub:
                    if r in chosen or len(chosen) >= n:
                        continue
                    pk = normalized_code_key(r["parent_code"])
                    if per_parent[pk] >= cap:
                        continue
                    per_parent[pk] += 1
                    chosen.append(r)
                if len(chosen) >= n:
                    break
            return chosen

        ch_out = pick("OUT", PROBE_PER_KIND)
        ch_err = pick("ERR", PROBE_PER_KIND)
        assert len(ch_out) == PROBE_PER_KIND, (ch, "OUT", len(ch_out))
        assert len(ch_err) == PROBE_PER_KIND, (ch, "ERR", len(ch_err))
        chosen = ch_out + ch_err
        for r in chosen:
            probe_rows.append({"code": r["code"], "canonical_output": r["canonical_output"],
                               "topic": ch, "source": f"r6_{r['mutation_kind']}",
                               "split": "r6_probe", "parent_code": r["parent_code"],
                               "mutation_kind": r["mutation_kind"],
                               "error_class": r.get("error_class")})
        per_chapter[ch] = {
            "probe_OUT": PROBE_PER_KIND, "probe_ERR": PROBE_PER_KIND,
            "distinct_parents": len({normalized_code_key(r["parent_code"]) for r in chosen}),
            "distinct_parents_OUT": len({normalized_code_key(r["parent_code"]) for r in ch_out}),
            "distinct_parents_ERR": len({normalized_code_key(r["parent_code"]) for r in ch_err}),
            "ERR_error_class": dict(Counter(str(r.get("error_class")) for r in ch_err)),
            "ERR_canonical": dict(Counter(r["canonical_output"] for r in ch_err)),
            "mutation_kinds": dict(Counter(r["mutation_kind"].split(":")[0] for r in chosen)),
        }
    rng.shuffle(probe_rows)

    pkeys = {normalized_code_key(r["parent_code"]) for r in probe_rows}
    ckeys = {normalized_code_key(r["code"]) for r in probe_rows}
    overlaps = {}
    for label, s in specific.items():
        overlaps[f"parent_overlap_{label}"] = len(pkeys & s["parent_keys"])
        overlaps[f"code_overlap_{label}"] = len(ckeys & s["code_keys"])
    overlaps["parent_overlap_ANY_forbidden_file"] = len(pkeys & parent_keys)
    overlaps["code_overlap_ANY_forbidden_file"] = len(ckeys & code_keys)
    assert all(v == 0 for v in overlaps.values()), overlaps
    assert len(probe_rows) == 4 * 2 * PROBE_PER_KIND

    counts = {"seed": SEED, "n_probes": len(probe_rows), "per_chapter": per_chapter,
              "overlaps_all_must_be_0": overlaps,
              "forbidden_file_counts": per_file,
              "pool_fresh_accepted": len(pool),
              "pool_by_topic_kind": {f"{t}|{k}": n for (t, k), n in
                                     Counter((c["topic"], c["probe_kind"]) for c in pool).items()},
              "method": "r5 candidate pool (sandbox-verified in r5), filtered to parent+code keys "
                        "disjoint from r3 train, r5 train, r5 probes, retention, r4d/r4c, control, "
                        "diag big probes, replay pool and all r5 EXCLUDE_FILES; ERR prefers "
                        "library_error, fills with other ERR classes (see per-chapter counts). "
                        "Fresh probes are not used for any training or early stopping in round 6."}
    write_jsonl(RUNS / f"{PREFIX}_probes.jsonl", probe_rows)
    (RUNS / f"{PREFIX}_probe_counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"STEP 1 build-probes DONE probes={len(probe_rows)} per_chapter={json.dumps(per_chapter)}", flush=True)
    return RUNS / f"{PREFIX}_probe_counts.json"


# ---------------------------------------------------------------------------
# Step 1b: frozen r5 adapters on fresh probes + OFF nullcheck (GPU)
# ---------------------------------------------------------------------------

def _done_units(path):
    return {r["unit"]: r for r in read_jsonl(path)} if path.exists() else {}


def step_confirm(device: str = "cuda") -> Path:
    import torch
    probes = read_jsonl(RUNS / f"{PREFIX}_probes.jsonl")
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    calls = load_example_calls(Path(DEFAULT_EXAMPLES_PATH))
    confirm_path = RUNS / f"{PREFIX}_confirm.jsonl"
    done = _done_units(confirm_path)

    print("STEP 1 confirm: base on fresh probes + retention", flush=True)
    model, tok = _load_adapter_model(None, device)
    base_probes = eval_predict_set(model, tok, device, probes,
                                   RUNS / f"{PREFIX}_base_probes.jsonl",
                                   label="base_probes_fresh", batch_size=8, resume=True,
                                   calls_by_topic=calls)
    base_ret = eval_predict_set(model, tok, device, retention,
                                RUNS / f"{PREFIX}_base_retention.jsonl",
                                label="base_retention", batch_size=8, resume=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base_by_idx = {int(r["idx"]): r for r in base_probes}

    units = []
    for ch in CHAPTERS:
        units.append(ch)
        units += [f"{ch}_rand{ri}" for ri in range(3)]
    for ui, unit in enumerate(units, 1):
        if unit in done:
            print(f"STEP 1 confirm {ui}/{len(units)} {unit}: already done, skipping", flush=True)
            continue
        chapter = unit.rsplit("_rand", 1)[0]
        own = [r for r in probes if r["topic"] == chapter]
        own_global = [probes.index(r) for r in own]
        print(f"STEP 1 confirm {ui}/{len(units)} {unit} FROZEN r5 adapter on own fresh probes n={len(own)}", flush=True)
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX5}_{unit}", device)
        rows = eval_predict_set(model, tok, device, own,
                                RUNS / f"{PREFIX}_{unit}_probes_fresh.jsonl",
                                label=f"{unit}_probes_fresh", batch_size=8, resume=True,
                                calls_by_topic=calls)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_sub = [base_by_idx[i] for i in own_global]
        rec = {"unit": unit, "chapter": chapter, "kind": "trained" if "_rand" not in unit else "noise",
               "adapter_path": str(ADAPTERS_DIR / f"{PREFIX5}_{unit}"), "frozen": True,
               "metrics": _subset_metrics(base_sub, rows),
               "source": "same eval_predict_set greedy closed-book code as r5; base rows fresh in this step"}
        append_jsonl(confirm_path, rec)
        done[unit] = rec
        m = rec["metrics"]["all"]
        print(f"  SUBSTEP {unit} DONE exact {m['exact_base']}->{m['exact_adapter']}/{m['n']} "
              f"dNLL={m['delta_nll_adapter_minus_base']:+.4f}", flush=True)

    print("STEP 1 confirm OFF nullcheck: trained adapter loaded but disabled vs fresh base", flush=True)
    base_probe_by_code = {r["code"]: r for r in base_probes}
    base_ret_by_idx = {int(r["idx"]): r for r in base_ret}
    for ch in CHAPTERS:
        unit = f"{ch}_off"
        if unit in done:
            print(f"  SUBSTEP OFF {ch}: already done, skipping", flush=True)
            continue
        off_probes = [r for r in probes if r["topic"] != ch]
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX5}_{ch}", device)
        with model.disable_adapter():
            off_ret = eval_predict_set(model, tok, device, retention,
                                       RUNS / f"{PREFIX}_{ch}_off_retention.jsonl",
                                       label=f"{ch}_off_retention", batch_size=8, resume=True)
            off_prb = eval_predict_set(model, tok, device, off_probes,
                                       RUNS / f"{PREFIX}_{ch}_off_offtopic.jsonl",
                                       label=f"{ch}_off_offtopic", batch_size=8, resume=True,
                                       calls_by_topic=calls)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        ret_flips = sum(1 for r in off_ret if r["predicted"] != base_ret_by_idx[int(r["idx"])]["predicted"])
        prb_flips = sum(1 for r in off_prb if r["predicted"] != base_probe_by_code[r["code"]]["predicted"])
        rec = {"unit": unit, "chapter": ch, "kind": "off_nullcheck",
               "set_retention": {"n": len(off_ret), "flips_vs_base": ret_flips},
               "set_offtopic_fresh_probes": {"n": len(off_prb), "flips_vs_base": prb_flips},
               "total_flips": ret_flips + prb_flips, "pass_equal_base": ret_flips + prb_flips == 0,
               "method": "PeftModel.disable_adapter(), same eval code, vs fresh base rows from this step"}
        append_jsonl(confirm_path, rec)
        done[unit] = rec
        print(f"  SUBSTEP OFF {ch} DONE retention flips={ret_flips}/{len(off_ret)} "
              f"offtopic flips={prb_flips}/{len(off_prb)} pass={rec['pass_equal_base']}", flush=True)
    print(f"STEP 1 confirm DONE {confirm_path}", flush=True)
    return confirm_path


# ---------------------------------------------------------------------------
# Step 2: grid_query diagnosis (CPU, stored r5 rows) + one 2x-ERR retrain
# ---------------------------------------------------------------------------

def _grid_diag_rows():
    """ERR-item NLL margins for r5 grid adapter from stored per-row rows (CPU)."""
    r5_base = {r["code"]: r for r in read_jsonl(RUNS / f"{PREFIX5}_base_probes.jsonl")}
    r5_ad = {r["code"]: r for r in read_jsonl(RUNS / f"{PREFIX5}_grid_query_probes.jsonl")}
    probes = [r for r in read_jsonl(RUNS / f"{PREFIX5}_probes.jsonl") if r["topic"] == "grid_query"]
    items = []
    for r in probes:
        b, a = r5_base[r["code"]], r5_ad[r["code"]]
        items.append({
            "code": r["code"], "actual": r["canonical_output"], "kind": output_kind(r["canonical_output"]),
            "error_class": r.get("error_class"),
            "base_exact": bool(b["exact_match"]), "adapter_exact": bool(a["exact_match"]),
            "base_pred": b["predicted"], "adapter_pred": a["predicted"],
            "nll_base": b["nll"], "nll_adapter": a["nll"],
            "nll_margin_adapter_minus_base": round(a["nll"] - b["nll"], 6),
        })
    return items


def step_grid_diag() -> Path:
    out = RUNS / f"{PREFIX}_grid2x.jsonl"
    if "grid_diag_r5" in _done_units(out):
        print("STEP 2 grid diag: already done, skipping", flush=True)
        return out
    items = _grid_diag_rows()
    def summ(sub):
        flips_lose = [i for i in sub if i["base_exact"] and not i["adapter_exact"]]
        flips_gain = [i for i in sub if not i["base_exact"] and i["adapter_exact"]]
        return {"n": len(sub), "exact_base": sum(i["base_exact"] for i in sub),
                "exact_adapter": sum(i["adapter_exact"] for i in sub),
                "flips_right_to_wrong": len(flips_lose), "flips_wrong_to_right": len(flips_gain),
                "mean_nll_base": _mean(i["nll_base"] for i in sub),
                "mean_nll_adapter": _mean(i["nll_adapter"] for i in sub),
                "mean_nll_margin": _mean(i["nll_margin_adapter_minus_base"] for i in sub),
                "mean_margin_on_lost_items": _mean(i["nll_margin_adapter_minus_base"] for i in flips_lose) if flips_lose else 0.0,
                "adapter_pred_kinds": dict(Counter(output_kind(i["adapter_pred"]) for i in sub)),
                "base_pred_kinds": dict(Counter(output_kind(i["base_pred"]) for i in sub))}
    err = [i for i in items if i["kind"] == "ERR"]
    out_items = [i for i in items if i["kind"] == "OUT"]
    rec = {"unit": "grid_diag_r5", "kind": "diagnosis", "chapter": "grid_query",
           "adapter": f"{PREFIX5}_grid_query",
           "ERR": summ(err), "OUT": summ(out_items), "all": summ(items),
           "err_items": err,
           "source": "stored rows runs/phase_b1r5_base_probes.jsonl + runs/phase_b1r5_grid_query_probes.jsonl "
                     "(same eval code); margin = adapter NLL minus base NLL per item, positive = adapter "
                     "assigns less probability to the true output",
           "why": "filled in report from these numbers (ERR exact 7->1 per r5 report)"}
    append_jsonl(out, rec)
    print(f"STEP 2 grid diag ERR {rec['ERR']} OUT {rec['OUT']}", flush=True)
    return out


def step_grid_train(device: str = "cuda") -> Path:
    out = RUNS / f"{PREFIX}_grid2x.jsonl"
    done = _done_units(out)
    if "grid_err2x_train" in done:
        print("STEP 2 grid train: already done, skipping", flush=True)
        return out
    step_grid_diag()
    train_data = read_jsonl(RUNS / f"{PREFIX5}_train_data.jsonl")
    grid_rows = [r for r in train_data if r["topic"] == "grid_query"]
    err_rows = [r for r in grid_rows if output_kind(r["canonical_output"]) == "ERR"]
    rows2x = grid_rows + err_rows  # ERR items duplicated: weight 2x, once only, no further tuning
    r5_probes = [r for r in read_jsonl(RUNS / f"{PREFIX5}_probes.jsonl") if r["topic"] == "grid_query"]
    data = prepare_b1r3_sleep_data(runs_dir=RUNS, seed=42)
    replay_rows = data["replay_rows"]
    manifest = json.loads((RUNS / "phase_b1r3_base_logits" / "manifest.json").read_text(encoding="utf-8"))
    logit_paths = [str(p) for p in manifest["logit_paths"]]
    assert len(logit_paths) == len(replay_rows) == 268
    n_rep = len(rows2x)
    sha_before = base_safetensors_sha256()
    print(f"STEP 2 grid train ONCE: rows={n_rep} (OUT {n_rep-len(err_rows)} + ERR {len(err_rows)} duplicated to "
          f"{2*len(err_rows)}) val=r5 grid probes n={len(r5_probes)} (fresh probes NOT used) "
          f"SHA before={json.dumps(sha_before, sort_keys=True)}", flush=True)
    ts = train_r5_kl(rows2x, r5_probes, list(replay_rows[:n_rep]), logit_paths[:n_rep],
                     ADAPTERS_DIR / f"{PREFIX}_grid_err2x",
                     RUNS / f"{PREFIX}_grid_err2x_train_log.jsonl",
                     RUNS / f"{PREFIX}_grid_err2x_train_summary.json",
                     unit="grid_err2x", lam=2.0, device=device, epochs=EPOCHS_MAX,
                     lr=5e-5, lora_r=16, lora_alpha=32, patience=PATIENCE, seed=42)
    sha_after = base_safetensors_sha256()
    rec = {"unit": "grid_err2x_train", "kind": "train", "chapter": "grid_query",
           "adapter_path": str(ADAPTERS_DIR / f"{PREFIX}_grid_err2x"),
           "n_train_base": len(grid_rows), "n_err": len(err_rows), "n_train_2x": n_rep,
           "val": "r5 grid_query probes (same early-stopping set as r5 training; fresh probes untouched)",
           **{k: ts[k] for k in ("n_train_new", "n_val_probes", "n_replay", "lam", "lr", "lora_r",
                                 "lora_alpha", "epochs_max", "epochs_ran", "best_epoch",
                                 "base_val_nll", "best_val_nll", "val_nll_by_epoch",
                                 "hard_cap_hit", "stopped_early", "peak_vram_mib", "wall_s")},
           "sha_before": sha_before, "sha_after": sha_after, "sha_ok": sha_after == sha_before}
    assert rec["sha_ok"], "BASE SHA CHANGED after grid_err2x Sleep"
    append_jsonl(out, rec)
    print(f"  SUBSTEP grid_err2x DONE best_epoch={ts['best_epoch']} sha_ok=True", flush=True)
    return out


def step_grid_eval(device: str = "cuda") -> Path:
    import torch
    out = RUNS / f"{PREFIX}_grid2x.jsonl"
    done = _done_units(out)
    calls = load_example_calls(Path(DEFAULT_EXAMPLES_PATH))
    sha0 = base_safetensors_sha256()
    jobs = []
    fresh = [r for r in read_jsonl(RUNS / f"{PREFIX}_probes.jsonl") if r["topic"] == "grid_query"]
    fresh_base = {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_base_probes.jsonl")}
    fresh_global = [i for i, r in enumerate(read_jsonl(RUNS / f"{PREFIX}_probes.jsonl"))
                    if r["topic"] == "grid_query"]
    jobs.append(("grid_err2x_fresh", fresh, [fresh_base[i] for i in fresh_global],
                 f"{PREFIX}_grid_err2x_probes_fresh.jsonl"))
    r5p = [r for r in read_jsonl(RUNS / f"{PREFIX5}_probes.jsonl") if r["topic"] == "grid_query"]
    r5_base_by_code = {r["code"]: r for r in read_jsonl(RUNS / f"{PREFIX5}_base_probes.jsonl")}
    jobs.append(("grid_err2x_r5", r5p, [r5_base_by_code[r["code"]] for r in r5p],
                 f"{PREFIX}_grid_err2x_probes_r5.jsonl"))
    for unit, rows_in, base_sub, fname in jobs:
        if unit in done:
            print(f"STEP 2 grid eval {unit}: already done, skipping", flush=True)
            continue
        print(f"STEP 2 grid eval {unit} n={len(rows_in)}", flush=True)
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX}_grid_err2x", device)
        rows = eval_predict_set(model, tok, device, rows_in, RUNS / fname,
                                label=unit, batch_size=8, resume=True, calls_by_topic=calls)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        rec = {"unit": unit, "kind": "eval", "chapter": "grid_query",
               "adapter_path": str(ADAPTERS_DIR / f"{PREFIX}_grid_err2x"),
               "metrics": _subset_metrics(base_sub, rows),
               "sha_before_eval": sha0, "sha_after_eval": base_safetensors_sha256(),
               "note": "fresh: base rows from step-1 fresh base eval; r5: base rows stored from r5 (same eval code)"}
        append_jsonl(out, rec)
        m = rec["metrics"]["all"]
        print(f"  SUBSTEP {unit} DONE exact {m['exact_base']}->{m['exact_adapter']}/{m['n']} "
              f"dNLL={m['delta_nll_adapter_minus_base']:+.4f}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Step 3: R4 collapse diagnosis + supervised prototype router (GPU embed+eval)
# ---------------------------------------------------------------------------

def _r4_collapse_diag():
    router = {r["unit"]: r for r in read_jsonl(RUNS / "phase_b1r4_router.jsonl")}
    routing = read_jsonl(RUNS / "phase_b1r4_routing.jsonl")
    fo = router["probes_file_order"]
    cosines = [r["cosine"] for r in routing]
    return {
        "unit": "r4_collapse_diag", "kind": "diagnosis",
        "file_order": {k: fo[k] for k in ("n", "n_columns", "column_to_chapter_majority",
                                          "router_accuracy_purity", "correct_by_majority")},
        "seed42_shuffle_n_columns": router["probes_seed42_shuffle"]["n_columns"],
        "seed42_shuffle_accuracy_purity": router["probes_seed42_shuffle"]["router_accuracy_purity"],
        "n_routing_rows": len(routing),
        "cosine_to_assigned_column": {"min": min(cosines), "mean": _mean(cosines), "max": max(cosines),
                                      "n_at_spawn_zero": sum(1 for c in cosines if c == 0.0)},
        "majority_share": round(fo["correct_by_majority"] / fo["n"], 4),
        "mechanism": "ProtoKeyRouter (m_keys=2, tau_novel=0.3) is unsupervised and online: the first "
                     "probe spawns column 1, every later embedding whose cosine to a live column is "
                     "above the novelty threshold (roughly 0.3 or more) joins it and observe() drifts "
                     "the prototype toward the stream. All 58 chapter-probe codes route through almost "
                     "identical boilerplate (import <chapter>_lib, print(...)) so their mean input "
                     "embeddings sit far above the threshold from each other; no second column ever "
                     "spawns in file order (2 columns in the seed42 shuffle). Purity 0.4138 is then "
                     "just the largest chapter share (vault_ledger 24/58), not routing signal.",
        "source": "stored runs/phase_b1r4_router.jsonl + runs/phase_b1r4_routing.jsonl (CPU recompute "
                  "of counts/cosines; no new GPU work for this record)",
    }


def _embed_all(model, tok, rows):
    import torch
    from m4_cls_loop import turn_embedding
    from m5_code_bench import routing_text
    return [turn_embedding(model, tok, routing_text(r["code"]), 512) for r in rows]


def step_router(device: str = "cuda") -> Path:
    import torch
    out = RUNS / f"{PREFIX}_router.jsonl"
    routing_path = RUNS / f"{PREFIX}_routing.jsonl"
    done_units = {r["unit"] for r in read_jsonl(out)} if out.exists() else set()
    done_routing = read_jsonl(routing_path) if routing_path.exists() else []

    if "r4_collapse_diag" not in done_units:
        append_jsonl(out, _r4_collapse_diag())
        done_units.add("r4_collapse_diag")
        print(f"STEP 3 router r4 diag: {done_units}", flush=True)

    train_rows = read_jsonl(RUNS / f"{PREFIX5}_train_data.jsonl")
    probes = read_jsonl(RUNS / f"{PREFIX}_probes.jsonl")
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")

    print(f"STEP 3 router: embedding train={len(train_rows)} fresh_probes={len(probes)} "
          f"retention={len(retention)} with base Qwen", flush=True)
    model, tok = load_model(DEFAULT_MODEL, device)
    model.eval()
    train_embs = _embed_all(model, tok, train_rows)
    probe_embs = _embed_all(model, tok, probes)
    ret_embs = _embed_all(model, tok, retention)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def unit_vec(v):
        v = v.float()
        return v / v.norm().clamp_min(1e-12)

    protos = {}
    for ch in CHAPTERS:
        vecs = [unit_vec(e) for e, r in zip(train_embs, train_rows) if r["topic"] == ch]
        protos[ch] = unit_vec(torch.stack(vecs).mean(dim=0))
        print(f"  SUBSTEP prototype {ch}: n_train={len(vecs)}", flush=True)

    def route(emb):
        e = unit_vec(emb)
        cos = {ch: round(float(e @ protos[ch]), 6) for ch in CHAPTERS}
        best = max(cos, key=cos.get)
        ranked = sorted(cos.values(), reverse=True)
        return best, cos, round(ranked[0] - ranked[1], 6)

    probe_route = [route(e) for e in probe_embs]
    ret_route = [route(e) for e in ret_embs]

    if not done_routing:
        rows_out = []
        for i, (r, (best, cos, margin)) in enumerate(zip(probes, probe_route)):
            rows_out.append({"set": "fresh_probe", "idx": i, "code": r["code"],
                             "topic_true": r["topic"], "routed_chapter": best,
                             "correct": best == r["topic"], "cosines": cos, "margin": margin})
        for i, (r, (best, cos, margin)) in enumerate(zip(retention, ret_route)):
            rows_out.append({"set": "retention", "idx": i, "code": r["code"],
                             "topic_true": r["topic"], "routed_chapter": best,
                             "correct": best == r["topic"], "cosines": cos, "margin": margin})
        write_jsonl(routing_path, rows_out)
        print(f"  SUBSTEP routing assignments persisted n={len(rows_out)}", flush=True)

    # routing accuracy by chapter on fresh probes
    acc_by_ch = {}
    for ch in CHAPTERS:
        sub = [(best == ch) for r, (best, _, _) in zip(probes, probe_route) if r["topic"] == ch]
        acc_by_ch[ch] = {"n": len(sub), "correct": sum(sub),
                         "accuracy": round(sum(sub) / len(sub), 4) if sub else 0.0}
    overall_correct = sum(1 for r, (best, _, _) in zip(probes, probe_route) if best == r["topic"])
    rec = {"unit": "fresh_probes_routing", "kind": "router_accuracy",
           "n": len(probes), "correct": overall_correct,
           "accuracy": round(overall_correct / len(probes), 4), "by_chapter": acc_by_ch,
           "method": "supervised centroid prototype router: per-chapter prototype = mean L2-normalized "
                     "base-Qwen turn embedding (mean input embedding, cap512, routing_text(code)) of the "
                     "r5 training entries of that chapter (40 each); route = argmax cosine to prototype. "
                     "No labels of the routed rows are used.",
           "train_n_per_chapter": {ch: sum(1 for r in train_rows if r["topic"] == ch) for ch in CHAPTERS}}
    if "fresh_probes_routing" not in done_units:
        append_jsonl(out, rec); done_units.add("fresh_probes_routing")
    print(f"STEP 3 router accuracy overall={rec['accuracy']} by_chapter={acc_by_ch}", flush=True)

    # --- routed vs oracle probe gain: cross evals (adapter ch on other chapters) ---
    calls = load_example_calls(Path(DEFAULT_EXAMPLES_PATH))
    for ch in CHAPTERS:
        other = [r for r in probes if r["topic"] != ch]
        print(f"STEP 3 router cross eval adapter {ch} on off-chapter fresh probes n={len(other)}", flush=True)
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX5}_{ch}", device)
        eval_predict_set(model, tok, device, other,
                         RUNS / f"{PREFIX}_{ch}_probes_cross.jsonl",
                         label=f"{ch}_cross_fresh", batch_size=8, resume=True,
                         calls_by_topic=calls)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    base_fresh = {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_base_probes.jsonl")}
    # per-adapter per-row exact lookup by code, assembled from own (confirm) + cross rows
    exact_by_adapter_code = {}
    for ch in CHAPTERS:
        own_rows = read_jsonl(RUNS / f"{PREFIX}_{ch}_probes_fresh.jsonl")
        cross_rows = read_jsonl(RUNS / f"{PREFIX}_{ch}_probes_cross.jsonl")
        for r in own_rows + cross_rows:
            exact_by_adapter_code[(ch, r["code"])] = bool(r["exact_match"])
    assert len(exact_by_adapter_code) == 4 * len(probes), len(exact_by_adapter_code)
    base_ex = oracle_ex = routed_ex = 0
    for i, r in enumerate(probes):
        base_ex += bool(base_fresh[i]["exact_match"])
        oracle_ex += bool(exact_by_adapter_code[(r["topic"], r["code"])])
        routed_ex += bool(exact_by_adapter_code[(probe_route[i][0], r["code"])])
    n = len(probes)
    probe_rec = {"unit": "fresh_probes_routed_vs_oracle", "kind": "routed_gain",
                 "n": n, "base_exact": base_ex, "oracle_exact": oracle_ex, "routed_exact": routed_ex,
                 "oracle_gain_pp_vs_base": _pp(oracle_ex / n, base_ex / n),
                 "routed_gain_pp_vs_base": _pp(routed_ex / n, base_ex / n),
                 "router_induced_loss_pp": _pp(oracle_ex / n, routed_ex / n),
                 "source": "confirm-step own-topic rows + cross rows (every r5 trained adapter on all "
                           "120 fresh probes, same eval code); routed = adapter of the routed chapter"}
    if probe_rec["unit"] not in done_units:
        append_jsonl(out, probe_rec); done_units.add(probe_rec["unit"])
    print(f"  SUBSTEP routed vs oracle probes: base={base_ex} oracle={oracle_ex} routed={routed_ex}", flush=True)

    # --- routed retention: adapter of routed chapter ON, partition eval ---
    for ch in CHAPTERS:
        subset = [r for r, (best, _, _) in zip(retention, ret_route) if best == ch]
        if not subset:
            print(f"STEP 3 routed retention {ch}: n=0, skipping", flush=True)
            continue
        print(f"STEP 3 routed retention adapter {ch} on routed subset n={len(subset)}", flush=True)
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX5}_{ch}", device)
        eval_predict_set(model, tok, device, subset,
                         RUNS / f"{PREFIX}_{ch}_retention_routed.jsonl",
                         label=f"{ch}_retention_routed", batch_size=8, resume=True)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()

    base_ret = {int(r["idx"]): r for r in read_jsonl(RUNS / f"{PREFIX}_base_retention.jsonl")}
    routed_exact_by_idx = {}
    for ch in CHAPTERS:
        p = RUNS / f"{PREFIX}_{ch}_retention_routed.jsonl"
        if not p.exists():
            continue
        subset_idx = [i for i, (best, _, _) in enumerate(ret_route) if best == ch]
        for r in read_jsonl(p):
            routed_exact_by_idx[subset_idx[int(r["idx"])]] = bool(r["exact_match"])
    assert len(routed_exact_by_idx) == len(retention), len(routed_exact_by_idx)
    base_ex_r = sum(bool(base_ret[i]["exact_match"]) for i in range(len(retention)))
    routed_ex_r = sum(routed_exact_by_idx.values())
    wrong_on = sum(1 for r, (best, _, _) in zip(retention, ret_route) if best != r["topic"])
    ret_rec = {"unit": "retention_routed", "kind": "routed_retention",
               "n": len(retention), "base_exact": base_ex_r, "routed_exact": routed_ex_r,
               "base_rate": round(base_ex_r / len(retention), 4),
               "routed_rate": round(routed_ex_r / len(retention), 4),
               "routed_retention_loss_pp_vs_base": _pp(base_ex_r / len(retention),
                                                       routed_ex_r / len(retention)),
               "rows_with_wrong_chapter_adapter_on": wrong_on,
               "routed_counts_by_chapter": dict(Counter(best for best, _, _ in ret_route)),
               "note": "every retention row gets the routed chapter adapter ON (nearest prototype "
                       "always routes somewhere; retention topics include stdlib rows with no "
                       "own adapter, counted as routed/wrong when a chapter adapter is on)",
               "source": "base rows fresh from step 1; routed rows this step, same eval code"}
    if ret_rec["unit"] not in done_units:
        append_jsonl(out, ret_rec); done_units.add(ret_rec["unit"])
    print(f"  SUBSTEP routed retention: base={base_ex_r} routed={routed_ex_r} "
          f"loss_pp={ret_rec['routed_retention_loss_pp_vs_base']}", flush=True)
    print(f"STEP 3 DONE {out}", flush=True)
    return out


# ---------------------------------------------------------------------------
# Step 4: report (recomputed from persisted jsonl only)
# ---------------------------------------------------------------------------

def step_report() -> Path:
    counts = json.loads((RUNS / f"{PREFIX}_probe_counts.json").read_text(encoding="utf-8"))
    confirm = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX}_confirm.jsonl")}
    grid = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX}_grid2x.jsonl")}
    router = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX}_router.jsonl")}
    r5_evals = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX5}_eval.jsonl")}

    rows = []
    for ch in CHAPTERS:
        tr = confirm[ch]["metrics"]["all"]
        noises = [confirm[f"{ch}_rand{ri}"]["metrics"]["all"] for ri in range(3)]
        noise_exact_sum = sum(x["exact_adapter"] for x in noises)
        n = tr["n"]
        tmn = _pp(tr["exact_adapter"] / n, noise_exact_sum / (3 * n))
        rows.append({"chapter": ch, "n": n, "base_exact": tr["exact_base"],
                     "trained_exact": tr["exact_adapter"], "noise_each": [x["exact_adapter"] for x in noises],
                     "noise_mean": round(noise_exact_sum / 3, 2),
                     "trained_minus_noise_pp": tmn,
                     "base_nll": tr["mean_nll_base"], "trained_nll": tr["mean_nll_adapter"],
                     "d_nll": tr["delta_nll_adapter_minus_base"],
                     "pass10": tmn >= 10.0,
                     "out_exact": [confirm[ch]["metrics"]["OUT"]["exact_base"], confirm[ch]["metrics"]["OUT"]["exact_adapter"]],
                     "err_exact": [confirm[ch]["metrics"]["ERR"]["exact_base"], confirm[ch]["metrics"]["ERR"]["exact_adapter"]],
                     "d_nll_out": confirm[ch]["metrics"]["OUT"]["delta_nll_adapter_minus_base"],
                     "d_nll_err": confirm[ch]["metrics"]["ERR"]["delta_nll_adapter_minus_base"],
                     "off_flips": confirm[f"{ch}_off"]["total_flips"],
                     "r5_trained_exact": r5_evals[ch]["metrics"]["all"]["exact_adapter"]})
    hold = sum(1 for r in rows if r["pass10"])
    passing_still = [r["chapter"] for r in rows if r["chapter"] in PASSING_R5 and r["pass10"]]
    off_ok = all(r["off_flips"] == 0 for r in rows)
    gate1 = hold >= 2

    gdiag = grid["grid_diag_r5"]
    gtr = grid["grid_err2x_train"]
    gfresh = grid["grid_err2x_fresh"]["metrics"]
    gr5 = grid["grid_err2x_r5"]["metrics"]
    r5_grid_trained = r5_evals["grid_query"]["metrics"]

    r4d = router["r4_collapse_diag"]
    racc = router["fresh_probes_routing"]
    rgain = router["fresh_probes_routed_vs_oracle"]
    rret = router["retention_routed"]
    gate3 = racc["accuracy"] >= 0.85 and rret["routed_retention_loss_pp_vs_base"] <= 2.0

    def pct(x, n):
        return f"{100.0 * x / n:.1f}"

    lines = []
    lines.append("# Phase B1 round 6 report (n359): fresh confirmation, grid retrain, router")
    lines.append("")
    lines.append("Question: do the round-5 per-chapter adapters still beat their random-text")
    lines.append("noise floor on brand-new probes they never influenced, does upweighting ERR")
    lines.append("fix grid_query, and can a supervised prototype router replace oracle routing?")
    lines.append("Round-5 adapters are frozen in step 1. Fresh probes are never used for early")
    lines.append("stopping anywhere in round 6. B2 not started either way.")
    lines.append("")
    lines.append("Step 1 table: frozen round-5 adapters on fresh probes (30 per chapter, 15 OUT + 15 ERR),")
    lines.append("parent-disjoint from r3 train, r5 train, r5 probes, retention, r4d and all exclude files")
    lines.append(f"(all overlap counts in runs/{PREFIX}_probe_counts.json are 0). Noise is the mean of the")
    lines.append("same 3 random-text adapters per chapter as round 5.")
    lines.append("")
    lines.append("| chapter | base exact | trained exact (r5 value) | noise exact mean | trained minus noise (points) | base NLL | trained NLL | dNLL | at least 10 over noise |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['chapter']} | {r['base_exact']}/{r['n']} ({pct(r['base_exact'], r['n'])} pct) "
                     f"| {r['trained_exact']}/{r['n']} ({pct(r['trained_exact'], r['n'])} pct) ({r['r5_trained_exact']}/30 in r5) "
                     f"| {r['noise_mean']}/{r['n']} (each {r['noise_each']}) | {r['trained_minus_noise_pp']:+.1f} "
                     f"| {r['base_nll']:.4f} | {r['trained_nll']:.4f} | {r['d_nll']:+.4f} "
                     f"| {'YES' if r['pass10'] else 'no'} |")
    lines.append("")
    lines.append("Step verdicts:")
    for r in rows:
        still = ""
        if r["chapter"] in PASSING_R5:
            still = f" This chapter passed in round 5 and {'still passes' if r['pass10'] else 'no longer passes'} on fresh probes."
        lines.append(f"- Step 1 {r['chapter']}: OUT exact {r['out_exact'][0]}->{r['out_exact'][1]} of 15, "
                     f"ERR exact {r['err_exact'][0]}->{r['err_exact'][1]} of 15; dNLL OUT {r['d_nll_out']:+.4f}, "
                     f"ERR {r['d_nll_err']:+.4f}; OFF flips {r['off_flips']}.{still}")
    lines.append(f"- Step 1 verdict: {hold} of 4 chapters at least 10 points over noise on fresh probes "
                 f"(need 2): {'PASS' if gate1 else 'FAIL'}. Chapters from round 5 (pack_frame, vault_ledger, "
                 f"wire_log) still passing: {passing_still if passing_still else 'none'}. "
                 f"OFF null (adapter disabled equals base, 0 flips on retention plus off-topic fresh probes): "
                 f"{'PASS' if off_ok else 'FAIL'}.")
    e, o = gdiag["ERR"], gdiag["OUT"]
    lines.append(f"- Step 2 diagnosis (round-5 grid_query, stored rows): ERR exact {e['exact_base']}->{e['exact_adapter']} of {e['n']}, "
                 f"OUT exact {o['exact_base']}->{o['exact_adapter']} of {o['n']}. On ERR items the adapter flips "
                 f"{e['flips_right_to_wrong']} right-to-wrong and {e['flips_wrong_to_right']} wrong-to-right; mean NLL goes "
                 f"{e['mean_nll_base']:.4f} (base) to {e['mean_nll_adapter']:.4f} (adapter), mean margin "
                 f"{e['mean_nll_margin']:+.4f} per ERR item and {e['mean_margin_on_lost_items']:+.4f} on the lost items. "
                 f"Adapter ERR predictions by kind {e['adapter_pred_kinds']} vs base {e['base_pred_kinds']}: "
                 "the adapter mostly stops saying ERR where base said ERR correctly, i.e. it learned the OUT "
                 "answers well (dNLL OUT below) at the cost of probability on the true ERR outputs.")
    lines.append(f"- Step 2 retrain (once, ERR train items duplicated 2x: n_train {gtr['n_train_base']}->{gtr['n_train_2x']}, "
                 f"r16 lr 5e-5 lambda 2, early stop on the same r5 probes as round 5, best epoch {gtr['best_epoch']}, "
                 f"hard cap hit {gtr['hard_cap_hit']}, base SHA same before/after: {gtr['sha_ok']}): "
                 f"on FRESH probes exact {gfresh['all']['exact_base']}->{gfresh['all']['exact_adapter']} of 30 "
                 f"(OUT {gfresh['OUT']['exact_base']}->{gfresh['OUT']['exact_adapter']}, ERR {gfresh['ERR']['exact_base']}->{gfresh['ERR']['exact_adapter']}; "
                 f"dNLL OUT {gfresh['OUT']['delta_nll_adapter_minus_base']:+.4f}, ERR {gfresh['ERR']['delta_nll_adapter_minus_base']:+.4f}); "
                 f"on R5 probes exact {gr5['all']['exact_base']}->{gr5['all']['exact_adapter']} of 30 "
                 f"(OUT {gr5['OUT']['exact_base']}->{gr5['OUT']['exact_adapter']}, ERR {gr5['ERR']['exact_base']}->{gr5['ERR']['exact_adapter']}; "
                 f"dNLL ERR {gr5['ERR']['delta_nll_adapter_minus_base']:+.4f}). "
                 f"Round-5 grid adapter for reference: fresh-table row above is the frozen r5 adapter (trained-minus-noise "
                 f"{[r['trained_minus_noise_pp'] for r in rows if r['chapter']=='grid_query'][0]:+.1f} points); "
                 f"on r5 probes it was {r5_grid_trained['all']['exact_base']}->{r5_grid_trained['all']['exact_adapter']} "
                 f"(ERR {r5_grid_trained['ERR']['exact_base']}->{r5_grid_trained['ERR']['exact_adapter']}). "
                 "Report only: no further tuning was done after this single retrain.")
    lines.append(f"- Step 3 R4 collapse diagnosis: file-order ProtoKeyRouter made {r4d['file_order']['n_columns']} column for "
                 f"{r4d['file_order']['n']} probes, mapped to vault_ledger, purity {r4d['file_order']['router_accuracy_purity']} "
                 f"(equals the majority share {r4d['majority_share']}); cosines to the assigned column "
                 f"min {r4d['cosine_to_assigned_column']['min']}, mean {r4d['cosine_to_assigned_column']['mean']}, "
                 f"max {r4d['cosine_to_assigned_column']['max']}. Mechanism: {r4d['mechanism']}")
    acc_ch = ", ".join(f"{ch} {v['correct']}/{v['n']} ({100*v['accuracy']:.1f} pct)" for ch, v in racc["by_chapter"].items())
    lines.append(f"- Step 3 router (supervised per-chapter centroid prototypes from the 160 r5 training entries, "
                 f"base-Qwen turn embeddings of routing_text(code), argmax cosine): routing accuracy on fresh probes "
                 f"{racc['correct']}/{racc['n']} ({100*racc['accuracy']:.1f} pct) overall; by chapter {acc_ch}. "
                 f"Probe gain vs base: oracle (own adapter) {rgain['oracle_gain_pp_vs_base']:+.2f} points "
                 f"({rgain['oracle_exact']}/{rgain['n']}), routed {rgain['routed_gain_pp_vs_base']:+.2f} points "
                 f"({rgain['routed_exact']}/{rgain['n']}), router-induced loss {rgain['router_induced_loss_pp']:.2f} points "
                 f"(base {rgain['base_exact']}/{rgain['n']}). Routed retention (routed adapter ON): "
                 f"base {rret['base_exact']}/{rret['n']} -> routed {rret['routed_exact']}/{rret['n']}, "
                 f"loss {rret['routed_retention_loss_pp_vs_base']:.2f} points, wrong-chapter adapter on "
                 f"{rret['rows_with_wrong_chapter_adapter_on']} rows. Per-row assignments in runs/{PREFIX}_routing.jsonl.")
    lines.append(f"- Step 3 verdict: routing accuracy at least 85 pct: {'PASS' if racc['accuracy'] >= 0.85 else 'FAIL'} "
                 f"({100*racc['accuracy']:.1f} pct); routed retention loss at most 2 points: "
                 f"{'PASS' if rret['routed_retention_loss_pp_vs_base'] <= 2.0 else 'FAIL'} "
                 f"({rret['routed_retention_loss_pp_vs_base']:.2f} points).")
    lines.append(f"- Step 4 overall gate: fresh-confirmation part (at least 2 chapters hold at least 10 points over "
                 f"noise): {'PASS' if gate1 else 'FAIL'} ({hold} of 4). Router part (accuracy at least 85 pct AND routed "
                 f"retention loss at most 2 points): {'PASS' if gate3 else 'FAIL'}. "
                 f"OFF null: {'PASS' if off_ok else 'FAIL'}. Misses, reported separately and plainly: "
                 + ("; ".join([r["chapter"] for r in rows if not r["pass10"]] or ["none on the confirmation part"])
                    + ("" if gate3 else f"; router gate missed (accuracy {100*racc['accuracy']:.1f} pct, retention loss {rret['routed_retention_loss_pp_vs_base']:.2f} points)"))
                 + ". Stop before B2 either way.")
    lines.append("")
    lines.append("Caveats, plain:")
    lines.append("- Round-5 probe numbers were mildly optimistic because those probes were also the round-5")
    lines.append("  early-stopping metric; the fresh probes here were not used for any stopping or training.")
    err_detail = "; ".join(f"{ch}: {counts['per_chapter'][ch]['ERR_error_class']}" for ch in CHAPTERS)
    lines.append(f"- Fresh ERR probes prefer library_error where the parent-disjoint pool had at least 15, else")
    lines.append(f"  they fill with other ERR classes (all canonical outputs are still ERR lines). Per chapter: {err_detail}.")
    lines.append("- The grid retrain early-stops on the round-5 probes (as round-5 training did), so its")
    lines.append("  round-5-probe numbers are selection-inflated; its fresh-probe numbers are not.")
    lines.append("- Retention includes stdlib-topic rows (collections, itertools, re, heapq) that have no own")
    lines.append("  chapter adapter; the centroid router still puts some chapter adapter on them, which is")
    lines.append("  exactly what the routed-retention loss measures.")
    lines.append("- NLL is teacher-forced per-token loss from the same eval code used in rounds 4 and 5.")
    lines.append("")
    lines.append(f"Files: runs/{PREFIX}_probes.jsonl, runs/{PREFIX}_probe_counts.json, runs/{PREFIX}_confirm.jsonl, "
                 f"runs/{PREFIX}_grid2x.jsonl, adapters/{PREFIX}_grid_err2x, runs/{PREFIX}_router.jsonl, "
                 f"runs/{PREFIX}_routing.jsonl, this report.")
    lines.append("")
    text = "\n".join(lines)
    assert "~" not in text, "tilde in report"
    outp = DOCS_DIR / f"{PREFIX}_report.md"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(text, encoding="utf-8")
    print(text, flush=True)
    print(f"STEP 4 DONE gate_fresh={'PASS' if gate1 else 'FAIL'} gate_router={'PASS' if gate3 else 'FAIL'}", flush=True)
    return outp


def step_smoke() -> None:
    code_keys, parent_keys, per_file, specific = _forbidden_sets()
    assert len(code_keys) > 500 and len(parent_keys) > 500
    probes = read_jsonl(RUNS / f"{PREFIX}_probes.jsonl") if (RUNS / f"{PREFIX}_probes.jsonl").exists() else None
    if probes:
        pkeys = {normalized_code_key(r["parent_code"]) for r in probes}
        for label, s in specific.items():
            assert not (pkeys & s["parent_keys"]), label
    diag = _grid_diag_rows()
    assert len(diag) == 30
    err = [d for d in diag if d["kind"] == "ERR"]
    print(f"SMOKE OK forbidden_code={len(code_keys)} probes={len(probes) if probes else 0} "
          f"grid_diag_err={len(err)} err_exact {sum(d['base_exact'] for d in err)}->{sum(d['adapter_exact'] for d in err)}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase B1 round6 confirm + grid2x + router")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-probes")
    sub.add_parser("smoke")
    for name in ("confirm", "grid-train", "grid-eval", "router"):
        p = sub.add_parser(name); p.add_argument("--device", default="cuda")
    sub.add_parser("grid-diag")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "build-probes":
        step_build_probes()
    elif a.cmd == "smoke":
        step_smoke()
    elif a.cmd == "confirm":
        step_confirm(device=a.device)
    elif a.cmd == "grid-diag":
        step_grid_diag()
    elif a.cmd == "grid-train":
        step_grid_train(device=a.device)
    elif a.cmd == "grid-eval":
        step_grid_eval(device=a.device)
    elif a.cmd == "router":
        step_router(device=a.device)
    elif a.cmd == "report":
        step_report()


if __name__ == "__main__":
    main()
