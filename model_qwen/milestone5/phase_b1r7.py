"""B1 Round 7: router abstention (no training, no B2, 3 chapters: pack, vault, wire).

1. Strip boilerplate (import lines + routing_text) and mean-center embeddings
   against a disjoint stdlib background centroid.
2. Calibrate abstention threshold on held-out stdlib + r5 3-chapter train rows.
3. Evaluate on existing fresh probes (120) and retention (150); grid_query OFF.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from phase_b1r4 import ADAPTERS_DIR, DEFAULT_MODEL, RUNS, load_model
from m4_cls_loop import turn_embedding
from m5_code_bench import routing_text
from phase_b1r5 import eval_predict_set, read_jsonl, write_jsonl
from phase_b1r6 import _load_adapter_model, _pp

CH3 = ["pack_frame", "vault_ledger", "wire_log"]
CH4 = {"grid_query", "pack_frame", "vault_ledger", "wire_log"}
PREFIX5 = "phase_b1r5"
PREFIX6 = "phase_b1r6"
PREFIX7 = "phase_b1r7"
DOCS = Path(__file__).resolve().parent / "docs"

_IMPORT_LINE = re.compile(r"^\s*(from\s+\S+\s+import\s+.*|import\s+.*)$")


def clean_routing_text(code: str) -> str:
    """Strip import boilerplate and shared headers before embedding."""
    lines = [ln for ln in routing_text(code).splitlines() if not _IMPORT_LINE.match(ln)]
    return "\n".join(lines).strip() or code.strip()


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    n = len(s)
    q = lambda p: round(s[min(n - 1, max(0, int(round(p * (n - 1)))))], 4)
    return {
        "n": n,
        "min": round(s[0], 4),
        "p10": q(0.10),
        "median": q(0.50),
        "mean": round(sum(s) / n, 4),
        "p90": q(0.90),
        "max": round(s[-1], 4),
    }


def load_disjoint_stdlib(ret_codes: set[str]) -> tuple[list[dict], list[dict]]:
    """Load stdlib rows disjoint from retention, split into bg-centroid and cal."""
    seen, rows = set(), []
    for fn in ("phase_b1r2_replay_pool.jsonl", "phase_b1r3_new.jsonl"):
        p = RUNS / fn
        if not p.exists():
            continue
        for r in read_jsonl(p):
            t, c = r.get("topic", ""), r.get("code", "")
            if t and t not in CH4 and c not in ret_codes and c not in seen:
                seen.add(c)
                rows.append(r)
    mid = len(rows) // 2
    return rows[:mid], rows[mid:]


def run_r7(device: str = "cuda") -> None:
    import torch

    train_all = read_jsonl(RUNS / f"{PREFIX5}_train_data.jsonl")
    train_3ch = [r for r in train_all if r["topic"] in CH3]
    probes = read_jsonl(RUNS / f"{PREFIX6}_probes.jsonl")
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    ret_codes = {r["code"] for r in retention}
    stdlib_bg, stdlib_cal = load_disjoint_stdlib(ret_codes)

    print(
        f"STEP 1 embed: train_3ch={len(train_3ch)} stdlib_bg={len(stdlib_bg)} "
        f"stdlib_cal={len(stdlib_cal)} probes={len(probes)} ret={len(retention)}",
        flush=True,
    )
    model, tok = load_model(DEFAULT_MODEL, device)
    model.eval()

    def embed_rows(rows: list[dict]) -> list[torch.Tensor]:
        return [turn_embedding(model, tok, clean_routing_text(r["code"]), 512) for r in rows]

    bg_embs = embed_rows(stdlib_bg)
    cal_std_embs = embed_rows(stdlib_cal)
    tr_embs = embed_rows(train_3ch)
    pr_embs = embed_rows(probes)
    ret_embs = embed_rows(retention)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def unit(v: torch.Tensor) -> torch.Tensor:
        v = v.float()
        return v / v.norm().clamp_min(1e-12)

    bg_centroid = unit(torch.stack([unit(e) for e in bg_embs]).mean(dim=0))

    def center(e: torch.Tensor) -> torch.Tensor:
        return unit(unit(e) - bg_centroid)

    protos = {}
    for ch in CH3:
        vecs = [center(e) for e, r in zip(tr_embs, train_3ch) if r["topic"] == ch]
        protos[ch] = unit(torch.stack(vecs).mean(dim=0))

    def score(e: torch.Tensor) -> tuple[str, float, dict[str, float]]:
        ce = center(e)
        cos = {ch: round(float(ce @ protos[ch]), 6) for ch in CH3}
        best = max(cos, key=cos.get)
        return best, cos[best], cos

    # Calibrate threshold on held-out stdlib_cal + train_3ch (never probes/retention)
    cal_std_scores = [score(e)[1] for e in cal_std_embs]
    cal_tr_scores = [score(e)[1] for e in tr_embs]
    s_sorted = sorted(cal_std_scores)
    q98_idx = min(len(s_sorted) - 1, int(0.98 * len(s_sorted)))
    tau = round(float(s_sorted[q98_idx]) + 1e-4, 6)

    def route_with_abstain(e: torch.Tensor) -> tuple[str, float, dict[str, float]]:
        best, best_cos, cos = score(e)
        return (best if best_cos >= tau else "NONE"), best_cos, cos

    pr_routes = [route_with_abstain(e) for e in pr_embs]
    ret_routes = [route_with_abstain(e) for e in ret_embs]

    # Save routing assignments
    routing_rows = []
    for i, (r, (routed, best_cos, cos)) in enumerate(zip(probes, pr_routes)):
        routing_rows.append({
            "set": "fresh_probe", "idx": i, "topic_true": r["topic"],
            "routed": routed, "best_cos": best_cos, "cosines": cos,
        })
    for i, (r, (routed, best_cos, cos)) in enumerate(zip(retention, ret_routes)):
        routing_rows.append({
            "set": "retention", "idx": i, "topic_true": r["topic"],
            "routed": routed, "best_cos": best_cos, "cosines": cos,
        })
    write_jsonl(RUNS / f"{PREFIX7}_routing.jsonl", routing_rows)

    # Probe exact_match lookup from R6 saved rows (no GPU needed)
    base_fresh = {int(r["idx"]): bool(r["exact_match"]) for r in read_jsonl(RUNS / f"{PREFIX6}_base_probes.jsonl")}
    exact_by_adapter_code = {}
    for ch in CH3:
        own = read_jsonl(RUNS / f"{PREFIX6}_{ch}_probes_fresh.jsonl")
        cross = read_jsonl(RUNS / f"{PREFIX6}_{ch}_probes_cross.jsonl")
        for r in own + cross:
            exact_by_adapter_code[(ch, r["code"])] = bool(r["exact_match"])

    # Routed retention GPU eval for any rows not routed to NONE
    ret_routed_exact = {}
    base_ret = {int(r["idx"]): bool(r["exact_match"]) for r in read_jsonl(RUNS / f"{PREFIX6}_base_retention.jsonl")}
    for i, (routed, _, _) in enumerate(ret_routes):
        if routed == "NONE":
            ret_routed_exact[i] = base_ret[i]

    for ch in CH3:
        sub_idx = [i for i, (routed, _, _) in enumerate(ret_routes) if routed == ch]
        if not sub_idx:
            continue
        subset = [retention[i] for i in sub_idx]
        print(f"STEP 3 routed retention {ch}: n={len(subset)}", flush=True)
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX5}_{ch}", device)
        out_p = RUNS / f"{PREFIX7}_{ch}_retention_routed.jsonl"
        rows_ch = eval_predict_set(model, tok, device, subset, out_p, label=f"r7_{ch}_ret", batch_size=8, resume=False)
        for j, rr in enumerate(rows_ch):
            ret_routed_exact[sub_idx[j]] = bool(rr["exact_match"])
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Metrics
    pr_3ch_idx = [i for i, r in enumerate(probes) if r["topic"] in CH3]
    pr_grid_idx = [i for i, r in enumerate(probes) if r["topic"] == "grid_query"]

    ch3_correct = sum(1 for i in pr_3ch_idx if pr_routes[i][0] == probes[i]["topic"])
    ch3_abstain = sum(1 for i in pr_3ch_idx if pr_routes[i][0] == "NONE")
    grid_abstain = sum(1 for i in pr_grid_idx if pr_routes[i][0] == "NONE")

    base_3ch_ex = sum(base_fresh[i] for i in pr_3ch_idx)
    oracle_3ch_ex = sum(exact_by_adapter_code[(probes[i]["topic"], probes[i]["code"])] for i in pr_3ch_idx)
    routed_3ch_ex = sum(
        base_fresh[i] if pr_routes[i][0] == "NONE" else exact_by_adapter_code[(pr_routes[i][0], probes[i]["code"])]
        for i in pr_3ch_idx
    )

    ret_abstain_all = sum(1 for r_out, _, _ in ret_routes if r_out == "NONE")
    ret_std_idx = [i for i, r in enumerate(retention) if r["topic"] not in CH4]
    ret_std_abstain = sum(1 for i in ret_std_idx if ret_routes[i][0] == "NONE")
    ret_grid_idx = [i for i, r in enumerate(retention) if r["topic"] == "grid_query"]
    ret_grid_abstain = sum(1 for i in ret_grid_idx if ret_routes[i][0] == "NONE")
    ret_ch3_idx = [i for i, r in enumerate(retention) if r["topic"] in CH3]
    ret_ch3_abstain = sum(1 for i in ret_ch3_idx if ret_routes[i][0] == "NONE")

    base_ret_ex = sum(base_ret.values())
    routed_ret_ex = sum(ret_routed_exact[i] for i in range(len(retention)))

    acc_3ch = ch3_correct / len(pr_3ch_idx)
    ret_abstain_rate = ret_abstain_all / len(retention)
    ret_loss_pp = _pp(base_ret_ex / len(retention), routed_ret_ex / len(retention))
    oracle_gain_pp = _pp(oracle_3ch_ex / len(pr_3ch_idx), base_3ch_ex / len(pr_3ch_idx))
    routed_gain_pp = _pp(routed_3ch_ex / len(pr_3ch_idx), base_3ch_ex / len(pr_3ch_idx))
    oracle_gap_pp = round(oracle_gain_pp - routed_gain_pp, 2)

    gate = {
        "ch3_routing_acc_ge_85": acc_3ch >= 0.85,
        "ret_abstention_ge_98": ret_abstain_rate >= 0.98,
        "ret_loss_le_2pp": ret_loss_pp <= 2.0,
        "probe_gain_within_5pp_oracle": oracle_gap_pp <= 5.0,
    }
    gate["overall"] = all(gate.values())

    summary = {
        "tau": tau,
        "cal_stdlib_scores": _stats(cal_std_scores),
        "cal_train_3ch_scores": _stats(cal_tr_scores),
        "cal_stdlib_abstention": sum(1 for s in cal_std_scores if s < tau) / len(cal_std_scores),
        "cal_train_3ch_acc": sum(1 for e, r in zip(tr_embs, train_3ch) if route_with_abstain(e)[0] == r["topic"]) / len(train_3ch),
        "cos_dist": {
            "probes_3ch": _stats([pr_routes[i][1] for i in pr_3ch_idx]),
            "probes_grid": _stats([pr_routes[i][1] for i in pr_grid_idx]),
            "ret_all": _stats([s for _, s, _ in ret_routes]),
            "ret_stdlib": _stats([ret_routes[i][1] for i in ret_std_idx]),
            "ret_grid": _stats([ret_routes[i][1] for i in ret_grid_idx]),
            "ret_3ch": _stats([ret_routes[i][1] for i in ret_ch3_idx]),
        },
        "probes_3ch": {
            "n": len(pr_3ch_idx), "correct": ch3_correct, "acc": round(acc_3ch, 4),
            "abstain": ch3_abstain, "abstain_rate": round(ch3_abstain / len(pr_3ch_idx), 4),
            "base_exact": base_3ch_ex, "oracle_exact": oracle_3ch_ex, "routed_exact": routed_3ch_ex,
            "oracle_gain_pp": oracle_gain_pp, "routed_gain_pp": routed_gain_pp, "oracle_gap_pp": oracle_gap_pp,
        },
        "probes_grid_known_failure": {
            "n": len(pr_grid_idx), "abstain_to_none": grid_abstain,
            "pattern": "ERR->OUT collapse (adapter OFF)",
        },
        "retention": {
            "n": len(retention), "abstain": ret_abstain_all, "abstain_rate": round(ret_abstain_rate, 4),
            "base_exact": base_ret_ex, "routed_exact": routed_ret_ex, "loss_pp": ret_loss_pp,
            "stdlib_abstain": f"{ret_std_abstain}/{len(ret_std_idx)}",
            "grid_abstain": f"{ret_grid_abstain}/{len(ret_grid_idx)}",
            "ch3_abstain": f"{ret_ch3_abstain}/{len(ret_ch3_idx)}",
        },
        "gate": gate,
    }
    (RUNS / f"{PREFIX7}_summary.json").write_text(json.dumps(summary, indent=2))

    DOCS.mkdir(parents=True, exist_ok=True)
    rep = [
        "# Phase B1 round 7 report: router abstention (3 chapters, no training, no B2)",
        "",
        f"Threshold tau={tau} (q98 on held-out stdlib_cal n={len(cal_std_scores)}; stdlib_bg n={len(stdlib_bg)}).",
        "",
        "| split | n | min | median | mean | max |",
        "|---|---|---|---|---|---|",
    ]
    for k, d in summary["cos_dist"].items():
        rep.append(f"| {k} | {d['n']} | {d['min']} | {d['median']} | {d['mean']} | {d['max']} |")
    rep += [
        "",
        "Verdicts:",
        f"- 3-ch probe routing acc: {ch3_correct}/{len(pr_3ch_idx)} ({100*acc_3ch:.1f}%), abstain {ch3_abstain}/{len(pr_3ch_idx)} -> {'PASS' if gate['ch3_routing_acc_ge_85'] else 'FAIL'}",
        f"- 3-ch probe gain: base {base_3ch_ex}, oracle {oracle_3ch_ex} (+{oracle_gain_pp:.2f}pp), routed {routed_3ch_ex} (+{routed_gain_pp:.2f}pp), gap {oracle_gap_pp:.2f}pp -> {'PASS' if gate['probe_gain_within_5pp_oracle'] else 'FAIL'}",
        f"- grid_query (adapter OFF, known ERR->OUT failure): {grid_abstain}/{len(pr_grid_idx)} routed to NONE.",
        f"- Retention (n={len(retention)}): abstain {ret_abstain_all}/{len(retention)} ({100*ret_abstain_rate:.1f}%), exact {routed_ret_ex}/{len(retention)} vs base {base_ret_ex}/{len(retention)}, loss {ret_loss_pp:.2f}pp -> {'PASS' if gate['ret_abstention_ge_98'] and gate['ret_loss_le_2pp'] else 'FAIL'}",
        f"  (breakdown abstain: stdlib {ret_std_abstain}/{len(ret_std_idx)}, grid {ret_grid_abstain}/{len(ret_grid_idx)}, 3-ch {ret_ch3_abstain}/{len(ret_ch3_idx)})",
        f"- OVERALL GATE: {'PASS' if gate['overall'] else 'FAIL'}",
    ]
    text = "\n".join(rep) + "\n"
    (DOCS / f"{PREFIX7}_report.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    run_r7()
