#!/usr/bin/env python3
"""Step 7 real-code ANCHOR build (CPU only, no training/GPU launched).

Design: 28 real-code anchor rows = 10% of the random_10 replay buffer slots.
  random_10 buffer = int(round(0.1 * n_earlier)): D1 (n_earlier=800) -> 80,
  D2 (n_earlier=2000) -> 200. Anchors REPLACE random items; total buffer size
  is unchanged (D1: 8 anchors + 72 random, D2: 20 anchors + 180 random).
  Anchor groups match the 100-row real-code eval mix (29 int / 17 str /
  24 list / 30 other) by largest remainder: int 8, str 5, list 7, other 8.

Provenance / labeling pipeline: same as b2fix_arena_realcanary.py.
  - Source: local human-written Python functions from the rc.SOURCE_ROOTS
    (Python stdlib, installed site-packages, system dist-packages), found by
    rc.scan_candidates() (doctest examples inside source files, no self/cls,
    no decorators, blocked-token filter).
  - Labels: execute each candidate in the rc isolated-subprocess sandbox via
    rc.verify_candidate (python -I -S, timeout 2s, restricted builtins, no
    network); expected_literal = repr(actual result), verified equal to the
    doctest expected literal. Every selected row is verified here.
  - Protocol: exact eval prompt template b2fix_arena_calib.FORWARD_TEMPLATE /
    calib.forward_prompt(row) and answer format OUT: <repr>, graded by
    calib.grade_forward (first ^OUT: payload, ast.literal_eval, repr eq).

Scan note: the base eval scan over rc.SOURCE_ROOTS yielded 690 candidates
(228 sandbox-passed, 100 used in eval); the 128 leftover passed rows are
same-function-other-call duplicates of eval functions (63/128 code-identical
or near-dup), so after code-disjointness only 5 int / 4 list survive there.
Anchors therefore add ONE local source root, a second local Python venv:
  /home/alexis/Documents/projets/snn/.venv/lib/python3.14/site-packages
(installed third-party packages, human-written code, same rc.scan_candidates
filters 40 lines / 1600 chars, same rc.verify_candidate sandbox).

Disjointness: anchors vs the 100 real-code eval rows AND vs calibration /
arena eval / ladder rows, by code (normalized text + token-Jaccard >= 0.8)
and by input (func+input pair vs eval; input-literal equality counted per
dataset), plus full-prompt near-dup vs eval, plus anchors vs anchors.
"""
from __future__ import annotations

import ast
import collections
import hashlib
import json
import math
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

M5 = Path("/home/alexis/Documents/projets/snn/agy_lab/comm/sja/milestone5")
TASKS = Path("/home/alexis/Documents/projets/snn/agy_lab/comm/tasks")
sys.path.insert(0, str(M5))
import b2fix_arena_calib as calib  # noqa: E402
import b2fix_arena_realcanary as rc  # noqa: E402

RUNS = M5 / "runs"
EVAL_PATH = RUNS / "b2fix_arena_realcanary.jsonl"
OUT_PATH = M5 / "b2fix_arena_step7_anchors.jsonl"
REPORT_JSON = TASKS / "s7_anchor_report.json"

N_ANCHORS = 28
THRESH = 0.8
SEED = 42
SCAN_MAX_FUNC_LINES = 40
SCAN_MAX_FUNC_CHARS = 1600
EXTRA_ROOTS = (
    ("local-venv-site-packages",
     "/home/alexis/Documents/projets/snn/.venv/lib/python3.14/site-packages"),
    ("uvpy311-stdlib",
     "/home/alexis/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/lib/python3.11"),
    ("uvpy312-stdlib",
     "/home/alexis/.local/share/uv/python/cpython-3.12.16-linux-x86_64-gnu/lib/python3.12"),
    ("uvtools-graphifyy-site-packages",
     "/home/alexis/.local/share/uv/tools/graphifyy/lib/python3.12/site-packages"),
    ("uvcache-archive-site-packages",
     "/home/alexis/.cache/uv/archive-v0/gVTGwiObDiiLeWFd/lib/python3.14/site-packages"),
)
MAX_PER_FUNC = 2
MAX_PER_MODULE = 6
# 10% of random_10 buffer slots: D1 0.1*800=80 -> 8; D2 0.1*2000=200 -> 20
STAGE_QUOTAS = {"D1": 8, "D2": 20}
BUFFER = {"D1": {"n_earlier": 800, "random_10_buffer": 80},
          "D2": {"n_earlier": 2000, "random_10_buffer": 200}}
REF_FILES = {
    "realcode_eval": EVAL_PATH,
    "calib": RUNS / "b2fix_arena_calib_rows.jsonl",
    "calib_v11": RUNS / "b2fix_arena_calib_v11_rows.jsonl",
    "arena_eval_r2": RUNS / "b2fix_arena_eval_r2_rows.jsonl",
    "arena_eval_r1": RUNS / "b2fix_arena_eval_rows.jsonl",
    "ladder": RUNS / "b2fix_arena_ladder.jsonl",
}
TOK_RE = re.compile(r"[a-z0-9_]+")
CODE_RE = re.compile(r"```python\n(.*?)\n```", re.S)
INPUT_RE = re.compile(r"Input: x = (.*)")


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def toks(s: str) -> frozenset:
    return frozenset(TOK_RE.findall(s.lower()))


def jac(a: frozenset, b: frozenset) -> float:
    return 1.0 if (not a and not b) else len(a & b) / len(a | b)


def read_jsonl(p: Path) -> list:
    return [json.loads(l) for l in open(p) if l.strip()]


def group_of(t: str) -> str:
    return t if t in ("int", "str", "list") else "other"


def ref_code_prompt_input(r: dict):
    prompt = r.get("prompt")
    if prompt is None and "code" in r and "input_expr" in r:
        prompt = calib.forward_prompt(r)
    code = r.get("code")
    if code is None and prompt:
        m = CODE_RE.search(prompt)
        code = m.group(1) if m else None
    inp = r.get("input_expr", r.get("input"))
    if inp is None and prompt:
        m = INPUT_RE.search(prompt)
        inp = m.group(1).strip() if m else None
    if inp is not None and not isinstance(inp, str):
        inp = repr(inp)
    return code, inp, prompt


def main() -> None:
    t0 = time.time()
    eval_rows = read_jsonl(EVAL_PATH)
    assert len(eval_rows) == 100, len(eval_rows)
    eval_types = collections.Counter(r["output_type"] for r in eval_rows)
    eval_groups = collections.Counter()
    for t, n in eval_types.items():
        eval_groups[group_of(t)] += n

    # largest-remainder target mix for 28 anchors
    raw = {g: N_ANCHORS * eval_groups[g] / 100.0 for g in ("int", "str", "list", "other")}
    target = {g: int(math.floor(v)) for g, v in raw.items()}
    rem = N_ANCHORS - sum(target.values())
    for g, _ in sorted(raw.items(), key=lambda kv: (-(kv[1] - math.floor(kv[1])), kv[0]))[:rem]:
        target[g] += 1
    assert sum(target.values()) == N_ANCHORS

    # ---- reference sets: eval realcode + calib + arena eval + ladder ----
    ref_stats = {}
    ref_code_norm = {}
    ref_inputs = {}
    eval_real_norm, eval_real_toks = [], []
    for name, path in REF_FILES.items():
        rows = read_jsonl(path)
        n_code = n_inp = 0
        for r in rows:
            code, inp, prompt = ref_code_prompt_input(r)
            rid = r.get("id")
            if code is None:
                code = prompt or ""
            if code:
                nc = norm_text(code)
                ref_code_norm.setdefault(nc, (name, rid, toks(code)))
                n_code += 1
            if inp is not None:
                ref_inputs.setdefault(norm_text(inp), set()).add(name)
                n_inp += 1
                if name == "realcode_eval":
                    pass
            if prompt:
                if name == "realcode_eval":
                    eval_real_norm.append(norm_text(prompt))
                    eval_real_toks.append(toks(prompt))
        ref_stats[name] = {"rows": len(rows), "code_items": n_code,
                           "input_items": n_inp}
    ref_code_sets = list(ref_code_norm.items())
    eval_real_inputs = {norm_text(r.get("input_expr", "")): r.get("id") for r in eval_rows}
    eval_func_inputs = {(r.get("function"), norm_text(r.get("input_expr", "")))
                        for r in eval_rows}

    # ---- scan candidates (same roots + sandbox, relaxed function size) ----
    rc.MAX_FUNC_LINES = SCAN_MAX_FUNC_LINES
    rc.MAX_FUNC_CHARS = SCAN_MAX_FUNC_CHARS
    cands_all = rc.scan_candidates(roots=tuple(rc.SOURCE_ROOTS) + EXTRA_ROOTS)
    eval_keys = {(r["source_root"], r["source_file"], r["function"], r["call"])
                 for r in eval_rows}
    cands = [c for c in cands_all
             if (c["source_root"], c["source_file"], c["function"], c["call"])
             not in eval_keys]
    cands.sort(key=lambda c: (c["source_root"], c["source_file"],
                              c["function"], c["input_expr"]))

    # ---- disjointness pre-filter + collect clean candidates by group ----
    rejected = []
    clean = collections.defaultdict(list)
    seen_norm = set()
    seen_toks = []
    for c in cands:
        code = c["code"]
        nt, tt = norm_text(code), toks(code)
        inp_n = norm_text(c["input_expr"])
        reason = None
        if nt in ref_code_norm:
            reason = f"norm_code_eq:{ref_code_norm[nt][0]}:{ref_code_norm[nt][1]}"
        elif (c["function"], inp_n) in eval_func_inputs:
            reason = "func_input_eq:realcode_eval"
        else:
            best, best_ref = 0.0, None
            for nc, (rn, rid, rts) in ref_code_sets:
                j = jac(tt, rts)
                if j > best:
                    best, best_ref = j, f"{rn}:{rid}"
            p = calib.forward_prompt(c)
            pt, pn = toks(p), norm_text(p)
            best_p = 1.0 if pn in eval_real_norm else max(
                (jac(pt, et) for et in eval_real_toks), default=0.0)
            best_aa = max((jac(tt, st) for st in seen_toks), default=0.0)
            if best >= THRESH:
                reason = f"code_jaccard_ge_{THRESH}:{best:.3f}:{best_ref}"
            elif nt in seen_norm or best_aa >= THRESH:
                reason = f"anchor_dup_code_jaccard:{best_aa:.3f}"
        if reason:
            c = dict(c)
            c["_prompt_jaccard_max"] = round(best_p, 4)
            c["_prompt_dup"] = best_p >= THRESH
            rejected.append({"call": c["call"], "function": c["function"],
                             "source_file": c["source_file"],
                             "output_type": c["output_type"],
                             "reason": reason,
                             "prompt_jaccard_max": c["_prompt_jaccard_max"]})
            continue
        # tentatively remember accepted (also drops repeated functions of same group)
        c = dict(c)
        c["_prompt_jaccard_max"] = round(best_p, 4)
        c["_prompt_dup"] = best_p >= THRESH
        c["_group"] = group_of(c["output_type"])
        clean[c["_group"]].append(c)
        seen_norm.add(nt)
        seen_toks.append(tt)
    # Remove anchor-vs-anchor dups: keep first per group's clean ordering already unique
    # (seen_toks enforced in scan order); now parallel sandbox re-verify.
    clean_flat = [c for g in ("int", "str", "list", "other") for c in clean[g]]
    verified_ok, sandbox_fail = [], []
    with ThreadPoolExecutor(max_workers=16) as ex:
        futs = {ex.submit(rc.verify_candidate, c): c for c in clean_flat}
        ok_ids = set()
        for f in as_completed(futs):
            c = futs[f]
            res = f.result()
            if res.get("ok"):
                ok_ids.add(id(c))
            else:
                sandbox_fail.append({"call": c["call"], "function": c["function"],
                                     "source_file": c["source_file"],
                                     "output_type": c["output_type"],
                                     "reason": res.get("reason")})
    clean_passed = collections.defaultdict(list)
    for c in clean_flat:
        if id(c) in ok_ids:
            clean_passed[c["_group"]].append(c)
    for g in clean_passed:
        clean_passed[g].sort(key=lambda c: (c["source_root"], c["source_file"],
                                             c["function"], c["input_expr"]))

    # ---- selection: group quotas, round-robin across modules/functions ----
    def _pick(g: str, need: int) -> list:
        cands_g = clean_passed[g]
        by_mod = collections.defaultdict(list)
        for c in cands_g:
            by_mod[(c["source_root"], c["source_file"])].append(c)
        mods = sorted(by_mod)
        used_func, used_mod = collections.Counter(), collections.Counter()
        order = []
        while len(order) < need and any(by_mod[m] for m in mods):
            progressed = False
            for m in mods:
                if not by_mod[m] or used_mod[m] >= MAX_PER_MODULE:
                    continue
                pick = None
                for i, c in enumerate(by_mod[m]):
                    if used_func[(m, c["function"])] < MAX_PER_FUNC:
                        pick = i
                        break
                if pick is None:
                    continue
                c = by_mod[m].pop(pick)
                order.append(c)
                used_func[(m, c["function"])] += 1
                used_mod[m] += 1
                progressed = True
                if len(order) >= need:
                    break
            if not progressed:
                break
        for c in order:
            cands_g.remove(c)
        return order

    selected = []
    shortfall = {}
    for g in ("int", "str", "list", "other"):
        got = _pick(g, target[g])
        selected.extend(got)
        if len(got) < target[g]:
            shortfall[g] = target[g] - len(got)
    missing = sum(shortfall.values())
    # honest fallback: fill missing slots from remaining clean verified rows of
    # other groups (largest target ratio first), recording the deviation.
    fill_order = sorted(("int", "str", "list", "other"),
                        key=lambda g: (-target[g], g))
    fill_counts = collections.Counter()
    while missing > 0:
        progressed = False
        for g in fill_order:
            if missing <= 0:
                break
            got = _pick(g, 1)
            if got:
                selected.extend(got)
                fill_counts[g] += 1
                missing -= 1
                progressed = True
        if not progressed:
            break
    if len(selected) < N_ANCHORS:
        raise SystemExit(f"only {len(selected)} clean verified anchors < {N_ANCHORS}")

    # ---- stage split: D1 quota 8 / D2 quota 20, stratified per group, seeded ----
    rng = random.Random(f"{SEED}:random_10:anchors")
    q1_raw = {g: STAGE_QUOTAS["D1"] * sum(1 for c in selected if c["_group"] == g) / N_ANCHORS
              for g in ("int", "str", "list", "other")}
    q1 = {g: int(math.floor(v)) for g, v in q1_raw.items()}
    rem1 = STAGE_QUOTAS["D1"] - sum(q1.values())
    for g, _ in sorted(q1_raw.items(), key=lambda kv: (-(kv[1] - math.floor(kv[1])), kv[0]))[:rem1]:
        q1[g] += 1
    stage_of = {}
    for g in ("int", "str", "list", "other"):
        gs = [c for c in selected if c["_group"] == g]
        rng.shuffle(gs)
        for i, c in enumerate(gs):
            stage_of[id(c)] = "D1" if i < q1[g] else "D2"

    # ---- emit rows (mirror realcanary eval row schema) ----
    rows = []
    for c in selected:
        p = calib.forward_prompt(c)
        rows.append({
            "id": None,
            "call": c["call"],
            "code": c["code"],
            "input_expr": c["input_expr"],
            "output_type": c["output_type"],
            "expected_literal": c["expected_literal"],
            "canonical_output": c["expected_literal"],
            "function": c["function"],
            "family": c["family"],
            "source_root": c["source_root"],
            "source_file": c["source_file"],
            "source_lineno": c["source_lineno"],
            "source_sha256": c["source_sha256"],
            "anchor_stage": stage_of[id(c)],
            "prompt_jaccard_max_vs_eval": c.get("_prompt_jaccard_max"),
            "prompt_dup_vs_eval_ge_0.8": bool(c.get("_prompt_dup")),
            "prompt_format": "step4_forward",
            "prompt_template": "b2fix_arena_calib.FORWARD_TEMPLATE",
            "answer_format": "OUT: <repr(result) Python literal>",
            "grade_rule": "first ^OUT: payload; ast.literal_eval; repr(parsed) == expected_literal",
            "prompt": p,
        })
    rows.sort(key=lambda r: (r["anchor_stage"], r["output_type"], r["source_root"],
                             r["source_file"], r["function"], r["input_expr"]))
    for i, r in enumerate(rows):
        r["id"] = f"anchor-{i:04d}"
    data = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode()
    OUT_PATH.write_bytes(data)
    out_sha = hashlib.sha256(data).hexdigest()

    # ---- final verification metrics ----
    group_counts = collections.Counter(group_of(r["output_type"]) for r in rows)
    type_counts = collections.Counter(r["output_type"] for r in rows)
    stage_counts = collections.Counter(r["anchor_stage"] for r in rows)
    stage_group = {st: dict(collections.Counter(group_of(r["output_type"]) for r in rows
                                                if r["anchor_stage"] == st))
                   for st in STAGE_QUOTAS}
    lit_ok = all(repr(ast.literal_eval(r["expected_literal"])) == r["expected_literal"]
                 for r in rows)
    max_eval_prompt_j = max_ref_code_j = max_aa_j = 0.0
    row_toks = [toks(r["code"]) for r in rows]
    for i, r in enumerate(rows):
        pt = toks(r["prompt"])
        for et in eval_real_toks:
            max_eval_prompt_j = max(max_eval_prompt_j, jac(pt, et))
        rt = row_toks[i]
        for nc, (rn, rid, rts) in ref_code_sets:
            max_ref_code_j = max(max_ref_code_j, jac(rt, rts))
        for j in range(i + 1, len(rows)):
            max_aa_j = max(max_aa_j, jac(rt, row_toks[j]))
    id_overlap = sorted({r["id"] for r in rows} & {r["id"] for r in eval_rows})
    call_overlap = sorted({r["call"] for r in rows} & {r["call"] for r in eval_rows})
    code_norm_overlap = [r["id"] for r in rows if norm_text(r["code"]) in ref_code_norm]
    func_input_overlap = [r["id"] for r in rows
                          if (r["function"], norm_text(r["input_expr"])) in eval_func_inputs]
    eval_input_literal_eq = [r["id"] for r in rows
                             if norm_text(r["input_expr"]) in eval_real_inputs]
    incidental_input_eq = {}
    for ds in REF_FILES:
        ids = [r["id"] for r in rows
               if ds in ref_inputs.get(norm_text(r["input_expr"]), ())]
        incidental_input_eq[ds] = {"count": len(ids), "ids_sample": ids[:5]}
    rej_reason_tally = dict(collections.Counter(x["reason"].split(":")[0] for x in rejected))
    tmpl_sha = hashlib.sha256(calib.FORWARD_TEMPLATE.encode()).hexdigest()
    report = {
        "n_anchors": len(rows),
        "anchor_file": str(OUT_PATH),
        "anchors_sha256": out_sha,
        "eval_realcode_n": len(eval_rows),
        "eval_realcode_output_type_counts": dict(eval_types),
        "eval_realcode_group_counts": dict(eval_groups),
        "target_group_counts_28": target,
        "anchor_group_counts": dict(group_counts),
        "group_target_shortfall": shortfall,
        "shortfall_fill_from_other_groups": dict(fill_counts),
        "prompt_dup_vs_eval_flagged_rows": [r["id"] for r in rows
                                            if r.get("prompt_dup_vs_eval_ge_0.8")],
        "anchor_type_counts": dict(type_counts),
        "anchor_stage_counts": dict(stage_counts),
        "anchor_stage_group_counts": stage_group,
        "buffer_design": {
            "D1": {"n_earlier": BUFFER["D1"]["n_earlier"],
                   "random_10_buffer": BUFFER["D1"]["random_10_buffer"],
                   "anchors": STAGE_QUOTAS["D1"],
                   "random_kept": BUFFER["D1"]["random_10_buffer"] - STAGE_QUOTAS["D1"]},
            "D2": {"n_earlier": BUFFER["D2"]["n_earlier"],
                   "random_10_buffer": BUFFER["D2"]["random_10_buffer"],
                   "anchors": STAGE_QUOTAS["D2"],
                   "random_kept": BUFFER["D2"]["random_10_buffer"] - STAGE_QUOTAS["D2"]},
        },
        "near_duplicate_threshold": THRESH,
        "scan": {"roots": [f"{k}:{v}" for k, v in tuple(rc.SOURCE_ROOTS) + EXTRA_ROOTS],
                 "eval_roots": [f"{k}:{v}" for k, v in rc.SOURCE_ROOTS],
                 "base_limits": {"MAX_FUNC_LINES": 40, "MAX_FUNC_CHARS": 1600},
                 "anchor_limits": {"MAX_FUNC_LINES": SCAN_MAX_FUNC_LINES,
                                   "MAX_FUNC_CHARS": SCAN_MAX_FUNC_CHARS},
                 "n_candidates_scanned": len(cands_all),
                 "n_candidates_after_eval_key_excl": len(cands),
                 "n_rejected_prefilter": len(rejected),
                 "n_clean_prefilter": len(clean_flat),
                 "n_verified_sandbox_ok": len(ok_ids),
                 "n_sandbox_failed": len(sandbox_fail),
                 "sandbox_fail_sample": sandbox_fail[:5]},
        "disjointness": {
            "ref_stats": ref_stats,
            "unique_ref_code": len(ref_code_norm),
            "unique_ref_input_literals": len(ref_inputs),
            "id_overlap_eval": id_overlap,
            "call_overlap_eval": call_overlap,
            "code_norm_overlap_all_refs": code_norm_overlap,
            "func_input_overlap_eval": func_input_overlap,
            "input_literal_eq_eval": {"count": len(eval_input_literal_eq),
                                      "ids_sample": eval_input_literal_eq[:5]},
            "incidental_input_literal_eq_by_dataset": incidental_input_eq,
            "max_code_jaccard_vs_all_refs": round(max_ref_code_j, 4),
            "max_prompt_jaccard_vs_eval_realcode": round(max_eval_prompt_j, 4),
            "max_code_jaccard_anchor_vs_anchor": round(max_aa_j, 4),
            "prefilter_rejected_total": len(rejected),
            "prefilter_rejected_reason_tally": rej_reason_tally,
            "prefilter_rejected_by_type": dict(collections.Counter(
                x["output_type"] for x in rejected)),
            "prefilter_rejected_sample": rejected[:8],
            "clean_passed_by_group": {g: len(clean_passed[g])
                                      for g in ("int", "str", "list", "other")},
        },
        "protocol": {
            "prompt_template": "b2fix_arena_calib.FORWARD_TEMPLATE",
            "prompt_template_sha256": tmpl_sha,
            "answer_format": "OUT: <repr(result) Python literal>",
            "grade_rule": "first ^OUT: payload; ast.literal_eval; repr(parsed) == expected_literal",
            "expected_literal_repr_roundtrip_ok": lit_ok,
            "labels": "expected_literal = repr(actual sandbox result); each selected row re-verified here with b2fix_arena_realcanary.verify_candidate (isolated subprocess python -I -S, timeout 2s, restricted builtins, no network)",
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    REPORT_JSON.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("WROTE", OUT_PATH, "rows", len(rows), "sha", out_sha)
    print("groups", dict(group_counts), "types", dict(type_counts))
    print("stages", dict(stage_counts), stage_group)
    print("scan", json.dumps(report["scan"], sort_keys=True))
    print("disjoint", json.dumps({k: v for k, v in report["disjointness"].items()
                                  if k not in ("ref_stats", "prefilter_rejected_sample")},
                                 sort_keys=True))
    print("ref_stats", json.dumps(ref_stats, sort_keys=True))
    print("lit_ok", lit_ok, "tmpl_sha", tmpl_sha, "elapsed", report["elapsed_sec"])


if __name__ == "__main__":
    main()
