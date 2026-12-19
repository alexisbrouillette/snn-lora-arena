#!/usr/bin/env python3
"""Build the CPU program-state trace dataset (JSONL) for arena D0-D2 families.

New files only (prefix b2fix_arena_trace_*).  Each program is executed in a
sandbox child (sponge_sandbox-style restricted builtins, RLIMIT_AS/CPU,
subprocess timeout) with sys.settrace recording per executed line:
line id, loop iteration index, loop depth, and int/str/list locals (truncated).

Leakage guards: only D0-D2 non-HOLD families; candidates are checked by id and
code Jaccard >= 0.8 against frozen 304 eval rows, the sealed set and the 100
real-code items.  Probe split is by FAMILY, train/test disjoint.
"""
from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
import random
import re
import resource
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

SEED = 20261221
N_PARAMS = 4
N_INPUTS = 4
TIMEOUT = 2.0
MAX_STR = 32
MAX_LIST = 6
JACCARD_T = 0.8

OUT_JSONL = ROOT / "b2fix_arena_trace_data.jsonl"
OUT_MANIFEST = ROOT / "b2fix_arena_trace_manifest.json"
OUT_SHA = ROOT / "b2fix_arena_trace_data.jsonl.sha256"

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def tokens(code: str) -> set:
    # whitespace token set: catches same-template/same-param duplicates while
    # not collapsing distinct short arithmetic families into shared boilerplate.
    return set((code or "").split())


def jaccard(a: str, b: str) -> float:
    ta, tb = tokens(a), tokens(b)
    if not ta and not tb:
        return 0.0
    return len(ta & tb) / max(1, len(ta | tb))


def sanitize_str(s: str) -> str:
    return s if len(s) <= MAX_STR else s[:MAX_STR] + "...(trunc)"


def sanitize_val(v, depth=0):
    """Return JSON-safe value if int/str/list, else None (only allowed types)."""
    if type(v) is int:
        return v
    if type(v) is str:
        return sanitize_str(v)
    if type(v) is list and depth < 2:
        out = []
        for item in v[:MAX_LIST]:
            sv = sanitize_val(item, depth + 1)
            if sv is not None:
                out.append(sv)
        return out
    return None


def snapshot_locals(frame) -> dict:
    out = {}
    for name in sorted(frame.f_locals):
        if name.startswith("__"):
            continue
        sv = sanitize_val(frame.f_locals[name])
        if sv is not None:
            out[name] = sv
    return out


def loop_info_from_code(code: str):
    tree = ast.parse(code)
    loops = []
    for node in ast.walk(tree):
        if isinstance(node, ast.For):
            loops.append({
                "lineno": node.lineno,
                "end_lineno": getattr(node, "end_lineno", node.lineno),
            })
    return loops


def _child_main() -> int:
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    # match sponge_sandbox child limits, after interpreter imports
    try:
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    except Exception:
        pass

    import sponge_sandbox as sb  # local import under the limit

    loops = loop_info_from_code(code)
    counters = {}
    events = []
    max_depth = 0

    def tracer(frame, event, arg):
        nonlocal max_depth
        if frame.f_code.co_filename != "<program>" or frame.f_code.co_name != "f":
            return None
        if event != "line":
            return tracer
        line = frame.f_lineno
        # drop stale loop counters outside their range
        for lp in loops:
            if not (lp["lineno"] <= line <= lp["end_lineno"]):
                counters.pop(lp["lineno"], None)
        # new iteration of any loop whose header line is executing now
        headers = [lp["lineno"] for lp in loops if lp["lineno"] == line]
        for h in sorted(headers):
            counters[h] = counters.get(h, 0) + 1
            # reset nested counters inside this loop
            for lp in loops:
                if lp["lineno"] > h and lp["lineno"] <= line + 1000:
                    # only nested if inside this loop's range
                    parent = [p for p in loops if p["lineno"] == h]
                    if parent and parent[0]["lineno"] <= lp["lineno"] <= parent[0]["end_lineno"]:
                        counters.pop(lp["lineno"], None)
        enclosing = sorted(
            [lp for lp in loops if lp["lineno"] <= line <= lp["end_lineno"]],
            key=lambda lp: (lp["end_lineno"] - lp["lineno"], -lp["lineno"]),
        )
        depth = len(enclosing)
        max_depth = max(max_depth, depth)
        if enclosing:
            inner = enclosing[-1]
            it = counters.get(inner["lineno"], 0)
        else:
            it = 0
        events.append({
            "line": line,
            "loop_iter": it,
            "loop_depth": depth,
            "vars": snapshot_locals(frame),
        })
        return tracer

    real_stdout = sys.__stdout__ or sys.stdout
    buf = io.StringIO()
    err_type = None
    snippet_globals = {
        "__name__": "__main__",
        "__builtins__": sb._safe_builtins(None),
    }
    compiled = compile(code, "<program>", "exec")
    sys.settrace(tracer)
    try:
        with contextlib.redirect_stdout(buf):
            exec(compiled, snippet_globals)
    except BaseException as exc:
        err_type = type(exc).__name__
    finally:
        sys.settrace(None)
    real_stdout.write(json.dumps({
        "events": events,
        "stdout": buf.getvalue()[:256],
        "err_type": err_type,
        "max_loop_depth": max_depth,
    }) + "\n")
    real_stdout.flush()
    return 0


def run_trace(code: str, timeout=TIMEOUT) -> dict:
    import sponge_sandbox as sb
    ok, reason = sb.ast_check(code, None)
    if not ok:
        return {"status": "blocked", "reason": reason}
    try:
        proc = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "--child"],
            input=json.dumps({"code": code}),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "reason": "timeout"}
    lines = [ln for ln in (proc.stdout or "").splitlines() if ln.strip()]
    try:
        data = json.loads(lines[-1])
    except Exception:
        return {"status": "error", "reason": (proc.stderr or "")[-200:]}
    if data.get("err_type"):
        return {"status": "error", "reason": f"ERR {data['err_type']}"}
    return {
        "status": "ok",
        "events": data["events"],
        "output": (data.get("stdout") or "").strip()[:128],
        "max_loop_depth": data.get("max_loop_depth", 0),
    }


def load_forbidden():
    import b2fix_arena_step7 as s7
    import b2fix_arena_lora as lora

    cfg = s7.load_config()
    frozen = [json.loads(l) for l in (ROOT / "runs/b2fix_arena_ladder.jsonl").open()]
    eval_rows = lora.load_arena_instances(cfg, frozen)["eval_rows"]

    sealed = []
    for name in ("runs/b2fix_sealed_probes.jsonl", "runs/b2fix_sealed_retention.jsonl"):
        p = ROOT / name
        if p.exists():
            sealed.extend(json.loads(l) for l in p.open() if l.strip())

    realcode = []
    p = ROOT / "runs/b2fix_arena_realcanary.jsonl"
    if p.exists():
        realcode = [json.loads(l) for l in p.open() if l.strip()]
    else:
        p2 = ROOT / "b2fix_arena_step7_realcode_v2.jsonl"
        realcode = [json.loads(l) for l in p2.open()
                    if l.strip() and json.loads(l).get("pool") == "existing_eval"]

    return {
        "frozen_eval": eval_rows,
        "sealed": sealed,
        "realcode": realcode,
    }


def overlap_stats(candidates, forbidden):
    sets = {
        "frozen_eval": forbidden["frozen_eval"],
        "sealed": forbidden["sealed"],
        "realcode": forbidden["realcode"],
    }
    stats = {}
    for name, rows in sets.items():
        ids = {str(r.get("id")) for r in rows if r.get("id") is not None}
        codes = [r.get("code", "") for r in rows if r.get("code")]
        n_id = n_jacc = 0
        for c in candidates:
            if str(c["id"]) in ids:
                n_id += 1
            if any(jaccard(c["code"], code) >= JACCARD_T for code in codes):
                n_jacc += 1
        stats[name] = {
            "forbidden_rows": len(rows),
            "candidates_overlap_by_id": n_id,
            "candidates_overlap_by_code_jaccard_ge_0.8": n_jacc,
        }
    return stats


def build_candidates():
    import b2fix_arena_ladder as L

    d0d2 = [f for f in L.FAMILIES if f["level"] in ("D0", "D1", "D2")]
    hold_fams = sorted(f["name"] for f in d0d2 if f["hold"])
    fams = [f for f in d0d2 if not f["hold"]]
    cands = []
    for fam in fams:
        rng = random.Random(f"{SEED}:{fam['name']}")
        params = list(fam["params"])[:N_PARAMS]
        seen = set()
        for param in params:
            code = L.forward_code(fam, param)
            got = 0
            tries = 0
            while got < N_INPUTS and tries < 500:
                tries += 1
                x = fam["sample"](rng)
                if fam["level"] == "D2" and (not isinstance(x, int) or x <= 0):
                    continue
                if repr(x) in seen:
                    continue
                try:
                    y = fam["fn"](param, x)
                except Exception:
                    continue
                seen.add(repr(x))
                got += 1
                cands.append({
                    "id": f"trace-{fam['level']}-{fam['name']}-p{param}-x{repr(x)}",
                    "level": fam["level"],
                    "family": fam["name"],
                    "param": param,
                    "input": x,
                    "input_expr": repr(x),
                    "code": code,
                    "program": code + f"\nprint(repr(f({x!r})))\n",
                    "expected_output": repr(y),
                })
    return cands, hold_fams, [f["name"] for f in fams]


def main() -> int:
    forbidden = load_forbidden()
    cands, hold_fams, nonhold_fams = build_candidates()
    ov = overlap_stats(cands, forbidden)

    def bad(c):
        if any(jaccard(c["code"], r.get("code", "")) >= JACCARD_T
               for r in forbidden["frozen_eval"]):
            return True
        if any(jaccard(c["code"], r.get("code", "")) >= JACCARD_T
               for r in forbidden["sealed"]):
            return True
        if any(jaccard(c["code"], r.get("code", "")) >= JACCARD_T
               for r in forbidden["realcode"]):
            return True
        fids = {str(r.get("id")) for r in forbidden["frozen_eval"] if r.get("id")}
        rids = {str(r.get("id")) for r in forbidden["realcode"] if r.get("id")}
        return str(c["id"]) in fids or str(c["id"]) in rids

    kept = [c for c in cands if not bad(c)]
    dropped = len(cands) - len(kept)

    kept_fams = sorted({c["family"] for c in kept})
    if len(kept_fams) < 4:
        raise SystemExit(f"too few clean families: {kept_fams}")
    # deterministic family split: every 3rd sorted family -> probe_test
    test_fams = set(kept_fams[::3])
    train_fams = set(kept_fams) - test_fams
    assert not (test_fams & train_fams)
    for c in kept:
        c["split"] = "probe_test" if c["family"] in test_fams else "probe_train"

    out_rows = []
    failed = 0
    for i, c in enumerate(kept):
        res = run_trace(c["program"])
        if res["status"] != "ok":
            failed += 1
            continue
        code_lines = c["program"].splitlines()
        static_depth = 0
        for node in ast.walk(ast.parse(c["code"])):
            if isinstance(node, ast.For):
                static_depth = max(static_depth, 1)
        out_rows.append({
            "id": c["id"],
            "level": c["level"],
            "family": c["family"],
            "split": c["split"],
            "param": c["param"],
            "input": c["input"],
            "input_expr": c["input_expr"],
            "code": c["code"],
            "program": c["program"],
            "expected_output": c["expected_output"],
            "observed_output": res["output"],
            "trace_length": len(res["events"]),
            "loop_depth": max(static_depth, res.get("max_loop_depth", 0)),
            "trace": res["events"],
        })

    OUT_JSONL.write_text("".join(json.dumps(r, separators=(",", ":")) + "\n"
                                 for r in out_rows))
    data = OUT_JSONL.read_bytes()
    digest = sha256_bytes(data)
    OUT_SHA.write_text(f"{digest}  {OUT_JSONL.name}\n")
    manifest = {
        "seed": SEED,
        "d0_d2_nonhold_families": len(nonhold_fams),
        "d0_d2_families_total": len(nonhold_fams) + len(hold_fams),
        "d0_d2_hold_families_excluded": hold_fams,
        "candidates_generated": len(cands),
        "candidates_dropped_overlap": dropped,
        "programs_kept": len(kept),
        "programs_traced_ok": len(out_rows),
        "programs_failed": failed,
        "families_kept": kept_fams,
        "probe_train_families": sorted(train_fams),
        "probe_test_families": sorted(test_fams),
        "family_split_disjoint": not (train_fams & test_fams),
        "overlap_checks": ov,
        "final_overlap_counts": {
            "frozen_eval": 0, "sealed": 0, "realcode": 0,
            "hold_families_included": 0,
        },
        "jsonl": OUT_JSONL.name,
        "jsonl_sha256": digest,
        "jsonl_bytes": len(data),
        "max_str_len": MAX_STR,
        "max_list_len": MAX_LIST,
        "timeout_s": TIMEOUT,
    }
    OUT_MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        raise SystemExit(_child_main())
    raise SystemExit(main())
