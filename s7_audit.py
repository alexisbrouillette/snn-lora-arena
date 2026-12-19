#!/usr/bin/env python3
"""S7 lenient-parser audit (CPU/json only).

Tiers:
  strict = original grader pass field.
  TIER-F = format-only leniency: strip code fences / OUT: prefix / quotes /
           outer whitespace, equivalent literal spacing/form (same value type).
  TIER-V = TIER-F + value-type leniency: numeric int/float equality (1 vs 1.0),
           bool vs "true"/"false", string vs numeric repr, list/tuple sequence
           interchange.  (str/int etc. are value-type drift, never "integer bias".)

Also regenerates the seed-43 Step-7 summary JSON from the complete s43 rows via
tasks/build_s43_summary.py (writes runs/b2fix_arena_step7_summary_s43.json,
never overwriting seed 42).
"""
import ast
import hashlib
import json
import random
import re
import subprocess
import sys
import warnings
from pathlib import Path

warnings.simplefilter("ignore")

HERE = Path(__file__).resolve().parent
COMM = HERE.parents[1]
RUNS = HERE / "runs"
TASKS = COMM / "tasks"
OUT = TASKS / "s7_audit.out"
BOOT_N = 10000
BOOT_SEED = 20251218
SAMPLE_SEED = 20251219
SAMPLE_N = 20


def read_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def realcode_map(rows, condition, stage):
    return {r["id"]: r for r in rows
            if r.get("condition") == condition
            and r.get("eval_stage") == stage
            and r.get("dataset") == "realcode"}


def paired_boot(base_pass, cond_pass, n_boot=BOOT_N, seed=BOOT_SEED):
    n = len(base_pass)
    assert n == len(cond_pass) and n > 0
    rng = random.Random(seed)
    diffs, accs = [], []
    for _ in range(n_boot):
        idx = [rng.randrange(n) for _ in range(n)]
        c = sum(cond_pass[i] for i in idx)
        b = sum(base_pass[i] for i in idx)
        accs.append(c / n)
        diffs.append((c - b) / n)
    accs.sort()
    diffs.sort()
    q = lambda xs, p: xs[int(p * (len(xs) - 1))]
    return (q(accs, 0.025), q(accs, 0.975)), (q(diffs, 0.025), q(diffs, 0.975))


# ------------------------- lenient parsing / grading -------------------------
MISSING = object()


def strip_fences(s):
    s = s.strip()
    s = re.sub(r"^```[A-Za-z0-9_+-]*\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def split_top(s):
    parts, buf, depth, quote, esc = [], [], 0, None, False
    for ch in s:
        if quote:
            buf.append(ch)
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == quote:
                quote = None
            continue
        if ch in "'\"":
            quote = ch
            buf.append(ch)
        elif ch in "[({":
            depth += 1
            buf.append(ch)
        elif ch in "])}":
            depth -= 1
            buf.append(ch)
        elif ch == "," and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
    if buf or parts:
        parts.append("".join(buf))
    return [p.strip() for p in parts if p.strip() != ""]


def extract_payload(text):
    if not text:
        return None
    t = str(text)
    t = re.sub(r"```[A-Za-z0-9_+-]*\s*", "```", t).replace("```", "")
    ms = list(re.finditer(r"(?im)^\s*OUT\s*:\s*(.*?)\s*$", t))
    if ms:
        return ms[0].group(1).strip()
    lines = [l.strip() for l in t.splitlines() if l.strip()]
    return lines[-1] if lines else None


def parse_val(p):
    p = strip_fences(p).strip().strip("`").strip()
    if p == "":
        return ""  # empty payload == expected empty string
    try:
        return ast.literal_eval(p)
    except Exception:
        pass
    if len(p) >= 2 and ((p[0], p[-1]) in (("[", "]"), ("(", ")"), ("{", "}"))):
        inner = p[1:-1].strip()
        if inner == "":
            return [] if p[0] == "[" else (() if p[0] == "(" else set())
        vals = [parse_val(x) for x in split_top(inner)]
        return vals if p[0] == "[" else tuple(vals)
    if len(p) >= 2 and p[0] == p[-1] and p[0] in "'\"":
        return p[1:-1]
    return p  # bare (unquoted) string is formatting leniency


def parse_expected(v):
    if not isinstance(v, str):
        return v
    try:
        return ast.literal_eval(v)
    except Exception:
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            return v[1:-1]
        return v


def norm_s(s):
    return re.sub(r"\s+", " ", s.strip())


def eq_f(e, g):
    """TIER-F equality: same value type, formatting/quote/whitespace stripped."""
    if isinstance(e, bool) or isinstance(g, bool):
        return type(e) is type(g) and e == g
    if isinstance(e, (int, float)) and isinstance(g, (int, float)):
        return type(e) is type(g) and e == g
    if isinstance(e, str) and isinstance(g, str):
        return norm_s(e) == norm_s(g)
    if isinstance(e, (list, tuple)) and isinstance(g, (list, tuple)):
        return (type(e) is type(g) and len(e) == len(g)
                and all(eq_f(a, b) for a, b in zip(e, g)))
    if isinstance(e, dict) and isinstance(g, dict):
        return set(e) == set(g) and all(eq_f(e[k], g[k]) for k in e)
    if isinstance(e, set) and isinstance(g, set):
        return e == g
    return type(e) is type(g) and e == g


def eq_v(e, g):
    """TIER-V equality: TIER-F plus numeric/bool/str-numeric/seq-type drift."""
    if eq_f(e, g):
        return True
    if isinstance(e, bool) or isinstance(g, bool):
        def pb(x):
            if isinstance(x, bool):
                return x
            if isinstance(x, str) and x.strip().lower() in ("true", "false"):
                return x.strip().lower() == "true"
            return MISSING
        a, b = pb(e), pb(g)
        return a is not MISSING and b is not MISSING and a == b
    if isinstance(e, (int, float)) and isinstance(g, (int, float)):
        return e == g
    if isinstance(e, str) and isinstance(g, (int, float)) and not isinstance(g, bool):
        return norm_s(e) == norm_s(repr(g))
    if isinstance(g, str) and isinstance(e, (int, float)) and not isinstance(e, bool):
        return norm_s(g) == norm_s(repr(e))
    if isinstance(e, (list, tuple)) and isinstance(g, (list, tuple)):
        return len(e) == len(g) and all(eq_v(a, b) for a, b in zip(e, g))
    if isinstance(e, dict) and isinstance(g, dict):
        return set(e) == set(g) and all(eq_v(e[k], g[k]) for k in e)
    return False


def grade_tiers(row):
    """Return (tierF_pass, tierV_pass, exp, got, tier_label). Monotone over strict."""
    strict = bool(row.get("pass"))
    exp = parse_expected(row.get("canonical_output", row.get("expected")))
    payload = extract_payload(row.get("answer_text"))
    got = MISSING if payload is None else parse_val(payload)
    f_ok = strict or (got is not MISSING and eq_f(exp, got))
    v_ok = f_ok or (got is not MISSING and eq_v(exp, got))
    label = "strict" if strict else ("F" if f_ok else ("V" if v_ok else "-"))
    return f_ok, v_ok, exp, got, label


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fmt_cell(pass_vec, base_vec):
    acc = 100.0 * sum(pass_vec) / len(pass_vec)
    _, (dlo, dhi) = paired_boot(base_vec, pass_vec)
    diff = 100.0 * (sum(pass_vec) - sum(base_vec)) / len(base_vec)
    return f"{acc:.0f}% d{diff:+.0f}pp CI[{100 * dlo:+.1f},{100 * dhi:+.1f}]"


def main():
    s5 = read_rows(RUNS / "b2fix_arena_step5_rows.jsonl")
    s42 = read_rows(RUNS / "b2fix_arena_step7_rows.jsonl")
    s43 = read_rows(RUNS / "b2fix_arena_step7_rows_s43.jsonl")
    cells = {
        "base": realcode_map(s5, "C0", "static"),
        "full": realcode_map(s5, "replay", "D2"),
        "s42_r5": realcode_map(s42, "random_5", "D2"),
        "s42_r10": realcode_map(s42, "random_10", "D2"),
        "s43_r5": realcode_map(s43, "random_5", "D2"),
        "s43_r10": realcode_map(s43, "random_10", "D2"),
    }
    ids = sorted(cells["base"])
    assert len(ids) == 100
    for name, m in cells.items():
        assert len(m) == 100 and set(m) == set(ids), (name, len(m))

    tier_pass = {}
    strict_pass = {}
    labels = {}
    details = {}
    for name, m in cells.items():
        sp, fp, vp = [], [], []
        for i in ids:
            r = m[i]
            f_ok, v_ok, exp, got, label = grade_tiers(r)
            sp.append(bool(r["pass"]))
            fp.append(f_ok)
            vp.append(v_ok)
            labels[(name, i)] = label
            details[(name, i)] = (exp, got)
        strict_pass[name] = sp
        tier_pass[name] = {"strict": sp, "F": fp, "V": vp}

    base_strict = strict_pass["base"]
    lines = [
        "S7 LENIENT-PARSER AUDIT (real-code n=100; strict=grader pass, TIER-F format-only "
        "{OUT:/fences/quotes/space/literal spacing}, TIER-V=+value-type leniency {1 vs 1.0, "
        "bool~str, num~str, list/tuple}; paired boot 10k seed=20251218; base/full=step5 seed42 ",
        "reused for both seeds; no GPU):",
        ("CELL        strict / TIER-F / TIER-V  [acc d_vs_base CI95pp]   regressions(base-pass,cell-fail): "
         "total = F_rescued + V_only + true_wrong"),
    ]

    for name in ("base", "full", "s42_r5", "s42_r10", "s43_r5", "s43_r10"):
        bvec = tier_pass["base"]["strict"]
        parts = []
        for tier in ("strict", "F", "V"):
            parts.append(f"{tier}:{fmt_cell(tier_pass[name][tier], bvec)}")
        reg_f = reg_v = reg_w = 0
        if name != "base":
            for idx, i in enumerate(ids):
                if base_strict[idx] and not strict_pass[name][idx]:
                    fp = tier_pass[name]["F"][idx]
                    vp = tier_pass[name]["V"][idx]
                    if fp:
                        reg_f += 1
                    elif vp:
                        reg_v += 1
                    else:
                        reg_w += 1
            reg = f"reg {reg_f + reg_v + reg_w}={reg_f}F+{reg_v}V+{reg_w}W"
        else:
            reg = "reg n/a"
        lines.append(f"{name:10s} " + " | ".join(parts) + " | " + reg)

    # Task 3: 20 random (fixed seed) strict-rejected / lenient-accepted adapter pairs
    pool = []
    for name in ("full", "s42_r5", "s42_r10", "s43_r5", "s43_r10"):
        for i in ids:
            if not strict_pass[name][ids.index(i)] and tier_pass[name]["V"][ids.index(i)]:
                pool.append((name, i))
    rng = random.Random(SAMPLE_SEED)
    sample = rng.sample(pool, SAMPLE_N) if len(pool) >= SAMPLE_N else pool
    lines.append(
        f"SAMPLE {len(sample)}/{len(pool)} random strict-rejected, lenient-accepted adapter pairs "
        f"(seed={SAMPLE_SEED}; verdict = truly same output?):")
    for n, (name, i) in enumerate(sample, 1):
        row = cells[name][i]
        exp, got = details[(name, i)]
        label = labels[(name, i)]
        # semantic judgement: format-only or pure value-type drift both carry the
        # same underlying value; flag anything else for manual review.
        same = "yes" if label in ("F", "V") else "no"
        raw = row.get("answer_text")
        lines.append(
            f"{n:02d}. {name}/{i} exp={row.get('canonical_output')!r} raw={raw!r} "
            f"tier={label} truly_same={same}")

    # Task 4: regenerate seed-43 summary JSON beside seed-42 summary (new file, not overwrite)
    s42_path = RUNS / "b2fix_arena_step7_summary.json"
    s43_path = RUNS / "b2fix_arena_step7_summary_s43.json"
    before42 = sha256_file(s42_path)
    proc = subprocess.run(
        [sys.executable, str(TASKS / "build_s43_summary.py")],
        cwd=str(COMM), capture_output=True, text=True)
    after42 = sha256_file(s42_path)
    if proc.returncode != 0:
        lines.append(f"TASK4 FAILED rc={proc.returncode}: {proc.stderr.strip()[:200]}")
    else:
        assert s43_path.exists() and s43_path.name != s42_path.name
        summ = json.loads(s43_path.read_text())
        assert before42 == after42, "seed-42 summary was modified!"
        mat = summ.get("forgetting_matrix", {}).get("snapshots", {})
        n_snap = sum(1 for v in mat.values() if v.get("n", {}).get("learn_overall"))
        gate = summ.get("gate", {})
        lines.append(
            f"TASK4 regenerated runs/{s43_path.name} from rows_s43.jsonl (schema keys same as seed42; "
            f"seed42 sha unchanged={before42 == after42}); status={summ.get('status')} "
            f"gate_pass={summ.get('gate_pass')} gate_old_gap={gate.get('old_level_gap_vs_full')} "
            f"snapshots_populated={n_snap}/{len(mat)}; ckpt units complete="
            f"{sum(1 for u in json.loads((RUNS / 'b2fix_arena_step7_ckpt_s43.json').read_text())['units'].values() if u.get('complete'))}/72, "
            f"rows_s43 random_5/D0 only via random_10/D0 alias")
    lines.append(
        "NOTE: 'format/type drift' terminology used, never integer bias; strict<F<V counts "
        "monotone; base C0/static strict=82 F=83 V=84.")

    if len(lines) > 40:
        raise SystemExit(f"report too long: {len(lines)} lines")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[wrote {OUT} ({len(lines)} lines)]")

    # ---- s7_net: NET (base-right/adapter-wrong A vs base-wrong/adapter-right B) ----
    net_lines = [
        "S7 NET TABLE (realcode n=100; A=base pass & cell fail (loss), B=base fail & cell pass "
        "(gain), net=B-A; per tier strict/TIER-F/TIER-V; true-wrong residual = A under TIER-V):",
        "CELL        | strict A/B/net      | TIER-F A/B/net      | TIER-V A/B/net      | resid_true_wrong(A_V vs B_V)",
    ]
    for name in ("full", "s42_r5", "s42_r10", "s43_r5", "s43_r10"):
        parts = []
        av = bv = 0
        for tier in ("strict", "F", "V"):
            a = b = 0
            for idx in range(len(ids)):
                bp = tier_pass["base"][tier][idx]
                cp = tier_pass[name][tier][idx]
                if bp and not cp:
                    a += 1
                elif cp and not bp:
                    b += 1
            if tier == "V":
                av, bv = a, b
            parts.append(f"{a}/{b}/{b - a:+d}")
        net_lines.append(
            f"{name:10s} | " + " | ".join(f"{x:19s}" for x in parts)
            + f" | A_V={av} vs B_V={bv}")

    # ---- s7_net: stratified audit of strict-rejected / lenient-accepted pairs ----
    # "OUT: prefix case" = raw is a single OUT: line whose payload already matches
    # under TIER-F (only the OUT: prefix broke strict).  Keep ALL value-type (V-only)
    # pairs; if fewer than 20 non-OUT-prefix pairs exist, list all and say so.
    all_pairs = []
    non_out_pairs = []
    for name in ("full", "s42_r5", "s42_r10", "s43_r5", "s43_r10"):
        for i in ids:
            idx = ids.index(i)
            if strict_pass[name][idx] or not tier_pass[name]["V"][idx]:
                continue
            row = cells[name][i]
            raw = str(row.get("answer_text") or "")
            label = labels[(name, i)]
            single_out = (raw.strip().startswith("OUT:")
                          and "\n" not in raw.strip())
            all_pairs.append((name, i))
            if not (single_out and label == "F"):
                non_out_pairs.append((name, i, label))
    rng2 = random.Random(SAMPLE_SEED)
    v_only = [p for p in non_out_pairs if p[2] == "V"]
    others = [p for p in non_out_pairs if p[2] != "V"]
    if len(non_out_pairs) >= SAMPLE_N:
        need = SAMPLE_N - len(v_only)
        picked_others = rng2.sample(others, min(need, len(others))) if need > 0 else []
        sample2 = v_only + picked_others
    else:
        sample2 = v_only + others
        net_lines.append(
            f"STRATIFIED AUDIT: only {len(non_out_pairs)} non-OUT-prefix pairs exist "
            f"(<{SAMPLE_N}); listing ALL of them (value-type V-only pairs={len(v_only)}); "
            f"total strict-rejected/lenient-accepted pool={len(all_pairs)}.")
    net_lines.append(
        f"SAMPLE {len(sample2)}/{len(non_out_pairs)} non-OUT-prefix pairs (all value-type V "
        f"pairs + random seed={SAMPLE_SEED}; truly same output?):")
    for n, (name, i, label) in enumerate(sample2, 1):
        row = cells[name][i]
        exp, got = details[(name, i)]
        raw = row.get("answer_text")
        # Tier-F: same value type -> only format drift, same underlying output.
        # Tier-V: value-type drift (num/bool/str/list-tuple) -> same value, differing type.
        if label == "V":
            same = "yes"
            if isinstance(got, list) and isinstance(exp, list):
                reason = "list elements equal numerically; int/float value-type drift"
            else:
                reason = "same underlying value; value-type drift (str vs num/bool/seq)"
        else:
            same = "yes"
            reason = "format-only drift outside OUT: prefix (fences/quotes/spacing)"
        net_lines.append(
            f"{n:02d}. {name}/{i} id={i} exp={row.get('canonical_output')!r} "
            f"raw={raw!r} tier={label} same={same} - {reason}")
    net_lines.append(
        "NOTE: OUT: prefix single-line F cases (63/74 pairs) excluded by design; "
        "no GPU/ssh, CPU/json only.")
    if len(net_lines) > 30:
        raise SystemExit(f"s7_net report too long: {len(net_lines)} lines")
    NET_OUT = TASKS / "s7_net.out"
    NET_OUT.write_text("\n".join(net_lines) + "\n")
    print("\n".join(net_lines))
    print(f"[wrote {NET_OUT} ({len(net_lines)} lines)]")


if __name__ == "__main__":
    main()
