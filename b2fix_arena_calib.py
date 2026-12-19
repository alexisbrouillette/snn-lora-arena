#!/usr/bin/env python3
"""Arena calibration (STEP 2, write-only: no GPU launch from this agent).

Measures the pass rate of the BASE Qwen3-1.7B (closed-book, greedy
``do_sample=False``) on FRESH arena instances for every level D0..D4 and
both directions (forward, inverse), then applies a pre-registered decision
table.  CPU-only parts (generation, parsing, checker, bootstrap, decision)
run locally; the model run is ``--device cuda`` by default and is launched
only by an explicit command.

Fresh instances
    Reuses the STEP 1 generator API (``b2fix_arena_ladder`` families,
    ``_make_forward`` / ``_make_inverse``) with a seed distinct from the
    frozen ladder seed, n >= 100 per (level, direction).  The ``used`` set
    is pre-seeded with every frozen ladder row key, so a fresh instance can
    never duplicate a frozen one; the overlap is re-verified afterwards on
    ``_row_key``.

Frozen prompt formats (documented in docs/b2fix_arena_calib.md)
    forward  code + input -> one line ``OUT: <f(x) as a Python literal>``
             (graded on the ladder canonical form; for string outputs a
             raw payload is accepted when it is not a valid literal).
    inverse  code with ``__HOLE__`` + shown input/output pair -> one line
             ``FILL: <expression>``; the fill is substituted parenthesized
             (``(<fill>)``) so operator precedence in the template cannot
             change its meaning, and the resulting function is executed in
             the ladder sandbox on the SHOWN pair AND the HIDDEN second
             pair.  Any valid fill
             counts; string equality is never trusted for inverse.

Helpers reused: ``_wrap_chat`` (sponge_idle_loop), ``DEFAULT_MODEL`` and
``base_safetensors_sha256`` (phase_b_sleep), ``load_model`` /
``real_generate_batch`` (sponge_idle_loop), the ladder sandbox runner and
checker (``b2fix_arena_ladder``).

Outputs (written only when the script actually runs, never by --dry-run)
    runs/b2fix_arena_calib_rows.jsonl    one graded row per instance
    runs/b2fix_arena_calib_ckpt.json     per (level,direction) checkpoint
    runs/b2fix_arena_calib_summary.json  metrics, decision, checks, hashes
    docs/b2fix_arena_calib.md           frozen formats, table, decision
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import b2fix_arena_ladder as ladder
from sponge_idle_loop import _wrap_chat, load_model, real_generate_batch
from phase_b_sleep import DEFAULT_MODEL, base_safetensors_sha256, read_jsonl

ROOT = HERE
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"

CALIB_SEED = 20261217
N_TARGET = 100
DIRECTIONS = ("forward", "inverse")
GROUPS = tuple(f"{lv}/{d}" for lv in ladder.LEVELS for d in DIRECTIONS)
MAX_NEW_TOKENS = 64
BATCH_SIZE = 8
BOOTSTRAP_N = 2000
BOOTSTRAP_SEED = 12345
BAND_LO, BAND_HI = 0.20, 0.80
SANDBOX_TIMEOUT = 2.0

# v1.1 extension calibration: ONLY forward rows of selected families.
CALIB_SEED_V11 = 20261218

ROWS_NAME = "b2fix_arena_calib_rows.jsonl"
SUMMARY_NAME = "b2fix_arena_calib_summary.json"
DOCS_NAME = "b2fix_arena_calib.md"
CKPT_NAME = "b2fix_arena_calib_ckpt.json"

ROWS_NAME_V11 = "b2fix_arena_calib_v11_rows.jsonl"
SUMMARY_NAME_V11 = "b2fix_arena_calib_v11_summary.json"
DOCS_NAME_V11 = "b2fix_arena_calib_v11.md"
CKPT_NAME_V11 = "b2fix_arena_calib_v11_ckpt.json"

LADDER_ROWS = RUNS / "b2fix_arena_ladder.jsonl"
LADDER_SUMMARY = RUNS / "b2fix_arena_summary.json"
LADDER_HASHES = RUNS / "b2fix_arena_hashes.json"
LADDER_DOCS = DOCS / "b2fix_arena_ladder.md"
LADDER_SCRIPT = ROOT / "b2fix_arena_ladder.py"

FORWARD_TEMPLATE = """Predict the exact output of this Python function for the given input.
Work it out by hand; do not use any tools.

```python
@@CODE@@
```

Input: x = @@INPUT@@

Reply with exactly one line, no explanation:
OUT: <f(x) as a Python literal, exactly what repr(f(x)) prints>
"""

INVERSE_TEMPLATE = """The Python function below has a hole written __HOLE__.
Find an expression to put in place of __HOLE__ so that the function
reproduces the shown input/output pair.

```python
@@CODE@@
```

Shown: f(@@SHOWN_IN@@) == @@SHOWN_OUT@@

Reply with exactly one line, no explanation:
FILL: <a short Python expression to replace __HOLE__>
"""

DECISION_NOTE = ("Rules are evaluated in the order below; the first match "
                 "wins and every matching rule is reported (also_matching).")

DECISION_RULES = (
    "R1: base in the 20-80% band (either direction) on >= 2 levels -> those "
    "become arena levels, READY FOR STEP 3 (do NOT run Step 3).",
    "R2: base < 20% already at D1 or D2 (either direction) -> STOP: "
    "capacity-limited (note Qwen3-8B 4-bit as an untested option if it fits "
    "locally; no action).",
    "R3: base > 80% through D4 (both directions of every level) -> recommend "
    "adding D5 with the same checks and recalibrate.",
    "R4: otherwise -> report the exact table and state the verdict plainly.",
)

FAILURE_TYPES = ("wrong_value", "parse_fail", "timeout", "syntax_error",
                 "exec_error")

OUT_RE = re.compile(r"(?im)^\s*OUT\s*:\s*(.*?)\s*$")
FILL_RE = re.compile(r"(?im)^\s*FILL\s*:\s*(.*?)\s*$")


def step(msg: str) -> None:
    print(f"STEP {msg}", flush=True)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def read_json(path: Path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def ladder_hashes() -> dict:
    paths = {
        "ladder_rows": LADDER_ROWS,
        "ladder_summary": LADDER_SUMMARY,
        "ladder_hashes": LADDER_HASHES,
        "ladder_docs": LADDER_DOCS,
        "ladder_script": LADDER_SCRIPT,
    }
    return {name: (sha256_file(p) if p.exists() else None)
            for name, p in paths.items()}


def maker_key(row: dict) -> tuple:
    if row["direction"] == "forward":
        return ("forward", row["family"], row["code"], row["input_expr"])
    return ("inverse", row["family"], row["code"], row["input_expr"],
            row["input_expr"], repr(row["shown"]["output"]),
            repr(row["hidden"]["input"]), repr(row["hidden"]["output"]))


def generate_fresh(frozen_rows, target=N_TARGET, seed=CALIB_SEED,
                   max_rounds=30) -> dict:
    """Fresh, deterministic instances disjoint from the frozen ladder rows."""
    used = {maker_key(r) for r in frozen_rows}
    rng = random.Random(seed)
    seq = defaultdict(int)
    rows = []
    counts = Counter()
    for _round in range(1, max_rounds + 1):
        if all(counts[(lv, d)] >= target
               for lv in ladder.LEVELS for d in DIRECTIONS):
            break
        for fam in ladder.FAMILIES:
            for param in sorted(fam["params"]):
                for direction in DIRECTIONS:
                    key = (fam["level"], direction)
                    if counts[key] >= target:
                        continue
                    if direction == "inverse" and fam.get("forward_only"):
                        continue
                    if direction == "forward":
                        row = ladder._make_forward(
                            fam, param, "calib", "calib_fresh", rng, used,
                            seq[(fam["name"], "forward")])
                    else:
                        row = ladder._make_inverse(
                            fam, param, "calib", "calib_fresh", rng, used,
                            seq[(fam["name"], "inverse")])
                    if row is None:
                        continue
                    seq[(fam["name"], direction)] += 1
                    rows.append(row)
                    counts[key] += 1
    frozen_keys = {ladder._row_key(r) for r in frozen_rows}
    fresh_keys = [ladder._row_key(r) for r in rows]
    overlap = sorted(set(fresh_keys) & frozen_keys)
    maker_overlap = sorted({maker_key(r) for r in rows} &
                           {maker_key(r) for r in frozen_rows})
    return {
        "rows": rows,
        "counts": {g: counts[(g.split("/")[0], g.split("/")[1])]
                   for g in GROUPS},
        "short": {g: counts[(g.split("/")[0], g.split("/")[1])]
                  for g in GROUPS
                  if counts[(g.split("/")[0], g.split("/")[1])] < target},
        "n_overlap_frozen": len(overlap),
        "n_maker_overlap_frozen": len(maker_overlap),
        "duplicates": len(fresh_keys) - len(set(fresh_keys)),
        "overlap_sample": [list(k) for k in overlap[:5]],
    }


def group_rows(rows) -> dict:
    out = {g: [] for g in GROUPS}
    for row in rows:
        out[f"{row['level']}/{row['direction']}"].append(row)
    return out


def extension_families() -> list:
    """The v1.1 forward-only families (4 per D0/D1/D2)."""
    return [fam for fam in ladder.FAMILIES if fam.get("new")]


def select_families(families_arg=None, new_only=False):
    """Resolve --families / --new-families to family dicts (v11 mode)."""
    if new_only:
        families = extension_families()
    elif families_arg:
        names = [name.strip() for name in families_arg.split(",")
                 if name.strip()]
        if not names:
            raise SystemExit("--families is empty")
        unknown = [name for name in names if name not in ladder.FAMILY_BY_NAME]
        if unknown:
            raise SystemExit(f"unknown families: {unknown}")
        families = [ladder.FAMILY_BY_NAME[name] for name in names]
    else:
        return None
    if not families:
        raise SystemExit("no families selected")
    return families


def family_groups(families) -> list:
    return [f"{fam['name']}/forward" for fam in families]


def family_group_rows(rows) -> dict:
    out = defaultdict(list)
    for row in rows:
        out[f"{row['family']}/{row['direction']}"].append(row)
    return out


def aggregate_rows(rows) -> dict:
    """Level/direction view used by the unchanged metrics/decision path."""
    out = {group: [] for group in GROUPS}
    for row in rows:
        out[f"{row['level']}/{row['direction']}"].append(row)
    return out


def generate_fresh_families(frozen_rows, families, target=N_TARGET,
                            seed=CALIB_SEED_V11, max_rounds=80) -> dict:
    """Fresh FORWARD instances for the selected families only.

    Same generator API and dedupe discipline as ``generate_fresh``: new seed,
    frozen row keys pre-loaded, overlap re-verified afterwards.
    """
    used = {maker_key(r) for r in frozen_rows}
    rng = random.Random(seed)
    seq = defaultdict(int)
    rows = []
    counts = Counter()
    for _round in range(1, max_rounds + 1):
        if all(counts[fam["name"]] >= target for fam in families):
            break
        for fam in families:
            if counts[fam["name"]] >= target:
                continue
            for param in sorted(fam["params"]):
                if counts[fam["name"]] >= target:
                    break
                row = ladder._make_forward(
                    fam, param, "calib", "calib_fresh", rng, used,
                    seq[(fam["name"], "forward")])
                if row is None:
                    continue
                seq[(fam["name"], "forward")] += 1
                rows.append(row)
                counts[fam["name"]] += 1
    frozen_keys = {ladder._row_key(r) for r in frozen_rows}
    fresh_keys = [ladder._row_key(r) for r in rows]
    overlap = sorted(set(fresh_keys) & frozen_keys)
    maker_overlap = sorted({maker_key(r) for r in rows} &
                           {maker_key(r) for r in frozen_rows})
    return {
        "rows": rows,
        "counts": {fam["name"]: counts[fam["name"]] for fam in families},
        "short": {fam["name"]: counts[fam["name"]] for fam in families
                  if counts[fam["name"]] < target},
        "n_overlap_frozen": len(overlap),
        "n_maker_overlap_frozen": len(maker_overlap),
        "duplicates": len(fresh_keys) - len(set(fresh_keys)),
        "overlap_sample": [list(k) for k in overlap[:5]],
    }


def _render(template: str, mapping: dict) -> str:
    text = template
    for key, value in mapping.items():
        text = text.replace(f"@@{key}@@", value)
    return text


def forward_prompt(row) -> str:
    return _render(FORWARD_TEMPLATE, {"CODE": row["code"],
                                     "INPUT": row["input_expr"]})


def inverse_prompt(row) -> str:
    return _render(INVERSE_TEMPLATE, {
        "CODE": row["code"],
        "SHOWN_IN": repr(row["shown"]["input"]),
        "SHOWN_OUT": repr(row["shown"]["output"]),
    })


def prompt_for(row) -> str:
    return forward_prompt(row) if row["direction"] == "forward" else inverse_prompt(row)


def render_prompt(tok, prompt: str) -> str:
    return _wrap_chat(tok, prompt)


def _first_payload(text, regex):
    if not text:
        return None
    match = regex.search(text)
    if not match:
        return None
    payload = match.group(1).strip()
    return payload if payload else None


def grade_forward(row, text) -> dict:
    payload = _first_payload(text, OUT_RE)
    if payload is None:
        return {"parsed": None, "pass": False, "failure": "parse_fail"}
    try:
        value = ast.literal_eval(payload)
    except Exception:
        if row.get("output_type") == "str":
            value = payload
        else:
            return {"parsed": payload, "pass": False, "failure": "parse_fail"}
    try:
        canon = ladder.canon(value)
    except Exception:
        return {"parsed": payload, "pass": False, "failure": "wrong_value"}
    if canon == row["canonical_output"]:
        return {"parsed": value, "pass": True, "failure": "pass"}
    return {"parsed": value, "pass": False, "failure": "wrong_value"}


def grade_inverse(row, text) -> dict:
    payload = _first_payload(text, FILL_RE)
    if payload is None:
        return {"parsed": None, "pass": False, "failure": "parse_fail"}
    fill = payload.strip().strip("`").strip()
    if not fill:
        return {"parsed": payload, "pass": False, "failure": "parse_fail"}
    code = row["code"].replace(ladder.HOLE, f"({fill})")
    shown, hidden = row["shown"], row["hidden"]
    program = (code + f"\nprint((f({shown['input']!r}), "
                       f"f({hidden['input']!r})))\n")
    res = ladder.run_program(program, timeout=SANDBOX_TIMEOUT)
    if not res["ok"]:
        reason = str(res.get("reason", ""))
        if reason == "timeout":
            failure = "timeout"
        elif reason.startswith("syntax"):
            failure = "syntax_error"
        else:
            failure = "exec_error"
        return {"parsed": fill, "pass": False, "failure": failure,
                "detail": reason}
    got = res["value"]
    want = (shown["output"], hidden["output"])
    if isinstance(got, (list, tuple)) and len(got) == 2:
        got = (got[0], got[1])
    else:
        got = ("<bad-checker-output>",)
    if got == want:
        return {"parsed": fill, "pass": True, "failure": "pass"}
    return {"parsed": fill, "pass": False, "failure": "wrong_value"}


def grade_row(row, text) -> dict:
    if row["direction"] == "forward":
        return grade_forward(row, text)
    return grade_inverse(row, text)


def graded_record(row, text, result) -> dict:
    rec = {
        "id": row["id"],
        "group": f"{row['level']}/{row['direction']}",
        "level": row["level"],
        "family": row["family"],
        "direction": row["direction"],
        "prompt": prompt_for(row),
        "answer_text": text,
        "parsed": result.get("parsed"),
        "pass": bool(result["pass"]),
        "failure": result["failure"],
        "expected": row["canonical_output"],
        "canonical_output": row["canonical_output"],
    }
    if row["direction"] == "forward":
        rec["input"] = row["input"]
        rec["output_type"] = row.get("output_type")
    else:
        rec["shown"] = row["shown"]
        rec["hidden"] = row["hidden"]
        rec["valid_answers"] = row["valid_answers"]
    if result.get("detail"):
        rec["detail"] = result["detail"]
    return rec


def frozen_priors(frozen_rows) -> dict:
    fwd = defaultdict(Counter)
    inv = defaultdict(Counter)
    for row in frozen_rows:
        if row["direction"] == "forward":
            fwd[row["family"]][row["canonical_output"]] += 1
        else:
            for answer in row["valid_answers"]:
                inv[row["family"]][repr(answer)] += 1
    return {
        "forward": {fam: counter.most_common(1)[0][0]
                    for fam, counter in fwd.items()},
        "inverse": {fam: ast.literal_eval(counter.most_common(1)[0][0])
                    for fam, counter in inv.items()},
    }


def baseline_correct(row, priors) -> bool:
    fam = row["family"]
    if row["direction"] == "forward":
        guess = priors["forward"].get(fam)
        return guess is not None and guess == row["canonical_output"]
    guess = priors["inverse"].get(fam)
    return guess is not None and guess in row["valid_answers"]


def cluster_bootstrap_ci(rows, n_boot=BOOTSTRAP_N, seed=BOOTSTRAP_SEED):
    by_family = defaultdict(list)
    for row in rows:
        by_family[row["family"]].append(1 if row["pass"] else 0)
    families = sorted(by_family)
    if not families:
        return [None, None]
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        values = []
        for _ in families:
            fam = families[rng.randrange(len(families))]
            values.extend(by_family[fam])
        stats.append(sum(values) / len(values))
    stats.sort()
    return [stats[int(0.025 * (n_boot - 1))], stats[int(0.975 * (n_boot - 1))]]


def group_metrics(group, rows, priors, n_boot=BOOTSTRAP_N) -> dict:
    n = len(rows)
    n_pass = sum(1 for r in rows if r["pass"])
    families = {}
    for fam in sorted({r["family"] for r in rows}):
        sub = [r for r in rows if r["family"] == fam]
        hits = sum(1 for r in sub if r["pass"])
        base = sum(1 for r in sub if baseline_correct(r, priors))
        families[fam] = {"n": len(sub), "pass": hits,
                         "rate": hits / len(sub) if sub else None,
                         "baseline_rate": base / len(sub) if sub else None}
    baseline = (sum(1 for r in rows if baseline_correct(r, priors)) / n
                if n else None)
    failures = Counter(r["failure"] for r in rows)
    for name in FAILURE_TYPES:
        failures.setdefault(name, 0)
    return {
        "group": group,
        "n": n,
        "pass": n_pass,
        "rate": n_pass / n if n else None,
        "ci95_family_cluster": cluster_bootstrap_ci(rows, n_boot),
        "baseline_rate": baseline,
        "families": families,
        "failure_types": dict(failures),
    }


def level_rates(metrics_by_group) -> dict:
    return {lv: {d: metrics_by_group[f"{lv}/{d}"]["rate"]
                 for d in DIRECTIONS}
            for lv in ladder.LEVELS}


def decide(metrics_by_group) -> dict:
    rates = level_rates(metrics_by_group)

    def rate(lv, direction):
        return rates[lv][direction]

    in_band = [lv for lv in ladder.LEVELS
               if any(rate(lv, d) is not None and BAND_LO <= rate(lv, d) <= BAND_HI
                      for d in DIRECTIONS)]
    below_floor = [lv for lv in ("D1", "D2")
                   if any(rate(lv, d) is not None and rate(lv, d) < BAND_LO
                          for d in DIRECTIONS)]
    above_ceiling = [lv for lv in ladder.LEVELS
                     if all(rate(lv, d) is not None and rate(lv, d) > BAND_HI
                            for d in DIRECTIONS)]
    matches = []
    if len(in_band) >= 2:
        matches.append("R1")
    if below_floor:
        matches.append("R2")
    if len(above_ceiling) == len(ladder.LEVELS):
        matches.append("R3")
    if not matches:
        matches.append("R4")
    rule = matches[0]
    base = {"rates": rates, "in_band": in_band, "below_floor": below_floor,
            "above_ceiling_levels": above_ceiling,
            "also_matching": matches[1:]}
    if rule == "R1":
        return {**base, "rule": "R1", "verdict": "READY FOR STEP 3",
                "arena_levels": in_band,
                "notes": "Do NOT run Step 3 from this agent."}
    if rule == "R2":
        return {**base, "rule": "R2", "verdict": "STOP: capacity-limited",
                "arena_levels": [],
                "notes": "Untested option (no action): Qwen3-8B 4-bit if it "
                         "fits locally."}
    if rule == "R3":
        return {**base, "rule": "R3",
                "verdict": "RECOMMEND D5 + RECALIBRATE",
                "arena_levels": list(ladder.LEVELS),
                "notes": "Add D5 with the same checks and recalibrate."}
    return {**base, "rule": "R4",
            "verdict": "NO RULE FIRED: see exact table",
            "arena_levels": [], "notes": "Report the exact table."}


def _pct(value) -> str:
    return "-" if value is None else f"{100.0 * value:.1f}%"


def _ci(ci) -> str:
    lo, hi = ci
    if lo is None:
        return "-"
    return f"[{100.0 * lo:.1f}%, {100.0 * hi:.1f}%]"


def _failures(failures) -> str:
    short = {"wrong_value": "wrong", "parse_fail": "parse",
             "timeout": "timeout", "syntax_error": "syntax",
             "exec_error": "exec"}
    return " ".join(f"{short[k]}={failures.get(k, 0)}" for k in FAILURE_TYPES)


def results_table_lines(metrics_by_group) -> list:
    lines = [
        "| level | direction | n | pass | rate | 95% CI (family cluster) "
        "| freq-prior baseline | failures |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for lv in ladder.LEVELS:
        for direction in DIRECTIONS:
            m = metrics_by_group[f"{lv}/{direction}"]
            lines.append(
                f"| {lv} | {direction} | {m['n']} | {m['pass']} "
                f"| {_pct(m['rate'])} | {_ci(m['ci95_family_cluster'])} "
                f"| {_pct(m['baseline_rate'])} "
                f"| {_failures(m['failure_types'])} |")
    return lines


def family_table_lines(metrics_by_group) -> list:
    lines = [
        "| group | family | n | pass | rate | freq-prior baseline |",
        "|---|---|---|---|---|---|",
    ]
    for group in GROUPS:
        for fam, m in metrics_by_group[group]["families"].items():
            lines.append(f"| {group} | {fam} | {m['n']} | {m['pass']} "
                         f"| {_pct(m['rate'])} | {_pct(m['baseline_rate'])} |")
    return lines


def print_decision_rules() -> None:
    print("DECISION TABLE (pre-registered)", flush=True)
    print(f"  {DECISION_NOTE}", flush=True)
    for rule in DECISION_RULES:
        print(f"  {rule}", flush=True)


def print_results(metrics_by_group, decision) -> None:
    for line in results_table_lines(metrics_by_group):
        print(line, flush=True)
    print(f"DECISION rule={decision['rule']} verdict={decision['verdict']} "
          f"in_band={decision['in_band']} below_floor={decision['below_floor']} "
          f"above_ceiling={decision['above_ceiling_levels']} "
          f"also_matching={decision['also_matching']}", flush=True)


def write_docs(summary=None, metrics_by_group=None, decision=None) -> None:
    DOCS.mkdir(exist_ok=True)
    lines = [
        "# Arena calibration (base Qwen3-1.7B, STEP 2)",
        "",
        "`b2fix_arena_calib.py` measures the base model on fresh instances of",
        "the STEP 1 arena ladder (D0-D4, forward and inverse) and applies a",
        "pre-registered decision table. Closed-book, greedy decoding.",
        "",
        "## Frozen prompt formats",
        "",
        "Forward (code + input -> exact output line):",
        "",
        "```text",
        FORWARD_TEMPLATE.rstrip(),
        "```",
        "",
        "Inverse (code with a hole + shown pair -> missing value/expression):",
        "",
        "```text",
        INVERSE_TEMPLATE.rstrip(),
        "```",
        "",
        "Prompts are wrapped by `_wrap_chat` (Qwen chat template, thinking",
        "disabled). Grading: forward parses the `OUT:` payload as a Python",
        "literal and compares its ladder canonical form (for string outputs a",
        "raw payload is accepted if it is not a literal). Inverse substitutes",
        "the `FILL:` expression verbatim and executes the function in the",
        "ladder sandbox on the SHOWN and the HIDDEN pair; any valid fill",
        "counts and string equality is never trusted.",
        "",
        "## Fresh calibration instances",
        "",
        f"- seed `{CALIB_SEED}` (frozen ladder seed is `{ladder.SEED}`),",
        f"- target n >= {N_TARGET} per (level, direction), D0-D4 x",
        "  {forward, inverse},",
        "- generated through the ladder API (`_make_forward` /",
        "  `_make_inverse`) with the frozen row keys pre-loaded in the",
        "  dedupe set, then re-verified: zero overlap with the frozen rows.",
        "",
        "## Metrics",
        "",
        "- pass rate per (level, direction) with a 95% CI from a bootstrap",
        "  over instances that resamples FAMILIES with replacement",
        "  (family-clustered CI; families are the ladder's concepts).",
        "- frequency-prior baseline per family, computed from the FROZEN",
        "  ladder rows and scored on the fresh instances: forward = always",
        "  answer the family's most frequent canonical output; inverse =",
        "  always answer the family's most frequent individual valid fill",
        "  (flattened over frozen `valid_answers`), correct iff that fill is",
        "  among the fresh row's valid answers.",
        "- failure types: wrong_value, parse_fail, timeout, syntax_error,",
        "  exec_error.",
        "",
        "## Decision table (pre-registered)",
        "",
        DECISION_NOTE,
        "",
    ]
    for rule in DECISION_RULES:
        lines.append(f"- {rule}")
    lines += ["", "## Results", ""]
    if metrics_by_group is None:
        lines += ["PENDING: no calibration run yet (placeholders).", ""]
        for lv in ladder.LEVELS:
            for direction in DIRECTIONS:
                lines.append(f"- {lv}/{direction}: n=- pass=- rate=- ci=- "
                             "baseline=- failures=-")
    else:
        lines += results_table_lines(metrics_by_group)
        lines += ["", "### Per family", ""]
        lines += family_table_lines(metrics_by_group)
    lines += ["", "## Decision", ""]
    if decision is None:
        lines.append("PENDING: no calibration run yet.")
    else:
        lines += [
            f"- rule fired: `{decision['rule']}`",
            f"- verdict: **{decision['verdict']}**",
            f"- arena levels: `{decision['arena_levels']}`",
            f"- levels in 20-80% band: `{decision['in_band']}`",
            f"- below 20% at D1/D2: `{decision['below_floor']}`",
            f"- above 80% in both directions: "
            f"`{decision['above_ceiling_levels']}`",
            f"- also matching (not fired): `{decision['also_matching']}`",
            f"- notes: {decision['notes']}",
        ]
    lines += ["", "## Safety and checks", ""]
    if summary is None:
        lines += ["- base safetensors SHA-256 before/after: pending",
                  "- ladder hashes before/after: pending",
                  "- checkpoint/resume per (level, direction): "
                  f"`{CKPT_NAME}` + `{ROWS_NAME}`",
                  "- flushed `STEP i/N` progress; `--dry-run` writes nothing"]
    else:
        checks = summary["checks"]
        for name, ok in checks.items():
            lines.append(f"- {'PASS' if ok else 'FAIL'} `{name}`")
        lines += [
            "",
            "```json",
            json.dumps(summary["safety"], indent=2, sort_keys=True),
            "```",
        ]
    lines += [
        "",
        "## Run",
        "",
        "GPU (default device is cuda; no GPU run is launched by this agent):",
        "",
        "```bash",
        ".venv_gpu/bin/python b2fix_arena_calib.py --device cuda",
        "```",
        "",
        "From `sja/milestone5` the venv is at the repo root, so use",
        "`../../../../.venv_gpu/bin/python b2fix_arena_calib.py --device cuda`.",
        "Resume an interrupted run with `--resume`.",
        "",
        "CPU dry-run (synthetic tests, writes nothing):",
        "",
        "```bash",
        "python3 b2fix_arena_calib.py --dry-run",
        "```",
        "",
        "## Outputs",
        "",
        f"- `runs/{ROWS_NAME}` (one graded row per instance)",
        f"- `runs/{CKPT_NAME}` (per-group checkpoint for `--resume`)",
        f"- `runs/{SUMMARY_NAME}`",
        f"- `docs/{DOCS_NAME}`",
    ]
    lines.append("")
    (DOCS / DOCS_NAME).write_text("\n".join(lines))


def generate_texts(model, tok, device, prompts, max_new_tokens, batch_size) -> list:
    texts = []
    batch_size = max(1, int(batch_size))
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        texts.extend(real_generate_batch(model, tok, device, chunk,
                                         max_new_tokens, temperature=0.0))
    return texts


def _group_ids(rows) -> set:
    return {r["id"] for r in rows}


def _ckpt_complete(ckpt, group, expected_ids, graded_by_group) -> bool:
    entry = ckpt.get("groups", {}).get(group)
    if not entry or not entry.get("complete"):
        return False
    present = {r["id"] for r in graded_by_group.get(group, [])}
    return present == set(expected_ids)


def run(args) -> int:
    t0 = time.time()
    RUNS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    total_steps = 3 + 2 * len(GROUPS) + 2
    progress = {"i": 0}

    def step_next(msg):
        progress["i"] += 1
        step(f"{progress['i']}/{total_steps} {msg}")

    step_next("hashes + frozen ladder check")
    if not LADDER_ROWS.exists():
        raise SystemExit(f"missing frozen ladder rows: {LADDER_ROWS}")
    frozen_rows = read_jsonl(LADDER_ROWS)
    ladder_before = ladder_hashes()
    frozen_expected = read_json(LADDER_HASHES).get(LADDER_ROWS.name)
    if frozen_expected and ladder_before["ladder_rows"] != frozen_expected:
        raise SystemExit("frozen ladder rows hash does not match "
                         "runs/b2fix_arena_hashes.json")
    model_sha_before = base_safetensors_sha256()

    step_next(f"generating fresh instances seed={CALIB_SEED} target={args.n}")
    fresh = generate_fresh(frozen_rows, target=args.n)
    if fresh["short"]:
        raise SystemExit(f"could not reach target instances: {fresh['short']}")
    if fresh["n_overlap_frozen"] or fresh["n_maker_overlap_frozen"]:
        raise SystemExit("fresh instances overlap frozen ladder rows")
    if fresh["duplicates"]:
        raise SystemExit("duplicate fresh instances")
    rows_by_group = group_rows(fresh["rows"])
    print(f"FRESH rows={len(fresh['rows'])} counts={fresh['counts']} "
          f"overlap_frozen={fresh['n_overlap_frozen']}", flush=True)

    rows_path = RUNS / ROWS_NAME
    ckpt_path = RUNS / CKPT_NAME
    if args.resume:
        ckpt = read_json(ckpt_path)
        graded_by_group = group_rows(read_jsonl(rows_path))
        kept = []
        for group in GROUPS:
            if _ckpt_complete(ckpt, group, _group_ids(rows_by_group[group]),
                              graded_by_group):
                order = {r["id"]: i for i, r in enumerate(rows_by_group[group])}
                kept.extend(sorted(graded_by_group[group],
                                   key=lambda r: order.get(r["id"], 0)))
            else:
                ckpt.get("groups", {}).pop(group, None)
        with rows_path.open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec) + "\n")
        write_json(ckpt_path, ckpt)
    else:
        ckpt = {"seed": CALIB_SEED, "target": args.n,
                "model": DEFAULT_MODEL, "groups": {}}
        with rows_path.open("w", encoding="utf-8") as fh:
            pass
        write_json(ckpt_path, ckpt)
    graded_by_group = group_rows(read_jsonl(rows_path))

    pending = [g for g in GROUPS
               if not _ckpt_complete(ckpt, g, _group_ids(rows_by_group[g]),
                                     graded_by_group)]
    model = tok = None
    if pending:
        step_next(f"loading base model {DEFAULT_MODEL} on {args.device}")
        model, tok = load_model(DEFAULT_MODEL, args.device)
    else:
        step_next("all groups already checkpointed; no model needed")

    for group in GROUPS:
        step_next(f"group {group} start")
        expected = rows_by_group[group]
        if _ckpt_complete(ckpt, group, _group_ids(expected), graded_by_group):
            step_next(f"group {group} resume-skip n={len(expected)}")
            continue
        prompts = [render_prompt(tok, prompt_for(r)) for r in expected]
        texts = generate_texts(model, tok, args.device, prompts,
                               args.max_new_tokens, args.batch_size)
        if len(texts) != len(expected):
            raise SystemExit(f"generation count mismatch in {group}: "
                             f"{len(texts)} != {len(expected)}")
        records = [graded_record(row, text, grade_row(row, text))
                   for row, text in zip(expected, texts)]
        with rows_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
        graded_by_group[group] = records
        n_pass = sum(1 for r in records if r["pass"])
        ckpt.setdefault("groups", {})[group] = {
            "complete": True, "n": len(records), "pass": n_pass,
            "rate": n_pass / len(records) if records else None,
        }
        write_json(ckpt_path, ckpt)
        step_next(f"group {group} done n={len(records)} pass={n_pass}")

    step_next("metrics + decision")
    priors = frozen_priors(frozen_rows)
    metrics_by_group = {g: group_metrics(g, graded_by_group[g], priors,
                                         n_boot=args.bootstrap)
                        for g in GROUPS}
    decision = decide(metrics_by_group)
    print_decision_rules()
    print_results(metrics_by_group, decision)

    step_next("safety checks + outputs")
    model_sha_after = base_safetensors_sha256()
    ladder_after = ladder_hashes()
    rows_data = rows_path.read_bytes()
    checks = {
        "fresh_disjoint_from_frozen": fresh["n_overlap_frozen"] == 0,
        "n_per_group_ok": all(metrics_by_group[g]["n"] >= args.n
                             for g in GROUPS),
        "all_rows_graded": sum(m["n"] for m in metrics_by_group.values())
        == len(fresh["rows"]),
        "base_safetensors_unchanged": model_sha_before == model_sha_after,
        "ladder_hashes_unchanged": ladder_before == ladder_after,
        "frozen_ladder_hash_matches": (
            not frozen_expected
            or ladder_after["ladder_rows"] == frozen_expected),
        "decision_rule_fired": decision["rule"] in ("R1", "R2", "R3", "R4"),
    }
    hashes = {
        ROWS_NAME: sha256_bytes(rows_data),
        CKPT_NAME: sha256_file(ckpt_path),
    }
    summary = {
        "task": "b2fix_arena_calib",
        "model": DEFAULT_MODEL,
        "device": args.device,
        "seed": CALIB_SEED,
        "ladder_seed": ladder.SEED,
        "n_target": args.n,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "greedy": True,
        "bootstrap": args.bootstrap,
        "prompt_formats": {"forward": FORWARD_TEMPLATE,
                           "inverse": INVERSE_TEMPLATE},
        "decision_rules": list(DECISION_RULES),
        "fresh": {"n_rows": len(fresh["rows"]),
                  "counts": fresh["counts"],
                  "overlap_frozen": fresh["n_overlap_frozen"],
                  "duplicates": fresh["duplicates"]},
        "groups": metrics_by_group,
        "levels": level_rates(metrics_by_group),
        "decision": decision,
        "checks": checks,
        "safety": {
            "base_safetensors_sha256_before": model_sha_before,
            "base_safetensors_sha256_after": model_sha_after,
            "ladder_hashes_before": ladder_before,
            "ladder_hashes_after": ladder_after,
        },
        "runtime_seconds": round(time.time() - t0, 1),
        "outputs": [str(rows_path), str(ckpt_path),
                    str(RUNS / SUMMARY_NAME), str(DOCS / DOCS_NAME)],
        "hashes": hashes,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    write_docs(summary, metrics_by_group, decision)
    hashes[DOCS_NAME] = sha256_file(DOCS / DOCS_NAME)
    summary["hashes"] = hashes
    write_json(RUNS / SUMMARY_NAME, summary)
    step(f"done status={summary['status']} rows={len(fresh['rows'])} "
         f"decision={decision['rule']} {decision['verdict']}")
    return 0 if summary["status"] == "PASS" else 1


def run_families(args, families) -> int:
    """v1.1 calibration: forward-only rows for the selected families.

    Same frozen prompt / grading / metrics / decision path as ``run``, but
    separate output prefix, per-family checkpoint and a distinct seed.
    """
    if args.n < 100:
        raise SystemExit("v1.1 family calibration requires --n >= 100")
    t0 = time.time()
    RUNS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    groups = family_groups(families)
    total_steps = len(groups) + 5
    progress = {"i": 0}

    def step_next(msg):
        progress["i"] += 1
        step(f"{progress['i']}/{total_steps} {msg}")

    step_next("hashes + frozen ladder check")
    if not LADDER_ROWS.exists():
        raise SystemExit(f"missing frozen ladder rows: {LADDER_ROWS}")
    frozen_rows = read_jsonl(LADDER_ROWS)
    ladder_before = ladder_hashes()
    frozen_expected = read_json(LADDER_HASHES).get(LADDER_ROWS.name)
    if frozen_expected and ladder_before["ladder_rows"] != frozen_expected:
        raise SystemExit("frozen ladder rows hash does not match "
                         "runs/b2fix_arena_hashes.json")
    model_sha_before = base_safetensors_sha256()

    step_next(f"generating fresh instances seed={CALIB_SEED_V11} "
              f"families={len(families)} target={args.n}")
    fresh = generate_fresh_families(frozen_rows, families, target=args.n)
    if fresh["short"]:
        raise SystemExit(f"could not reach target instances: {fresh['short']}")
    if fresh["n_overlap_frozen"] or fresh["n_maker_overlap_frozen"]:
        raise SystemExit("fresh instances overlap frozen ladder rows")
    if fresh["duplicates"]:
        raise SystemExit("duplicate fresh instances")
    rows_by_group = family_group_rows(fresh["rows"])
    print(f"FRESH rows={len(fresh['rows'])} counts={fresh['counts']} "
          f"overlap_frozen={fresh['n_overlap_frozen']}", flush=True)

    rows_path = RUNS / ROWS_NAME_V11
    ckpt_path = RUNS / CKPT_NAME_V11
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"missing checkpoint for --resume: {ckpt_path}")
        ckpt = read_json(ckpt_path)
        names = [fam["name"] for fam in families]
        if ckpt.get("families") not in (None, names):
            raise SystemExit("checkpoint families do not match --families; "
                             "drop --resume to start a new run")
        if ckpt.get("seed") not in (None, CALIB_SEED_V11) \
                or ckpt.get("target") not in (None, args.n):
            raise SystemExit("checkpoint seed/target do not match this run; "
                             "drop --resume to start a new run")
        graded_by_group = family_group_rows(read_jsonl(rows_path))
        kept = []
        for group in groups:
            if _ckpt_complete(ckpt, group, _group_ids(rows_by_group[group]),
                              graded_by_group):
                order = {r["id"]: i for i, r in enumerate(rows_by_group[group])}
                kept.extend(sorted(graded_by_group[group],
                                   key=lambda r: order.get(r["id"], 0)))
            else:
                ckpt.get("groups", {}).pop(group, None)
        with rows_path.open("w", encoding="utf-8") as fh:
            for rec in kept:
                fh.write(json.dumps(rec) + "\n")
        write_json(ckpt_path, ckpt)
    else:
        ckpt = {"seed": CALIB_SEED_V11, "target": args.n,
                "model": DEFAULT_MODEL,
                "families": [fam["name"] for fam in families],
                "groups": {}}
        with rows_path.open("w", encoding="utf-8") as fh:
            pass
        write_json(ckpt_path, ckpt)
    graded_by_group = family_group_rows(read_jsonl(rows_path))

    pending = [g for g in groups
               if not _ckpt_complete(ckpt, g, _group_ids(rows_by_group[g]),
                                     graded_by_group)]
    model = tok = None
    if pending:
        step_next(f"loading base model {DEFAULT_MODEL} on {args.device}")
        model, tok = load_model(DEFAULT_MODEL, args.device)
    else:
        step_next("all family groups already checkpointed; no model needed")

    for group in groups:
        step_next(f"family group {group} start")
        expected = rows_by_group[group]
        if _ckpt_complete(ckpt, group, _group_ids(expected), graded_by_group):
            step_next(f"family group {group} resume-skip n={len(expected)}")
            continue
        prompts = [render_prompt(tok, prompt_for(r)) for r in expected]
        texts = generate_texts(model, tok, args.device, prompts,
                               args.max_new_tokens, args.batch_size)
        if len(texts) != len(expected):
            raise SystemExit(f"generation count mismatch in {group}: "
                             f"{len(texts)} != {len(expected)}")
        records = [graded_record(row, text, grade_row(row, text))
                   for row, text in zip(expected, texts)]
        with rows_path.open("a", encoding="utf-8") as fh:
            for rec in records:
                fh.write(json.dumps(rec) + "\n")
            fh.flush()
        graded_by_group[group] = records
        n_pass = sum(1 for r in records if r["pass"])
        ckpt.setdefault("groups", {})[group] = {
            "complete": True, "n": len(records), "pass": n_pass,
            "rate": n_pass / len(records) if records else None,
        }
        write_json(ckpt_path, ckpt)
        step_next(f"family group {group} done n={len(records)} pass={n_pass}")

    step_next("metrics + decision")
    priors = frozen_priors(frozen_rows)
    aggregated = aggregate_rows([r for g in groups
                                 for r in graded_by_group.get(g, [])])
    metrics_by_group = {g: group_metrics(g, aggregated[g], priors,
                                         n_boot=args.bootstrap)
                        for g in GROUPS}
    decision = decide(metrics_by_group)
    print_decision_rules()
    print_results(metrics_by_group, decision)

    step_next("safety checks + outputs")
    model_sha_after = base_safetensors_sha256()
    ladder_after = ladder_hashes()
    rows_data = rows_path.read_bytes()
    checks = {
        "fresh_disjoint_from_frozen": fresh["n_overlap_frozen"] == 0,
        "n_per_family_ok": all(fresh["counts"][fam["name"]] >= args.n
                              for fam in families),
        "all_rows_graded": sum(m["n"] for m in metrics_by_group.values())
        == len(fresh["rows"]),
        "families_forward_only": all(fam["forward_only"] for fam in families),
        "base_safetensors_unchanged": model_sha_before == model_sha_after,
        "ladder_hashes_unchanged": ladder_before == ladder_after,
        "frozen_ladder_hash_matches": (
            not frozen_expected
            or ladder_after["ladder_rows"] == frozen_expected),
        "decision_rule_fired": decision["rule"] in ("R1", "R2", "R3", "R4"),
    }
    hashes = {
        ROWS_NAME_V11: sha256_bytes(rows_data),
        CKPT_NAME_V11: sha256_file(ckpt_path),
    }
    summary = {
        "task": "b2fix_arena_calib_v11",
        "mode": "selected_families_forward_only",
        "model": DEFAULT_MODEL,
        "device": args.device,
        "seed": CALIB_SEED_V11,
        "ladder_seed": ladder.SEED,
        "ladder_version": ladder.LADDER_VERSION,
        "families": [fam["name"] for fam in families],
        "n_target": args.n,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "greedy": True,
        "bootstrap": args.bootstrap,
        "prompt_formats": {"forward": FORWARD_TEMPLATE,
                           "inverse": INVERSE_TEMPLATE},
        "decision_rules": list(DECISION_RULES),
        "fresh": {"n_rows": len(fresh["rows"]),
                  "counts": fresh["counts"],
                  "overlap_frozen": fresh["n_overlap_frozen"],
                  "duplicates": fresh["duplicates"]},
        "family_groups": {g: ckpt.get("groups", {}).get(g)
                          for g in groups},
        "groups": metrics_by_group,
        "levels": level_rates(metrics_by_group),
        "decision": decision,
        "checks": checks,
        "safety": {
            "base_safetensors_sha256_before": model_sha_before,
            "base_safetensors_sha256_after": model_sha_after,
            "ladder_hashes_before": ladder_before,
            "ladder_hashes_after": ladder_after,
        },
        "runtime_seconds": round(time.time() - t0, 1),
        "outputs": [str(rows_path), str(ckpt_path),
                    str(RUNS / SUMMARY_NAME_V11), str(DOCS / DOCS_NAME_V11)],
        "hashes": hashes,
        "status": "PASS" if all(checks.values()) else "FAIL",
    }
    write_docs_v11(summary, metrics_by_group, decision, families)
    hashes[DOCS_NAME_V11] = sha256_file(DOCS / DOCS_NAME_V11)
    summary["hashes"] = hashes
    write_json(RUNS / SUMMARY_NAME_V11, summary)
    step(f"done status={summary['status']} rows={len(fresh['rows'])} "
         f"decision={decision['rule']} {decision['verdict']}")
    return 0 if summary["status"] == "PASS" else 1


def write_docs_v11(summary, metrics_by_group, decision, families) -> None:
    DOCS.mkdir(exist_ok=True)
    lines = [
        "# Arena calibration v1.1 (selected families, forward only)",
        "",
        "`b2fix_arena_calib.py --new-families` (or `--families a,b`) measures",
        "the base model on FRESH forward instances of the selected ladder",
        "families only. The frozen prompt formats, grader and frequency-prior",
        "baseline are the same functions as the STEP 2 calibration; the",
        "inverse groups are not measured in this mode and are shown as `-`.",
        "",
        "## Families",
        "",
    ]
    for fam in families:
        lines.append(f"- `{fam['level']}/{fam['name']}` "
                     f"(forward only, parameter domain {fam['params']})")
    lines += [
        "",
        "## Protocol",
        "",
        f"- seed `{CALIB_SEED_V11}` (STEP 2 seed `{CALIB_SEED}`, frozen ladder",
        f"  seed `{ladder.SEED}`),",
        f"- target n >= {summary['n_target']} per family, forward direction,",
        "- same ladder generator API and dedupe set as STEP 2 (zero overlap",
        "  with the frozen ladder rows is re-verified),",
        "- same `OUT:` prompt, parsing and canonical grading; the frequency-",
        "  prior baseline is computed from the frozen ladder rows.",
        "",
        "## Results (level/direction view used by the decision table)",
        "",
    ]
    lines += results_table_lines(metrics_by_group)
    lines += ["", "### Per family", ""]
    lines += family_table_lines(metrics_by_group)
    lines += [
        "",
        "## Decision",
        "",
        f"- rule fired: `{decision['rule']}`",
        f"- verdict: **{decision['verdict']}**",
        f"- levels in 20-80% band: `{decision['in_band']}`",
        f"- below 20% at D1/D2: `{decision['below_floor']}`",
        f"- also matching (not fired): `{decision['also_matching']}`",
        "",
        "## Checks",
        "",
    ]
    for name, ok in summary["checks"].items():
        lines.append(f"- {'PASS' if ok else 'FAIL'} `{name}`")
    lines += [
        "",
        "## Safety",
        "",
        "```json",
        json.dumps(summary["safety"], indent=2, sort_keys=True),
        "```",
        "",
        "## Run",
        "",
        "GPU (not launched by this agent):",
        "",
        "```bash",
        ".venv_gpu/bin/python b2fix_arena_calib.py --new-families "
        "--device cuda",
        "```",
        "",
        "Resume with `--new-families --resume`; CPU dry-run writes nothing:",
        "",
        "```bash",
        "python3 b2fix_arena_calib.py --new-families --dry-run",
        "```",
        "",
        "## Outputs",
        "",
        f"- `runs/{ROWS_NAME_V11}`",
        f"- `runs/{CKPT_NAME_V11}` (per-family checkpoint for `--resume`)",
        f"- `runs/{SUMMARY_NAME_V11}`",
        f"- `docs/{DOCS_NAME_V11}`",
        "",
    ]
    (DOCS / DOCS_NAME_V11).write_text("\n".join(lines))


def _snapshot_outputs() -> dict:
    out = {}
    for folder, pattern in ((RUNS, "b2fix_arena_calib*"), (DOCS, "b2fix_arena_calib*")):
        for path in sorted(folder.glob(pattern)):
            stat = path.stat()
            out[str(path)] = (stat.st_mtime_ns, stat.st_size,
                              sha256_file(path) if path.is_file() else None)
    return out


def dry_run() -> bool:
    results = []

    def check(name):
        def wrap(fn):
            try:
                fn()
                results.append((name, True, ""))
            except Exception as exc:
                results.append((name, False, f"{type(exc).__name__}: {exc}"))
            return fn
        return wrap

    frozen = read_jsonl(LADDER_ROWS)

    @check("fresh_generation_deterministic_and_disjoint")
    def _():
        first = generate_fresh(frozen, target=2)
        second = generate_fresh(frozen, target=2)
        assert not first["short"], first["short"]
        assert first["n_overlap_frozen"] == 0, first["n_overlap_frozen"]
        assert first["duplicates"] == 0
        assert [r["id"] for r in first["rows"]] == [r["id"] for r in second["rows"]]
        assert first["counts"] == second["counts"]
        assert all(v == 2 for v in first["counts"].values()), first["counts"]

    @check("forward_prompt_parse_grades")
    def _():
        row = next(r for r in frozen if r["direction"] == "forward")
        expected = row["canonical_output"]
        good = grade_row(row, f"OUT: {expected}")
        assert good["pass"], good
        assert good["failure"] == "pass"
        bad_payload = {"int": str(int(expected) + 1) if expected.lstrip("-").isdigit() else "0",
                       "list": "[]" if expected != "[]" else "[1]",
                       "str": expected + "Z"}.get(
                           "int" if row["output_type"] == "int" else
                           "list" if row["output_type"] == "list" else "str")
        bad = grade_row(row, f"OUT: {bad_payload}")
        assert not bad["pass"]
        assert bad["failure"] == "wrong_value", bad
        assert grade_row(row, "no answer")["failure"] == "parse_fail"
        assert grade_row(row, "OUT:")["failure"] == "parse_fail"
        prompt = forward_prompt(row)
        assert row["code"] in prompt and row["input_expr"] in prompt
        assert "Shown:" not in prompt

    @check("inverse_checker_shown_and_hidden")
    def _():
        row = next(r for r in frozen if r["direction"] == "inverse")
        answer = row["valid_answers"][0]
        good = grade_row(row, f"FILL: {answer!r}")
        assert good["pass"], good
        assert good["failure"] == "pass"
        rejected = [c for c in row["hole"]["candidates"]
                    if c not in row["valid_answers"]]
        if rejected:
            bad = grade_row(row, f"FILL: {rejected[0]!r}")
            assert not bad["pass"]
            assert bad["failure"] == "wrong_value", bad
        assert grade_row(row, "FILL:")["failure"] == "parse_fail"
        assert grade_row(row, "FILL: x +")["failure"] == "syntax_error"
        assert grade_row(row, "FILL: 1/0")["failure"] == "exec_error"
        slow = {"code": "def f(x):\n    return x + __HOLE__",
                "shown": {"input": 1, "output": 2},
                "hidden": {"input": 2, "output": 3}}
        assert grade_inverse(slow, "FILL: 1")["pass"]
        assert grade_inverse(slow, "FILL: sum(range(10**13))")["failure"] == "timeout"
        prompt = inverse_prompt(row)
        assert row["code"] in prompt
        shown, hidden = row["shown"], row["hidden"]
        assert f"f({shown['input']!r}) == {shown['output']!r}" in prompt
        assert f"f({hidden['input']!r}) == {hidden['output']!r}" not in prompt
        assert repr(hidden["output"]) not in prompt.split("Shown:")[0]

    @check("bootstrap_ci_sane_deterministic")
    def _():
        rows = ([{"family": "a", "pass": bool(i % 2)} for i in range(6)]
                + [{"family": "b", "pass": bool(i % 3)} for i in range(6)])
        ci = cluster_bootstrap_ci(rows, n_boot=200)
        point = sum(1 for r in rows if r["pass"]) / len(rows)
        assert ci == cluster_bootstrap_ci(rows, n_boot=200)
        assert 0.0 <= ci[0] <= ci[1] <= 1.0
        assert ci[0] <= point <= ci[1]

    @check("decision_table_rules")
    def _():
        def metrics(rates):
            out = {}
            for lv in ladder.LEVELS:
                for d in DIRECTIONS:
                    out[f"{lv}/{d}"] = {"rate": rates.get(lv, 0.9)}
            return out

        ready = decide(metrics({"D0": 0.5, "D1": 0.5}))
        assert ready["rule"] == "R1" and ready["arena_levels"] == ["D0", "D1"]
        stop = decide(metrics({"D1": 0.1}))
        assert stop["rule"] == "R2"
        assert "capacity-limited" in stop["verdict"]
        d5 = decide(metrics({lv: 0.95 for lv in ladder.LEVELS}))
        assert d5["rule"] == "R3"
        none = decide(metrics({"D0": 0.5, "D2": 0.9, "D3": 0.9}))
        assert none["rule"] == "R4"
        both = decide(metrics({"D0": 0.5, "D1": 0.1, "D3": 0.5}))
        assert both["rule"] == "R1" and both["also_matching"] == ["R2"]

    @check("v11_selection_new_families")
    def _():
        ext = select_families(new_only=True)
        assert len(ext) == 12
        assert all(fam["forward_only"] and not fam["hold"] for fam in ext)
        assert {fam["level"] for fam in ext} == set(ladder.EXTENSION_LEVELS)
        assert select_families("div_floor") == [
            ladder.FAMILY_BY_NAME["div_floor"]]
        try:
            select_families("does_not_exist")
        except SystemExit:
            pass
        else:
            raise AssertionError("unknown family accepted")

    @check("v11_fresh_generation_deterministic_and_disjoint")
    def _():
        ext = select_families(new_only=True)
        first = generate_fresh_families(frozen, ext, target=2)
        second = generate_fresh_families(frozen, ext, target=2)
        assert not first["short"], first["short"]
        assert first["n_overlap_frozen"] == 0
        assert first["n_maker_overlap_frozen"] == 0
        assert first["duplicates"] == 0
        assert [r["id"] for r in first["rows"]] == [
            r["id"] for r in second["rows"]]
        assert first["counts"] == second["counts"]
        assert all(v == 2 for v in first["counts"].values()), first["counts"]
        assert all(r["direction"] == "forward" for r in first["rows"])

    @check("v11_grader_and_prior_unchanged")
    def _():
        priors = frozen_priors(frozen)
        fam = select_families(new_only=True)[0]
        fresh = generate_fresh_families(frozen, [fam], target=2)
        row = fresh["rows"][0]
        good = grade_row(row, f"OUT: {row['canonical_output']}")
        assert good["pass"] and good["failure"] == "pass", good
        assert grade_row(row, "OUT:")["failure"] == "parse_fail"
        values = Counter(r["canonical_output"] for r in frozen
                         if r["direction"] == "forward"
                         and r["family"] == row["family"])
        assert priors["forward"][row["family"]] == values.most_common(1)[0][0]

    @check("v11_output_paths_separate")
    def _():
        base = {ROWS_NAME, SUMMARY_NAME, DOCS_NAME, CKPT_NAME}
        v11 = {ROWS_NAME_V11, SUMMARY_NAME_V11, DOCS_NAME_V11, CKPT_NAME_V11}
        assert len(base | v11) == 8
        assert all(name.startswith("b2fix_arena_calib_v11")
                   for name in v11)

    for name, ok, detail in results:
        line = f"DRYRUN {'PASS' if ok else 'FAIL'} {name}"
        if detail:
            line += f" :: {detail}"
        print(line, flush=True)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"DRYRUN SUMMARY {passed}/{len(results)} "
          f"{'PASS' if passed == len(results) else 'FAIL'}", flush=True)
    return passed == len(results)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Arena calibration for base Qwen3-1.7B (STEP 2).")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--n", type=int, default=N_TARGET)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    parser.add_argument("--bootstrap", type=int, default=BOOTSTRAP_N)
    parser.add_argument("--families", default=None,
                        help="v1.1 mode: comma-separated family names "
                             "(forward only, separate v11 outputs)")
    parser.add_argument("--new-families", action="store_true",
                        help="v1.1 mode: the 12 new forward-only families")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    print(f"DEVICE {args.device} MODEL {DEFAULT_MODEL}", flush=True)
    print_decision_rules()
    families = select_families(args.families, args.new_families)
    if args.dry_run:
        before = _snapshot_outputs()
        ok = dry_run()
        after = _snapshot_outputs()
        if before != after:
            print("DRYRUN FAIL dry_run_writes_nothing", flush=True)
            ok = False
        else:
            print("DRYRUN PASS dry_run_writes_nothing", flush=True)
        return 0 if ok else 1
    if families is not None:
        return run_families(args, families)
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
