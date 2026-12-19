#!/usr/bin/env python3
"""Arena ladder generator (STEP 1, CPU only).

Seeded, deterministic program generator for the arena ladder.

Levels
    D0  one-line arithmetic
    D1  conditionals / comparisons
    D2  loops / accumulators / counters
    D3  list / string ops
    D4  builtins (no stdlib)

Each level has several FAMILIES (a family is a template with one varying
parameter, i.e. a concept).  Every v1.0 family yields two directions:

    forward  given code + input, predict the exact output.
    inverse  code with a hole + one shown input/output pair.  The answer is
             correct iff the filled code reproduces the shown pair AND a
             hidden second pair produced by the true function (hardcoding
             the shown output fails; any valid fill counts).

v1.1 adds four forward-only families per level to D0, D1 and D2 (see
``EXTENSION_LEVELS``); they yield forward rows only.

Both directions are verified by executing the generated code in an isolated
subprocess (``sponge_sandbox``: timeout, restricted builtins, no imports, so
no network and no filesystem access).

Splits
    - families are split LEARN / HOLD (the last v1.0 family of each level is
      HOLD; v1.1 extension families are LEARN);
    - inside LEARN families, parameter values are split train / held-out, so
      ``learn_param_holdout`` rows are fresh instances of a seen family.

Outputs
    runs/b2fix_arena_ladder.jsonl   one row per instance
    runs/b2fix_arena_summary.json   counts, checks, stats, frequency priors
    runs/b2fix_arena_hashes.json    SHA-256 of data / docs / generator
    docs/b2fix_arena_ladder.md     human-readable report
"""
from __future__ import annotations

import ast
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sponge_sandbox import run_once

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"

SEED = 20261216
LEVELS = ("D0", "D1", "D2", "D3", "D4")
HOLE = "__HOLE__"
TOP3_CAP = 0.30
INSTANCES_PER_PARAM = 2
INVERSE_TRIES = 120
MAX_VALID_ANSWERS = 3

# Ladder v1.1: one-time pre-registered extension (no further extension after
# this).  Four NEW forward-only LEARN families are appended to D0, D1 and D2
# AFTER every v1.0 family, so the seeded RNG consumption of the old rows is
# unchanged and the v1.0 rows are byte-identical (prefix of the new file).
LADDER_VERSION = "1.1"
LEGACY_ROWS_SHA256 = (
    "51c4a915753f6dd5dc90ecfdd0dc9591adc447990ba4fb0219bbffbc5329c3e6")

ROWS_NAME = "b2fix_arena_ladder.jsonl"
SUMMARY_NAME = "b2fix_arena_summary.json"
HASHES_NAME = "b2fix_arena_hashes.json"
DOCS_NAME = "b2fix_arena_ladder.md"
SCRIPT_NAME = "b2fix_arena_ladder.py"

ALPHABET = "abcxyz"


def step(msg):
    print(f"STEP {msg}", flush=True)


# ---------------------------------------------------------------------------
# Canonical forms
# ---------------------------------------------------------------------------
def canon(value):
    """Canonical one-line form of an output value."""
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, str):
        return value
    if isinstance(value, int):
        return str(value)
    if isinstance(value, (list, tuple)):
        return repr(list(value))
    raise TypeError(f"unsupported output type: {type(value)!r}")


def canon_answer(values):
    """Canonical form of an inverse answer set (sorted list of valid fills)."""
    return json.dumps(sorted(values))


# ---------------------------------------------------------------------------
# Input samplers
# ---------------------------------------------------------------------------
def _int_input(rng):
    return rng.randint(-40, 40)


def _list_input(rng):
    return [rng.randint(-9, 9) for _ in range(rng.randint(3, 6))]


def _str_input(rng):
    return "".join(rng.choice(ALPHABET) for _ in range(rng.randint(4, 8)))


def _nonneg(max_value):
    return lambda rng: rng.randint(0, max_value)


# ---------------------------------------------------------------------------
# Families: name, level, body (template with __HOLE__), fn(param, x),
# parameter domain, input sampler and input kind.
# ---------------------------------------------------------------------------
def _family(name, level, body, fn, params, sample, input_kind,
            forward_only=False, new=False):
    return {
        "name": name,
        "level": level,
        "body": body,
        "fn": fn,
        "params": list(params),
        "sample": sample,
        "input_kind": input_kind,
        "forward_only": forward_only,
        "new": new,
    }


def _level_d0():
    # Parameter bands are disjoint inside a level so inverse answers spread.
    return [
        _family("add_const", "D0", ["return x + __HOLE__"],
                lambda c, x: x + c,
                [-9, -7, -5, -3, -1, 1, 2, 6, 8, 10, 12, 14],
                _int_input, "int"),
        _family("sub_const", "D0", ["return __HOLE__ - x"],
                lambda c, x: c - x,
                [15, 17, 19, 21, 23, 25, 27, 29],
                _int_input, "int"),
        _family("mul_const", "D0", ["return x * __HOLE__"],
                lambda c, x: x * c,
                [-25, -23, -19, -17, -13, -11, -8, -6],
                _int_input, "int"),
        _family("mod_const", "D0", ["return x % __HOLE__"],
                lambda m, x: x % m,
                [3, 4, 5, 7, 11],
                _int_input, "int"),
    ]


def _level_d1():
    return [
        _family("max_const", "D1", ["return x if x > __HOLE__ else __HOLE__"],
                lambda c, x: x if x > c else c,
                [2, 4, 6, 8, 10, 12, 14, 16],
                _int_input, "int"),
        _family("threshold_sum", "D1",
                ["return x + __HOLE__ if x > __HOLE__ else x - __HOLE__"],
                lambda c, x: x + c if x > c else x - c,
                [-16, -14, -12, -10, -8, -6, -4, -2],
                _int_input, "int"),
        _family("clamp_hi", "D1", ["return x if x < __HOLE__ else __HOLE__"],
                lambda c, x: x if x < c else c,
                [21, 23, 25, 27, 29, 31, 33, 35],
                _int_input, "int"),
        _family("branch_mod", "D1",
                ["return x if x % __HOLE__ == 0 else -x"],
                lambda m, x: x if x % m == 0 else -x,
                [2, 3, 4, 5, 6, 7],
                _int_input, "int"),
    ]


def _level_d2():
    return [
        _family("sum_steps", "D2",
                ["s = 0", "for i in range(x):", "    s += __HOLE__", "return s"],
                lambda c, x: c * x,
                [2, 4, 6, 8, 10, 12],
                _nonneg(12), "int"),
        _family("count_mult", "D2",
                ["count = 0", "for i in range(1, x + 1):",
                 "    if i % __HOLE__ == 0:", "        count += 1", "return count"],
                lambda m, x: sum(1 for i in range(1, x + 1) if i % m == 0),
                [3, 5, 7, 9, 11, 13, 15],
                _nonneg(30), "int"),
        _family("sum_range_offset", "D2",
                ["s = __HOLE__", "for i in range(x):", "    s += i", "return s"],
                lambda c, x: c + sum(range(x)),
                [-11, -9, -7, -5, -3, -1],
                _nonneg(10), "int"),
        _family("product_range", "D2",
                ["p = __HOLE__", "for i in range(1, x + 1):", "    p *= i",
                 "return p"],
                lambda c, x: _product(c, x),
                [17, 19, 23, 29],
                _nonneg(6), "int"),
    ]


def _product(c, x):
    p = c
    for i in range(1, x + 1):
        p *= i
    return p


def _level_d3():
    return [
        _family("list_sum_shift", "D3",
                ["total = 0", "for v in x:", "    total += v + __HOLE__",
                 "return total"],
                lambda c, x: sum(v + c for v in x),
                [-8, -6, -4, -2, 4, 6],
                _list_input, "list"),
        _family("filter_gt", "D3", ["return [v for v in x if v > __HOLE__]"],
                lambda c, x: [v for v in x if v > c],
                [-9, -7, -5, -3, -1],
                _list_input, "list"),
        _family("str_rotate", "D3", ["return x[__HOLE__:] + x[:__HOLE__]"],
                lambda k, x: x[k:] + x[:k],
                [1, 2, 3],
                _str_input, "str"),
        _family("list_drop", "D3",
                ["k = __HOLE__ % len(x)", "return x[k:]"],
                lambda k, x: x[k % len(x):],
                [11, 13, 17, 19, 23],
                _list_input, "list"),
    ]


def _level_d4():
    return [
        _family("sorted_slice", "D4", ["return sorted(x)[:__HOLE__]"],
                lambda k, x: sorted(x)[:k],
                [1, 2, 3],
                _list_input, "list"),
        _family("range_span", "D4", ["return max(x) - min(x) + __HOLE__"],
                lambda c, x: max(x) - min(x) + c,
                [11, 13, 15, 17, 19, 21],
                _list_input, "list"),
        _family("zip_dot", "D4",
                ["return sum(a * b for a, b in zip(x, x[::-1])) + __HOLE__"],
                lambda c, x: sum(a * b for a, b in zip(x, x[::-1])) + c,
                [-21, -19, -17, -15, -13, -11],
                _list_input, "list"),
        _family("enumerate_pos", "D4",
                ["return [i for i, v in enumerate(x) if v > __HOLE__]"],
                lambda c, x: [i for i, v in enumerate(x) if v > c],
                [-9, -7, -5, -3, -1],
                _list_input, "list"),
    ]


# ---------------------------------------------------------------------------
# v1.1 extension families (forward-only, LEARN): 4 new families per level for
# D0, D1 and D2.  Same level semantics; parameter bands stay disjoint inside
# a level.  They are appended after every v1.0 family so old rows are
# unchanged.  No inverse rows are generated for them.
# ---------------------------------------------------------------------------
EXTENSION_LEVELS = ("D0", "D1", "D2")


def _level_d0_ext():
    return [
        _family("div_floor", "D0", ["return x // __HOLE__"],
                lambda d, x: x // d,
                [2, 3, 4, 5, 6, 7, 8, 9],
                _int_input, "int", forward_only=True, new=True),
        _family("neg_add", "D0", ["return -x + __HOLE__"],
                lambda c, x: -x + c,
                [-15, -12, -9, -6, -3, 3, 6, 9, 12, 15],
                _int_input, "int", forward_only=True, new=True),
        _family("square_add", "D0", ["return x * x + __HOLE__"],
                lambda c, x: x * x + c,
                [-20, -16, -12, -8, -4, 4, 8, 12, 16, 20],
                _int_input, "int", forward_only=True, new=True),
        _family("shift_double", "D0", ["return (x + __HOLE__) * 2"],
                lambda c, x: (x + c) * 2,
                [-9, -7, -5, -3, -1, 1, 3, 5, 7, 9],
                _int_input, "int", forward_only=True, new=True),
    ]


def _level_d1_ext():
    return [
        _family("abs_delta", "D1",
                ["return x - __HOLE__ if x > 0 else x + __HOLE__"],
                lambda c, x: x - c if x > 0 else x + c,
                [1, 3, 5, 7, 9, 11],
                _int_input, "int", forward_only=True, new=True),
        _family("pos_mod", "D1",
                ["return x % __HOLE__ if x > 0 else -x"],
                lambda m, x: x % m if x > 0 else -x,
                [2, 3, 4, 5, 6, 7],
                _int_input, "int", forward_only=True, new=True),
        _family("parity_shift", "D1",
                ["return x + __HOLE__ if x % 2 == 0 else x - __HOLE__"],
                lambda c, x: x + c if x % 2 == 0 else x - c,
                [2, 4, 6, 8, 10],
                _int_input, "int", forward_only=True, new=True),
        _family("clamp_floor", "D1", ["return x if x > __HOLE__ else -x"],
                lambda c, x: x if x > c else -x,
                [-8, -6, -4, -2, 2, 4, 6, 8],
                _int_input, "int", forward_only=True, new=True),
    ]


def _level_d2_ext():
    return [
        _family("count_gt", "D2",
                ["count = 0", "for i in range(x):", "    if i > __HOLE__:",
                 "        count += 1", "return count"],
                lambda c, x: sum(1 for i in range(x) if i > c),
                [1, 2, 3, 4, 5],
                _nonneg(40), "int", forward_only=True, new=True),
        _family("alt_sum", "D2",
                ["s = 0", "for i in range(x):",
                 "    s += i if i % 2 == 0 else -i", "return s + __HOLE__"],
                lambda c, x: sum(i if i % 2 == 0 else -i for i in range(x)) + c,
                [-5, -3, -1, 1, 3, 5],
                _nonneg(40), "int", forward_only=True, new=True),
        _family("even_accum", "D2",
                ["s = 0", "for i in range(x):", "    if i % 2 == 0:",
                 "        s += __HOLE__", "return s"],
                lambda c, x: sum(c for i in range(x) if i % 2 == 0),
                [1, 3, 5, 7, 9],
                _nonneg(40), "int", forward_only=True, new=True),
        _family("count_nondiv", "D2",
                ["count = 0", "for i in range(1, x + 1):",
                 "    if i % __HOLE__ != 0:", "        count += 1",
                 "return count"],
                lambda m, x: sum(1 for i in range(1, x + 1) if i % m != 0),
                [2, 3, 4, 5, 6, 7],
                _nonneg(40), "int", forward_only=True, new=True),
    ]


def _level_extension(level):
    return {"D0": _level_d0_ext, "D1": _level_d1_ext,
            "D2": _level_d2_ext}[level]()


def _build_families():
    by_level = {
        "D0": _level_d0(),
        "D1": _level_d1(),
        "D2": _level_d2(),
        "D3": _level_d3(),
        "D4": _level_d4(),
    }
    families = []
    for level in LEVELS:
        group = by_level[level]
        for i, fam in enumerate(group):
            fam["hold"] = (i == len(group) - 1)
            families.append(fam)
    for level in EXTENSION_LEVELS:
        for fam in _level_extension(level):
            fam["hold"] = False
            families.append(fam)
    return families


FAMILIES = _build_families()


# ---------------------------------------------------------------------------
# Program construction / sandbox execution
# ---------------------------------------------------------------------------
def _indent(lines, spaces):
    pad = " " * spaces
    return "\n".join(pad + line if line else "" for line in lines)


def _filled_body(fam, fill):
    return [line.replace(HOLE, fill) for line in fam["body"]]


def forward_code(fam, param):
    return "def f(x):\n" + _indent(_filled_body(fam, repr(param)), 4)


def inverse_code(fam):
    return "def f(x):\n" + _indent(_filled_body(fam, HOLE), 4)


def forward_program(fam, param, x):
    return forward_code(fam, param) + f"\nprint(repr(f({x!r})))\n"


def scan_program(fam, x1, y1, x2, y2):
    body = _indent(_filled_body(fam, "cand"), 8)
    return (
        f"CANDIDATES = {sorted(fam['params'])!r}\n"
        f"SHOWN_IN = {x1!r}\nSHOWN_OUT = {y1!r}\n"
        f"HIDDEN_IN = {x2!r}\nHIDDEN_OUT = {y2!r}\n\n"
        "def check(cand):\n"
        "    def f(x):\n"
        f"{body}\n"
        "    try:\n"
        "        return f(SHOWN_IN) == SHOWN_OUT and f(HIDDEN_IN) == HIDDEN_OUT\n"
        "    except Exception:\n"
        "        return False\n\n"
        "print([c for c in CANDIDATES if check(c)])\n"
    )


def run_program(program, timeout=2.0):
    res = run_once(program, active_module=None, timeout=timeout)
    if res.get("status") != "ok":
        return {"ok": False, "reason": res.get("status", "error"), "detail": res}
    if res.get("err_type"):
        return {"ok": False, "reason": f"ERR {res['err_type']}", "detail": res}
    text = (res.get("stdout") or "").strip()
    try:
        value = ast.literal_eval(text)
    except Exception:
        return {"ok": False, "reason": f"unparsable: {text[:80]!r}", "detail": res}
    return {"ok": True, "value": value, "detail": res}


def valid_answers(fam, x1, y1, x2, y2):
    out = []
    for cand in sorted(fam["params"]):
        try:
            if fam["fn"](cand, x1) == y1 and fam["fn"](cand, x2) == y2:
                out.append(cand)
        except Exception:
            continue
    return out


# ---------------------------------------------------------------------------
# Row generation
# ---------------------------------------------------------------------------
def _row_key(row):
    if row["direction"] == "forward":
        return ("forward", row["family"], row["code"], row["input_expr"])
    return ("inverse", row["family"], row["code"], row["input_expr"],
            repr(row["shown"]["input"]), repr(row["shown"]["output"]),
            repr(row["hidden"]["input"]), repr(row["hidden"]["output"]))


def _make_forward(fam, param, param_split, split, rng, used, seq):
    code_hint = forward_code(fam, param)
    for _ in range(60):
        x = fam["sample"](rng)
        key = ("forward", fam["name"], code_hint, repr(x))
        if key in used:
            continue
        try:
            y = fam["fn"](param, x)
        except Exception:
            continue
        used.add(key)
        return {
            "id": f"{fam['level']}-{fam['name']}-{split}-forward-{seq:04d}",
            "level": fam["level"],
            "family": fam["name"],
            "direction": "forward",
            "split": split,
            "param_split": param_split,
            "param": param,
            "input_kind": fam["input_kind"],
            "input": x,
            "input_expr": repr(x),
            "code": code_hint,
            "canonical_output": canon(y),
            "output_type": type(y).__name__,
        }
    return None


def _make_inverse(fam, param, param_split, split, rng, used, seq):
    best = None
    for _ in range(INVERSE_TRIES):
        x1 = fam["sample"](rng)
        x2 = fam["sample"](rng)
        if repr(x1) == repr(x2):
            continue
        try:
            y1 = fam["fn"](param, x1)
            y2 = fam["fn"](param, x2)
        except Exception:
            continue
        if y1 == y2:
            continue
        valid = valid_answers(fam, x1, y1, x2, y2)
        key = ("inverse", fam["name"], inverse_code(fam),
               repr(x1), repr(x1), repr(y1), repr(x2), repr(y2))
        if key in used:
            continue
        if best is None or len(valid) < len(best[0]):
            best = (valid, x1, y1, x2, y2, key)
        if 1 <= len(valid) <= MAX_VALID_ANSWERS:
            best = (valid, x1, y1, x2, y2, key)
            break
    if best is None:
        return None
    valid, x1, y1, x2, y2, key = best
    used.add(key)
    return {
        "id": f"{fam['level']}-{fam['name']}-{split}-inverse-{seq:04d}",
        "level": fam["level"],
        "family": fam["name"],
        "direction": "inverse",
        "split": split,
        "param_split": param_split,
        "param": param,
        "input_kind": fam["input_kind"],
        "input_expr": repr(x1),
        "code": inverse_code(fam),
        "hole": {"name": HOLE, "kind": "constant",
                 "candidates": sorted(fam["params"])},
        "shown": {"input": x1, "output": y1},
        "hidden": {"input": x2, "output": y2},
        "valid_answers": valid,
        "canonical_output": canon_answer(valid),
        "checker": ("fill __HOLE__ with the answer; correct iff f(shown.input) "
                    "== shown.output and f(hidden.input) == hidden.output"),
    }


# ---------------------------------------------------------------------------
# Build + verify
# ---------------------------------------------------------------------------
def _param_split(fam):
    params = sorted(fam["params"])
    heldout = {p for i, p in enumerate(params) if i % 3 == 2}
    train = [p for p in params if p not in heldout]
    return params, train, sorted(heldout)


def build(seed=SEED, n_per_param=INSTANCES_PER_PARAM, verify_sandbox=True,
          families=None):
    families = FAMILIES if families is None else families
    rng = random.Random(seed)
    used = set()
    seq = defaultdict(int)
    rows = []
    for fam in families:
        params, _train, _heldout = _param_split(fam)
        heldout = set(_heldout)
        for param in params:
            if fam["hold"]:
                split, param_split = "hold", "hold"
            elif param in heldout:
                split, param_split = "learn_param_holdout", "heldout"
            else:
                split, param_split = "learn", "train"
            for _ in range(n_per_param):
                row = _make_forward(fam, param, param_split, split, rng, used,
                                    seq[(fam["name"], "forward")])
                if row is not None:
                    seq[(fam["name"], "forward")] += 1
                    rows.append(row)
                if fam["forward_only"]:
                    continue
                row = _make_inverse(fam, param, param_split, split, rng, used,
                                    seq[(fam["name"], "inverse")])
                if row is not None:
                    seq[(fam["name"], "inverse")] += 1
                    rows.append(row)

    problems = {"forward": [], "inverse": []}
    if verify_sandbox:
        for row in rows:
            fam = FAMILY_BY_NAME[row["family"]]
            if row["direction"] == "forward":
                res = run_program(forward_program(fam, row["param"],
                                                 row["input"]))
                if not res["ok"] or canon(res["value"]) != row["canonical_output"]:
                    problems["forward"].append([row["id"], res.get("reason", "mismatch")])
            else:
                res = run_program(scan_program(fam, row["shown"]["input"],
                                               row["shown"]["output"],
                                               row["hidden"]["input"],
                                               row["hidden"]["output"]))
                if not res["ok"]:
                    problems["inverse"].append([row["id"], res.get("reason")])
                elif res["value"] != row["valid_answers"]:
                    problems["inverse"].append([row["id"], "valid set mismatch"])
                elif row["param"] not in res["value"]:
                    problems["inverse"].append([row["id"], "true fill invalid"])
    return {"rows": rows, "problems": problems}


FAMILY_BY_NAME = {fam["name"]: fam for fam in FAMILIES}


# ---------------------------------------------------------------------------
# Stats / checks
# ---------------------------------------------------------------------------
def diversity_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["level"], row["direction"])].append(row["canonical_output"])
    out = {}
    for key in sorted(groups):
        values = groups[key]
        counts = Counter(values)
        top = counts.most_common(3)
        share = sum(n for _, n in top) / len(values)
        out[f"{key[0]}/{key[1]}"] = {
            "rows": len(values),
            "distinct": len(counts),
            "top3": [list(t) for t in top],
            "top3_share": share,
        }
    return out


def prior_stats(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["family"], row["direction"])].append(row["canonical_output"])
    out = {}
    for key in sorted(groups):
        values = groups[key]
        counts = Counter(values)
        mode, n = counts.most_common(1)[0]
        out[f"{key[0]}/{key[1]}"] = {
            "rows": len(values),
            "distinct": len(counts),
            "mode": mode,
            "mode_share": n / len(values),
        }
    return out


def _family_split_check():
    learn = {f["name"] for f in FAMILIES if not f["hold"]}
    hold = {f["name"] for f in FAMILIES if f["hold"]}
    return {
        "learn": sorted(learn),
        "hold": sorted(hold),
        "disjoint": not (learn & hold),
    }


def expected_prior_groups():
    """One frequency prior per (family, generated direction)."""
    return sum(1 if f["forward_only"] else 2 for f in FAMILIES)


def _param_holdout_check(rows):
    by_family = defaultdict(lambda: {"learn": set(), "heldout": set()})
    for row in rows:
        if row["split"] == "learn":
            by_family[row["family"]]["learn"].add(repr(row["param"]))
        elif row["split"] == "learn_param_holdout":
            by_family[row["family"]]["heldout"].add(repr(row["param"]))
    overlaps = {fam: sorted(v["learn"] & v["heldout"])
                for fam, v in sorted(by_family.items())
                if v["learn"] & v["heldout"]}
    missing = sorted(fam for fam, v in by_family.items()
                     if not v["learn"] or not v["heldout"])
    return {"overlaps": overlaps, "families_missing_a_side": missing,
            "ok": not overlaps and not missing}


def summarize(rows, problems, seed, verified=True):
    counts = {
        "rows_total": len(rows),
        "by_level": Counter(r["level"] for r in rows),
        "by_direction": Counter(r["direction"] for r in rows),
        "by_split": Counter(r["split"] for r in rows),
        "by_level_direction": Counter(f"{r['level']}/{r['direction']}" for r in rows),
        "by_family_direction": Counter(f"{r['family']}/{r['direction']}" for r in rows),
    }
    diversity = diversity_stats(rows)
    priors = prior_stats(rows)
    fam_check = _family_split_check()
    param_check = _param_holdout_check(rows)

    keys = [_row_key(r) for r in rows]
    dedupe_ok = len(keys) == len(set(keys))
    ids_ok = len({r["id"] for r in rows}) == len(rows)
    hardcode_fails = all(r["shown"]["output"] != r["hidden"]["output"]
                         for r in rows if r["direction"] == "inverse")
    splits_present = all(counts["by_split"][s] > 0
                         for s in ("learn", "learn_param_holdout", "hold"))
    checks = {
        "dedupe": dedupe_ok and ids_ok,
        "diversity_top3_lt_cap": all(g["top3_share"] < TOP3_CAP
                                    for g in diversity.values()),
        "family_split_disjoint": fam_check["disjoint"],
        "param_holdout_disjoint": param_check["ok"],
        "inverse_hardcode_fails": hardcode_fails,
        "splits_present": splits_present,
        "frequency_prior_computed": len(priors) == expected_prior_groups(),
    }
    if verified:
        checks["forward_verified"] = not problems["forward"]
        checks["inverse_verified"] = not problems["inverse"]
    return {
        "task": "b2fix_arena_ladder",
        "ladder_version": LADDER_VERSION,
        "seed": seed,
        "new_families": {
            level: [f["name"] for f in FAMILIES
                    if f["new"] and f["level"] == level]
            for level in EXTENSION_LEVELS
        },
        "counts": {k: (dict(v) if isinstance(v, Counter) else v)
                   for k, v in counts.items()},
        "level_direction_counts": {k: counts["by_level_direction"][k]
                                   for k in sorted(counts["by_level_direction"])},
        "diversity": diversity,
        "frequency_prior": priors,
        "family_split": fam_check,
        "param_holdout": param_check,
        "checks": checks,
        "sandbox_problems": problems,
        "max_top3_share": max((g["top3_share"] for g in diversity.values()),
                              default=0.0),
        "max_family_prior_share": max((p["mode_share"] for p in priors.values()),
                                      default=0.0),
    }


# ---------------------------------------------------------------------------
# Outputs
# ---------------------------------------------------------------------------
def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    return sha256_bytes(Path(path).read_bytes())


def rows_bytes(rows):
    return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def write_docs(summary, hashes):
    counts = summary["counts"]
    lines = [
        "# Arena ladder generator",
        "",
        "`b2fix_arena_ladder.py` builds the STEP 1 arena ladder: seeded,",
        f"deterministic programs over levels D0-D4 (seed = {summary['seed']}).",
        f"Ladder version **v{LADDER_VERSION}**.",
        "",
        "## Families",
        "",
        "Each family is a template with one varying parameter (a concept).",
        "The last v1.0 family of each level is HOLD, the others LEARN; the",
        "v1.1 extension families are forward-only LEARN families.",
        "",
        "| level | family | hold | new (v1.1) | forward only | parameter domain | input |",
        "|---|---|---|---|---|---|---|",
    ]
    for level in LEVELS:
        for fam in [f for f in FAMILIES if f["level"] == level]:
            lines.append(
                f"| {fam['level']} | {fam['name']} "
                f"| {'yes' if fam['hold'] else 'no'} "
                f"| {'yes' if fam['new'] else 'no'} "
                f"| {'yes' if fam['forward_only'] else 'no'} "
                f"| {fam['params']} | {fam['input_kind']} |")
    lines += [
        "",
        "## v1.1 extension (one-time, pre-registered)",
        "",
        "Four NEW families per level were added for FORWARD D0, D1, D2 (same",
        "seeded generator and checks, same level semantics). They are",
        "forward-only (no inverse rows), LEARN (the five v1.0 HOLD families",
        "stay HOLD for the no-degradation control), and keep held-out",
        "parameter values inside LEARN families. No further extension is",
        "planned after this one.",
        "",
    ]
    for level in EXTENSION_LEVELS:
        names = summary["new_families"][level]
        lines.append(f"- {level}: {', '.join(f'`{n}`' for n in names)}")
    lines += [
        "",
        f"- v1.0 rows sha256: `{LEGACY_ROWS_SHA256}`",
        f"- v1.1 rows sha256: `{hashes[ROWS_NAME]}`",
        "",
        "## Counts",
        "",
        f"- rows: {counts['rows_total']}",
        f"- by level: {counts['by_level']}",
        f"- by direction: {counts['by_direction']}",
        f"- by split: {counts['by_split']}",
        f"- by level/direction: {summary['level_direction_counts']}",
        "",
        "## Splits",
        "",
        f"- LEARN families: {summary['family_split']['learn']}",
        f"- HOLD families: {summary['family_split']['hold']}",
        "- inside LEARN families, parameter values are split train / held-out;",
        "  `learn_param_holdout` rows use parameter values never used by",
        "  `learn` rows (see `param_holdout` in the summary).",
        "",
        "## Output diversity (top-3 share must be < %.0f%%)" % (TOP3_CAP * 100),
        "",
        "| level/direction | rows | distinct | top-3 | top-3 share |",
        "|---|---|---|---|---|",
    ]
    for key, g in summary["diversity"].items():
        lines.append(f"| {key} | {g['rows']} | {g['distinct']} | {g['top3']} "
                     f"| {g['top3_share']:.3f} |")
    lines += [
        "",
        "## Frequency-prior baseline per family",
        "",
        "Best constant guess (most frequent canonical output) and its share.",
        "",
        "| family/direction | rows | distinct | mode | share |",
        "|---|---|---|---|---|",
    ]
    for key, p in summary["frequency_prior"].items():
        lines.append(f"| {key} | {p['rows']} | {p['distinct']} | "
                     f"`{p['mode']}` | {p['mode_share']:.3f} |")
    lines += [
        "",
        "## Checks",
        "",
    ]
    for name, ok in summary["checks"].items():
        lines.append(f"- {'PASS' if ok else 'FAIL'} `{name}`")
    lines += [
        "",
        "## Schema (`runs/b2fix_arena_ladder.jsonl`)",
        "",
        "Common fields: `id`, `level` (D0-D4), `family`, `direction`",
        "(`forward`/`inverse`), `split` (`learn`/`learn_param_holdout`/`hold`),",
        "`param_split` (`train`/`heldout`/`hold`), `param` (true parameter,",
        "JSON), `input_kind`, `input_expr`, `code`, `canonical_output`,",
        "`output_type` (forward).",
        "",
        "- forward: `input` (JSON value), `code` is the full function;",
        "  `canonical_output` is the exact canonical result of `f(input)`",
        "  (strings raw, ints decimal, lists `repr`).",
        "- inverse: `code` is the function with a `__HOLE__` placeholder,",
        "  `hole` = {name, kind, candidates}, `shown` = {input, output},",
        "  `hidden` = {input, output}, `valid_answers` = every candidate fill",
        "  reproducing both pairs, `canonical_output` = its JSON list, and",
        "  `checker` describes the rule. Hardcoding the shown output fails",
        "  because the hidden pair is not shown and its output differs.",
        "",
        "Every row was verified by executing the generated code in an",
        "isolated subprocess (`sponge_sandbox`: timeout, restricted builtins,",
        "no imports -> no network, no filesystem).",
        "",
        "## Hashes",
        "",
        "```json",
        json.dumps(hashes, indent=2, sort_keys=True),
        "```",
        "",
        "## Run",
        "",
        "```",
        f"python3 {SCRIPT_NAME}",
        "```",
        "",
    ]
    (DOCS / DOCS_NAME).write_text("\n".join(lines))


def main():
    script_sha_before = sha256_file(__file__)
    RUNS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    step(f"start seed={SEED} script_sha256={script_sha_before}")

    result = build(seed=SEED, verify_sandbox=True)
    rows = result["rows"]
    step(f"generated rows={len(rows)} sandbox_forward_failures="
         f"{len(result['problems']['forward'])} sandbox_inverse_failures="
         f"{len(result['problems']['inverse'])}")

    summary = summarize(rows, result["problems"], SEED)
    data = rows_bytes(rows)
    rows_path = RUNS / ROWS_NAME
    rows_path.write_bytes(data)

    script_sha_after = sha256_file(__file__)
    docs_path = DOCS / DOCS_NAME
    hashes = {
        ROWS_NAME: sha256_bytes(data),
        SCRIPT_NAME: script_sha_after,
    }
    write_docs(summary, hashes)
    hashes[DOCS_NAME] = sha256_file(docs_path)

    passed = all(summary["checks"].values()) and not any(result["problems"].values())
    summary["status"] = "PASS" if passed else "FAIL"
    summary["generator_sha256_before"] = script_sha_before
    summary["generator_sha256_after"] = script_sha_after
    summary["v11_extension"] = {
        "version": LADDER_VERSION,
        "old_rows_sha256": LEGACY_ROWS_SHA256,
        "new_rows_sha256": hashes[ROWS_NAME],
        "rows_before": 500,
        "rows_after": len(rows),
        "new_families": summary["new_families"],
    }
    summary["hashes"] = hashes
    summary["outputs"] = [str(rows_path), str(RUNS / SUMMARY_NAME),
                          str(RUNS / HASHES_NAME), str(docs_path)]
    (RUNS / SUMMARY_NAME).write_text(json.dumps(summary, indent=2) + "\n")
    (RUNS / HASHES_NAME).write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")

    for name, ok in summary["checks"].items():
        print(f"CHECK {'PASS' if ok else 'FAIL'} {name}", flush=True)
    print(f"SUMMARY status={summary['status']} rows={len(rows)} "
          f"max_top3_share={summary['max_top3_share']:.3f} "
          f"max_family_prior_share={summary['max_family_prior_share']:.3f}",
          flush=True)
    step(f"done hashes={hashes}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
