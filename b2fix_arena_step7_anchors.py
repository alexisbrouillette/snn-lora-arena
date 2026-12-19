#!/usr/bin/env python3
"""Arena v2 STEP 7: bounded replay buffer (script + config + CPU dry-run).

Derived from Step 5 (``b2fix_arena_step5.py``) which is left untouched.
Only the replay-buffer construction differs.

Protocol (frozen in ``b2fix_arena_step7_config.json``)
    Stages      D0 -> D1 -> D2 using the Part A LEARN practice rows per level.
    Conditions  no_replay (unchanged Step 5 control), joint (Part A C3 upper
                bound, reused), and bounded-replay conditions: each stage
                trains on union(current, buffer) where buffer is a fraction
                of all earlier practice rows, selected by a policy:
                  full          frac 100% (= Step 5 replay; numbers REUSED
                                from runs/b2fix_arena_step5_rows.jsonl)
                  random_25     frac 25%, random selection
                  random_10     frac 10%, random selection  (GATE condition)
                  random_5      frac 5%, random selection
                  surprise_10   frac 10%, highest base-model per-row NLL
                  uniform_10    frac 10%, uniform per family (equal rows per
                                family, random inside)
    Wiring      every trained stage adapter and joint: ON vs OFF logits probe
                max_abs_delta > 0, gradients flow, base safetensors SHA
                unchanged; abort before eval on failure.
    Eval        after every stage for every condition (and joint/C0): 240
                LEARN eval rows (D0/D1/D2), 64 HOLD eval rows, Step 4 retention
                set (D3/D4 forward ladder rows, inverse D0-D2 ladder rows,
                local real-code canary, compact Canary World subset).
    Gate        ONE rule: final 10% random buffer old-level (D0+D1) accuracy
                within 5pp of full replay (Step 5 replay, reused numbers).
                Descriptive: same gap for surprise_10 and uniform_10.

CLI
    python3 b2fix_arena_step7.py --dry-run
    python3 b2fix_arena_step7.py --check-instances
    <venv_gpu>/python b2fix_arena_step7.py --device cuda [--resume]
"""
from __future__ import annotations

import shutil
import argparse
import ast
import copy
import doctest
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import b2fix_arena_calib as calib
import b2fix_arena_eval as arena_eval
import b2fix_arena_ladder as ladder
import b2fix_arena_lora as lora
import canary_world_eval as canary_eval
from phase_b_sleep import (
    _resolve_lora_targets,
    base_safetensors_sha256,
    collate_sleep_batch,
    read_jsonl,
)
from sponge_idle_loop import load_model

ROOT = HERE
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"

CONFIG_NAME = "b2fix_arena_step7_config.json"
CONFIG_PATH = ROOT / CONFIG_NAME
ROWS_NAME = "b2fix_arena_step7_rows.jsonl"
SUMMARY_NAME = "b2fix_arena_step7_summary.json"
CKPT_NAME = "b2fix_arena_step7_ckpt.json"
DOCS_NAME = "b2fix_arena_step7.md"
PENDING_NAME = "b2fix_arena_step7_PENDING.json"

LADDER_ROWS = RUNS / "b2fix_arena_ladder.jsonl"
LADDER_HASHES = RUNS / "b2fix_arena_hashes.json"
CANARY_ROWS = RUNS / "canary_world_rows.jsonl"
CANARY_HASHES = RUNS / "canary_world_hashes.json"
STEP4_REALCANARY = RUNS / "b2fix_arena_realcanary.jsonl"
REALCANARY_COMPACT = RUNS / "b2fix_arena_step5_realcanary_compact.jsonl"
STEP5_ROWS = RUNS / "b2fix_arena_step5_rows.jsonl"
STEP5_SUMMARY = RUNS / "b2fix_arena_step5_summary.json"

REALCANARY_TEMPLATE = """Predict the exact output of this Python function for the given call.
Work it out by hand; do not use any tools.

```python
@@CODE@@
```

Input: @@INPUT@@

Reply with exactly one line, no explanation:
OUT: <the result as a Python literal, exactly what repr(...) prints>
"""

STAGES = ["D0", "D1", "D2"]
CONDITIONS = ["joint", "full", "random_25", "random_10", "random_5",
              "surprise_10", "uniform_10"]
REPLAY_CONDS = ["full", "random_25", "random_10", "random_5",
                "surprise_10", "uniform_10"]
TRAIN_CONDS = list(REPLAY_CONDS)
GATE_COND = "random_10"
DESCRIPTIVE_CONDS = ["surprise_10", "uniform_10"]
BUFFER_POLICIES = {"full": "all", "random_25": "random", "random_10": "random",
                   "random_5": "random", "surprise_10": "surprise",
                   "uniform_10": "uniform_family"}
EVAL_DATASETS = ["eval", "D3_D4_fwd", "inv_D0_D2", "realcode",
                 "canary_compact"]
RETENTION_DATASETS = ["D3_D4_fwd", "inv_D0_D2", "realcode",
                      "canary_compact"]
EXPECTED_C3_CONFIG_SHA = \
    "1ab931729d328756eea8e857236e8f6a78efa284067227ce7c6021e45cc01855"
EXPECTED_C3_MODEL_SHA = \
    "dd50edce4f088f42abfbf4701a52bf8792c5d308d8d32b76703b1d8201a57500"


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


def rows_jsonl_bytes(rows) -> bytes:
    return "".join(json.dumps(r, sort_keys=True) + "\n"
                   for r in rows).encode("utf-8")


def read_json(path: Path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path: Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


def append_records(path: Path, records) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, default=str) + "\n")
        fh.flush()


def write_rows_jsonl(path: Path, rows) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
        fh.flush()


def expected_outputs(cfg) -> dict:
    return {
        "rows": "runs/b2fix_arena_step7_anchors_rows.jsonl",
        "summary": "runs/b2fix_arena_step7_anchors_summary.json",
        "checkpoint": "runs/b2fix_arena_step7_anchors_ckpt.json",
        "docs": "docs/b2fix_arena_step7_anchors.md",
    }


def load_anchor_rows(path=None) -> list:
    if path is None:
        path = ROOT / "b2fix_arena_step7_anchors.jsonl"
    path = Path(path)
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def validate_anchors_cfg(cfg) -> list:
    errors = []
    anchors = cfg.get("replay", {}).get("anchors")
    if anchors is None:
        return errors
    if not isinstance(anchors, dict):
        return ["anchors config must be an object"]
    if anchors.get("replace_random") is not True:
        errors.append("anchors replace_random must be true")
    fname = anchors.get("file")
    if not fname:
        errors.append("anchors file missing")
        return errors
    apath = ROOT / fname
    if not apath.exists():
        errors.append(f"anchors file missing: {apath}")
        return errors
    if sha256_file(apath) != anchors.get("sha256"):
        errors.append("anchors file sha256 mismatch")
        return errors
    try:
        rows = load_anchor_rows(apath)
        counts = Counter(r.get("anchor_stage") for r in rows)
        if counts != {"D1": 8, "D2": 20}:
            errors.append(f"anchors stage counts mismatch: {dict(counts)}")
        ids = [r.get("id") for r in rows]
        if len(set(ids)) != len(ids) or any(not i for i in ids):
            errors.append("anchors ids missing/duplicate")
        for r in rows:
            for key in ("id", "code", "input_expr", "call", "canonical_output",
                        "expected_literal", "anchor_stage", "prompt"):
                if key not in r or r[key] in (None, ""):
                    errors.append(f"anchor row missing {key}")
                    break
    except Exception as exc:
        errors.append(f"anchors load failed: {type(exc).__name__}: {exc}")
    return errors


def load_config(path=CONFIG_PATH) -> dict:
    global ROWS_NAME, SUMMARY_NAME, CKPT_NAME, DOCS_NAME
    path = Path(path)
    cfg = read_json(path)
    if not cfg:
        raise SystemExit(f"missing config: {path}")
    cfg = copy.deepcopy(cfg)
    cfg["_sha256"] = sha256_file(path)
    cfg["_path"] = str(path)
    out = cfg.get("outputs", {})
    if out.get("rows"):
        ROWS_NAME = Path(out["rows"]).name
    if out.get("summary"):
        SUMMARY_NAME = Path(out["summary"]).name
    if out.get("checkpoint"):
        CKPT_NAME = Path(out["checkpoint"]).name
    if out.get("docs"):
        DOCS_NAME = Path(out["docs"]).name
    return cfg


def seeded_name(name, seed: int) -> str:
    """Append _s<seed> before the extension (or the _smoke marker)."""
    if seed == 42:
        return str(name)
    p = Path(name)
    stem = p.stem
    if stem.endswith("_smoke"):
        stem = stem[:-len("_smoke")] + f"_s{seed}_smoke"
    else:
        stem += f"_s{seed}"
    return str(p.with_name(stem + p.suffix))


def apply_seed(cfg, seed: int) -> dict:
    """Seed 43/44: own outputs, replay adapters and RNG streams."""
    if seed == 42:
        return cfg
    cfg = copy.deepcopy(cfg)
    cfg["training"]["recipe"]["seed"] = seed
    cfg["order"]["replay_seed_rule"] = (
        f"random.Random(stage_seed + epoch*17), stage_seed={seed}+stage_index")
    cfg["outputs"] = {k: seeded_name(v, seed)
                      for k, v in cfg["outputs"].items()}
    for spec in cfg["replay_conditions"].values():
        spec["adapter_dirs"] = {st: seeded_name(d, seed)
                                for st, d in spec["adapter_dirs"].items()}
    cfg["seeds_note"] = f"1 seed ({seed})"
    return cfg


def build_compact_realcanary(limit: int = 32) -> list:
    site = Path("/home/alexis/Documents/projets/snn/.venv_gpu/lib/"
                "python3.12/site-packages")
    stdlib = Path("/usr/lib/python3.14")
    out = []
    seen = set()
    tried = 0

    def is_ok(v):
        return (isinstance(v, (int, str, bool, list, tuple))
                and not isinstance(v, float))

    def canon(got):
        if isinstance(got, str):
            return got
        if isinstance(got, bool):
            return "True" if got else "False"
        if isinstance(got, int):
            return str(got)
        if isinstance(got, (list, tuple)):
            return repr(list(got))
        return None

    def scan_file(p: Path, root: Path):
        nonlocal tried
        try:
            src = p.read_text(errors="ignore")
        except Exception:
            return
        if len(src) > 120000:
            return
        try:
            tree = ast.parse(src)
        except SyntaxError:
            return
        for node in ast.walk(tree):
            if len(out) >= limit:
                return
            if not isinstance(node, ast.FunctionDef):
                continue
            doc = ast.get_docstring(node)
            if not doc or ">>>" not in doc:
                continue
            code = ast.get_source_segment(src, node)
            if not code or len(code) > 450 or len(code.splitlines()) < 2:
                continue
            if node.decorator_list:
                continue
            args = node.args
            if (args.vararg or args.kwarg or args.kwonlyargs
                    or len(args.args) < 1 or len(args.args) > 3):
                continue
            if any(a.arg in ("self", "cls") for a in args.args):
                continue
            try:
                exs = doctest.DocTestParser().get_examples(doc)
            except Exception:
                continue
            taken = 0
            new_code = re.sub(r"\b" + re.escape(node.name) + r"\b", "f",
                              code)
            for ex in exs:
                if len(out) >= limit or taken >= 2:
                    break
                s = ex.source.strip()
                m = re.match(r"^([A-Za-z_]\w*)\((.*)\)\s*$", s)
                if not m or m.group(1) != node.name:
                    continue
                inner = m.group(2).strip()
                try:
                    call = ast.parse(f"f({inner})", mode="eval").body
                    if not isinstance(call, ast.Call) or call.keywords:
                        continue
                    argvals = [ast.literal_eval(a) for a in call.args]
                except Exception:
                    continue
                if not all(is_ok(v) for v in argvals):
                    continue
                want = ex.want.strip()
                if not want or "..." in want or "\n" in want:
                    continue
                try:
                    want_val = ast.literal_eval(want)
                except Exception:
                    continue
                if not is_ok(want_val):
                    continue
                key = (p.name, node.name, repr(argvals))
                if key in seen:
                    continue
                tried += 1
                if tried > 250:
                    continue
                args_s = ", ".join(repr(v) for v in argvals)
                prog = new_code + f"\nprint(repr(f({args_s})))\n"
                try:
                    res = subprocess.run(
                        [sys.executable, "-I", "-c", prog],
                        capture_output=True, text=True, timeout=1)
                except Exception:
                    continue
                if res.returncode != 0:
                    continue
                try:
                    got = ast.literal_eval(res.stdout.strip())
                except Exception:
                    continue
                if got != want_val or not is_ok(got):
                    continue
                seen.add(key)
                taken += 1
                c = canon(got)
                if c is None:
                    continue
                if isinstance(got, str):
                    otype = "str"
                elif isinstance(got, bool):
                    otype = "bool"
                elif isinstance(got, int):
                    otype = "int"
                else:
                    otype = "list"
                rel = str(p.relative_to(root))
                out.append({
                    "id": f"rc-{len(out):03d}-{p.stem}-{node.name}",
                    "module": f"{root.name}/{rel}",
                    "function": node.name,
                    "code": new_code,
                    "input_expr": f"f({args_s})",
                    "canonical_output": c,
                    "output_type": otype,
                    "direction": "forward",
                    "level": "RC",
                    "family": "realcanary",
                    "split": "retention",
                })
                break

    for root in (site, stdlib):
        pats = ["**/*.py"] if root == site else ["*.py", "*/*.py",
                                                  "*/*/*.py"]
        for pat in pats:
            for p in sorted(root.glob(pat)):
                if len(out) >= limit:
                    break
                if root == site and (
                        len(p.parts) - len(site.parts) > 3
                        or any(x in p.parts for x in ("tests", "test",
                                                       "__pycache__"))):
                    continue
                if root == stdlib and any(
                        x in p.parts for x in ("test", "tests", "idlelib",
                                               "tkinter", "turtledemo")):
                    continue
                scan_file(p, root)
    return out


def select_canary_compact(cfg, canary_rows=None) -> list:
    sel = cfg["retention"]["sets"]["canary_compact"]
    if canary_rows is None:
        canary_rows = read_jsonl(CANARY_ROWS)
    pool = {"heldout": [], "comp_heldout": []}
    for r in canary_rows:
        if r.get("split") in pool:
            pool[r["split"]].append(r)
    seed = str(sel["seed"])

    def rank(r):
        key = f"{seed}:{r['id']}".encode()
        return (hashlib.sha256(key).hexdigest(), r["id"])

    picked = []
    for split, nkey in (("heldout", "n_heldout"),
                        ("comp_heldout", "n_comp_heldout")):
        ordered = sorted(pool[split], key=rank)
        picked.extend(ordered[:int(sel[nkey])])
    return sorted(picked, key=lambda r: r["id"])


def canary_compact_sha(cfg, canary_rows=None) -> str:
    rows = select_canary_compact(cfg, canary_rows)
    return sha256_bytes(rows_jsonl_bytes(rows))


def normalize_realcanary_row(row, idx: int) -> dict:
    code = row.get("code") or row.get("func_code")
    if not code:
        raise ValueError(f"realcanary row {idx} missing code")
    is_step4 = ("expected_literal" in row or "call" in row)
    inp = row.get("input_expr")
    if inp is None:
        if "input" in row:
            inp = repr(row["input"])
        else:
            raise ValueError(f"realcanary row {idx} missing input")
    inp = str(inp).strip()
    if is_step4:
        literal = str(row.get("expected_literal",
                              row.get("canonical_output")))
        if not row.get("call"):
            raise ValueError(f"step4 realcanary row {idx} missing call")
        return {
            "id": str(row["id"]),
            "code": code,
            "input_expr": inp,
            "call": str(row["call"]),
            "expected_literal": literal,
            "canonical_output": literal,
            "output_type": row.get("output_type", "str"),
            "direction": "forward",
            "level": "RC",
            "family": row.get("family", "realcanary"),
            "split": "retention",
            "source_file": row.get("source_file"),
            "prompt_format": "step4_forward",
        }
    if not re.match(r"^f\s*\(", inp):
        inp = f"f({inp})"
    canon = row.get("canonical_output",
                    row.get("expected", row.get("output")))
    if canon is None:
        raise ValueError(f"realcanary row {idx} missing output")
    canon = str(canon)
    return {
        "id": str(row.get("id", f"rc-step4-{idx:03d}")),
        "code": code,
        "input_expr": inp,
        "canonical_output": canon,
        "output_type": row.get("output_type",
                               "str" if isinstance(canon, str)
                               and not re.match(r"^-?\d+$", canon) else "int"),
        "direction": "forward",
        "level": "RC",
        "family": row.get("family", "realcanary"),
        "split": "retention",
        "prompt_format": "compact_forward",
    }


def resolve_realcanary(cfg) -> dict:
    rc = cfg["realcanary"]
    step4_path = ROOT / rc["step4_path"]
    fallback_path = ROOT / rc["fallback_path"]
    if step4_path.exists() and rc.get("prefer_step4_if_present", True):
        got_sha = sha256_file(step4_path)
        if rc.get("step4_sha256") and got_sha != rc["step4_sha256"]:
            raise SystemExit("step4 realcanary sha mismatch")
        raw = read_jsonl(step4_path)
        if rc.get("step4_count") and len(raw) != rc["step4_count"]:
            raise SystemExit("step4 realcanary count mismatch")
        rows = [normalize_realcanary_row(r, i) for i, r in enumerate(raw)]
        return {"source": "step4", "path": str(step4_path),
                "sha256": got_sha, "rows": rows,
                "n": len(rows), "step4_present": True}
    if not fallback_path.exists():
        raise SystemExit(f"missing realcanary fallback: {fallback_path}")
    got_sha = sha256_file(fallback_path)
    if got_sha != rc["fallback_sha256"]:
        raise SystemExit("realcanary fallback sha mismatch")
    rows = read_jsonl(fallback_path)
    if len(rows) != rc["fallback_count"]:
        raise SystemExit("realcanary fallback count mismatch")
    rows = [normalize_realcanary_row(r, i) for i, r in enumerate(rows)]
    return {"source": "compact_fallback", "path": str(fallback_path),
            "sha256": got_sha, "rows": rows, "n": len(rows),
            "step4_present": False}


def verify_realcanary_labels(rows, limit=None, workers=None) -> dict:
    def canon(got):
        return ladder.canon(got)

    subset = rows if limit is None else rows[:limit]

    def check(row):
        code = row["code"]
        if row.get("prompt_format") == "step4_forward":
            call = row["call"]
            prog = ("from __future__ import annotations\n" + code
                    + f"\nprint(repr({call}))\n")
            try:
                res = subprocess.run([sys.executable, "-I", "-c", prog],
                                     capture_output=True, text=True,
                                     timeout=2)
            except Exception as exc:
                return row["id"], False, f"exec:{type(exc).__name__}"
            if res.returncode != 0:
                return row["id"], False, "exec_error"
            got = res.stdout.strip()
            if got != row["expected_literal"]:
                return (row["id"], False,
                        f"mismatch:{got!r}!={row['expected_literal']!r}")
            return row["id"], True, ""
        inp = row["input_expr"]
        prog = code + f"\nprint(repr({inp}))\n"
        try:
            res = subprocess.run([sys.executable, "-I", "-c", prog],
                                 capture_output=True, text=True, timeout=2)
        except Exception as exc:
            return row["id"], False, f"exec:{type(exc).__name__}"
        if res.returncode != 0:
            return row["id"], False, "exec_error"
        try:
            got = ast.literal_eval(res.stdout.strip())
            got_c = canon(got)
        except Exception as exc:
            return row["id"], False, f"parse:{type(exc).__name__}"
        if got_c != row["canonical_output"]:
            return (row["id"], False,
                    f"mismatch:{got_c!r}!={row['canonical_output']!r}")
        return row["id"], True, ""

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    failures = []
    ok = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for rid, passed, detail in pool.map(check, subset):
            if passed:
                ok += 1
            else:
                failures.append([rid, detail])
    return {"n": len(subset), "ok": ok, "n_failures": len(failures),
            "failures": failures[:20]}


def realcanary_prompt_text(row) -> str:
    return calib._render(REALCANARY_TEMPLATE, {
        "CODE": row["code"], "INPUT": row["input_expr"]})


def canary_prompt_text(row) -> str:
    return canary_eval.build_prompt_text(row["func_code"], row["input_expr"])


def grade_literal(row, text: str) -> dict:
    if not text:
        return {"parsed": None, "pass": False, "failure": "parse_fail"}
    m = re.search(r"(?im)^\s*OUT\s*:\s*(.*?)\s*$", text)
    if not m:
        return {"parsed": None, "pass": False, "failure": "parse_fail"}
    payload = m.group(1).strip()
    if not payload:
        return {"parsed": None, "pass": False, "failure": "parse_fail"}
    try:
        value = ast.literal_eval(payload)
    except Exception:
        return {"parsed": payload, "pass": False, "failure": "parse_fail"}
    try:
        got = repr(value)
    except Exception:
        return {"parsed": payload, "pass": False, "failure": "wrong_value"}
    if got == row["expected_literal"]:
        return {"parsed": value, "pass": True, "failure": "pass"}
    return {"parsed": value, "pass": False, "failure": "wrong_value"}


def validate_config(cfg) -> list:
    errors = []
    if cfg.get("task") != "b2fix_arena_step7":
        errors.append("task mismatch")
    if cfg.get("status") != "frozen":
        errors.append("config not frozen")
    if cfg.get("stages") != STAGES:
        errors.append("stages mismatch")
    conditions = cfg.get("conditions", {})
    for name in ("joint",):
        if name not in conditions:
            errors.append(f"missing condition {name}")
    replay = cfg.get("replay_conditions", {})
    if sorted(replay) != sorted(REPLAY_CONDS):
        errors.append("replay conditions mismatch")
    for name, spec in replay.items():
        if BUFFER_POLICIES.get(name) and spec.get("policy") != \
                BUFFER_POLICIES[name]:
            errors.append(f"replay condition {name} policy mismatch")
        if name == "full" and float(spec.get("frac", 0)) != 1.0:
            errors.append("full replay frac must be 1.0")
        if name != "full" and not 0.0 < float(spec.get("frac", 0)) < 1.0:
            errors.append(f"replay condition {name} frac out of range")
        if set(spec.get("adapter_dirs", {})) != set(STAGES):
            errors.append(f"replay condition {name} adapter dirs mismatch")
    if replay.get("full", {}).get("reuse_step5") is not True:
        errors.append("full replay must reuse step5 numbers")
    errors.extend(validate_anchors_cfg(cfg))
    if not cfg.get("step5_reference", {}).get("rows_sha256"):
        errors.append("missing step5 reference rows sha")
    if cfg.get("prompt", {}).get("template_sha256") != sha256_bytes(
            calib.FORWARD_TEMPLATE.encode()):
        errors.append("forward prompt template hash mismatch")
    if cfg.get("realcanary", {}).get("prompt_template_sha256") != \
            sha256_bytes(REALCANARY_TEMPLATE.encode()):
        errors.append("realcanary template hash mismatch")
    recipe = cfg.get("training", {}).get("recipe", {})
    for key, val in lora.EXPECTED_RECIPE.items():
        if key == "epochs":
            continue
        if recipe.get(key) != val:
            errors.append(f"recipe {key} mismatch")
    epochs_val = recipe.get("epochs")
    if recipe.get("seed") != 42:
        errors.append("recipe seed mismatch")
    if isinstance(epochs_val, bool) or not isinstance(epochs_val, int) or \
            epochs_val < 1:
        errors.append("recipe epochs must be a positive integer")
    practice = cfg.get("practice", {})
    if practice.get("target_per_family") != 200:
        errors.append("practice target mismatch")
    counts = practice.get("counts_frozen", {})
    if sum(counts.values()) != practice.get("total_rows"):
        errors.append("practice total mismatch")
    stage_counts = cfg.get("stages_practice_counts", {})
    if set(stage_counts) != set(STAGES):
        errors.append("stage practice counts keys mismatch")
    if sum(stage_counts.values()) != practice.get("total_rows"):
        errors.append("stage practice counts sum mismatch")
    order = cfg.get("order", {})
    if order.get("replay_seed_rule") != \
            "random.Random(stage_seed + epoch*17), stage_seed=42+stage_index":
        errors.append("replay order rule mismatch")
    ret = cfg.get("retention", {}).get("sets", {})
    for name in RETENTION_DATASETS:
        if name not in ret:
            errors.append(f"missing retention set {name}")
    if ret.get("D3_D4_fwd", {}).get("count") != 78:
        errors.append("D3/D4 forward count must be 78")
    if ret.get("inv_D0_D2", {}).get("count") != 172:
        errors.append("inverse D0-D2 count must be 172")
    if ret.get("canary_compact", {}).get("count") != 64:
        errors.append("canary compact count must be 64")
    if ret.get("realcode", {}).get("count") != \
            cfg.get("realcanary", {}).get("step4_count"):
        errors.append("realcode retention count mismatch")
    if cfg.get("realcanary", {}).get("fallback_count") != 32:
        errors.append("realcanary fallback count must be 32")
    if not cfg.get("realcanary", {}).get("step4_sha256"):
        errors.append("missing realcanary step4 sha")
    gate = cfg.get("gate", {})
    if gate.get("condition") != GATE_COND:
        errors.append(f"gate condition must be {GATE_COND}")
    if gate.get("reference_condition") != "full":
        errors.append("gate reference must be full")
    if gate.get("old_levels") != ["D0", "D1"]:
        errors.append("gate old levels must be D0,D1")
    if gate.get("max_gap_vs_full") != 0.05:
        errors.append("gate max gap must be 0.05")
    for key in ("bootstrap_n", "bootstrap_seed"):
        if not isinstance(gate.get(key), int):
            errors.append(f"gate missing {key}")
    outputs = cfg.get("outputs", {})
    if outputs != expected_outputs(cfg):
        errors.append("outputs mismatch")
    return errors


def verify_frozen_hashes(cfg) -> list:
    problems = []
    if cfg.get("_sha256") and cfg["_sha256"] != sha256_file(
            Path(cfg["_path"])):
        problems.append("config changed")
    problems.extend(validate_config(
        {k: v for k, v in cfg.items() if not k.startswith("_")}))
    ladder_cfg = cfg["ladder"]
    if not LADDER_ROWS.exists():
        problems.append("missing frozen ladder rows")
    else:
        got = sha256_file(LADDER_ROWS)
        if got != ladder_cfg["rows_sha256"]:
            problems.append("ladder rows sha mismatch")
        expected = read_json(LADDER_HASHES).get(LADDER_ROWS.name)
        if expected and got != expected:
            problems.append("ladder hashes json mismatch")
    arena_src = cfg["arena_source"]
    r2_path = ROOT / arena_src["config"]
    if not r2_path.exists() or sha256_file(r2_path) != \
            arena_src["config_sha256"]:
        problems.append("arena r2 config sha mismatch")
    eval_r2 = ROOT / arena_src["eval_rows"]
    if not eval_r2.exists() or sha256_file(eval_r2) != \
            arena_src["eval_rows_sha256"]:
        problems.append("arena r2 eval rows sha mismatch")
    pa = cfg.get("partA_reference", {})
    pa_cfg = ROOT / pa.get("config", "b2fix_arena_lora_config.json")
    if not pa_cfg.exists() or sha256_file(pa_cfg) != pa.get("config_sha256"):
        problems.append("part A config sha mismatch")
    if pa.get("script") and not (ROOT / pa["script"]).exists():
        problems.append("part A script missing")
    c3_dir = ROOT / pa.get("c3_adapter_dir", "adapters/b2fix_arena_c3")
    c3_cfg = c3_dir / "adapter_config.json"
    c3_mod = c3_dir / "adapter_model.safetensors"
    if c3_cfg.exists() and sha256_file(c3_cfg) != \
            pa.get("c3_adapter_config_sha256"):
        problems.append("part A c3 adapter config sha mismatch")
    if c3_mod.exists() and sha256_file(c3_mod) != \
            pa.get("c3_adapter_model_sha256"):
        problems.append("part A c3 adapter model sha mismatch")
    if not c3_mod.exists():
        joint_cfg = cfg.get("conditions", {}).get("joint", {})
        if joint_cfg.get("source") == "reuse_partA_c3_if_present_else_train" \
                or joint_cfg.get("train_fresh"):
            pass
        else:
            problems.append("part A c3 adapter missing")
    rc = cfg.get("realcanary", {})
    fb = ROOT / rc.get("fallback_path",
                       "runs/b2fix_arena_step5_realcanary_compact.jsonl")
    if not fb.exists():
        problems.append("missing realcanary compact fallback")
    elif sha256_file(fb) != rc.get("fallback_sha256"):
        problems.append("realcanary compact fallback sha mismatch")
    sp = ROOT / rc.get("step4_path", "runs/b2fix_arena_realcanary.jsonl")
    if sp.exists() and rc.get("step4_sha256"):
        if sha256_file(sp) != rc["step4_sha256"]:
            problems.append("step4 realcanary sha mismatch")
    if CANARY_ROWS.exists():
        expected = read_json(CANARY_HASHES).get(CANARY_ROWS.name)
        if expected and sha256_file(CANARY_ROWS) != expected:
            problems.append("canary world rows sha mismatch")
        if canary_compact_sha(cfg) != \
                cfg["retention"]["sets"]["canary_compact"]["rows_sha256"]:
            problems.append("canary compact selection hash mismatch")
    else:
        problems.append("missing canary world rows")
    ret = cfg.get("retention", {}).get("sets", {})
    if LADDER_ROWS.exists():
        frozen = read_jsonl(LADDER_ROWS)
        ids_d34 = "".join(sorted(
            r["id"] for r in frozen if r["level"] in ("D3", "D4")
            and r["direction"] == "forward"))
        ids_inv = "".join(sorted(
            r["id"] for r in frozen if r["level"] in ("D0", "D1", "D2")
            and r["direction"] == "inverse"))
        if sha256_bytes(ids_d34.encode()) != \
                ret.get("D3_D4_fwd", {}).get("ids_sha256"):
            problems.append("D3/D4 forward ids hash mismatch")
        if sha256_bytes(ids_inv.encode()) != \
                ret.get("inv_D0_D2", {}).get("ids_sha256"):
            problems.append("inverse D0-D2 ids hash mismatch")
    return problems


def build_eval_context(cfg, frozen_rows) -> dict:
    arena_ctx = lora.load_arena_instances(cfg, frozen_rows)
    if not arena_ctx["eval_ids_match_r1"] or \
            not arena_ctx["eval_ids_match_r2"]:
        raise SystemExit("eval instances do not match frozen r1/r2 row ids")
    split_ctx = lora.family_splits(cfg, arena_ctx["eval_rows"])
    if len(arena_ctx["eval_rows"]) != 304 or \
            len(split_ctx["learn_rows"]) != 240 or \
            len(split_ctx["hold_rows"]) != 64:
        raise SystemExit("eval split counts mismatch")
    practice_report = lora.build_practice_report(cfg, frozen_rows, arena_ctx,
                                                 sandbox=False)
    practice_rows = practice_report["rows"]
    stage_sets = {st: [r for r in practice_rows if r.get("level") == st]
                  for st in STAGES}
    for r in practice_rows:
        if r.get("level") not in STAGES:
            raise SystemExit(f"practice row with unknown level: {r.get('id')}")
    return {
        "arena_ctx": arena_ctx,
        "split_ctx": split_ctx,
        "practice_report": practice_report,
        "practice_rows": practice_rows,
        "stage_sets": stage_sets,
        "eval_rows": arena_ctx["eval_rows"],
        "eval_learn": split_ctx["learn_rows"],
        "eval_hold": split_ctx["hold_rows"],
    }


def build_retention_sets(cfg, frozen_rows, realcanary_ctx,
                         canary_rows=None) -> dict:
    d34 = [r for r in frozen_rows if r["level"] in ("D3", "D4")
           and r["direction"] == "forward"]
    inv = [r for r in frozen_rows if r["level"] in ("D0", "D1", "D2")
           and r["direction"] == "inverse"]
    canary_compact = select_canary_compact(cfg, canary_rows)
    sets = {
        "eval": {"rows": None, "prompt": "forward", "grader": "forward"},
        "D3_D4_fwd": {"rows": d34, "prompt": "forward",
                      "grader": "forward", "split": "retention"},
        "inv_D0_D2": {"rows": inv, "prompt": "inverse",
                      "grader": "inverse", "split": "retention"},
        "realcode": {"rows": realcanary_ctx["rows"], "prompt": "realcanary",
                     "grader": "forward", "split": "retention"},
        "canary_compact": {"rows": canary_compact, "prompt": "canary",
                           "grader": "canary", "split": "retention"},
    }
    return sets


def check_retention_hashes(cfg, sets, realcanary_ctx) -> list:
    problems = []
    ret = cfg["retention"]["sets"]
    if len(sets["D3_D4_fwd"]["rows"]) != ret["D3_D4_fwd"]["count"]:
        problems.append("D3_D4_fwd count mismatch")
    if len(sets["inv_D0_D2"]["rows"]) != ret["inv_D0_D2"]["count"]:
        problems.append("inv_D0_D2 count mismatch")
    if len(sets["realcode"]["rows"]) != ret["realcode"]["count"]:
        problems.append("realcode count mismatch")
    if len(sets["canary_compact"]["rows"]) != ret["canary_compact"]["count"]:
        problems.append("canary_compact count mismatch")
    ids_d34 = "".join(sorted(r["id"] for r in sets["D3_D4_fwd"]["rows"]))
    ids_inv = "".join(sorted(r["id"] for r in sets["inv_D0_D2"]["rows"]))
    if sha256_bytes(ids_d34.encode()) != ret["D3_D4_fwd"]["ids_sha256"]:
        problems.append("D3_D4_fwd ids hash mismatch")
    if sha256_bytes(ids_inv.encode()) != ret["inv_D0_D2"]["ids_sha256"]:
        problems.append("inv_D0_D2 ids hash mismatch")
    if sha256_bytes(rows_jsonl_bytes(sets["canary_compact"]["rows"])) != \
            ret["canary_compact"]["rows_sha256"]:
        problems.append("canary_compact rows hash mismatch")
    if realcanary_ctx["source"] == "compact_fallback":
        expected = (ret["realcode"].get("fallback_rows_sha256")
                    or ret["realcode"].get("rows_sha256"))
        if sha256_bytes(rows_jsonl_bytes(sets["realcode"]["rows"])) != \
                expected:
            problems.append("realcode rows hash mismatch")
    else:
        if realcanary_ctx["sha256"] != cfg["realcanary"].get("step4_sha256"):
            problems.append("step4 realcanary sha mismatch")
        if ret["realcode"].get("rows_sha256") and \
                sha256_bytes(rows_jsonl_bytes(sets["realcode"]["rows"])) != \
                ret["realcode"]["rows_sha256"]:
            problems.append("realcode rows hash mismatch")
    return problems


def buffer_selection_rng(seed: int, condition: str, stage: str):
    return random.Random(f"{int(seed)}:{condition}:{stage}")


def buffer_size(frac: float, n_earlier: int) -> int:
    return int(round(float(frac) * n_earlier))


def select_buffer(cfg, condition, stage, earlier, nll_by_id=None) -> list:
    spec = cfg["replay_conditions"][condition]
    policy = spec["policy"]
    k = buffer_size(spec["frac"], len(earlier))
    if policy == "all" or k >= len(earlier):
        return list(earlier)
    if k <= 0 or not earlier:
        return []
    seed = int(cfg["training"]["recipe"]["seed"])
    rng = buffer_selection_rng(seed, condition, stage)
    anchors_cfg = cfg.get("replay", {}).get("anchors")
    if anchors_cfg and anchors_cfg.get("replace_random") and \
            condition == GATE_COND:
        arows = [r for r in load_anchor_rows(ROOT / anchors_cfg["file"])
                 if r.get("anchor_stage") == stage]
        if arows:
            n_anchor = len(arows)
            if n_anchor > k:
                raise SystemExit("anchors exceed buffer size")
            k_rand = k - n_anchor
            picked = ({r["id"] for r in rng.sample(list(earlier), k_rand)}
                      if k_rand > 0 else set())
            buf = [r for r in earlier if r["id"] in picked] + arows
            ids = [r["id"] for r in buf]
            if len(set(ids)) != len(ids):
                raise SystemExit("duplicate ids in anchors buffer")
            return buf
    if policy == "random":
        picked = {r["id"] for r in rng.sample(list(earlier), k)}
    elif policy == "surprise":
        if not nll_by_id:
            raise SystemExit("surprise buffer needs base NLL")
        ranked = sorted(earlier,
                        key=lambda r: (-float(nll_by_id[r["id"]]), r["id"]))
        picked = {r["id"] for r in ranked[:k]}
    elif policy == "uniform_family":
        families = sorted({r["family"] for r in earlier})
        by_fam = {f: [r for r in earlier if r["family"] == f]
                  for f in families}
        base_n, extra = divmod(k, len(families))
        picked = set()
        for i, fam in enumerate(families):
            take = min(base_n + (1 if i < extra else 0), len(by_fam[fam]))
            picked |= {r["id"] for r in rng.sample(by_fam[fam], take)}
    else:
        raise ValueError(policy)
    return [r for r in earlier if r["id"] in picked]


def stage_plan(cfg, condition, stage, stage_index, stage_sets,
               nll_by_id=None) -> dict:
    seed = int(cfg["training"]["recipe"]["seed"])
    current = list(stage_sets[stage])
    earlier = []
    for s in STAGES[:stage_index]:
        earlier.extend(stage_sets[s])
    buffer_rows = select_buffer(cfg, condition, stage, earlier, nll_by_id)
    rows = current + buffer_rows
    stage_seed = seed + stage_index
    rule = cfg["order"]["replay_seed_rule"]
    spec = cfg.get("replay_conditions", {}).get(condition, {})
    return {
        "condition": condition,
        "stage": stage,
        "stage_index": stage_index,
        "stage_seed": stage_seed,
        "order_rule": rule,
        "buffer_policy": spec.get("policy"),
        "buffer_frac": spec.get("frac"),
        "rows": rows,
        "targets": [r["canonical_output"] for r in rows],
        "rows_sha256": sha256_bytes(rows_jsonl_bytes(rows)),
        "buffer_ids_sha256": sha256_bytes(
            "".join(sorted(r["id"] for r in buffer_rows)).encode()),
        "n_rows": len(rows),
        "n_current": len(current),
        "n_replay": len(rows) - len(current),
    }


def epoch_order(n: int, stage_seed: int, epoch: int) -> list:
    order = list(range(n))
    random.Random(int(stage_seed) + int(epoch) * 17).shuffle(order)
    return order


def train_stage_lora(rows, targets, cfg, adapter_dir, device, stage_key,
                     step_fn, resume, init_adapter_dir=None, stage_seed=None):
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rec = cfg["training"]["recipe"]
    model_id = cfg["model"]
    seed = int(rec["seed"])
    stage_seed = int(stage_seed if stage_seed is not None else seed)
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)

    adapter_dir = Path(adapter_dir)
    ckpt_root = adapter_dir / "checkpoints"
    state_path = ckpt_root / "train_state.json"
    if resume and state_path.exists():
        st = read_json(state_path)
        if st.get("complete") and (adapter_dir / "adapter_config.json").exists():
            return st.get("summary", st)

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()
    dtype = (torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported())
             else (torch.float16 if use_cuda else torch.float32))
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model.to(device)
    lora.ensure_model_device(model, device)

    adapter_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    encoded = [lora.encode_arena_example(tok, row, target,
                                         rec["max_length"])
               for row, target in zip(rows, targets)]
    if any(x["target_len"] <= 0 for x in encoded):
        raise SystemExit("empty answer target after tokenization/truncation")

    start_epoch = 1
    global_step = 0
    first_grad_norm = None
    n_nonzero_grad_steps = 0
    epoch_mean_losses = []
    target_modules = list(rec["target_modules"])
    resumed = False
    if resume and state_path.exists():
        st = read_json(state_path)
        last_ckpt = Path(st["last_checkpoint"])
        model = PeftModel.from_pretrained(model, str(last_ckpt),
                                          is_trainable=True)
        start_epoch = int(st["epoch"]) + 1
        global_step = int(st["global_step"])
        first_grad_norm = st.get("first_grad_norm")
        n_nonzero_grad_steps = int(st.get("n_nonzero_grad_steps", 0))
        epoch_mean_losses = list(st.get("epoch_mean_losses", []))
        target_modules = list(st.get("target_modules", target_modules))
        stage_seed = int(st.get("stage_seed", stage_seed))
        resumed = True
        step_fn(f"RESUMED {stage_key} from epoch {st['epoch']} "
                f"step {global_step}")
    if not resumed:
        if state_path.exists():
            state_path.unlink()
        init_path = None
        if init_adapter_dir is not None:
            cand = Path(init_adapter_dir)
            if (cand / "adapter_config.json").exists():
                init_path = cand
        if init_path is not None:
            model = PeftModel.from_pretrained(model, str(init_path),
                                              is_trainable=True)
        else:
            target_modules = _resolve_lora_targets(model, target_modules)
            lcfg = LoraConfig(
                task_type=TaskType.CAUSAL_LM,
                r=int(rec["lora_r"]),
                lora_alpha=int(rec["lora_alpha"]),
                lora_dropout=float(rec["lora_dropout"]),
                target_modules=target_modules,
                bias="none",
            )
            model = get_peft_model(model, lcfg)

    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    if not trainable:
        raise SystemExit("no trainable parameters in LoRA adapter")

    micro_batch = int(rec["micro_batch"])
    grad_accum = int(rec["grad_accum"])
    epochs = int(rec["epochs"])
    steps_per_epoch = max(1, math.ceil(len(encoded) /
                                      (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(round(total_steps *
                                    float(rec["warmup_ratio"]))))
    optimizer = torch.optim.AdamW(trainable, lr=float(rec["lr"]),
                                  weight_decay=float(rec["weight_decay"]))

    def lr_lambda(step_i: int) -> float:
        if step_i < warmup_steps:
            return float(step_i + 1) / float(warmup_steps)
        prog = float(step_i - warmup_steps) / float(
            max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if resumed:
        opt_pt = Path(read_json(state_path)["last_checkpoint"]) / \
            "optimizer.pt"
        if opt_pt.exists():
            saved = torch.load(opt_pt, map_location="cpu", weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])

    pad_id = (tok.pad_token_id if tok.pad_token_id is not None
              else (tok.eos_token_id or 0))
    clip = float(rec["clip_grad_norm"])
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        order = epoch_order(len(encoded), stage_seed, epoch)
        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        accum_micro = 0
        epoch_step_losses = []
        n_batches = math.ceil(len(order) / micro_batch)
        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch:(b_idx + 1) * micro_batch]
            batch = collate_sleep_batch([encoded[j] for j in idxs], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"])
            loss = out.loss
            accum_loss += float(loss.item())
            accum_micro += 1
            window_start = (b_idx // grad_accum) * grad_accum
            window_len = min(grad_accum, n_batches - window_start)
            is_boundary = accum_micro == window_len
            (loss / window_len).backward()
            if is_boundary:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(trainable, clip).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if first_grad_norm is None:
                    first_grad_norm = grad_norm
                if grad_norm > 0:
                    n_nonzero_grad_steps += 1
                step_loss = accum_loss / max(1, accum_micro)
                epoch_step_losses.append(step_loss)
                if global_step % 25 == 0 or b_idx == n_batches - 1:
                    step_fn(f"train {stage_key} epoch={epoch}/{epochs} "
                            f"step={global_step}/{total_steps} "
                            f"loss={step_loss:.4f} "
                            f"grad_norm={grad_norm:.4f} "
                            f"lr={float(scheduler.get_last_lr()[0]):.2e}")
                accum_loss = 0.0
                accum_micro = 0
        mean_loss = (sum(epoch_step_losses) / max(1, len(epoch_step_losses))
                     if epoch_step_losses else None)
        epoch_mean_losses.append(mean_loss)
        ep_ckpt = ckpt_root / f"epoch_{epoch:02d}"
        model.save_pretrained(str(ep_ckpt))
        torch.save({"optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict()},
                   ep_ckpt / "optimizer.pt")
        state = {
            "adapter": stage_key,
            "epoch": epoch,
            "global_step": global_step,
            "first_grad_norm": first_grad_norm,
            "n_nonzero_grad_steps": n_nonzero_grad_steps,
            "epoch_mean_losses": epoch_mean_losses,
            "last_checkpoint": str(ep_ckpt),
            "target_modules": target_modules,
            "seed": seed,
            "stage_seed": stage_seed,
            "init_adapter_dir": (str(init_adapter_dir)
                                 if init_adapter_dir else None),
            "complete": epoch >= epochs,
        }
        state_path.write_text(json.dumps(state, indent=2) + "\n",
                              encoding="utf-8")
        # disk guard (1218): resume only needs the newest epoch; optimizer state is useless once training is complete
        for _old in sorted(ckpt_root.glob("epoch_*")):
            if _old != ep_ckpt:
                shutil.rmtree(_old, ignore_errors=True)
        if epoch >= epochs and (ep_ckpt / "optimizer.pt").exists():
            (ep_ckpt / "optimizer.pt").unlink()
        step_fn(f"train {stage_key} epoch={epoch}/{epochs} done "
                f"mean_loss={mean_loss if mean_loss is None else round(mean_loss, 4)} "
                f"first_grad_norm={first_grad_norm} "
                f"nonzero_grad_steps={n_nonzero_grad_steps}")
    model.save_pretrained(str(adapter_dir))
    wall_s = round(time.time() - t0, 2)
    peak_mib = (round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
                if use_cuda else 0.0)
    summary = {
        "stage": stage_key,
        "model_id": model_id,
        "dtype": str(dtype),
        "n_train": len(encoded),
        "n_trainable_params": n_trainable,
        "n_total_params": n_total,
        "trainable_pct": round(100.0 * n_trainable / max(1, n_total), 3),
        "lora_r": int(rec["lora_r"]),
        "lora_alpha": int(rec["lora_alpha"]),
        "lora_dropout": float(rec["lora_dropout"]),
        "target_modules": target_modules,
        "lr": float(rec["lr"]),
        "weight_decay": float(rec["weight_decay"]),
        "warmup_ratio": float(rec["warmup_ratio"]),
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "effective_batch": micro_batch * grad_accum,
        "clip_grad_norm": clip,
        "epochs": epochs,
        "max_length": int(rec["max_length"]),
        "seed": seed,
        "stage_seed": stage_seed,
        "order_rule": "random.Random(stage_seed + epoch*17)",
        "init_adapter_dir": (str(init_adapter_dir)
                             if init_adapter_dir else None),
        "global_step": global_step,
        "first_grad_norm": first_grad_norm,
        "n_nonzero_grad_steps": n_nonzero_grad_steps,
        "epoch_mean_losses": epoch_mean_losses,
        "final_mean_loss": epoch_mean_losses[-1] if epoch_mean_losses else None,
        "gradients_flow": bool(first_grad_norm is not None
                               and first_grad_norm > 0
                               and n_nonzero_grad_steps > 0),
        "peak_vram_mib": peak_mib,
        "wall_s": wall_s,
        "adapter_dir": str(adapter_dir),
    }
    st = read_json(state_path)
    st["complete"] = True
    st["summary"] = summary
    state_path.write_text(json.dumps(st, indent=2) + "\n", encoding="utf-8")
    del model, tok
    if use_cuda:
        torch.cuda.empty_cache()
    return summary


def base_nll_per_row(cfg, rows, device, batch_size=4) -> dict:
    """Per-row answer-token NLL of the BASE model (no adapter), in eval mode."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rec = cfg["training"]["recipe"]
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dtype = (torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported())
             else (torch.float16 if use_cuda else torch.float32))
    model = AutoModelForCausalLM.from_pretrained(cfg["model"],
                                                torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model.to(device)
    lora.ensure_model_device(model, device)
    model.eval()
    encoded = [lora.encode_arena_example(tok, row, row["canonical_output"],
                                         rec["max_length"])
               for row in rows]
    pad_id = (tok.pad_token_id if tok.pad_token_id is not None
              else (tok.eos_token_id or 0))
    out = {}
    with torch.no_grad():
        for start in range(0, len(rows), batch_size):
            chunk = encoded[start:start + batch_size]
            batch = collate_sleep_batch(chunk, pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"]).logits
            shift_logits = logits[:, :-1].float()
            shift_labels = batch["labels"][:, 1:]
            mask = shift_labels != -100
            logp = torch.log_softmax(shift_logits, dim=-1)
            nll_tok = -logp.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1))
            nll_tok = nll_tok.squeeze(-1)
            per_row = (nll_tok * mask).sum(-1) / mask.sum(-1).clamp(min=1)
            for row, val in zip(rows[start:start + len(chunk)],
                                per_row.tolist()):
                out[row["id"]] = float(val)
    del model, tok
    if use_cuda:
        torch.cuda.empty_cache()
    return out


def wiring_ok(adapter_results, gradients, base_unchanged) -> bool:
    if not base_unchanged:
        return False
    if not adapter_results or not gradients:
        return False
    if not all(v.get("changed") for v in adapter_results.values()):
        return False
    if not all(v.get("ok") for v in gradients.values()):
        return False
    return True


def run_wiring_all(cfg, adapter_specs, train_summaries, device, step_fn,
                   ckpt, ckpt_path, stage_shas, model_sha_before) -> dict:
    probe_row = None

    def check_base(label):
        stage_shas[label] = base_safetensors_sha256()
        if stage_shas[label] != model_sha_before:
            raise SystemExit(f"base safetensors SHA changed after {label}")

    adapter_results = {}
    gradients = {}
    for spec in adapter_specs:
        key = spec["key"]
        unit_key = f"wiring/{key}"
        entry = ckpt["units"].get(unit_key, {})
        if entry.get("complete"):
            step_fn(f"{unit_key} resume-skip")
            res = entry.get("result", {})
            adapter_results[key] = res.get("adapter_probe", {})
            gradients[key] = res.get("gradients", {})
            check_base(f"after_wiring_{key}")
            continue
        if probe_row is None:
            probe_row = spec["probe_row"]
        adir = Path(spec["adapter_dir"])
        if not (adir / "adapter_config.json").exists() or \
                not (adir / "adapter_model.safetensors").exists():
            raise SystemExit(f"missing trained adapter for wiring: {adir}")
        step_fn(f"wiring {key} adapter ON vs OFF logits probe")
        probe = lora.logits_probe(cfg["model"], device, adir, probe_row)
        probe["adapter_config_sha256"] = sha256_file(
            adir / "adapter_config.json")
        probe["adapter_model_sha256"] = sha256_file(
            adir / "adapter_model.safetensors")
        summary = train_summaries.get(spec["train_key"], {})
        first = summary.get("first_grad_norm")
        if first is None and summary.get("summary"):
            first = summary["summary"].get("first_grad_norm")
        nonzero = summary.get("n_nonzero_grad_steps")
        if nonzero is None and summary.get("summary"):
            nonzero = summary["summary"].get("n_nonzero_grad_steps")
        grad = {
            "first_grad_norm": first,
            "n_nonzero_grad_steps": nonzero,
            "ok": bool(first is not None and first > 0
                       and nonzero is not None and nonzero > 0),
        }
        adapter_results[key] = probe
        gradients[key] = grad
        check_base(f"after_wiring_{key}")
        res = {"adapter_probe": probe, "gradients": grad,
               "adapter_sha256": probe["adapter_model_sha256"]}
        ckpt["units"][unit_key] = {"complete": True, "result": res}
        write_json(ckpt_path, ckpt)
        step_fn(f"wiring {key} done changed={probe['changed']} "
                f"max_abs_delta={probe['max_abs_delta']} "
                f"gradients_ok={grad['ok']}")
    base_unchanged = all(
        stage_shas[k] == model_sha_before for k in stage_shas)
    ok = wiring_ok(adapter_results, gradients, base_unchanged)
    return {
        "ok": ok,
        "adapters": adapter_results,
        "gradients": gradients,
        "base_safetensors_unchanged": base_unchanged,
        "deltas": {k: v.get("max_abs_delta")
                   for k, v in adapter_results.items()},
        "slots": [
            "adapter ON vs OFF logits max_abs_delta > 0 for every trained "
            "condition/stage adapter and joint",
            "gradients flow during every training stage",
            "base safetensors SHA unchanged with adapter OFF",
        ],
    }


def prompts_for_dataset(tok, rows, dataset) -> list:
    if dataset == "inv_D0_D2":
        return [calib.render_prompt(tok, calib.inverse_prompt(r))
                for r in rows]
    if dataset == "canary_compact":
        return [calib.render_prompt(tok, canary_prompt_text(r))
                for r in rows]
    if dataset == "realcode":
        if rows and rows[0].get("prompt_format") == "step4_forward":
            return [calib.render_prompt(tok, calib.forward_prompt(r))
                    for r in rows]
        return [calib.render_prompt(tok, realcanary_prompt_text(r))
                for r in rows]
    return [calib.render_prompt(tok, calib.forward_prompt(r)) for r in rows]


def grade_dataset_row(row, text, dataset) -> dict:
    if dataset == "inv_D0_D2":
        res = calib.grade_inverse(row, text)
        return {"pass": bool(res["pass"]), "parsed": res.get("parsed"),
                "failure": res["failure"]}
    if dataset == "canary_compact":
        pred = canary_eval.parse_answer(text)
        ok = canary_eval.exact_match(pred, row["canonical_output"])
        failure = "pass" if ok else ("parse_fail" if not pred
                                     else "wrong_value")
        return {"pass": ok, "parsed": pred, "failure": failure}
    if dataset == "realcode" and \
            row.get("prompt_format") == "step4_forward":
        res = grade_literal(row, text)
        return {"pass": bool(res["pass"]), "parsed": res.get("parsed"),
                "failure": res["failure"]}
    res = calib.grade_forward(row, text)
    return {"pass": bool(res["pass"]), "parsed": res.get("parsed"),
            "failure": res["failure"]}


def generate_dataset_records(model, tok, device, cfg, rows, unit, condition,
                             eval_stage, dataset) -> list:
    gen = cfg["eval"]["generation"]
    prompts = prompts_for_dataset(tok, rows, dataset)
    texts = calib.generate_texts(model, tok, device, prompts,
                                 gen["max_new_tokens"], gen["batch_size"])
    if len(texts) != len(rows):
        raise SystemExit(f"generation count mismatch: {len(texts)} != "
                         f"{len(rows)}")
    records = []
    hold_fams = set(cfg["arena_source"]["families_hold"])
    for row, text in zip(rows, texts):
        res = grade_dataset_row(row, text, dataset)
        if dataset == "eval":
            split = "hold" if row["family"] in hold_fams else "learn"
            level = row.get("level")
            family = row.get("family")
        else:
            split = "retention"
            level = row.get("level")
            family = row.get("family", dataset)
        records.append({
            "unit": unit,
            "condition": condition,
            "eval_stage": eval_stage,
            "contestant": condition,
            "id": row["id"],
            "dataset": dataset,
            "component": None if dataset == "eval" else dataset,
            "split": split,
            "level": level,
            "family": family,
            "direction": row.get("direction", "forward"),
            "pass": bool(res["pass"]),
            "parsed": res.get("parsed"),
            "failure": res["failure"],
            "expected": row["canonical_output"],
            "canonical_output": row["canonical_output"],
            "answer_text": text,
        })
    return records


def new_checkpoint(cfg, device) -> dict:
    return {
        "task": cfg["task"],
        "config_sha256": cfg["_sha256"],
        "device": device,
        "units": {},
        "stage_shas": {},
    }


def checkpoint_compatible(ckpt, cfg) -> bool:
    return ckpt.get("config_sha256") == cfg["_sha256"] and \
        ckpt.get("task") == cfg["task"]


def snapshot_keys(cfg) -> list:
    keys = [("C0", "static"), ("joint", "static")]
    for cond in TRAIN_CONDS:
        for st in STAGES:
            keys.append((cond, st))
    return keys


def expected_unit_keys(cfg) -> list:
    keys = []
    for cond in TRAIN_CONDS:
        for st in STAGES:
            keys.append(f"train/{cond}/{st}")
            keys.append(f"wiring/{cond}_{st}")
    keys.append("train/joint")
    keys.append("wiring/joint")
    for cond, st in snapshot_keys(cfg):
        for ds in EVAL_DATASETS:
            keys.append(f"eval/{cond}/{st}/{ds}")
    return keys


def load_existing_rows(rows_path: Path, ckpt: dict) -> dict:
    records_by_unit = defaultdict(list)
    if not Path(rows_path).exists():
        return records_by_unit
    units = ckpt.get("units", {})
    for rec in read_jsonl(rows_path):
        unit = rec.get("unit")
        if units.get(unit, {}).get("complete"):
            records_by_unit[unit].append(rec)
    return records_by_unit


def snapshot_metrics(records, datasets) -> dict:
    eval_learn = [r for r in records if r["dataset"] == "eval"
                  and r["split"] == "learn"]
    eval_hold = [r for r in records if r["dataset"] == "eval"
                 and r["split"] == "hold"]
    retention = [r for r in records if r["dataset"] != "eval"]
    out = {
        "D0": arena_eval.accuracy(
            [r for r in eval_learn if r["level"] == "D0"]),
        "D1": arena_eval.accuracy(
            [r for r in eval_learn if r["level"] == "D1"]),
        "D2": arena_eval.accuracy(
            [r for r in eval_learn if r["level"] == "D2"]),
        "HOLD": arena_eval.accuracy(eval_hold),
        "retention": arena_eval.accuracy(retention),
        "learn_overall": arena_eval.accuracy(eval_learn),
        "n": {
            "D0": sum(1 for r in eval_learn if r["level"] == "D0"),
            "D1": sum(1 for r in eval_learn if r["level"] == "D1"),
            "D2": sum(1 for r in eval_learn if r["level"] == "D2"),
            "HOLD": len(eval_hold),
            "retention": len(retention),
            "learn_overall": len(eval_learn),
        },
        "retention_components": {},
    }
    for ds in RETENTION_DATASETS:
        sub = [r for r in retention if r["dataset"] == ds]
        out["retention_components"][ds] = {
            "accuracy": arena_eval.accuracy(sub),
            "n": len(sub),
        }
    return out


def build_matrix(cfg, snapshots_records, datasets) -> dict:
    snapshots = {}
    rows = []
    for cond, st in snapshot_keys(cfg):
        recs = snapshots_records.get((cond, st), [])
        m = snapshot_metrics(recs, datasets)
        key = f"{cond}/{st}"
        snapshots[key] = dict(m, condition=cond, eval_stage=st)
        rows.append({
            "condition": cond,
            "stage": st,
            "D0": m["D0"],
            "D1": m["D1"],
            "D2": m["D2"],
            "HOLD": m["HOLD"],
            "retention": m["retention"],
            "learn_overall": m["learn_overall"],
        })
    conditions = {}
    for cond in ["C0", "joint"] + TRAIN_CONDS:
        keys = [k for k, v in snapshots.items() if v["condition"] == cond]
        conditions[cond] = {k: snapshots[k] for k in keys}
    return {"snapshots": snapshots, "rows": rows,
            "conditions": conditions,
            "columns": ["D0", "D1", "D2", "HOLD", "retention"]}


def family_clustered_diff_ci(rows, ref_rows, n_boot, boot_seed) -> dict:
    diffs = arena_eval.family_diff_values(rows, ref_rows)
    flat = [v for values in diffs.values() for v in values]
    point = sum(flat) / len(flat) if flat else None
    stats = arena_eval.family_bootstrap_stats(diffs, n_boot, boot_seed)
    return {"point": point, "ci95": arena_eval.ci95(stats),
            "n": len(flat), "n_families": len(diffs)}


def gate_decision(cfg, cond_name, cond_old_rows, full_old_rows,
                  cond_hold_rows, c0_hold_rows) -> dict:
    g = cfg["gate"]
    acc_cond = arena_eval.accuracy(cond_old_rows)
    acc_full = arena_eval.accuracy(full_old_rows)
    gap = (acc_cond - acc_full
           if acc_cond is not None and acc_full is not None else None)
    max_gap = float(g["max_gap_vs_full"])
    within = bool(gap is not None and gap >= -max_gap)
    hold_diff = family_clustered_diff_ci(
        cond_hold_rows, c0_hold_rows,
        int(g["bootstrap_n"]), int(g["bootstrap_seed"]) + 1)
    ci = hold_diff["ci95"]
    return {
        "condition": cond_name,
        "reference_condition": g["reference_condition"],
        "final_stage": STAGES[-1],
        "old_levels": list(g["old_levels"]),
        "old_level_accuracy_condition": acc_cond,
        "old_level_accuracy_full": acc_full,
        "old_level_gap_vs_full": gap,
        "max_gap_vs_full": max_gap,
        "old_level_within_5pp_of_full": within,
        "hold_condition_accuracy": arena_eval.accuracy(cond_hold_rows),
        "hold_c0_accuracy": arena_eval.accuracy(c0_hold_rows),
        "hold_diff_point": hold_diff["point"],
        "hold_diff_ci95": ci,
        "hold_upper_ci_ge_0": bool(ci[1] is not None and ci[1] >= 0.0),
        "bootstrap_n": int(g["bootstrap_n"]),
        "bootstrap_seed": int(g["bootstrap_seed"]),
        "rule": g["pass"],
        "pass": within,
    }


def final_vs_references(cfg, snapshots_records) -> dict:
    refs = {}
    for ref in (("C0", "static"), ("joint", "static"),
                ("full", STAGES[-1])):
        ref_recs = snapshots_records.get(ref, [])
        refs[f"{ref[0]}/{ref[1]}"] = snapshot_metrics(ref_recs, None)
    out = {}
    for cond in TRAIN_CONDS:
        st = STAGES[-1]
        recs = snapshots_records.get((cond, st), [])
        m = snapshot_metrics(recs, None)
        entry = {"snapshot": f"{cond}/{st}", "accuracy": m}
        for ref_name, ref_key in (("C0", "C0/static"),
                                  ("joint", "joint/static"),
                                  ("full", f"full/{STAGES[-1]}")):
            deltas = {}
            for k in ("D0", "D1", "D2", "HOLD", "retention",
                      "learn_overall"):
                a = m.get(k)
                b = refs[ref_key].get(k)
                deltas[k] = (a - b if a is not None and b is not None
                             else None)
            entry[f"minus_{ref_name}"] = deltas
        out[cond] = entry
    out["references"] = refs
    return out


def summarize(cfg, eval_ctx, retention_sets, realcanary_ctx, ckpt,
              train_summaries, wiring, matrix, snapshots_records, gate,
              final_vs_ref, stage_shas, ladder_before, ladder_after,
              checks_ctx, device, runtime_s) -> dict:
    learn_ids = {r["id"] for r in eval_ctx["eval_learn"]}
    hold_ids = {r["id"] for r in eval_ctx["eval_hold"]}
    all_eval_ids = learn_ids | hold_ids
    expected_eval_n = 8 if cfg.get("smoke") else 304
    counts_ok = True
    for cond, st in snapshot_keys(cfg):
        recs = snapshots_records.get((cond, st), [])
        if len([r for r in recs if r["dataset"] == "eval"]) != expected_eval_n:
            counts_ok = False
    all_units_complete = all(
        ckpt["units"].get(k, {}).get("complete")
        for k in expected_unit_keys(cfg))
    all_stage_unchanged = all(
        stage_shas[k] == stage_shas["before"] for k in stage_shas
        if k != "before")
    checks = {
        "config_valid": not checks_ctx.get("config_errors"),
        "config_hash_frozen": ckpt.get("config_sha256") == cfg["_sha256"],
        "prompt_template_frozen": cfg["prompt"]["template_sha256"] ==
        sha256_bytes(calib.FORWARD_TEMPLATE.encode()),
        "practice_counts_frozen_match":
            eval_ctx["practice_report"]["counts"] ==
            cfg["practice"]["counts_frozen"],
        "practice_hash_matches":
            eval_ctx["practice_report"]["rows_sha256"] ==
            cfg["practice"]["rows_sha256"],
        "practice_no_duplicates":
            eval_ctx["practice_report"]["duplicates"] == 0,
        "practice_disjoint_ladder":
            eval_ctx["practice_report"]["overlaps"]["ladder"] == 0,
        "practice_disjoint_calib":
            eval_ctx["practice_report"]["overlaps"]["calib"] == 0,
        "practice_disjoint_eval":
            eval_ctx["practice_report"]["overlaps"]["eval"] == 0,
        "practice_sandbox_verified": bool(
            eval_ctx["practice_report"]["sandbox"]
            and eval_ctx["practice_report"]["sandbox"]["n_failures"] == 0
            and eval_ctx["practice_report"]["sandbox"]["ok"] ==
            eval_ctx["practice_report"]["total"]),
        "stage_practice_counts_match": {
            st: len(eval_ctx["stage_sets"][st]) for st in STAGES
        } == cfg["stages_practice_counts"],
        "eval_instance_count_304": len(eval_ctx["eval_rows"]) == 304,
        "eval_learn_240_hold_64": (
            len(eval_ctx["eval_learn"]) == 240
            and len(eval_ctx["eval_hold"]) == 64),
        "eval_ids_match_r1": eval_ctx["arena_ctx"]["eval_ids_match_r1"],
        "eval_ids_match_r2": eval_ctx["arena_ctx"]["eval_ids_match_r2"],
        "retention_hashes_ok": not checks_ctx.get("retention_problems"),
        "realcanary_labels_verified": bool(
            checks_ctx.get("realcanary_verify", {}).get("n_failures") == 0),
        "wiring_all_adapters_ok": bool(wiring.get("ok")),
        "base_safetensors_unchanged": bool(all_stage_unchanged),
        "ladder_hashes_unchanged": ladder_before == ladder_after,
        "all_units_complete": all_units_complete,
        "all_eval_rows_present": counts_ok,
        "all_snapshots_304_eval_plus_retention": counts_ok,
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    return {
        "task": cfg["task"],
        "arena_version": cfg["arena_version"],
        "part": cfg["part"],
        "model": cfg["model"],
        "device": device,
        "greedy": cfg["greedy"],
        "config": {"path": Path(cfg["_path"]).name,
                   "sha256": cfg["_sha256"]},
        "protocol": {
            "stages": STAGES,
            "conditions": CONDITIONS,
            "train_conditions": TRAIN_CONDS,
            "replay_conditions": cfg["replay_conditions"],
            "epochs_per_stage": cfg["training"]["recipe"]["epochs"],
            "recipe": cfg["training"]["recipe"],
            "order": cfg["order"],
            "practice": {
                "total": eval_ctx["practice_report"]["total"],
                "rows_sha256":
                    eval_ctx["practice_report"]["rows_sha256"],
                "counts": eval_ctx["practice_report"]["counts"],
                "stage_counts": {
                    st: len(eval_ctx["stage_sets"][st])
                    for st in STAGES},
                "sandbox": eval_ctx["practice_report"]["sandbox"],
            },
            "eval_sets": {
                "eval_total": len(eval_ctx["eval_rows"]),
                "eval_learn_240_hold_64": [
                    len(eval_ctx["eval_learn"]),
                    len(eval_ctx["eval_hold"])],
                "retention_counts": {
                    ds: len(retention_sets[ds]["rows"])
                    for ds in RETENTION_DATASETS},
            },
            "realcanary": {
                "source": realcanary_ctx["source"],
                "path": realcanary_ctx["path"],
                "sha256": realcanary_ctx["sha256"],
                "n": realcanary_ctx["n"],
                "step4_present": realcanary_ctx["step4_present"],
                "step4_missing_at_build":
                    cfg["realcanary"].get("step4_missing_at_build"),
                "verify": checks_ctx.get("realcanary_verify"),
            },
            "canary_world_deviation":
                cfg["retention"].get("canary_world_2520_deviation"),
            "step4_note": cfg["retention"].get("step4_note"),
        },
        "training": {
            "summaries": train_summaries,
            "adapters": {k: v for k, v in cfg["conditions"].items()
                         if k == "joint"},
            "joint_source": ckpt["units"].get("train/joint", {}).get("source"),
            "full_replay_source": ckpt["units"].get(
                "train/full/D2", {}).get("source"),
        },
        "wiring_tests": wiring,
        "forgetting_matrix": matrix,
        "retention_sets": {
            ds: {"count": len(retention_sets[ds]["rows"]),
                 "prompt": retention_sets[ds]["prompt"],
                 "grader": retention_sets[ds]["grader"]}
            for ds in RETENTION_DATASETS},
        "final_vs_reference": final_vs_ref,
        "gate": gate,
        "gate_pass": bool(gate.get("pass")),
        "checks": checks,
        "safety": {
            "config_sha256": cfg["_sha256"],
            "base_safetensors_sha256_before":
                stage_shas.get("before"),
            "base_safetensors_sha256_by_stage": stage_shas,
            "ladder_hashes_before": ladder_before,
            "ladder_hashes_after": ladder_after,
        },
        "runtime_seconds": round(runtime_s, 1),
        "status": status,
    }


def _pct(value) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def _pp(value) -> str:
    return "n/a" if value is None else f"{100.0 * value:+.1f}pp"


def write_docs(cfg, summary) -> None:
    lines = [
        "# Arena v2 Step 7: Bounded Replay Buffer",
        "",
        f"- Config: `{summary['config']['path']}` sha256 "
        f"`{summary['config']['sha256']}`",
        f"- Model: `{summary['model']}` on `{summary['device']}`",
        f"- Status: **{summary['status']}**",
        f"- Gate ({GATE_COND} vs full replay): "
        f"**{'PASS' if summary['gate_pass'] else 'FAIL'}**",
        f"- Seeds: {summary.get('seeds_note', '1 seed (42)')}",
        "",
        "## Protocol",
        "",
        "- Derived from Step 5 (unchanged): stages D0 -> D1 -> D2 using Part A "
        "LEARN practice rows per level "
        f"({summary['protocol']['practice']['stage_counts']}); recipe "
        "peft r16 alpha32 dropout0.05, lr 1.5e-4, "
        f"{summary['protocol']['epochs_per_stage']} epochs/stage, effective "
        "batch 8, seed 42.",
        "- Replay conditions (buffer = fraction of all earlier practice rows; "
        "stage 1 buffer from D0, stage 2 buffer from D0+D1): "
        + ", ".join(
            f"`{name}` policy={spec['policy']} frac={spec['frac']}"
            for name, spec in cfg["replay_conditions"].items())
        + ".",
        "- `full` (100%) reuses the Step 5 replay numbers from "
        "`runs/b2fix_arena_step5_rows.jsonl` (no retraining).",
        f"- Training order (every replay condition): "
        f"`{cfg['order']['replay_seed_rule']}`.",
        "- Evals after each stage: 240 LEARN eval rows (D0/D1/D2), 64 HOLD "
        "eval rows, and Step 4 retention set.",
        f"- Retention sets: {summary['retention_sets']}",
        "",
        "## Wiring tests",
        "",
        f"- Overall: **{'PASS' if summary['wiring_tests'].get('ok') else 'FAIL'}**",
    ]
    wt = summary["wiring_tests"]
    for key, item in wt.get("adapters", {}).items():
        lines.append(f"- `{key}`: changed={item.get('changed')} "
                     f"max_abs_delta={item.get('max_abs_delta')} "
                     f"probe={item.get('probe_id')}")
    for key, item in wt.get("gradients", {}).items():
        lines.append(f"- `{key}` gradients: ok={item.get('ok')} "
                     f"first_grad_norm={item.get('first_grad_norm')} "
                     f"n_nonzero={item.get('n_nonzero_grad_steps')}")
    lines.append("- Base safetensors SHA unchanged: "
                 f"{summary['checks']['base_safetensors_unchanged']}")
    lines += [
        "",
        "## Forgetting matrix",
        "",
        "| condition | stage | D0 | D1 | D2 | HOLD | retention |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary["forgetting_matrix"]["rows"]:
        lines.append(
            f"| {row['condition']} | {row['stage']} | {_pct(row['D0'])} | "
            f"{_pct(row['D1'])} | {_pct(row['D2'])} | "
            f"{_pct(row['HOLD'])} | {_pct(row['retention'])} |")
    lines += [
        "",
        "## Retention components (final stage)",
        "",
        "| condition | snapshot | D3/D4 fwd | inverse D0-D2 | realcode | canary_compact |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for key, snap in summary["forgetting_matrix"]["snapshots"].items():
        if key.endswith("/static") or key.endswith(f"/{STAGES[-1]}"):
            comps = snap["retention_components"]
            lines.append(
                f"| {snap['condition']} | {key} | "
                f"{_pct(comps['D3_D4_fwd']['accuracy'])} | "
                f"{_pct(comps['inv_D0_D2']['accuracy'])} | "
                f"{_pct(comps['realcode']['accuracy'])} | "
                f"{_pct(comps['canary_compact']['accuracy'])} |")
    lines += ["", "## Final accuracy vs C0 / joint / full replay", ""]
    for cond in TRAIN_CONDS:
        entry = summary["final_vs_reference"][cond]
        acc = entry["accuracy"]
        lines.append(
            f"- `{cond}` ({entry['snapshot']}): learn "
            f"{_pct(acc['learn_overall'])}, D0 {_pct(acc['D0'])}, "
            f"D1 {_pct(acc['D1'])}, D2 {_pct(acc['D2'])}, "
            f"HOLD {_pct(acc['HOLD'])}, retention "
            f"{_pct(acc['retention'])}; vs C0 learn "
            f"{_pp(entry['minus_C0']['learn_overall'])}; vs joint learn "
            f"{_pp(entry['minus_joint']['learn_overall'])}; vs full learn "
            f"{_pp(entry['minus_full']['learn_overall'])}.")
    gate = summary["gate"]
    lines += [
        "",
        "## Gate",
        "",
        f"- Condition: `{gate['condition']}` vs reference "
        f"`{gate['reference_condition']}`, final stage `{gate['final_stage']}`",
        f"- Old-level ({'+'.join(gate['old_levels'])}) accuracy: condition "
        f"{_pct(gate['old_level_accuracy_condition'])} vs full replay "
        f"{_pct(gate['old_level_accuracy_full'])}; gap "
        f"{_pp(gate['old_level_gap_vs_full'])} "
        f"(within 5pp: {gate['old_level_within_5pp_of_full']})",
        f"- HOLD condition {_pct(gate['hold_condition_accuracy'])} vs C0 "
        f"{_pct(gate['hold_c0_accuracy'])}; diff point "
        f"{_pp(gate['hold_diff_point'])}; CI95 {gate['hold_diff_ci95']} "
        f"(descriptive)",
        f"- Gate pass: **{gate['pass']}**",
    ]
    desc = summary.get("gate_descriptive", {})
    if desc:
        lines += ["", "## Gate descriptive (other 10% policies)", "",
                  "| condition | old-level acc | gap vs full | within 5pp |",
                  "|---|---:|---:|---|"]
        for name, d in desc.items():
            lines.append(
                f"| {name} | {_pct(d['old_level_accuracy_condition'])} | "
                f"{_pp(d['old_level_gap_vs_full'])} | "
                f"{d['old_level_within_5pp_of_full']} |")
    lines += [
        "",
        "## Checks",
        "",
    ]
    for name, passed in summary["checks"].items():
        lines.append(f"- `{name}`: {passed}")
    lines += [
        "",
        f"Outputs: `runs/{ROWS_NAME}`, `runs/{SUMMARY_NAME}`, "
        f"`runs/{CKPT_NAME}`, `docs/{DOCS_NAME}`.",
    ]
    DOCS.mkdir(exist_ok=True)
    (DOCS / DOCS_NAME).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _snapshot_outputs(cfg) -> dict:
    out = {}
    cfg_name = Path(cfg["_path"]).name
    patterns = [
        (RUNS, "b2fix_arena_step7*"),
        (DOCS, DOCS_NAME),
        (ROOT, cfg_name),
        (ROOT, "b2fix_arena_step7_config.json"),
        (ROOT, "b2fix_arena_step7.py"),
        (ROOT / "adapters", "b2fix_arena_step7*"),
    ]
    seen = set()
    for folder, pattern in patterns:
        key = (str(folder), pattern)
        if key in seen:
            continue
        seen.add(key)
        if pattern in (DOCS_NAME, cfg_name,
                       "b2fix_arena_step7_config.json"):
            paths = [folder / pattern] if (folder / pattern).exists() else []
        else:
            paths = sorted(folder.glob(pattern)) if folder.exists() else []
        for path in paths:
            if not path.exists():
                continue
            if path.is_dir():
                out[str(path)] = ("dir", sorted(
                    str(p.relative_to(path))
                    for p in path.rglob("*"))[:200])
                continue
            stat = path.stat()
            out[str(path)] = (stat.st_mtime_ns, stat.st_size,
                              sha256_file(path))
    return out


def _synth_rows(family, n, rate, level="D0", direction="forward"):
    k = round(rate * n)
    return [{"id": f"{family}-{i}", "family": family, "level": level,
             "direction": direction, "dataset": "eval", "split": "learn",
             "pass": i < k} for i in range(n)]


def dry_run(cfg) -> bool:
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

    shared = {}

    @check("config_valid_frozen_and_hashes")
    def _():
        assert not validate_config(
            {k: v for k, v in cfg.items() if not k.startswith("_")})
        assert cfg["_sha256"] == sha256_file(Path(cfg["_path"]))
        assert cfg["status"] == "frozen"
        problems = verify_frozen_hashes(cfg)
        assert not problems, problems
        bad = copy.deepcopy({k: v for k, v in cfg.items()
                             if not k.startswith("_")})
        bad["status"] = "draft"
        assert validate_config(bad)
        bad2 = copy.deepcopy({k: v for k, v in cfg.items()
                              if not k.startswith("_")})
        bad2["gate"]["max_gap_vs_full"] = 0.1
        assert validate_config(bad2)
        bad3 = copy.deepcopy({k: v for k, v in cfg.items()
                              if not k.startswith("_")})
        bad3["training"]["recipe"]["epochs"] = 0
        assert validate_config(bad3)

    @check("practice_generation_and_stage_splits")
    def _():
        frozen = read_jsonl(LADDER_ROWS)
        ctx = build_eval_context(cfg, frozen)
        rep = ctx["practice_report"]
        assert not rep["problems"], rep["problems"]
        assert rep["counts"] == cfg["practice"]["counts_frozen"]
        assert rep["total"] == cfg["practice"]["total_rows"]
        assert rep["rows_sha256"] == cfg["practice"]["rows_sha256"]
        assert rep["duplicates"] == 0
        assert all(v == 0 for v in rep["overlaps"].values())
        assert {st: len(ctx["stage_sets"][st]) for st in STAGES} == \
            cfg["stages_practice_counts"]
        again, again_counts = lora.generate_practice_rows(
            cfg, set(ctx["arena_ctx"]["used"]))
        assert again_counts == rep["counts"]
        assert [r["id"] for r in again] == [r["id"] for r in rep["rows"]]
        sample = lora.sandbox_verify_practice(rep["rows"][:3])
        assert sample["n_failures"] == 0, sample
        shared.update({"frozen": frozen, "ctx": ctx})

    @check("retention_sets_counts_hashes_and_realcanary_schema")
    def _():
        ctx = shared["ctx"]
        rc = resolve_realcanary(cfg)
        sets = build_retention_sets(cfg, shared["frozen"], rc)
        problems = check_retention_hashes(cfg, sets, rc)
        assert not problems, problems
        assert len(sets["D3_D4_fwd"]["rows"]) == 78
        assert len(sets["inv_D0_D2"]["rows"]) == 172
        assert len(sets["canary_compact"]["rows"]) == 64
        assert len(sets["realcode"]["rows"]) == \
            cfg["realcanary"]["step4_count"]
        assert rc["source"] == "step4" and rc["step4_present"]
        ver = verify_realcanary_labels(sets["realcode"]["rows"], limit=3)
        assert ver["n_failures"] == 0, ver
        canary_sel = select_canary_compact(cfg)
        assert canary_sel == select_canary_compact(cfg)
        assert canary_compact_sha(cfg) == \
            cfg["retention"]["sets"]["canary_compact"]["rows_sha256"]
        shared.update({"rc": rc, "sets": sets})

    @check("buffer_policies_and_order_determinism")
    def _():
        ctx = shared["ctx"]
        s0 = ctx["stage_sets"]["D0"]
        s1 = ctx["stage_sets"]["D1"]
        s2 = ctx["stage_sets"]["D2"]
        nll = {r["id"]: float(i) for i, r in enumerate(s0 + s1)}
        p_f0 = stage_plan(cfg, "full", "D0", 0, ctx["stage_sets"])
        assert [r["id"] for r in p_f0["rows"]] == [r["id"] for r in s0]
        assert p_f0["stage_seed"] == 42
        p_f1 = stage_plan(cfg, "full", "D1", 1, ctx["stage_sets"])
        assert p_f1["n_rows"] == len(s1) + len(s0)
        assert p_f1["stage_seed"] == 43
        for cond, spec in cfg["replay_conditions"].items():
            p1 = stage_plan(cfg, cond, "D1", 1, ctx["stage_sets"], nll)
            assert p1["n_current"] == len(s1)
            exp = buffer_size(spec["frac"], len(s0))
            assert p1["n_replay"] == exp, (cond, p1["n_replay"], exp)
            assert len({r["id"] for r in p1["rows"]}) == p1["n_rows"]
            assert {r["id"] for r in p1["rows"][:len(s1)]} == \
                {r["id"] for r in s1}
            p1b = stage_plan(cfg, cond, "D1", 1, ctx["stage_sets"], nll)
            assert p1["rows_sha256"] == p1b["rows_sha256"]
            assert p1["buffer_ids_sha256"] == p1b["buffer_ids_sha256"]
            p2 = stage_plan(cfg, cond, "D2", 2, ctx["stage_sets"], nll)
            exp2 = buffer_size(spec["frac"], len(s0) + len(s1))
            assert p2["n_replay"] == exp2, (cond, p2["n_replay"], exp2)
        p_s = stage_plan(cfg, "surprise_10", "D1", 1, ctx["stage_sets"], nll)
        top = sorted(nll[i] for i in [r["id"] for r in s0])
        k = p_s["n_replay"]
        thr = top[-k] if k else None
        assert all(nll[r["id"]] >= thr for r in p_s["rows"][len(s1):])
        p_u = stage_plan(cfg, "uniform_10", "D2", 2, ctx["stage_sets"], nll)
        fams = {r["family"] for r in s0 + s1}
        per = Counter(r["family"] for r in p_u["rows"][len(s2):])
        assert set(per) <= fams
        assert max(per.values()) - min(per.values()) <= 1
        o1 = epoch_order(10, 42, 1)
        o2 = epoch_order(10, 42, 1)
        assert o1 == o2 and sorted(o1) == list(range(10))
        assert epoch_order(10, 43, 1) != o1

    @check("wiring_and_abort_logic")
    def _():
        good_a = {"random_10_D0": {"changed": True, "max_abs_delta": 0.5}}
        good_g = {"random_10_D0": {"ok": True}}
        assert wiring_ok(good_a, good_g, True)
        assert not wiring_ok({"x": {"changed": False}}, {"x": {"ok": True}}, True)
        assert not wiring_ok(good_a, {"x": {"ok": False}}, True)
        assert not wiring_ok(good_a, good_g, False)
        assert not wiring_ok({}, {}, True)
        assert not wiring_ok(good_a, {}, True)

    @check("gate_decision_synthetic_cases")
    def _():
        full = [r for i in range(4)
                for r in _synth_rows(f"F{i}", 20, 0.9, level="D0")]
        full += [r for i in range(4)
                 for r in _synth_rows(f"F{i}", 20, 0.85, level="D1")]
        full = [dict(r, id="j-" + r["id"]) for r in full]
        c0_hold = []
        for i in range(4):
            c0_hold.extend(_synth_rows(f"H{i}", 16, 0.5, level="D0",
                                       direction="forward"))
        for r in c0_hold:
            r["split"] = "hold"
            r["id"] = "c0-" + r["id"]
        cond_hold = [{**r, "pass": (i % 2 == 0)}
                     for i, r in enumerate(c0_hold)]
        cond_ok = [{**r, "id": "ok-" + r["id"], "pass": True} for r in full]
        res_ok = gate_decision(cfg, "random_10", cond_ok, full, cond_hold,
                               c0_hold)
        assert res_ok["old_level_within_5pp_of_full"], res_ok
        assert res_ok["pass"], res_ok
        cond_bad = [{**r, "pass": (i % 5 == 0)}
                    for i, r in enumerate(full)]
        res_bad = gate_decision(cfg, "random_10", cond_bad, full, cond_hold,
                                c0_hold)
        assert not res_bad["old_level_within_5pp_of_full"]
        assert not res_bad["pass"]
        cond_mid = [{**r, "pass": (i % 3 == 0)} for i, r in enumerate(full)]
        res_mid = gate_decision(cfg, "random_10", cond_mid, full, cond_hold,
                                c0_hold)
        assert res_mid["old_level_gap_vs_full"] is not None

    @check("snapshot_metrics_and_matrix_shape")
    def _():
        recs = []
        for ds in EVAL_DATASETS:
            rows = (shared["ctx"]["eval_rows"] if ds == "eval" else
                    shared["sets"][ds]["rows"])
            hold_fams = set(cfg["arena_source"]["families_hold"])
            for i, row in enumerate(rows):
                split = ("hold" if row["family"] in hold_fams else "learn") \
                    if ds == "eval" else "retention"
                recs.append({
                    "id": row["id"], "dataset": ds, "split": split,
                    "level": row.get("level"), "family": row.get("family"),
                    "pass": i % 2 == 0,
                })
        m = snapshot_metrics(recs, shared["sets"])
        assert set(m["retention_components"]) == set(RETENTION_DATASETS)
        assert m["n"]["D0"] == 64 and m["n"]["D1"] == 96
        assert m["n"]["D2"] == 80 and m["n"]["HOLD"] == 64
        assert m["n"]["retention"] == sum(
            len(shared["sets"][ds]["rows"]) for ds in RETENTION_DATASETS)
        assert 0.0 <= m["retention"] <= 1.0
        snaps = {}
        for cond, st in snapshot_keys(cfg):
            snaps[(cond, st)] = recs
        mat = build_matrix(cfg, snaps, shared["sets"])
        assert mat["columns"] == ["D0", "D1", "D2", "HOLD", "retention"]
        assert len(mat["rows"]) == 2 + len(STAGES) * len(TRAIN_CONDS)
        assert set(mat["conditions"]) == {"C0", "joint"} | set(TRAIN_CONDS)
        assert len(mat["conditions"]["random_10"]) == 3

    @check("checkpoint_units_and_resume_rejection")
    def _():
        ckpt = new_checkpoint(cfg, "cpu")
        assert checkpoint_compatible(ckpt, cfg)
        assert not checkpoint_compatible(
            {**ckpt, "config_sha256": "0" * 64}, cfg)
        assert not checkpoint_compatible({**ckpt, "task": "other"}, cfg)
        keys = expected_unit_keys(cfg)
        assert len(keys) == len(set(keys))
        assert "train/random_10/D0" in keys
        assert "train/random_10/D2" in keys
        assert "train/joint" in keys
        assert "wiring/surprise_10_D1" in keys
        assert "eval/uniform_10/D2/canary_compact" in keys
        assert all(k.startswith(("train/", "wiring/", "eval/")) for k in keys)
        for k in keys[:6]:
            ckpt["units"][k] = {"complete": True}
        ckpt["units"][keys[6]] = {"complete": False}
        recs = load_existing_rows(ROOT / "nonexistent_step7_rows.jsonl",
                                  ckpt)
        assert recs == {}

    @check("outputs_and_recipe_frozen")
    def _():
        rec = cfg["training"]["recipe"]
        for key, val in lora.EXPECTED_RECIPE.items():
            if key == "epochs":
                continue
            assert rec[key] == val, key
        assert rec["seed"] == 42
        assert isinstance(rec["epochs"], int) and rec["epochs"] >= 1
        assert rec["epochs"] == 6
        assert cfg["conditions"]["joint"]["adapter_dir"] == \
            "adapters/b2fix_arena_c3"
        assert cfg["outputs"]["summary"] == f"runs/{SUMMARY_NAME}"
        assert cfg["realcanary"]["prompt_template_sha256"] == \
            sha256_bytes(REALCANARY_TEMPLATE.encode())
        assert cfg["gate"]["bootstrap_n"] == 2000
        assert cfg["gate"]["bootstrap_seed"] == 12345

    @check("anchors_replacement_sizes_hashes_and_negative")
    def _():
        ctx = shared["ctx"]
        acfg = cfg["replay"]["anchors"]
        apath = ROOT / acfg["file"]
        assert sha256_file(apath) == acfg["sha256"]
        arows = load_anchor_rows(apath)
        assert Counter(r["anchor_stage"] for r in arows) == {"D1": 8, "D2": 20}
        assert len({r["id"] for r in arows}) == len(arows)
        s = ctx["stage_sets"]
        for st, idx, n_exp, n_anc in (("D1", 1, 80, 8), ("D2", 2, 200, 20)):
            p = stage_plan(cfg, "random_10", st, idx, s)
            assert p["n_replay"] == n_exp, (st, p["n_replay"])
            assert p["n_current"] == len(s[st])
            buf_ids = {r["id"] for r in p["rows"][p["n_current"]:]}
            anc_ids = {r["id"] for r in arows if r["anchor_stage"] == st}
            assert len(anc_ids) == n_anc and anc_ids <= buf_ids
            assert len(buf_ids) == n_exp
            rand_ids = buf_ids - anc_ids
            assert len(rand_ids) == n_exp - n_anc
            earlier_ids = {r["id"] for k in STAGES[:idx] for r in s[k]}
            assert rand_ids <= earlier_ids and anc_ids.isdisjoint(earlier_ids)
            all_ids = [r["id"] for r in p["rows"]]
            assert len(all_ids) == len(set(all_ids))
            pb = stage_plan(cfg, "random_10", st, idx, s)
            assert p["rows_sha256"] == pb["rows_sha256"]
            assert p["buffer_ids_sha256"] == pb["buffer_ids_sha256"]
        for i, r in enumerate(arows):
            n = normalize_realcanary_row(r, i)
            assert n["id"] == r["id"]
            assert n["canonical_output"] == r["canonical_output"]
            assert n["input_expr"] == str(r["input_expr"]).strip()
            assert grade_literal(r, "OUT: " + r["canonical_output"])["pass"] is True
            assert calib._render(calib.FORWARD_TEMPLATE, {
                "CODE": r["code"], "INPUT": r["input_expr"]}) == r["prompt"]
        bad = copy.deepcopy({k: v for k, v in cfg.items()
                             if not k.startswith("_")})
        bad["replay"]["anchors"]["sha256"] = "0" * 64
        errs = validate_config(bad)
        assert any("anchor" in e for e in errs), errs
        bad2 = copy.deepcopy({k: v for k, v in cfg.items()
                              if not k.startswith("_")})
        bad2["replay"]["anchors"]["file"] = "missing_anchors.jsonl"
        assert any("anchor" in e for e in validate_config(bad2))

    for name, ok, detail in results:
        line = f"DRYRUN {'PASS' if ok else 'FAIL'} {name}"
        if detail:
            line += f" :: {detail}"
        print(line, flush=True)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"DRYRUN SUMMARY {passed}/{len(results)} "
          f"{'PASS' if passed == len(results) else 'FAIL'}", flush=True)
    return passed == len(results)


def check_instances(cfg) -> int:
    problems = verify_frozen_hashes(cfg)
    if not LADDER_ROWS.exists():
        print("CHECK-INSTANCES FAIL missing frozen ladder rows", flush=True)
        return 1
    frozen = read_jsonl(LADDER_ROWS)
    try:
        ctx = build_eval_context(cfg, frozen)
    except SystemExit as exc:
        problems.append(str(exc))
        print(f"CHECK-INSTANCES FAIL {exc}", flush=True)
        return 1
    rep = lora.build_practice_report(
        cfg, frozen, ctx["arena_ctx"], sandbox=True)
    print(f"CHECK-INSTANCES ladder_rows={len(frozen)} "
          f"calib_keys={len(ctx['arena_ctx']['calib_keys'])} "
          f"reserved_keys={len(ctx['arena_ctx']['used'])}", flush=True)
    for fam, count in rep["counts"].items():
        mark = " (shortfall)" if fam in rep["shortfall"] else ""
        print(f"CHECK-INSTANCES practice {fam}={count}{mark}", flush=True)
    print(f"CHECK-INSTANCES practice total={rep['total']} "
          f"sha256={rep['rows_sha256']} "
          f"matches_config_sha="
          f"{rep['rows_sha256'] == cfg['practice']['rows_sha256']}", flush=True)
    for st in STAGES:
        print(f"CHECK-INSTANCES stage {st} rows={len(ctx['stage_sets'][st])}",
              flush=True)
    print(f"CHECK-INSTANCES practice overlaps={rep['overlaps']} "
          f"calib_by_source={rep['calib_overlap_by_source']} "
          f"duplicates={rep['duplicates']}", flush=True)
    if rep["sandbox"]:
        print(f"CHECK-INSTANCES practice sandbox "
              f"ok={rep['sandbox']['ok']}/{rep['sandbox']['n']} "
              f"failures={rep['sandbox']['n_failures']}", flush=True)
    split_ctx = ctx["split_ctx"]
    print(f"CHECK-INSTANCES eval n={len(ctx['eval_rows'])} "
          f"learn={len(ctx['eval_learn'])} "
          f"hold={len(ctx['eval_hold'])} "
          f"ids_match_r1={ctx['arena_ctx']['eval_ids_match_r1']} "
          f"ids_match_r2={ctx['arena_ctx']['eval_ids_match_r2']}",
          flush=True)
    rc = resolve_realcanary(cfg)
    sets = build_retention_sets(cfg, frozen, rc)
    ret_problems = check_retention_hashes(cfg, sets, rc)
    problems.extend(ret_problems)
    ver = verify_realcanary_labels(sets["realcode"]["rows"])
    print(f"CHECK-INSTANCES realcanary source={rc['source']} "
          f"n={rc['n']} sha256={rc['sha256']} "
          f"verified={ver['ok']}/{ver['n']} "
          f"failures={ver['n_failures']}", flush=True)
    if ver["n_failures"]:
        problems.append("realcanary label verification failed")
    for ds in RETENTION_DATASETS:
        rows = sets[ds]["rows"]
        print(f"CHECK-INSTANCES retention {ds} n={len(rows)}", flush=True)
    if len(sets["D3_D4_fwd"]["rows"]) != 78:
        problems.append("D3/D4 forward count != 78")
    if len(sets["inv_D0_D2"]["rows"]) != 172:
        problems.append("inverse D0-D2 count != 172")
    if len(sets["canary_compact"]["rows"]) != 64:
        problems.append("canary compact count != 64")
    if canary_compact_sha(cfg) != \
            cfg["retention"]["sets"]["canary_compact"]["rows_sha256"]:
        problems.append("canary compact selection hash mismatch")
    problems.extend(rep["problems"])
    if not ctx["arena_ctx"]["eval_ids_match_r1"]:
        problems.append("eval ids differ from r1 rows ids")
    if not ctx["arena_ctx"]["eval_ids_match_r2"]:
        problems.append("eval ids differ from r2 rows ids")
    if len(ctx["eval_rows"]) != 304:
        problems.append("eval instance count != 304")
    if len(split_ctx["learn_rows"]) != 240 or \
            len(split_ctx["hold_rows"]) != 64:
        problems.append("eval learn/hold split != 240/64")
    if {st: len(ctx["stage_sets"][st]) for st in STAGES} != \
            cfg["stages_practice_counts"]:
        problems.append("stage practice counts mismatch")
    if problems:
        print("CHECK-INSTANCES FAIL " + "; ".join(problems), flush=True)
        return 1
    print("CHECK-INSTANCES PASS", flush=True)
    return 0


def wilson_ci(k, n, z=1.959963984540054):
    if not n:
        return [None, None]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def state_file_path() -> Path:
    return ROOT.parents[1] / "tasks" / "n360_STATE.md"


def gate_answer_line(cfg, get_recs) -> str | None:
    if cfg.get("smoke"):
        return None
    old_levels = set(cfg["gate"]["old_levels"])

    def sel_old(recs):
        return [r for r in recs if r["dataset"] == "eval"
                and r["split"] == "learn" and r["level"] in old_levels]

    def sel_hold(recs):
        return [r for r in recs if r["dataset"] == "eval"
                and r["split"] == "hold"]

    cond_recs = get_recs(GATE_COND, STAGES[-1])
    full_recs = get_recs("full", STAGES[-1])
    c0_recs = get_recs("C0", "static")
    if not (cond_recs and full_recs and c0_recs):
        return None
    res = gate_decision(cfg, GATE_COND, sel_old(cond_recs),
                        sel_old(full_recs), sel_hold(cond_recs),
                        sel_hold(c0_recs))
    k_c = sum(1 for r in sel_old(cond_recs) if r["pass"])
    n_c = len(sel_old(cond_recs))
    k_f = sum(1 for r in sel_old(full_recs) if r["pass"])
    n_f = len(sel_old(full_recs))
    w_c = wilson_ci(k_c, n_c)
    w_f = wilson_ci(k_f, n_f)
    within = res["old_level_within_5pp_of_full"]
    return (
        f"- s7w GATE-ANSWER {time.strftime('%H:%M')} seed42: {GATE_COND} vs "
        f"full replay, old-level (D0+D1) accuracy {100.0 * k_c / max(1, n_c):.1f}% "
        f"({k_c}/{n_c}) vs {100.0 * k_f / max(1, n_f):.1f}% ({k_f}/{n_f}); "
        f"gap {100.0 * (res['old_level_gap_vs_full'] or 0.0):+.1f}pp -> "
        f"within 5pp = {'PASS' if within else 'FAIL'} | HOLD {GATE_COND} "
        f"{100.0 * sum(1 for r in sel_hold(cond_recs) if r['pass']) / max(1, len(sel_hold(cond_recs))):.1f}% "
        f"vs C0 "
        f"{100.0 * sum(1 for r in sel_hold(c0_recs) if r['pass']) / max(1, len(sel_hold(c0_recs))):.1f}%, "
        f"diff CI95 {[None if v is None else round(100 * v, 1) for v in res['hold_diff_ci95']]} "
        f"(descriptive) | Wilson95 {GATE_COND} "
        f"[{100 * w_c[0]:.1f},{100 * w_c[1]:.1f}] full "
        f"[{100 * w_f[0]:.1f},{100 * w_f[1]:.1f}]")


def append_state_once(text: str, marker: str) -> bool:
    path = state_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    old = path.read_text(encoding="utf-8") if path.exists() else ""
    if marker in old:
        return False
    with path.open("a", encoding="utf-8") as fh:
        if old and not old.endswith("\n"):
            fh.write("\n")
        fh.write(text + "\n")
    return True


def adapter_dirs_map(cfg) -> dict:
    out = {}
    for cond, spec in cfg["replay_conditions"].items():
        dirs = spec["adapter_dirs"]
        out[cond] = {st: ROOT / dirs[st] for st in STAGES}
    return out


def joint_grad_summary(cfg, adir: Path) -> dict:
    st_path = adir / "checkpoints" / "train_state.json"
    st = read_json(st_path)
    summary = st.get("summary", {})
    first = summary.get("first_grad_norm", st.get("first_grad_norm"))
    nonzero = summary.get("n_nonzero_grad_steps",
                          st.get("n_nonzero_grad_steps"))
    return {
        "first_grad_norm": first,
        "n_nonzero_grad_steps": nonzero,
        "epoch_mean_losses": summary.get("epoch_mean_losses",
                                          st.get("epoch_mean_losses")),
        "final_mean_loss": summary.get("final_mean_loss"),
        "source": "partA_c3_train_state",
        "gradients_flow": bool(first is not None and first > 0
                               and nonzero is not None and nonzero > 0),
    }


def run(args, cfg) -> int:
    global ROWS_NAME, SUMMARY_NAME, CKPT_NAME, DOCS_NAME
    t0 = time.time()
    RUNS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    device = args.device or cfg["device_default"]
    config_errors = verify_frozen_hashes(cfg)
    if config_errors:
        raise SystemExit("frozen config/hash check failed: "
                         + "; ".join(config_errors))
    step(f"config sha256={cfg['_sha256']} model={cfg['model']} "
         f"device={device}")
    if args.seed != 42:
        cfg = apply_seed(cfg, args.seed)
        ROWS_NAME = seeded_name(ROWS_NAME, args.seed)
        SUMMARY_NAME = seeded_name(SUMMARY_NAME, args.seed)
        CKPT_NAME = seeded_name(CKPT_NAME, args.seed)
        DOCS_NAME = Path(seeded_name(DOCS_NAME, args.seed)).name
        cfg_stem = Path(CONFIG_NAME).stem
        if cfg.get("smoke"):
            cfg_stem += "_smoke"
        seed_cfg = ROOT / seeded_name(f"{cfg_stem}.json", args.seed)
        write_json(seed_cfg, {k: v for k, v in cfg.items()
                              if not k.startswith("_")})
        cfg["_path"] = str(seed_cfg)
        cfg["_sha256"] = sha256_file(seed_cfg)
        step(f"seed {args.seed}: config={seed_cfg.name} "
             f"rows={ROWS_NAME} summary={SUMMARY_NAME}")
    model_sha_before = base_safetensors_sha256()
    stage_shas = {"before": model_sha_before}

    def check_base_sha(label):
        stage_shas[label] = base_safetensors_sha256()
        if stage_shas[label] != model_sha_before:
            raise SystemExit(f"base safetensors SHA changed after {label}")

    ladder_before = {
        "ladder_rows": sha256_file(LADDER_ROWS),
        "ladder_hashes": sha256_file(LADDER_HASHES),
    }
    step("practice generation + full sandbox/no-leakage verification")
    frozen_rows = read_jsonl(LADDER_ROWS)
    eval_ctx = build_eval_context(cfg, frozen_rows)
    practice_report = lora.build_practice_report(
        cfg, frozen_rows, eval_ctx["arena_ctx"], sandbox=True)
    if practice_report["problems"]:
        raise SystemExit("practice checks failed: "
                         + "; ".join(practice_report["problems"]))
    eval_ctx["practice_report"] = practice_report
    eval_ctx["practice_rows"] = practice_report["rows"]
    eval_ctx["stage_sets"] = {
        st: [r for r in practice_report["rows"] if r.get("level") == st]
        for st in STAGES}
    if cfg.get("smoke"):
        eval_ctx["stage_sets"] = {st: rows[:2] for st, rows
                                  in eval_ctx["stage_sets"].items()}
    stage_counts = {st: len(eval_ctx["stage_sets"][st]) for st in STAGES}
    if stage_counts != cfg["stages_practice_counts"] and \
            not cfg.get("smoke"):
        raise SystemExit(f"stage practice counts mismatch: {stage_counts}")
    step(f"practice rows={practice_report['total']} "
         f"sha256={practice_report['rows_sha256'][:16]} "
         f"stage_counts={stage_counts}")
    rc = resolve_realcanary(cfg)
    if rc["source"] == "compact_fallback":
        step(f"realcanary compact fallback n={rc['n']} "
             f"sha256={rc['sha256'][:16]}")
    else:
        step(f"realcanary step4 source n={rc['n']} "
             f"sha256={rc['sha256'][:16]}")
    rc_verify = verify_realcanary_labels(rc["rows"])
    if rc_verify["n_failures"]:
        raise SystemExit("realcanary label verification failed: "
                         + str(rc_verify["failures"][:5]))
    step(f"realcanary labels verified {rc_verify['ok']}/{rc_verify['n']}")
    canary_rows = read_jsonl(CANARY_ROWS)
    retention_sets = build_retention_sets(cfg, frozen_rows, rc, canary_rows)
    ret_problems = check_retention_hashes(cfg, retention_sets, rc)
    if ret_problems:
        raise SystemExit("retention set checks failed: "
                         + "; ".join(ret_problems))
    retention_sets["eval"]["rows"] = eval_ctx["eval_rows"]
    if cfg.get("smoke"):
        retention_sets["eval"]["rows"] = eval_ctx["eval_rows"][:8]
        for ds in RETENTION_DATASETS:
            retention_sets[ds]["rows"] = retention_sets[ds]["rows"][:4]
    datasets = retention_sets
    for ds in EVAL_DATASETS:
        step(f"dataset {ds} n={len(datasets[ds]['rows'])}")

    rows_path = RUNS / ROWS_NAME
    ckpt_path = RUNS / CKPT_NAME
    lock_path = RUNS / (Path(ROWS_NAME).stem + ".lock")
    lock_fh = lock_path.open("w")
    try:
        import fcntl
        fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        raise SystemExit(f"another step7 job holds the lock: {lock_path}")
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"missing checkpoint for --resume: {ckpt_path}")
        ckpt = read_json(ckpt_path)
        if not checkpoint_compatible(ckpt, cfg):
            raise SystemExit("checkpoint config hash differs from the current "
                             "frozen config; drop --resume to start a new run")
        kept = []
        for rec in read_jsonl(rows_path):
            unit = rec.get("unit")
            if ckpt.get("units", {}).get(unit, {}).get("complete"):
                kept.append(rec)
        write_rows_jsonl(rows_path, kept)
        records_by_unit = load_existing_rows(rows_path, ckpt)
        step(f"resume: {sum(1 for v in ckpt.get('units', {}).values() if v.get('complete'))} "
             f"units complete, {len(kept)} rows kept")
        stage_shas = dict(ckpt.get("stage_shas", {"before": model_sha_before}))
        if stage_shas.get("before") != model_sha_before:
            raise SystemExit("base safetensors SHA differs from checkpoint")
    else:
        ckpt = new_checkpoint(cfg, device)
        ckpt["stage_shas"] = {"before": model_sha_before}
        write_rows_jsonl(rows_path, [])
        write_json(ckpt_path, ckpt)
        records_by_unit = defaultdict(list)

    def save_ckpt():
        ckpt["stage_shas"] = stage_shas
        write_json(ckpt_path, ckpt)

    if cfg.get("smoke"):
        for spec in cfg["replay_conditions"].values():
            spec["adapter_dirs"] = {st: d + "_smoke"
                                    for st, d in spec["adapter_dirs"].items()}
    step5_rows = read_jsonl(STEP5_ROWS) if not cfg.get("smoke") else []
    reuse_snaps = {"C0/static": ("C0", "static"),
                   "joint/static": ("joint", "static"),
                   f"full/{STAGES[0]}": ("replay", STAGES[0]),
                   f"full/{STAGES[1]}": ("replay", STAGES[1]),
                   f"full/{STAGES[2]}": ("replay", STAGES[2])}
    n_reused = 0
    for snap, (src_cond, src_stage) in reuse_snaps.items():
        cond, eval_stage = snap.split("/")
        for ds in EVAL_DATASETS:
            unit = f"eval/{cond}/{eval_stage}/{ds}"
            recs = [r for r in step5_rows if r.get("condition") == src_cond
                    and r.get("eval_stage") == src_stage
                    and r.get("dataset") == ds]
            if not ckpt["units"].get(unit, {}).get("complete"):
                ckpt["units"][unit] = {
                    "complete": True, "source": "step5_reuse",
                    "n": len(recs),
                    "pass": sum(1 for r in recs if r["pass"]),
                    "condition": cond, "eval_stage": eval_stage,
                    "dataset": ds,
                }
                n_reused += 1
            if unit not in records_by_unit:
                records_by_unit[unit] = recs
    for st in STAGES:
        key = f"train/full/{st}"
        if not ckpt["units"].get(key, {}).get("complete"):
            ckpt["units"][key] = {
                "complete": True, "source": "step5_replay_reuse",
                "condition": "full", "stage": st,
                "summary": {"source": "step5_replay_reuse",
                            "stage": f"train/replay/{st}"},
            }
    save_ckpt()
    step(f"reuse: {n_reused} step5 eval units registered "
         f"(C0/static, joint/static, full/*) from "
         f"{len(step5_rows)} step5 rows")

    only = [c.strip() for c in (args.only or "").split(",") if c.strip()]
    scope = [c for c in TRAIN_CONDS
             if (not only or c in only) and c != "full"]
    for c in only:
        if c not in TRAIN_CONDS:
            raise SystemExit(f"unknown --only condition: {c}")
    step(f"scope: {scope if scope else TRAIN_CONDS}")

    nll_by_id = {}
    if "surprise_10" in scope and any(
            not ckpt["units"].get(f"train/surprise_10/{st}", {}).get("complete")
            for st in STAGES):
        nll_path = RUNS / "b2fix_arena_step7_base_nll.json"
        cached = read_json(nll_path)
        if cached.get("practice_sha256") == eval_ctx["practice_report"]["rows_sha256"]:
            nll_by_id = cached["nll"]
            step(f"base NLL cache hit n={len(nll_by_id)}")
        else:
            step(f"base NLL over {len(eval_ctx['practice_rows'])} practice rows")
            nll_by_id = base_nll_per_row(cfg, eval_ctx["practice_rows"], device)
            write_json(nll_path, {"practice_sha256":
                                  eval_ctx["practice_report"]["rows_sha256"],
                                  "nll": nll_by_id})
            step(f"base NLL done n={len(nll_by_id)}")

    adirs = adapter_dirs_map(cfg)
    train_summaries = {}
    practice_by_id = {r["id"]: r for r in eval_ctx["practice_rows"]}
    probe_row = eval_ctx["practice_rows"][0]
    stage_plans = {}
    failures = {"consecutive": 0}

    def train_condition(cond, wanted=None):
        for idx, st in enumerate(STAGES):
            if wanted is not None and st not in wanted:
                continue
            try:
                plan = stage_plan(cfg, cond, st, idx, eval_ctx["stage_sets"],
                                  nll_by_id)
                stage_plans[(cond, st)] = plan
                key = f"train/{cond}/{st}"
                entry = ckpt["units"].get(key, {})
                if not entry.get("complete") and idx == 0 and \
                        ckpt.get("d0_template_dir") and \
                        (Path(ckpt["d0_template_dir"]) /
                         "adapter_config.json").exists():
                    import shutil
                    shutil.copytree(ckpt["d0_template_dir"], adirs[cond][st],
                                    dirs_exist_ok=True)
                    step(f"{key} copied from identical D0 training "
                         f"({ckpt['d0_template_dir']})")
                    entry = {"complete": True,
                             "summary": ckpt.get("d0_template_summary", {}),
                             "copied_from": ckpt["d0_template_dir"],
                             "rows_sha256": plan["rows_sha256"],
                             "n": plan["n_rows"], "n_current": plan["n_current"],
                             "n_replay": plan["n_replay"],
                             "buffer_policy": plan["buffer_policy"],
                             "buffer_frac": plan["buffer_frac"],
                             "buffer_ids_sha256": plan["buffer_ids_sha256"],
                             "stage_seed": plan["stage_seed"],
                             "condition": cond, "stage": st}
                    ckpt["units"][key] = entry
                if entry.get("complete"):
                    step(f"{key} resume-skip")
                    train_summaries[key] = entry.get("summary", {})
                    if not train_summaries[key]:
                        s_path = adirs[cond][st] / "checkpoints" / \
                            "train_state.json"
                        train_summaries[key] = read_json(s_path).get("summary", {})
                    check_base_sha(f"after_train_{cond}_{st}")
                    continue
                init_dir = None if idx == 0 else adirs[cond][STAGES[idx - 1]]
                if init_dir is not None and not \
                        (Path(init_dir) / "adapter_config.json").exists():
                    raise RuntimeError(
                        f"missing previous stage adapter: {init_dir}")
                step(f"{key} start n={plan['n_rows']} "
                     f"current={plan['n_current']} replay={plan['n_replay']} "
                     f"policy={plan['buffer_policy']} frac={plan['buffer_frac']} "
                     f"buffer_sha={plan['buffer_ids_sha256'][:12]} "
                     f"stage_seed={plan['stage_seed']}")
                summary = train_stage_lora(
                    plan["rows"], plan["targets"], cfg, adirs[cond][st], device,
                    key, step, resume=args.resume, init_adapter_dir=init_dir,
                    stage_seed=plan["stage_seed"])
                train_summaries[key] = summary
                ckpt["units"][key] = {
                    "complete": True,
                    "condition": cond,
                    "stage": st,
                    "n": plan["n_rows"],
                    "n_current": plan["n_current"],
                    "n_replay": plan["n_replay"],
                    "buffer_policy": plan["buffer_policy"],
                    "buffer_frac": plan["buffer_frac"],
                    "buffer_ids_sha256": plan["buffer_ids_sha256"],
                    "stage_seed": plan["stage_seed"],
                    "rows_sha256": plan["rows_sha256"],
                    "summary": summary,
                }
                save_ckpt()
                check_base_sha(f"after_train_{cond}_{st}")
                failures["consecutive"] = 0
                if idx == 0 and not ckpt.get("d0_template_dir"):
                    ckpt["d0_template_dir"] = str(adirs[cond][st])
                    ckpt["d0_template_summary"] = summary
                    save_ckpt()
                step(f"{key} done first_grad_norm={summary.get('first_grad_norm')} "
                     f"nonzero_grad_steps={summary.get('n_nonzero_grad_steps')} "
                     f"final_loss={summary.get('final_mean_loss')}")
            except Exception as exc:
                failures["consecutive"] += 1
                step(f"{cond} FAILURE {failures['consecutive']}/2 at {st}: "
                     f"{type(exc).__name__}: {exc}")
                if failures["consecutive"] >= 2:
                    ckpt["hard_stop"] = {
                        "condition": cond, "stage": st,
                        "reason": f"{type(exc).__name__}: {exc}"}
                    save_ckpt()
                    raise SystemExit("HARD STOP after 2 failures in a row "
                                     f"({cond}/{st})") from exc
                return False
        return True

    for cond in scope:
        if not train_condition(cond, {STAGES[0]}):
            step(f"condition {cond} stopped after a failure; "
                 f"continuing with next condition")

    if scope:
        for st in STAGES[1:]:
            for cond in scope:
                if not train_condition(cond, {st}):
                    step(f"condition {cond} stopped at {st} after a "
                         f"failure; continuing with next condition")

    joint_cfg = cfg["conditions"]["joint"]
    joint_dir = ROOT / joint_cfg["adapter_dir"]
    joint_key = "train/joint"
    joint_entry = ckpt["units"].get(joint_key, {})
    if joint_entry.get("complete"):
        step(f"{joint_key} resume-skip")
        train_summaries[joint_key] = joint_entry.get("summary", {})
        if not train_summaries[joint_key]:
            train_summaries[joint_key] = joint_grad_summary(cfg, joint_dir)
        check_base_sha("after_train_joint")
    elif (joint_dir / "adapter_config.json").exists() and \
            (joint_dir / "adapter_model.safetensors").exists():
        got_cfg_sha = sha256_file(joint_dir / "adapter_config.json")
        got_mod_sha = sha256_file(joint_dir / "adapter_model.safetensors")
        if got_cfg_sha != joint_cfg["expected_adapter_config_sha256"] or \
                got_mod_sha != joint_cfg["expected_adapter_model_sha256"]:
            raise SystemExit("Part A C3 adapter hash mismatch; refusing reuse")
        summary = joint_grad_summary(cfg, joint_dir)
        summary["adapter_config_sha256"] = got_cfg_sha
        summary["adapter_model_sha256"] = got_mod_sha
        summary["source"] = "reused_partA_c3"
        train_summaries[joint_key] = summary
        ckpt["units"][joint_key] = {
            "complete": True,
            "source": "reused_partA_c3",
            "adapter_dir": str(joint_dir),
            "adapter_config_sha256": got_cfg_sha,
            "adapter_model_sha256": got_mod_sha,
            "summary": summary,
        }
        save_ckpt()
        check_base_sha("after_train_joint")
        step(f"{joint_key} reused Part A C3 "
             f"first_grad_norm={summary.get('first_grad_norm')} "
             f"nonzero_grad_steps={summary.get('n_nonzero_grad_steps')}")
    elif args.seed != 42:
        raise SystemExit(f"seed {args.seed}: joint adapter missing at "
                         f"{joint_dir}; refusing to write the seed-42 joint dir")
    else:
        step(f"{joint_key} Part A C3 missing; training on all practice rows")
        rows = eval_ctx["practice_rows"]
        targets = [r["canonical_output"] for r in rows]
        summary = train_stage_lora(
            rows, targets, cfg, joint_dir, device, joint_key, step,
            resume=args.resume, init_adapter_dir=None, stage_seed=42)
        train_summaries[joint_key] = summary
        ckpt["units"][joint_key] = {
            "complete": True, "source": "trained_fallback", "n": len(rows),
            "summary": summary,
        }
        save_ckpt()
        check_base_sha("after_train_joint")
        step(f"{joint_key} done first_grad_norm={summary.get('first_grad_norm')} "
             f"nonzero_grad_steps={summary.get('n_nonzero_grad_steps')}")

    adapter_specs = []
    for cond in scope:
        for st in STAGES:
            adir = adirs[cond][st]
            if not (adir / "adapter_config.json").exists():
                continue
            adapter_specs.append({
                "key": f"{cond}_{st}",
                "condition": cond,
                "stage": st,
                "adapter_dir": adir,
                "train_key": f"train/{cond}/{st}",
                "probe_row": probe_row,
            })
    adapter_specs.append({
        "key": "joint",
        "condition": "joint",
        "stage": "static",
        "adapter_dir": joint_dir,
        "train_key": joint_key,
        "probe_row": probe_row,
    })
    step("wiring tests: adapter ON/OFF logits + gradients flow + base SHA")
    wiring = run_wiring_all(
        cfg, adapter_specs, train_summaries, device, step, ckpt, ckpt_path,
        stage_shas, model_sha_before)
    save_ckpt()
    if not wiring.get("ok"):
        ladder_after = {
            "ladder_rows": sha256_file(LADDER_ROWS),
            "ladder_hashes": sha256_file(LADDER_HASHES),
        }
        partial = {
            "task": cfg["task"],
            "config": {"path": Path(cfg["_path"]).name,
                       "sha256": cfg["_sha256"]},
            "training": {"summaries": train_summaries},
            "wiring_tests": wiring,
            "aborted": "wiring tests failed before eval",
            "checks": {"wiring_all_adapters_ok": False},
            "status": "FAIL",
            "safety": {"config_sha256": cfg["_sha256"],
                       "base_safetensors_sha256_by_stage": stage_shas,
                       "ladder_hashes_before": ladder_before,
                       "ladder_hashes_after": ladder_after},
            "outputs": [str(rows_path), str(ckpt_path),
                        str(RUNS / SUMMARY_NAME)],
        }
        write_json(RUNS / SUMMARY_NAME, partial)
        step("ABORT wiring tests failed; summary written")
        return 1

    snapshot_specs = [("C0", "static", None),
                      ("joint", "static", joint_dir)]
    if scope and not ckpt.get("d0_snapshot_source"):
        ckpt["d0_snapshot_source"] = scope[0]
        save_ckpt()
    seen_d0_snap = False
    for cond in scope:
        for st in STAGES:
            if st == STAGES[0]:
                if seen_d0_snap and ckpt.get("d0_snapshot_source"):
                    ckpt.setdefault("d0_snapshot_alias", {})[cond] = \
                        ckpt["d0_snapshot_source"]
                    for ds in EVAL_DATASETS:
                        unit = f"eval/{cond}/{st}/{ds}"
                        src_unit = f"eval/{ckpt['d0_snapshot_source']}/{st}/{ds}"
                        if not ckpt["units"].get(unit, {}).get("complete"):
                            ckpt["units"][unit] = dict(
                                ckpt["units"].get(src_unit, {}),
                                source="d0_alias",
                                condition=cond)
                            records_by_unit[unit] = records_by_unit.get(
                                src_unit, [])
                    save_ckpt()
                    step(f"eval/{cond}/{st} aliased to identical D0 adapter "
                         f"eval ({ckpt['d0_snapshot_source']})")
                    continue
                seen_d0_snap = True
            snapshot_specs.append((cond, st, adirs[cond][st]))
    for cond, eval_stage, adir in snapshot_specs:
        pending = [ds for ds in EVAL_DATASETS
                   if not ckpt["units"].get(
                       f"eval/{cond}/{eval_stage}/{ds}", {}).get("complete")]
        if not pending:
            step(f"eval/{cond}/{eval_stage} resume-skip")
            check_base_sha(f"after_eval_{cond}_{eval_stage}")
            continue
        step(f"eval/{cond}/{eval_stage} start pending={pending}")
        model, tok = load_model(cfg["model"], device)
        lora.ensure_model_device(model, device)
        if adir is not None:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(adir),
                                              is_trainable=False)
        model.eval()
        for ds in pending:
            unit = f"eval/{cond}/{eval_stage}/{ds}"
            rows = datasets[ds]["rows"]
            step(f"{unit} start n={len(rows)}")
            records = generate_dataset_records(
                model, tok, device, cfg, rows, unit, cond, eval_stage, ds)
            append_records(rows_path, records)
            records_by_unit[unit] = records
            n_pass = sum(1 for r in records if r["pass"])
            ckpt["units"][unit] = {
                "complete": True,
                "n": len(records),
                "pass": n_pass,
                "rate": n_pass / len(records) if records else None,
                "condition": cond,
                "eval_stage": eval_stage,
                "dataset": ds,
            }
            save_ckpt()
            step(f"{unit} done pass={n_pass}/{len(records)} "
                 f"rate={n_pass / max(1, len(records)):.4f}")
        del model, tok
        import torch
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        check_base_sha(f"after_eval_{cond}_{eval_stage}")
        if eval_stage == STAGES[0] and not ckpt.get("d0_snapshot_source"):
            ckpt["d0_snapshot_source"] = cond
            save_ckpt()
        if (cond, eval_stage) == (GATE_COND, STAGES[-1]):
            def get_recs(c, s):
                return records_by_unit.get(f"eval/{c}/{s}/eval", [])
            line = gate_answer_line(cfg, get_recs)
            if line and append_state_once(line, "GATE-ANSWER"):
                step("GATE-ANSWER written to n360_STATE.md")

    ladder_after = {
        "ladder_rows": sha256_file(LADDER_ROWS),
        "ladder_hashes": sha256_file(LADDER_HASHES),
    }
    if ladder_after != ladder_before:
        raise SystemExit("ladder hashes changed during run")
    check_base_sha("final")
    save_ckpt()

    def get_recs_all(c, s):
        return records_by_unit.get(f"eval/{c}/{s}/eval", [])

    line = gate_answer_line(cfg, get_recs_all)
    if line and append_state_once(line, "GATE-ANSWER"):
        step("GATE-ANSWER written to n360_STATE.md (post-eval check)")
    pending_snaps = [k for k in snapshot_keys(cfg)
                     if not all(ckpt["units"].get(f"eval/{k[0]}/{k[1]}/{ds}", {})
                                .get("complete") for ds in EVAL_DATASETS)]
    if pending_snaps:
        step(f"partial run: {len(pending_snaps)} snapshots not evaluated "
             f"({', '.join('/'.join(k) for k in pending_snaps[:5])}...); "
             f"rerun with --resume to continue")
        return 0
    snapshots_records = {}
    for cond, eval_stage in snapshot_keys(cfg):
        recs = []
        for ds in EVAL_DATASETS:
            unit = f"eval/{cond}/{eval_stage}/{ds}"
            if not ckpt["units"].get(unit, {}).get("complete"):
                raise SystemExit(f"incomplete eval unit: {unit}")
            recs.extend(records_by_unit.get(unit, []))
        if len([r for r in recs if r["dataset"] == "eval"]) != \
                (8 if cfg.get("smoke") else 304):
            raise SystemExit(f"snapshot {cond}/{eval_stage} missing eval rows")
        snapshots_records[(cond, eval_stage)] = recs
    matrix = build_matrix(cfg, snapshots_records, datasets)
    c0_recs = snapshots_records[("C0", "static")]
    old_levels = set(cfg["gate"]["old_levels"])

    def select_old(recs):
        return [r for r in recs if r["dataset"] == "eval"
                and r["split"] == "learn" and r["level"] in old_levels]

    def select_hold(recs):
        return [r for r in recs if r["dataset"] == "eval"
                and r["split"] == "hold"]

    full_recs = snapshots_records[("full", STAGES[-1])]
    gate = gate_decision(cfg, GATE_COND, select_old(snapshots_records[
        (GATE_COND, STAGES[-1])]), select_old(full_recs),
        select_hold(snapshots_records[(GATE_COND, STAGES[-1])]),
        select_hold(c0_recs))
    gate_desc = {name: gate_decision(
        cfg, name, select_old(snapshots_records[(name, STAGES[-1])]),
        select_old(full_recs),
        select_hold(snapshots_records[(name, STAGES[-1])]),
        select_hold(c0_recs)) for name in DESCRIPTIVE_CONDS}
    final_vs_ref = final_vs_references(cfg, snapshots_records)
    checks_ctx = {
        "config_errors": [],
        "retention_problems": ret_problems,
        "realcanary_verify": rc_verify,
    }
    summary = summarize(
        cfg, eval_ctx, retention_sets, rc, ckpt, train_summaries, wiring,
        matrix, snapshots_records, gate, final_vs_ref, stage_shas,
        ladder_before, ladder_after, checks_ctx, device, time.time() - t0)
    summary["seeds_note"] = cfg.get("seeds_note", "1 seed (42)")
    summary["gate_descriptive"] = gate_desc
    summary["hashes"] = {
        ROWS_NAME: sha256_file(rows_path),
        CKPT_NAME: sha256_file(ckpt_path),
    }
    write_docs(cfg, summary)
    summary["hashes"][DOCS_NAME] = sha256_file(DOCS / DOCS_NAME)
    write_json(RUNS / SUMMARY_NAME, summary)
    step(f"done status={summary['status']} gate_pass={summary['gate_pass']} "
         f"gate_cond={GATE_COND} old_gap_vs_full={gate['old_level_gap_vs_full']} "
         f"hold_ci={gate['hold_diff_ci95']} ")
    return 0 if summary["status"] == "PASS" else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Arena v2 Step 5: sequential learning & forgetting "
                    "(script + dry-run only).")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44),
                        help="training seed; 43/44 suffix config, outputs and "
                             "adapters with _s<seed> (default 42, unchanged)")
    parser.add_argument("--device", default=None,
                        help="cuda (default) or cpu; model never loaded by "
                             "--dry-run/--check-instances")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-instances", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--only", default=None,
                        help="comma list of replay conditions to train/eval "
                             "this run (default: all)")
    parser.add_argument("--smoke", action="store_true",
                        help="smoke test: 2 practice rows/stage, 8 eval rows, "
                             "1 epoch, separate *_smoke outputs")
    parser.add_argument("--anchors", action="store_true",
                        help="enable replay.anchors replacement for random_10 "
                             "(config must define replay.anchors)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    if args.smoke:
        cfg = copy.deepcopy(cfg)
        cfg["training"]["recipe"]["epochs"] = 1
        cfg["smoke"] = True
        global ROWS_NAME, SUMMARY_NAME, CKPT_NAME, DOCS_NAME
        ROWS_NAME = "b2fix_arena_step7_smoke_rows.jsonl"
        SUMMARY_NAME = "b2fix_arena_step7_smoke_summary.json"
        CKPT_NAME = "b2fix_arena_step7_smoke_ckpt.json"
        DOCS_NAME = "docs/b2fix_arena_step7_smoke.md"
    print(f"DEVICE {args.device or cfg['device_default']} "
          f"MODEL {cfg['model']} TASK {cfg['task']}", flush=True)
    if args.anchors and not cfg.get("replay", {}).get("anchors"):
        raise SystemExit("--anchors given but config has no replay.anchors")
    if args.check_instances:
        return check_instances(cfg)
    if args.dry_run:
        before = _snapshot_outputs(cfg)
        ok = dry_run(cfg)
        after = _snapshot_outputs(cfg)
        if before != after:
            print("DRYRUN FAIL dry_run_writes_nothing", flush=True)
            ok = False
        else:
            print("DRYRUN PASS dry_run_writes_nothing", flush=True)
        return 0 if ok else 1
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
