#!/usr/bin/env python3
"""STEP 4 set D: LOCAL real-code canary (deterministic, sandbox-labelled).

Extracts ~100 short human-written Python functions with doctest examples from
files already on this machine (Python stdlib + installed site-packages),
labels each expected output by executing the function in an isolated
subprocess sandbox (timeout, restricted builtins, no network imports), and
freezes:

    runs/b2fix_arena_realcanary.jsonl
    runs/b2fix_arena_realcanary_summary.json
    runs/b2fix_arena_realcanary_hashes.json

Prompt (frozen in b2fix_arena_step4_config.json): the exact forward-style
``b2fix_arena_calib.FORWARD_TEMPLATE`` with CODE = function source and
INPUT = the literal argument expression(s).  Grading: exact output literal
(first ``^OUT:`` payload must be a Python literal whose repr equals the
frozen expected literal).

CLI
    python3 b2fix_arena_realcanary.py --dry-run   # synthetic sandbox tests
    python3 b2fix_arena_realcanary.py --build     # build + freeze dataset
    python3 b2fix_arena_realcanary.py --verify    # re-execute/verify frozen
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

RUNS = HERE / "runs"
ROWS_PATH = RUNS / "b2fix_arena_realcanary.jsonl"
SUMMARY_PATH = RUNS / "b2fix_arena_realcanary_summary.json"
HASHES_PATH = RUNS / "b2fix_arena_realcanary_hashes.json"

N_TARGET = 100
SANDBOX_TIMEOUT = 2.0

SOURCE_ROOTS = (
    ("stdlib", "/usr/lib/python3.14"),
    ("site-packages",
     "/home/alexis/Documents/projets/snn/.venv_gpu/lib/python3.12/site-packages"),
    ("system-dist-packages", "/usr/local/lib/python3.14/dist-packages"),
    ("system-dist-packages", "/usr/lib/python3/dist-packages"),
)
SKIP_DIR_TOKENS = {
    "test", "tests", "testing", "__pycache__", "idlelib", "tkinter",
    "turtledemo", "lib2to3", "ensurepip", "venv", ".git", "node_modules",
}
MAX_SOURCE_BYTES = 400_000
MAX_FUNC_LINES = 40
MAX_FUNC_CHARS = 1600

SAFE_IMPORT_MODULES = ("math",)
BLOCKED_SOURCE_TOKENS = (
    "open(", "exec(", "eval(", "global ", "nonlocal ", "yield ",
    "async ", "__import__", "compile(", "input(", "breakpoint(",
)
BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "exit", "quit", "help", "globals", "locals", "vars", "getattr",
    "setattr", "delattr", "__builtins__", "__loader__", "__spec__",
    "memoryview", "type", "object",
    "sys", "os", "modules", "builtins", "path", "posix_spawn", "spawnv",
    "spawnve", "exists", "read", "write", "system", "popen", "warnings",
    "traceback", "code", "importlib", "subprocess", "socket", "shutil",
    "io", "pathlib", "ctypes", "marshal", "pickle", "shelve", "tempfile",
    "builtins", "__class__", "__globals__", "__subclasses__", "__bases__",
    "__mro__", "__dict__", "__code__", "__closure__", "__module__",
    "__import__", "f_globals", "f_locals", "f_builtins", "mro",
}
BLOCKED_ATTRS = {
    "system", "popen", "spawn", "fork", "execv", "execve", "remove",
    "unlink", "rmdir", "mkdir", "makedirs", "rename", "chmod", "chown",
    "__subclasses__", "__globals__", "__builtins__", "__class__",
    "__dict__", "__mro__", "__bases__", "__code__", "__import__",
    "sys", "os", "modules", "builtins", "path", "posix_spawn", "spawnv",
    "spawnve", "exists", "read", "write", "open", "eval", "exec",
    "compile", "getattr", "setattr", "delattr", "globals", "locals",
    "vars", "input", "breakpoint", "warnings", "traceback", "code",
    "__loader__", "__spec__", "__closure__", "__module__", "__dict__",
    "__doc__", "__name__", "__package__", "f_globals", "f_locals",
    "f_builtins", "mro",
}

def _runner_program():
    allowed = json.dumps(list(SAFE_IMPORT_MODULES) + ["__future__"])
    blocked_names = json.dumps(sorted(BLOCKED_NAMES))
    blocked_attrs = json.dumps(sorted(BLOCKED_ATTRS))
    return f"""
import builtins, io, json, resource, sys, contextlib

real_stdout = sys.stdout
real_import = builtins.__import__
ALLOWED = set({allowed})
BLOCKED_NAMES = set({blocked_names})
BLOCKED_ATTRS = set({blocked_attrs})

req = json.loads(sys.stdin.read())
try:
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
except Exception:
    pass

def gated_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = (name or "").split(".")[0]
    if level != 0 or root not in ALLOWED:
        raise ImportError("blocked import: " + str(name))
    return real_import(name, globals, locals, fromlist, level)

safe = {{}}
for n in dir(builtins):
    if n in BLOCKED_NAMES or n.startswith("_"):
        continue
    safe[n] = getattr(builtins, n)
safe["__import__"] = gated_import

ns = {{"__builtins__": safe, "__name__": "__realcanary__"}}
out = {{"ok": False, "error": ""}}
try:
    with contextlib.redirect_stdout(io.StringIO()):
        _src = "from __future__ import annotations\\n" + req["code"]
        exec(compile(_src, "<realcanary>", "exec"), ns, ns)
        value = eval(compile(req["call"], "<realcanary-call>", "eval"), ns, ns)
    text = repr(value)
    if len(text) > 4000:
        out = {{"ok": False, "error": "repr_too_long"}}
    else:
        out = {{"ok": True, "repr": text, "type": type(value).__name__}}
except Exception as exc:
    out = {{"ok": False, "error": f"{{type(exc).__name__}}: {{exc}}"[:300]}}
real_stdout.write(json.dumps(out))
real_stdout.flush()
"""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_jsonl(path: Path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def _is_blocked_ident(name: str) -> bool:
    return (name in BLOCKED_NAMES or name.startswith("__")
            or name.endswith("__"))


def ast_check(code: str) -> tuple:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_IMPORT_MODULES or _is_blocked_ident(root):
                    return False, f"blocked import: {alias.name}"
                if alias.asname and _is_blocked_ident(alias.asname):
                    return False, f"blocked import alias: {alias.asname}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if (node.level != 0 or root not in SAFE_IMPORT_MODULES
                    or _is_blocked_ident(root)):
                return False, f"blocked import: {node.module}"
            for alias in node.names:
                if _is_blocked_ident(alias.name) or (
                        alias.asname and _is_blocked_ident(alias.asname)):
                    return False, f"blocked import name: {alias.name}"
        elif isinstance(node, ast.Name):
            if _is_blocked_ident(node.id):
                return False, f"blocked name: {node.id}"
        elif isinstance(node, ast.Attribute):
            if (_is_blocked_ident(node.attr)
                    or node.attr in BLOCKED_ATTRS
                    or node.attr in BLOCKED_NAMES):
                return False, f"blocked attribute: {node.attr}"
            val = node.value
            if isinstance(val, ast.Name) and (
                    val.id in BLOCKED_NAMES or val.id.startswith("__")
                    or val.id.endswith("__")):
                return False, f"blocked attribute value: {val.id}"
            if isinstance(val, ast.Attribute) and (
                    val.attr in BLOCKED_ATTRS or _is_blocked_ident(val.attr)):
                return False, f"blocked attribute chain: {val.attr}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in BLOCKED_NAMES or _is_blocked_ident(node.func.id):
                return False, f"blocked call: {node.func.id}"
    return True, ""


def run_in_sandbox(code: str, call_expr: str, timeout=SANDBOX_TIMEOUT,
                   python=None) -> dict:
    import subprocess
    ok, reason = ast_check(code)
    if not ok:
        return {"ok": False, "error": reason}
    ok, reason = ast_check(call_expr)
    if not ok:
        return {"ok": False, "error": reason}
    runner = _runner_program()
    env = {
        "PATH": "/usr/bin:/bin",
        "PYTHONHASHSEED": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
        "LANG": "C.UTF-8",
    }
    payload = json.dumps({"code": code, "call": call_expr})
    try:
        proc = subprocess.run(
            [python or sys.executable, "-I", "-S", "-c", runner],
            input=payload, capture_output=True, text=True,
            timeout=timeout, env=env, cwd="/tmp",
        )
    except subprocess.TimeoutExpired:
        return {"ok": False, "error": "timeout"}
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0:
        return {"ok": False,
                "error": f"exit_{proc.returncode}: {(proc.stderr or '')[:200]}"}
    try:
        out = json.loads(proc.stdout)
    except Exception:
        return {"ok": False,
                "error": f"bad_sandbox_output: {(proc.stdout or '')[:200]}"}
    return out


def _doctest_candidates(name: str, doc: str) -> list:
    lines = doc.splitlines()
    out = []
    for i, line in enumerate(lines):
        s = line.strip()
        if not s.startswith(">>>"):
            continue
        src = s[4:].strip()
        if not src or "doctest" in src.lower() or "SKIP" in src:
            continue
        try:
            expr = ast.parse(src, mode="eval").body
        except Exception:
            continue
        if not isinstance(expr, ast.Call):
            continue
        if not isinstance(expr.func, ast.Name) or expr.func.id != name:
            continue
        arg_nodes = list(expr.args)
        ok = True
        for a in arg_nodes:
            if isinstance(a, ast.Starred):
                ok = False
                break
            try:
                ast.literal_eval(a)
            except Exception:
                ok = False
                break
        if not ok:
            continue
        for kw in expr.keywords:
            if kw.arg is None:
                ok = False
                break
            try:
                ast.literal_eval(kw.value)
            except Exception:
                ok = False
                break
        if not ok or len(arg_nodes) > 3:
            continue
        if i + 1 >= len(lines):
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j >= len(lines):
            continue
        expected = lines[j].strip()
        if (expected.startswith(">>>") or expected.startswith("...")
                or "Traceback" in expected
                or re.match(r"^\w*(Error|Exception|Warning)\b", expected)):
            continue
        try:
            value = ast.literal_eval(expected)
        except Exception:
            continue
        if repr(value) != expected:
            continue
        if j + 1 < len(lines):
            nxt = lines[j + 1]
            if nxt.strip() and not nxt.strip().startswith((">>>", "...")):
                if nxt.startswith((" ", "\t")):
                    continue
        input_expr = ", ".join(ast.unparse(a) for a in arg_nodes)
        call_expr = f"{name}({input_expr})"
        out.append({"input_expr": input_expr, "call": call_expr,
                    "expected_literal": expected,
                    "output_type": type(value).__name__})
    return out


def _iter_functions(tree):
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            yield node
        elif isinstance(node, ast.ClassDef):
            for sub in node.body:
                if isinstance(sub, ast.FunctionDef):
                    yield sub


def scan_candidates(roots=SOURCE_ROOTS) -> list:
    candidates = []
    seen = set()
    for root_label, root in roots:
        root_path = Path(root)
        if not root_path.exists():
            continue
        for dp, dn, fn in os.walk(root_path):
            dn[:] = sorted(
                d for d in dn
                if d not in SKIP_DIR_TOKENS and not d.startswith("."))
            for fname in sorted(fn):
                if not fname.endswith(".py") or fname.startswith("test_"):
                    continue
                path = Path(dp) / fname
                try:
                    if path.is_symlink() or path.stat().st_size > MAX_SOURCE_BYTES:
                        continue
                    raw = path.read_bytes()
                    src = raw.decode("utf-8")
                    tree = ast.parse(src)
                except Exception:
                    continue
                rel = path.relative_to(root_path).as_posix()
                if root_label == "stdlib":
                    parts = rel[:-3].split("/")
                    family = "stdlib/" + ("/".join(parts[:2]) if len(parts) > 1 else parts[0])
                else:
                    family = root_label + "/" + rel.split("/")[0]
                file_sha = sha256_bytes(raw)
                for node in _iter_functions(tree):
                    name = node.name
                    if name == "main" or name.startswith("__"):
                        continue
                    if node.decorator_list:
                        continue
                    if any(a.arg in ("self", "cls") for a in node.args.args):
                        continue
                    doc = ast.get_docstring(node)
                    if not doc or ">>>" not in doc:
                        continue
                    body_lines = (node.end_lineno or node.lineno) - node.lineno + 1
                    if body_lines > MAX_FUNC_LINES:
                        continue
                    try:
                        fsrc = ast.get_source_segment(src, node)
                    except Exception:
                        continue
                    if not fsrc or len(fsrc) > MAX_FUNC_CHARS:
                        continue
                    fsrc = textwrap.dedent(fsrc).strip("\n")
                    if any(tok in fsrc for tok in BLOCKED_SOURCE_TOKENS):
                        continue
                    if any(a.arg in ("self", "cls") for a in node.args.args):
                        continue
                    for ex in _doctest_candidates(name, doc):
                        key = (root_label, rel, name, ex["call"])
                        if key in seen:
                            continue
                        seen.add(key)
                        candidates.append({
                            "source_root": root_label,
                            "source_file": rel,
                            "source_sha256": file_sha,
                            "source_lineno": int(node.lineno),
                            "family": family,
                            "function": name,
                            "code": fsrc,
                            "input_expr": ex["input_expr"],
                            "call": ex["call"],
                            "expected_literal": ex["expected_literal"],
                            "output_type": ex["output_type"],
                        })
    return candidates


def verify_candidate(cand: dict, python=None) -> dict:
    res = run_in_sandbox(cand["code"], cand["call"], python=python)
    if not res.get("ok"):
        return {"ok": False, "reason": res.get("error", "error")}
    if res.get("repr") != cand["expected_literal"]:
        return {"ok": False,
                "reason": f"repr_mismatch:{res.get('repr')!r}!="
                          f"{cand['expected_literal']!r}"}
    return {"ok": True, "repr": res["repr"], "type": res.get("type")}


def select_rows(candidates: list, target: int = N_TARGET) -> tuple:
    """Deterministic diverse selection: round-robin across functions/modules."""
    passed, rejected = [], []
    for cand in candidates:
        res = verify_candidate(cand)
        if res["ok"]:
            passed.append(cand)
        else:
            rejected.append({"call": cand["call"],
                             "source_file": cand["source_file"],
                             "reason": res["reason"]})
    passed.sort(key=lambda c: (c["source_root"], c["source_file"],
                               c["function"], c["input_expr"]))
    by_module = defaultdict(list)
    for c in passed:
        by_module[(c["source_root"], c["source_file"])].append(c)
    module_keys = sorted(by_module)
    for key in module_keys:
        by_module[key].sort(key=lambda c: (c["function"], c["input_expr"]))
    selected = []
    chosen_keys = set()
    used_per_func = Counter()
    used_per_module = Counter()
    max_per_func = 4
    while len(selected) < target:
        progressed = False
        for mod_key in module_keys:
            if len(selected) >= target:
                break
            pool = by_module[mod_key]
            if not pool:
                continue
            # pick the candidate with fewest uses of its function, then order
            best_i = None
            best_score = None
            for i, c in enumerate(pool):
                if id(c) in chosen_keys:
                    continue
                fcount = used_per_func[(mod_key, c["function"])]
                if fcount >= max_per_func:
                    continue
                if used_per_module[mod_key] >= 6:
                    continue
                score = (fcount, i)
                if best_score is None or score < best_score:
                    best_score = score
                    best_i = i
            if best_i is None:
                continue
            c = pool[best_i]
            chosen_keys.add(id(c))
            used_per_func[(mod_key, c["function"])] += 1
            used_per_module[mod_key] += 1
            selected.append(c)
            progressed = True
        if not progressed:
            break
    rows = []
    for idx, c in enumerate(selected):
        rows.append({
            "id": f"realcanary-{idx:04d}",
            "source_root": c["source_root"],
            "source_file": c["source_file"],
            "source_sha256": c["source_sha256"],
            "source_lineno": c["source_lineno"],
            "family": c["family"],
            "function": c["function"],
            "code": c["code"],
            "input_expr": c["input_expr"],
            "call": c["call"],
            "expected_literal": c["expected_literal"],
            "canonical_output": c["expected_literal"],
            "output_type": c["output_type"],
        })
    stats = {
        "candidates": len(candidates),
        "passed": len(passed),
        "rejected": len(rejected),
        "rejected_sample": rejected[:20],
        "selected": len(rows),
        "modules_selected": len({(r["source_root"], r["source_file"])
                                 for r in rows}),
        "functions_selected": len({(r["source_root"], r["source_file"],
                                    r["function"]) for r in rows}),
        "by_root": dict(Counter(r["source_root"] for r in rows)),
        "by_family": dict(Counter(r["family"] for r in rows)),
    }
    return rows, stats


def rows_bytes(rows: list) -> bytes:
    return "".join(json.dumps(r, sort_keys=True) + "\n"
                   for r in rows).encode("utf-8")


def build_and_freeze(python=None) -> dict:
    candidates = scan_candidates()
    rows, stats = select_rows(candidates)
    if len(rows) < 80:
        raise SystemExit(f"too few realcanary rows selected: {len(rows)}")
    RUNS.mkdir(parents=True, exist_ok=True)
    data = rows_bytes(rows)
    ROWS_PATH.write_bytes(data)
    rows_sha = sha256_bytes(data)
    sources = {}
    for r in rows:
        sources[r["source_root"] + ":" + r["source_file"]] = r["source_sha256"]
    summary = {
        "task": "b2fix_arena_realcanary",
        "target": N_TARGET,
        "stats": stats,
        "rows_sha256": rows_sha,
        "rows_file": ROWS_PATH.name,
        "prompt_template": "b2fix_arena_calib.FORWARD_TEMPLATE",
        "grading": "first ^OUT: payload; ast.literal_eval; repr(parsed) == "
                   "expected_literal (exact output literal)",
        "sandbox": "isolated subprocess (python -I -S, timeout, restricted "
                   "builtins, import whitelist, no network modules, rlimits)",
        "source_roots": {label: root for label, root in SOURCE_ROOTS},
        "sources": sources,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    hashes = {
        ROWS_PATH.name: rows_sha,
        SUMMARY_PATH.name: sha256_file(SUMMARY_PATH),
        Path(__file__).name: sha256_file(Path(__file__)),
    }
    HASHES_PATH.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return {"rows": rows, "summary": summary, "hashes": hashes}


def verify_frozen(python=None) -> int:
    problems = []
    if not ROWS_PATH.exists():
        print("REALCANARY VERIFY FAIL missing dataset", flush=True)
        return 1
    rows = read_jsonl(ROWS_PATH)
    data = rows_bytes(rows)
    got_sha = sha256_bytes(data)
    hashes = json.loads(HASHES_PATH.read_text()) if HASHES_PATH.exists() else {}
    if hashes.get(ROWS_PATH.name) != got_sha:
        problems.append("rows sha mismatch vs hashes file")
    if len(rows) != N_TARGET and not (80 <= len(rows) <= 120):
        problems.append(f"row count {len(rows)} outside ~100 window")
    reexec_fail = []
    for r in rows:
        res = run_in_sandbox(r["code"], r["call"], python=python)
        if not res.get("ok") or res.get("repr") != r["expected_literal"]:
            reexec_fail.append([r["id"], res.get("error") or res.get("repr")])
    if reexec_fail:
        problems.append(f"re-execution failures={len(reexec_fail)} "
                        f"sample={reexec_fail[:5]}")
    print(f"REALCANARY VERIFY rows={len(rows)} sha256={got_sha} "
          f"reexec_ok={len(rows) - len(reexec_fail)}/{len(rows)} "
          f"families={len({r['family'] for r in rows})} "
          f"modules={len({(r['source_root'], r['source_file']) for r in rows})} "
          f"functions={len({(r['source_root'], r['source_file'], r['function']) for r in rows})}",
          flush=True)
    if problems:
        print("REALCANARY VERIFY FAIL " + "; ".join(problems), flush=True)
        return 1
    print("REALCANARY VERIFY PASS", flush=True)
    return 0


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

    @check("sandbox_safe_function")
    def _():
        res = run_in_sandbox("def f(x):\n    return x * 2 + 1\n", "f(4)")
        assert res["ok"] and res["repr"] == "9", res

    @check("sandbox_blocks_network_import")
    def _():
        res = run_in_sandbox("def f(x):\n    import socket\n    return x\n", "f(1)")
        assert not res["ok"], res
        res = run_in_sandbox("def f(x):\n    import os\n    return x\n", "f(1)")
        assert not res["ok"], res

    @check("sandbox_blocks_open_and_dunder")
    def _():
        res = run_in_sandbox("def f(x):\n    return open('/etc/passwd')\n", "f(1)")
        assert not res["ok"], res
        res = run_in_sandbox(
            "def f(x):\n    return ().__class__.__bases__\n", "f(1)")
        assert not res["ok"], res

    @check("sandbox_escape_attempts_all_fail")
    def _():
        attempts = [
            "def f(x):\n    import os\n    return x\n",
            "def f(x):\n    import socket\n    return x\n",
            "def f(x):\n    import statistics\n    return x\n",
            "def f(x):\n    import fractions\n    return x\n",
            "def f(x):\n    import sys\n    return x\n",
            "def f(x):\n    return ().__class__.__bases__[0].__subclasses__()\n",
            "def f(x):\n    return (lambda: 0).__globals__\n",
            "def f(x):\n    return sys.modules\n",
            "def f(x):\n    return open('/etc/passwd').read()\n",
            "def f(x):\n    return x.read()\n",
            "def f(x):\n    return x.path.exists()\n",
            "def f(x):\n    import posix\n    return posix.posix_spawn\n",
            "def f(x):\n    return spawnv\n",
            "def f(x):\n    return spawnve\n",
            "def f(x):\n    return eval('1+1')\n",
            "def f(x):\n    return exec('x=1')\n",
            "def f(x):\n    return compile('1', '<s>', 'eval')\n",
            "def f(x):\n    return getattr(x, '__class__')\n",
            "def f(x):\n    return setattr(x, 'a', 1)\n",
            "def f(x):\n    return delattr(x, 'a')\n",
            "def f(x):\n    return globals()\n",
            "def f(x):\n    return locals()\n",
            "def f(x):\n    return vars()\n",
            "def f(x):\n    from math import __loader__\n    return x\n",
            "def f(x):\n    return (1).__class__.__mro__\n",
        ]
        for code in attempts:
            res = run_in_sandbox(code, "f(1)")
            assert not res["ok"], (code, res)
            res2 = run_in_sandbox("def f(x):\n    return x\n", "f(1).__class__")
            assert not res2["ok"], res2

    @check("sandbox_allows_math_import")
    def _():
        res = run_in_sandbox(
            "def f(x):\n    import math\n    return math.floor(x)\n",
            "f(2.9)")
        assert res["ok"] and res["repr"] == "2", res

    @check("sandbox_timeout")
    def _():
        res = run_in_sandbox("def f(x):\n    while True:\n        pass\n",
                             "f(1)", timeout=0.5)
        assert not res["ok"], res

    @check("doctest_extraction_literal_only")
    def _():
        doc = "Doc.\n\n>>> f(3)\n9\n>>> f('a')\n'a'\n>>> f(x)\n0\n"
        ex = _doctest_candidates("f", doc)
        assert [e["input_expr"] for e in ex] == ["3", "'a'"], ex
        assert ex[0]["expected_literal"] == "9"

    @check("grading_literal_exact")
    def _():
        row = {"expected_literal": "[1, 2]"}
        assert grade_literal(row, "OUT: [1, 2]")["pass"]
        assert not grade_literal(row, "OUT: [1, 2, 3]")["pass"]
        assert not grade_literal(row, "no answer")["pass"]
        srow = {"expected_literal": "'abc'"}
        assert grade_literal(srow, "OUT: 'abc'")["pass"]
        assert not grade_literal(srow, "OUT: abc")["pass"]

    @check("prompt_uses_frozen_forward_template")
    def _():
        import b2fix_arena_calib as calib
        row = {"code": "def g(x):\n    return x", "input_expr": "1"}
        p = prompt_for_realcanary(row)
        expected = calib.FORWARD_TEMPLATE.replace(
            "@@CODE@@", row["code"]).replace("@@INPUT@@", row["input_expr"])
        assert p == expected
        assert sha256_bytes(calib.FORWARD_TEMPLATE.encode()) == \
            "db2cac9be3fa784244cd7f760b4b69471d4ed1da81710efc664da984327a853b"

    for name, ok, detail in results:
        line = f"REALCANARY DRYRUN {'PASS' if ok else 'FAIL'} {name}"
        if detail:
            line += f" :: {detail}"
        print(line, flush=True)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"REALCANARY DRYRUN SUMMARY {passed}/{len(results)} "
          f"{'PASS' if passed == len(results) else 'FAIL'}", flush=True)
    return passed == len(results)


OUT_RE = re.compile(r"(?im)^\s*OUT\s*:\s*(.*?)\s*$")


def prompt_for_realcanary(row: dict) -> str:
    import b2fix_arena_calib as calib
    return calib.FORWARD_TEMPLATE.replace("@@CODE@@", row["code"]).replace(
        "@@INPUT@@", row["input_expr"])


def grade_literal(row: dict, text: str) -> dict:
    if not text:
        return {"parsed": None, "pass": False, "failure": "parse_fail"}
    m = OUT_RE.search(text)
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Local real-code canary builder")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--build", action="store_true")
    g.add_argument("--verify", action="store_true")
    args = ap.parse_args(argv)
    if args.dry_run:
        return 0 if dry_run() else 1
    if args.build:
        out = build_and_freeze()
        print(f"REALCANARY BUILD rows={len(out['rows'])} "
              f"sha256={out['hashes'][ROWS_PATH.name]} "
              f"stats={out['summary']['stats']}", flush=True)
        return 0
    return verify_frozen()


if __name__ == "__main__":
    raise SystemExit(main())
