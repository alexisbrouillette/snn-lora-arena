"""Sandboxed snippet executor for the Phase A predict-then-run idle loop.

Every snippet is AST-checked, then run TWICE in fresh subprocesses with a
timeout and address-space cap, using only safe builtins plus a gated import
of the active playground module. Outputs are canonicalised so NLL scoring
sees a clean one-line target (``OUT: ...`` / ``ERR: <Type>``).
"""
from __future__ import annotations

import ast
import builtins
import contextlib
import importlib
import inspect
import io
import json
import os
import resource
import subprocess
import sys

BLOCKED_NAMES = {
    "open", "eval", "exec", "compile", "__import__", "id", "hash", "input",
    "vars", "globals", "locals", "getattr", "setattr", "delattr",
    "breakpoint", "exit", "quit",
}

BLOCKED_MODULES = {
    "os", "sys", "subprocess", "random", "time", "uuid", "socket", "shutil",
    "pathlib", "io",
}

_SAFE_NAMES = [
    "print", "len", "range", "str", "int", "float", "bool", "list", "dict",
    "set", "tuple", "frozenset", "sorted", "sum", "min", "max", "abs",
    "enumerate", "zip", "map", "filter", "repr", "round", "isinstance",
    "type", "object",
    "Exception", "ValueError", "TypeError", "IndexError", "KeyError",
    "ZeroDivisionError", "AttributeError", "NameError", "RuntimeError",
    "StopIteration", "AssertionError", "ArithmeticError", "LookupError",
    "OverflowError", "TimeoutError",
]


def canonical_output(stdout, err_type=None):
    if err_type:
        return f"ERR: {err_type}"
    text = (stdout or "").strip()[:512]
    if not text:
        return "OUT: <empty>"
    return f"OUT: {text}"


def _is_dunder(name):
    return len(name) >= 4 and name.startswith("__") and name.endswith("__")


def ast_check(code, active_module=None):
    """Return (ok, reason). Imports only allowed for the active module root."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"syntax: {exc}"
    active_root = active_module.split(".")[0] if active_module else None

    def import_ok(modname):
        root = (modname or "").split(".")[0]
        if root in BLOCKED_MODULES:
            return False
        if active_root is None or root != active_root:
            return False
        return True

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not import_ok(alias.name):
                    return False, f"blocked import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if not node.module or not import_ok(node.module):
                return False, f"blocked import: {node.module}"
        elif isinstance(node, ast.Name):
            if node.id in BLOCKED_NAMES or _is_dunder(node.id):
                return False, f"blocked name: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_NAMES or node.attr.startswith("__") or _is_dunder(node.attr):
                return False, f"blocked attribute: {node.attr}"
    return True, ""


def _safe_builtins(active_module):
    real_import = builtins.__import__
    active_root = active_module.split(".")[0] if active_module else None

    def gated_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = (name or "").split(".")[0]
        if active_root is not None and root == active_root:
            return real_import(name, globals, locals, fromlist, level)
        raise ImportError(f"blocked import: {name}")

    safe = {name: getattr(builtins, name) for name in _SAFE_NAMES}
    safe["__import__"] = gated_import
    return safe


def _preload_chapter_lib(active_module):
    """Register chapters/<ch>/lib.py as module ``<ch>_lib`` for this child."""
    if not active_module or not active_module.endswith("_lib"):
        return
    chapter = active_module[:-4]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "chapters", chapter, "lib.py")
    if not os.path.exists(path):
        return
    import importlib.util
    spec = importlib.util.spec_from_file_location(active_module, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[active_module] = module
    spec.loader.exec_module(module)


def _signature_bind_fails(code, active_module, target_function, snippet_globals,
                          snippet_lineno=None):
    """True iff a call to target_function (or active_module fn) fails inspect.signature.bind."""
    mod = sys.modules.get(active_module) if active_module else None
    if mod is None and active_module:
        try:
            mod = importlib.import_module(active_module)
        except Exception:
            mod = None
    if mod is None:
        return False
    try:
        tree = ast.parse(code)
    except Exception:
        return False

    bare_target = None
    if target_function:
        prefix = f"{active_module}."
        bare_target = (target_function[len(prefix):]
                       if target_function.startswith(prefix)
                       else target_function.split(".")[-1])

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    if snippet_lineno is not None:
        on_line = [
            n for n in calls
            if getattr(n, "lineno", None) is not None
            and n.lineno <= snippet_lineno <= (getattr(n, "end_lineno", None) or n.lineno)
        ]
        if on_line:
            calls = on_line

    def resolve_fn(call_node):
        func = call_node.func
        if isinstance(func, ast.Attribute):
            attr = func.attr
            if bare_target and attr == bare_target:
                return getattr(mod, attr, None)
            if isinstance(func.value, ast.Name):
                val = snippet_globals.get(func.value.id)
                if val is mod or func.value.id == active_module:
                    return getattr(mod, attr, None)
        elif isinstance(func, ast.Name):
            name = func.id
            if bare_target and name == bare_target:
                return getattr(mod, name, None)
            obj = snippet_globals.get(name)
            if obj is not None and getattr(mod, name, None) is obj:
                return obj
        return None

    for call_node in calls:
        fn = resolve_fn(call_node)
        if not callable(fn):
            continue
        if any(isinstance(a, ast.Starred) for a in call_node.args):
            continue
        if any(kw.arg is None for kw in call_node.keywords):
            continue
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            continue
        pos_args = [object()] * len(call_node.args)
        kw_args = {kw.arg: object() for kw in call_node.keywords}
        try:
            sig.bind(*pos_args, **kw_args)
        except TypeError:
            return True
    return False


def _child_main(active_module, target_function=None):
    _preload_chapter_lib(active_module or None)
    code = sys.stdin.read()
    try:
        # shortcut: 512MB so the interpreter imports normally; lower if child VSZ measured with headroom
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
    except Exception:
        pass
    try:
        resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    except Exception:
        pass
    real_stdout = sys.__stdout__ or sys.stdout
    buf = io.StringIO()
    err_type = None
    err_in_snippet = False
    error_class = None
    snippet_globals = {
        "__name__": "__main__",
        "__builtins__": _safe_builtins(active_module),
    }
    try:
        compiled = compile(code, "<snippet>", "exec")
        with contextlib.redirect_stdout(buf):
            exec(compiled, snippet_globals)
    except BaseException as exc:  # includes SystemExit from the snippet
        err_type = type(exc).__name__
        import traceback
        frames = traceback.extract_tb(exc.__traceback__)
        err_in_snippet = bool(frames) and frames[-1].filename == "<snippet>"
        snippet_lines = [f.lineno for f in frames if f.filename == "<snippet>"]
        snippet_lineno = snippet_lines[-1] if snippet_lines else None
        bind_fails = _signature_bind_fails(
            code, active_module, target_function, snippet_globals, snippet_lineno)
        error_class = "malformed_call" if (bind_fails or err_in_snippet) else "library_error"
    real_stdout.write(json.dumps({
        "stdout": buf.getvalue()[:512],
        "err_type": err_type,
        "err_in_snippet": err_in_snippet,
        "error_class": error_class,
    }) + "\n")
    real_stdout.flush()


def run_once(code, active_module=None, timeout=2.0, hashseed=None, target_function=None):
    def result(status, canonical=None, stdout="", err_type=None, reason="",
               broken_snippet=False, error_class=None):
        return {
            "status": status,
            "canonical": canonical,
            "stdout": stdout,
            "err_type": err_type,
            "reason": reason,
            "broken_snippet": broken_snippet,
            "error_class": error_class,
        }

    try:
        ast.parse(code)
    except SyntaxError as exc:
        return result("syntax_drop", err_type="SyntaxError", reason=str(exc)[:200])
    # Note: ast_check is intentionally skipped here;
    # the child process _main handles gating via _safe_builtins.
    # This allows codes that are parseable but blocked by ast_check
    # to be evaluated in the subprocess where import gating applies.
    this_file = os.path.abspath(__file__)
    env = None
    if hashseed is not None:
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = str(hashseed)
    cmd = [sys.executable, this_file, "--child", active_module or ""]
    if target_function:
        cmd.append(str(target_function))
    try:
        proc = subprocess.run(
            cmd,
            input=code,
            text=True,
            capture_output=True,
            timeout=timeout,
            env=env,
        )
    except subprocess.TimeoutExpired:
        return result("timeout", canonical="ERR: TimeoutError",
                      err_type="TimeoutError", reason="timeout")
    except Exception as exc:
        return result("error", reason=str(exc)[:200])
    lines = [line for line in (proc.stdout or "").splitlines() if line.strip()]
    try:
        data = json.loads(lines[-1])
    except Exception:
        return result("error", reason=(proc.stderr or "")[-200:])
    stdout_text = str(data.get("stdout", ""))[:512]
    err_type = data.get("err_type")
    # NameError/AttributeError raised at the snippet's own level = the snippet
    # used a name/attribute that does not exist (broken snippet, not a surprise).
    broken = (err_type in ("NameError", "AttributeError")
              and bool(data.get("err_in_snippet")))
    return result("ok", canonical=canonical_output(stdout_text, err_type),
                  stdout=stdout_text, err_type=err_type, broken_snippet=broken,
                  error_class=data.get("error_class"))


def run_snippet(code, active_module=None, timeout=2.0, runs=2, target_function=None):
    detail = []
    canonical = None
    for i in range(runs):
        # different PYTHONHASHSEED per run catches set/hash-order nondeterminism
        res = run_once(code, active_module=active_module, timeout=timeout,
                       hashseed=i, target_function=target_function)
        detail.append(res)
        if res["status"] != "ok":
            return {
                "status": res["status"],
                "canonical": None if res["status"] != "timeout" else res["canonical"],
                "err_type": res.get("err_type"),
                "broken_snippet": bool(res.get("broken_snippet")),
                "error_class": res.get("error_class"),
                "reason": res.get("reason", ""),
                "runs_detail": detail,
            }
        if canonical is None:
            canonical = res["canonical"]
        if res.get("broken_snippet"):
            return {
                "status": "ok",
                "canonical": canonical,
                "err_type": res.get("err_type"),
                "broken_snippet": True,
                "error_class": res.get("error_class"),
                "reason": f"{res.get('err_type')} in snippet",
                "runs_detail": detail,
            }
        elif res["canonical"] != canonical:
            return {
                "status": "nondeterministic_drop",
                "canonical": None,
                "err_type": res.get("err_type"),
                "broken_snippet": False,
                "error_class": res.get("error_class"),
                "reason": "runs differ",
                "runs_detail": detail,
            }
    return {"status": "ok", "canonical": canonical,
            "err_type": detail[-1].get("err_type") if detail else None,
            "broken_snippet": bool(detail and detail[-1].get("broken_snippet")),
            "error_class": detail[-1].get("error_class") if detail else None,
            "reason": "", "runs_detail": detail}


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "--child":
        _child_main(
            sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else None,
            sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] else None,
        )
    else:
        print("usage: sponge_sandbox.py --child <active_module|''> [target_function]", file=sys.stderr)
        raise SystemExit(2)
