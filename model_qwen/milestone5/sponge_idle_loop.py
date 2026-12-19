"""Phase A round-3 predict-then-run idle loop: 8 code-only candidates
(temp ~0.95) -> fresh-context greedy prediction + entropy -> execute top 2
-> literal mutants -> score -> variant gate. Round 3 adds real chapter
libraries (importable, doc in prompt), broken-snippet / format drops,
candidate dedup + journal-AST penalty, and a deduped, concept-capped buffer.

A base model writes a short snippet plus its predicted canonical output, the
sandbox runs it twice, surprise is the per-token NLL of the actual output
given the code, and non-trivial surprises trigger explanation + variant
generation. Only gate-passing (code, canonical) pairs reach the sleep buffer;
explanations stay in the journal only.
"""
from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import inspect
import json
import os
import re
import statistics
import sys
import textwrap
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from sponge_sandbox import run_snippet  # noqa: E402
from sponge_scheduler import ConceptScheduler, LearningProgressScheduler  # noqa: E402

BASE = Path(HERE)

_STDLIB_HINTS = {
    "itertools": "chain, islice and accumulate over short literal lists",
    "collections": "Counter, defaultdict and deque on short literal data",
    "functools": "reduce, partial and lru_cache on tiny literal inputs",
    "re": "search, match and findall with a short literal pattern and string",
    "heapq": "heapify, heappush and nsmallest on a short literal list",
    "bisect": "bisect_left, bisect_right and insort on a short sorted list",
}

_CHAPTER_FALLBACK = {
    "wire_log": ["parse_line", "format_line", "checksum2", "count_valid"],
    "vault_ledger": ["balance_of", "apply_deposit", "total_balance"],
    "grid_query": ["match_row", "filter_rows", "count_matches"],
    "pack_frame": ["encode_frame", "parse_frame", "parity_of"],
}


def _chapter_targets():
    """Snake-case function names per invented chapter (lazy import, fallback)."""
    try:
        import m5_chapter_bench

        out = {}
        for chapter, splits in m5_chapter_bench.CHAPTER_SPLITS.items():
            names = []
            for split in ("train", "eval"):
                for slug in splits.get(split, []):
                    name = slug.replace("-", "_")
                    if name not in names:
                        names.append(name)
            out[chapter] = names
        return out
    except Exception:
        return {k: list(v) for k, v in _CHAPTER_FALLBACK.items()}


_PUBLIC_CACHE = {}
_CHAPTER_MOD_CACHE = {}
_CHAPTER_EXAMPLES_CACHE = None


def chapter_examples():
    """Load chapters/examples.json (chapter -> function -> {call, source})."""
    global _CHAPTER_EXAMPLES_CACHE
    if _CHAPTER_EXAMPLES_CACHE is None:
        path = BASE / "chapters" / "examples.json"
        try:
            _CHAPTER_EXAMPLES_CACHE = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            _CHAPTER_EXAMPLES_CACHE = {}
    return _CHAPTER_EXAMPLES_CACHE


def chapter_example_call(topic, target_function):
    """Return one valid example call for a chapter function, or ''."""
    if not target_function or _playground(topic).get("kind") != "chapter":
        return ""
    entry = (chapter_examples().get(topic) or {}).get(target_function)
    if isinstance(entry, dict):
        return str(entry.get("call") or "")
    return str(entry or "")


def _load_chapter_module(chapter):
    if chapter not in _CHAPTER_MOD_CACHE:
        path = BASE / "chapters" / chapter / "lib.py"
        spec = importlib.util.spec_from_file_location(f"{chapter}_lib", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _CHAPTER_MOD_CACHE[chapter] = mod
    return _CHAPTER_MOD_CACHE[chapter]


def _chapter_public_functions(chapter):
    mod = _load_chapter_module(chapter)
    return [name for name, obj in inspect.getmembers(mod, inspect.isfunction)
            if not name.startswith("_")]


def target_function_info(topic, target_function):
    """Return (signature_str, first_doc_line) for target_function via inspect."""
    if not target_function:
        return "", ""
    pg = _playground(topic)
    obj = None
    try:
        if pg.get("kind") == "chapter":
            mod = _load_chapter_module(topic)
            bare = target_function.split(".")[-1]
            obj = getattr(mod, bare, None)
        else:
            mod = importlib.import_module(pg["module"])
            bare = target_function.split(".", 1)[-1] if "." in target_function else target_function
            obj = getattr(mod, bare, None)
    except Exception:
        obj = None
    if obj is None:
        return "", ""
    sig_str = ""
    try:
        sig_str = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig_str = ""
    doc = inspect.getdoc(obj) or ""
    first_doc = doc.splitlines()[0].strip() if doc else ""
    return sig_str, first_doc


def _stdlib_public_functions(topic):
    mod = importlib.import_module(topic)
    out = []
    for name, obj in inspect.getmembers(mod):
        if name.startswith("_") or not callable(obj):
            continue
        if inspect.isclass(obj) and issubclass(obj, BaseException):
            continue
        # keep objects defined by the module itself (incl. C accelerators
        # like _bisect/_functools/_heapq), drop re-exported names
        if getattr(obj, "__module__", "") not in (topic, "_" + topic):
            continue
        out.append(f"{topic}.{name}")
    return out


def public_functions(topic):
    """Public callable functions of a playground, enumerated via inspect.

    Chapters: functions defined in chapters/<ch>/lib.py (bare names).
    Stdlib: public callables defined by the module (qualified "mod.name").
    Cross-checked against chapter slugs (_chapter_targets): the lib wins
    where they disagree (pack_frame: longest_valid_payload, not
    longest_payload). Falls back to slug targets if a lib cannot load.
    """
    if topic not in _PUBLIC_CACHE:
        funcs = None
        if (BASE / "chapters" / topic / "lib.py").exists():
            try:
                funcs = _chapter_public_functions(topic)
            except Exception:
                funcs = None
        if funcs is None:
            slug_targets = _chapter_targets().get(topic)
            if slug_targets:
                funcs = list(slug_targets)
            else:
                try:
                    funcs = _stdlib_public_functions(topic)
                except Exception:
                    funcs = [topic]
        _PUBLIC_CACHE[topic] = list(funcs)
    return list(_PUBLIC_CACHE[topic])


PLAYGROUNDS = {}
for _topic, _hint in _STDLIB_HINTS.items():
    PLAYGROUNDS[_topic] = {
        "kind": "stdlib",
        "module": _topic,
        "targets": public_functions(_topic),
        "hint": _hint,
    }
for _chapter, _targets in _chapter_targets().items():
    PLAYGROUNDS[_chapter] = {
        "kind": "chapter",
        "module": f"{_chapter}_lib",
        "targets": public_functions(_chapter),
        "hint": f"import the real {_chapter}_lib module and call one function with literal arguments: {', '.join(list(_targets)[:6])}",
    }


def chapter_doc(topic):
    """The chapter document (doc.md) for a chapter topic, or '' if none."""
    if _playground(topic).get("kind") != "chapter":
        return ""
    try:
        return (BASE / "chapters" / topic / "doc.md").read_text(
            encoding="utf-8").strip()
    except Exception:
        return ""


def playground_topics(include_chapters=False):
    topics = [t for t, pg in PLAYGROUNDS.items() if pg["kind"] == "stdlib"]
    if include_chapters:
        topics += [t for t, pg in PLAYGROUNDS.items() if pg["kind"] == "chapter"]
    return topics


def _playground(topic):
    return PLAYGROUNDS.get(topic, {
        "kind": "stdlib",
        "module": topic,
        "targets": [topic],
        "hint": str(topic),
    })


def build_code_prompt(topic, target_function=None, recent_snippets=None):
    """Call 1 prompt: write the snippet only, no predicted output.

    With `target_function` (round 4/4c), the prompt names that one function
    explicitly, includes its real signature and first docstring line (inspect),
    and optionally shows up to the last 5 snippets for that function to avoid
    duplicates.
    """
    pg = _playground(topic)
    doc_block = ""
    target_block = ""
    recent_block = ""
    if target_function:
        sig_str, first_doc = target_function_info(topic, target_function)
        if pg["kind"] == "chapter":
            display_name = f"{pg['module']}.{target_function}"
            target_block = (
                f"Target function for THIS cycle: `{display_name}`. "
                f"Your snippet MUST call exactly this function ({target_function} with "
                "literal arguments); do not call a different chapter function.\n"
            )
        else:
            display_name = target_function
            target_block = (
                f"Target function for THIS cycle: `{display_name}`. "
                f"Your snippet MUST call exactly this function; do not call a "
                f"different function from `{topic}`.\n"
            )
        if sig_str:
            target_block += f"Signature: `{display_name}{sig_str}`\n"
        if pg["kind"] == "chapter":
            ex_call = chapter_example_call(topic, target_function)
            if ex_call:
                target_block += (
                    f"Valid example call (keep this valid input structure, vary values): "
                    f"`{ex_call}`\n"
                )
        if first_doc:
            target_block += f"Doc: {first_doc}\n"
    if recent_snippets:
        shown = [s.strip() for s in list(recent_snippets)[-5:] if s and s.strip()]
        if shown:
            joined = "\n---\n".join(shown)
            recent_block = (
                "Recent snippets already written for this function (do NOT repeat them; "
                "write something different):\n"
                f"{joined}\n"
            )
    if pg["kind"] == "chapter":
        task_line = (
            f"Import the real chapter module `{pg['module']}` (one import) and "
            "call ONE of its functions with literal arguments; print the result. "
            "Pick a simple function and tiny literal arguments (1-3 items). "
            "Do NOT define your own version of any chapter function. Functions: "
            f"{', '.join(pg['targets'])}."
        )
        doc = chapter_doc(topic)
        if doc:
            doc_block = f"Chapter document (the rules for these functions):\n{doc}\n"
    else:
        task_line = f"Use one import of the module `{pg['module']}`."
    example = (
        "import itertools\n"
        "print(list(itertools.chain([1], [2], [3])))\n"
    )
    return (
        f"Write a short self-contained Python snippet about `{topic}`. Hint: {pg['hint']}.\n"
        f"{doc_block}"
        f"{target_block}"
        f"{recent_block}"
        f"{task_line}\n"
        "Requirements: at most 6 lines, literal small arguments, ONE print of a "
        "simple result, no input and no extra output.\n"
        "Output ONLY the python code, nothing else: no explanation, no predicted "
        "output, no markdown fences.\n"
        "Example (format only, different topic):\n"
        "CODE:\n"
        f"{example}"
        f"Now write yours about `{topic}`. Start with the code right after CODE:\n"
        "CODE:\n"
    )


# backward-compatible alias
build_gen_prompt = build_code_prompt


def build_predict_prompt(code):
    """Call 2 prompt (fresh context, code only): predict the canonical output.

    The string passed to the model for prediction is wrap_fn(this prompt);
    the NLL/entropy scoring context is exactly that same wrapped string.
    """
    return (
        "Here is a Python snippet:\n"
        f"CODE:\n{code}\n"
        "Predict exactly what it prints when run. Reply with exactly one line: "
        "either `OUT: <one line>` or, if it raises, `ERR: <ExceptionType>`. "
        "No other text.\n"
        "PREDICTED:\n"
    )


_CHAPTER_VARIANT_EXAMPLE = {
    "wire_log": ("import wire_log_lib\nprint(wire_log_lib.checksum2('AB', 'hi'))", "OUT: 49"),
    "vault_ledger": ("import vault_ledger_lib\nprint(vault_ledger_lib.balance_of({'bob': {'balance': 1500, 'frozen': None}}, 'bob'))", "OUT: 1500"),
    "grid_query": ("import grid_query_lib\nprint(grid_query_lib.count_matches([{'x': 2}, {'x': 3}], 'x>=3'))", "OUT: 1"),
    "pack_frame": ("import pack_frame_lib\nprint(pack_frame_lib.encode_frame('hi'))", "OUT: >>702hi31<<"),
}


def build_variant_prompt(topic, code, predicted, actual):
    pg = _playground(topic)
    chapter_block = ""
    if pg.get("kind") == "chapter":
        doc = chapter_doc(topic)
        chapter_block = (
            f"Variants must import the real `{pg['module']}` module and call one "
            "of its real functions (never define your own version). Keep variants "
            "tiny and simple (1-3 items) so each PREDICTED output is easy to "
            "compute exactly.\n"
            + (f"Chapter document:\n{doc}\n" if doc else "")
        )
    return (
        f"{chapter_block}"
        f"The snippet below about `{topic}` was predicted wrong.\n"
        f"CODE:\n{code}\n"
        f"PREDICTED:\n{predicted}\n"
        f"ACTUAL:\n{actual}\n"
        "First give a brief EXPLANATION of the mistake in at most 3 lines.\n"
        "Then give exactly 3 VARIANTS: each very simple (one import or call with "
        "literal arguments, one print), each exploring the same concept but "
        "producing a different output. Do NOT repeat the original snippet; "
        "change the literal arguments in every variant. Every variant must be "
        "self-contained: define every variable it uses with literal values.\n"
        + (f"Chapter variant example (self-contained literals):\nVARIANT 1\nCODE:\n{_CHAPTER_VARIANT_EXAMPLE[topic][0]}\nPREDICTED:\n{_CHAPTER_VARIANT_EXAMPLE[topic][1]}\n" if topic in _CHAPTER_VARIANT_EXAMPLE else "")
        + "Example of the exact format (one correct variant shown):\n"
        "EXPLANATION:\n"
        "The chain includes every item from both lists.\n"
        "VARIANT 1\n"
        "CODE:\n"
        "import itertools\n"
        "print(list(itertools.chain([7], [8, 9])))\n"
        "PREDICTED:\n"
        "OUT: [7, 8, 9]\n"
        "Now write yours in exactly this format, with 3 variants, and EVERY "
        "variant must have a PREDICTED line:\n"
        "EXPLANATION:\n"
        "<brief explanation>\n"
        "VARIANT 1\n"
        "CODE:\n"
        "<python code>\n"
        "PREDICTED:\n"
        "OUT: ...\n"
        "VARIANT 2\n"
        "CODE:\n"
        "<python code>\n"
        "PREDICTED:\n"
        "OUT: ...\n"
        "VARIANT 3\n"
        "CODE:\n"
        "<python code>\n"
        "PREDICTED:\n"
        "OUT: ...\n"
    )


_ERR_TYPE_RE = re.compile(r"[A-Za-z_][\w]*(\.[A-Za-z_][\w]*)*")


def strict_prediction(kind, rest):
    """Canonical prediction from an OUT:/ERR: payload, or None if malformed.

    Valid forms only: ``OUT: <non-empty text>`` or ``ERR: <ExceptionType>``
    where the whole rest is one dotted identifier (e.g. ``ERR: [1, 1]`` and
    ``ERR: ValueError: boom`` are format drops, not surprises).
    """
    rest = (rest or "").strip()
    if kind == "OUT":
        return f"OUT: {rest}" if rest else None
    if kind == "ERR":
        return f"ERR: {rest}" if _ERR_TYPE_RE.fullmatch(rest) else None
    return None


def _clean_code(raw):
    lines = []
    for line in (raw or "").splitlines():
        if line.strip().startswith("```"):
            continue
        lines.append(line.rstrip())
    while lines and not lines[0].strip():
        lines.pop(0)
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    lines[0] = lines[0].lstrip()
    return textwrap.dedent("\n".join(lines)).strip("\n")


def parse_snippet_prediction(text):
    if not text:
        return None, None
    code_m = re.search(r"(?i)CODE\s*:", text)
    pred_m = re.search(r"(?i)PREDICTED\s*:", text)
    if code_m and pred_m and pred_m.start() > code_m.start():
        code_raw = text[code_m.end():pred_m.start()]
        pred_raw = text[pred_m.end():]
    elif pred_m and not code_m:
        # prompt ended with CODE:, so generation starts directly with code
        code_raw = text[:pred_m.start()]
        pred_raw = text[pred_m.end():]
    elif code_m:
        code_raw = text[code_m.end():]
        pred_raw = ""
    else:
        fence_m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.IGNORECASE | re.DOTALL)
        if not fence_m:
            return None, None
        code_raw = fence_m.group(1)
        pred_raw = text[fence_m.end():]
    code = _clean_code(code_raw) or None
    predicted = None
    for line in pred_raw.splitlines():
        stripped = line.strip().strip("`").strip()
        m = re.match(r"(OUT|ERR)\s*:\s*(.*)", stripped, re.IGNORECASE)
        if not m:
            continue
        predicted = strict_prediction(m.group(1).upper(), m.group(2))
        break
    return code, predicted


def parse_code_only(text):
    """Code from a code-only generation (any PREDICTED section discarded)."""
    if not text:
        return None
    code, _predicted = parse_snippet_prediction(text)
    if code:
        return code
    # cut anything from the first PREDICTED/EXPLANATION marker line onward
    raw = text
    cut = re.search(r"(?im)^\s*(PREDICTED|EXPLANATION)\s*:", text)
    if cut:
        raw = text[:cut.start()]
    raw = _clean_code(raw)
    if not raw:
        return None
    try:
        ast.parse(raw)
    except Exception:
        return None
    return raw


def parse_prediction(text):
    """First OUT:/ERR: line in a prediction-only generation, or None."""
    if not text:
        return None
    for line in text.splitlines():
        stripped = line.strip().strip("`").strip()
        m = re.match(r"(OUT|ERR)\s*:\s*(.*)", stripped, re.IGNORECASE)
        if not m:
            continue
        return strict_prediction(m.group(1).upper(), m.group(2))
    return None


def _parse_variants_detailed(text):
    if not text:
        return "", [], 1
    variant_starts = [m.start() for m in re.finditer(r"(?i)\bVARIANT\s*\d*\b", text)]
    exp_m = re.search(r"(?i)EXPLANATION\s*:\s*", text)
    if exp_m:
        end = len(text)
        for start in variant_starts:
            if start > exp_m.end():
                end = start
                break
        explanation = text[exp_m.end():end]
    elif variant_starts:
        explanation = text[:variant_starts[0]]
    else:
        explanation = text
    explanation = re.sub(r"(?i)EXPLANATION\s*:\s*", "", explanation).strip()
    explanation = "\n".join(
        line for line in explanation.splitlines()
        if not line.strip().startswith("```")
    ).strip()[:1000]
    pairs = []
    n_sections = 0
    n_missing = 0
    for i, start in enumerate(variant_starts):
        if n_sections >= 3:
            break
        n_sections += 1
        end = variant_starts[i + 1] if i + 1 < len(variant_starts) else len(text)
        code, predicted = parse_snippet_prediction(text[start:end])
        if code is not None and predicted is not None:
            pairs.append((code, predicted))
        elif code is not None:
            n_missing += 1
    if n_sections == 0:
        n_missing = 1
    return explanation, pairs, n_missing


def parse_variants(text):
    explanation, pairs, _n_missing = _parse_variants_detailed(text)
    return explanation, pairs


def _token_counter(tree):
    # multiset: literal multiplicity counts, so same-API variants with
    # different literal inputs are not near-duplicates of tiny snippets
    from collections import Counter
    tokens = Counter()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            tokens[("name", node.id)] += 1
        elif isinstance(node, ast.Attribute):
            tokens[("attr", node.attr)] += 1
        elif isinstance(node, ast.Constant):
            tokens[("const", str(node.value))] += 1
    return tokens


def _normalized_dump(tree):
    import copy
    clone = copy.deepcopy(tree)
    for node in ast.walk(clone):
        if isinstance(node, ast.Name):
            node.id = "_"
        elif isinstance(node, ast.arg):
            node.arg = "_"
    return ast.dump(clone)


def normalized_code_key(code):
    """Normalized-AST key: Name/arg ids_blanked, constants kept (see _normalized_dump)."""
    if not code:
        return ""
    try:
        return _normalized_dump(ast.parse(code))
    except Exception:
        return code.strip()


def _match_target_expr(expr, target_set, topic, imported_mods=None):
    if isinstance(expr, ast.Call):
        expr = expr.func
    if isinstance(expr, ast.Attribute):
        # For non-call attribute references (e.g. re.RegexFlag.IGNORECASE),
        # require an imported module name when imported_mods is passed.
        if imported_mods is not None and not (
            isinstance(expr.value, ast.Name) and expr.value.id in imported_mods
        ):
            return None
        if expr.attr in target_set:
            return expr.attr
        if topic and f"{topic}.{expr.attr}" in target_set:
            return f"{topic}.{expr.attr}"
    elif isinstance(expr, ast.Name):
        if expr.id in target_set:
            return expr.id
        if topic and f"{topic}.{expr.id}" in target_set:
            return f"{topic}.{expr.id}"
    return None


def concept_function(code, topic=None, targets=None):
    """First real public function a snippet uses (call, decorator, or base class).

    Returns target name (chapter) or mod.name (stdlib) from the module's public
    function list, attributing snippet-defined helpers (e.g. @functools.cache
    def square) to the real module function. Returns None if no public function
    is referenced.
    """
    if targets is None and topic:
        targets = _playground(topic).get("targets")
    target_set = set(targets or [])
    try:
        tree = ast.parse(code or "")
    except Exception:
        return None if target_set else (topic or "?")

    imported_mods = set()
    if topic:
        imported_mods.add(topic)
        mod_name = _playground(topic).get("module")
        if mod_name:
            imported_mods.add(mod_name)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_mods.add(alias.asname or alias.name.split(".")[0])

    # Collect calls, decorators (@functools.cache), class bases, and module attributes in source order.
    refs = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            refs.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), 0, node, None))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for dec in node.decorator_list:
                refs.append((getattr(dec, "lineno", 0), getattr(dec, "col_offset", 0), 1, dec, None))
            if isinstance(node, ast.ClassDef):
                for base in node.bases:
                    refs.append((getattr(base, "lineno", 0), getattr(base, "col_offset", 0), 2, base, None))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            refs.append((getattr(node, "lineno", 0), getattr(node, "col_offset", 0), 3, node, imported_mods))
    refs.sort(key=lambda item: (item[0], item[1], item[2]))
    for _ln, _col, _prio, expr, imods in refs:
        matched = _match_target_expr(expr, target_set, topic, imported_mods=imods)
        if matched:
            return matched

    if target_set:
        return None

    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    calls.sort(key=lambda n: (getattr(n, "lineno", 0), getattr(n, "col_offset", 0)))
    for node in calls:
        func = node.func
        if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
            return f"{func.value.id}.{func.attr}"
    for node in calls:
        func = node.func
        if isinstance(func, ast.Name) and func.id not in ("print", "list", "dict", "set", "tuple"):
            return func.id
    return topic or "?"


def _concept_func_name(code, topic, targets=None):
    """concept_function normalised to scheduler names (stdlib qualified, chapter bare), or None."""
    func = concept_function(code, topic, targets)
    if not func:
        return None
    if _playground(topic).get("kind") == "stdlib" and "." not in func \
            and func not in ("print", "list", "dict", "set", "tuple"):
        func = f"{topic}.{func}"
    pub = set(targets if targets is not None else (_playground(topic).get("targets") or []))
    if pub and func not in pub:
        return None
    return func


def concept_key(code, topic, mutation_kind, targets=None):
    """Buffer concept: (called function, mutation kind); originals use kind 'original'."""
    fn = _concept_func_name(code, topic, targets) if topic else concept_function(code, topic, targets)
    return (fn, mutation_kind or "original")


def chapter_snippet_problem(code, topic, targets=None):
    """'' if a chapter snippet is usable, else why it must be dropped.

    Drops snippets defining their own chapter function (own_definition) and
    snippets that never call a real chapter function (no_chapter_call).
    """
    pg = _playground(topic)
    if pg.get("kind") != "chapter":
        return ""
    target_set = set(targets or pg.get("targets") or [])
    try:
        tree = ast.parse(code or "")
    except Exception:
        return "syntax"
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in target_set:
            return f"own_definition:{node.name}"
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in target_set:
            return ""
        if isinstance(func, ast.Attribute) and func.attr in target_set:
            return ""
    return "no_chapter_call"


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    inter = sum((a & b).values())
    union = sum((a | b).values())
    return inter / union if union else 0.0


def anti_gaming_check(code, original_code, seen_codes, targets, modules):
    try:
        tree = ast.parse(code)
    except Exception:
        return False, "syntax"
    target_set = set(targets or [])
    module_set = set(modules or [])
    ref_roots = {str(x).split(".")[0] for x in (target_set | module_set)}
    referenced = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            if any(alias.name.split(".")[0] in ref_roots for alias in node.names):
                referenced = True
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in ref_roots:
                referenced = True
        elif isinstance(node, ast.Name):
            if node.id in target_set:
                referenced = True
        elif isinstance(node, ast.Attribute):
            if node.attr in target_set:
                referenced = True
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in target_set:
                return False, "own_definition"
    if not referenced:
        return False, "no_target_ref"
    try:
        dump = ast.dump(tree)
    except Exception:
        return False, "syntax"
    candidates = []
    if original_code:
        candidates.append(original_code)
    for seen in (seen_codes or []):
        if seen and seen != original_code:
            candidates.append(seen)
    tokens = _token_counter(tree)
    for other in candidates:
        try:
            other_tree = ast.parse(other)
        except Exception:
            continue
        if ast.dump(other_tree) == dump:
            return False, "duplicate"
        if _normalized_dump(other_tree) == _normalized_dump(tree):
            return False, "near_duplicate"
        if _jaccard(tokens, _token_counter(other_tree)) > 0.9:
            return False, "near_duplicate"
    return True, ""


def mutate_code(code, max_mutants=2):
    """Literal input mutations of a snippet. Returns [(kind, new_code)].

    Kinds, in order: empty_sequence, single_element, duplicate_element,
    missing_dict_key, empty_string, negate_number, boundary_int.
    Only distinct, parseable, changed programs are returned.
    """
    import copy

    try:
        base_tree = ast.parse(code)
    except Exception:
        return []
    out = []
    seen = {code}

    def first_node(tree, types, pred):
        for node in ast.walk(tree):
            if isinstance(node, types) and pred(node):
                return node
        return None

    def apply(kind, types, pred, edit):
        if len(out) >= max_mutants:
            return
        tree = copy.deepcopy(base_tree)
        node = first_node(tree, types, pred)
        if node is None or not edit(node):
            return
        try:
            new_code = ast.unparse(tree).strip()
            ast.parse(new_code)
        except Exception:
            return
        if new_code in seen:
            return
        seen.add(new_code)
        out.append((kind, new_code))

    def is_num(n):
        return isinstance(n.value, (int, float)) and not isinstance(n.value, bool)

    transforms = [
        ("empty_sequence", (ast.List, ast.Tuple, ast.Set),
         lambda n: bool(n.elts), lambda n: setattr(n, "elts", []) or True),
        ("single_element", (ast.List, ast.Tuple),
         lambda n: len(n.elts) > 1, lambda n: setattr(n, "elts", n.elts[:1]) or True),
        ("duplicate_element", (ast.List, ast.Tuple),
         lambda n: bool(n.elts),
         lambda n: n.elts.append(copy.deepcopy(n.elts[0])) or True),
        ("missing_dict_key", (ast.Dict,),
         lambda n: bool(n.keys),
         lambda n: (n.keys.pop(0), n.values.pop(0), True)[2]),
        ("empty_string", (ast.Constant,),
         lambda n: isinstance(n.value, str) and n.value != "",
         lambda n: setattr(n, "value", "") or True),
        ("negate_number", (ast.Constant,), is_num,
         lambda n: setattr(n, "value", -n.value if n.value != 0 else -1) or True),
        ("boundary_int", (ast.Constant,),
         lambda n: isinstance(n.value, int) and not isinstance(n.value, bool),
         lambda n: setattr(n, "value", n.value + 1) or True),
    ]
    for kind, types, pred, edit in transforms:
        apply(kind, types, pred, edit)
        if len(out) >= max_mutants:
            break
    return out


def context_for_scoring(code):
    # identity-wrap scoring context; run_loop applies the same wrap_fn used
    # for the prediction call before scoring (see build_predict_prompt).
    return build_predict_prompt(code)


def write_buffer_entry(fh, code, canonical, topic, tag=None):
    row = {
        "code": code,
        "canonical_output": canonical,
        "topic": topic,
    }
    if tag:
        row["tag"] = tag
    fh.write(json.dumps(row) + "\n")
    fh.flush()


def write_probe_entry(fh, code, canonical, topic, function, mutation_kind, parent_code):
    fh.write(json.dumps({
        "code": code,
        "canonical_output": canonical,
        "topic": topic,
        "function": function,
        "mutation_kind": mutation_kind,
        "parent_code": parent_code,
    }) + "\n")
    fh.flush()


def health_summary(records, scheduler, buffer_count):
    records = list(records or [])
    per_topic = scheduler.summary() if scheduler is not None else {}
    evals = []
    for rec in records:
        topic = rec.get("topic")
        sub = rec.get("evaluations")
        if sub is None:
            # legacy flat record (round 1 format)
            if rec.get("nll") is not None or rec.get("drop"):
                ev = dict(rec)
                ev.setdefault("topic", topic)
                evals.append(ev)
        else:
            for entry in sub:
                ev = dict(entry)
                ev.setdefault("topic", topic)
                evals.append(ev)
    valid = [e for e in evals if not e.get("drop")]
    explored = {t for t, v in per_topic.items() if v.get("count", 0) > 0}
    explored |= {e.get("topic") for e in valid if e.get("topic")}

    def mean_nll(items):
        vals = [float(e["nll"]) for e in items if e.get("nll") is not None]
        return (sum(vals) / len(vals)) if vals else None

    exact = [e for e in valid if e.get("exact_match")]
    nonexact = [e for e in valid if not e.get("exact_match")]
    gate_ran = sum(1 for e in evals if (e.get("gate") or {}).get("ran"))
    gate_passed = sum(1 for e in evals if (e.get("gate") or {}).get("passed"))
    drops = {}
    for ev in evals:
        drop = ev.get("drop")
        if drop:
            drops[drop] = drops.get(drop, 0) + 1
    return {
        "topics_explored": sorted(explored),
        "per_topic": per_topic,
        "valid": len(valid),
        "nonexact": len(nonexact),
        "nonexact_rate": (len(nonexact) / len(valid)) if valid else 0.0,
        "nll_exact_mean": mean_nll(exact),
        "nll_nonexact_mean": mean_nll(nonexact),
        "gate": {
            "ran": gate_ran,
            "passed": gate_passed,
            "pass_rate": (gate_passed / gate_ran) if gate_ran else 0.0,
        },
        "drops": drops,
        "buffer_entries": int(buffer_count) if buffer_count is not None else 0,
    }


def append_health_md(path, health):
    path = Path(path)
    if str(path.parent):
        path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "",
        "HEALTH "
        f"topics_explored={','.join(health.get('topics_explored', [])) or '-'} "
        f"buffer_entries={health.get('buffer_entries', 0)}",
        f"valid={health.get('valid')} nonexact={health.get('nonexact')} "
        f"nonexact_rate={health.get('nonexact_rate')}",
        f"nll_exact_mean={health.get('nll_exact_mean')} "
        f"nll_nonexact_mean={health.get('nll_nonexact_mean')}",
        "gate: "
        f"ran={health.get('gate', {}).get('ran', 0)} "
        f"passed={health.get('gate', {}).get('passed', 0)} "
        f"pass_rate={health.get('gate', {}).get('pass_rate', 0.0)}",
        "drops: " + " ".join(f"{k}={v}" for k, v in sorted((health.get("drops") or {}).items())),
    ]
    for topic, info in sorted((health.get("per_topic") or {}).items()):
        lines.append(
            f"  {topic}: count={info.get('count')} "
            f"rolling_mean={info.get('rolling_mean')} "
            f"delta={info.get('delta')} class={info.get('class')}"
        )
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def load_model(model_id, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    dtype = torch.float16 if use_cuda else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    try:
        model = model.to(device)
    except Exception:
        pass
    model.eval()
    return model, tok


def _truncate_after_prediction(text):
    m = re.search(r"(?im)^.*?(?:OUT\s*:.*|ERR\s*:.*)$", text)
    pred_m = re.search(r"(?i)PREDICTED\s*:", text)
    if not pred_m or not m or m.start() < pred_m.end():
        return text
    return text[:m.end() + 1]


def _wrap_chat(tok, prompt):
    if "<|im_start|>" in prompt:
        return prompt
    fn = getattr(tok, "apply_chat_template", None)
    if fn is None:
        return prompt
    msgs = [
        {"role": "system", "content": "Follow the requested format exactly. No extra explanation."},
        {"role": "user", "content": prompt},
    ]
    try:
        return fn(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        try:
            return fn(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            return prompt
    except Exception:
        return prompt


def _decode_generated(tok, ids, stop_after_first_prediction=False):
    text = tok.decode(ids, skip_special_tokens=True)
    if "<think>" in text:
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    if stop_after_first_prediction:
        text = _truncate_after_prediction(text)
    return text


def real_generate_batch(model, tok, device, prompts, max_new_tokens, temperature,
                        stop_after_first_prediction=False):
    """Batched generation: single prefill + num_return_sequences for identical
    sampled prompts, else left-padded batch generation with attention_mask."""
    import torch

    if not prompts:
        return []
    wrapped = [_wrap_chat(tok, p) for p in prompts]
    temp = float(temperature) if temperature else 0.0
    pad_id = tok.pad_token_id if getattr(tok, "pad_token_id", None) is not None else tok.eos_token_id
    kwargs = {
        "max_new_tokens": int(max_new_tokens),
        "pad_token_id": pad_id,
    }
    if temp > 0:
        kwargs.update(do_sample=True, temperature=temp, top_p=0.9)
    else:
        kwargs.update(do_sample=False)

    if len(wrapped) > 1 and temp > 0 and len(set(wrapped)) == 1:
        inputs = tok(wrapped[0], return_tensors="pt")
        input_ids = inputs["input_ids"].to(device)
        attn = inputs.get("attention_mask")
        if attn is not None:
            kwargs["attention_mask"] = attn.to(device)
        with torch.no_grad():
            out = model.generate(
                input_ids=input_ids,
                num_return_sequences=len(wrapped),
                **kwargs,
            )
        prompt_len = input_ids.shape[1]
        return [
            _decode_generated(tok, out[i][prompt_len:], stop_after_first_prediction)
            for i in range(len(wrapped))
        ]

    prev_side = getattr(tok, "padding_side", "right")
    tok.padding_side = "left"
    try:
        inputs = tok(wrapped, return_tensors="pt", padding=True)
    finally:
        tok.padding_side = prev_side
    input_ids = inputs["input_ids"].to(device)
    attn = inputs.get("attention_mask")
    if attn is not None:
        kwargs["attention_mask"] = attn.to(device)
    with torch.no_grad():
        out = model.generate(input_ids=input_ids, **kwargs)
    prompt_len = input_ids.shape[1]
    return [
        _decode_generated(tok, out[i][prompt_len:], stop_after_first_prediction)
        for i in range(len(wrapped))
    ]


def real_generate(model, tok, device, prompt, max_new_tokens, temperature,
                  stop_after_first_prediction=False):
    return real_generate_batch(
        model, tok, device, [prompt], max_new_tokens, temperature,
        stop_after_first_prediction=stop_after_first_prediction,
    )[0]


def _target_token_stats(model, tok, device, context, target):
    """(mean NLL, mean entropy) over the target tokens given the context.

    Token boundary is exact when the tokenizer provides offset mapping
    (target tokens are those starting at or after len(context)); falls back
    to the separate-encode length method otherwise.
    """
    import torch

    full_text = context + target
    start_idx = None
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offset_mapping = enc.get("offset_mapping")
    except Exception:
        enc = tok(full_text, add_special_tokens=False)
        offset_mapping = None
    ids = enc["input_ids"]
    if offset_mapping:
        cands = [j for j, (a, _b) in enumerate(offset_mapping) if a >= len(context)]
        if cands:
            start_idx = cands[0]
    if start_idx is None:
        target_ids = tok(target, add_special_tokens=False)["input_ids"]
        if not target_ids or not ids or len(target_ids) > len(ids):
            return 0.0, 0.0
        start_idx = len(ids) - len(target_ids)
    if start_idx <= 0 or start_idx >= len(ids):
        return 0.0, 0.0
    input_ids = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits[0]
    log_probs = torch.log_softmax(logits[:-1].float(), dim=-1)
    probs = log_probs.exp()
    entropies = -(probs * log_probs).sum(dim=-1)
    targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
    token_lp = log_probs[torch.arange(len(targets), device=device), targets]
    sel_lp = token_lp[start_idx - 1:]
    sel_ent = entropies[start_idx - 1:]
    if sel_lp.numel() == 0:
        return 0.0, 0.0
    return float(-sel_lp.mean().item()), float(sel_ent.mean().item())


def per_token_nll(model, tok, device, context, target):
    nll, _ent = _target_token_stats(model, tok, device, context, target)
    return nll


def prediction_entropy(model, tok, device, context, target):
    """Mean per-token entropy of the model's distribution along `target`."""
    _nll, ent = _target_token_stats(model, tok, device, context, target)
    return ent


def _call_sandbox(sandbox_fn, code, module, target_function=None):
    if target_function is not None:
        try:
            return sandbox_fn(code, module, target_function=target_function)
        except TypeError:
            pass
    try:
        return sandbox_fn(code, module)
    except TypeError:
        return sandbox_fn(code)


def _sandbox_fields(res):
    if isinstance(res, dict):
        return (res.get("status"), res.get("canonical"), res.get("reason", ""),
                bool(res.get("broken_snippet")), res.get("error_class"))
    return (getattr(res, "status", None), getattr(res, "canonical", None),
            getattr(res, "reason", ""), bool(getattr(res, "broken_snippet", False)),
            getattr(res, "error_class", None))


def run_variant_gate(topic, code, predicted, actual, generate_fn, sandbox_fn,
                     targets, modules, module=None, wrap_fn=None,
                     variant_max_new_tokens=340, variant_temperature=0.4,
                     max_mutants=7, predict_max_new_tokens=48,
                     generate_batch_fn=None):
    """Round-4b mutation gate (measurement only): variants come from the
    input-mutation engine. Sandbox pre-check drops broken/error/same_output
    mutants first; surviving output-changing mutants are predicted in one
    batched call when generate_batch_fn is provided. Passes with >=2 exact."""
    if wrap_fn is None:
        wrap_fn = lambda p: p  # noqa: E731
    gate = {"ran": True, "passed": False, "reason": "", "n_valid": 0,
            "n_exact": 0, "retries": 0, "mode": "mutation"}
    mutants = mutate_code(code, max_mutants)
    if not mutants:
        gate["reason"] = "no_mutants"
        return gate, [], ""
    seen_keys = {normalized_code_key(code)}
    surviving = []
    reasons = []
    for _mkind, mcode in mutants:
        key = normalized_code_key(mcode)
        if key in seen_keys:
            reasons.append("duplicate")
            continue
        seen_keys.add(key)
        # sandbox pre-check: drop variants that error or produce the same output
        vstatus, vactual, _vreason, vbroken, _verr_class = _sandbox_fields(
            _call_sandbox(sandbox_fn, mcode, module))
        if vbroken:
            reasons.append("broken_snippet_drop")
            continue
        if vstatus != "ok":
            reasons.append(str(vstatus))
            continue
        if vactual == actual:
            reasons.append("same_output")
            continue
        surviving.append((mcode, vactual))
    passing = []
    if surviving:
        prompts = [wrap_fn(build_predict_prompt(mc)) for mc, _va in surviving]
        if generate_batch_fn is not None:
            raw_preds = generate_batch_fn(prompts, predict_max_new_tokens, 0)
            for (mcode, vactual), praw in zip(surviving, raw_preds):
                if len(passing) >= 2:
                    break
                vpredicted = parse_prediction(praw)
                if vpredicted is None:
                    reasons.append("format_drop")
                    continue
                gate["n_valid"] += 1
                if vpredicted == vactual:
                    passing.append((mcode, vactual))
                else:
                    reasons.append("mispredicted")
        else:
            for (mcode, vactual), prompt in zip(surviving, prompts):
                if len(passing) >= 2:
                    break
                praw = generate_fn(prompt, predict_max_new_tokens, 0)
                vpredicted = parse_prediction(praw)
                if vpredicted is None:
                    reasons.append("format_drop")
                    continue
                gate["n_valid"] += 1
                if vpredicted == vactual:
                    passing.append((mcode, vactual))
                else:
                    reasons.append("mispredicted")
    gate["n_exact"] = len(passing)
    if len(passing) >= 2:
        gate["passed"] = True
        gate["reason"] = "pass"
    else:
        gate["reason"] = ";".join(reasons) or "insufficient"
    return gate, passing, ""


def run_loop(cycles=25, topics=None, include_chapters=False, seed=0,
             generate_fn=None, score_fn=None, sandbox_fn=run_snippet,
             entropy_fn=None, wrap_fn=None,
             journal_path=None, buffer_path=None, journal_md_path=None,
             probe_path=None, generate_batch_fn=None,
             resume=False, nll_threshold=1.0,
             code_max_new_tokens=140, predict_max_new_tokens=48,
             variant_max_new_tokens=340, temperature=0.95, model=None,
             tok=None, device="cuda",
             n_candidates=8, n_execute=2, n_mutants=2):
    """Round-4b cycle: batched code-only candidates (temp ~0.95) -> batched
    fresh-context greedy predictions + entropy -> execute top-`n_execute` ->
    output-changing literal mutants (batched predictions) -> direct buffer
    admission for non-exact originals/mutants + held-out probe per admitted
    concept -> mutation gate as measurement only.
    """
    if journal_path is None:
        journal_path = BASE / "runs" / "phase_a_journal.jsonl"
    if buffer_path is None:
        buffer_path = BASE / "runs" / "phase_a_buffer.jsonl"
    if journal_md_path is None:
        journal_md_path = BASE / "docs" / "phase_a_journal.md"
    journal_path = Path(journal_path)
    buffer_path = Path(buffer_path)
    journal_md_path = Path(journal_md_path)
    if probe_path is None:
        probe_path = buffer_path.parent / "phase_b_probes.jsonl"
    probe_path = Path(probe_path)

    if wrap_fn is None:
        if generate_fn is None and generate_batch_fn is None and model is not None and tok is not None:
            wrap_fn = lambda p: _wrap_chat(tok, p)  # noqa: E731
        else:
            wrap_fn = lambda p: p  # noqa: E731
    if generate_fn is None:
        if generate_batch_fn is not None:
            generate_fn = lambda prompt, mx, temp: generate_batch_fn([prompt], mx, temp)[0]  # noqa: E731
        else:
            if model is None or tok is None:
                raise ValueError("generate_fn or model/tok required")
            generate_fn = lambda prompt, mx, temp: real_generate(  # noqa: E731
                model, tok, device, prompt, mx, temp,
                stop_after_first_prediction=("VARIANT" not in prompt))
            generate_batch_fn = lambda prompts, mx, temp: real_generate_batch(  # noqa: E731
                model, tok, device, prompts, mx, temp,
                stop_after_first_prediction=True)
    if score_fn is None:
        if model is None or tok is None:
            raise ValueError("score_fn or model/tok required")
        score_fn = lambda context, target: per_token_nll(model, tok, device, context, target)  # noqa: E731
    if entropy_fn is None:
        if model is not None and tok is not None:
            entropy_fn = lambda context, target: prediction_entropy(model, tok, device, context, target)  # noqa: E731
        else:
            entropy_fn = lambda context, target: 0.0  # noqa: E731

    if topics is None:
        topic_list = playground_topics(include_chapters)
    elif isinstance(topics, str):
        topic_list = [t.strip() for t in topics.split(",") if t.strip()]
    else:
        topic_list = list(topics)

    scheduler = LearningProgressScheduler(topic_list, seed=seed)
    concept_scheduler = ConceptScheduler(
        topic_list, {t: public_functions(t) for t in topic_list}, seed=seed)
    records = []
    start = 0
    buffer_count = 0
    if resume and journal_path.exists():
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            records.append(rec)
            for ev in rec.get("evaluations") or []:
                if (ev.get("role") == "original" and ev.get("nll") is not None
                        and not ev.get("drop") and rec.get("topic")):
                    scheduler.record(rec["topic"], float(ev["nll"]))
            if rec.get("nll") is not None and not rec.get("drop") and rec.get("topic"):
                scheduler.record(rec["topic"], float(rec["nll"]))  # legacy flat
        start = len(records)
    if resume and buffer_path.exists():
        buffer_count = sum(
            1 for line in buffer_path.read_text(encoding="utf-8").splitlines() if line.strip()
        )
    # Round-3/4c state: normalized ASTs already in the journal (per topic),
    # recent snippets per (topic, func), and buffer/signature state, rebuilt
    # from loaded records/entries when resuming.
    journal_ast_by_topic = {}
    recent_snippets_by_func = {}
    recent_keys_by_func = {}

    def _remember_snippet(rtopic, rcode, rtargets=None):
        if not rtopic or not rcode:
            return
        rfn = _concept_func_name(rcode, rtopic, rtargets)
        if not rfn:
            return
        rkey = normalized_code_key(rcode)
        pair = (rtopic, rfn)
        seen_r = recent_keys_by_func.setdefault(pair, set())
        if rkey in seen_r:
            return
        seen_r.add(rkey)
        recent_snippets_by_func.setdefault(pair, []).append(rcode)

    for rec in records:
        rtopic = rec.get("topic")
        rtargets = _playground(rtopic).get("targets") if rtopic else None
        keys = journal_ast_by_topic.setdefault(rtopic, set())
        for cand in rec.get("candidates") or []:
            if cand.get("code"):
                keys.add(normalized_code_key(cand["code"]))
                _remember_snippet(rtopic, cand["code"], rtargets)
        for ev in rec.get("evaluations") or []:
            if ev.get("code"):
                keys.add(normalized_code_key(ev["code"]))
                _remember_snippet(rtopic, ev["code"], rtargets)
    buffer_seen = set()
    buffer_by_func = {}
    sig_by_func = {}
    admitted_concepts = set()
    if resume and buffer_path.exists():
        for line in buffer_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except Exception:
                continue
            buffer_seen.add(normalized_code_key(entry.get("code", "")))
            etopic = entry.get("topic")
            efunc = _concept_func_name(entry.get("code", ""), etopic)
            if not efunc:
                continue
            buffer_by_func[(etopic, efunc)] = buffer_by_func.get((etopic, efunc), 0) + 1
            if entry.get("tag") == "signature":
                sig_by_func[(etopic, efunc)] = sig_by_func.get((etopic, efunc), 0) + 1
            admitted_concepts.add((etopic, efunc))
    probe_seen = set()
    probe_concepts = set()
    probe_count = 0
    if resume and probe_path.exists():
        for line in probe_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                pentry = json.loads(line)
            except Exception:
                continue
            probe_seen.add(normalized_code_key(pentry.get("code", "")))
            ptopic = pentry.get("topic")
            pfunc = pentry.get("function") or _concept_func_name(pentry.get("code", ""), ptopic)
            if pfunc:
                probe_concepts.add((ptopic, pfunc))
            probe_count += 1
    # Round-4 concept scheduler state, rebuilt from loaded records/buffer.
    for (_etopic, _efunc), _n in buffer_by_func.items():
        for _ in range(_n):
            concept_scheduler.record_buffer(_efunc, "original")
    for _rec in records:
        _topic = _rec.get("topic")
        if not _topic:
            continue
        concept_scheduler.topic_visits[_topic] = \
            concept_scheduler.topic_visits.get(_topic, 0) + 1
        if _rec.get("target_function"):
            _pair = (_topic, _rec["target_function"])
            concept_scheduler.attempts[_pair] = \
                concept_scheduler.attempts.get(_pair, 0) + 1
        for _ev in _rec.get("evaluations") or []:
            if _ev.get("drop") or not _ev.get("code"):
                continue
            _func = _concept_func_name(
                _ev["code"], _topic, _playground(_topic).get("targets"))
            if not _func:
                continue
            concept_scheduler.record(
                _topic, _func,
                float(_ev["nll"]) if _ev.get("role") == "original"
                and _ev.get("nll") is not None else None)

    for path in (journal_path, buffer_path, journal_md_path, probe_path):
        if str(path.parent):
            path.parent.mkdir(parents=True, exist_ok=True)
    if not resume:
        for path in (journal_path, buffer_path, journal_md_path, probe_path):
            path.write_text("", encoding="utf-8")

    def empty_gate():
        return {"ran": False, "passed": False, "reason": "not_run",
                "n_valid": 0, "n_exact": 0, "retries": 0}

    def surprise_threshold(topic):
        prior_topic = list(scheduler.history.get(topic, []))
        if len(prior_topic) >= 3:
            return statistics.median(prior_topic), "topic_median"
        prior_all = [v for vals in scheduler.history.values() for v in vals]
        if prior_all:
            return statistics.median(prior_all), "global_median"
        return nll_threshold, "fixed_fallback"

    def batch_predict(prompts, mx, temp):
        if not prompts:
            return []
        if generate_batch_fn is not None:
            return list(generate_batch_fn(prompts, mx, temp))
        return [generate_fn(p, mx, temp) for p in prompts]

    with journal_path.open("a", encoding="utf-8") as journal_fh, \
            buffer_path.open("a", encoding="utf-8") as buffer_fh, \
            journal_md_path.open("a", encoding="utf-8") as md_fh, \
            probe_path.open("a", encoding="utf-8") as probe_fh:

        def emit(rec):
            rec["buffer_count"] = buffer_count
            rec["probe_count"] = probe_count
            records.append(rec)
            journal_fh.write(json.dumps(rec) + "\n")
            journal_fh.flush()
            valid = [e for e in rec["evaluations"] if not e.get("drop")]
            nonexact = [e for e in valid if not e.get("exact_match")]
            gates_passed = sum(1 for e in rec["evaluations"] if e["gate"]["passed"])
            md_fh.write(
                f"- cycle {rec['cycle']} topic={rec['topic']} "
                f"valid={len(valid)} nonexact={len(nonexact)} "
                f"gate_passed={gates_passed} buffer={buffer_count} probes={probe_count}\n"
            )
            md_fh.flush()
            if rec["cycle"] % 5 == 0:
                append_health_md(
                    journal_md_path,
                    health_summary(records, scheduler, buffer_count),
                )

        def try_write_buffer(code, canonical, mutation_kind, tag=None):
            """Write if normalized code is new (not in buffer or probes), calls a real
            public function, per-function cap (3) allows it, and signature-tagged
            entries are capped at 1 per function."""
            nonlocal buffer_count
            key = normalized_code_key(code)
            if key in buffer_seen or key in probe_seen:
                return False
            func = _concept_func_name(code, topic, pg.get("targets"))
            if not func:
                return False
            fkey = (topic, func)
            if buffer_by_func.get(fkey, 0) >= 3:
                return False
            if tag == "signature" and sig_by_func.get(fkey, 0) >= 1:
                return False
            write_buffer_entry(buffer_fh, code, canonical, topic, tag=tag)
            buffer_seen.add(key)
            buffer_by_func[fkey] = buffer_by_func.get(fkey, 0) + 1
            if tag == "signature":
                sig_by_func[fkey] = sig_by_func.get(fkey, 0) + 1
            admitted_concepts.add(fkey)
            concept_scheduler.record_buffer(func, mutation_kind or "original")
            buffer_count += 1
            return True

        def try_write_probe(code, canonical, mutation_kind, parent_code,
                            error_class=None, suspect_misuse=False):
            """Hold out a mutant as a Phase B probe (never enters buffer; excludes
            malformed_call, suspect_misuse, and snippets without a public function)."""
            nonlocal probe_count
            if error_class == "malformed_call" or suspect_misuse:
                return False
            key = normalized_code_key(code)
            if key in probe_seen or key in buffer_seen:
                return False
            func = _concept_func_name(code, topic, pg.get("targets"))
            if not func:
                return False
            write_probe_entry(probe_fh, code, canonical, topic, func,
                              mutation_kind or "mutation", parent_code)
            probe_seen.add(key)
            probe_concepts.add((topic, func))
            probe_count += 1
            return True

        for i in range(start, cycles):
            cycle_t0 = time.monotonic()
            topic, target_function = concept_scheduler.choose()
            print(f"STEP {i + 1}/{cycles} {topic} {target_function}", flush=True)
            pg = _playground(topic)
            rec = {
                "cycle": i + 1,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "topic": topic,
                "target_function": target_function,
                "kind": pg["kind"],
                "candidates": [],
                "evaluations": [],
                "buffer_count": buffer_count,
                "probe_count": probe_count,
            }

            def _make_ev(code, predicted, role, mutation_kind=None,
                         parent_code=None, entropy=None, error_class=None):
                return {
                    "role": role,
                    "mutation_kind": mutation_kind,
                    "parent_code": parent_code,
                    "code": code,
                    "predicted": predicted,
                    "actual": None,
                    "error_class": error_class,
                    "suspect_misuse": False,
                    "nll": None,
                    "entropy": entropy,
                    "exact_match": False,
                    "drop": None,
                    "drop_reason": "",
                    "gate": empty_gate(),
                    "explanation": "",
                    "surprise_threshold": None,
                    "gate_mode": None,
                    "admitted_to_buffer": False,
                    "probe_held_out": False,
                }

            def _score_and_gate(ev, actual, admit_now=False):
                code = ev["code"]
                predicted = ev["predicted"]
                role = ev["role"]
                ctx = wrap_fn(build_predict_prompt(code))
                nll = float(score_fn(ctx, actual))
                exact = (predicted == actual)
                threshold, gate_mode = surprise_threshold(topic)
                ev["actual"] = actual
                ev["nll"] = nll
                ev["exact_match"] = exact
                ev["surprise_threshold"] = threshold
                ev["gate_mode"] = gate_mode
                if role == "original":
                    scheduler.record(topic, nll)
                fn_name = _concept_func_name(code, topic, pg.get("targets"))
                if fn_name:
                    concept_scheduler.record(
                        topic, fn_name,
                        nll if role == "original" else None)
                if admit_now and not exact:
                    tag = "signature" if ev.get("error_class") == "malformed_call" else None
                    ev["admitted_to_buffer"] = try_write_buffer(
                        code, actual, ev["mutation_kind"] if role == "mutation" else "original",
                        tag=tag)
                if not exact and nll > threshold:
                    targets = pg.get("targets") or [topic]
                    modules = [pg["module"]] if pg.get("module") else []
                    gate, _passing, explanation = run_variant_gate(
                        topic, code, predicted, actual,
                        generate_fn, sandbox_fn, targets, modules,
                        module=pg.get("module"), wrap_fn=wrap_fn,
                        variant_max_new_tokens=variant_max_new_tokens,
                        variant_temperature=min(temperature, 0.4),
                        predict_max_new_tokens=predict_max_new_tokens,
                        generate_batch_fn=generate_batch_fn,
                    )
                    ev["gate"] = gate
                    ev["explanation"] = explanation
                return ev

            def evaluate(code, predicted, role, mutation_kind=None,
                         parent_code=None, entropy=None):
                ev = _make_ev(code, predicted, role, mutation_kind=mutation_kind,
                              parent_code=parent_code, entropy=entropy)
                problem = chapter_snippet_problem(code, topic)
                if problem:
                    ev["drop"] = ("own_def_drop" if problem.startswith("own_definition")
                                  else "no_chapter_call_drop")
                    ev["drop_reason"] = problem
                    return ev
                status, canonical, reason, broken, err_class = _sandbox_fields(
                    _call_sandbox(sandbox_fn, code, pg.get("module"),
                                  target_function=target_function))
                ev["error_class"] = err_class
                if broken:
                    ev["drop"] = "broken_snippet_drop"
                    ev["actual"] = canonical
                    ev["drop_reason"] = reason or "NameError/AttributeError in snippet"
                    return ev
                if status != "ok":
                    ev["drop"] = status
                    ev["actual"] = canonical
                    ev["drop_reason"] = reason or ""
                    return ev
                if pg.get("targets") and _concept_func_name(code, topic, pg.get("targets")) is None:
                    ev["drop"] = "no_public_function_drop"
                    ev["actual"] = canonical
                    ev["drop_reason"] = "no_public_function"
                    return ev
                defer_err_admit = (
                    role == "original"
                    and n_mutants > 0
                    and canonical.startswith("ERR:")
                    and ev.get("error_class") != "malformed_call"
                )
                return _score_and_gate(ev, canonical, admit_now=(role == "original" and not defer_err_admit))

            # 1) candidates: code-only generation (batched when generate_batch_fn
            #    is set), dedup + regenerate duplicates once, fresh-context
            #    greedy prediction (batched), predicted-output entropy.
            recent_for_target = list(
                recent_snippets_by_func.get((topic, target_function), []))[-5:]
            code_prompt = wrap_fn(build_code_prompt(
                topic, target_function, recent_snippets=recent_for_target))

            def gen_candidate_code(temp=None, prompt_override=None):
                raw = generate_fn(code_prompt if prompt_override is None else prompt_override,
                                  code_max_new_tokens,
                                  temperature if temp is None else temp)
                return parse_code_only(raw)

            def candidate_problem(cand_code):
                if not cand_code:
                    return "parse_drop", ""
                try:
                    ast.parse(cand_code)
                except Exception:
                    return "syntax_drop", ""
                problem = chapter_snippet_problem(cand_code, topic)
                if problem:
                    return ("own_def_drop" if problem.startswith("own_definition")
                            else "no_chapter_call_drop"), problem
                return "", normalized_code_key(cand_code)

            seen_keys = set()
            seen_codes_cycle = []
            if generate_batch_fn is not None:
                raw_codes = list(generate_batch_fn(
                    [code_prompt] * n_candidates, code_max_new_tokens, temperature))
                entries = []
                dup_indices = []
                entry_keys = {}
                for c, raw in enumerate(raw_codes):
                    code = parse_code_only(raw)
                    entry = {"index": c, "code": code, "status": "parse_drop",
                             "predicted": None, "entropy": None, "selected": False,
                             "journal_match": False, "adjusted_entropy": None,
                             "regenerated": False}
                    status, key = candidate_problem(code)
                    if status and status != "parse_drop":
                        entry["status"] = status
                    elif code:
                        if key in seen_keys:
                            entry["regenerated"] = True
                            dup_indices.append(c)
                        else:
                            seen_keys.add(key)
                            seen_codes_cycle.append(code)
                            entry_keys[c] = key
                    entries.append(entry)
                if dup_indices:
                    regen_recent = (recent_for_target + seen_codes_cycle)[-5:]
                    regen_prompt = wrap_fn(build_code_prompt(
                        topic, target_function, recent_snippets=regen_recent))
                    raw_regens = list(generate_batch_fn(
                        [regen_prompt] * len(dup_indices), code_max_new_tokens,
                        max(temperature, 1.2)))
                    for c, raw2 in zip(dup_indices, raw_regens):
                        entry = entries[c]
                        code2 = parse_code_only(raw2)
                        status2, key2 = candidate_problem(code2)
                        if code2 and not status2 and key2 not in seen_keys:
                            seen_keys.add(key2)
                            seen_codes_cycle.append(code2)
                            entry["code"] = code2
                            entry_keys[c] = key2
                        else:
                            entry["status"] = "duplicate_drop"
                            entry["code"] = code2 or entry["code"]
                to_predict = [(c, entries[c], entry_keys[c])
                              for c in range(len(entries)) if c in entry_keys]
                pred_prompts = [wrap_fn(build_predict_prompt(e["code"]))
                                for _c, e, _k in to_predict]
                raw_preds = batch_predict(pred_prompts, predict_max_new_tokens, 0)
                for (_c, entry, key), praw in zip(to_predict, raw_preds):
                    predicted = parse_prediction(praw)
                    if predicted is None:
                        entry["status"] = "format_drop"
                    else:
                        ctx = wrap_fn(build_predict_prompt(entry["code"]))
                        entry["predicted"] = predicted
                        entry["entropy"] = float(entropy_fn(ctx, predicted))
                        entry["journal_match"] = key in journal_ast_by_topic.get(topic, set())
                        entry["adjusted_entropy"] = (
                            entry["entropy"] - 1.0 if entry["journal_match"]
                            else entry["entropy"])
                        entry["status"] = "scored"
                rec["candidates"].extend(entries)
            else:
                for c in range(n_candidates):
                    code = gen_candidate_code()
                    entry = {"index": c, "code": code, "status": "parse_drop",
                             "predicted": None, "entropy": None, "selected": False,
                             "journal_match": False, "adjusted_entropy": None,
                             "regenerated": False}
                    status, key = candidate_problem(code)
                    if status and status != "parse_drop":
                        entry["status"] = status
                    elif code:
                        if key in seen_keys:
                            entry["regenerated"] = True
                            # hotter regen breaks favourite-snippet lock-in (smoke: same-temp regen repeated the doc example)
                            regen_recent = (recent_for_target + seen_codes_cycle)[-5:]
                            regen_prompt = wrap_fn(build_code_prompt(
                                topic, target_function, recent_snippets=regen_recent))
                            code2 = gen_candidate_code(max(temperature, 1.2), regen_prompt)
                            status2, key2 = candidate_problem(code2)
                            if code2 and not status2 and key2 not in seen_keys:
                                code, key = code2, key2
                                entry["code"] = code2
                            else:
                                entry["status"] = "duplicate_drop"
                                entry["code"] = code2 or code
                                code = None
                        if code:
                            seen_keys.add(key)
                            seen_codes_cycle.append(code)
                            entry["code"] = code
                            praw = generate_fn(wrap_fn(build_predict_prompt(code)),
                                               predict_max_new_tokens, 0)
                            predicted = parse_prediction(praw)
                            if predicted is None:
                                entry["status"] = "format_drop"
                            else:
                                ctx = wrap_fn(build_predict_prompt(code))
                                entry["predicted"] = predicted
                                entry["entropy"] = float(entropy_fn(ctx, predicted))
                                entry["journal_match"] = key in journal_ast_by_topic.get(topic, set())
                                entry["adjusted_entropy"] = (
                                    entry["entropy"] - 1.0 if entry["journal_match"]
                                    else entry["entropy"])
                                entry["status"] = "scored"
                    rec["candidates"].append(entry)
            ranked = sorted(
                (e for e in rec["candidates"] if e["entropy"] is not None),
                key=lambda e: -e["adjusted_entropy"],
            )
            print(f"SUBSTEP cycle {i + 1} scored={len(ranked)}", flush=True)

            # 2) execute top-N by (penalised) entropy, backfilling past drops
            #    until n_execute valid originals; 3) output-changing mutants
            #    (sandbox pre-check + batched predictions + probe holdout + admission)
            valid_originals = []
            for entry in ranked:
                if len(valid_originals) >= n_execute:
                    break
                entry["selected"] = True
                ev = evaluate(entry["code"], entry["predicted"], "original",
                              entropy=entry["entropy"])
                rec["evaluations"].append(ev)
                if not ev["drop"]:
                    valid_originals.append(ev)
            selected = [e for e in rec["candidates"] if e["selected"]]
            print(f"SUBSTEP cycle {i + 1} selected={[e['index'] for e in selected]}", flush=True)

            if n_mutants > 0 and valid_originals:
                surviving_mutants = []
                parent_unused_mutants = {}
                for parent in valid_originals:
                    all_muts = mutate_code(parent["code"], max(n_mutants, 7))
                    non_same_count = 0
                    used_idx = 0
                    mut_total = 0
                    mut_same_err = 0
                    parent_is_err = (parent.get("actual") or "").startswith("ERR:")
                    for idx, (mkind, mcode) in enumerate(all_muts):
                        if non_same_count >= n_mutants:
                            break
                        used_idx = idx + 1
                        mut_total += 1
                        problem = chapter_snippet_problem(mcode, topic)
                        if problem:
                            mev = _make_ev(mcode, None, "mutation",
                                           mutation_kind=mkind,
                                           parent_code=parent["code"])
                            mev["drop"] = ("own_def_drop" if problem.startswith("own_definition")
                                           else "no_chapter_call_drop")
                            mev["drop_reason"] = problem
                            rec["evaluations"].append(mev)
                            non_same_count += 1
                            continue
                        mstatus, mactual, mreason, mbroken, merr_class = _sandbox_fields(
                            _call_sandbox(sandbox_fn, mcode, pg.get("module"),
                                          target_function=target_function))
                        if mbroken:
                            mev = _make_ev(mcode, None, "mutation",
                                           mutation_kind=mkind,
                                           parent_code=parent["code"],
                                           error_class=merr_class)
                            mev["drop"] = "broken_snippet_drop"
                            mev["actual"] = mactual
                            mev["drop_reason"] = mreason or "NameError/AttributeError in snippet"
                            rec["evaluations"].append(mev)
                            non_same_count += 1
                            continue
                        if mstatus != "ok":
                            mev = _make_ev(mcode, None, "mutation",
                                           mutation_kind=mkind,
                                           parent_code=parent["code"],
                                           error_class=merr_class)
                            mev["drop"] = mstatus
                            mev["actual"] = mactual
                            mev["drop_reason"] = mreason or ""
                            rec["evaluations"].append(mev)
                            non_same_count += 1
                            continue
                        if pg.get("targets") and _concept_func_name(mcode, topic, pg.get("targets")) is None:
                            mev = _make_ev(mcode, None, "mutation",
                                           mutation_kind=mkind,
                                           parent_code=parent["code"],
                                           error_class=merr_class)
                            mev["drop"] = "no_public_function_drop"
                            mev["actual"] = mactual
                            mev["drop_reason"] = "no_public_function"
                            rec["evaluations"].append(mev)
                            non_same_count += 1
                            continue
                        if mactual == parent["actual"]:
                            if parent_is_err:
                                mut_same_err += 1
                            mev = _make_ev(mcode, None, "mutation",
                                           mutation_kind=mkind,
                                           parent_code=parent["code"],
                                           error_class=merr_class)
                            mev["drop"] = "same_output_drop"
                            mev["actual"] = mactual
                            mev["drop_reason"] = "same_output"
                            rec["evaluations"].append(mev)
                            continue
                        non_same_count += 1
                        surviving_mutants.append({
                            "parent": parent,
                            "mkind": mkind,
                            "code": mcode,
                            "actual": mactual,
                            "error_class": merr_class,
                        })
                    parent_unused_mutants[id(parent)] = all_muts[used_idx:]
                    is_misuse = (
                        parent_is_err
                        and parent.get("error_class") != "malformed_call"
                        and mut_total > 0
                        and mut_same_err == mut_total
                    )
                    if is_misuse:
                        parent["suspect_misuse"] = True
                    if (parent_is_err
                            and parent.get("error_class") != "malformed_call"
                            and not parent.get("admitted_to_buffer")
                            and not parent.get("exact_match")):
                        parent["admitted_to_buffer"] = try_write_buffer(
                            parent["code"], parent["actual"], "original",
                            tag=("suspect_misuse" if is_misuse else None))

                mprompts = [wrap_fn(build_predict_prompt(m["code"]))
                            for m in surviving_mutants]
                mraw_preds = batch_predict(mprompts, predict_max_new_tokens, 0)
                valid_mut_by_parent = {id(p): [] for p in valid_originals}
                for m, praw in zip(surviving_mutants, mraw_preds):
                    mpredicted = parse_prediction(praw)
                    if mpredicted is None:
                        mev = _make_ev(m["code"], None, "mutation",
                                       mutation_kind=m["mkind"],
                                       parent_code=m["parent"]["code"],
                                       error_class=m["error_class"])
                        mev["actual"] = m["actual"]
                        mev["drop"] = "format_drop"
                        rec["evaluations"].append(mev)
                        continue
                    mev = _make_ev(m["code"], mpredicted, "mutation",
                                   mutation_kind=m["mkind"],
                                   parent_code=m["parent"]["code"],
                                   error_class=m["error_class"])
                    _score_and_gate(mev, m["actual"], admit_now=False)
                    rec["evaluations"].append(mev)
                    valid_mut_by_parent[id(m["parent"])].append(mev)

                # Probe holdout + direct buffer admission for output-changing mutants
                for parent in valid_originals:
                    pfunc = _concept_func_name(parent["code"], topic, pg.get("targets"))
                    if not pfunc:
                        continue
                    parent_misuse = bool(parent.get("suspect_misuse"))
                    concept = (topic, pfunc)
                    pmuts = valid_mut_by_parent[id(parent)]
                    if concept in admitted_concepts:
                        if not parent_misuse and concept not in probe_concepts and pmuts:
                            pick = next(
                                (e for e in pmuts if not e["exact_match"]
                                 and e.get("error_class") != "malformed_call"
                                 and normalized_code_key(e["code"]) not in buffer_seen
                                 and normalized_code_key(e["code"]) not in probe_seen),
                                None,
                            ) or next(
                                (e for e in pmuts
                                 if e.get("error_class") != "malformed_call"
                                 and normalized_code_key(e["code"]) not in buffer_seen
                                 and normalized_code_key(e["code"]) not in probe_seen),
                                None,
                            )
                            if pick is not None and try_write_probe(
                                    pick["code"], pick["actual"],
                                    pick["mutation_kind"], parent["code"],
                                    error_class=pick.get("error_class"),
                                    suspect_misuse=parent_misuse):
                                pick["probe_held_out"] = True
                        for mev in pmuts:
                            if not mev.get("probe_held_out") and not mev["exact_match"]:
                                mtag = ("signature" if mev.get("error_class") == "malformed_call"
                                        else None)
                                mev["admitted_to_buffer"] = try_write_buffer(
                                    mev["code"], mev["actual"], mev["mutation_kind"], tag=mtag)
                    else:
                        for mev in pmuts:
                            if not mev["exact_match"]:
                                mtag = ("signature" if mev.get("error_class") == "malformed_call"
                                        else None)
                                if concept not in admitted_concepts:
                                    mev["admitted_to_buffer"] = try_write_buffer(
                                        mev["code"], mev["actual"], mev["mutation_kind"], tag=mtag)
                                elif (not parent_misuse and concept not in probe_concepts
                                      and mev.get("error_class") != "malformed_call"):
                                    if try_write_probe(mev["code"], mev["actual"],
                                                       mev["mutation_kind"], parent["code"],
                                                       error_class=mev.get("error_class"),
                                                       suspect_misuse=parent_misuse):
                                        mev["probe_held_out"] = True
                                else:
                                    mev["admitted_to_buffer"] = try_write_buffer(
                                        mev["code"], mev["actual"], mev["mutation_kind"], tag=mtag)
                        if not parent_misuse and concept in admitted_concepts and concept not in probe_concepts:
                            for mev in pmuts:
                                if (not mev.get("admitted_to_buffer")
                                        and not mev.get("probe_held_out")
                                        and mev.get("error_class") != "malformed_call"
                                        and try_write_probe(
                                            mev["code"], mev["actual"],
                                            mev["mutation_kind"], parent["code"],
                                            error_class=mev.get("error_class"),
                                            suspect_misuse=parent_misuse)):
                                    mev["probe_held_out"] = True
                                    break
                    if not parent_misuse and concept in admitted_concepts and concept not in probe_concepts:
                        for mkind, mcode in parent_unused_mutants.get(id(parent), ()):
                            if chapter_snippet_problem(mcode, topic):
                                continue
                            mstatus, mactual, _mr, mbroken, merr_class = _sandbox_fields(
                                _call_sandbox(sandbox_fn, mcode, pg.get("module"),
                                              target_function=target_function))
                            if (not mbroken and mstatus == "ok"
                                    and merr_class != "malformed_call"
                                    and mactual != parent["actual"]
                                    and try_write_probe(
                                        mcode, mactual, mkind, parent["code"],
                                        error_class=merr_class,
                                        suspect_misuse=parent_misuse)):
                                break

            rec["elapsed_s"] = round(time.monotonic() - cycle_t0, 3)
            n_valid = sum(1 for e in rec["evaluations"] if not e["drop"])
            n_nonexact = sum(1 for e in rec["evaluations"]
                             if not e["drop"] and not e["exact_match"])
            n_gate = sum(1 for e in rec["evaluations"] if e["gate"]["ran"])
            print(f"SUBSTEP cycle {i + 1} valid={n_valid} "
                  f"nonexact={n_nonexact} gate_ran={n_gate} "
                  f"buffer={buffer_count} probes={probe_count} "
                  f"elapsed={rec['elapsed_s']}s", flush=True)
            emit(rec)
            journal_keys = journal_ast_by_topic.setdefault(topic, set())
            for cand in rec["candidates"]:
                if cand.get("code"):
                    journal_keys.add(normalized_code_key(cand["code"]))
                    _remember_snippet(topic, cand["code"], pg.get("targets"))
            for ev in rec["evaluations"]:
                if ev.get("code"):
                    journal_keys.add(normalized_code_key(ev["code"]))
                    _remember_snippet(topic, ev["code"], pg.get("targets"))

    return {
        "health": health_summary(records, scheduler, buffer_count),
        "concepts": concept_scheduler.summary(),
        "cycles_done": cycles,
        "buffer_entries": buffer_count,
        "probe_entries": probe_count,
        "journal_records": len(records),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Phase A round-3 predict-then-run idle loop")
    parser.add_argument("--cycles", type=int, default=25)
    parser.add_argument("--topics", type=str, default=None,
                        help="comma-separated topics (default: warm-up stdlib)")
    parser.add_argument("--include-chapters", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model", type=str, default="Qwen/Qwen3-1.7B")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--nll-threshold", type=float, default=1.0)
    parser.add_argument("--code-max-new-tokens", type=int, default=140)
    parser.add_argument("--predict-max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.95,
                        help="code-generation temperature (prediction is greedy)")
    parser.add_argument("--candidates", type=int, default=8)
    parser.add_argument("--execute-top", type=int, default=2)
    parser.add_argument("--mutants", type=int, default=2)
    parser.add_argument("--prefix", type=str, default="phase_a",
                        help="output file prefix: <prefix>_journal/_buffer.jsonl")
    parser.add_argument("--runs-dir", type=str, default=str(BASE / "runs"))
    parser.add_argument("--docs-dir", type=str, default=str(BASE / "docs"))
    parser.add_argument("--probe-path", type=str, default=None,
                        help="held-out Phase B probes path (default: <runs-dir>/phase_b_probes.jsonl)")
    parser.add_argument("--adapter", type=str, default=None,
                        help="optional PEFT LoRA adapter directory to load onto base model")
    args = parser.parse_args(argv)

    model, tok = load_model(args.model, args.device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
    topics = None
    if args.topics:
        topics = [t.strip() for t in args.topics.split(",") if t.strip()]
    runs_dir = Path(args.runs_dir)
    docs_dir = Path(args.docs_dir)
    probe_path = Path(args.probe_path) if args.probe_path else (runs_dir / "phase_b_probes.jsonl")
    result = run_loop(
        cycles=args.cycles,
        topics=topics,
        include_chapters=args.include_chapters,
        seed=args.seed,
        journal_path=runs_dir / f"{args.prefix}_journal.jsonl",
        buffer_path=runs_dir / f"{args.prefix}_buffer.jsonl",
        journal_md_path=docs_dir / f"{args.prefix}_journal.md",
        probe_path=probe_path,
        resume=args.resume,
        nll_threshold=args.nll_threshold,
        code_max_new_tokens=args.code_max_new_tokens,
        predict_max_new_tokens=args.predict_max_new_tokens,
        temperature=args.temperature,
        n_candidates=args.candidates,
        n_execute=args.execute_top,
        n_mutants=args.mutants,
        wrap_fn=lambda p: _wrap_chat(tok, p),
        model=model,
        tok=tok,
        device=args.device,
    )
    print("SUMMARY " + json.dumps(result["health"], sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
