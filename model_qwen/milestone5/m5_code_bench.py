"""Milestone 5 Exercism Python bench + sandboxed pytest verifier.

Shared interface for m5_sponge_loop.py. Exemplar code is returned for
unit-test sanity checks ONLY -- never put it in a prompt sent to the Sponge.
"""
import os
import re
import resource
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List

DEFAULT_DATA_DIR = str(Path(__file__).resolve().parents[4] / "data" / "exercism_python")
DEFAULT_VARIANTS_DIR = str(Path(__file__).resolve().parent / "variants")

CURRICULUM: Dict[str, Dict[str, List[str]]] = {
    # practice/ only, each reference solution has exactly one top-level def
    "numbers_bools": {
        "train": ["leap", "armstrong-numbers", "square-root"],
        "eval": ["eliuds-eggs", "darts"],
    },
    "strings": {
        "train": ["reverse-string", "pangram", "acronym"],
        "eval": ["isogram", "hamming"],
    },
    "lists_loops": {
        "train": ["sum-of-multiples", "series", "accumulate"],
        "eval": ["binary-search", "pascals-triangle"],
    },
    "dicts_sets": {
        "train": ["word-count", "etl"],
        "eval": ["scrabble-score"],
    },
    "text_rules": {
        "train": ["two-fer", "raindrops", "rotational-cipher"],
        "eval": ["isbn-verifier", "matching-brackets"],
    },
}

_CODE_START = re.compile(
    r"^(import\s|from\s|def\s|class\s|@|#|[A-Za-z_]\w*\s*(=|:)|if\s+__name__)"
)
_FENCE = re.compile(r"```(?:python|py)?[^\S\n]*\n(.*?)```", re.DOTALL)


def extract_python_code(text: str) -> str:
    """Return raw Python from fenced or raw model output, dropping prose."""
    if not text:
        return ""
    m = _FENCE.search(text)
    if m:
        return m.group(1).strip()
    lines = text.splitlines()
    start = next((i for i, l in enumerate(lines) if _CODE_START.match(l)), None)
    if start is None:
        return text.strip()
    lines = lines[start:]
    # Drop trailing prose lines (plain sentences, no code punctuation).
    while lines:
        last = lines[-1].strip()
        if not last:
            lines.pop()
        elif (
            re.fullmatch(r"[A-Z][A-Za-z ,'-]*[.!?]", last)
            and not any(c in last for c in "()=:[]{}#\"'")
        ):
            lines.pop()
        else:
            break
    return "\n".join(lines).strip()


_BOILERPLATE_LINE = re.compile(
    r"^\s*(Write Python code for (variant\s+)?Exercism exercise|"
    r"The file \S+ will be tested with pytest|"
    r"(Implement|Write) (the function|a function|some code|code to)\b|"
    r"\[[^\]]+\]:\s*https?://|!\[[^\]]*\]\([^)]*\)\s*$)"
)
_DEF_LINE = re.compile(r"^\s*(def|class)\s+\w+")


def routing_text(exercise) -> str:
    """Core problem text for the routing embedding: problem description + def line.

    Strips the shared Exercism boilerplate (system/header lines, markdown
    headings such as '# Instructions'/'## Introduction', link-reference and
    image lines, generic 'Implement the function...' lines, the 'Stub:'
    block and stub docstrings). Accepts an exercise dict (uses its
    'instructions' if present, else 'prompt'; def lines come from
    'stub_code') or a plain string.
    """
    if isinstance(exercise, str):
        text, stub = exercise, ""
    else:
        text = exercise.get("instructions") or exercise.get("prompt") or ""
        stub = exercise.get("stub_code") or ""
    kept, skipping = [], False
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(r"^#{1,6}\s+", stripped):
            # Drop headings; a Credit section's body is boilerplate too.
            skipping = bool(re.match(r"^#{1,6}\s+credit\b", stripped, re.I))
            continue
        if skipping or stripped == "Stub:" or _BOILERPLATE_LINE.match(line):
            if stripped == "Stub:":
                break  # stub block replaced by def lines below
            continue
        kept.append(line.rstrip())
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
    defs = [l.rstrip() for l in stub.splitlines() if _DEF_LINE.match(l)]
    if not defs:  # def may only exist inside the prompt text
        defs = [l.rstrip() for l in body.splitlines() if _DEF_LINE.match(l)]
    if defs and not any(d.strip() in body for d in defs):
        body = (body + "\n\n" if body else "") + "\n".join(defs)
    return body


def _find_exercise(data_dir: Path, slug: str) -> Path:
    for kind in ("practice",):
        d = data_dir / "exercises" / kind / slug
        if d.is_dir():
            return d
    raise FileNotFoundError(f"exercise not found: {slug} under {data_dir}")


def _read_instructions(ex_dir: Path) -> str:
    for name in ("instructions.md", "introduction.md"):
        p = ex_dir / ".docs" / name
        if p.exists():
            txt = p.read_text(encoding="utf-8").strip()
            return txt[:2500] + ("\n...[truncated]" if len(txt) > 2500 else "")
    return ""


def load_exercises(split: str = "all", data_dir: str = DEFAULT_DATA_DIR) -> List[Dict]:
    if split not in ("all", "train", "eval"):
        raise ValueError(f"split must be 'all', 'train' or 'eval', got {split!r}")
    base = Path(data_dir)
    out: List[Dict] = []
    for cluster, splits in CURRICULUM.items():
        for sp, slugs in splits.items():
            if split != "all" and sp != split:
                continue
            for slug in slugs:
                ex_dir = _find_exercise(base, slug)
                stubs = sorted(
                    p for p in ex_dir.glob("*.py") if not p.name.endswith("_test.py")
                )
                tests = sorted(ex_dir.glob("*_test.py"))
                if len(stubs) != 1 or len(tests) != 1:
                    raise ValueError(
                        f"{slug}: expected 1 stub + 1 test, got "
                        f"stubs={[p.name for p in stubs]} tests={[p.name for p in tests]}"
                    )
                exemplar = ex_dir / ".meta" / "exemplar.py"
                if not exemplar.exists():
                    exemplar = ex_dir / ".meta" / "example.py"
                if not exemplar.exists():
                    raise FileNotFoundError(f"{slug}: no .meta/exemplar.py or example.py")
                stub_code = stubs[0].read_text(encoding="utf-8")
                instr = _read_instructions(ex_dir)
                prompt = (
                    f"Write Python code for Exercism exercise '{slug}' "
                    f"(cluster: {cluster}).\n"
                    f"The file {stubs[0].name} will be tested with pytest. "
                    f"Return only Python code.\n\n{instr}\n\nStub:\n{stub_code}"
                )
                out.append(
                    {
                        "id": f"{cluster}:{sp}:{slug}",
                        "slug": slug,
                        "cluster": cluster,
                        "split": sp,
                        "tier": "A" if sp == "train" else "C",
                        "instructions": instr,
                        "prompt": prompt,
                        "stub_filename": stubs[0].name,
                        "stub_code": stub_code,
                        "test_filename": tests[0].name,
                        "test_code": tests[0].read_text(encoding="utf-8"),
                        "exemplar_code": exemplar.read_text(encoding="utf-8"),
                    }
                )
    return out


def load_variants(variants_dir: str = DEFAULT_VARIANTS_DIR) -> List[Dict]:
    """Tier B: one isomorphic variant per train exercise (renamed function,
    re-framed story, same tests). Returns exercise dicts in the
    load_exercises format (split='variant', tier='B', variant_of=<slug>)."""
    base = Path(variants_dir)
    cluster_by_slug = {
        slug: cluster
        for cluster, splits in CURRICULUM.items()
        for slug in splits["train"]
    }
    out: List[Dict] = []
    for slug, cluster in cluster_by_slug.items():
        d = base / slug
        instr = (d / "instructions.md").read_text(encoding="utf-8").strip()
        stub_code = (d / "stub.py").read_text(encoding="utf-8")
        test_code = (d / "test.py").read_text(encoding="utf-8")
        exemplar_code = (d / "example.py").read_text(encoding="utf-8")
        prompt = (
            f"Write Python code for variant exercise '{slug}' "
            f"(cluster: {cluster}).\n"
            f"The file stub.py will be tested with pytest. "
            f"Return only Python code.\n\n{instr}\n\nStub:\n{stub_code}"
        )
        out.append(
            {
                "id": f"{cluster}:variant:{slug}",
                "slug": slug,
                "cluster": cluster,
                "split": "variant",
                "tier": "B",
                "variant_of": slug,
                "instructions": instr,
                "prompt": prompt,
                "stub_filename": "stub.py",
                "stub_code": stub_code,
                "test_filename": "test.py",
                "test_code": test_code,
                "exemplar_code": exemplar_code,
            }
        )
    return out


def router_purity_offline(model, tok, exercises, **kw) -> float:
    """Lazy re-export of m5_sponge_loop.router_purity_offline (avoids a
    bench->sponge import cycle at module load)."""
    from m5_sponge_loop import router_purity_offline as _impl

    return _impl(model, tok, exercises, **kw)


def _decode(v) -> str:
    if v is None:
        return ""
    return v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)


def _rlimits(timeout_s: float):
    def preexec():
        try:
            cpu = max(1, int(timeout_s) + 1)
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        except (ValueError, OSError):
            pass
        try:
            resource.setrlimit(resource.RLIMIT_NOFILE, (1024, 1024))
        except (ValueError, OSError):
            pass

    return preexec if hasattr(resource, "RLIMIT_CPU") else None


def verify_solution(exercise: Dict, code: str, timeout_s: float = 5.0) -> Dict:
    """Run pytest on `code` in a fresh temp dir; never raises on test failure.

    shortcut: stdout/stderr are truncated to their last 4000 chars after the
    run; capture during the run is still unbounded (print-loop code under
    pytest could fill it) -- upgrade to file-capped capture (pytest -s +
    RLIMIT_FSIZE on redirected files) if the Sponge emits print loops.
    """
    stub_name = exercise["stub_filename"]
    test_name = exercise.get("test_filename") or (
        f"{Path(stub_name).stem}_test.py"
    )
    with tempfile.TemporaryDirectory() as td:
        Path(td, stub_name).write_text(code, encoding="utf-8")
        Path(td, test_name).write_text(exercise["test_code"], encoding="utf-8")
        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "HOME": td,
            "NO_PROXY": "*",
        }
        try:
            proc = subprocess.run(
                [
                    sys.executable, "-m", "pytest", "-q", "--tb=short",
                    "-o", "addopts=", "-p", "no:cacheprovider", test_name,
                ],
                cwd=td,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                preexec_fn=_rlimits(timeout_s),
            )
            stdout, stderr, rc = proc.stdout or "", proc.stderr or "", proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired as e:
            stdout = _decode(e.stdout)
            stderr = _decode(e.stderr)
            rc, timed_out = -1, True
    stdout, stderr = stdout[-4000:], stderr[-4000:]
    passed = (rc == 0) and not timed_out
    combined = (stderr or "") + (stdout or "")
    return {
        "passed": passed,
        "returncode": int(rc),
        "stdout": stdout,
        "stderr": stderr,
        "traceback": "" if passed else combined[-400:],
        "timed_out": timed_out,
    }
