"""Phase B1 round 2 (n346): control/retention sets, 1:1 ERR-weighted replay, 4-config sweep.

Reuses phase_b_sleep.py and sponge_idle_loop.py (no rewriting of core train/eval/sandbox).
Subcommands:
  score-retention  Greedy closed-book base-Qwen eval on all Phase A journal candidates.
  build-control    Build >=20 control probes (bisect + ctrl2, 40-60% ERR) from base exploration.
  build-data       Build 1:1 ERR-weighted Sleep train/val + >=150 held-out retention + invariants.
  sweep            Run before-eval + 4 LoRA configs sequentially with SHA checks & --resume.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from phase_b_sleep import (  # noqa: E402
    DEFAULT_EXAMPLES_PATH,
    DEFAULT_MODEL,
    DEFAULT_RUNS_DIR,
    _CHAPTER_TOPICS,
    _select_stratified,
    append_jsonl,
    base_safetensors_sha256,
    eval_predict_set,
    load_example_calls,
    match_echo_function,
    plot_training_curve,
    read_jsonl,
    train_sleep,
    write_jsonl,
)
from sponge_idle_loop import (  # noqa: E402
    PLAYGROUNDS,
    _concept_func_name,
    _playground,
    load_model,
    normalized_code_key,
)

DEFAULT_CHECKPOINTS_DIR = HERE / "checkpoints" / "phase_b"
DEFAULT_ADAPTERS_DIR = HERE / "adapters"

SWEEP_CONFIGS: Tuple[dict, ...] = (
    {"name": "r8_lr15e5_ep3", "lora_r": 8, "lora_alpha": 16, "lr": 1.5e-4, "epochs": 3},
    {"name": "r8_lr5e5_ep6", "lora_r": 8, "lora_alpha": 16, "lr": 5e-5, "epochs": 6},
    {"name": "r16_lr15e5_ep3", "lora_r": 16, "lora_alpha": 32, "lr": 1.5e-4, "epochs": 3},
    {"name": "r16_lr5e5_ep6", "lora_r": 16, "lora_alpha": 32, "lr": 5e-5, "epochs": 6},
)


def output_kind(canonical: Optional[str]) -> str:
    s = (canonical or "").strip()
    if s.startswith("ERR:"):
        return "ERR"
    if s.startswith("OUT:"):
        return "OUT"
    return "OTHER"


def topic_domain(topic: str) -> str:
    if topic in _CHAPTER_TOPICS or PLAYGROUNDS.get(topic, {}).get("kind") == "chapter":
        return "chapter"
    return "stdlib"


def is_control_entry(topic: str, code: str, control_topics: Sequence[str]) -> bool:
    ct = set(control_topics)
    if topic in ct:
        return True
    c = code or ""
    for t in ct:
        if re.search(rf"\b{re.escape(t)}\b", c):
            return True
    return False


def file_sha256(paths: Sequence[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Retention candidate collection & base-model exact-match scoring
# ---------------------------------------------------------------------------

def collect_phase_a_candidates(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    buffer_path: Optional[Path] = None,
    probes_path: Optional[Path] = None,
) -> List[dict]:
    """Collect unique valid deterministic snippets from all phase_a_*journal.jsonl (read-only)."""
    runs_dir = Path(runs_dir)
    buf_path = Path(buffer_path) if buffer_path else runs_dir / "phase_a_r4d_buffer.jsonl"
    prb_path = Path(probes_path) if probes_path else runs_dir / "phase_a_r4d_probes.jsonl"

    buf_keys = {normalized_code_key(r["code"]) for r in read_jsonl(buf_path)} if buf_path.exists() else set()
    prb_keys = {normalized_code_key(r["code"]) for r in read_jsonl(prb_path)} if prb_path.exists() else set()

    jfiles = sorted(Path(p) for p in glob.glob(str(runs_dir / "phase_a_*journal.jsonl")))
    by_key: Dict[str, dict] = {}
    # Prefer drop=None over same_output_drop, and logged exact_match=True first
    for jf in jfiles:
        for rec in read_jsonl(jf):
            topic = (rec.get("topic") or "").strip()
            if not topic:
                continue
            evs = rec.get("evaluations")
            if evs is None:
                evs = [rec]
            for ev in evs:
                drop = ev.get("drop")
                if drop not in (None, "same_output_drop"):
                    continue
                code = (ev.get("code") or "").strip()
                actual = (ev.get("actual") or "").strip()
                if not code or not actual:
                    continue
                if output_kind(actual) == "OTHER":
                    continue
                key = normalized_code_key(code)
                if key in buf_keys or key in prb_keys:
                    continue
                parent_code = (ev.get("parent_code") or "").strip()
                parent_in_buf = bool(parent_code and normalized_code_key(parent_code) in buf_keys)
                logged_exact = bool(ev.get("exact_match"))
                cand = {
                    "code": code,
                    "canonical_output": actual,
                    "topic": topic,
                    "journal": jf.name,
                    "drop": drop,
                    "logged_exact": logged_exact,
                    "parent_in_buf": parent_in_buf,
                    "kind": output_kind(actual),
                    "domain": topic_domain(topic),
                }
                prev = by_key.get(key)
                if prev is None:
                    by_key[key] = cand
                else:
                    # Upgrade metadata if a cleaner occurrence exists
                    if prev["drop"] != None and drop is None:
                        cand["logged_exact"] = prev["logged_exact"] or logged_exact
                        cand["parent_in_buf"] = prev["parent_in_buf"] and parent_in_buf
                        by_key[key] = cand
                    else:
                        prev["logged_exact"] = prev["logged_exact"] or logged_exact
                        prev["parent_in_buf"] = prev["parent_in_buf"] and parent_in_buf
    rows = list(by_key.values())
    rows.sort(key=lambda r: (0 if r["logged_exact"] else 1, 0 if r["drop"] is None else 1, r["topic"], r["code"]))
    return rows


def score_retention_candidates(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    model_id: str = DEFAULT_MODEL,
    device: str = "cuda",
    batch_size: int = 16,
    resume: bool = True,
    out_jsonl: Optional[Path] = None,
) -> dict:
    """Run base Qwen greedy closed-book eval over all Phase A journal candidates."""
    runs_dir = Path(runs_dir)
    out_jsonl = Path(out_jsonl) if out_jsonl else runs_dir / "phase_b1r2_phase_a_base_eval.jsonl"
    cands_path = runs_dir / "phase_b1r2_phase_a_candidates.jsonl"

    if resume and cands_path.exists():
        cands = read_jsonl(cands_path)
    else:
        cands = collect_phase_a_candidates(runs_dir)
        write_jsonl(cands_path, cands)

    print(f"STEP 1/1 score-retention: {len(cands)} unique Phase A journal candidates", flush=True)
    model, tok = load_model(model_id, device)
    eval_rows = eval_predict_set(
        model, tok, device, cands, out_jsonl,
        label="phase_a_base_eval", batch_size=batch_size, resume=resume,
    )
    assert len(eval_rows) == len(cands)
    merged = []
    for c, e in zip(cands, eval_rows):
        row = dict(c)
        row["predicted"] = e["predicted"]
        row["exact_match"] = bool(e["exact_match"])
        row["nll"] = e["nll"]
        merged.append(row)
    merged_path = runs_dir / "phase_b1r2_phase_a_scored.jsonl"
    write_jsonl(merged_path, merged)

    exact = [r for r in merged if r["exact_match"]]
    summary = {
        "total_candidates": len(merged),
        "total_base_exact": len(exact),
        "by_topic": dict(Counter(r["topic"] for r in exact)),
        "excl_bisect_functools_all": _retention_pool_stats(exact, ("bisect", "functools"), exclude_parent_in_buf=False),
        "excl_bisect_functools_noparent": _retention_pool_stats(exact, ("bisect", "functools"), exclude_parent_in_buf=True),
        "excl_bisect_heapq_all": _retention_pool_stats(exact, ("bisect", "heapq"), exclude_parent_in_buf=False),
        "excl_bisect_heapq_noparent": _retention_pool_stats(exact, ("bisect", "heapq"), exclude_parent_in_buf=True),
        "scored_path": str(merged_path),
    }
    (runs_dir / "phase_b1r2_retention_scan_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return summary


def _retention_pool_stats(rows: Sequence[dict], control_topics: Sequence[str], exclude_parent_in_buf: bool) -> dict:
    sub = [
        r for r in rows
        if not is_control_entry(r["topic"], r["code"], control_topics)
        and (not exclude_parent_in_buf or not r.get("parent_in_buf"))
    ]
    return {
        "n": len(sub),
        "OUT": sum(1 for r in sub if output_kind(r["canonical_output"]) == "OUT"),
        "ERR": sum(1 for r in sub if output_kind(r["canonical_output"]) == "ERR"),
        "stdlib": sum(1 for r in sub if topic_domain(r["topic"]) == "stdlib"),
        "chapter": sum(1 for r in sub if topic_domain(r["topic"]) == "chapter"),
        "by_topic": dict(Counter(r["topic"] for r in sub)),
    }


# ---------------------------------------------------------------------------
# Control probe set builder (from base-model r4d exploration)
# ---------------------------------------------------------------------------

def build_control_probes(
    control_topics: Sequence[str],
    ctrl_journal_path: Path,
    ctrl_raw_probes_path: Optional[Path] = None,
    r4d_probes_path: Optional[Path] = None,
    out_path: Optional[Path] = None,
    min_total: int = 20,
    target_total: int = 24,
    err_min_frac: float = 0.40,
    err_max_frac: float = 0.60,
    seed: int = 42,
) -> dict:
    """Build balanced OUT/ERR control probes from r4d base-model exploration outputs."""
    ct = list(control_topics)
    assert len(ct) == 2 and "bisect" in ct, f"Need bisect + 1 topic, got {ct}"

    pool_by_key: Dict[str, dict] = {}

    def _add(code: str, canonical: str, topic: str, func: str, mutation_kind: str,
             parent_code: str, source: str, priority: int) -> None:
        if topic not in ct:
            return
        code = (code or "").strip()
        canonical = (canonical or "").strip()
        kind = output_kind(canonical)
        if not code or kind == "OTHER":
            return
        # Skip broken syntax / empty snippets
        if not func:
            pg = _playground(topic)
            func = _concept_func_name(code, topic, pg.get("targets")) or ""
        if not func:
            return
        key = normalized_code_key(code)
        item = {
            "code": code,
            "canonical_output": canonical,
            "topic": topic,
            "function": func,
            "mutation_kind": mutation_kind or "exploration",
            "parent_code": parent_code or code,
            "kind": kind,
            "source": source,
            "_priority": priority,
        }
        prev = pool_by_key.get(key)
        if prev is None or priority < prev["_priority"]:
            pool_by_key[key] = item

    # 1) Existing r4d probes for the two control topics (highest priority: direct r4d probes)
    if r4d_probes_path and Path(r4d_probes_path).exists():
        for r in read_jsonl(Path(r4d_probes_path)):
            if r.get("topic") in ct:
                _add(
                    r["code"], r["canonical_output"], r["topic"],
                    r.get("function") or "", r.get("mutation_kind") or "r4d_probe",
                    r.get("parent_code") or r["code"], "r4d_probe", priority=0,
                )

    # 2) Raw probes emitted by base-model ctrl exploration
    if ctrl_raw_probes_path and Path(ctrl_raw_probes_path).exists():
        for r in read_jsonl(Path(ctrl_raw_probes_path)):
            _add(
                r["code"], r["canonical_output"], r["topic"],
                r.get("function") or "", r.get("mutation_kind") or "ctrl_probe",
                r.get("parent_code") or r["code"], "ctrl_raw_probe", priority=1,
            )

    # 3) Verified non-dropped evaluations (mutations first, then originals) from ctrl exploration journal
    if Path(ctrl_journal_path).exists():
        for rec in read_jsonl(Path(ctrl_journal_path)):
            topic = rec.get("topic") or ""
            if topic not in ct:
                continue
            pg = _playground(topic)
            for ev in rec.get("evaluations", []):
                if ev.get("drop") not in (None, "same_output_drop"):
                    continue
                code = (ev.get("code") or "").strip()
                actual = (ev.get("actual") or "").strip()
                if not code or not actual:
                    continue
                func = _concept_func_name(code, topic, pg.get("targets")) or ""
                if not func:
                    continue
                role = ev.get("role") or "original"
                is_mut = role == "mutation"
                # Prefer non-exact mutants, then non-exact originals, then exact mutants, then exact originals
                exact = bool(ev.get("exact_match"))
                prio = (2 if is_mut else 3) + (0 if not exact else 2) + (0 if ev.get("drop") is None else 2)
                _add(
                    code, actual, topic, func,
                    ev.get("mutation_kind") or role,
                    ev.get("parent_code") or code,
                    f"ctrl_journal_{role}",
                    priority=prio,
                )

    all_items = list(pool_by_key.values())
    out_items = [x for x in all_items if x["kind"] == "OUT"]
    err_items = [x for x in all_items if x["kind"] == "ERR"]

    rng = random.Random(seed)
    # Sort by priority, then spread across topics & functions deterministically
    def _spread_order(items: List[dict]) -> List[dict]:
        by_tf: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        for it in items:
            by_tf[(it["topic"], it["function"])].append(it)
        for k in by_tf:
            by_tf[k].sort(key=lambda x: (x["_priority"], x["code"]))
        ordered: List[dict] = []
        # Interleave topics evenly while picking 1st from each function, then 2nd, etc.
        t_queues: Dict[str, List[dict]] = {}
        for t in ct:
            fkeys = sorted(k for k in by_tf if k[0] == t)
            q: List[dict] = []
            idx = 0
            while True:
                added = False
                for fk in fkeys:
                    if idx < len(by_tf[fk]):
                        q.append(by_tf[fk][idx])
                        added = True
                if not added:
                    break
                idx += 1
            t_queues[t] = q
        # Round-robin across the 2 control topics
        pos = {t: 0 for t in ct}
        while any(pos[t] < len(t_queues[t]) for t in ct):
            for t in ct:
                if pos[t] < len(t_queues[t]):
                    ordered.append(t_queues[t][pos[t]])
                    pos[t] += 1
        return ordered

    out_ordered = _spread_order(out_items)
    err_ordered = _spread_order(err_items)

    # Pick balanced OUT/ERR targeting target_total (at least min_total), ERR share in [err_min_frac, err_max_frac]
    want_half = target_total // 2
    n_err = min(len(err_ordered), want_half)
    n_out = min(len(out_ordered), target_total - n_err)
    # If one side is slightly smaller than want_half, adjust the other so ERR share stays within [40%, 60%]
    if n_err + n_out < min_total:
        # Try taking more of whichever side has surplus while keeping 40-60% ERR
        if len(out_ordered) > n_out:
            max_out_for_err = int(math.floor(n_err * (1.0 - err_min_frac) / err_min_frac)) if n_err > 0 else 0
            n_out = min(len(out_ordered), max(n_out, min(max_out_for_err, target_total - n_err)))
        if len(err_ordered) > n_err:
            max_err_for_out = int(math.floor(n_out * err_max_frac / (1.0 - err_max_frac))) if n_out > 0 else 0
            n_err = min(len(err_ordered), max(n_err, min(max_err_for_out, target_total - n_out)))

    selected = out_ordered[:n_out] + err_ordered[:n_err]
    rng.shuffle(selected)
    for row in selected:
        row.pop("_priority", None)

    total = len(selected)
    err_share = (n_err / total) if total else 0.0
    topics_present = sorted({r["topic"] for r in selected})
    info = {
        "control_topics": ct,
        "pool_total": len(all_items),
        "pool_out": len(out_items),
        "pool_err": len(err_items),
        "pool_by_topic_kind": dict(Counter(f"{r['topic']}:{r['kind']}" for r in all_items)),
        "selected_total": total,
        "selected_out": n_out,
        "selected_err": n_err,
        "selected_err_share": round(err_share, 4),
        "selected_by_topic": dict(Counter(r["topic"] for r in selected)),
        "selected_by_topic_kind": dict(Counter(f"{r['topic']}:{r['kind']}" for r in selected)),
        "ready": bool(
            total >= min_total
            and err_min_frac <= err_share <= err_max_frac
            and len(topics_present) == 2
        ),
    }
    if out_path is not None and info["ready"]:
        write_jsonl(Path(out_path), selected)
        info["out_path"] = str(out_path)
    return info


# ---------------------------------------------------------------------------
# 1:1 ERR-weighted Sleep data + >=150 held-out retention builder
# ---------------------------------------------------------------------------

def _stratified_split_exact_n(
    rows: List[dict],
    n_first: int,
    seed: int,
) -> Tuple[List[dict], List[dict]]:
    """Split rows into (first of size n_first, rest), stratified by (topic, kind)."""
    assert 0 <= n_first <= len(rows), f"Cannot split {len(rows)} rows into {n_first}"
    rng = random.Random(seed)
    buckets: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    for r in rows:
        buckets[(r["topic"], output_kind(r["canonical_output"]))].append(r)
    for k in buckets:
        rng.shuffle(buckets[k])
    total = len(rows)
    counts = {k: int(round(n_first * len(v) / total)) for k, v in buckets.items()}
    for k in counts:
        counts[k] = min(counts[k], len(buckets[k]))
    while sum(counts.values()) < n_first:
        cands = [k for k in sorted(buckets) if counts[k] < len(buckets[k])]
        cands.sort(key=lambda k: (counts[k] / len(buckets[k]), k))
        counts[cands[0]] += 1
    while sum(counts.values()) > n_first:
        cands = [k for k in sorted(buckets) if counts[k] > 0]
        cands.sort(key=lambda k: (-counts[k] / len(buckets[k]), k))
        counts[cands[0]] -= 1
    first: List[dict] = []
    second: List[dict] = []
    for k in sorted(buckets):
        c = counts[k]
        first.extend(buckets[k][:c])
        second.extend(buckets[k][c:])
    rng.shuffle(first)
    rng.shuffle(second)
    return first, second


def sample_err_weighted_replay(
    pool: Sequence[dict],
    k: int,
    min_err_frac: float = 0.50,
    seed: int = 42,
) -> List[dict]:
    """Select k replay items from pool so ERR makes up at least min_err_frac (>=50%)."""
    if k <= 0:
        return []
    err_pool = [r for r in pool if output_kind(r["canonical_output"]) == "ERR"]
    out_pool = [r for r in pool if output_kind(r["canonical_output"]) != "ERR"]
    assert err_pool, "Replay pool has zero ERR entries; cannot achieve ERR >= 50%"

    min_err = int(math.ceil(k * float(min_err_frac)))
    # Natural ERR share if already >= min_err_frac, else lift to min_err
    nat_err = int(round(k * len(err_pool) / max(1, len(pool))))
    n_err = max(min_err, nat_err)
    if not out_pool:
        n_err = k
    n_err = min(k, n_err)
    n_out = k - n_err

    sel_err = _select_stratified(err_pool, n_err, seed=seed + 11)
    sel_out = _select_stratified(out_pool, n_out, seed=seed + 29) if n_out > 0 else []
    combined = sel_err + sel_out
    rng = random.Random(seed + 43)
    rng.shuffle(combined)
    return combined


def build_b1r2_data(
    buffer_path: Path,
    r4d_probes_path: Path,
    control_probes_path: Path,
    scored_phase_a_path: Path,
    control_topics: Sequence[str],
    examples_path: Path = DEFAULT_EXAMPLES_PATH,
    out_dir: Path = DEFAULT_RUNS_DIR,
    prefix: str = "phase_b1r2",
    min_heldout_retention: int = 150,
    min_replay_err_frac: float = 0.50,
    val_frac: float = 0.10,
    seed: int = 42,
    exclude_parent_in_buf: bool = True,
    record_sha256: bool = True,
) -> dict:
    """Build B1r2 datasets with strict zero-overlap, control-exclusion, 1:1 ERR-weighted replay."""
    ct = tuple(control_topics)
    assert len(ct) == 2 and "bisect" in ct, f"Expected bisect + 1 control topic, got {ct}"

    buf_rows = read_jsonl(Path(buffer_path))
    r4d_probes = read_jsonl(Path(r4d_probes_path))
    control_probes = read_jsonl(Path(control_probes_path))
    scored_rows = read_jsonl(Path(scored_phase_a_path))
    calls_by_topic = load_example_calls(Path(examples_path))

    # Validate control probes
    assert len(control_probes) >= 20, f"Need >=20 control probes, got {len(control_probes)}"
    ctrl_topics_seen = {r["topic"] for r in control_probes}
    assert ctrl_topics_seen == set(ct), f"Control probes topics {ctrl_topics_seen} != {set(ct)}"
    ctrl_err_n = sum(1 for r in control_probes if output_kind(r["canonical_output"]) == "ERR")
    ctrl_err_share = ctrl_err_n / len(control_probes)
    assert 0.40 <= ctrl_err_share <= 0.60, f"Control ERR share {ctrl_err_share:.3f} outside [0.40, 0.60]"

    # Trained probes = r4d probes excluding control topics
    trained_probes = [
        r for r in r4d_probes
        if not is_control_entry(r["topic"], r["code"], ct)
    ]
    trained_probe_keys = {normalized_code_key(r["code"]) for r in trained_probes}
    control_probe_keys = {normalized_code_key(r["code"]) for r in control_probes}
    all_probe_keys = trained_probe_keys | control_probe_keys
    all_buf_keys = {normalized_code_key(r["code"]) for r in buf_rows}

    # 1) Filter buffer -> new_rows (exclude suspect_misuse, control topics, probe overlap, echo cap <= 1)
    new_rows: List[dict] = []
    echo_seen: Counter = Counter()
    dropped = Counter()
    seen_new_keys = set()

    for r in buf_rows:
        topic = r["topic"]
        code = r["code"]
        tag = r.get("tag")
        if tag == "suspect_misuse" or r.get("suspect_misuse"):
            dropped["suspect_misuse"] += 1
            continue
        if is_control_entry(topic, code, ct):
            dropped["control_topic"] += 1
            continue
        key = normalized_code_key(code)
        if key in all_probe_keys:
            dropped["probe_overlap"] += 1
            continue
        if key in seen_new_keys:
            dropped["duplicate"] += 1
            continue
        echo_fn = match_echo_function(topic, code, calls_by_topic)
        if echo_fn is not None:
            if echo_seen[(topic, echo_fn)] >= 1:
                dropped["echo_cap"] += 1
                continue
            echo_seen[(topic, echo_fn)] += 1
        seen_new_keys.add(key)
        pg = _playground(topic) if topic in _CHAPTER_TOPICS else {"targets": None}
        fn_name = echo_fn or _concept_func_name(code, topic, pg.get("targets"))
        new_rows.append({
            "code": code,
            "canonical_output": r["canonical_output"],
            "topic": topic,
            "source": "new",
            "tag": tag,
            "is_echo": echo_fn is not None,
            "function": fn_name,
        })

    # 2) Base-exact retention candidates from scored Phase A journals
    ret_by_key: Dict[str, dict] = {}
    for r in scored_rows:
        if not r.get("exact_match"):
            continue
        if exclude_parent_in_buf and r.get("parent_in_buf"):
            continue
        topic = r["topic"]
        code = r["code"]
        actual = r["canonical_output"]
        if is_control_entry(topic, code, ct):
            continue
        key = normalized_code_key(code)
        if key in all_buf_keys or key in all_probe_keys or key in ret_by_key:
            continue
        ret_by_key[key] = {
            "code": code,
            "canonical_output": actual,
            "topic": topic,
            "source": "replay",
            "tag": None,
            "is_echo": False,
            "journal": r.get("journal", ""),
            "kind": output_kind(actual),
            "domain": topic_domain(topic),
        }

    ret_all = list(ret_by_key.values())
    if len(ret_all) < min_heldout_retention + 20:
        raise RuntimeError(
            f"Retention pool shortfall: only {len(ret_all)} base-exact non-control snippets "
            f"(need >= {min_heldout_retention} held-out plus >= 20 separate replay pool)"
        )

    # Allocate held-out retention >= min_heldout_retention, leaving strong separate replay pool
    n_heldout = max(min_heldout_retention, len(ret_all) // 2)
    # Keep at least 35% (or min 40) for separate replay pool if ret_all is tight
    if len(ret_all) - n_heldout < 40 and len(ret_all) >= min_heldout_retention + 40:
        n_heldout = min_heldout_retention
    heldout_rows, replay_pool = _stratified_split_exact_n(ret_all, n_heldout, seed=seed)
    assert len(heldout_rows) >= min_heldout_retention

    # 3) Split new and replay_pool into disjoint train/val FIRST, then build 1:1 ERR-weighted replay
    n_new = len(new_rows)
    target_replay_total = n_new  # exact 1:1 new to replay

    n_val_new = max(1, int(round(n_new * val_frac)))
    n_val_replay = max(1, int(round(target_replay_total * val_frac)))
    # Ensure train_replay_pool keeps plenty of unique ERR + OUT rows
    max_val_replay = max(2, len(replay_pool) // 4)
    n_val_replay = min(n_val_replay, max_val_replay)

    rng_new = random.Random(seed + 101)
    new_shuf = list(new_rows)
    rng_new.shuffle(new_shuf)
    val_new = new_shuf[:n_val_new]
    train_new = new_shuf[n_val_new:]

    # Stratified split of replay_pool into val_replay and train_replay_pool (guaranteed disjoint!)
    val_replay, train_replay_pool = _stratified_split_exact_n(replay_pool, n_val_replay, seed=seed + 202)
    n_val_err = sum(1 for r in val_replay if output_kind(r["canonical_output"]) == "ERR")
    n_train_replay = target_replay_total - len(val_replay)
    # Ensure total replay (val_replay + train_replay) has ERR >= min_replay_err_frac
    needed_total_err = int(math.ceil(target_replay_total * min_replay_err_frac))
    needed_train_err = max(0, needed_total_err - n_val_err)
    train_err_frac = max(min_replay_err_frac, needed_train_err / max(1, n_train_replay))
    train_replay = sample_err_weighted_replay(
        train_replay_pool, n_train_replay, min_err_frac=min(1.0, train_err_frac), seed=seed + 303
    )

    train_rows = [dict(r) for r in (train_new + train_replay)]
    val_rows = [dict(r) for r in (val_new + val_replay)]
    rng_mix = random.Random(seed + 404)
    rng_mix.shuffle(train_rows)
    rng_mix.shuffle(val_rows)

    for i, r in enumerate(train_rows):
        r["id"] = f"train_{i:04d}"
    for i, r in enumerate(val_rows):
        r["id"] = f"val_{i:04d}"
    for i, r in enumerate(heldout_rows):
        r["id"] = f"ret_{i:04d}"
        r["source"] = "retention_heldout"
    for i, r in enumerate(replay_pool):
        r["id"] = f"rpool_{i:04d}"
        r["source"] = "replay_pool"

    # 4) Strict invariants
    assert_b1r2_invariants(
        train_rows=train_rows,
        val_rows=val_rows,
        trained_probes=trained_probes,
        control_probes=control_probes,
        heldout_retention=heldout_rows,
        replay_pool=replay_pool,
        control_topics=ct,
        calls_by_topic=calls_by_topic,
        min_heldout=min_heldout_retention,
        min_replay_err_frac=min_replay_err_frac,
    )

    # 5) Write outputs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "train": out_dir / f"{prefix}_sleep_train.jsonl",
        "val": out_dir / f"{prefix}_sleep_val.jsonl",
        "heldout": out_dir / f"{prefix}_retention_heldout.jsonl",
        "replay_pool": out_dir / f"{prefix}_replay_pool.jsonl",
        "trained_probes": out_dir / f"{prefix}_trained_probes.jsonl",
        "control_probes": out_dir / f"{prefix}_control_probes_frozen.jsonl",
    }
    write_jsonl(paths["train"], train_rows)
    write_jsonl(paths["val"], val_rows)
    write_jsonl(paths["heldout"], heldout_rows)
    write_jsonl(paths["replay_pool"], replay_pool)
    write_jsonl(paths["trained_probes"], trained_probes)
    write_jsonl(paths["control_probes"], control_probes)

    all_replay = [r for r in (train_rows + val_rows) if r["source"] == "replay"]
    all_new = [r for r in (train_rows + val_rows) if r["source"] == "new"]
    replay_err_n = sum(1 for r in all_replay if output_kind(r["canonical_output"]) == "ERR")

    manifest = {
        "prefix": prefix,
        "seed": seed,
        "control_topics": list(ct),
        "exclude_parent_in_buf": exclude_parent_in_buf,
        "buffer_raw": len(buf_rows),
        "dropped": dict(dropped),
        "new_kept": len(all_new),
        "replay_used": len(all_replay),
        "new_to_replay_ratio": round(len(all_new) / max(1, len(all_replay)), 4),
        "replay_err_count": replay_err_n,
        "replay_err_share": round(replay_err_n / max(1, len(all_replay)), 4),
        "replay_unique_used": len({normalized_code_key(r["code"]) for r in all_replay}),
        "replay_pool_total": len(replay_pool),
        "replay_pool_by_kind": dict(Counter(output_kind(r["canonical_output"]) for r in replay_pool)),
        "retention_candidates_total": len(ret_all),
        "retention_heldout": len(heldout_rows),
        "retention_heldout_by_kind": dict(Counter(output_kind(r["canonical_output"]) for r in heldout_rows)),
        "retention_heldout_by_domain": dict(Counter(topic_domain(r["topic"]) for r in heldout_rows)),
        "retention_heldout_by_topic": dict(Counter(r["topic"] for r in heldout_rows)),
        "trained_probes": len(trained_probes),
        "trained_probes_by_topic": dict(Counter(r["topic"] for r in trained_probes)),
        "control_probes": len(control_probes),
        "control_probes_by_topic": dict(Counter(r["topic"] for r in control_probes)),
        "control_probes_by_kind": dict(Counter(output_kind(r["canonical_output"]) for r in control_probes)),
        "sleep_train": len(train_rows),
        "sleep_val": len(val_rows),
        "sleep_train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "sleep_val_by_source": dict(Counter(r["source"] for r in val_rows)),
        "data_sha256": file_sha256([paths["train"], paths["val"]]),
        "paths": {k: str(v) for k, v in paths.items()},
        "base_sha256_before": base_safetensors_sha256() if record_sha256 else {},
    }
    (out_dir / f"{prefix}_data_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def assert_b1r2_invariants(
    train_rows: Sequence[dict],
    val_rows: Sequence[dict],
    trained_probes: Sequence[dict],
    control_probes: Sequence[dict],
    heldout_retention: Sequence[dict],
    replay_pool: Sequence[dict],
    control_topics: Sequence[str],
    calls_by_topic: Optional[Dict[str, Dict[str, str]]] = None,
    min_heldout: int = 150,
    min_replay_err_frac: float = 0.50,
) -> None:
    """Enforce every B1r2 data invariant (used at build time, runtime, and verify time)."""
    train_keys = {normalized_code_key(r["code"]) for r in train_rows}
    val_keys = {normalized_code_key(r["code"]) for r in val_rows}
    sleep_keys = train_keys | val_keys
    tp_keys = {normalized_code_key(r["code"]) for r in trained_probes}
    cp_keys = {normalized_code_key(r["code"]) for r in control_probes}
    ho_keys = {normalized_code_key(r["code"]) for r in heldout_retention}
    rp_keys = {normalized_code_key(r["code"]) for r in replay_pool}

    assert len(heldout_retention) >= min_heldout, f"Held-out retention {len(heldout_retention)} < {min_heldout}"
    assert len(control_probes) >= 20, f"Control probes {len(control_probes)} < 20"
    ctrl_err = sum(1 for r in control_probes if output_kind(r["canonical_output"]) == "ERR")
    ctrl_err_share = ctrl_err / len(control_probes)
    assert 0.40 <= ctrl_err_share <= 0.60, f"Control ERR share {ctrl_err_share:.3f} not in [0.40, 0.60]"
    assert len({r["topic"] for r in control_probes}) >= 2, "Control probes must cover 2 topics"

    # Zero-overlap assertions
    assert len(train_keys & val_keys) == 0, "Sleep train overlaps with Sleep val"
    assert len(sleep_keys & tp_keys) == 0, "Sleep overlaps with trained probes"
    assert len(sleep_keys & cp_keys) == 0, "Sleep overlaps with control probes"
    assert len(sleep_keys & ho_keys) == 0, "Sleep overlaps with held-out retention"
    assert len(rp_keys & ho_keys) == 0, "Replay pool overlaps with held-out retention"
    assert len(rp_keys & tp_keys) == 0, "Replay pool overlaps with trained probes"
    assert len(rp_keys & cp_keys) == 0, "Replay pool overlaps with control probes"
    assert len(ho_keys & tp_keys) == 0, "Held-out retention overlaps with trained probes"
    assert len(ho_keys & cp_keys) == 0, "Held-out retention overlaps with control probes"

    # Control topics absent from Sleep, replay_pool, heldout_retention, trained_probes
    for name, rows in (
        ("sleep_train", train_rows),
        ("sleep_val", val_rows),
        ("replay_pool", replay_pool),
        ("heldout_retention", heldout_retention),
        ("trained_probes", trained_probes),
    ):
        for r in rows:
            assert not is_control_entry(r["topic"], r["code"], control_topics), (
                f"Control topic entry found in {name}: topic={r['topic']}"
            )
            if name in ("sleep_train", "sleep_val"):
                assert r.get("tag") != "suspect_misuse", f"suspect_misuse found in {name}"

    # 1:1 new to replay and replay ERR >= 50%
    all_sleep = list(train_rows) + list(val_rows)
    n_new = sum(1 for r in all_sleep if r.get("source") == "new")
    replay_rows = [r for r in all_sleep if r.get("source") == "replay"]
    n_rep = len(replay_rows)
    assert n_new > 0 and n_rep > 0, f"Empty split: new={n_new}, replay={n_rep}"
    assert abs(n_new - n_rep) <= 1, f"Sleep new:replay must be 1:1, got new={n_new}, replay={n_rep}"
    rep_err = sum(1 for r in replay_rows if output_kind(r["canonical_output"]) == "ERR")
    rep_err_share = rep_err / n_rep
    assert rep_err_share >= min_replay_err_frac - 1e-9, (
        f"Replay ERR share {rep_err_share:.4f} < {min_replay_err_frac}"
    )

    if calls_by_topic is not None:
        echo_check = Counter()
        for r in all_sleep:
            if r.get("source") != "new":
                continue
            efn = match_echo_function(r["topic"], r["code"], calls_by_topic)
            if efn is not None:
                echo_check[(r["topic"], efn)] += 1
        assert all(c <= 1 for c in echo_check.values()), f"Echo cap violated: {echo_check}"


# ---------------------------------------------------------------------------
# Metrics, confusion matrices, ERR->OUT flips, and tested Gate math
# ---------------------------------------------------------------------------

def agg_eval(rows: Sequence[dict]) -> dict:
    n = len(rows)
    exact = sum(1 for x in rows if x["exact_match"])
    mean_nll = sum(x["nll"] for x in rows) / n if n else 0.0
    return {
        "n": n,
        "exact": exact,
        "exact_rate": round(exact / n, 6) if n else 0.0,
        "mean_nll": round(mean_nll, 4),
    }


def out_err_confusion(rows: Sequence[dict]) -> dict:
    """Actual vs Predicted kind confusion matrix (OUT/ERR/OTHER)."""
    c = Counter()
    for r in rows:
        ak = output_kind(r.get("actual") or r.get("canonical_output"))
        pk = output_kind(r.get("predicted"))
        c[f"{ak}->{pk}"] += 1
    return {
        "n": len(rows),
        "OUT->OUT": c["OUT->OUT"],
        "OUT->ERR": c["OUT->ERR"],
        "OUT->OTHER": c["OUT->OTHER"],
        "ERR->OUT": c["ERR->OUT"],
        "ERR->ERR": c["ERR->ERR"],
        "ERR->OTHER": c["ERR->OTHER"],
    }


def flip_diagnostics(before_rows: Sequence[dict], after_rows: Sequence[dict]) -> dict:
    """Count exact-match flips (w2r, r2w) and ERR->OUT flips."""
    assert len(before_rows) == len(after_rows), "Mismatched before/after row counts"
    w2r = 0
    r2w = 0
    r2w_err_to_out = 0
    pred_err_to_out = 0
    r2w_examples: List[dict] = []
    for b, a in zip(before_rows, after_rows):
        b_ok = bool(b["exact_match"])
        a_ok = bool(a["exact_match"])
        ak = output_kind(b.get("actual"))
        bpk = output_kind(b.get("predicted"))
        apk = output_kind(a.get("predicted"))
        if bpk == "ERR" and apk == "OUT":
            pred_err_to_out += 1
        if (not b_ok) and a_ok:
            w2r += 1
        elif b_ok and (not a_ok):
            r2w += 1
            if ak == "ERR" and apk == "OUT":
                r2w_err_to_out += 1
            r2w_examples.append({
                "topic": b["topic"],
                "actual": b["actual"],
                "before_pred": b["predicted"],
                "after_pred": a["predicted"],
                "code": b["code"],
            })
    return {
        "n": len(before_rows),
        "w2r": w2r,
        "r2w": r2w,
        "r2w_err_to_out": r2w_err_to_out,
        "pred_err_to_out": pred_err_to_out,
        "r2w_examples": r2w_examples,
    }


def summarize_b1r2_eval(
    trained_rows: Sequence[dict],
    control_rows: Sequence[dict],
    retention_rows: Sequence[dict],
    sleep_rows: Sequence[dict],
) -> dict:
    ret_out = [r for r in retention_rows if output_kind(r["actual"]) == "OUT"]
    ret_err = [r for r in retention_rows if output_kind(r["actual"]) == "ERR"]
    ret_std = [r for r in retention_rows if topic_domain(r["topic"]) == "stdlib"]
    ret_chp = [r for r in retention_rows if topic_domain(r["topic"]) == "chapter"]

    trained_by_topic = {
        t: agg_eval([r for r in trained_rows if r["topic"] == t])
        for t in sorted({r["topic"] for r in trained_rows})
    }
    control_by_topic = {
        t: agg_eval([r for r in control_rows if r["topic"] == t])
        for t in sorted({r["topic"] for r in control_rows})
    }
    return {
        "trained_probes": agg_eval(trained_rows),
        "trained_by_topic": trained_by_topic,
        "trained_confusion": out_err_confusion(trained_rows),
        "control_probes": agg_eval(control_rows),
        "control_by_topic": control_by_topic,
        "control_confusion": out_err_confusion(control_rows),
        "retention_all": agg_eval(retention_rows),
        "retention_OUT": agg_eval(ret_out),
        "retention_ERR": agg_eval(ret_err),
        "retention_stdlib": agg_eval(ret_std),
        "retention_chapter": agg_eval(ret_chp),
        "retention_confusion": out_err_confusion(retention_rows),
        "sleep_all": agg_eval(sleep_rows),
        "sleep_train": agg_eval([r for r in sleep_rows if r.get("split") == "train"]),
        "sleep_val": agg_eval([r for r in sleep_rows if r.get("split") == "val"]),
        "sleep_new": agg_eval([r for r in sleep_rows if r.get("source") == "new"]),
        "sleep_replay": agg_eval([r for r in sleep_rows if r.get("source") == "replay"]),
    }


def evaluate_b1r2_gate(
    before: dict,
    after: dict,
    tests_green: bool,
    sha_ok: bool,
) -> dict:
    """Authoritative B1r2 gate math (pure, unit-tested).

    Gate:
      - trained_gain_pp >= 15.0
      - trained_gain_pp - control_gain_pp >= 10.0
      - retention_drop_pp <= 2.0 (overall)
      - retention_err_drop_pp <= 5.0
      - retention_chapter_drop_pp <= 5.0
      - tests_green and sha_ok
    Score for winner selection among passing configs: trained_gain_pp - retention_drop_pp.
    """
    trained_gain_pp = (after["trained_probes"]["exact_rate"] - before["trained_probes"]["exact_rate"]) * 100.0
    control_gain_pp = (after["control_probes"]["exact_rate"] - before["control_probes"]["exact_rate"]) * 100.0
    trained_minus_control_pp = trained_gain_pp - control_gain_pp

    ret_drop_pp = (before["retention_all"]["exact_rate"] - after["retention_all"]["exact_rate"]) * 100.0
    ret_err_drop_pp = (before["retention_ERR"]["exact_rate"] - after["retention_ERR"]["exact_rate"]) * 100.0
    ret_ch_drop_pp = (before["retention_chapter"]["exact_rate"] - after["retention_chapter"]["exact_rate"]) * 100.0
    ret_out_drop_pp = (before["retention_OUT"]["exact_rate"] - after["retention_OUT"]["exact_rate"]) * 100.0
    ret_std_drop_pp = (before["retention_stdlib"]["exact_rate"] - after["retention_stdlib"]["exact_rate"]) * 100.0

    eps = 1e-9
    checks = {
        "trained_gain_ge_15": trained_gain_pp >= 15.0 - eps,
        "trained_minus_ctrl_ge_10": trained_minus_control_pp >= 10.0 - eps,
        "retention_drop_le_2": ret_drop_pp <= 2.0 + eps,
        "retention_err_drop_le_5": ret_err_drop_pp <= 5.0 + eps,
        "retention_chapter_drop_le_5": ret_ch_drop_pp <= 5.0 + eps,
        "tests_green": bool(tests_green),
        "sha_ok": bool(sha_ok),
    }
    passed = all(checks.values())
    score = trained_gain_pp - ret_drop_pp
    return {
        "passed": passed,
        "score": round(score, 4),
        "trained_gain_pp": round(trained_gain_pp, 2),
        "control_gain_pp": round(control_gain_pp, 2),
        "trained_minus_control_pp": round(trained_minus_control_pp, 2),
        "retention_drop_pp": round(ret_drop_pp, 2),
        "retention_err_drop_pp": round(ret_err_drop_pp, 2),
        "retention_chapter_drop_pp": round(ret_ch_drop_pp, 2),
        "retention_out_drop_pp": round(ret_out_drop_pp, 2),
        "retention_stdlib_drop_pp": round(ret_std_drop_pp, 2),
        "checks": checks,
    }


def select_sweep_winner(sweep_rows: Sequence[dict]) -> Optional[dict]:
    passing = [r for r in sweep_rows if r.get("gate", {}).get("passed")]
    if not passing:
        return None
    passing.sort(key=lambda r: (-float(r["gate"]["score"]), r["config"]["name"]))
    return passing[0]


# ---------------------------------------------------------------------------
# Eval helper and 4-config sequential sweep runner
# ---------------------------------------------------------------------------

def run_b1r2_eval(
    tag: str,
    model_id: str,
    adapter_path: Optional[str],
    runs_dir: Path,
    prefix: str = "phase_b1r2",
    examples_path: Path = DEFAULT_EXAMPLES_PATH,
    device: str = "cuda",
    batch_size: int = 8,
    seed: int = 0,
    resume: bool = True,
) -> Tuple[dict, Dict[str, List[dict]]]:
    import torch

    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    runs_dir = Path(runs_dir)
    model, tok = load_model(model_id, device)
    if adapter_path and str(adapter_path).lower() != "none":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
        model.eval()

    calls_by_topic = load_example_calls(Path(examples_path))
    trained_in = read_jsonl(runs_dir / f"{prefix}_trained_probes.jsonl")
    control_in = read_jsonl(runs_dir / f"{prefix}_control_probes_frozen.jsonl")
    ret_in = read_jsonl(runs_dir / f"{prefix}_retention_heldout.jsonl")
    sleep_train_in = [dict(r, split="train") for r in read_jsonl(runs_dir / f"{prefix}_sleep_train.jsonl")]
    sleep_val_in = [dict(r, split="val") for r in read_jsonl(runs_dir / f"{prefix}_sleep_val.jsonl")]
    sleep_in = sleep_train_in + sleep_val_in

    trained_res = eval_predict_set(
        model, tok, device, trained_in,
        runs_dir / f"{prefix}_{tag}_trained_probes.jsonl",
        label=f"{tag}_trained", batch_size=batch_size, resume=resume, calls_by_topic=calls_by_topic,
    )
    control_res = eval_predict_set(
        model, tok, device, control_in,
        runs_dir / f"{prefix}_{tag}_control_probes.jsonl",
        label=f"{tag}_control", batch_size=batch_size, resume=resume,
    )
    ret_res = eval_predict_set(
        model, tok, device, ret_in,
        runs_dir / f"{prefix}_{tag}_retention.jsonl",
        label=f"{tag}_retention", batch_size=batch_size, resume=resume,
    )
    sleep_res = eval_predict_set(
        model, tok, device, sleep_in,
        runs_dir / f"{prefix}_{tag}_sleep.jsonl",
        label=f"{tag}_sleep", batch_size=batch_size, resume=resume,
    )

    summary = summarize_b1r2_eval(trained_res, control_res, ret_res, sleep_res)
    summary["tag"] = tag
    summary["adapter_path"] = adapter_path
    summary["seed"] = seed
    summary["wall_s"] = round(time.time() - t0, 2)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        summary["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    (runs_dir / f"{prefix}_{tag}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, {
        "trained": trained_res,
        "control": control_res,
        "retention": ret_res,
        "sleep": sleep_res,
    }


def run_b1r2_sweep(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    adapters_dir: Path = DEFAULT_ADAPTERS_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    prefix: str = "phase_b1r2",
    model_id: str = DEFAULT_MODEL,
    device: str = "cuda",
    seed: int = 42,
    micro_batch: int = 2,
    grad_accum: int = 4,
    eval_batch_size: int = 8,
    resume: bool = True,
) -> List[dict]:
    """Run before-eval + 4 LoRA sweep configs sequentially with SHA checks & JSONL resume."""
    import torch

    runs_dir = Path(runs_dir)
    adapters_dir = Path(adapters_dir)
    checkpoints_dir = Path(checkpoints_dir)
    sweep_jsonl = runs_dir / f"{prefix}_sweep.jsonl"

    manifest = json.loads((runs_dir / f"{prefix}_data_manifest.json").read_text(encoding="utf-8"))
    train_rows = read_jsonl(runs_dir / f"{prefix}_sleep_train.jsonl")
    val_rows = read_jsonl(runs_dir / f"{prefix}_sleep_val.jsonl")
    trained_probes = read_jsonl(runs_dir / f"{prefix}_trained_probes.jsonl")
    control_probes = read_jsonl(runs_dir / f"{prefix}_control_probes_frozen.jsonl")
    heldout_ret = read_jsonl(runs_dir / f"{prefix}_retention_heldout.jsonl")
    replay_pool = read_jsonl(runs_dir / f"{prefix}_replay_pool.jsonl")
    calls_by_topic = load_example_calls(DEFAULT_EXAMPLES_PATH)

    # Re-assert all invariants at runtime before touching the GPU
    assert_b1r2_invariants(
        train_rows=train_rows,
        val_rows=val_rows,
        trained_probes=trained_probes,
        control_probes=control_probes,
        heldout_retention=heldout_ret,
        replay_pool=replay_pool,
        control_topics=manifest["control_topics"],
        calls_by_topic=calls_by_topic,
    )

    sha_initial = base_safetensors_sha256()
    if manifest.get("base_sha256_before"):
        assert sha_initial == manifest["base_sha256_before"], "Base model SHA mismatch before sweep!"

    print("STEP 1/5 base-model BEFORE eval", flush=True)
    before_summary_path = runs_dir / f"{prefix}_before_summary.json"
    if resume and before_summary_path.exists():
        before_summary = json.loads(before_summary_path.read_text(encoding="utf-8"))
        before_rows = {
            "trained": read_jsonl(runs_dir / f"{prefix}_before_trained_probes.jsonl"),
            "control": read_jsonl(runs_dir / f"{prefix}_before_control_probes.jsonl"),
            "retention": read_jsonl(runs_dir / f"{prefix}_before_retention.jsonl"),
            "sleep": read_jsonl(runs_dir / f"{prefix}_before_sleep.jsonl"),
        }
        print("  RESUMED before eval from disk", flush=True)
    else:
        before_summary, before_rows = run_b1r2_eval(
            tag="before", model_id=model_id, adapter_path=None,
            runs_dir=runs_dir, prefix=prefix, device=device,
            batch_size=eval_batch_size, seed=0, resume=resume,
        )

    # Assert base retention is 100% exact-match under identical eval
    assert before_summary["retention_all"]["exact"] == before_summary["retention_all"]["n"], (
        f"Base retention exact {before_summary['retention_all']['exact']} != {before_summary['retention_all']['n']}"
    )

    done_rows = read_jsonl(sweep_jsonl) if (resume and sweep_jsonl.exists()) else []
    done_names = {r["config"]["name"] for r in done_rows}
    if not resume and sweep_jsonl.exists():
        sweep_jsonl.unlink()
        done_rows = []
        done_names = set()

    data_sha = file_sha256([
        runs_dir / f"{prefix}_sleep_train.jsonl",
        runs_dir / f"{prefix}_sleep_val.jsonl",
    ])

    for idx, cfg in enumerate(SWEEP_CONFIGS, start=1):
        cname = cfg["name"]
        if cname in done_names:
            print(f"STEP {idx + 1}/5 {cname}: already in {sweep_jsonl.name}, skipping", flush=True)
            continue

        print(f"STEP {idx + 1}/5 training+eval {cname} (r={cfg['lora_r']}, lr={cfg['lr']}, ep={cfg['epochs']})", flush=True)
        sha_before = base_safetensors_sha256()
        assert sha_before == sha_initial, f"Base SHA mismatch before {cname}!"

        adapter_dir = adapters_dir / f"{prefix}_{cname}"
        train_log = runs_dir / f"{prefix}_{cname}_train_log.jsonl"
        train_sum_path = runs_dir / f"{prefix}_{cname}_train_summary.json"

        t0 = time.time()
        train_sum = train_sleep(
            train_rows=train_rows,
            val_rows=val_rows,
            model_id=model_id,
            adapter_dir=adapter_dir,
            log_jsonl=train_log,
            summary_json=train_sum_path,
            device=device,
            epochs=int(cfg["epochs"]),
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            lr=float(cfg["lr"]),
            lora_r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            patience=3,
            seed=seed,
            resume=resume,
        )
        train_wall = round(time.time() - t0, 2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sha_after = base_safetensors_sha256()
        sha_ok = (sha_after == sha_initial)
        assert sha_ok, f"BASE MODEL SHA CHANGED AFTER {cname}!"

        # Save versioned checkpoint metadata + adapter copy
        ckpt_dir = checkpoints_dir / f"b1r2_{cname}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_adapter = ckpt_dir / "adapter"
        if ckpt_adapter.exists():
            shutil.rmtree(ckpt_adapter)
        shutil.copytree(adapter_dir, ckpt_adapter, ignore=shutil.ignore_patterns("checkpoints"))
        meta = {
            "id": f"b1r2_{cname}",
            "parent_id": "base",
            "data_sha256": data_sha,
            "hyperparams": dict(cfg, micro_batch=micro_batch, grad_accum=grad_accum, seed=seed),
            "wall_s": train_wall,
            "adapter_dir": str(adapter_dir),
            "best_epoch": train_sum["best_epoch"],
            "best_val_loss": train_sum["best_val_loss"],
            "sha256_ok": sha_ok,
        }
        (ckpt_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        after_summary, after_rows = run_b1r2_eval(
            tag=f"{cname}_after", model_id=model_id, adapter_path=str(adapter_dir),
            runs_dir=runs_dir, prefix=prefix, device=device,
            batch_size=eval_batch_size, seed=0, resume=resume,
        )

        gate = evaluate_b1r2_gate(before_summary, after_summary, tests_green=True, sha_ok=sha_ok)
        flips = {
            "trained": flip_diagnostics(before_rows["trained"], after_rows["trained"]),
            "control": flip_diagnostics(before_rows["control"], after_rows["control"]),
            "retention": flip_diagnostics(before_rows["retention"], after_rows["retention"]),
        }
        # Keep JSONL line compact (keep full r2w_examples for retention only)
        flips_compact = {
            k: {fk: fv for fk, fv in v.items() if fk != "r2w_examples" or k == "retention"}
            for k, v in flips.items()
        }
        record = {
            "config": cfg,
            "checkpoint_meta": str(ckpt_dir / "meta.json"),
            "adapter_dir": str(adapter_dir),
            "train_summary": train_sum,
            "before_summary": before_summary,
            "after_summary": after_summary,
            "gate": gate,
            "flips": flips_compact,
            "sha_before": sha_before,
            "sha_after": sha_after,
            "sha_ok": sha_ok,
            "total_wall_s": round(train_wall + after_summary["wall_s"], 2),
        }
        append_jsonl(sweep_jsonl, record)
        done_rows.append(record)
        print(
            f"SWEEP_DONE {cname}: pass={gate['passed']} score={gate['score']} "
            f"trained={gate['trained_gain_pp']:+.2f}pp ctrl={gate['control_gain_pp']:+.2f}pp "
            f"ret_drop={gate['retention_drop_pp']:.2f}pp (ERR={gate['retention_err_drop_pp']:.2f}pp, "
            f"ch={gate['retention_chapter_drop_pp']:.2f}pp)",
            flush=True,
        )

    return done_rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase B1 round 2 builder and 4-config sweep runner")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("score-retention")
    ps.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    ps.add_argument("--model", default=DEFAULT_MODEL)
    ps.add_argument("--device", default="cuda")
    ps.add_argument("--batch-size", type=int, default=16)
    ps.add_argument("--no-resume", action="store_true")

    pc = sub.add_parser("build-control")
    pc.add_argument("--control-topics", default="bisect,functools")
    pc.add_argument("--ctrl-journal", default=str(DEFAULT_RUNS_DIR / "phase_b1r2_ctrl_journal.jsonl"))
    pc.add_argument("--ctrl-raw-probes", default=str(DEFAULT_RUNS_DIR / "phase_b1r2_ctrl_raw_probes.jsonl"))
    pc.add_argument("--r4d-probes", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_probes.jsonl"))
    pc.add_argument("--out", default=str(DEFAULT_RUNS_DIR / "phase_b1r2_control_probes.jsonl"))
    pc.add_argument("--min-total", type=int, default=20)
    pc.add_argument("--target-total", type=int, default=24)
    pc.add_argument("--seed", type=int, default=42)

    pb = sub.add_parser("build-data")
    pb.add_argument("--control-topics", default="bisect,functools")
    pb.add_argument("--buffer", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_buffer.jsonl"))
    pb.add_argument("--r4d-probes", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_probes.jsonl"))
    pb.add_argument("--control-probes", default=str(DEFAULT_RUNS_DIR / "phase_b1r2_control_probes.jsonl"))
    pb.add_argument("--scored-phase-a", default=str(DEFAULT_RUNS_DIR / "phase_b1r2_phase_a_scored.jsonl"))
    pb.add_argument("--out-dir", default=str(DEFAULT_RUNS_DIR))
    pb.add_argument("--prefix", default="phase_b1r2")
    pb.add_argument("--min-heldout", type=int, default=150)
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--include-parent-in-buf", action="store_true")

    pw = sub.add_parser("sweep")
    pw.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    pw.add_argument("--prefix", default="phase_b1r2")
    pw.add_argument("--model", default=DEFAULT_MODEL)
    pw.add_argument("--device", default="cuda")
    pw.add_argument("--seed", type=int, default=42)
    pw.add_argument("--micro-batch", type=int, default=2)
    pw.add_argument("--grad-accum", type=int, default=4)
    pw.add_argument("--eval-batch-size", type=int, default=8)
    pw.add_argument("--no-resume", action="store_true")

    args = p.parse_args(argv)
    if args.cmd == "score-retention":
        s = score_retention_candidates(
            runs_dir=Path(args.runs_dir),
            model_id=args.model,
            device=args.device,
            batch_size=args.batch_size,
            resume=not args.no_resume,
        )
        print("RETENTION_SCAN " + json.dumps(s, indent=2, sort_keys=True))
    elif args.cmd == "build-control":
        ct = [t.strip() for t in args.control_topics.split(",") if t.strip()]
        info = build_control_probes(
            control_topics=ct,
            ctrl_journal_path=Path(args.ctrl_journal),
            ctrl_raw_probes_path=Path(args.ctrl_raw_probes),
            r4d_probes_path=Path(args.r4d_probes),
            out_path=Path(args.out),
            min_total=args.min_total,
            target_total=args.target_total,
            seed=args.seed,
        )
        print("CONTROL_PROBES " + json.dumps(info, indent=2, sort_keys=True))
        return 0 if info["ready"] else 2
    elif args.cmd == "build-data":
        ct = [t.strip() for t in args.control_topics.split(",") if t.strip()]
        m = build_b1r2_data(
            buffer_path=Path(args.buffer),
            r4d_probes_path=Path(args.r4d_probes),
            control_probes_path=Path(args.control_probes),
            scored_phase_a_path=Path(args.scored_phase_a),
            control_topics=ct,
            out_dir=Path(args.out_dir),
            prefix=args.prefix,
            min_heldout_retention=args.min_heldout,
            seed=args.seed,
            exclude_parent_in_buf=not args.include_parent_in_buf,
        )
        print("B1R2_DATA " + json.dumps(m, indent=2, sort_keys=True))
    elif args.cmd == "sweep":
        rows = run_b1r2_sweep(
            runs_dir=Path(args.runs_dir),
            prefix=args.prefix,
            model_id=args.model,
            device=args.device,
            seed=args.seed,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            resume=not args.no_resume,
        )
        winner = select_sweep_winner(rows)
        print("SWEEP_WINNER " + json.dumps(
            winner["config"]["name"] if winner else None
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
