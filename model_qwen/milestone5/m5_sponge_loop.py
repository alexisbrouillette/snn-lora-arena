"""Milestone 5 live sponge loop: awake (route/spawn/generate) -> sleep (train+freeze) -> eval.

One pass over the Exercism curriculum (--bench exercism, default) or the
chapter book (--bench chapters). Train exercises are attempted open-book
(pass@k with traceback retries, optional Qwen3-8B hint; chapters: the task's
"doc" is prepended as Reference and hints are forced off); only
pytest-passing (clean problem prompt -> verified code) pairs enter a column's
sleep buffer. When a buffer reaches --min-sleep-buf the column sleeps (real
sleep_train_step, up to --sleep-steps steps with early stop below
--sleep-stop-loss only once --sleep-min-steps is reached), freezes, is hashed
and offloaded to CPU. Routing uses routing_text() (core problem + def line,
boilerplate stripped). Eval runs closed-book, 1 greedy shot, 0 hints, Col 0
only before the stream, router-routed after it: exercism tiers A (all train),
B (variants), C (held-out eval); chapter tiers A (first 4 train per chapter
by slug), C (all eval). --probe-only N runs closed@1/open@3 per chapter
(phase=probe lines, no sleep) for the go gate.
True cluster labels are used ONLY for logging/metrics
(jsonl + purity), never for routing or spawning.

Tests inject a tiny model (col0_loader) plus fake generate_fn/hinter_fn, so no
weights are downloaded. Real runs load --base-model (default Qwen/Qwen3-1.7B).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager
from typing import Dict, List, Optional

import torch
from torch import Tensor, nn

HERE = os.path.dirname(os.path.abspath(__file__))
M4 = os.path.normpath(os.path.join(HERE, "..", "milestone4_gate1"))
for p in (HERE, M4):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from col0_loader import TINY_MODEL, hashes_identical, load_col0, sha256_state_dict  # noqa: E402
from m4_cls_loop import _append_jsonl, build_sup, encode_prompt, encode_text, turn_embedding  # noqa: E402
from m4_cls_loop import sleep_train_step as _m4_sleep_train_step  # noqa: E402
from m5_code_bench import (  # noqa: E402
    DEFAULT_DATA_DIR, extract_python_code, load_exercises, load_variants,
    routing_text, verify_solution,
)
from probe_col0 import HINT_SYS, _generate as _probe_generate, _generate_counted as _probe_generate_counted, _load_hinter, strip_hint_code  # noqa: E402
from proto_router import ProtoKeyRouter  # noqa: E402
from residual_col import ResidualColumnBank, resolve_layer_indices  # noqa: E402

DEFAULT_BASE_MODEL = "Qwen/Qwen3-1.7B"


@contextmanager
def active_column(bank: ResidualColumnBank, col_id: int, device):
    """Only `col_id` on `device` during the turn; back to CPU afterwards (0 = Col 0 only)."""
    col_id = int(col_id)
    prev = bank.active_columns
    if col_id == 0:
        bank.active_columns = set()
        try:
            yield
        finally:
            bank.active_columns = prev
        return
    col = bank.get_column(col_id)
    col.to(device)
    bank.active_columns = {col_id}
    try:
        yield
    finally:
        bank.active_columns = prev
        col.to("cpu")
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _tier_of(exercise: dict) -> str:
    """Eval tier: explicit 'tier' wins, else split train->A, variant->B, eval->C."""
    tier = exercise.get("tier")
    if tier in ("A", "B", "C"):
        return tier
    return {"train": "A", "variant": "B", "eval": "C"}.get(exercise.get("split", "train"), "A")


def _open_book_prompt(exercise: dict) -> str:
    """Awake prompt: task doc as Reference when present, else the clean prompt."""
    doc = exercise.get("doc")
    if doc:
        return "Reference:\n" + str(doc) + "\n\n" + exercise["prompt"]
    return exercise["prompt"]


def _first_n_per_chapter(exercises, n: int) -> List[dict]:
    """First n tasks per chapter (cluster), by slug order; chapters sorted."""
    groups: Dict[str, List[dict]] = defaultdict(list)
    for ex in exercises:
        groups[ex.get("cluster", "unknown")].append(ex)
    out: List[dict] = []
    for chapter in sorted(groups):
        out.extend(sorted(groups[chapter], key=lambda e: e.get("slug", ""))[: int(n)])
    return out


def chapter_grouped_order(exercises, seed: int = 0) -> List[dict]:
    """Train stream for chapters: chapters (clusters) shuffled by seed, each
    chapter's tasks contiguous (input order kept inside a chapter). The
    chapter id is never passed to routing/spawn -- only grouping here."""
    groups: Dict[str, List[dict]] = {}
    for ex in exercises:
        groups.setdefault(ex.get("cluster", "unknown"), []).append(ex)
    chapters = list(groups)
    random.Random(seed).shuffle(chapters)
    return [ex for ch in chapters for ex in groups[ch]]


def router_purity_offline(model, tok, exercises, use_routing_text=True, cap=512,
                          tau_novel=0.3, m_keys=2, text_fn=None) -> float:
    """Greedy-proto router purity offline (no stream/sleep): embed each
    exercise in order with the real router rule (spawn on route==0, else
    assign + observe) and return purity vs the true cluster labels,
    sum(majority per column)/N in [0, 1]. Texts default to routing_text;
    pass use_routing_text=False for the old full-prompt baseline."""
    exercises = list(exercises)
    if not exercises:
        return 0.0

    def _text(e):
        if text_fn is not None:
            return text_fn(e)
        if use_routing_text:
            return routing_text(e)
        return e.get("prompt", "") if isinstance(e, dict) else str(e)

    embs = [turn_embedding(model, tok, _text(e), cap) for e in exercises]
    router = ProtoKeyRouter(int(embs[0].shape[0]), m_keys=m_keys, tau_novel=tau_novel)
    assignments = []
    next_col = 1
    for emb, ex in zip(embs, exercises):
        route = router.route(emb)
        if route.column == 0:
            col = next_col
            next_col += 1
            router.init_col(col, torch.stack([emb] * router.m_keys))
        else:
            col = route.column
            router.observe(col, emb)
        assignments.append((col, ex.get("cluster", "unknown") if isinstance(ex, dict) else "unknown"))
    by_col: Dict[int, Counter] = defaultdict(Counter)
    for col_id, cl in assignments:
        by_col[col_id][cl] += 1
    return sum(c.most_common(1)[0][1] for c in by_col.values()) / len(assignments)


def compute_turn_embedding(model, tok, text: str, cap: int) -> Tensor:
    """Back-compat alias: Col 0 embedding via the tokenizer (m4 turn_embedding)."""
    return turn_embedding(model, tok, text, cap)


def sleep_train_step(model, prompt_ids, target_ids, wrong_ids=None, cap=512, lam=0.1, margin=0.5):
    """m4 sleep step (CE + negative-margin). wrong_ids=None -> wrong=target (aux constant, pure CE)."""
    return _m4_sleep_train_step(model, prompt_ids, target_ids,
                                 list(target_ids) if wrong_ids is None else wrong_ids, cap, lam, margin)



def _peak_mib(device) -> float:
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    return 0.0


def _wrong_code(code: str) -> str:
    lines = [l for l in str(code).splitlines() if l.strip()]
    return "\n".join(lines[:-1]) if len(lines) > 1 else "pass"


def _default_generate(model, tok, prompt, max_new_tokens, sample=False, temp=0.6, system=None) -> str:
    text, n_new = _probe_generate_counted(model, tok, prompt, max_new_tokens, sample=sample, temp=temp, system=system)
    _default_generate.last_n_new = n_new  # callers read this to flag truncation
    return text


_default_generate.last_n_new = None


def strip_think(text: str) -> str:
    """Remove <think>...</think> blocks (an unclosed block runs to the end)."""
    if not text:
        return ""
    out = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    out = re.sub(r"<think>.*", "", out, flags=re.DOTALL)
    if "</think>" in out:  # stray close with no open: code follows it
        out = out.split("</think>", 1)[1]
    return out.strip()


def _attempt_diag(raw, res, max_new_tokens, n_new=None, tok=None) -> dict:
    """Per-attempt failure diagnostics for probe jsonl lines."""
    if n_new is not None:
        truncated = int(n_new) >= int(max_new_tokens)
    elif tok is not None:
        try:
            truncated = len(tok.encode(raw or "", add_special_tokens=False)) >= int(max_new_tokens)
        except Exception:
            truncated = False
    else:
        truncated = False
    return {
        "rc": None if res is None else int(res.get("returncode", -1)),
        "truncated": bool(truncated),
        "has_think_tag": "<think>" in (raw or ""),
        "tb_tail": ("" if res is None else (res.get("traceback", "") or ""))[-120:],
        "raw_tail": (raw or "")[-600:],
        "n_new": None if n_new is None else int(n_new),
    }


def load_base_model(base_model: str, device):
    """Load Col 0 + tokenizer. Tiny test model has no tokenizer (byte fallback in m4 encoders)."""
    model = load_col0(base_model, device)
    if base_model == TINY_MODEL:
        return model, None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base_model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Milestone 5 live sponge loop")
    p.add_argument("--base-model", "--model", dest="base_model", default=DEFAULT_BASE_MODEL)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p.add_argument("--output", default=os.path.join(HERE, "runs", "m5_live.jsonl"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--bench", choices=("exercism", "chapters"), default="exercism",
                   help="exercism curriculum or m5_chapter_bench chapter tasks")
    p.add_argument("--probe-only", type=int, default=0,
                   help="probe only: N train tasks per chapter, closed@1 + open@3, no sleep")
    p.add_argument("--pass-k", "--open-k", dest="pass_k", type=int, default=3)
    p.add_argument("--hint-k", type=int, default=0)
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--sleep-steps", type=int, default=48)
    p.add_argument("--sleep-stop-loss", type=float, default=0.01,
                   help="stop a sleep early when a step loss falls below this (0=off)")
    p.add_argument("--sleep-min-steps", type=int, default=20,
                   help="never early-stop a sleep before this many steps")
    p.add_argument("--min-sleep-buf", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--m-keys", type=int, default=2)
    p.add_argument("--tau-novel", type=float, default=0.3)
    p.add_argument("--seq", type=int, default=512)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--max-steps", type=int, default=None)
    args = p.parse_args(argv)
    if args.bench == "chapters":
        args.hint_k = 0  # chapter bench: no teacher calls, hinter never loaded
    return args


def run_sponge_loop(
    exercises: List[dict],
    device: str = "cpu",
    pass_k: int = 3,
    min_sleep_buf: int = 2,
    max_steps: Optional[int] = None,
    resume: bool = False,
    *,
    base_model: str = DEFAULT_BASE_MODEL,
    model: Optional[nn.Module] = None,
    tok=None,
    generate_fn=None,
    hinter_fn=None,
    hinter_loader=None,
    output=None,
    seed: int = 0,
    data_dir: str = DEFAULT_DATA_DIR,
    hint_k: int = 0,
    temp: float = 0.6,
    sleep_steps: int = 48,
    sleep_stop_loss: float = 0.01,
    sleep_min_steps: int = 20,
    bench: str = "exercism",
    probe_only: int = 0,
    variant_exercises=None,
    lr: float = 1e-3,
    rank: int = 64,
    m_keys: int = 2,
    tau_novel: float = 0.3,
    seq: int = 512,
    max_new_tokens: int = 512,
    shuffle: bool = True,
    intro_loader=None,
    **kw,
) -> dict:
    """One shuffled pass: eval_before (Col 0) -> awake/sleep stream -> eval_after (routed)."""
    base_model = kw.pop("model_name", base_model)
    out_path = output or kw.pop("output_path", None) or kw.pop("out_jsonl", None) \
        or os.path.join(HERE, "runs", "m5_live.jsonl")
    if kw:
        raise TypeError(f"run_sponge_loop got unexpected kwargs: {sorted(kw)}")
    generate_fn = generate_fn or _default_generate
    dev = str(device)
    torch.manual_seed(seed)
    if torch.device(dev).type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    if model is None:
        model, tok = load_base_model(base_model, dev)
    cfg = model.config
    hidden = int(getattr(cfg, "hidden_size", None) or getattr(cfg, "n_embd"))
    num_layers = int(getattr(cfg, "num_hidden_layers", 0) or 0)
    bank = ResidualColumnBank(
        model, hidden_size=hidden, rank=rank,
        layer_indices=resolve_layer_indices(num_layers) if num_layers else None,
    )
    router = ProtoKeyRouter(hidden, m_keys=m_keys, tau_novel=tau_novel)
    cap = min(seq, int(getattr(cfg, "max_position_embeddings", seq) or seq))
    col0_hash = sha256_state_dict(model)

    bench = str(bench)
    if bench not in ("exercism", "chapters"):
        raise ValueError(f"bench must be 'exercism' or 'chapters', got {bench!r}")
    if bench == "chapters":
        hint_k = 0  # forced: no teacher calls, hinter is never loaded
    all_exercises = list(exercises) + list(variant_exercises or [])
    train = [e for e in all_exercises if _tier_of(e) == "A"]
    variant_ex = [e for e in all_exercises if _tier_of(e) == "B"]
    eval_ex = [e for e in all_exercises if _tier_of(e) == "C"]
    if bench == "chapters":
        # Tier A = consolidation slice (first 4 train per chapter by slug);
        # Tier C = all eval tasks; no variant tier.
        tiers = {"A": _first_n_per_chapter(train, 4), "B": [], "C": eval_ex}
    else:
        tiers = {"A": train, "B": variant_ex, "C": eval_ex}
    if shuffle:
        train = chapter_grouped_order(train, seed) if bench == "chapters" \
            else random.Random(seed).sample(train, len(train))
    if max_steps is not None:
        train = train[:max_steps]

    resume_done = set()
    if resume and os.path.exists(out_path):
        with open(out_path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if rec.get("phase") == "awake" and rec.get("slug"):
                    resume_done.add(rec["slug"])
    if os.path.dirname(os.path.abspath(out_path)):
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    total_steps = len(train) + 2 * (len(train) + len(variant_ex) + len(eval_ex))
    step_i = 0

    def next_step(label):
        nonlocal step_i
        step_i += 1
        print(f"STEP {step_i}/{total_steps} {label}", flush=True)

    def emit(rec):
        _append_jsonl(out_path, rec)

    # Hinter: injected fake, or lazily loaded real Qwen3-8B (freed before each Sleep).
    hinter = {"pair": None, "calls": 0, "loads": 0}

    def get_hint(q: str) -> str:
        hinter["calls"] += 1
        if hinter_fn is not None:
            raw = hinter_fn(q)
        else:
            if hinter["pair"] is None:
                hinter["pair"] = (hinter_loader or _load_hinter)()
                hinter["loads"] += 1
                print("  [hinter] loaded", flush=True)
            hm, ht = hinter["pair"]
            raw = _probe_generate(hm, ht, q, 120, sample=False, system=HINT_SYS)
        return strip_hint_code(raw)[0]

    def free_hinter():
        if hinter["pair"] is not None:
            hinter["pair"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    sleep_buffers: Dict[int, List[dict]] = {}
    sleep_log: List[dict] = []
    awake_via_hint: Dict[str, bool] = {}
    frozen_records: Dict[int, dict] = {}
    assignments = []  # (route_col, true cluster) — metrics/logging only
    next_col = 1
    skipped = 0

    def do_sleep(col_id: int) -> None:
        items = sleep_buffers.get(col_id, [])
        if not items or col_id == 0 or col_id in router.frozen:
            return
        free_hinter()
        print(f"[sleep] col {col_id} buffer={len(items)} steps<={sleep_steps} "
              f"stop_loss={sleep_stop_loss} min_steps={sleep_min_steps} lr={lr}", flush=True)
        col = bank.get_column(col_id)
        params = col.trainable_parameters()
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
        steps_used = 0
        with active_column(bank, col_id, dev):
            for s in range(sleep_steps):
                item = items[s % len(items)]
                loss, ce, _aux = sleep_train_step(
                    model,
                    encode_prompt(tok, item["prompt"]),
                    encode_text(tok, item["code"]),
                    encode_text(tok, _wrong_code(item["code"])),
                    cap,
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                if col_id not in router.frozen:
                    router.observe(col_id, turn_embedding(model, tok, item.get("routing_text", item["prompt"]), cap))
                steps_used = s + 1
                step_loss = float(loss.detach())
                print(f"  SUBSTEP sleep col={col_id} {s + 1}/{sleep_steps} loss={step_loss:.4f} "
                      f"ce={float(ce.detach()):.4f}", flush=True)
                if sleep_stop_loss and step_loss < float(sleep_stop_loss) \
                        and (s + 1) >= int(sleep_min_steps):
                    print(f"  SUBSTEP sleep col={col_id} early_stop at step {s + 1} "
                          f"loss={step_loss:.4f} < {sleep_stop_loss}", flush=True)
                    break
        sleep_log.append({"col": int(col_id), "steps_used": int(steps_used),
                          "sleep_steps": int(sleep_steps)})
        print(f"[sleep] col {col_id} steps_used={steps_used}/{sleep_steps}", flush=True)
        bank.freeze_column(col_id)
        router.freeze_col(col_id)
        frozen_records[col_id] = {"weights": sha256_state_dict(col), "keys": router.col_key_hash(col_id),
                                  "sleep_steps_used": int(steps_used)}
        col.to("cpu")
        sleep_buffers[col_id] = []
        print(f"[freeze] col {col_id} frozen+cpu keys={frozen_records[col_id]['keys'][:8]}", flush=True)

    def run_eval(phase: str):
        """Closed-book eval over tiers A/B/C: temp 0, 1 greedy shot, 0 hints,
        no traceback. Returns (tierC per-cluster, per-tier per-cluster,
        per-tier [pass, n] counts, hint calls made)."""
        per_tier: Dict[str, Dict[str, List[int]]] = {}
        counts: Dict[str, List[int]] = {}
        calls_before = hinter["calls"]
        for tier in ("A", "B", "C"):
            per: Dict[str, List[int]] = defaultdict(lambda: [0, 0])
            n_pass = 0
            for ex in tiers[tier]:
                next_step(f"{phase} tier{tier} {ex['slug']}")
                route_col = 0
                if phase == "eval_after":
                    with active_column(bank, 0, dev):
                        emb = turn_embedding(model, tok, routing_text(ex), cap)
                    route_col = router.route(emb).column
                with active_column(bank, route_col, dev):
                    raw = generate_fn(model, tok, ex["prompt"], max_new_tokens, sample=False, temp=0.0)
                res = verify_solution(ex, extract_python_code(strip_think(raw)))
                passed = bool(res["passed"])
                n_pass += int(passed)
                st = per[ex.get("cluster", "unknown")]
                st[0] += int(passed); st[1] += 1
                print(f"  SUBSTEP {phase} tier={tier} slug={ex['slug']} route_col={route_col} passed={passed}", flush=True)
                emit({"phase": phase, "slug": ex["slug"], "cluster": ex.get("cluster", "unknown"),
                      "split": ex.get("split", "eval"), "tier": tier,
                      "awake_via_hint": bool(awake_via_hint.get(ex["slug"], False)) if tier == "A" else False,
                      "route_col": int(route_col), "spawned": False,
                      "passed": passed, "attempts": 1, "hint_calls": 0, "peak_vram_mib": _peak_mib(dev)})
            per_tier[tier] = {k: list(v) for k, v in per.items()}
            counts[tier] = [n_pass, len(tiers[tier])]
        return per_tier.get("C", {}), per_tier, counts, hinter["calls"] - calls_before

    if probe_only and int(probe_only) > 0:
        # Probe (go gate): closed@1 (no doc, greedy) and open@3 (doc +
        # traceback, 1 greedy + temp retries) on the first N train tasks per
        # chapter by slug. Writes phase=probe lines, prints a per-chapter
        # table, never sleeps/spawns. Col 0 only.
        probe_tasks = _first_n_per_chapter(train, int(probe_only))
        probe_table: Dict[str, Dict[str, List[int]]] = {}
        probe_records: List[dict] = []
        for ex in probe_tasks:
            chapter = ex.get("cluster", "unknown")
            probe_table.setdefault(chapter, {"closed": [0, 0], "open": [0, 0]})
            for mode, limit in (("closed", 1), ("open", 3)):
                next_step(f"probe {mode} {ex['slug']}")
                base = ex["prompt"] if mode == "closed" else _open_book_prompt(ex)
                passed = False
                attempts = 0
                tb = ""
                attempts_detail = []
                with active_column(bank, 0, dev):
                    for k in range(limit):
                        cur = base if k == 0 or not tb else (
                            f"{base}\n\nPrevious attempt failed pytest with:\n{tb}\n"
                            "Fix the code and return ONLY Python.")
                        try:
                            generate_fn.last_n_new = None
                        except Exception:
                            pass
                        raw = generate_fn(model, tok, cur, max_new_tokens, sample=(k > 0),
                                          temp=(0.0 if k == 0 else temp))
                        attempts += 1
                        cand = extract_python_code(strip_think(raw))
                        res = verify_solution(ex, cand)
                        detail = _attempt_diag(raw, res, max_new_tokens,
                                               n_new=getattr(generate_fn, "last_n_new", None), tok=tok)
                        detail.update({"k": k + 1, "passed": bool(res["passed"])})
                        attempts_detail.append(detail)
                        if res["passed"]:
                            passed = True
                            break
                        tb = res.get("traceback", "")
                st = probe_table[chapter][mode]
                st[0] += int(passed); st[1] += 1
                last_d = attempts_detail[-1] if attempts_detail else {}
                rec = {"phase": "probe", "mode": mode, "slug": ex["slug"],
                       "cluster": chapter, "chapter": chapter,
                       "split": ex.get("split", "train"),
                       "passed": bool(passed), "attempts": attempts, "hint_calls": 0,
                       "rc": last_d.get("rc"), "truncated": bool(last_d.get("truncated", False)),
                       "has_think_tag": bool(last_d.get("has_think_tag", False)),
                       "tb_tail": last_d.get("tb_tail", ""), "attempts_detail": attempts_detail,
                       "peak_vram_mib": _peak_mib(dev)}
                probe_records.append(rec)
                emit(rec)
                print(f"  SUBSTEP probe mode={mode} slug={ex['slug']} chapter={chapter} "
                      f"passed={passed} attempts={attempts} rc={last_d.get('rc')} "
                      f"truncated={last_d.get('truncated')} think={last_d.get('has_think_tag')}", flush=True)
        print("[probe] chapter | closed@1 | open@3", flush=True)
        for chapter in sorted(probe_table):
            c, o = probe_table[chapter]["closed"], probe_table[chapter]["open"]
            print(f"[probe] {chapter} | {c[0]}/{c[1]} | {o[0]}/{o[1]}", flush=True)
        assert hinter["loads"] == 0 and hinter["calls"] == 0, "probe must not use the hinter"
        ok = hashes_identical(col0_hash, sha256_state_dict(model))
        bank.close()
        return {
            "bit_identity_ok": bool(ok), "n_columns": 0, "columns_spawned": 0,
            "n_frozen_cols": 0, "router_accuracy": 0.0,
            "eval_before": {}, "eval_after": {},
            "tiers_before": {}, "tiers_after": {}, "tier_summary": {},
            "counts_before": {}, "counts_after": {},
            "sleep_log": [], "awake_via_hint": {},
            "hint_calls": hinter["calls"], "hint_calls_in_eval": 0,
            "hinter_loads": hinter["loads"], "peak_vram_mib": _peak_mib(dev),
            "steps": step_i, "skipped_resume": 0, "col0_hash": col0_hash,
            "frozen": {}, "assignments": [], "sleep_buffers": {},
            "bench": bench, "probe_only": int(probe_only),
            "probe_table": probe_table, "probe_records": probe_records,
            "_bank": bank, "_router": router, "_model": model,
        }

    eval_before, tiers_before, counts_before, hint_eval_before = run_eval("eval_before")

    # ---------------- Awake stream (train only) ----------------
    for ex in train:
        slug = ex["slug"]
        next_step(f"awake {slug}")
        if slug in resume_done:
            skipped += 1
            print(f"[resume] skip {slug}", flush=True)
            continue
        prompt = ex["prompt"]
        rtext = routing_text(ex)  # routing embedding: core problem only
        with active_column(bank, 0, dev):
            emb = turn_embedding(model, tok, rtext, cap)
        route = router.route(emb)
        spawned = False
        if route.column == 0:  # novel (or no keys yet) — cluster label never consulted
            route_col = next_col
            next_col += 1
            bank.add_column(route_col)
            # shortcut: stream has 1 embedding but init_col needs m_keys rows; seed duplicates, sleep observe() diversifies.
            router.init_col(route_col, torch.stack([emb] * router.m_keys))
            spawned = True
            print(f"[spawn] col {route_col} (cos={route.cosine:.3f} surprise={route.surprise:.3f})", flush=True)
        else:
            route_col = route.column
        assignments.append((int(route_col), ex.get("cluster", "unknown")))

        # Awake prompts are open-book: for chapter tasks the task "doc" is
        # prepended as Reference (+ traceback/hint on retries); otherwise the
        # clean problem prompt only. intro_loader is accepted for
        # back-compat and ignored. The sleep buffer below stores ONLY the
        # clean problem prompt (no doc) -> verified code.
        ob_base = _open_book_prompt(ex)

        attempts = 0
        passed = False
        passed_open = False
        code = ""
        tb = ""
        hint_calls_ex = 0
        with active_column(bank, route_col, dev):
            for k in range(pass_k):
                cur = ob_base if k == 0 or not tb else (
                    f"{ob_base}\n\nPrevious attempt failed pytest with:\n{tb}\nFix the code and return ONLY Python.")
                raw = generate_fn(model, tok, cur, max_new_tokens, sample=(k > 0),
                                  temp=(0.0 if k == 0 else temp))
                attempts += 1
                cand = extract_python_code(strip_think(raw))
                res = verify_solution(ex, cand)
                if res["passed"]:
                    passed, passed_open, code = True, True, cand
                    break
                code, tb = cand, res.get("traceback", "")
            if not passed and hint_k > 0:
                q = f"{prompt}\n\nFailed code:\n{code}\n\npytest output:\n{tb}"[:3000]
                hint_text = get_hint(q)
                hint_calls_ex = 1
                for k in range(hint_k):
                    hp = (f"{ob_base}\n\nHint: {hint_text}\n\nPrevious attempt failed pytest with:\n{tb}"
                          "\nFix the code and return ONLY Python.")
                    raw = generate_fn(model, tok, hp, max_new_tokens, sample=(k > 0), temp=temp)
                    attempts += 1
                    cand = extract_python_code(strip_think(raw))
                    res = verify_solution(ex, cand)
                    if res["passed"]:
                        passed, code = True, cand
                        break
                    code, tb = cand, res.get("traceback", "")
        via_hint = bool(passed and not passed_open)
        awake_via_hint[slug] = via_hint
        print(f"  SUBSTEP awake slug={slug} route_col={route_col} passed={passed} attempts={attempts} hint={hint_calls_ex} via_hint={via_hint}", flush=True)

        if passed and route_col != 0 and route_col not in router.frozen:
            # ONLY clean (problem prompt -> verified code): no hint, no traceback.
            sleep_buffers.setdefault(route_col, []).append(
                {"prompt": prompt, "code": code, "routing_text": rtext})
            if len(sleep_buffers[route_col]) >= min_sleep_buf:
                do_sleep(route_col)

        emit({"phase": "awake", "slug": slug, "cluster": ex.get("cluster", "unknown"),
              "split": ex.get("split", "train"), "tier": "A",
              "awake_via_hint": via_hint,
              "route_col": int(route_col), "spawned": bool(spawned),
              "passed": bool(passed), "attempts": attempts, "hint_calls": hint_calls_ex,
              "peak_vram_mib": _peak_mib(dev)})

    for col_id in sorted(sleep_buffers):
        if sleep_buffers[col_id]:
            do_sleep(col_id)

    eval_after, tiers_after, counts_after, hint_eval_after = run_eval("eval_after")

    hint_calls_in_eval = hint_eval_before + hint_eval_after
    assert hint_calls_in_eval == 0, f"eval made {hint_calls_in_eval} hint calls"
    if bench == "chapters":
        assert hinter["loads"] == 0 and hinter["calls"] == 0, \
            "chapters bench must never load/use the hinter"

    # Router accuracy = purity of routed column vs true cluster (awake assignments).
    by_col: Dict[int, Counter] = defaultdict(Counter)
    for col_id, cl in assignments:
        by_col[col_id][cl] += 1
    router_accuracy = (sum(c.most_common(1)[0][1] for c in by_col.values()) / len(assignments)) if assignments else 0.0

    ok = hashes_identical(col0_hash, sha256_state_dict(model))
    for cid, rec in frozen_records.items():
        ok &= hashes_identical(rec["weights"], sha256_state_dict(bank.columns[cid]))
        ok &= rec["keys"] == router.col_key_hash(cid)
    bank.close()

    tier_summary = {
        t: {"before": list(counts_before.get(t, [0, 0])),
            "after": list(counts_after.get(t, [0, 0]))}
        for t in ("A", "B", "C")
    }
    tier_str = " ".join(
        f"{t}:{tier_summary[t]['before'][0]}/{tier_summary[t]['before'][1]}"
        f"->{tier_summary[t]['after'][0]}/{tier_summary[t]['after'][1]}"
        for t in ("A", "B", "C")
    )

    summary_rec = {
        "phase": "summary", "router_accuracy": router_accuracy, "n_columns": len(bank.columns),
        "columns_spawned": next_col - 1, "n_frozen_cols": len(frozen_records),
        "bit_identity_ok": bool(ok), "peak_vram_mib": _peak_mib(dev),
        "hint_calls": hinter["calls"], "hint_calls_in_eval": hint_calls_in_eval,
        "hinter_loads": hinter["loads"], "skipped_resume": skipped,
        "eval_before": eval_before, "eval_after": eval_after,
        "tiers_before": tiers_before, "tiers_after": tiers_after,
        "tier_summary": tier_summary,
        "hint_calls_awake": hinter["calls"], "sleep_log": sleep_log,
        "bench": bench, "col0_hash": col0_hash,
        "frozen": {str(k): v for k, v in frozen_records.items()},
    }
    emit(summary_rec)
    print(f"[summary] tiers {tier_str} router_purity={router_accuracy:.3f} "
          f"columns={len(bank.columns)} frozen={len(frozen_records)} "
          f"hint_awake={hinter['calls']} hint_eval={hint_calls_in_eval} "
          f"bit_identity_ok={ok} peak_vram_mib={_peak_mib(dev)}", flush=True)
    print(f"[done] bit_identity_ok={ok} n_columns={len(bank.columns)} frozen={len(frozen_records)} "
          f"router_accuracy={router_accuracy:.3f} hint_calls_in_eval={hint_calls_in_eval} "
          f"peak_vram_mib={_peak_mib(dev)}", flush=True)
    return {
        "bit_identity_ok": bool(ok),
        "n_columns": len(bank.columns),
        "columns_spawned": next_col - 1,
        "n_frozen_cols": len(frozen_records),
        "router_accuracy": router_accuracy,
        "eval_before": eval_before,
        "eval_after": eval_after,
        "tiers_before": tiers_before, "tiers_after": tiers_after,
        "tier_summary": tier_summary,
        "counts_before": counts_before, "counts_after": counts_after,
        "sleep_log": sleep_log, "bench": bench, "awake_via_hint": dict(awake_via_hint),
        "hint_calls": hinter["calls"],
        "hint_calls_in_eval": hint_calls_in_eval,
        "hinter_loads": hinter["loads"],
        "peak_vram_mib": _peak_mib(dev),
        "steps": step_i,
        "skipped_resume": skipped,
        "col0_hash": col0_hash,
        "frozen": frozen_records,
        "assignments": assignments,
        "sleep_buffers": {k: list(v) for k, v in sleep_buffers.items()},
        # internal handles for tests (device/hash checks); not written to jsonl
        "_bank": bank, "_router": router, "_model": model,
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.bench == "chapters":
        from m5_chapter_bench import load_chapter_tasks  # noqa: PLC0415  (parallel agent's file)
        exercises = load_chapter_tasks("train") + load_chapter_tasks("eval")
    else:
        exercises = load_exercises(split="all", data_dir=args.data_dir) + load_variants()
    result = run_sponge_loop(
        exercises, device=args.device, base_model=args.base_model, pass_k=args.pass_k,
        hint_k=args.hint_k, temp=args.temp, sleep_steps=args.sleep_steps,
        sleep_stop_loss=args.sleep_stop_loss, sleep_min_steps=args.sleep_min_steps,
        bench=args.bench, probe_only=args.probe_only,
        min_sleep_buf=args.min_sleep_buf, lr=args.lr, rank=args.rank, m_keys=args.m_keys,
        tau_novel=args.tau_novel, seq=args.seq, max_new_tokens=args.max_new_tokens,
        output=args.output, seed=args.seed, data_dir=args.data_dir,
        max_steps=args.max_steps, resume=args.resume,
    )
    print(f"[done] bit_identity_ok={result['bit_identity_ok']} n_columns={result['n_columns']} "
          f"router_accuracy={result['router_accuracy']:.3f} hint_calls={result['hint_calls']} "
          f"hint_calls_in_eval={result['hint_calls_in_eval']} peak_vram_mib={result['peak_vram_mib']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
