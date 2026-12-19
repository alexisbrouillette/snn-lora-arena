"""Phase B1 round 3 (n349): balanced new data builder.

Subcommand:
  build-data   Build balanced OUT/ERR new data per concept using mutation engine,
               sandbox-verified, ERR only library_error (no malformed calls),
               capped at 4 per concept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("USE_HUB_KERNELS", "NO")

# Lazy import for transformers; kept at module level so test imports work,
# but the actual import inside functions handles the missing-module case.
HAS_TRANSFORMERS = False
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sponge_idle_loop import mutate_code, normalized_code_key
from sponge_sandbox import run_once
from phase_b_sleep import (
    read_jsonl,
    write_jsonl,
    append_jsonl,
    load_example_calls,
    DEFAULT_EXAMPLES_PATH,
    DEFAULT_RUNS_DIR,
    DEFAULT_MODEL,
    encode_sleep_example,
    collate_sleep_batch,
    evaluate_val_loss,
    train_sleep,
    DEFAULT_ADAPTER_DIR,
    eval_predict_set,
    base_safetensors_sha256,
    _select_stratified,
    _resolve_lora_targets,
)
from phase_b1r2 import (
    output_kind,
    is_control_entry,
    _concept_func_name,
    _playground,
    _CHAPTER_TOPICS,
    file_sha256,
    topic_domain,
    out_err_confusion,
    flip_diagnostics,
    summarize_b1r2_eval,
    _stratified_split_exact_n,
)
from sponge_idle_loop import load_model


# ---------------------------------------------------------------------------
# Extract code + actual output from a buffer/journal entry
# ---------------------------------------------------------------------------

def extract_from_buffer_row(row: dict) -> tuple[str, str, str]:
    """Return (topic, code, canonical_output) from a buffer row.

    Handles both direct-code format (phase_b1r2 ctrl_buffer) and journal format
    (phase_a_r4d_journal with evaluations[].actual).
    """
    # Direct code format
    if "code" in row and "canonical_output" in row:
        return row.get("topic", ""), row.get("code", ""), row.get("canonical_output", "")

    # Journal format: topic, code from evaluations, actual from evaluations
    topic = row.get("topic", "")

    # Look for code in evaluations evaluations
    evaluations = row.get("evaluations", [])
    code = ""
    actual = ""
    for ev in evaluations:
        ev_code = ev.get("code", "") or ""
        ev_actual = ev.get("actual", "") or ""
        # Use the first non-empty code/actual
        if not code:
            code = ev_code
        if not actual:
            actual = ev_actual

    # If no evaluations, try top-level code
    if not code:
        code = row.get("code", "")

    if not actual:
        actual = row.get("canonical_output", "")

    return topic, code, actual


# ---------------------------------------------------------------------------
# Sandbox verification: run a snippet and check error_class
# ---------------------------------------------------------------------------

def verify_sandbox_ok(code: str) -> bool:
    """Run the snippet through the sandbox; return True if status != 'blocked'.
    Codes that are 'blocked' by ast_check are considered malformed and excluded.
    """
    try:
        result = run_once(code, timeout=2.0)
        return result.get("status") != "blocked"
    except Exception:
        return False


def verify_library_error(code: str) -> bool:
    """Run the snippet through the sandbox; return True if error_class == library_error."""
    try:
        result = run_once(code, timeout=2.0)
        return result.get("error_class") == "library_error"
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Build balanced new data
# ---------------------------------------------------------------------------

def _concept_key(topic: str, code: str) -> str:
    """Return the admitted concept key (function/class concept, fallback topic)."""
    try:
        pg = _playground(topic) if topic in _CHAPTER_TOPICS else {"targets": None}
        fn = _concept_func_name(code, topic, pg.get("targets")) or ""
    except Exception:
        fn = ""
    return fn or topic


def build_b1r3_data(
    buffer_path: Path = None,
    out_dir: Path = None,
    prefix: str = "phase_b1r3",
    max_added_per_concept: int = 4,
    seed: int = 42,
    exclude_paths: list[Path] = None,
) -> dict:
    """Build balanced OUT/ERR new data from buffer using mutation engine.

    Admits OUT rows from the buffer (same filtering as phase_b1r2: no
    suspect_misuse, no control topics, no probe/retention overlap, dedup),
    grouped by admitted concept (function/class concept). For each concept,
    generates up to max_added_per_concept sandbox-verified library_error ERR
    mutations (no malformed_call), then balances OUT/ERR per concept by
    subsampling the larger side with `seed`.

    Output (under DEFAULT_RUNS_DIR/runs by default):
      phase_b1r3_new.jsonl        -- balanced OUT + library_error ERR rows
      phase_b1r3_data_counts.json -- OUT/ERR counts per concept and per topic
    """
    out_dir = Path(out_dir) if out_dir else DEFAULT_RUNS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    buffer_path = Path(buffer_path) if buffer_path else DEFAULT_RUNS_DIR / "phase_a_r4d_buffer.jsonl"
    buf_rows = read_jsonl(buffer_path)

    control_topics = {"bisect", "functools"}
    if exclude_paths is None:
        exclude_paths = [
            DEFAULT_RUNS_DIR / "phase_b1r2_trained_probes.jsonl",
            DEFAULT_RUNS_DIR / "phase_b1r2_control_probes_frozen.jsonl",
            DEFAULT_RUNS_DIR / "phase_b1r2_retention_heldout.jsonl",
            DEFAULT_RUNS_DIR / "phase_b1r2_replay_pool.jsonl",
            DEFAULT_RUNS_DIR / "phase_a_r4d_probes.jsonl",
        ]
    excluded_keys: set[str] = set()
    for ep in exclude_paths:
        ep = Path(ep)
        if ep.exists():
            excluded_keys |= {normalized_code_key(r["code"]) for r in read_jsonl(ep) if r.get("code")}

    rng = random.Random(seed)
    new_rows: list[dict] = []
    by_concept_out: dict[tuple[str, str], list[dict]] = defaultdict(list)
    seen_keys: set[str] = set()

    for r in buf_rows:
        topic, code, actual = extract_from_buffer_row(r)
        if not topic or not code:
            continue
        if r.get("tag") == "suspect_misuse" or r.get("suspect_misuse"):
            continue
        if topic in control_topics or is_control_entry(topic, code, control_topics):
            continue
        if output_kind(actual) != "OUT":
            continue
        key = normalized_code_key(code)
        if key in excluded_keys or key in seen_keys:
            continue
        seen_keys.add(key)
        concept = _concept_key(topic, code)
        by_concept_out[(topic, concept)].append(
            {"code": code, "canonical_output": actual, "topic": topic}
        )

    counts_per_concept: dict[str, dict] = {}
    counts_per_topic: dict[str, dict] = defaultdict(lambda: {"OUT": 0, "ERR": 0})
    attempted_keys: set[str] = set()

    for (topic, concept) in sorted(by_concept_out):
        out_rows = list(by_concept_out[(topic, concept)])
        rng.shuffle(out_rows)

        err_rows: list[dict] = []
        for row in out_rows:
            if len(err_rows) >= max_added_per_concept:
                break
            code = row["code"]
            try:
                mutants = mutate_code(code, max_mutants=7)
            except Exception:
                continue
            for kind_mut, new_code in mutants:
                if len(err_rows) >= max_added_per_concept:
                    break
                if new_code is None or new_code == code:
                    continue
                key = normalized_code_key(new_code)
                if key in seen_keys or key in excluded_keys or key in attempted_keys:
                    continue
                attempted_keys.add(key)
                try:
                    res = run_once(new_code, timeout=2.0)
                except Exception:
                    continue
                if res.get("status") == "blocked":
                    continue
                if res.get("error_class") != "library_error":
                    continue
                canon = (res.get("canonical") or "").strip()
                if not canon.startswith("ERR:"):
                    continue
                err_rows.append({
                    "code": new_code,
                    "canonical_output": canon,
                    "topic": topic,
                    "source": "new",
                    "tag": "library_error",
                })
                seen_keys.add(key)

        # Balance OUT/ERR per concept by subsampling the larger side (seed 42).
        k = min(len(out_rows), len(err_rows))
        out_rows = out_rows[:k]
        err_rows = err_rows[:k]
        rng.shuffle(out_rows)
        rng.shuffle(err_rows)

        concept_key = f"{topic}::{concept}"
        counts_per_concept[concept_key] = {"OUT": len(out_rows), "ERR": len(err_rows)}
        counts_per_topic[topic]["OUT"] += len(out_rows)
        counts_per_topic[topic]["ERR"] += len(err_rows)

        for row in out_rows:
            new_rows.append({
                "code": row["code"],
                "canonical_output": row["canonical_output"],
                "topic": topic,
                "source": "new",
                "tag": None,
            })
        for row in err_rows:
            new_rows.append(row)

    # Invariants: no control topics, probes/retention snippets, or malformed calls.
    for r in new_rows:
        topic_r = r.get("topic", "")
        assert topic_r not in control_topics, f"Control topic {topic_r} found in new data"
        assert not is_control_entry(topic_r, r["code"], control_topics), "Control snippet in new data"
        assert normalized_code_key(r["code"]) not in excluded_keys, "Probe/retention snippet in new data"
        assert r.get("tag") != "malformed_call", "malformed_call found in new data"
        if r.get("tag") == "library_error":
            assert output_kind(r["canonical_output"]) == "ERR", "library_error row is not ERR"

    total_out = sum(c["OUT"] for c in counts_per_topic.values())
    total_err = sum(c["ERR"] for c in counts_per_topic.values())
    if total_out + total_err > 0:
        err_frac = total_err / (total_out + total_err)
    else:
        err_frac = 0.0

    new_path = out_dir / f"{prefix}_new.jsonl"
    write_jsonl(new_path, new_rows)

    counts_path = out_dir / f"{prefix}_data_counts.json"
    counts_serializable = {
        "per_concept": {k: dict(v) for k, v in sorted(counts_per_concept.items())},
        "per_topic": {t: dict(v) for t, v in sorted(counts_per_topic.items())},
        "total": {"OUT": total_out, "ERR": total_err, "err_fraction": round(err_frac, 4)},
    }
    counts_path.write_text(json.dumps(counts_serializable, indent=2) + "\n", encoding="utf-8")

    return {
        "new_path": str(new_path),
        "counts_path": str(counts_path),
        "new_rows": len(new_rows),
        "counts_per_concept": counts_serializable["per_concept"],
        "per_topic": counts_serializable["per_topic"],
        "err_fraction": err_frac,
    }


# ---------------------------------------------------------------------------
# Step 3: balanced eval sets (probes, control, retention)
# ---------------------------------------------------------------------------

def _row_source_id(kind: str, idx: int, row: dict) -> str:
    rid = row.get("id")
    if rid:
        return str(rid)
    return f"{kind}_{idx:04d}"


def build_b1r3_eval_sets(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    out_path: Path = None,
    seed: int = 42,
) -> dict:
    """Build balanced (equal OUT/ERR, seed-42 subsampled) eval sets.

    Sources (from phase_b1r2): trained probes, frozen control probes (n=24),
    held-out retention (n=150). Stores ids + n + OUT/ERR counts per set.
    """
    runs_dir = Path(runs_dir)
    out_path = Path(out_path) if out_path else runs_dir / "phase_b1r3_eval_sets.json"

    sources = {
        "probes": runs_dir / "phase_b1r2_trained_probes.jsonl",
        "control": runs_dir / "phase_b1r2_control_probes_frozen.jsonl",
        "retention": runs_dir / "phase_b1r2_retention_heldout.jsonl",
    }
    rng = random.Random(seed)
    sets: dict[str, dict] = {}
    for kind, src_path in sources.items():
        rows = read_jsonl(src_path)
        out_items = []
        err_items = []
        for idx, row in enumerate(rows):
            rid = _row_source_id(kind, idx, row)
            entry = {"id": rid, "row": row}
            if output_kind(row.get("canonical_output")) == "ERR":
                err_items.append(entry)
            elif output_kind(row.get("canonical_output")) == "OUT":
                out_items.append(entry)
        rng.shuffle(out_items)
        rng.shuffle(err_items)
        k = min(len(out_items), len(err_items))
        chosen = out_items[:k] + err_items[:k]
        rng.shuffle(chosen)
        ids = [e["id"] for e in chosen]
        sets[kind] = {
            "source": str(src_path),
            "source_n": len(rows),
            "n": len(ids),
            "OUT": k,
            "ERR": k,
            "ids": ids,
        }

    payload = {"seed": seed, "sets": sets}
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"out_path": str(out_path), "sets": sets}


# ---------------------------------------------------------------------------
# Base logits precomputation for KL anchoring
# ---------------------------------------------------------------------------

def _import_transformers():
    """Lazy import of transformers; returns (AutoModelForCausalLM, AutoTokenizer) or (None, None)."""
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        return AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        return None, None


def _replay_rows_sha(rows: Sequence[dict]) -> str:
    h = hashlib.sha256()
    for r in rows:
        h.update((r.get("code") or "").encode("utf-8"))
        h.update(b"\0")
        h.update((r.get("canonical_output") or "").encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def precompute_base_logits(
    replay_data: Sequence[dict],
    model_id: str = DEFAULT_MODEL,
    device: str = "cuda",
    out_dir: Optional[Path] = None,
    prefix: str = "phase_b1r3",
    fp16: bool = True,
    max_length: int = 512,
    seed: int = 42,
    resume: bool = True,
) -> dict:
    """Precompute base model logits for replay data (no adapter).

    Stores fp16 logits over the replay OUTPUT token positions on disk under
    runs/phase_b1r3_base_logits/ (one replay_{i:04d}.pt per replay item, shape
    [target_len, vocab] at predictor positions prompt_len-1..len(ids)-2).
    Skips recompute if a matching manifest + all logit files already exist.
    Returns dict with logit paths, cache flag and peak VRAM.
    """
    AutoModelForCausalLM, AutoTokenizer = _import_transformers()
    if AutoModelForCausalLM is None or AutoTokenizer is None:
        raise ImportError("transformers module is required for base logits precomputation")
    import torch

    out_dir = Path(out_dir) if out_dir else DEFAULT_RUNS_DIR
    base_logits_dir = out_dir / f"{prefix}_base_logits"
    base_logits_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = base_logits_dir / "manifest.json"
    replay_sha = _replay_rows_sha(replay_data)

    expected_paths = [str(base_logits_dir / f"replay_{i:04d}.pt") for i in range(len(replay_data))]
    if resume and manifest_path.exists():
        try:
            man = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception:
            man = None
        if (
            man
            and man.get("replay_sha256") == replay_sha
            and int(man.get("n_processed", -1)) == len(replay_data)
            and man.get("model_id") == model_id
            and int(man.get("max_length", -1)) == max_length
            and man.get("dtype") == "float16"
            and man.get("prefix") == prefix
            and man.get("logit_paths") == expected_paths
            and all(Path(p).exists() for p in expected_paths)
        ):
            man = dict(man)
            man["cached"] = True
            print(
                f"SUBSTEP base_logits CACHED: {len(expected_paths)} replay logits in {base_logits_dir}",
                flush=True,
            )
            return man

    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.manual_seed_all(seed)

    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    model.to(device)
    model.eval()
    model.config.use_cache = False

    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    base_logit_paths: List[str] = []
    with torch.no_grad():
        for i, row in enumerate(replay_data):
            encoded = encode_sleep_example(tok, row["code"], row["canonical_output"], max_length)
            ids = encoded["input_ids"]
            start = int(encoded["prompt_len"])
            target_len = len(ids) - start
            if target_len <= 0 or start <= 0:
                raise ValueError(f"Replay row {i} has empty output target (start={start}, len={len(ids)})")
            input_ids = torch.tensor([ids], dtype=torch.long).to(device)
            attention_mask = torch.tensor([encoded["attention_mask"]], dtype=torch.long).to(device)
            output = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = output.logits  # (1, seq_len, vocab_size)
            # Logits predicting output tokens: predictor positions start-1 .. len(ids)-2
            sel = logits[0, start - 1: len(ids) - 1, :].detach().cpu()
            if fp16:
                sel = sel.to(torch.float16)
            logit_path = Path(expected_paths[i])
            torch.save(sel, logit_path)
            base_logit_paths.append(str(logit_path))
            if (i + 1) % 50 == 0 or i + 1 == len(replay_data):
                print(f"  SUBSTEP base_logits {i + 1}/{len(replay_data)}", flush=True)

    peak_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
        if (str(device).startswith("cuda") and torch.cuda.is_available())
        else 0.0
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    manifest = {
        "prefix": prefix,
        "model_id": model_id,
        "max_length": max_length,
        "seed": seed,
        "dtype": "float16" if fp16 else str(dtype),
        "n_processed": len(base_logit_paths),
        "replay_count": len(replay_data),
        "replay_sha256": replay_sha,
        "base_logits_dir": str(base_logits_dir),
        "logit_paths": base_logit_paths,
        "peak_vram_mib": peak_mib,
        "cached": False,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"SUBSTEP base_logits DONE: {len(base_logit_paths)} replay logits, peak_vram={peak_mib} MiB",
        flush=True,
    )
    return manifest


def compute_kl_loss(
    adapter_logits: torch.Tensor,
    base_logits: torch.Tensor,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute KL divergence(adapter || base) on output tokens.

    Both tensors should have the same shape (vocab_size,) or be probability distributions.
    Uses log_softmax on adapter and softmax on base, scaled by temperature.

    Returns scalar KL loss tensor.
    """
    import torch
    import torch.nn.functional as F

    adapter_log_probs = F.log_softmax(adapter_logits / temperature, dim=-1)
    base_log_probs = F.log_softmax(base_logits / temperature, dim=-1)
    adapter_probs = adapter_log_probs.exp()
    kl = torch.sum(adapter_probs * (adapter_log_probs - base_log_probs), dim=-1)
    return kl.mean()


# ---------------------------------------------------------------------------
# Step 4: KL-anchored LoRA training (CE on new + lambda * KL(adapter || base)
# on replay output tokens)
# ---------------------------------------------------------------------------

B1R3_CONFIGS: Tuple[dict, ...] = (
    {"name": "l05", "lora_r": 16, "lora_alpha": 32, "lr": 5e-5, "epochs": 6, "lam": 0.5},
    {"name": "l20", "lora_r": 16, "lora_alpha": 32, "lr": 5e-5, "epochs": 6, "lam": 2.0},
)

DEFAULT_CHECKPOINTS_DIR = HERE / "checkpoints" / "phase_b"
DEFAULT_ADAPTERS_DIR = HERE / "adapters"


def prepare_b1r3_sleep_data(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    seed: int = 42,
    val_frac: float = 0.10,
) -> dict:
    """Load new data + 1:1 replay sample (count = new count, seed 42) and split new train/val."""
    runs_dir = Path(runs_dir)
    new_rows = read_jsonl(runs_dir / "phase_b1r3_new.jsonl")
    if not new_rows:
        raise RuntimeError(f"Missing/empty {runs_dir / 'phase_b1r3_new.jsonl'}")
    replay_pool = read_jsonl(runs_dir / "phase_b1r2_replay_pool.jsonl")
    if not replay_pool:
        raise RuntimeError(f"Missing/empty {runs_dir / 'phase_b1r2_replay_pool.jsonl'}")
    n_new = len(new_rows)
    replay_rows = _select_stratified(list(replay_pool), n_new, seed=seed)
    assert len(replay_rows) == n_new, f"Replay count {len(replay_rows)} != new count {n_new}"
    n_val = max(1, int(round(n_new * val_frac)))
    val_new, train_new = _stratified_split_exact_n(new_rows, n_val, seed=seed)
    return {
        "new_rows": new_rows,
        "train_new": train_new,
        "val_new": val_new,
        "replay_rows": replay_rows,
        "n_new": n_new,
        "n_train_new": len(train_new),
        "n_val_new": len(val_new),
        "n_replay": len(replay_rows),
        "seed": seed,
    }


def train_sleep_kl(
    train_new_rows: Sequence[dict],
    val_new_rows: Sequence[dict],
    replay_rows: Sequence[dict],
    base_logit_paths: Sequence[str],
    adapter_dir: Path,
    log_jsonl: Path,
    summary_json: Path,
    lam: float,
    model_id: str = DEFAULT_MODEL,
    device: str = "cuda",
    epochs: int = 6,
    micro_batch: int = 2,
    grad_accum: int = 4,
    lr: float = 5e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.10,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    patience: int = 3,
    min_delta: float = 1e-4,
    max_length: int = 512,
    seed: int = 42,
) -> dict:
    """Train a fresh LoRA adapter with CE(new) + lam * KL(adapter || base) on replay.

    Early stopping on validation token-weighted CE over held-out new rows.
    Base logits are read from the fp16 cache produced by precompute_base_logits.
    """
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    assert len(base_logit_paths) == len(replay_rows), (
        f"base logit count {len(base_logit_paths)} != replay count {len(replay_rows)}"
    )
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = Path(log_jsonl)
    summary_json = Path(summary_json)
    if log_jsonl.exists():
        log_jsonl.unlink()

    dtype = (
        torch.bfloat16
        if (use_cuda and torch.cuda.is_bf16_supported())
        else (torch.float16 if use_cuda else torch.float32)
    )
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model.to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    target_modules = _resolve_lora_targets(model)
    cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        target_modules=target_modules,
        bias="none",
    )
    model = get_peft_model(model, cfg)
    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    train_encoded = [encode_sleep_example(tok, r["code"], r["canonical_output"], max_length) for r in train_new_rows]
    val_encoded = [encode_sleep_example(tok, r["code"], r["canonical_output"], max_length) for r in val_new_rows]
    replay_encoded = [encode_sleep_example(tok, r["code"], r["canonical_output"], max_length) for r in replay_rows]

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in model.parameters())

    steps_per_epoch = max(1, math.ceil(len(train_encoded) / (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=weight_decay)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    base_cache: Dict[int, "torch.Tensor"] = {}

    def _get_base(ridx: int):
        t = base_cache.get(ridx)
        if t is None:
            t = torch.load(base_logit_paths[ridx], map_location="cpu", weights_only=True)
            t = t.to(torch.float32)
            base_cache[ridx] = t
        return t

    global_step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0
    stopped_early = False

    val0 = evaluate_val_loss(model, val_encoded, pad_id, device, batch_size=max(1, micro_batch * 2))
    best_val_loss = val0
    best_epoch = 0
    append_jsonl(log_jsonl, {
        "event": "val", "epoch": 0, "step": 0,
        "val_loss": round(val0, 6), "best_val_loss": round(best_val_loss, 6),
        "elapsed_s": round(time.time() - t0, 2),
    })
    print(f"STEP 0/{epochs} baseline val_loss={val0:.4f} (lam={lam})", flush=True)

    last_ce_mean = 0.0
    last_kl_mean = 0.0
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_encoded)))
        random.Random(seed + epoch * 17).shuffle(order)
        rep_order = list(range(len(replay_encoded)))
        random.Random(seed + epoch * 31 + 7).shuffle(rep_order)
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        accum_ce = 0.0
        accum_kl = 0.0
        accum_micro = 0
        epoch_step_losses: List[float] = []
        n_batches = math.ceil(len(order) / micro_batch)

        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch: (b_idx + 1) * micro_batch]
            ridxs = [
                rep_order[(b_idx * micro_batch + j) % len(rep_order)]
                for j in range(len(idxs))
            ]

            batch = collate_sleep_batch([train_encoded[j] for j in idxs], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            out_new = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            ce = out_new.loss

            rep_batch = collate_sleep_batch([replay_encoded[j] for j in ridxs], pad_id)
            rep_batch = {k: v.to(device) for k, v in rep_batch.items()}
            out_rep = model(
                input_ids=rep_batch["input_ids"],
                attention_mask=rep_batch["attention_mask"],
                use_cache=False,
            )
            rep_logits = out_rep.logits  # (B, L, V)
            labels = rep_batch["labels"]
            a_parts = []
            b_parts = []
            for bi, ridx in enumerate(ridxs):
                active = (labels[bi] != -100).nonzero(as_tuple=False).flatten()
                if active.numel() == 0:
                    continue
                pos = active - 1
                base_t = _get_base(ridx)
                assert int(base_t.shape[0]) == int(active.numel()), (
                    f"Base logit target len {base_t.shape[0]} != active tokens {active.numel()} for replay {ridx}"
                )
                a_parts.append(rep_logits[bi].index_select(0, pos).float())
                b_parts.append(base_t)
            if a_parts:
                a_cat = torch.cat(a_parts, dim=0).to(device)
                b_cat = torch.cat(b_parts, dim=0).to(device)
                kl = compute_kl_loss(a_cat, b_cat, temperature=1.0)
            else:
                kl = ce.new_zeros(())

            loss = ce + float(lam) * kl
            accum_loss += float(loss.item())
            accum_ce += float(ce.item())
            accum_kl += float(kl.item())
            accum_micro += 1
            window_start = (b_idx // grad_accum) * grad_accum
            window_len = min(grad_accum, n_batches - window_start)
            is_boundary = (accum_micro == window_len)
            (loss / window_len).backward()

            if is_boundary:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = accum_loss / max(1, accum_micro)
                epoch_step_losses.append(step_loss)
                cur_lr = float(scheduler.get_last_lr()[0])
                append_jsonl(log_jsonl, {
                    "event": "train", "epoch": epoch, "step": global_step,
                    "train_loss": round(step_loss, 6),
                    "ce_loss": round(accum_ce / max(1, accum_micro), 6),
                    "kl_loss": round(accum_kl / max(1, accum_micro), 6),
                    "lam": float(lam),
                    "lr": cur_lr,
                    "grad_norm": round(grad_norm, 4),
                    "elapsed_s": round(time.time() - t0, 2),
                })
                if global_step % 5 == 0 or b_idx == n_batches - 1:
                    print(
                        f"  SUBSTEP epoch={epoch}/{epochs} step={global_step}/{total_steps} "
                        f"train_loss={step_loss:.4f} ce={accum_ce / max(1, accum_micro):.4f} "
                        f"kl={accum_kl / max(1, accum_micro):.4f} lam={lam} lr={cur_lr:.2e}",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_ce = 0.0
                accum_kl = 0.0
                accum_micro = 0

        val_loss = evaluate_val_loss(model, val_encoded, pad_id, device, batch_size=max(1, micro_batch * 2))
        train_mean = sum(epoch_step_losses) / max(1, len(epoch_step_losses))
        last_ce_mean = train_mean
        last_kl_mean = 0.0
        improved = val_loss < (best_val_loss - min_delta)
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            model.save_pretrained(str(adapter_dir))
        else:
            no_improve += 1

        peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
        append_jsonl(log_jsonl, {
            "event": "val", "epoch": epoch, "step": global_step,
            "train_loss_mean": round(train_mean, 6),
            "val_loss": round(val_loss, 6),
            "best_val_loss": round(best_val_loss, 6),
            "improved": improved,
            "peak_vram_mib": peak_mib,
            "elapsed_s": round(time.time() - t0, 2),
        })
        print(
            f"STEP {epoch}/{epochs} train_loss={train_mean:.4f} val_loss={val_loss:.4f} "
            f"best={best_val_loss:.4f}(ep{best_epoch}) no_improve={no_improve}/{patience} vram={peak_mib}MiB",
            flush=True,
        )
        if no_improve >= patience:
            stopped_early = True
            print(f"EARLY STOP at epoch {epoch} (best epoch {best_epoch}, val_loss={best_val_loss:.4f})", flush=True)
            break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if best_epoch == 0:
        model.save_pretrained(str(adapter_dir))

    wall_s = round(time.time() - t0, 2)
    peak_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
    summary = {
        "model_id": model_id,
        "dtype": str(dtype),
        "lora_r": lora_r,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "lam": float(lam),
        "loss": "CE(new) + lam * KL(adapter || base) on replay output tokens",
        "target_modules": target_modules,
        "n_trainable_params": n_trainable,
        "n_total_params": n_total,
        "trainable_pct": round(100.0 * n_trainable / max(1, n_total), 3),
        "n_train_new": len(train_encoded),
        "n_val_new": len(val_encoded),
        "n_replay": len(replay_encoded),
        "epochs_max": epochs,
        "epochs_ran": epoch,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 6),
        "stopped_early": stopped_early,
        "patience": patience,
        "micro_batch": micro_batch,
        "grad_accum": grad_accum,
        "effective_batch": micro_batch * grad_accum,
        "lr": lr,
        "weight_decay": weight_decay,
        "warmup_ratio": warmup_ratio,
        "seed": seed,
        "global_step": global_step,
        "peak_vram_mib": peak_mib,
        "wall_s": wall_s,
        "adapter_dir": str(adapter_dir),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------
# Step 4: evaluation on full + balanced probes/control/retention
# ---------------------------------------------------------------------------

def _summarize_b1r3_level(p_rows: Sequence[dict], c_rows: Sequence[dict], r_rows: Sequence[dict]) -> dict:
    g = summarize_b1r2_eval(p_rows, c_rows, r_rows, [])
    return {
        "probes": g["trained_probes"],
        "probes_confusion": out_err_confusion(p_rows),
        "control": g["control_probes"],
        "control_confusion": out_err_confusion(c_rows),
        "retention": g["retention_all"],
        "retention_ERR": g["retention_ERR"],
        "retention_OUT": g["retention_OUT"],
        "retention_stdlib": g["retention_stdlib"],
        "retention_chapter": g["retention_chapter"],
        "retention_confusion": out_err_confusion(r_rows),
        "gate_input": {
            "trained_probes": g["trained_probes"],
            "control_probes": g["control_probes"],
            "retention_all": g["retention_all"],
            "retention_ERR": g["retention_ERR"],
            "retention_OUT": g["retention_OUT"],
            "retention_stdlib": g["retention_stdlib"],
            "retention_chapter": g["retention_chapter"],
        },
    }


def _row_id(kind: str, idx: int, row: dict) -> str:
    rid = row.get("id")
    return str(rid) if rid else f"{kind}_{idx:04d}"


def _balanced_indices(eval_sets: dict, kind: str, rows_in: Sequence[dict]) -> List[int]:
    ids = eval_sets["sets"][kind]["ids"]
    rid_to_idx = {_row_id(kind, i, r): i for i, r in enumerate(rows_in)}
    idxs = [rid_to_idx[i] for i in ids]
    assert len(set(idxs)) == len(ids), f"Duplicate balanced ids for {kind}"
    return sorted(idxs)


def _load_full_inputs(runs_dir: Path) -> dict:
    runs_dir = Path(runs_dir)
    return {
        "probes": read_jsonl(runs_dir / "phase_b1r2_trained_probes.jsonl"),
        "control": read_jsonl(runs_dir / "phase_b1r2_control_probes_frozen.jsonl"),
        "retention": read_jsonl(runs_dir / "phase_b1r2_retention_heldout.jsonl"),
    }


def _select_balanced_rows(kind: str, full_rows: Sequence[dict], rows_in: Sequence[dict], eval_sets: dict) -> List[dict]:
    by_idx = {int(r["idx"]): r for r in full_rows}
    idxs = _balanced_indices(eval_sets, kind, rows_in)
    return [by_idx[i] for i in idxs]


def run_b1r3_eval(
    tag: str,
    model_id: str = DEFAULT_MODEL,
    adapter_path: Optional[str] = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    prefix: str = "phase_b1r3",
    device: str = "cuda",
    batch_size: int = 8,
    seed: int = 0,
    resume: bool = True,
) -> Tuple[dict, Dict[str, Dict[str, List[dict]]]]:
    """Evaluate base or adapter on full and balanced probes/control/retention."""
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

    calls_by_topic = load_example_calls(Path(DEFAULT_EXAMPLES_PATH))
    full_in = _load_full_inputs(runs_dir)
    eval_sets = json.loads((runs_dir / "phase_b1r3_eval_sets.json").read_text(encoding="utf-8"))

    full_res: Dict[str, List[dict]] = {}
    for kind in ("probes", "control", "retention"):
        full_res[kind] = eval_predict_set(
            model, tok, device, full_in[kind],
            runs_dir / f"{prefix}_{tag}_{kind}.jsonl",
            label=f"{tag}_{kind}", batch_size=batch_size, resume=resume,
            calls_by_topic=calls_by_topic if kind == "probes" else None,
        )
        assert len(full_res[kind]) == len(full_in[kind]), (
            f"Eval row count mismatch for {kind}: {len(full_res[kind])} != {len(full_in[kind])}"
        )

    balanced_res: Dict[str, List[dict]] = {}
    for kind in ("probes", "control", "retention"):
        bal_rows = _select_balanced_rows(kind, full_res[kind], full_in[kind], eval_sets)
        assert len(bal_rows) == int(eval_sets["sets"][kind]["n"])
        balanced_res[kind] = bal_rows

    summary = {
        "tag": tag,
        "adapter_path": adapter_path,
        "seed": seed,
        "wall_s": round(time.time() - t0, 2),
        "full": _summarize_b1r3_level(
            full_res["probes"], full_res["control"], full_res["retention"]
        ),
        "balanced": _summarize_b1r3_level(
            balanced_res["probes"], balanced_res["control"], balanced_res["retention"]
        ),
        "balanced_counts": {
            kind: {
                "n": int(eval_sets["sets"][kind]["n"]),
                "OUT": int(eval_sets["sets"][kind]["OUT"]),
                "ERR": int(eval_sets["sets"][kind]["ERR"]),
            }
            for kind in ("probes", "control", "retention")
        },
    }
    if str(device).startswith("cuda") and torch.cuda.is_available():
        summary["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    (runs_dir / f"{prefix}_{tag}_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary, {"full": full_res, "balanced": balanced_res}


def _flip_counts(flips: dict) -> dict:
    return {k: v for k, v in flips.items() if k != "r2w_examples"}


def _compute_flips(
    before_rows: Dict[str, Dict[str, List[dict]]],
    after_rows: Dict[str, Dict[str, List[dict]]],
) -> dict:
    out = {}
    for level in ("full", "balanced"):
        out[level] = {}
        for kind in ("probes", "control", "retention"):
            out[level][kind] = _flip_counts(
                flip_diagnostics(before_rows[level][kind], after_rows[level][kind])
            )
    return out


def _load_before_eval(runs_dir: Path, prefix: str) -> Tuple[dict, dict]:
    runs_dir = Path(runs_dir)
    summary = json.loads((runs_dir / f"{prefix}_before_summary.json").read_text(encoding="utf-8"))
    full_in = _load_full_inputs(runs_dir)
    eval_sets = json.loads((runs_dir / f"{prefix}_eval_sets.json").read_text(encoding="utf-8"))
    full_res = {
        kind: read_jsonl(runs_dir / f"{prefix}_before_{kind}.jsonl")
        for kind in ("probes", "control", "retention")
    }
    balanced_res = {
        kind: _select_balanced_rows(kind, full_res[kind], full_in[kind], eval_sets)
        for kind in ("probes", "control", "retention")
    }
    return summary, {"full": full_res, "balanced": balanced_res}


# ---------------------------------------------------------------------------
# Step 4: sequential resume-safe sweep runner
# ---------------------------------------------------------------------------

def run_b1r3_sweep(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    adapters_dir: Path = DEFAULT_ADAPTERS_DIR,
    checkpoints_dir: Path = DEFAULT_CHECKPOINTS_DIR,
    prefix: str = "phase_b1r3",
    model_id: str = DEFAULT_MODEL,
    device: str = "cuda",
    seed: int = 42,
    micro_batch: int = 2,
    grad_accum: int = 4,
    eval_batch_size: int = 8,
    max_length: int = 512,
    resume: bool = True,
) -> List[dict]:
    """Run base before-eval, base-logit precompute and 2 KL-anchored configs sequentially."""
    import torch

    runs_dir = Path(runs_dir)
    adapters_dir = Path(adapters_dir)
    checkpoints_dir = Path(checkpoints_dir)
    sweep_jsonl = runs_dir / f"{prefix}_sweep.jsonl"
    print(f"STEP 1/4 prepare data (new + 1:1 replay sample, seed {seed})", flush=True)
    data = prepare_b1r3_sleep_data(runs_dir=runs_dir, seed=seed)
    train_new = data["train_new"]
    val_new = data["val_new"]
    replay_rows = data["replay_rows"]
    print(
        f"  SUBSTEP data: new={data['n_new']} (train={data['n_train_new']}, val={data['n_val_new']}) "
        f"replay={data['n_replay']}",
        flush=True,
    )

    sha_initial = base_safetensors_sha256()
    print(f"STEP 2/4 base-model SHA before: {json.dumps(sha_initial, sort_keys=True)}", flush=True)

    print(f"STEP 3/4 base logits precompute ({len(replay_rows)} replay rows, fp16)", flush=True)
    base_manifest = precompute_base_logits(
        replay_rows, model_id=model_id, device=device, out_dir=runs_dir,
        prefix=prefix, fp16=True, max_length=max_length, seed=seed, resume=resume,
    )
    assert int(base_manifest["n_processed"]) == len(replay_rows)

    before_summary_path = runs_dir / f"{prefix}_before_summary.json"
    before_files = [runs_dir / f"{prefix}_before_{k}.jsonl" for k in ("probes", "control", "retention")]
    if resume and before_summary_path.exists() and all(p.exists() for p in before_files):
        before_summary, before_rows = _load_before_eval(runs_dir, prefix)
        print("  SUBSTEP before eval RESUMED from disk", flush=True)
    else:
        print("STEP 4/4 base-model BEFORE eval on full + balanced sets", flush=True)
        before_summary, before_rows = run_b1r3_eval(
            tag="before", model_id=model_id, adapter_path=None, runs_dir=runs_dir,
            prefix=prefix, device=device, batch_size=eval_batch_size, seed=0, resume=resume,
        )

    done_rows = read_jsonl(sweep_jsonl) if (resume and sweep_jsonl.exists()) else []
    done_names = {r["config"]["name"] for r in done_rows}
    if not resume and sweep_jsonl.exists():
        sweep_jsonl.unlink()
        done_rows = []
        done_names = set()

    data_sha = file_sha256([
        runs_dir / "phase_b1r3_new.jsonl",
        runs_dir / "phase_b1r2_replay_pool.jsonl",
    ])

    for idx, cfg in enumerate(B1R3_CONFIGS, start=1):
        cname = cfg["name"]
        if cname in done_names:
            print(f"STEP sweep {cname}: already in {sweep_jsonl.name}, skipping", flush=True)
            continue

        lam = float(cfg["lam"])
        print(
            f"STEP sweep {idx}/{len(B1R3_CONFIGS)} training+eval {cname} "
            f"(r={cfg['lora_r']}, lr={cfg['lr']}, max_epochs={cfg['epochs']}, lam={lam})",
            flush=True,
        )
        sha_before = base_safetensors_sha256()
        assert sha_before == sha_initial, f"Base SHA mismatch before {cname}!"

        adapter_dir = adapters_dir / f"{prefix}_{cname}"
        train_log = runs_dir / f"{prefix}_{cname}_train_log.jsonl"
        train_sum_path = runs_dir / f"{prefix}_{cname}_train_summary.json"

        t0 = time.time()
        train_sum = train_sleep_kl(
            train_new_rows=train_new,
            val_new_rows=val_new,
            replay_rows=replay_rows,
            base_logit_paths=base_manifest["logit_paths"],
            adapter_dir=adapter_dir,
            log_jsonl=train_log,
            summary_json=train_sum_path,
            lam=lam,
            model_id=model_id,
            device=device,
            epochs=int(cfg["epochs"]),
            micro_batch=micro_batch,
            grad_accum=grad_accum,
            lr=float(cfg["lr"]),
            lora_r=int(cfg["lora_r"]),
            lora_alpha=int(cfg["lora_alpha"]),
            patience=3,
            max_length=max_length,
            seed=seed,
        )
        train_wall = round(time.time() - t0, 2)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        sha_after = base_safetensors_sha256()
        sha_ok = (sha_after == sha_initial)
        assert sha_ok, f"BASE MODEL SHA CHANGED AFTER {cname}!"

        ckpt_dir = checkpoints_dir / f"b1r3_{cname}"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "id": f"b1r3_{cname}",
            "parent_id": "base",
            "adapter_dir": str(adapter_dir),
            "data_sha256": data_sha,
            "base_logits_manifest": str(runs_dir / f"{prefix}_base_logits" / "manifest.json"),
            "hyperparams": {
                "lora_r": int(cfg["lora_r"]),
                "lora_alpha": int(cfg["lora_alpha"]),
                "lr": float(cfg["lr"]),
                "max_epochs": int(cfg["epochs"]),
                "lam": lam,
                "micro_batch": micro_batch,
                "grad_accum": grad_accum,
                "patience": 3,
                "seed": seed,
            },
            "n_train_new": data["n_train_new"],
            "n_val_new": data["n_val_new"],
            "n_replay": data["n_replay"],
            "wall_s": train_wall,
            "best_epoch": train_sum["best_epoch"],
            "best_val_loss": train_sum["best_val_loss"],
            "peak_vram_mib": train_sum["peak_vram_mib"],
            "sha_before": sha_before,
            "sha_after": sha_after,
            "sha256_ok": sha_ok,
        }
        (ckpt_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        print(f"STEP sweep {cname}: AFTER eval on full + balanced sets", flush=True)
        after_summary, after_rows = run_b1r3_eval(
            tag=f"{cname}_after", model_id=model_id, adapter_path=str(adapter_dir),
            runs_dir=runs_dir, prefix=prefix, device=device,
            batch_size=eval_batch_size, seed=0, resume=resume,
        )
        flips = _compute_flips(before_rows, after_rows)

        record = {
            "config": {
                "name": cname,
                "lora_r": int(cfg["lora_r"]),
                "lora_alpha": int(cfg["lora_alpha"]),
                "lr": float(cfg["lr"]),
                "epochs": int(cfg["epochs"]),
                "lam": lam,
            },
            "adapter_dir": str(adapter_dir),
            "checkpoint_meta": str(ckpt_dir / "meta.json"),
            "train_summary": train_sum,
            "before_summary": before_summary,
            "after_summary": after_summary,
            "flips": flips,
            "base_logits": {
                "dir": base_manifest["base_logits_dir"],
                "n_processed": base_manifest["n_processed"],
                "peak_vram_mib": base_manifest["peak_vram_mib"],
                "cached": base_manifest.get("cached", False),
            },
            "sha_before": sha_before,
            "sha_after": sha_after,
            "sha_ok": sha_ok,
            "total_wall_s": round(train_wall + after_summary["wall_s"], 2),
        }
        append_jsonl(sweep_jsonl, record)
        done_rows.append(record)
        done_names.add(cname)
        print(
            f"SWEEP_DONE {cname}: best_epoch={train_sum['best_epoch']} "
            f"best_val={train_sum['best_val_loss']:.4f} sha_ok={sha_ok} "
            f"probes_full={after_summary['full']['probes']['exact']}/{after_summary['full']['probes']['n']}",
            flush=True,
        )

    sha_final = base_safetensors_sha256()
    print(f"SUBSTEP final base-model SHA unchanged={sha_final == sha_initial}", flush=True)
    return done_rows


# ---------------------------------------------------------------------------
# Unit test for KL loss
# ---------------------------------------------------------------------------

def test_kl_loss_basic():
    """Unit test for compute_kl_loss.

    Tests that KL is zero when adapter = base, and positive when they differ.
    """
    import torch

    # When adapter = base, KL should be 0
    identical = torch.tensor([0.25, 0.25, 0.25, 0.25])
    kl = compute_kl_loss(identical, identical, temperature=1.0)
    assert kl.item() == 0.0, f"KL should be 0 when adapter=base, got {kl.item()}"

    # When adapter differs from base, KL should be positive
    adapter = torch.tensor([1.0, 0.0, 0.0, 0.0])
    base = torch.tensor([0.25, 0.25, 0.25, 0.25])
    kl = compute_kl_loss(adapter, base, temperature=1.0)
    assert kl.item() > 0.0, f"KL should be >0 when adapter!=base, got {kl.item()}"

    # More peaked adapter should give larger KL against uniform base
    adapter2 = torch.tensor([0.5, 0.5, 0.0, 0.0])
    kl1 = compute_kl_loss(adapter, base, temperature=1.0)
    kl2 = compute_kl_loss(adapter2, base, temperature=1.0)
    assert kl1.item() >= kl2.item(), "KL should be larger when adapter is more peaked"

    print("All KL loss unit tests passed")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description="Phase B1 round 3: data builder, eval sets, KL sweep")
    parser.add_argument(
        "command", nargs="?", default="build-data",
        choices=["build-data", "build-eval-sets", "run-sweep"], help="Subcommand",
    )
    parser.add_argument("--buffer", type=Path, default=None, help="Path to buffer JSONL")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory (runs/)")
    parser.add_argument("--prefix", type=str, default="phase_b1r3", help="Output prefix")
    parser.add_argument("--max-added", type=int, default=4, help="Max added per concept")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--adapters-dir", type=Path, default=DEFAULT_ADAPTERS_DIR)
    parser.add_argument("--checkpoints-dir", type=Path, default=DEFAULT_CHECKPOINTS_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args(argv)

    if args.command == "run-sweep":
        rows = run_b1r3_sweep(
            runs_dir=args.runs_dir,
            adapters_dir=args.adapters_dir,
            checkpoints_dir=args.checkpoints_dir,
            prefix=args.prefix,
            model_id=args.model,
            device=args.device,
            seed=args.seed,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            max_length=args.max_length,
            resume=not args.no_resume,
        )
        print(f"SWEEP_CONFIGS_DONE {len(rows)}", flush=True)
        return

    if args.command == "build-eval-sets":
        result = build_b1r3_eval_sets(
            runs_dir=args.out_dir if args.out_dir else DEFAULT_RUNS_DIR,
            seed=args.seed,
        )
        print(f"Built balanced eval sets: {result['out_path']}")
        for kind, info in result["sets"].items():
            print(f"  {kind}: n={info['n']} OUT={info['OUT']} ERR={info['ERR']}")
        return

    result = build_b1r3_data(
        buffer_path=args.buffer,
        out_dir=args.out_dir,
        prefix=args.prefix,
        max_added_per_concept=args.max_added,
        seed=args.seed,
    )

    print(f"Built {result['new_rows']} new balanced rows")
    print(f"  Output: {result['new_path']}")
    print(f"  Counts: {result['counts_path']}")
    print(f"  ERR fraction: {result['err_fraction']:.4f}")
    print(f"  Per-topic counts: {json.dumps(result['per_topic'], indent=2)}")


if __name__ == "__main__":
    main()