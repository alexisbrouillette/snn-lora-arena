"""Phase B round 1: first Sleep (LoRA on frozen Qwen3-1.7B).

Subcommands:
  build-data   Build Sleep train/val + held-out retention from r4d buffer/probes/journals.
  train        Train LoRA (r=16, attn+MLP) on output tokens only with early stopping + resume.
  eval         Evaluate probes, held-out retention, Sleep sanity, and M5 r3 16-task gate.
  report       Plot training curve PNG and write docs/phase_b_r1_report.md from files.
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
import struct
import sys
import time
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
os.environ.setdefault("USE_HUB_KERNELS", "NO")

from sponge_idle_loop import (  # noqa: E402
    _concept_func_name,
    _playground,
    _wrap_chat,
    build_predict_prompt,
    load_model,
    normalized_code_key,
    parse_prediction,
    per_token_nll,
    real_generate_batch,
)

DEFAULT_MODEL = "Qwen/Qwen3-1.7B"
DEFAULT_RUNS_DIR = HERE / "runs"
DEFAULT_DOCS_DIR = HERE / "docs"
DEFAULT_ADAPTER_DIR = HERE / "adapters" / "phase_b_r1"
DEFAULT_EXAMPLES_PATH = HERE / "chapters" / "examples.json"
DEFAULT_JOURNALS = (
    "phase_a_r4d_journal.jsonl",
    "phase_a_r4c_journal.jsonl",
    "phase_a_r4b_journal.jsonl",
    "phase_a_r4_journal.jsonl",
)
LORA_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)
_BISECT_RE = re.compile(r"\bbisect\b")
_CHAPTER_TOPICS = frozenset({"wire_log", "vault_ledger", "grid_query", "pack_frame"})


def read_jsonl(path: Path) -> List[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out: List[dict] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                out.append(json.loads(s))
    return out


def write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, row: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        fh.flush()


def base_safetensors_sha256(cache_root: Optional[str] = None) -> Dict[str, str]:
    """SHA-256 of cached Qwen3-1.7B safetensors shards."""
    root = Path(cache_root) if cache_root else Path(
        os.path.expanduser("~/.cache/huggingface/hub/models--Qwen--Qwen3-1.7B")
    )
    paths = sorted(glob.glob(str(root / "snapshots" / "*" / "*.safetensors")))
    hashes: Dict[str, str] = {}
    for p in paths:
        h = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
        hashes[os.path.basename(p)] = h.hexdigest()
    return hashes


def load_example_calls(examples_path: Path = DEFAULT_EXAMPLES_PATH) -> Dict[str, Dict[str, str]]:
    raw = json.loads(Path(examples_path).read_text(encoding="utf-8"))
    return {
        topic: {fn: info["call"] for fn, info in fns.items()}
        for topic, fns in raw.items()
    }


def match_echo_function(
    topic: str, code: str, calls_by_topic: Dict[str, Dict[str, str]]
) -> Optional[str]:
    """Return function name if `code` contains a verbatim chapter example call."""
    if not code or topic not in calls_by_topic:
        return None
    for fn, call in calls_by_topic[topic].items():
        if call and call in code:
            return fn
    return None


def is_bisect_entry(topic: str, code: str) -> bool:
    return topic == "bisect" or bool(_BISECT_RE.search(code or ""))


def _stratified_half_split(rows: List[dict], seed: int) -> Tuple[List[dict], List[dict]]:
    """Deterministic 50/50 split stratified by topic."""
    rng = random.Random(seed)
    by_topic: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r)
    first: List[dict] = []
    second: List[dict] = []
    toggle = 0
    for topic in sorted(by_topic):
        items = list(by_topic[topic])
        rng.shuffle(items)
        half = len(items) // 2
        if len(items) % 2 == 1:
            if toggle % 2 == 0:
                first.extend(items[: half + 1])
                second.extend(items[half + 1:])
            else:
                first.extend(items[:half])
                second.extend(items[half:])
            toggle += 1
        else:
            first.extend(items[:half])
            second.extend(items[half:])
    return first, second


def _select_stratified(rows: List[dict], k: int, seed: int) -> List[dict]:
    """Select k rows stratified by topic (without replacement when k <= len(rows))."""
    if k <= 0:
        return []
    rng = random.Random(seed)
    if k >= len(rows):
        out = list(rows)
        if k > len(rows):
            extra_pool = list(rows)
            rng.shuffle(extra_pool)
            i = 0
            while len(out) < k:
                out.append(dict(extra_pool[i % len(extra_pool)], repeated=True))
                i += 1
        return out
    by_topic: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_topic[r["topic"]].append(r)
    for topic in by_topic:
        rng.shuffle(by_topic[topic])
    total = len(rows)
    counts = {t: int(round(k * len(items) / total)) for t, items in by_topic.items()}
    for t in counts:
        counts[t] = min(counts[t], len(by_topic[t]))
    while sum(counts.values()) < k:
        cands = [t for t in sorted(by_topic) if counts[t] < len(by_topic[t])]
        if not cands:
            break
        cands.sort(key=lambda t: (counts[t] / len(by_topic[t]), t))
        counts[cands[0]] += 1
    while sum(counts.values()) > k:
        cands = [t for t in sorted(by_topic) if counts[t] > 0]
        cands.sort(key=lambda t: (-counts[t] / len(by_topic[t]), t))
        counts[cands[0]] -= 1
    selected: List[dict] = []
    for t in sorted(by_topic):
        selected.extend(by_topic[t][: counts[t]])
    rng.shuffle(selected)
    return selected


def build_sleep_data(
    buffer_path: Path,
    probes_path: Path,
    journal_paths: Sequence[Path],
    examples_path: Path = DEFAULT_EXAMPLES_PATH,
    out_dir: Path = DEFAULT_RUNS_DIR,
    prefix: str = "phase_b_r1",
    replay_ratio: float = 3.0,
    val_frac: float = 0.10,
    seed: int = 42,
    record_sha256: bool = True,
) -> dict:
    """Build Sleep train/val + held-out retention sets and enforce all invariants."""
    buf_rows = read_jsonl(Path(buffer_path))
    probe_rows = read_jsonl(Path(probes_path))
    calls_by_topic = load_example_calls(Path(examples_path))

    probe_keys = {normalized_code_key(r["code"]) for r in probe_rows}
    all_buf_keys = {normalized_code_key(r["code"]) for r in buf_rows}

    # 1) Filter buffer: exclude suspect_misuse, exclude bisect, cap echo <= 1 per fn, keep signature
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
        if is_bisect_entry(topic, code):
            dropped["bisect"] += 1
            continue
        key = normalized_code_key(code)
        if key in probe_keys:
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

    # 2) Retention candidates from journals: exact_match, non-dropped, no bisect, no buf/probe overlap
    ret_by_key: Dict[str, dict] = {}
    ret_by_journal = Counter()
    for jp in journal_paths:
        jp = Path(jp)
        if not jp.exists():
            continue
        for rec in read_jsonl(jp):
            topic = rec.get("topic") or ""
            if topic == "bisect":
                continue
            for ev in rec.get("evaluations", []):
                if ev.get("drop") is not None:
                    continue
                if not ev.get("exact_match"):
                    continue
                code = ev.get("code") or ""
                actual = ev.get("actual") or ""
                if not code or not actual:
                    continue
                if is_bisect_entry(topic, code):
                    continue
                key = normalized_code_key(code)
                if key in all_buf_keys or key in probe_keys or key in ret_by_key:
                    continue
                ret_by_key[key] = {
                    "code": code,
                    "canonical_output": actual,
                    "topic": topic,
                    "source": "replay",
                    "tag": None,
                    "is_echo": False,
                    "journal": jp.name,
                }
                ret_by_journal[jp.name] += 1

    retention_all = list(ret_by_key.values())
    replay_half, heldout_half = _stratified_half_split(retention_all, seed=seed)

    # 3) Split unique new + unique replay_half into val and train pools FIRST so train & val
    #    are strictly disjoint even if replay_ratio=2.0 needs deterministic repeats on train.
    target_replay_total = max(1, int(round(len(new_rows) / float(replay_ratio))))
    n_val_new = max(1, int(round(len(new_rows) * val_frac)))
    n_val_replay = max(1, int(round(target_replay_total * val_frac)))
    n_val_replay = min(n_val_replay, max(1, len(replay_half) // 2))

    rng_new = random.Random(seed + 101)
    new_shuffled = list(new_rows)
    rng_new.shuffle(new_shuffled)
    val_new = new_shuffled[:n_val_new]
    train_new = new_shuffled[n_val_new:]

    rng_rep = random.Random(seed + 202)
    rep_shuffled = list(replay_half)
    rng_rep.shuffle(rep_shuffled)
    val_replay = rep_shuffled[:n_val_replay]
    train_replay_pool = rep_shuffled[n_val_replay:]
    n_train_replay = max(0, target_replay_total - len(val_replay))
    train_replay = _select_stratified(train_replay_pool, n_train_replay, seed=seed + 303)

    train_rows = train_new + train_replay
    val_rows = val_new + val_replay
    rng_mix = random.Random(seed + 404)
    rng_mix.shuffle(train_rows)
    rng_mix.shuffle(val_rows)

    for i, r in enumerate(train_rows):
        r["id"] = f"train_{i:04d}"
    for i, r in enumerate(val_rows):
        r["id"] = f"val_{i:04d}"
    for i, r in enumerate(heldout_half):
        r["id"] = f"ret_{i:04d}"
        r["source"] = "retention_heldout"

    # 4) Strict invariants
    train_keys = {normalized_code_key(r["code"]) for r in train_rows}
    val_keys = {normalized_code_key(r["code"]) for r in val_rows}
    sleep_keys = train_keys | val_keys
    heldout_keys = {normalized_code_key(r["code"]) for r in heldout_half}

    assert len(sleep_keys & probe_keys) == 0, "Sleep overlaps with probes!"
    assert len(sleep_keys & heldout_keys) == 0, "Sleep overlaps with held-out retention!"
    assert len(train_keys & val_keys) == 0, "Sleep train overlaps with Sleep val!"
    assert len(heldout_keys & probe_keys) == 0, "Held-out retention overlaps with probes!"
    for split_name, rows in (("train", train_rows), ("val", val_rows)):
        for r in rows:
            assert not is_bisect_entry(r["topic"], r["code"]), f"bisect found in {split_name}"
            assert r.get("tag") != "suspect_misuse", f"suspect_misuse found in {split_name}"

    echo_check = Counter()
    for r in train_rows + val_rows:
        efn = match_echo_function(r["topic"], r["code"], calls_by_topic)
        if efn is not None:
            echo_check[(r["topic"], efn)] += 1
    assert all(c <= 1 for c in echo_check.values()), f"Echo cap violated: {echo_check}"

    # Write outputs
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / f"{prefix}_sleep_train.jsonl"
    val_path = out_dir / f"{prefix}_sleep_val.jsonl"
    heldout_path = out_dir / f"{prefix}_retention_heldout.jsonl"
    manifest_path = out_dir / f"{prefix}_data_manifest.json"

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)
    write_jsonl(heldout_path, heldout_half)

    n_new_total = len(train_new) + len(val_new)
    n_rep_total = len(train_replay) + len(val_replay)
    manifest = {
        "prefix": prefix,
        "seed": seed,
        "replay_ratio_target": float(replay_ratio),
        "replay_ratio_actual": round(n_new_total / max(1, n_rep_total), 3),
        "val_frac_target": float(val_frac),
        "buffer_raw": len(buf_rows),
        "dropped": dict(dropped),
        "new_kept": n_new_total,
        "new_signature_kept": sum(1 for r in new_rows if r.get("tag") == "signature"),
        "new_echo_kept": sum(1 for r in new_rows if r.get("is_echo")),
        "retention_candidates_total": len(retention_all),
        "retention_by_journal": dict(ret_by_journal),
        "retention_replay_half": len(replay_half),
        "retention_heldout": len(heldout_half),
        "replay_used": n_rep_total,
        "replay_unique_used": len({normalized_code_key(r["code"]) for r in train_replay + val_replay}),
        "sleep_total": len(train_rows) + len(val_rows),
        "sleep_train": len(train_rows),
        "sleep_val": len(val_rows),
        "sleep_train_by_source": dict(Counter(r["source"] for r in train_rows)),
        "sleep_val_by_source": dict(Counter(r["source"] for r in val_rows)),
        "sleep_by_topic": dict(Counter(r["topic"] for r in train_rows + val_rows)),
        "heldout_by_topic": dict(Counter(r["topic"] for r in heldout_half)),
        "probes_total": len(probe_rows),
        "probes_bisect": sum(1 for r in probe_rows if r["topic"] == "bisect"),
        "probes_trained": sum(1 for r in probe_rows if r["topic"] != "bisect"),
        "probes_echo_derived": sum(
            1 for r in probe_rows
            if match_echo_function(r["topic"], r.get("parent_code") or "", calls_by_topic) is not None
        ),
        "paths": {
            "train": str(train_path),
            "val": str(val_path),
            "heldout": str(heldout_path),
        },
        "base_sha256_before": base_safetensors_sha256() if record_sha256 else {},
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Tokenization & output-only loss masking
# ---------------------------------------------------------------------------

def encode_sleep_example(
    tok, code: str, canonical_output: str, max_length: int = 512
) -> Dict[str, List[int]]:
    """Encode exact prediction prompt + canonical_output (+ EOS), loss on output tokens only."""
    ctx = _wrap_chat(tok, build_predict_prompt(code))
    eos = getattr(tok, "eos_token", None) or ""
    target = canonical_output + eos
    full_text = ctx + target

    start_idx = None
    try:
        enc = tok(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc.get("offset_mapping")
    except Exception:
        enc = tok(full_text, add_special_tokens=False)
        offsets = None

    ids = list(enc["input_ids"])
    if offsets:
        cands = [j for j, (a, _b) in enumerate(offsets) if a >= len(ctx)]
        if cands:
            start_idx = cands[0]
    if start_idx is None:
        ctx_ids = tok(ctx, add_special_tokens=False)["input_ids"]
        start_idx = len(ctx_ids)

    if len(ids) > max_length:
        ids = ids[:max_length]
    start_idx = min(start_idx, len(ids))
    labels = [-100] * start_idx + list(ids[start_idx:])
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": labels,
        "prompt_len": start_idx,
        "target_len": len(ids) - start_idx,
    }


def collate_sleep_batch(batch: Sequence[Dict[str, List[int]]], pad_id: int) -> dict:
    """Right-pad batch; labels are -100 on all pad positions (never masks EOS)."""
    import torch

    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids = []
    attention_mask = []
    labels = []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_id] * pad_n)
        attention_mask.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["labels"] + [-100] * pad_n)
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


# ---------------------------------------------------------------------------
# LoRA training with 10% val split, early stopping, epoch checkpoints, resume
# ---------------------------------------------------------------------------

def _resolve_lora_targets(model, requested: Sequence[str] = LORA_TARGET_MODULES) -> List[str]:
    names = {name.split(".")[-1] for name, _m in model.named_modules()}
    found = [t for t in requested if t in names]
    if found:
        return found
    # Tiny-model fallback (e.g., GPT2 uses c_attn/c_proj/c_fc)
    return [t for t in ("c_attn", "c_proj", "c_fc") if t in names]


def evaluate_val_loss(model, val_encoded: Sequence[dict], pad_id: int, device: str, batch_size: int = 4) -> float:
    """Token-weighted cross-entropy loss on output tokens only."""
    import torch

    was_training = model.training
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for i in range(0, len(val_encoded), batch_size):
            batch = collate_sleep_batch(val_encoded[i: i + batch_size], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            # Standard CausalLM shifts labels by 1 internally: count active shifted tokens
            n_tok = int((batch["labels"][:, 1:] != -100).sum().item())
            if n_tok > 0:
                total_loss += float(out.loss.item()) * n_tok
                total_tokens += n_tok
    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


def train_sleep(
    train_rows: Sequence[dict],
    val_rows: Sequence[dict],
    model_id: str = DEFAULT_MODEL,
    adapter_dir: Path = DEFAULT_ADAPTER_DIR,
    log_jsonl: Path = DEFAULT_RUNS_DIR / "phase_b_r1_train_log.jsonl",
    summary_json: Path = DEFAULT_RUNS_DIR / "phase_b_r1_train_summary.json",
    device: str = "cuda",
    epochs: int = 12,
    micro_batch: int = 2,
    grad_accum: int = 4,
    lr: float = 1.5e-4,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.10,
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    patience: int = 3,
    min_delta: float = 1e-4,
    max_length: int = 512,
    seed: int = 42,
    resume: bool = False,
    model=None,
    tok=None,
) -> dict:
    """Train LoRA adapter on output tokens only with early stopping & --resume."""
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    adapter_dir = Path(adapter_dir)
    ckpt_root = adapter_dir / "checkpoints"
    state_path = ckpt_root / "train_state.json"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)
    log_jsonl = Path(log_jsonl)
    summary_json = Path(summary_json)

    if model is None or tok is None:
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
    else:
        dtype = next(model.parameters()).dtype

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    train_encoded = [encode_sleep_example(tok, r["code"], r["canonical_output"], max_length) for r in train_rows]
    val_encoded = [encode_sleep_example(tok, r["code"], r["canonical_output"], max_length) for r in val_rows]

    start_epoch = 1
    global_step = 0
    best_val_loss = float("inf")
    best_epoch = 0
    no_improve = 0

    if resume and state_path.exists():
        st = json.loads(state_path.read_text(encoding="utf-8"))
        last_ckpt = Path(st["last_checkpoint"])
        model = PeftModel.from_pretrained(model, str(last_ckpt), is_trainable=True)
        start_epoch = int(st["epoch"]) + 1
        global_step = int(st["global_step"])
        best_val_loss = float(st["best_val_loss"])
        best_epoch = int(st["best_epoch"])
        no_improve = int(st["no_improve"])
        target_modules = list(st.get("target_modules", LORA_TARGET_MODULES))
        print(f"RESUMED from epoch {st['epoch']} step {global_step} best_val={best_val_loss:.4f}", flush=True)
    else:
        if log_jsonl.exists():
            log_jsonl.unlink()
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

    if resume and state_path.exists():
        opt_pt = Path(st["last_checkpoint"]) / "optimizer.pt"
        if opt_pt.exists():
            saved = torch.load(opt_pt, map_location="cpu", weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])

    # Epoch 0 baseline validation loss (only on fresh run)
    if start_epoch == 1:
        val0 = evaluate_val_loss(model, val_encoded, pad_id, device, batch_size=max(1, micro_batch * 2))
        best_val_loss = val0
        best_epoch = 0
        append_jsonl(log_jsonl, {
            "event": "val", "epoch": 0, "step": 0,
            "val_loss": round(val0, 6), "best_val_loss": round(best_val_loss, 6),
            "elapsed_s": round(time.time() - t0, 2),
        })
        print(f"STEP 0/{epochs} baseline val_loss={val0:.4f}", flush=True)

    stopped_early = False
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        order = list(range(len(train_encoded)))
        random.Random(seed + epoch * 17).shuffle(order)
        optimizer.zero_grad(set_to_none=True)

        accum_loss = 0.0
        accum_micro = 0
        epoch_step_losses: List[float] = []
        n_batches = math.ceil(len(order) / micro_batch)

        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch: (b_idx + 1) * micro_batch]
            batch = collate_sleep_batch([train_encoded[j] for j in idxs], pad_id)
            batch = {k: v.to(device) for k, v in batch.items()}
            out = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )
            loss = out.loss
            accum_loss += float(loss.item())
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
                    "train_loss": round(step_loss, 6), "lr": cur_lr,
                    "grad_norm": round(grad_norm, 4),
                    "elapsed_s": round(time.time() - t0, 2),
                })
                if global_step % 5 == 0 or b_idx == n_batches - 1:
                    print(
                        f"  SUBSTEP epoch={epoch}/{epochs} step={global_step}/{total_steps} "
                        f"train_loss={step_loss:.4f} lr={cur_lr:.2e}",
                        flush=True,
                    )
                accum_loss = 0.0
                accum_micro = 0

        val_loss = evaluate_val_loss(model, val_encoded, pad_id, device, batch_size=max(1, micro_batch * 2))
        train_mean = sum(epoch_step_losses) / max(1, len(epoch_step_losses))
        improved = val_loss < (best_val_loss - min_delta)
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            no_improve = 0
            model.save_pretrained(str(adapter_dir))
        else:
            no_improve += 1

        # Save epoch checkpoint + resume state
        ep_ckpt = ckpt_root / f"epoch_{epoch:02d}"
        model.save_pretrained(str(ep_ckpt))
        torch.save(
            {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
            ep_ckpt / "optimizer.pt",
        )
        state_path.write_text(json.dumps({
            "epoch": epoch, "global_step": global_step,
            "best_val_loss": best_val_loss, "best_epoch": best_epoch,
            "no_improve": no_improve, "last_checkpoint": str(ep_ckpt),
            "target_modules": target_modules,
        }, indent=2) + "\n", encoding="utf-8")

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

    # If epoch 0 was somehow best (never improved), still save final adapter so dir is valid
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
        "target_modules": target_modules,
        "n_trainable_params": n_trainable,
        "n_total_params": n_total,
        "trainable_pct": round(100.0 * n_trainable / max(1, n_total), 3),
        "n_train": len(train_encoded),
        "n_val": len(val_encoded),
        "epochs_max": epochs,
        "epochs_ran": epoch if start_epoch <= epochs else start_epoch - 1,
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
    return summary


# ---------------------------------------------------------------------------
# Before/after evaluation (probes, retention, sleep sanity, M5 r3 gate)
# ---------------------------------------------------------------------------

def eval_predict_set(
    model,
    tok,
    device: str,
    rows: Sequence[dict],
    out_jsonl: Path,
    label: str,
    batch_size: int = 8,
    max_new_tokens: int = 48,
    resume: bool = False,
    calls_by_topic: Optional[Dict[str, Dict[str, str]]] = None,
) -> List[dict]:
    """Greedy prediction + per-token NLL on a dataset, flushed per item with --resume."""
    out_jsonl = Path(out_jsonl)
    existing: List[dict] = read_jsonl(out_jsonl) if (resume and out_jsonl.exists()) else []
    done_n = len(existing)
    if not resume and out_jsonl.exists():
        out_jsonl.unlink()
        existing = []
        done_n = 0

    results = list(existing)
    total = len(rows)
    for start in range(done_n, total, batch_size):
        chunk = rows[start: start + batch_size]
        prompts = [build_predict_prompt(r["code"]) for r in chunk]
        raws = real_generate_batch(
            model, tok, device, prompts, max_new_tokens=max_new_tokens, temperature=0.0,
            stop_after_first_prediction=False,
        )
        for offset, (r, raw) in enumerate(zip(chunk, raws)):
            idx = start + offset
            pred = parse_prediction(raw)
            actual = r["canonical_output"]
            ctx = _wrap_chat(tok, prompts[offset])
            nll = float(per_token_nll(model, tok, device, ctx, actual))
            rec = {
                "idx": idx,
                "topic": r["topic"],
                "code": r["code"],
                "actual": actual,
                "predicted": pred,
                "raw_tail": (raw or "")[:200],
                "exact_match": bool(pred == actual),
                "nll": round(nll, 6),
            }
            if "function" in r:
                rec["function"] = r["function"]
            if "source" in r:
                rec["source"] = r["source"]
            if "split" in r:
                rec["split"] = r["split"]
            if "parent_code" in r:
                rec["parent_code"] = r["parent_code"]
                if calls_by_topic is not None:
                    rec["echo_derived"] = (
                        match_echo_function(r["topic"], r.get("parent_code") or "", calls_by_topic) is not None
                    )
            append_jsonl(out_jsonl, rec)
            results.append(rec)
        n_ok = sum(1 for x in results if x["exact_match"])
        print(
            f"  SUBSTEP {label} {len(results)}/{total} exact={n_ok}/{len(results)} "
            f"({100.0 * n_ok / max(1, len(results)):.1f}%)",
            flush=True,
        )
    return results


def eval_m5_r3_gate(
    model,
    tok,
    out_jsonl: Path,
    n_per_chapter: int = 4,
    max_new_tokens: int = 512,
    resume: bool = False,
) -> List[dict]:
    """Milestone 5 round 3 gate (16 tasks closed-book, greedy, 1 shot, pytest)."""
    from m5_chapter_bench import load_chapter_tasks
    from m5_code_bench import extract_python_code, verify_solution
    from m5_sponge_loop import _first_n_per_chapter, strip_think
    from probe_col0 import _generate_counted

    tasks = _first_n_per_chapter(load_chapter_tasks(split="train"), n_per_chapter)
    out_jsonl = Path(out_jsonl)
    existing = read_jsonl(out_jsonl) if (resume and out_jsonl.exists()) else []
    done_slugs = {(r["chapter"], r["slug"]) for r in existing}
    if not resume and out_jsonl.exists():
        out_jsonl.unlink()
        existing = []
        done_slugs = set()

    results = list(existing)
    for i, ex in enumerate(tasks, 1):
        key = (ex["cluster"], ex["slug"])
        if key in done_slugs:
            continue
        raw, n_new = _generate_counted(model, tok, ex["prompt"], max_new_tokens, sample=False, temp=0.0)
        cand = extract_python_code(strip_think(raw))
        res = verify_solution(ex, cand)
        rec = {
            "idx": i - 1,
            "chapter": ex["cluster"],
            "slug": ex["slug"],
            "split": ex["split"],
            "mode": "closed",
            "passed": bool(res["passed"]),
            "rc": int(res.get("returncode", -1)),
            "n_new": int(n_new),
            "truncated": int(n_new) >= int(max_new_tokens),
            "tb_tail": (res.get("traceback", "") or "")[-160:],
        }
        append_jsonl(out_jsonl, rec)
        results.append(rec)
        print(
            f"  SUBSTEP gate {len(results)}/{len(tasks)} {ex['cluster']}/{ex['slug']} passed={rec['passed']}",
            flush=True,
        )
    return results


def summarize_eval(
    probes: Sequence[dict],
    retention: Sequence[dict],
    sleep_rows: Sequence[dict],
    gate_rows: Sequence[dict],
) -> dict:
    def _agg(items: Sequence[dict]) -> dict:
        n = len(items)
        exact = sum(1 for x in items if x["exact_match"])
        mean_nll = sum(x["nll"] for x in items) / n if n else 0.0
        return {"n": n, "exact": exact, "exact_rate": round(exact / n, 4) if n else 0.0, "mean_nll": round(mean_nll, 4)}

    by_topic: Dict[str, dict] = {}
    for t in sorted({x["topic"] for x in probes}):
        by_topic[t] = _agg([x for x in probes if x["topic"] == t])

    trained = [x for x in probes if x["topic"] != "bisect"]
    bisect = [x for x in probes if x["topic"] == "bisect"]
    echo = [x for x in probes if x.get("echo_derived")]
    explor = [x for x in probes if not x.get("echo_derived")]
    chp_echo = [x for x in echo if x["topic"] in _CHAPTER_TOPICS]
    chp_explor = [x for x in explor if x["topic"] in _CHAPTER_TOPICS]

    gate_by_ch = {}
    for ch in sorted({x["chapter"] for x in gate_rows}):
        sub = [x for x in gate_rows if x["chapter"] == ch]
        gate_by_ch[ch] = {"passed": sum(1 for x in sub if x["passed"]), "n": len(sub)}

    return {
        "probes_all": _agg(probes),
        "probes_trained": _agg(trained),
        "probes_bisect": _agg(bisect),
        "probes_echo_derived": _agg(echo),
        "probes_exploration_derived": _agg(explor),
        "probes_chapter_echo": _agg(chp_echo),
        "probes_chapter_exploration": _agg(chp_explor),
        "probes_by_topic": by_topic,
        "retention": _agg(retention),
        "sleep_all": _agg(sleep_rows),
        "sleep_train": _agg([x for x in sleep_rows if x.get("split") == "train"]),
        "sleep_val": _agg([x for x in sleep_rows if x.get("split") == "val"]),
        "sleep_new": _agg([x for x in sleep_rows if x.get("source") == "new"]),
        "sleep_replay": _agg([x for x in sleep_rows if x.get("source") == "replay"]),
        "gate": {
            "passed": sum(1 for x in gate_rows if x["passed"]),
            "n": len(gate_rows),
            "by_chapter": gate_by_ch,
        },
    }


def run_eval(
    stage: str,
    model_id: str = DEFAULT_MODEL,
    adapter_path: Optional[str] = None,
    runs_dir: Path = DEFAULT_RUNS_DIR,
    prefix: str = "phase_b_r1",
    probes_path: Path = DEFAULT_RUNS_DIR / "phase_a_r4d_probes.jsonl",
    examples_path: Path = DEFAULT_EXAMPLES_PATH,
    device: str = "cuda",
    batch_size: int = 8,
    seed: int = 0,
    resume: bool = False,
    skip_gate: bool = False,
) -> dict:
    """Run before or after evaluation on probes, held-out retention, Sleep sanity, and M5 r3 gate."""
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
    probes_in = read_jsonl(Path(probes_path))
    ret_in = read_jsonl(runs_dir / f"{prefix}_retention_heldout.jsonl")
    sleep_train_in = [dict(r, split="train") for r in read_jsonl(runs_dir / f"{prefix}_sleep_train.jsonl")]
    sleep_val_in = [dict(r, split="val") for r in read_jsonl(runs_dir / f"{prefix}_sleep_val.jsonl")]
    sleep_in = sleep_train_in + sleep_val_in

    print(f"STEP 1/4 eval {stage} probes (n={len(probes_in)})", flush=True)
    probes_res = eval_predict_set(
        model, tok, device, probes_in,
        runs_dir / f"{prefix}_{stage}_probes.jsonl",
        label=f"{stage}_probes", batch_size=batch_size, resume=resume,
        calls_by_topic=calls_by_topic,
    )
    print(f"STEP 2/4 eval {stage} retention (n={len(ret_in)})", flush=True)
    ret_res = eval_predict_set(
        model, tok, device, ret_in,
        runs_dir / f"{prefix}_{stage}_retention.jsonl",
        label=f"{stage}_retention", batch_size=batch_size, resume=resume,
    )
    print(f"STEP 3/4 eval {stage} sleep sanity (n={len(sleep_in)})", flush=True)
    sleep_res = eval_predict_set(
        model, tok, device, sleep_in,
        runs_dir / f"{prefix}_{stage}_sleep.jsonl",
        label=f"{stage}_sleep", batch_size=batch_size, resume=resume,
    )
    gate_res: List[dict] = []
    if not skip_gate:
        print(f"STEP 4/4 eval {stage} M5 r3 gate (16 tasks closed-book)", flush=True)
        gate_res = eval_m5_r3_gate(
            model, tok,
            runs_dir / f"{prefix}_{stage}_gate.jsonl",
            n_per_chapter=4, resume=resume,
        )

    summary = summarize_eval(probes_res, ret_res, sleep_res, gate_res)
    summary["stage"] = stage
    summary["adapter_path"] = adapter_path
    summary["seed"] = seed
    summary["wall_s"] = round(time.time() - t0, 2)
    if str(device).startswith("cuda") and torch.cuda.is_available():
        summary["peak_vram_mib"] = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    out_summary = runs_dir / f"{prefix}_{stage}_summary.json"
    out_summary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"SUMMARY {stage} " + json.dumps({
        "probes_trained": summary["probes_trained"],
        "probes_bisect": summary["probes_bisect"],
        "retention": summary["retention"],
        "sleep_all": summary["sleep_all"],
        "gate": summary["gate"]["passed"],
    }), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Pure-stdlib PNG training-curve plotter (zero extra deps)
# ---------------------------------------------------------------------------

_FONT_5X7 = {
    "0": ["01110", "10001", "10011", "10101", "11001", "10001", "01110"],
    "1": ["00100", "01100", "00100", "00100", "00100", "00100", "01110"],
    "2": ["01110", "10001", "00001", "00110", "01000", "10000", "11111"],
    "3": ["11110", "00001", "00001", "01110", "00001", "00001", "11110"],
    "4": ["00010", "00110", "01010", "10010", "11111", "00010", "00010"],
    "5": ["11111", "10000", "11110", "00001", "00001", "10001", "01110"],
    "6": ["01110", "10000", "11110", "10001", "10001", "10001", "01110"],
    "7": ["11111", "00001", "00010", "00100", "01000", "01000", "01000"],
    "8": ["01110", "10001", "10001", "01110", "10001", "10001", "01110"],
    "9": ["01110", "10001", "10001", "01111", "00001", "00010", "01100"],
    ".": ["00000", "00000", "00000", "00000", "00000", "01100", "01100"],
    "-": ["00000", "00000", "00000", "11111", "00000", "00000", "00000"],
    ":": ["00000", "00100", "00100", "00000", "00100", "00100", "00000"],
    "(": ["00010", "00100", "01000", "01000", "01000", "00100", "00010"],
    ")": ["01000", "00100", "00010", "00010", "00010", "00100", "01000"],
    " ": ["00000", "00000", "00000", "00000", "00000", "00000", "00000"],
    "=": ["00000", "00000", "11111", "00000", "11111", "00000", "00000"],
    "A": ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    "B": ["11110", "10001", "10001", "11110", "10001", "10001", "11110"],
    "C": ["01110", "10001", "10000", "10000", "10000", "10001", "01110"],
    "D": ["11100", "10010", "10001", "10001", "10001", "10010", "11100"],
    "E": ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    "F": ["11111", "10000", "10000", "11110", "10000", "10000", "10000"],
    "G": ["01110", "10001", "10000", "10111", "10001", "10001", "01110"],
    "H": ["10001", "10001", "10001", "11111", "10001", "10001", "10001"],
    "I": ["01110", "00100", "00100", "00100", "00100", "00100", "01110"],
    "K": ["10001", "10010", "10100", "11000", "10100", "10010", "10001"],
    "L": ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    "M": ["10001", "11011", "10101", "10101", "10001", "10001", "10001"],
    "N": ["10001", "11001", "10101", "10011", "10001", "10001", "10001"],
    "O": ["01110", "10001", "10001", "10001", "10001", "10001", "01110"],
    "P": ["11110", "10001", "10001", "11110", "10000", "10000", "10000"],
    "R": ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    "S": ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    "T": ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    "U": ["10001", "10001", "10001", "10001", "10001", "10001", "01110"],
    "V": ["10001", "10001", "10001", "10001", "10001", "01010", "00100"],
    "W": ["10001", "10001", "10001", "10101", "10101", "11011", "10001"],
    "X": ["10001", "10001", "01010", "00100", "01010", "10001", "10001"],
    "Y": ["10001", "10001", "01010", "00100", "00100", "00100", "00100"],
}


def _write_png_rgb(path: Path, width: int, height: int, pixels: bytearray) -> None:
    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    raw = bytearray()
    stride = width * 3
    for y in range(height):
        raw.append(0)
        raw.extend(pixels[y * stride: (y + 1) * stride])
    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(png)


def plot_training_curve(log_jsonl: Path, out_png: Path, title: str = "PHASE B R1 SLEEP LOSS") -> Path:
    rows = read_jsonl(Path(log_jsonl))
    train_pts = [(r["step"], r["train_loss"]) for r in rows if r.get("event") == "train"]
    val_pts = [(r["step"], r["val_loss"], r["epoch"]) for r in rows if r.get("event") == "val"]

    W, H = 820, 480
    L, R, T, B = 75, 30, 50, 65
    PW, PH = W - L - R, H - T - B
    buf = bytearray([255] * (W * H * 3))

    def set_px(x: int, y: int, col: Tuple[int, int, int]) -> None:
        if 0 <= x < W and 0 <= y < H:
            o = (y * W + x) * 3
            buf[o], buf[o + 1], buf[o + 2] = col

    def draw_line(x0: int, y0: int, x1: int, y1: int, col: Tuple[int, int, int], thick: int = 1) -> None:
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx = 1 if x0 < x1 else -1
        sy = 1 if y0 < y1 else -1
        err = dx - dy
        while True:
            for ox in range(-thick // 2, thick // 2 + 1):
                for oy in range(-thick // 2, thick // 2 + 1):
                    set_px(x0 + ox, y0 + oy, col)
            if x0 == x1 and y0 == y1:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x0 += sx
            if e2 < dx:
                err += dx
                y0 += sy

    def draw_circle(cx: int, cy: int, rad: int, col: Tuple[int, int, int]) -> None:
        for dx in range(-rad, rad + 1):
            for dy in range(-rad, rad + 1):
                if dx * dx + dy * dy <= rad * rad:
                    set_px(cx + dx, cy + dy, col)

    def draw_text(x: int, y: int, text: str, col: Tuple[int, int, int] = (30, 30, 30), scale: int = 1) -> None:
        cx = x
        for ch in text.upper():
            glyph = _FONT_5X7.get(ch, _FONT_5X7[" "])
            for gy, row_bits in enumerate(glyph):
                for gx, bit in enumerate(row_bits):
                    if bit == "1":
                        for sx in range(scale):
                            for sy in range(scale):
                                set_px(cx + gx * scale + sx, y + gy * scale + sy, col)
            cx += 6 * scale

    all_x = [p[0] for p in train_pts] + [p[0] for p in val_pts] or [0, 1]
    all_y = [p[1] for p in train_pts] + [p[1] for p in val_pts] or [0.0, 1.0]
    max_x = max(1, max(all_x))
    min_y = 0.0
    max_y = max(0.2, max(all_y) * 1.12)

    def to_xy(x: float, y: float) -> Tuple[int, int]:
        px = L + int(round((x / max_x) * PW))
        py = T + PH - int(round(((y - min_y) / (max_y - min_y)) * PH))
        return px, py

    # Grid & axes
    for i in range(6):
        yv = min_y + (max_y - min_y) * i / 5.0
        _, py = to_xy(0, yv)
        draw_line(L, py, L + PW, py, (230, 230, 235), 1)
        draw_text(10, py - 3, f"{yv:.2f}", (80, 80, 90), 1)
    for i in range(6):
        xv = max_x * i / 5.0
        px, _ = to_xy(xv, 0)
        draw_line(px, T, px, T + PH, (230, 230, 235), 1)
        draw_text(px - 10, T + PH + 10, f"{int(round(xv))}", (80, 80, 90), 1)
    draw_line(L, T, L, T + PH, (40, 40, 50), 2)
    draw_line(L, T + PH, L + PW, T + PH, (40, 40, 50), 2)

    # Train curve (blue)
    blue = (45, 110, 210)
    for (x0, y0), (x1, y1) in zip(train_pts, train_pts[1:]):
        p0, p1 = to_xy(x0, y0), to_xy(x1, y1)
        draw_line(p0[0], p0[1], p1[0], p1[1], blue, 2)

    # Val curve (orange-red) + markers + best epoch highlight (green)
    orange = (220, 75, 45)
    for (x0, y0, _), (x1, y1, _) in zip(val_pts, val_pts[1:]):
        p0, p1 = to_xy(x0, y0), to_xy(x1, y1)
        draw_line(p0[0], p0[1], p1[0], p1[1], orange, 2)
    best_v = min(val_pts, key=lambda t: t[1]) if val_pts else None
    for x, y, _ep in val_pts:
        px, py = to_xy(x, y)
        draw_circle(px, py, 4, orange)
    if best_v is not None:
        bx, by = to_xy(best_v[0], best_v[1])
        draw_circle(bx, by, 6, (25, 155, 70))

    # Title, axis labels, legend
    draw_text(L, 14, title, (20, 20, 30), 2)
    draw_text(L + PW // 2 - 40, H - 25, "OPTIMIZER STEP", (40, 40, 50), 1)
    draw_text(10, T - 18, "LOSS", (40, 40, 50), 1)
    # Legend box top-right
    lx, ly = L + PW - 185, T + 12
    draw_line(lx, ly + 3, lx + 20, ly + 3, blue, 2)
    draw_text(lx + 26, ly, "TRAIN LOSS", (30, 30, 30), 1)
    draw_line(lx, ly + 17, lx + 20, ly + 17, orange, 2)
    draw_text(lx + 26, ly + 14, "VAL LOSS", (30, 30, 30), 1)
    if best_v is not None:
        draw_circle(lx + 10, ly + 31, 4, (25, 155, 70))
        draw_text(lx + 26, ly + 28, f"BEST EP{best_v[2]}={best_v[1]:.3f}", (20, 110, 50), 1)

    _write_png_rgb(Path(out_png), W, H, buf)
    return Path(out_png)


# ---------------------------------------------------------------------------
# Report builder (all numbers computed directly from files)
# ---------------------------------------------------------------------------

def _idle_stats_by_topic(journal_path: Path, max_cycles: Optional[int] = None) -> dict:
    records = read_jsonl(Path(journal_path))
    if max_cycles is not None:
        records = records[:max_cycles]
    per_topic: Dict[str, dict] = defaultdict(lambda: {"valid": 0, "nonexact": 0, "nlls": []})
    total_valid = 0
    total_nonexact = 0
    total_nlls: List[float] = []
    for rec in records:
        t = rec["topic"]
        for ev in rec.get("evaluations", []):
            if ev.get("drop") is not None:
                continue
            total_valid += 1
            per_topic[t]["valid"] += 1
            if not ev.get("exact_match"):
                total_nonexact += 1
                per_topic[t]["nonexact"] += 1
            if ev.get("nll") is not None:
                total_nlls.append(float(ev["nll"]))
                per_topic[t]["nlls"].append(float(ev["nll"]))
    out_topics = {}
    for t in sorted(per_topic):
        d = per_topic[t]
        v = d["valid"]
        out_topics[t] = {
            "valid": v,
            "nonexact": d["nonexact"],
            "surprise_rate": round(d["nonexact"] / v, 4) if v else 0.0,
            "mean_nll": round(sum(d["nlls"]) / len(d["nlls"]), 4) if d["nlls"] else 0.0,
        }
    return {
        "cycles": len(records),
        "valid": total_valid,
        "nonexact": total_nonexact,
        "surprise_rate": round(total_nonexact / total_valid, 4) if total_valid else 0.0,
        "mean_nll": round(sum(total_nlls) / len(total_nlls), 4) if total_nlls else 0.0,
        "per_topic": out_topics,
    }


def write_report(
    runs_dir: Path = DEFAULT_RUNS_DIR,
    docs_dir: Path = DEFAULT_DOCS_DIR,
    prefix: str = "phase_b_r1",
    idle_prefix: str = "phase_b_r1_idle",
    r4d_journal: Path = DEFAULT_RUNS_DIR / "phase_a_r4d_journal.jsonl",
    pytest_line: str = "",
    rollback_note: str = "",
) -> Tuple[Path, dict]:
    runs_dir = Path(runs_dir)
    docs_dir = Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((runs_dir / f"{prefix}_data_manifest.json").read_text(encoding="utf-8"))
    train_sum = json.loads((runs_dir / f"{prefix}_train_summary.json").read_text(encoding="utf-8"))
    before_probes = read_jsonl(runs_dir / f"{prefix}_before_probes.jsonl")
    after_probes = read_jsonl(runs_dir / f"{prefix}_after_probes.jsonl")
    before_ret = read_jsonl(runs_dir / f"{prefix}_before_retention.jsonl")
    after_ret = read_jsonl(runs_dir / f"{prefix}_after_retention.jsonl")
    before_sleep = read_jsonl(runs_dir / f"{prefix}_before_sleep.jsonl")
    after_sleep = read_jsonl(runs_dir / f"{prefix}_after_sleep.jsonl")
    before_gate = read_jsonl(runs_dir / f"{prefix}_before_gate.jsonl")
    after_gate = read_jsonl(runs_dir / f"{prefix}_after_gate.jsonl")

    # Attach split/source to sleep rows if missing
    train_keys = {normalized_code_key(r["code"]) for r in read_jsonl(runs_dir / f"{prefix}_sleep_train.jsonl")}
    for rows in (before_sleep, after_sleep):
        for r in rows:
            if "split" not in r:
                r["split"] = "train" if normalized_code_key(r["code"]) in train_keys else "val"

    b_sum = summarize_eval(before_probes, before_ret, before_sleep, before_gate)
    a_sum = summarize_eval(after_probes, after_ret, after_sleep, after_gate)

    sha_before = manifest.get("base_sha256_before") or {}
    sha_after = base_safetensors_sha256()
    sha_ok = bool(sha_before) and (sha_before == sha_after)

    # Plot training curve
    curve_png = docs_dir / f"{prefix}_train_curve.png"
    plot_training_curve(runs_dir / f"{prefix}_train_log.jsonl", curve_png)
    train_log = read_jsonl(runs_dir / f"{prefix}_train_log.jsonl")
    val_events = [r for r in train_log if r.get("event") == "val"]

    # Idle loop comparison
    idle_journal = runs_dir / f"{idle_prefix}_journal.jsonl"
    idle_post = _idle_stats_by_topic(idle_journal) if idle_journal.exists() else None
    idle_r4d_full = _idle_stats_by_topic(r4d_journal) if Path(r4d_journal).exists() else None
    idle_r4d_25 = _idle_stats_by_topic(r4d_journal, max_cycles=25) if Path(r4d_journal).exists() else None

    # Success criteria
    trained_delta_pp = round((a_sum["probes_trained"]["exact_rate"] - b_sum["probes_trained"]["exact_rate"]) * 100.0, 2)
    bisect_delta_pp = round((a_sum["probes_bisect"]["exact_rate"] - b_sum["probes_bisect"]["exact_rate"]) * 100.0, 2)
    ret_delta_pp = round((a_sum["retention"]["exact_rate"] - b_sum["retention"]["exact_rate"]) * 100.0, 2)
    c1_pass = trained_delta_pp >= 15.0
    c2_pass = abs(bisect_delta_pp) < 5.0
    c3_pass = ret_delta_pp >= -2.0
    c4_pass = sha_ok and ("passed" in pytest_line and "failed" not in pytest_line)

    # Flips on probes
    w2r = []
    r2w = []
    for b, a in zip(before_probes, after_probes):
        assert b["code"] == a["code"]
        if (not b["exact_match"]) and a["exact_match"]:
            w2r.append((b, a))
        elif b["exact_match"] and (not a["exact_match"]):
            r2w.append((b, a))

    # Pick 5 diverse wrong->right flips (spread across topics)
    picked_w2r = []
    seen_t = set()
    for pair in w2r:
        if pair[0]["topic"] not in seen_t:
            picked_w2r.append(pair)
            seen_t.add(pair[0]["topic"])
        if len(picked_w2r) >= 5:
            break
    for pair in w2r:
        if len(picked_w2r) >= 5:
            break
        if pair not in picked_w2r:
            picked_w2r.append(pair)

    def fmt_rate(d: dict) -> str:
        return f"{d['exact']}/{d['n']} ({100.0 * d['exact_rate']:.1f}%)"

    lines = [
        "# Phase B round 1 report (n341): First Sleep (LoRA on frozen Qwen3-1.7B)",
        "",
        "All numbers below are computed directly from the run JSONL/JSON files.",
        "",
        "## Success criteria",
        "",
        "| Criterion | Required | Measured | Verdict |",
        "|---|---|---|---|",
        f"| Trained-topic probe exact-match gain | >= +15.0 pp | {fmt_rate(b_sum['probes_trained'])} -> {fmt_rate(a_sum['probes_trained'])} ({trained_delta_pp:+.2f} pp) | {'PASS' if c1_pass else 'FAIL'} |",
        f"| Bisect control probe change (n={b_sum['probes_bisect']['n']}, small n caveat) | |delta| < 5.0 pp | {fmt_rate(b_sum['probes_bisect'])} -> {fmt_rate(a_sum['probes_bisect'])} ({bisect_delta_pp:+.2f} pp) | {'PASS' if c2_pass else 'FAIL'} |",
        f"| Held-out retention exact-match change | >= -2.0 pp | {fmt_rate(b_sum['retention'])} -> {fmt_rate(a_sum['retention'])} ({ret_delta_pp:+.2f} pp) | {'PASS' if c3_pass else 'FAIL'} |",
        f"| Base weights SHA-256 unchanged + pytest green | unchanged + green | SHA-256={'unchanged' if sha_ok else 'MISMATCH'}; `{pytest_line or 'not provided'}` | {'PASS' if c4_pass else 'FAIL'} |",
        "",
        f"Overall: **{sum([c1_pass, c2_pass, c3_pass, c4_pass])} / 4 criteria PASS**.",
    ]
    if rollback_note:
        lines += ["", f"Rollback note: {rollback_note}"]

    lines += [
        "",
        "## Sleep dataset summary",
        "",
        f"- Source buffer (`phase_a_r4d_buffer.jsonl`): {manifest['buffer_raw']} raw entries -> excluded {manifest['dropped'].get('suspect_misuse', 0)} `suspect_misuse`, {manifest['dropped'].get('bisect', 0)} `bisect` (control), {manifest['dropped'].get('echo_cap', 0)} echo-cap (>1/fn); kept **{manifest['new_kept']} new** entries (including {manifest['new_signature_kept']} `signature` entries and {manifest['new_echo_kept']} echo entries, <=1/fn).",
        f"- Retention pool (exact-matched snippets from r4d/r4c/r4b/r4 journals, 0 bisect, 0 overlap with buffer/probes): {manifest['retention_candidates_total']} unique -> split 50/50 into {manifest['retention_replay_half']} replay half and **{manifest['retention_heldout']} held-out** (evaluation only).",
        f"- Mixed into Sleep at target {manifest['replay_ratio_target']:.1f}:1 (actual {manifest['replay_ratio_actual']:.2f}:1): {manifest['new_kept']} new + {manifest['replay_used']} replay = **{manifest['sleep_total']} Sleep entries** -> {manifest['sleep_train']} train ({100.0*manifest['sleep_train']/manifest['sleep_total']:.1f}%) / {manifest['sleep_val']} val ({100.0*manifest['sleep_val']/manifest['sleep_total']:.1f}%).",
        "- Overlap assertions: 0 overlap between Sleep (train+val) and probes (n=79); 0 overlap between Sleep and held-out retention; 0 overlap between train and val; 0 bisect entries in Sleep/replay.",
        "",
        "## Training hyperparameters and wall time",
        "",
        f"- Base model: `{train_sum['model_id']}` (`{train_sum['dtype']}`, frozen, gradient checkpointing on)",
        f"- LoRA: rank `r={train_sum['lora_r']}`, `alpha={train_sum['lora_alpha']}`, `dropout={train_sum['lora_dropout']}`, target modules `{', '.join(train_sum['target_modules'])}` ({train_sum['n_trainable_params']:,} / {train_sum['n_total_params']:,} params = {train_sum['trainable_pct']}%)",
        f"- Optimizer: AdamW `lr={train_sum['lr']}`, `weight_decay={train_sum['weight_decay']}`, warmup {int(100*train_sum['warmup_ratio'])}%, cosine decay, micro_batch={train_sum['micro_batch']}, grad_accum={train_sum['grad_accum']} (effective batch={train_sum['effective_batch']}), seed={train_sum['seed']}",
        f"- Early stopping (patience={train_sum['patience']}): ran {train_sum['epochs_ran']}/{train_sum['epochs_max']} epochs ({train_sum['global_step']} steps), stopped_early={train_sum['stopped_early']}, **best epoch={train_sum['best_epoch']}** (val_loss={train_sum['best_val_loss']:.4f}), wall time={train_sum['wall_s']:.1f}s, peak VRAM={train_sum['peak_vram_mib']:.1f} MiB (<= 6144 MiB limit).",
        "",
        "## Probes before/after (per topic, control vs trained, echo vs exploration)",
        "",
        "Small-n caveat: `bisect` has only n=3 probes (each probe is 33.3 pp), `functools` n=2, `heapq` n=3.",
        "",
        "| Slice / Topic | n | Before exact | After exact | Delta (pp) | Before NLL | After NLL | Delta NLL |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label_s, key in (
        ("**Trained topics (all non-bisect)**", "probes_trained"),
        ("**Bisect (control, small n=3)**", "probes_bisect"),
        ("All probes", "probes_all"),
        ("Echo-derived (parent has chapter example)", "probes_echo_derived"),
        ("Exploration-derived (all non-echo)", "probes_exploration_derived"),
        ("Chapter echo-derived", "probes_chapter_echo"),
        ("Chapter exploration-derived", "probes_chapter_exploration"),
    ):
        bd, ad = b_sum[key], a_sum[key]
        dpp = (ad["exact_rate"] - bd["exact_rate"]) * 100.0
        dnll = ad["mean_nll"] - bd["mean_nll"]
        lines.append(
            f"| {label_s} | {bd['n']} | {fmt_rate(bd)} | {fmt_rate(ad)} | {dpp:+.1f} | {bd['mean_nll']:.3f} | {ad['mean_nll']:.3f} | {dnll:+.3f} |"
        )
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for topic in sorted(b_sum["probes_by_topic"]):
        bd, ad = b_sum["probes_by_topic"][topic], a_sum["probes_by_topic"][topic]
        dpp = (ad["exact_rate"] - bd["exact_rate"]) * 100.0
        dnll = ad["mean_nll"] - bd["mean_nll"]
        tag = " (control)" if topic == "bisect" else ""
        lines.append(
            f"| {topic}{tag} | {bd['n']} | {fmt_rate(bd)} | {fmt_rate(ad)} | {dpp:+.1f} | {bd['mean_nll']:.3f} | {ad['mean_nll']:.3f} | {dnll:+.3f} |"
        )

    lines += [
        "",
        "## Retention, Sleep sanity, and M5 round 3 gate (informative)",
        "",
        "| Benchmark | n | Before | After | Delta | Before NLL | After NLL |",
        "|---|---:|---:|---:|---:|---:|---:|",
        f"| Held-out retention | {b_sum['retention']['n']} | {fmt_rate(b_sum['retention'])} | {fmt_rate(a_sum['retention'])} | {ret_delta_pp:+.2f} pp | {b_sum['retention']['mean_nll']:.3f} | {a_sum['retention']['mean_nll']:.3f} |",
        f"| Sleep sanity (all) | {b_sum['sleep_all']['n']} | {fmt_rate(b_sum['sleep_all'])} | {fmt_rate(a_sum['sleep_all'])} | {(a_sum['sleep_all']['exact_rate']-b_sum['sleep_all']['exact_rate'])*100:+.1f} pp | {b_sum['sleep_all']['mean_nll']:.3f} | {a_sum['sleep_all']['mean_nll']:.3f} |",
        f"| Sleep sanity (train) | {b_sum['sleep_train']['n']} | {fmt_rate(b_sum['sleep_train'])} | {fmt_rate(a_sum['sleep_train'])} | {(a_sum['sleep_train']['exact_rate']-b_sum['sleep_train']['exact_rate'])*100:+.1f} pp | {b_sum['sleep_train']['mean_nll']:.3f} | {a_sum['sleep_train']['mean_nll']:.3f} |",
        f"| Sleep sanity (val) | {b_sum['sleep_val']['n']} | {fmt_rate(b_sum['sleep_val'])} | {fmt_rate(a_sum['sleep_val'])} | {(a_sum['sleep_val']['exact_rate']-b_sum['sleep_val']['exact_rate'])*100:+.1f} pp | {b_sum['sleep_val']['mean_nll']:.3f} | {a_sum['sleep_val']['mean_nll']:.3f} |",
        f"| M5 r3 gate (16 tasks closed-book, informative) | {b_sum['gate']['n']} | {b_sum['gate']['passed']}/{b_sum['gate']['n']} | {a_sum['gate']['passed']}/{a_sum['gate']['n']} | {a_sum['gate']['passed']-b_sum['gate']['passed']:+d} tasks | - | - |",
    ]
    if b_sum["gate"]["by_chapter"]:
        ch_str = ", ".join(
            f"{ch}: {b_sum['gate']['by_chapter'][ch]['passed']}/{b_sum['gate']['by_chapter'][ch]['n']} -> "
            f"{a_sum['gate']['by_chapter'][ch]['passed']}/{a_sum['gate']['by_chapter'][ch]['n']}"
            for ch in sorted(b_sum["gate"]["by_chapter"])
        )
        lines.append(f"\nGate per chapter (closed@1): {ch_str}.")

    # Retention breakdown + drops + Attempt 1 (3:1) vs Attempt 2 (2:1) rollback summary
    ret_drops = [(b, a) for b, a in zip(before_ret, after_ret) if b["exact_match"] and not a["exact_match"]]
    ret_out_b = [x for x in before_ret if x["actual"].startswith("OUT:")]
    ret_out_a = [x for x in after_ret if x["actual"].startswith("OUT:")]
    ret_err_b = [x for x in before_ret if x["actual"].startswith("ERR:")]
    ret_err_a = [x for x in after_ret if x["actual"].startswith("ERR:")]
    ret_std_a = [x for x in after_ret if x["topic"] not in _CHAPTER_TOPICS]
    ret_chp_a = [x for x in after_ret if x["topic"] in _CHAPTER_TOPICS]
    lines += [
        "",
        "### Retention & bisect control diagnostics",
        "",
        f"- Held-out retention by kind: `OUT:` {sum(x['exact_match'] for x in ret_out_b)}/{len(ret_out_b)} -> {sum(x['exact_match'] for x in ret_out_a)}/{len(ret_out_a)} ({100.0*sum(x['exact_match'] for x in ret_out_a)/max(1,len(ret_out_a)):.1f}%); `ERR:` {sum(x['exact_match'] for x in ret_err_b)}/{len(ret_err_b)} -> {sum(x['exact_match'] for x in ret_err_a)}/{len(ret_err_a)} ({100.0*sum(x['exact_match'] for x in ret_err_a)/max(1,len(ret_err_a)):.1f}%).",
        f"- Held-out retention by domain: stdlib {sum(x['exact_match'] for x in ret_std_a)}/{len(ret_std_a)} ({100.0*sum(x['exact_match'] for x in ret_std_a)/max(1,len(ret_std_a)):.1f}%); chapters {sum(x['exact_match'] for x in ret_chp_a)}/{len(ret_chp_a)} ({100.0*sum(x['exact_match'] for x in ret_chp_a)/max(1,len(ret_chp_a)):.1f}%).",
    ]
    if ret_drops:
        lines.append(f"- Remaining retention drops ({len(ret_drops)}/{len(before_ret)}):")
        for b, a in ret_drops:
            one_line = b["code"].replace("\n", "; ")
            lines.append(f"  - `{b['topic']}`: actual `{b['actual']}`, after `{a['predicted']}` — `{one_line}`")
    bisect_pairs = [(b, a) for b, a in zip(before_probes, after_probes) if b["topic"] == "bisect"]
    if bisect_pairs:
        lines.append(f"- Bisect control detail (n={len(bisect_pairs)}; base model predicted `ERR: ValueError` on all 3, so the 0/3 -> {sum(a['exact_match'] for _, a in bisect_pairs)}/3 shift is positive calibration away from false-ERR spam rather than forgetting):")
        for b, a in bisect_pairs:
            one_line = b["code"].replace("\n", "; ")
            lines.append(f"  - actual `{b['actual']}`, before `{b['predicted']}` (NLL {b['nll']:.3f}), after `{a['predicted']}` (NLL {a['nll']:.3f}) — `{one_line}`")

    att1_sum_p = runs_dir / f"{prefix}_attempt1_after_summary.json"
    att1_tr_p = runs_dir / f"{prefix}_attempt1_train_summary.json"
    if att1_sum_p.exists() and att1_tr_p.exists():
        att1_a = json.loads(att1_sum_p.read_text(encoding="utf-8"))
        att1_t = json.loads(att1_tr_p.read_text(encoding="utf-8"))
        lines += [
            "",
            "### Rollback comparison: Attempt 1 (3:1 replay) vs Attempt 2 (2:1 replay)",
            "",
            "| Run | Replay mix | Best ep / val_loss | Wall time | Trained probes (n=76) | Bisect (n=3) | Held-out retention (n=70) | Sleep sanity |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            f"| Attempt 1 | 3:1 (178 new + 59 replay) | ep{att1_t['best_epoch']} / {att1_t['best_val_loss']:.4f} | {att1_t['wall_s']:.1f}s | {fmt_rate(att1_a['probes_trained'])} | {fmt_rate(att1_a['probes_bisect'])} | {fmt_rate(att1_a['retention'])} | {fmt_rate(att1_a['sleep_all'])} |",
            f"| Attempt 2 (reported) | 2:1 (178 new + 89 replay) | ep{train_sum['best_epoch']} / {train_sum['best_val_loss']:.4f} | {train_sum['wall_s']:.1f}s | {fmt_rate(a_sum['probes_trained'])} | {fmt_rate(a_sum['probes_bisect'])} | {fmt_rate(a_sum['retention'])} | {fmt_rate(a_sum['sleep_all'])} |",
        ]

    lines += [
        "",
        f"## Probe flips: wrong -> right ({len(w2r)} total; showing {len(picked_w2r)})",
        "",
    ]
    for i, (b, a) in enumerate(picked_w2r, 1):
        lines += [
            f"### {i}. `{b['topic']}` ({b.get('function') or 'n/a'}, echo_derived={b.get('echo_derived')})",
            "```python",
            b["code"],
            "```",
            f"- Actual: `{b['actual']}`",
            f"- Before: `{b['predicted']}` (NLL {b['nll']:.3f})",
            f"- After: `{a['predicted']}` (NLL {a['nll']:.3f})",
            "",
        ]

    lines += [
        f"## Probe flips: right -> wrong ({len(r2w)} total)",
        "",
    ]
    if not r2w:
        lines.append("None (0 probes flipped from right to wrong).")
    else:
        for i, (b, a) in enumerate(r2w, 1):
            lines += [
                f"### {i}. `{b['topic']}` ({b.get('function') or 'n/a'}, echo_derived={b.get('echo_derived')})",
                "```python",
                b["code"],
                "```",
                f"- Actual: `{b['actual']}`",
                f"- Before: `{b['predicted']}` (NLL {b['nll']:.3f})",
                f"- After: `{a['predicted']}` (NLL {a['nll']:.3f})",
                "",
            ]

    if idle_post and idle_r4d_full:
        lines += [
            "",
            "## Post-Sleep 25-cycle idle loop vs round 4d",
            "",
            f"- Round 4d (100 cycles): valid={idle_r4d_full['valid']}, surprise={idle_r4d_full['nonexact']}/{idle_r4d_full['valid']} ({100*idle_r4d_full['surprise_rate']:.1f}%), mean NLL={idle_r4d_full['mean_nll']:.3f}",
            f"- Round 4d (first 25 cycles): valid={idle_r4d_25['valid']}, surprise={idle_r4d_25['nonexact']}/{idle_r4d_25['valid']} ({100*idle_r4d_25['surprise_rate']:.1f}%), mean NLL={idle_r4d_25['mean_nll']:.3f}",
            f"- Post-Sleep (`{idle_prefix}`, {idle_post['cycles']} cycles): valid={idle_post['valid']}, surprise={idle_post['nonexact']}/{idle_post['valid']} ({100*idle_post['surprise_rate']:.1f}%), mean NLL={idle_post['mean_nll']:.3f}",
            "",
            "| Topic | r4d 100c surprise (n) | r4d 100c NLL | Post-Sleep 25c surprise (n) | Post-Sleep 25c NLL |",
            "|---|---:|---:|---:|---:|",
        ]
        all_t = sorted(set(idle_r4d_full["per_topic"]) | set(idle_post["per_topic"]))
        for t in all_t:
            r4t = idle_r4d_full["per_topic"].get(t)
            pst = idle_post["per_topic"].get(t)
            r4_s = f"{100*r4t['surprise_rate']:.1f}% ({r4t['nonexact']}/{r4t['valid']})" if r4t else "-"
            r4_n = f"{r4t['mean_nll']:.3f}" if r4t else "-"
            ps_s = f"{100*pst['surprise_rate']:.1f}% ({pst['nonexact']}/{pst['valid']})" if pst else "-"
            ps_n = f"{pst['mean_nll']:.3f}" if pst else "-"
            lines.append(f"| {t} | {r4_s} | {r4_n} | {ps_s} | {ps_n} |")

    lines += [
        "",
        "## Training curve",
        "",
        f"Plot: `docs/{curve_png.name}` (per-step JSONL: `runs/{prefix}_train_log.jsonl`).",
        "",
        f"![Phase B r1 training curve]({curve_png.name})",
        "",
        "| Epoch | Step | Train loss (mean) | Val loss | Best val |",
        "|---:|---:|---:|---:|---:|",
    ]
    for ev in val_events:
        tl = f"{ev['train_loss_mean']:.4f}" if "train_loss_mean" in ev else "-"
        mark = " *" if ev["epoch"] == train_sum["best_epoch"] else ""
        lines.append(f"| {ev['epoch']}{mark} | {ev['step']} | {tl} | {ev['val_loss']:.4f} | {ev['best_val_loss']:.4f} |")

    lines += [
        "",
        "## Base model SHA-256 verification",
        "",
        f"Match: **{'YES (bit-identical)' if sha_ok else 'NO'}**",
        "",
        "| Shard | Before training | After everything | Match |",
        "|---|---|---|---|",
    ]
    for name in sorted(set(sha_before) | set(sha_after)):
        b_h = sha_before.get(name, "-")
        a_h = sha_after.get(name, "-")
        lines.append(f"| `{name}` | `{b_h}` | `{a_h}` | {'OK' if b_h == a_h else 'FAIL'} |")

    report_path = docs_dir / f"{prefix}_report.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    verdict = {
        "c1_pass": c1_pass, "c2_pass": c2_pass, "c3_pass": c3_pass, "c4_pass": c4_pass,
        "trained_delta_pp": trained_delta_pp, "bisect_delta_pp": bisect_delta_pp,
        "ret_delta_pp": ret_delta_pp, "sha_ok": sha_ok,
        "w2r": len(w2r), "r2w": len(r2w),
        "before_summary": b_sum, "after_summary": a_sum,
        "report_path": str(report_path), "curve_png": str(curve_png),
    }
    return report_path, verdict


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description="Phase B round 1 Sleep builder, trainer, evaluator, reporter")
    sub = p.add_subparsers(dest="cmd", required=True)

    pb = sub.add_parser("build-data")
    pb.add_argument("--buffer", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_buffer.jsonl"))
    pb.add_argument("--probes", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_probes.jsonl"))
    pb.add_argument("--journals", nargs="*", default=[str(DEFAULT_RUNS_DIR / j) for j in DEFAULT_JOURNALS])
    pb.add_argument("--examples", default=str(DEFAULT_EXAMPLES_PATH))
    pb.add_argument("--out-dir", default=str(DEFAULT_RUNS_DIR))
    pb.add_argument("--prefix", default="phase_b_r1")
    pb.add_argument("--replay-ratio", type=float, default=3.0)
    pb.add_argument("--val-frac", type=float, default=0.10)
    pb.add_argument("--seed", type=int, default=42)

    pt = sub.add_parser("train")
    pt.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    pt.add_argument("--prefix", default="phase_b_r1")
    pt.add_argument("--model", default=DEFAULT_MODEL)
    pt.add_argument("--adapter-dir", default=str(DEFAULT_ADAPTER_DIR))
    pt.add_argument("--device", default="cuda")
    pt.add_argument("--epochs", type=int, default=12)
    pt.add_argument("--micro-batch", type=int, default=2)
    pt.add_argument("--grad-accum", type=int, default=4)
    pt.add_argument("--lr", type=float, default=1.5e-4)
    pt.add_argument("--weight-decay", type=float, default=0.01)
    pt.add_argument("--warmup-ratio", type=float, default=0.10)
    pt.add_argument("--lora-r", type=int, default=16)
    pt.add_argument("--lora-alpha", type=int, default=32)
    pt.add_argument("--lora-dropout", type=float, default=0.05)
    pt.add_argument("--patience", type=int, default=3)
    pt.add_argument("--seed", type=int, default=42)
    pt.add_argument("--resume", action="store_true")

    pe = sub.add_parser("eval")
    pe.add_argument("--stage", required=True, choices=("before", "after"))
    pe.add_argument("--model", default=DEFAULT_MODEL)
    pe.add_argument("--adapter", default="none")
    pe.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    pe.add_argument("--prefix", default="phase_b_r1")
    pe.add_argument("--probes", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_probes.jsonl"))
    pe.add_argument("--examples", default=str(DEFAULT_EXAMPLES_PATH))
    pe.add_argument("--device", default="cuda")
    pe.add_argument("--batch-size", type=int, default=8)
    pe.add_argument("--seed", type=int, default=0)
    pe.add_argument("--resume", action="store_true")
    pe.add_argument("--skip-gate", action="store_true")

    pr = sub.add_parser("report")
    pr.add_argument("--runs-dir", default=str(DEFAULT_RUNS_DIR))
    pr.add_argument("--docs-dir", default=str(DEFAULT_DOCS_DIR))
    pr.add_argument("--prefix", default="phase_b_r1")
    pr.add_argument("--idle-prefix", default="phase_b_r1_idle")
    pr.add_argument("--r4d-journal", default=str(DEFAULT_RUNS_DIR / "phase_a_r4d_journal.jsonl"))
    pr.add_argument("--pytest-line", default="")
    pr.add_argument("--rollback-note", default="")

    args = p.parse_args(argv)
    if args.cmd == "build-data":
        m = build_sleep_data(
            buffer_path=Path(args.buffer),
            probes_path=Path(args.probes),
            journal_paths=[Path(x) for x in args.journals],
            examples_path=Path(args.examples),
            out_dir=Path(args.out_dir),
            prefix=args.prefix,
            replay_ratio=args.replay_ratio,
            val_frac=args.val_frac,
            seed=args.seed,
        )
        print(json.dumps(m, indent=2, sort_keys=True))
    elif args.cmd == "train":
        runs_dir = Path(args.runs_dir)
        train_rows = read_jsonl(runs_dir / f"{args.prefix}_sleep_train.jsonl")
        val_rows = read_jsonl(runs_dir / f"{args.prefix}_sleep_val.jsonl")
        s = train_sleep(
            train_rows=train_rows,
            val_rows=val_rows,
            model_id=args.model,
            adapter_dir=Path(args.adapter_dir),
            log_jsonl=runs_dir / f"{args.prefix}_train_log.jsonl",
            summary_json=runs_dir / f"{args.prefix}_train_summary.json",
            device=args.device,
            epochs=args.epochs,
            micro_batch=args.micro_batch,
            grad_accum=args.grad_accum,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            patience=args.patience,
            seed=args.seed,
            resume=args.resume,
        )
        print("TRAIN_SUMMARY " + json.dumps(s, sort_keys=True))
    elif args.cmd == "eval":
        run_eval(
            stage=args.stage,
            model_id=args.model,
            adapter_path=None if args.adapter == "none" else args.adapter,
            runs_dir=Path(args.runs_dir),
            prefix=args.prefix,
            probes_path=Path(args.probes),
            examples_path=Path(args.examples),
            device=args.device,
            batch_size=args.batch_size,
            seed=args.seed,
            resume=args.resume,
            skip_gate=args.skip_gate,
        )
    elif args.cmd == "report":
        rp, v = write_report(
            runs_dir=Path(args.runs_dir),
            docs_dir=Path(args.docs_dir),
            prefix=args.prefix,
            idle_prefix=args.idle_prefix,
            r4d_journal=Path(args.r4d_journal),
            pytest_line=args.pytest_line,
            rollback_note=args.rollback_note,
        )
        print("REPORT " + str(rp) + " " + json.dumps({
            k: v[k] for k in ("c1_pass", "c2_pass", "c3_pass", "c4_pass",
                              "trained_delta_pp", "bisect_delta_pp", "ret_delta_pp", "sha_ok", "w2r", "r2w")
        }))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
