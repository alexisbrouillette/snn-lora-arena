#!/usr/bin/env python3
"""Arena v2 PART A: C3 plain LoRA visible-code experiment.

Write + CPU dry-run only from this agent: no GPU run is launched here.

Protocol (frozen in ``b2fix_arena_lora_config.json``)
    Practice  fresh sandbox-verified forward instances of the 15 LEARN
              families, disjoint at key level from the frozen ladder,
              calibration (Step 2 v1.0 + v1.1), arena r1/r2 episodes, eval
              and validation.  Target 200/family; tiny-space families use the
              max feasible fresh distinct instances (shortfalls recorded).
    C3        one plain LoRA adapter trained on ALL LEARN practice rows with
              the frozen prompt and answer-only CE over the answer tokens.
              Recipe frozen in the config (r16, alpha32, dropout 0.05,
              lr 1.5e-4, 6 fixed epochs, batch 8, seed 42).
    Controls  C0 base model; shuffled-label adapter (same data/recipe/seed,
              labels permuted across instances); frequency prior
              (calib.frozen_priors + calib.baseline_correct).
    Wiring    mandatory GPU tests before eval: (a) adapter ON vs OFF changes
              logits on a probe, (b) gradients flow during training,
              (c) base safetensors SHA unchanged after every GPU stage.
    Eval      the frozen 304 eval instances (240 LEARN + 64 HOLD), graded by
              calib.grade_forward.
    Gate      C3 gain >= +10pp over max(C0, prior, shuffled), family-clustered
              95% bootstrap CI lower > 0, positive in a majority of LEARN
              families, HOLD no degradation (CI upper of C3-C0 >= 0).

CLI
    python3 b2fix_arena_lora.py --dry-run          # synthetic CPU tests, no writes
    python3 b2fix_arena_lora.py --check-instances  # CPU feasibility/no-leakage
    <venv_gpu>/python b2fix_arena_lora.py --device cuda [--resume]
"""
from __future__ import annotations

import shutil
import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import re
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

CONFIG_NAME = "b2fix_arena_lora_config.json"
CONFIG_PATH = ROOT / CONFIG_NAME
ROWS_NAME = "b2fix_arena_lora_rows.jsonl"
SUMMARY_NAME = "b2fix_arena_lora_summary.json"
CKPT_NAME = "b2fix_arena_lora_ckpt.json"
DOCS_NAME = "b2fix_arena_partA.md"

LADDER_ROWS = RUNS / "b2fix_arena_ladder.jsonl"
LADDER_HASHES = RUNS / "b2fix_arena_hashes.json"

EXPECTED_FAMILIES_LEARN = [
    "add_const", "mul_const", "sub_const", "shift_double", "clamp_hi",
    "max_const", "abs_delta", "clamp_floor", "parity_shift", "pos_mod",
    "count_mult", "sum_range_offset", "count_gt", "count_nondiv",
    "even_accum",
]
EXPECTED_FAMILIES_HOLD = ["branch_mod", "enumerate_pos", "list_drop",
                          "mod_const"]
EXPECTED_RECIPE = {
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "lr": 0.00015,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "micro_batch": 2,
    "grad_accum": 4,
    "clip_grad_norm": 1.0,
    "epochs": 6,
    "max_length": 512,
    "seed": 42,
    "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj",
                       "gate_proj", "up_proj", "down_proj"],
}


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
            fh.write(json.dumps(rec) + "\n")
        fh.flush()


def validate_config(cfg) -> list:
    errors = []
    if cfg.get("task") != "b2fix_arena_partA_lora":
        errors.append("task mismatch")
    if cfg.get("status") != "frozen":
        errors.append("config not frozen")
    if cfg.get("part") != "A" or cfg.get("contestant") != "C3":
        errors.append("part/contestant mismatch")
    if cfg.get("direction") != "forward":
        errors.append("direction must be forward")
    if not cfg.get("model"):
        errors.append("missing model")
    learn = cfg.get("arena_source", {}).get("families_learn")
    hold = cfg.get("arena_source", {}).get("families_hold")
    if learn != EXPECTED_FAMILIES_LEARN:
        errors.append("learn families mismatch")
    if hold != EXPECTED_FAMILIES_HOLD:
        errors.append("hold families mismatch")
    if set(learn or []) & set(hold or []):
        errors.append("learn/hold overlap")
    prompt = cfg.get("prompt", {})
    if prompt.get("template_sha256") != sha256_bytes(
            calib.FORWARD_TEMPLATE.encode()):
        errors.append("prompt template hash mismatch")
    practice = cfg.get("practice", {})
    counts = practice.get("counts_frozen", {})
    if set(counts) != set(EXPECTED_FAMILIES_LEARN):
        errors.append("practice counts families mismatch")
    if practice.get("target_per_family") != 200:
        errors.append("practice target must be 200")
    if sum(counts.values()) != practice.get("total_rows"):
        errors.append("practice total_rows mismatch")
    if any(v <= 0 or v > 200 for v in counts.values()):
        errors.append("practice counts out of range")
    recipe = cfg.get("training", {}).get("recipe", {})
    for key, val in EXPECTED_RECIPE.items():
        if recipe.get(key) != val:
            errors.append(f"recipe {key} mismatch")
    for key in ("bias", "task_type", "epoch_policy", "optimizer", "scheduler"):
        if not recipe.get(key):
            errors.append(f"recipe missing {key}")
    gate = cfg.get("gate", {})
    if gate.get("min_gain") != 0.1:
        errors.append("gate min_gain must be 0.1")
    for key in ("bootstrap_n", "bootstrap_seed"):
        if not isinstance(gate.get(key), int):
            errors.append(f"gate missing {key}")
    if cfg.get("eval", {}).get("contestants") != ["C0", "prior", "shuffled",
                                                  "C3"]:
        errors.append("eval contestants mismatch")
    outputs = cfg.get("outputs", {})
    expected = {"rows": f"runs/{ROWS_NAME}",
                "summary": f"runs/{SUMMARY_NAME}",
                "checkpoint": f"runs/{CKPT_NAME}",
                "docs": f"docs/{DOCS_NAME}"}
    if outputs != expected:
        errors.append("outputs mismatch")
    return errors


def load_config(path=CONFIG_PATH) -> dict:
    path = Path(path)
    cfg = read_json(path)
    if not cfg:
        raise SystemExit(f"missing config: {path}")
    cfg = copy.deepcopy(cfg)
    cfg["_sha256"] = sha256_file(path)
    cfg["_path"] = str(path)
    return cfg


def verify_frozen_hashes(cfg) -> list:
    problems = []
    if cfg.get("_sha256") and cfg["_sha256"] != sha256_file(
            Path(cfg["_path"])):
        problems.append("config changed")
    errors = validate_config({k: v for k, v in cfg.items()
                              if not k.startswith("_")})
    problems.extend(errors)
    ladder_cfg = cfg["ladder"]
    if not LADDER_ROWS.exists():
        problems.append("missing frozen ladder rows")
    else:
        got = sha256_file(LADDER_ROWS)
        if got != ladder_cfg["rows_sha256"]:
            problems.append("ladder rows sha mismatch")
        expected_hashes = read_json(LADDER_HASHES).get(LADDER_ROWS.name)
        if expected_hashes and got != expected_hashes:
            problems.append("ladder hashes json mismatch")
    arena_src = cfg["arena_source"]
    r2_path = ROOT / arena_src["config"]
    if not r2_path.exists() or sha256_file(r2_path) != arena_src[
            "config_sha256"]:
        problems.append("arena r2 config sha mismatch")
    eval_r2 = ROOT / arena_src["eval_rows"]
    if not eval_r2.exists() or sha256_file(eval_r2) != arena_src[
            "eval_rows_sha256"]:
        problems.append("arena r2 eval rows sha mismatch")
    return problems


def load_arena_instances(cfg, frozen_rows) -> dict:
    arena_src = cfg["arena_source"]
    r2_path = ROOT / arena_src["config"]
    arena_cfg = read_json(r2_path)
    calib_paths = tuple(ROOT / p for p in arena_src["calib_sources"])
    calib_keys = arena_eval.load_calib_keys(calib_paths)
    instances = arena_eval.build_instances(arena_cfg, frozen_rows, calib_keys)
    eval_rows = instances["eval"]["rows"]
    eval_ids = {r["id"] for r in eval_rows}
    r1_ids = {r["id"] for r in read_jsonl(ROOT / arena_src["eval_rows_r1"])}
    r2_ids = {r["id"] for r in read_jsonl(ROOT / arena_src["eval_rows"])}
    used = {ladder._row_key(r) for r in frozen_rows} | set(calib_keys)
    for name in ("episodes", "eval", "validation"):
        used |= {ladder._row_key(r) for r in instances[name]["rows"]}
    return {
        "instances": instances,
        "eval_rows": eval_rows,
        "calib_keys": calib_keys,
        "used": used,
        "eval_ids": eval_ids,
        "eval_ids_match_r1": eval_ids == r1_ids,
        "eval_ids_match_r2": eval_ids == r2_ids,
        "n_r1_unique_ids": len(r1_ids),
        "n_r2_unique_ids": len(r2_ids),
    }


def generate_practice_rows(cfg, used) -> tuple:
    practice = cfg["practice"]
    target = practice["target_per_family"]
    seed = practice["seed"]
    max_rounds = practice["max_rounds"]
    families = cfg["arena_source"]["families_learn"]
    rng = random.Random(seed)
    seq = defaultdict(int)
    counts = Counter()
    rows = []
    for _round in range(1, max_rounds + 1):
        if all(counts[name] >= target for name in families):
            break
        for name in families:
            if counts[name] >= target:
                continue
            fam = ladder.FAMILY_BY_NAME[name]
            for param in sorted(fam["params"]):
                if counts[name] >= target:
                    break
                row = ladder._make_forward(fam, param, "practice",
                                           "arena_practice", rng, used,
                                           seq[name])
                if row is None:
                    continue
                seq[name] += 1
                rows.append(row)
                counts[name] += 1
    return rows, {name: counts[name] for name in families}


def sandbox_verify_practice(rows, workers=None) -> dict:
    fam_by_name = ladder.FAMILY_BY_NAME

    def check(row):
        fam = fam_by_name[row["family"]]
        res = ladder.run_program(
            ladder.forward_program(fam, row["param"], row["input"]))
        if not res.get("ok"):
            return row["id"], False, res.get("reason", "error")
        try:
            canon = ladder.canon(res["value"])
        except Exception as exc:
            return row["id"], False, f"canon:{type(exc).__name__}"
        if canon != row["canonical_output"]:
            return row["id"], False, f"mismatch:{canon!r}!={row['canonical_output']!r}"
        return row["id"], True, ""

    if workers is None:
        workers = min(8, os.cpu_count() or 1)
    failures = []
    ok = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for row_id, passed, detail in pool.map(check, rows):
            if passed:
                ok += 1
            else:
                failures.append([row_id, detail])
    return {"n": len(rows), "ok": ok, "failures": failures[:20],
            "n_failures": len(failures)}


def build_practice_report(cfg, frozen_rows, arena_ctx, sandbox=True) -> dict:
    used = set(arena_ctx["used"])
    rows, counts = generate_practice_rows(cfg, used)
    rows_sha = sha256_bytes(ladder.rows_bytes(rows))
    keys = [ladder._row_key(r) for r in rows]
    key_set = set(keys)
    duplicates = len(keys) - len(key_set)
    frozen_keys = {ladder._row_key(r) for r in frozen_rows}
    calib_keys = set(arena_ctx["calib_keys"])
    instances = arena_ctx["instances"]
    ep_keys = {ladder._row_key(r) for r in instances["episodes"]["rows"]}
    ev_keys = {ladder._row_key(r) for r in instances["eval"]["rows"]}
    va_keys = {ladder._row_key(r) for r in instances["validation"]["rows"]}
    overlaps = {
        "ladder": len(key_set & frozen_keys),
        "calib": len(key_set & calib_keys),
        "episodes": len(key_set & ep_keys),
        "eval": len(key_set & ev_keys),
        "validation": len(key_set & va_keys),
    }
    families = cfg["arena_source"]["families_learn"]
    target = cfg["practice"]["target_per_family"]
    shortfall = {name: counts[name] for name in families
                 if counts[name] < target}
    source_keys = {Path(p).name: {
        arena_eval.calib_forward_key(r)
        for r in read_jsonl(Path(p)) if r.get("direction") == "forward"}
        for p in cfg["arena_source"]["calib_sources"]}
    calib_by_source = {src: len(key_set & ks)
                       for src, ks in source_keys.items()}
    cfg_practice = cfg["practice"]
    problems = []
    if counts != cfg_practice["counts_frozen"]:
        problems.append("practice counts differ from frozen counts")
    if len(rows) != cfg_practice["total_rows"]:
        problems.append("practice total differs from frozen total")
    if rows_sha != cfg_practice["rows_sha256"]:
        problems.append("practice rows sha differs from frozen sha")
    if duplicates:
        problems.append(f"practice duplicates={duplicates}")
    for name, n in overlaps.items():
        if n:
            problems.append(f"practice overlaps {name}={n}")
    for name, n in calib_by_source.items():
        if n:
            problems.append(f"practice overlaps calib source {name}={n}")
    if shortfall != {k: v["count"] for k, v in
                     cfg_practice.get("shortfall", {}).items()}:
        problems.append("practice shortfall differs from frozen shortfall")
    if set(shortfall) != {k for k in counts if counts[k] < target}:
        problems.append("practice shortfall set mismatch")
    bb = None
    if sandbox:
        bb = sandbox_verify_practice(rows)
        if bb["n_failures"]:
            problems.append(f"practice sandbox failures={bb['n_failures']}")
    return {
        "rows": rows,
        "counts": counts,
        "shortfall": shortfall,
        "total": len(rows),
        "rows_sha256": rows_sha,
        "duplicates": duplicates,
        "overlaps": overlaps,
        "calib_overlap_by_source": calib_by_source,
        "sandbox": bb,
        "problems": problems,
    }


def shuffle_targets(labels, seed: int) -> list:
    labels = list(labels)
    n = len(labels)
    if n <= 1:
        return labels
    rng = random.Random(seed)
    perm = list(range(n))
    for _ in range(1000):
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            break
    else:
        perm = [(i + 1) % n for i in range(n)]
    return [labels[perm[i]] for i in range(n)]


def answer_labels(ids, start_idx: int) -> list:
    start_idx = min(max(0, start_idx), len(ids))
    return [-100] * start_idx + list(ids[start_idx:])


def format_target(canonical_output) -> str:
    return f"OUT: {canonical_output}"


def encode_arena_example(tok, row, target_output, max_length: int = 512) -> dict:
    ctx = calib.render_prompt(tok, calib.forward_prompt(row))
    eos = getattr(tok, "eos_token", None) or ""
    target = format_target(target_output) + eos
    full_text = ctx + target
    start_idx = None
    try:
        enc = tok(full_text, add_special_tokens=False,
                  return_offsets_mapping=True)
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
    labels = answer_labels(ids, start_idx)
    return {
        "input_ids": ids,
        "attention_mask": [1] * len(ids),
        "labels": labels,
        "prompt_len": min(start_idx, len(ids)),
        "target_len": len(ids) - min(start_idx, len(ids)),
    }


def ensure_model_device(model, device):
    import torch
    if str(device).startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("cuda requested but not available")
        dev = next(model.parameters()).device
        if dev.type != "cuda":
            raise SystemExit(f"model failed to move to cuda (device={dev})")


def adapter_off(model):
    if hasattr(model, "disable_adapter"):
        return model.disable_adapter()
    raise RuntimeError("peft model has no disable_adapter")


def train_plain_lora(rows, targets, cfg, adapter_dir: Path, device: str,
                     stage_key: str, step_fn, resume: bool) -> dict:
    import torch
    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rec = cfg["training"]["recipe"]
    model_id = cfg["model"]
    seed = int(rec["seed"])
    t0 = time.time()
    random.seed(seed)
    torch.manual_seed(seed)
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
    ensure_model_device(model, device)

    adapter_dir = Path(adapter_dir)
    ckpt_root = adapter_dir / "checkpoints"
    state_path = ckpt_root / "train_state.json"
    adapter_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    if resume and state_path.exists():
        st = read_json(state_path)
        if st.get("complete") and (adapter_dir / "adapter_config.json").exists():
            if use_cuda:
                torch.cuda.empty_cache()
            return st.get("summary", st)

    encoded = [encode_arena_example(tok, row, target, rec["max_length"])
               for row, target in zip(rows, targets)]
    if any(x["target_len"] <= 0 for x in encoded):
        raise SystemExit("empty answer target after tokenization/truncation")

    start_epoch = 1
    global_step = 0
    first_grad_norm = None
    n_nonzero_grad_steps = 0
    epoch_mean_losses = []
    target_modules = list(rec["target_modules"])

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
        step_fn(f"RESUMED {stage_key} from epoch {st['epoch']} "
                f"step {global_step}")
    else:
        if state_path.exists():
            state_path.unlink()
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
    steps_per_epoch = max(1, math.ceil(len(encoded) / (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(round(total_steps * float(rec["warmup_ratio"]))))
    optimizer = torch.optim.AdamW(trainable, lr=float(rec["lr"]),
                                  weight_decay=float(rec["weight_decay"]))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(
            max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    if resume and state_path.exists():
        st = read_json(state_path)
        opt_pt = Path(st["last_checkpoint"]) / "optimizer.pt"
        if opt_pt.exists():
            saved = torch.load(opt_pt, map_location="cpu", weights_only=True)
            optimizer.load_state_dict(saved["optimizer"])
            scheduler.load_state_dict(saved["scheduler"])

    pad_id = (tok.pad_token_id if tok.pad_token_id is not None
              else (tok.eos_token_id or 0))
    clip = float(rec["clip_grad_norm"])
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        order = list(range(len(encoded)))
        random.Random(seed + epoch * 17).shuffle(order)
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
                            f"loss={step_loss:.4f} grad_norm={grad_norm:.4f} "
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


def logits_probe(model_id, device, adapter_dir: Path, probe_row) -> dict:
    import torch
    from peft import PeftModel

    model, tok = load_model(model_id, device)
    ensure_model_device(model, device)
    model = PeftModel.from_pretrained(model, str(adapter_dir),
                                      is_trainable=False)
    model.eval()
    prompt = calib.render_prompt(tok, calib.forward_prompt(probe_row))
    inputs = tok(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits_on = model(**inputs).logits.float()
        with adapter_off(model):
            logits_off = model(**inputs).logits.float()
    diff = (logits_on - logits_off).abs()
    max_delta = float(diff.max().item())
    last_delta = float(diff[0, -1].max().item())
    changed = bool(max_delta > 0.0 and math.isfinite(max_delta))
    result = {
        "probe_id": probe_row["id"],
        "prompt_tokens": int(inputs["input_ids"].shape[1]),
        "max_abs_delta": max_delta,
        "last_token_max_abs_delta": last_delta,
        "changed": changed,
        "adapter_dir": str(adapter_dir),
    }
    del model, tok
    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
    return result


def run_wiring_tests(cfg, practice_rows, c3_dir, shuf_dir, device,
                     train_summaries, step_fn) -> dict:
    probe_row = practice_rows[0]
    results = {}
    for name, adir in (("C3", c3_dir), ("shuffled", shuf_dir)):
        step_fn(f"wiring {name} adapter ON vs OFF logits probe")
        results[f"{name}_adapter_changes_logits"] = logits_probe(
            cfg["model"], device, adir, probe_row)
    for name, key in (("C3", "C3"), ("shuffled", "shuffled")):
        summary = train_summaries.get(key, {})
        first = summary.get("first_grad_norm")
        nonzero = summary.get("n_nonzero_grad_steps")
        results[f"{name}_gradients_flow"] = {
            "first_grad_norm": first,
            "n_nonzero_grad_steps": nonzero,
            "ok": bool(first is not None and first > 0
                       and nonzero is not None and nonzero > 0),
        }
    results["base_safetensors_unchanged"] = None
    return {"ok": bool(results["C3_adapter_changes_logits"]["changed"]
                       and results["shuffled_adapter_changes_logits"]["changed"]
                       and results["C3_gradients_flow"]["ok"]
                       and results["shuffled_gradients_flow"]["ok"]),
            "results": results}


def family_splits(cfg, eval_rows) -> dict:
    learn = cfg["arena_source"]["families_learn"]
    hold = cfg["arena_source"]["families_hold"]
    by_family = defaultdict(list)
    for row in eval_rows:
        by_family[row["family"]].append(row)
    learn_set, hold_set = set(learn), set(hold)
    return {
        "by_family": {fam: by_family[fam] for fam in learn + hold
                      if fam in by_family},
        "families": learn + hold,
        "learn": learn,
        "hold": hold,
        "learn_rows": [r for r in eval_rows if r["family"] in learn_set],
        "hold_rows": [r for r in eval_rows if r["family"] in hold_set],
    }


def prior_records(rows, priors, unit, family, split) -> list:
    records = []
    for row in rows:
        hit = bool(calib.baseline_correct(row, priors))
        records.append({
            "unit": unit,
            "contestant": "prior",
            "id": row["id"],
            "level": row["level"],
            "family": family,
            "direction": row["direction"],
            "split": split,
            "pass": hit,
            "parsed": None,
            "failure": "pass" if hit else "wrong_value",
            "expected": row["canonical_output"],
            "canonical_output": row["canonical_output"],
            "answer_text": None,
        })
    return records


def generate_records(model, tok, device, cfg, rows, unit, contestant,
                     family, split) -> list:
    gen = cfg["eval"]["generation"]
    prompts = [calib.render_prompt(tok, calib.forward_prompt(row))
               for row in rows]
    texts = calib.generate_texts(model, tok, device, prompts,
                                 gen["max_new_tokens"], gen["batch_size"])
    if len(texts) != len(rows):
        raise SystemExit(f"generation count mismatch: {len(texts)} != {len(rows)}")
    records = []
    for row, text in zip(rows, texts):
        res = calib.grade_forward(row, text)
        records.append({
            "unit": unit,
            "contestant": contestant,
            "id": row["id"],
            "level": row["level"],
            "family": family,
            "direction": row["direction"],
            "split": split,
            "pass": bool(res["pass"]),
            "parsed": res.get("parsed"),
            "failure": res["failure"],
            "expected": row["canonical_output"],
            "canonical_output": row["canonical_output"],
            "answer_text": text,
        })
    return records


def build_units(cfg, families) -> list:
    units = []
    for contestant in cfg["eval"]["contestants"]:
        for family in families:
            units.append({"key": f"eval/{contestant}/{family}",
                          "contestant": contestant, "family": family})
    return units


def new_checkpoint(cfg, device) -> dict:
    return {
        "task": cfg["task"],
        "config_sha256": cfg["_sha256"],
        "device": device,
        "units": {},
    }


def checkpoint_compatible(ckpt, cfg) -> bool:
    return ckpt.get("config_sha256") == cfg["_sha256"] and \
        ckpt.get("task") == cfg["task"]


def load_existing_rows(rows_path, ckpt) -> dict:
    records = defaultdict(list)
    if not Path(rows_path).exists():
        return records
    for rec in read_jsonl(rows_path):
        unit = rec.get("unit")
        entry = ckpt.get("units", {}).get(unit)
        if entry and entry.get("complete"):
            records[unit].append(rec)
    return records


def family_table(cfg, rows_by_contestant, split_ctx) -> dict:
    table = {}
    for family in split_ctx["families"]:
        entry = {"split": "learn" if family in split_ctx["learn"] else "hold"}
        for contestant in ("C0", "prior", "shuffled", "C3"):
            sub = [r for r in rows_by_contestant.get(contestant, [])
                   if r["family"] == family]
            entry[contestant] = (sum(1 for r in sub if r["pass"]) / len(sub)
                                 if sub else None)
            entry["n"] = len(sub)
        controls = [entry[c] for c in ("C0", "prior", "shuffled")
                    if entry[c] is not None]
        best = max(controls) if controls else None
        entry["best_control"] = best
        entry["gain"] = (entry["C3"] - best
                         if entry["C3"] is not None and best is not None
                         else None)
        entry["positive"] = bool(entry["gain"] is not None
                                 and entry["gain"] > 0)
        table[family] = entry
    return table


def summarize(cfg, practice_report, arena_ctx, rows_by_contestant,
              rows_by_unit, ckpt, train_summaries, wiring, stage_shas,
              checks_ctx, device, runtime_s) -> dict:
    gate_cfg = cfg["gate"]
    eval_rows = arena_ctx["eval_rows"]
    split_ctx = family_splits(cfg, eval_rows)
    learn_rows = split_ctx["learn_rows"]
    hold_rows = split_ctx["hold_rows"]

    def subset(contestant, rows):
        ids = {r["id"] for r in rows}
        return [r for r in rows_by_contestant[contestant]
                if r["id"] in ids]

    c3_learn = subset("C3", learn_rows)
    c0_learn = subset("C0", learn_rows)
    prior_learn = subset("prior", learn_rows)
    shuf_learn = subset("shuffled", learn_rows)
    c3_hold = subset("C3", hold_rows)
    c0_hold = subset("C0", hold_rows)
    gate = arena_eval.gate_report(
        c3_learn, c0_learn, prior_learn, shuf_learn, c3_hold, c0_hold,
        n_boot=int(gate_cfg["bootstrap_n"]),
        boot_seed=int(gate_cfg["bootstrap_seed"]),
        min_gain=float(gate_cfg["min_gain"]))
    gate["min_gain"] = float(gate_cfg["min_gain"])
    gate["ci_method"] = gate_cfg.get("ci")
    gate["majority_rule"] = gate_cfg.get("majority")
    gate["hold_rule"] = gate_cfg.get("hold")
    table = family_table(cfg, rows_by_contestant, split_ctx)

    ladder_before = checks_ctx.get("ladder_hashes_before")
    ladder_after = checks_ctx.get("ladder_hashes_after")
    all_stage_unchanged = all(
        stage_shas[k] == stage_shas["before"] for k in stage_shas
        if k != "before")
    wiring_results = wiring.get("results", {})
    checks = {
        "config_valid": not checks_ctx.get("config_errors"),
        "config_hash_frozen": ckpt.get("config_sha256") == cfg["_sha256"],
        "prompt_template_frozen": cfg["prompt"]["template_sha256"] ==
        sha256_bytes(calib.FORWARD_TEMPLATE.encode()),
        "practice_counts_frozen_match": practice_report["counts"] ==
        cfg["practice"]["counts_frozen"],
        "practice_hash_matches": practice_report["rows_sha256"] ==
        cfg["practice"]["rows_sha256"],
        "practice_no_duplicates": practice_report["duplicates"] == 0,
        "practice_disjoint_ladder": practice_report["overlaps"]["ladder"] == 0,
        "practice_disjoint_calib": practice_report["overlaps"]["calib"] == 0,
        "practice_disjoint_eval": practice_report["overlaps"]["eval"] == 0,
        "practice_disjoint_episodes_validation": (
            practice_report["overlaps"]["episodes"] == 0
            and practice_report["overlaps"]["validation"] == 0),
        "practice_sandbox_verified": bool(
            practice_report["sandbox"]
            and practice_report["sandbox"]["n_failures"] == 0
            and practice_report["sandbox"]["ok"] == practice_report["total"]),
        "eval_ids_match_r1": arena_ctx["eval_ids_match_r1"],
        "eval_ids_match_r2": arena_ctx["eval_ids_match_r2"],
        "eval_instance_count_304": len(eval_rows) == 304,
        "eval_learn_240_hold_64": (len(learn_rows) == 240
                                   and len(hold_rows) == 64),
        "wiring_adapter_changes_logits": bool(
            wiring_results.get("C3_adapter_changes_logits", {}).get("changed")
            and wiring_results.get("shuffled_adapter_changes_logits", {}).get("changed")),
        "wiring_gradients_flow": bool(
            wiring_results.get("C3_gradients_flow", {}).get("ok")
            and wiring_results.get("shuffled_gradients_flow", {}).get("ok")),
        "base_safetensors_unchanged": bool(all_stage_unchanged),
        "ladder_hashes_unchanged": ladder_before == ladder_after,
        "all_units_complete": all(
            ckpt["units"].get(u["key"], {}).get("complete")
            for u in build_units(cfg, split_ctx["families"])),
        "all_eval_rows_present": (
            len(rows_by_contestant.get("C0", [])) == 304
            and len(rows_by_contestant.get("prior", [])) == 304
            and len(rows_by_contestant.get("shuffled", [])) == 304
            and len(rows_by_contestant.get("C3", [])) == 304),
    }
    status = "PASS" if all(checks.values()) else "FAIL"
    return {
        "task": cfg["task"],
        "arena_version": cfg["arena_version"],
        "part": cfg["part"],
        "contestant": cfg["contestant"],
        "model": cfg["model"],
        "device": device,
        "greedy": cfg["greedy"],
        "config": {"path": Path(cfg["_path"]).name,
                   "sha256": cfg["_sha256"]},
        "practice": {
            "seed": cfg["practice"]["seed"],
            "target_per_family": cfg["practice"]["target_per_family"],
            "total": practice_report["total"],
            "rows_sha256": practice_report["rows_sha256"],
            "counts": practice_report["counts"],
            "shortfall": practice_report["shortfall"],
            "shortfall_policy": cfg["practice"]["shortfall_policy"],
            "overlaps": practice_report["overlaps"],
            "calib_overlap_by_source":
                practice_report["calib_overlap_by_source"],
            "duplicates": practice_report["duplicates"],
            "sandbox": practice_report["sandbox"],
        },
        "training": {
            "recipe": cfg["training"]["recipe"],
            "recipe_source": cfg["training"]["recipe_source"],
            "c3_adapter_dir": cfg["training"]["c3_adapter_dir"],
            "shuffled_adapter_dir": cfg["training"]["shuffled_adapter_dir"],
            "shuffled_labels": cfg["training"]["shuffled_labels"],
            "C3": train_summaries.get("C3"),
            "shuffled": train_summaries.get("shuffled"),
        },
        "controls": cfg["controls"],
        "wiring_tests": wiring,
        "eval": {
            "instances": len(eval_rows),
            "learn_instances": len(learn_rows),
            "hold_instances": len(hold_rows),
            "generation": cfg["eval"]["generation"],
            "contestants": cfg["eval"]["contestants"],
        },
        "per_family": table,
        "results": {
            "overall": {
                c: (sum(1 for r in rows_by_contestant[c] if r["pass"]) /
                    len(rows_by_contestant[c]) if rows_by_contestant[c] else None)
                for c in cfg["eval"]["contestants"]
            },
            "learn": {
                c: (sum(1 for r in subset(c, learn_rows) if r["pass"]) /
                    max(1, len(subset(c, learn_rows))))
                for c in cfg["eval"]["contestants"]
            },
            "hold": {
                c: (sum(1 for r in subset(c, hold_rows) if r["pass"]) /
                    max(1, len(subset(c, hold_rows))))
                for c in cfg["eval"]["contestants"]
            },
        },
        "gate": gate,
        "gate_pass": bool(gate.get("pass")),
        "checks": checks,
        "safety": {
            "base_safetensors_sha256_by_stage": stage_shas,
            "base_safetensors_sha256_before": stage_shas["before"],
            "ladder_hashes_before": ladder_before,
            "ladder_hashes_after": ladder_after,
            "config_sha256": cfg["_sha256"],
        },
        "runtime_seconds": round(runtime_s, 1),
        "status": status,
    }


def _pct(value) -> str:
    return "n/a" if value is None else f"{100.0 * value:.1f}%"


def write_docs(cfg, summary) -> None:
    practice = summary["practice"]
    gate = summary["gate"]
    lines = [
        "# Arena v2 Part A: C3 plain LoRA (visible-code)",
        "",
        f"- Config: `{summary['config']['path']}` sha256 "
        f"`{summary['config']['sha256']}`",
        f"- Model: `{summary['model']}` on `{summary['device']}`",
        f"- Status: **{summary['status']}**",
        f"- Gate: **{'PASS' if summary['gate_pass'] else 'FAIL'}**",
        "",
        "## Protocol",
        "",
        "- Practice: fresh sandbox-verified forward instances of the 15 LEARN "
        "families, disjoint at key level from frozen ladder, calibration "
        "(v1.0 + v1.1), arena r1/r2 episodes/eval/validation.",
        f"- Practice seed {practice['seed']}, target "
        f"{practice['target_per_family']}/family, total {practice['total']}, "
        f"rows sha256 `{practice['rows_sha256']}`.",
        "- Training: one plain LoRA adapter on ALL LEARN practice rows; "
        "answer-only CE over answer tokens; frozen r16 alpha32 dropout0.05 "
        "recipe (lr 1.5e-4, 6 fixed epochs, batch 8, seed 42).",
        "- Controls: C0 base; shuffled-label adapter (same data/recipe/seed, "
        "labels permuted across instances); frequency prior from frozen "
        "ladder.",
        "- Eval: frozen 304 eval instances (240 LEARN + 64 HOLD), graded with "
        "`calib.grade_forward`.",
        "",
        "## Practice counts",
        "",
        "| family | count | shortfall |",
        "|---|---:|---|",
    ]
    for fam, count in practice["counts"].items():
        mark = "yes" if fam in practice["shortfall"] else "no"
        lines.append(f"| {fam} | {count} | {mark} |")
    lines += [
        "",
        f"Overlaps: {practice['overlaps']}; duplicates "
        f"{practice['duplicates']}; sandbox "
        f"{practice['sandbox']['ok'] if practice['sandbox'] else 'n/a'}/"
        f"{practice['total']} ok.",
        "",
        "## Wiring tests",
        "",
        f"- Wiring overall: **{'PASS' if summary['wiring_tests'].get('ok') else 'FAIL'}**",
    ]
    wr = summary["wiring_tests"].get("results", {})
    for key in ("C3_adapter_changes_logits", "shuffled_adapter_changes_logits"):
        item = wr.get(key, {})
        lines.append(f"- `{key}`: changed={item.get('changed')} "
                     f"max_abs_delta={item.get('max_abs_delta')} "
                     f"probe={item.get('probe_id')}")
    for key in ("C3_gradients_flow", "shuffled_gradients_flow"):
        item = wr.get(key, {})
        lines.append(f"- `{key}`: ok={item.get('ok')} "
                     f"first_grad_norm={item.get('first_grad_norm')} "
                     f"n_nonzero={item.get('n_nonzero_grad_steps')}")
    shas = summary["safety"]["base_safetensors_sha256_by_stage"]
    lines.append(f"- Base safetensors SHA unchanged across stages: "
                 f"{summary['checks']['base_safetensors_unchanged']}")
    for label, value in shas.items():
        lines.append(f"  - `{label}`: `{value}`")
    lines += [
        "",
        "## Per-family results",
        "",
        "| family | split | C0 | prior | shuffled | C3 | best control | gain | positive |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for fam, entry in summary["per_family"].items():
        gain = entry["gain"]
        gain_txt = "n/a" if gain is None else f"{100.0 * gain:+.1f}pp"
        lines.append(
            f"| {fam} | {entry['split']} | {_pct(entry['C0'])} | "
            f"{_pct(entry['prior'])} | {_pct(entry['shuffled'])} | "
            f"{_pct(entry['C3'])} | {_pct(entry['best_control'])} | "
            f"{gain_txt} | {entry['positive']} |")
    res = summary["results"]
    lines += [
        "",
        "## Overall accuracy",
        "",
        "| split | C0 | prior | shuffled | C3 |",
        "|---|---:|---:|---:|---:|",
    ]
    for split in ("overall", "learn", "hold"):
        lines.append(
            f"| {split} | {_pct(res[split]['C0'])} | "
            f"{_pct(res[split]['prior'])} | {_pct(res[split]['shuffled'])} | "
            f"{_pct(res[split]['C3'])} |")
    lines += [
        "",
        "## Gate",
        "",
        f"- C3 accuracy (LEARN): {_pct(gate['accuracy'])}",
        f"- Max control: {_pct(gate['max_control'])} "
        f"({gate['control_accuracy']})",
        "- Gain: " + ("n/a" if gate["gain"] is None
                      else f"{100.0 * gate['gain']:+.1f}pp")
        + f" (min {100.0 * gate['min_gain']:.0f}pp)",
        f"- Gain CI95: {gate['gain_ci95']}",
        f"- Families positive: {len(gate['families_positive'])}/"
        f"{gate['families_total']} -> majority={gate['majority_positive']}",
        f"- HOLD C3 {_pct(gate['hold_accuracy'])} vs C0 "
        f"{_pct(gate['hold_c0_accuracy'])}; diff CI95 "
        f"{gate['hold_diff_ci95']}; hold_ok={gate['hold_ok']}",
        f"- Gate pass: **{gate['pass']}**",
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


def _snapshot_outputs() -> dict:
    out = {}
    for folder, pattern in ((RUNS, "b2fix_arena_lora*"),
                            (DOCS, DOCS_NAME),
                            (ROOT, "b2fix_arena_lora_config.json"),
                            (ROOT / "adapters", "b2fix_arena_*")):
        if pattern == DOCS_NAME or pattern.endswith(".json"):
            paths = [folder / pattern]
        else:
            paths = sorted(folder.glob(pattern)) if folder.exists() else []
        for path in paths:
            if not path.exists():
                continue
            if path.is_dir():
                out[str(path)] = ("dir", sorted(p.name for p in path.iterdir()))
                continue
            stat = path.stat()
            out[str(path)] = (stat.st_mtime_ns, stat.st_size,
                              sha256_file(path))
    return out


def _synth_rows(family, n, rate, level="D0"):
    k = round(rate * n)
    return [{"id": f"{family}-{i}", "family": family, "level": level,
             "direction": "forward", "pass": i < k} for i in range(n)]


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
        assert not validate_config({k: v for k, v in cfg.items()
                                    if not k.startswith("_")})
        assert cfg["_sha256"] == sha256_file(Path(cfg["_path"]))
        assert cfg["status"] == "frozen"
        problems = verify_frozen_hashes(cfg)
        assert not problems, problems
        arena_cfg = read_json(ROOT / cfg["arena_source"]["config"])
        assert cfg["arena_source"]["families_learn"] == \
            arena_cfg["families"]["arena"]
        assert cfg["arena_source"]["families_hold"] == \
            arena_cfg["families"]["hold"]
        bad = copy.deepcopy({k: v for k, v in cfg.items()
                             if not k.startswith("_")})
        bad["status"] = "draft"
        assert validate_config(bad)

    @check("practice_generation_counts_hash_disjoint")
    def _():
        frozen = read_jsonl(LADDER_ROWS)
        arena_ctx = load_arena_instances(cfg, frozen)
        rep = build_practice_report(cfg, frozen, arena_ctx, sandbox=False)
        assert not rep["problems"], rep["problems"]
        assert rep["counts"] == cfg["practice"]["counts_frozen"]
        assert rep["total"] == cfg["practice"]["total_rows"]
        assert rep["rows_sha256"] == cfg["practice"]["rows_sha256"]
        assert rep["duplicates"] == 0
        assert all(v == 0 for v in rep["overlaps"].values())
        assert all(v == 0 for v in rep["calib_overlap_by_source"].values())
        assert set(rep["shortfall"]) == set(cfg["practice"]["shortfall"])
        again_rows, again_counts = generate_practice_rows(
            cfg, set(arena_ctx["used"]))
        assert again_counts == rep["counts"]
        assert [r["id"] for r in again_rows] == [r["id"] for r in rep["rows"]]
        sample = sandbox_verify_practice(rep["rows"][:3])
        assert sample["n_failures"] == 0, sample
        shared["practice_rows"] = rep["rows"]
        shared["practice_report"] = rep
        shared["arena_ctx"] = arena_ctx
        assert {r["family"] for r in rep["rows"]} == set(
            cfg["arena_source"]["families_learn"])

    @check("eval_instances_match_r1_r2_and_splits")
    def _():
        arena_ctx = shared["arena_ctx"]
        frozen = read_jsonl(LADDER_ROWS)
        assert arena_ctx["eval_ids_match_r1"]
        assert arena_ctx["eval_ids_match_r2"]
        eval_rows = arena_ctx["eval_rows"]
        assert len(eval_rows) == 304
        split_ctx = family_splits(cfg, eval_rows)
        assert len(split_ctx["learn_rows"]) == 240
        assert len(split_ctx["hold_rows"]) == 64
        assert len(split_ctx["by_family"]) == 19
        assert all(len(rows) == 16 for rows in split_ctx["by_family"].values())
        frozen_keys = {ladder._row_key(r) for r in frozen}
        ev_keys = {ladder._row_key(r) for r in eval_rows}
        assert not (frozen_keys & ev_keys)

    @check("shuffle_targets_derangement_deterministic")
    def _():
        labels = [f"label-{i}" for i in range(12)]
        a = shuffle_targets(labels, 42)
        b = shuffle_targets(labels, 42)
        assert a == b
        assert sorted(a) == sorted(labels)
        assert all(x != y for x, y in zip(a, labels))
        c = shuffle_targets(labels, 43)
        assert sorted(c) == sorted(labels)
        assert all(x != y for x, y in zip(c, labels))
        assert shuffle_targets(["only"], 42) == ["only"]
        two = shuffle_targets(["a", "b"], 42)
        assert sorted(two) == ["a", "b"] and two[0] != "a"

    @check("answer_only_labels_mask_context")
    def _():
        ids = [10, 11, 12, 13]
        labels = answer_labels(ids, 2)
        assert labels == [-100, -100, 12, 13]
        assert answer_labels(ids, 0) == ids
        assert answer_labels(ids, 99) == [-100] * 4
        assert answer_labels(ids, -5) == ids
        assert format_target("42") == "OUT: 42"
        assert format_target([1, 2]) == "OUT: [1, 2]"
        assert format_target("abc") == "OUT: abc"

    @check("gate_cases_pass_and_fail")
    def _():
        def make(learn_rates_c3, ctrl_rate=0.5, hold_c3=None, hold_c0=None,
                 n=20, n_fam=5):
            c3 = [r for i in range(n_fam)
                  for r in _synth_rows(f"F{i}", n, learn_rates_c3[i])]
            ctrl = [r for i in range(n_fam)
                    for r in _synth_rows(f"F{i}", n, ctrl_rate)]
            prior = [dict(r, id="p-" + r["id"]) for r in ctrl]
            shuf = [dict(r, id="s-" + r["id"]) for r in ctrl]
            hold_c3 = hold_c3 if hold_c3 is not None else [0.5, 0.5]
            hold_c0 = hold_c0 if hold_c0 is not None else [0.5, 0.5]
            h3 = [r for i in range(2)
                  for r in _synth_rows(f"H{i}", n, hold_c3[i])]
            h0 = [r for i in range(2)
                  for r in _synth_rows(f"H{i}", n, hold_c0[i])]
            return arena_eval.gate_report(c3, ctrl, prior, shuf, h3, h0,
                                          n_boot=200, boot_seed=7,
                                          min_gain=0.10)
        strong = make([0.9] * 5)
        assert strong["gain"] >= 0.1 and strong["pass"], strong
        assert strong["majority_positive"] and strong["hold_ok"]
        low = make([0.58] * 5)
        assert not low["gain_ge_min"] and not low["pass"], low
        minority = make([0.9, 0.9, 0.4, 0.4, 0.4])
        assert not minority["majority_positive"] and not minority["pass"]
        hold_bad = make([0.9] * 5, hold_c3=[0.0, 0.0], hold_c0=[1.0, 1.0])
        assert not hold_bad["hold_ok"] and not hold_bad["pass"], hold_bad

    @check("family_table_and_prior_controls")
    def _():
        frozen = shared.get("practice_rows")
        frozen_ladder = read_jsonl(LADDER_ROWS)
        priors = calib.frozen_priors(frozen_ladder)
        fam = "add_const"
        guess = priors["forward"][fam]
        row = {"family": fam, "direction": "forward",
               "canonical_output": guess}
        assert calib.baseline_correct(row, priors)
        row_bad = dict(row, canonical_output=guess + "_wrong")
        assert not calib.baseline_correct(row_bad, priors)
        eval_rows = shared["arena_ctx"]["eval_rows"]
        split_ctx = family_splits(cfg, eval_rows)
        rows_by = {c: [] for c in ("C0", "prior", "shuffled", "C3")}
        for i, r in enumerate(eval_rows):
            for c in rows_by:
                rows_by[c].append({
                    "id": r["id"], "family": r["family"],
                    "level": r["level"], "direction": "forward",
                    "pass": (c == "C3" and i % 3 == 0)
                    or (c == "C0" and i % 5 == 0)
                    or (c == "prior" and i % 7 == 0)
                    or (c == "shuffled" and i % 6 == 0),
                })
        table = family_table(cfg, rows_by, split_ctx)
        assert set(table) == set(split_ctx["families"])
        assert len(table) == 19
        for fam, entry in table.items():
            assert entry["n"] == 16
            assert entry["split"] in ("learn", "hold")
            assert entry["best_control"] == max(
                entry["C0"], entry["prior"], entry["shuffled"])
            assert entry["positive"] == (entry["C3"] > entry["best_control"])

    @check("checkpoint_units_and_resume_logic")
    def _():
        ckpt = new_checkpoint(cfg, "cpu")
        assert checkpoint_compatible(ckpt, cfg)
        assert not checkpoint_compatible(
            {**ckpt, "config_sha256": "0" * 64}, cfg)
        assert not checkpoint_compatible(
            {**ckpt, "task": "other"}, cfg)
        families = cfg["arena_source"]["families_learn"] + \
            cfg["arena_source"]["families_hold"]
        units = build_units(cfg, families)
        assert len(units) == 4 * 19
        keys = [u["key"] for u in units]
        assert len(set(keys)) == len(keys)
        assert all(u["key"].startswith("eval/") for u in units)
        unit = units[0]["key"]
        ckpt["units"][unit] = {"complete": True}
        ckpt["units"][units[1]["key"]] = {"complete": False}
        records = defaultdict(list)
        records[unit] = [{"unit": unit, "id": "x", "pass": True}]
        assert load_existing_rows(ROOT / "nonexistent_lora_rows.jsonl",
                                  ckpt) == {}
        assert records[unit][0]["unit"] == unit

    @check("practice_shortfall_documented")
    def _():
        short = cfg["practice"]["shortfall"]
        counts = cfg["practice"]["counts_frozen"]
        assert set(short) == {f for f, v in counts.items() if v < 200}
        for fam, entry in short.items():
            assert entry["count"] == counts[fam]
            assert entry["target"] == 200
            assert entry["reason"]
        assert counts["sum_range_offset"] == 2
        assert "66" in short["sum_range_offset"]["reason"]
        assert len(cfg["practice"]["shortfall_policy"]) > 0

    @check("outputs_and_recipe_frozen")
    def _():
        recipe = cfg["training"]["recipe"]
        for key, val in EXPECTED_RECIPE.items():
            assert recipe[key] == val, key
        assert recipe["bias"] == "none"
        assert recipe["task_type"] == "CAUSAL_LM"
        assert recipe["seed"] == 42
        assert cfg["gate"]["min_gain"] == 0.1
        assert cfg["gate"]["bootstrap_n"] == 2000
        assert cfg["wiring_tests"]["mandatory_before_eval"]
        assert cfg["training"]["c3_adapter_dir"] == "adapters/b2fix_arena_c3"
        assert cfg["training"]["shuffled_adapter_dir"] == \
            "adapters/b2fix_arena_shuffled"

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
    arena_ctx = load_arena_instances(cfg, frozen)
    rep = build_practice_report(cfg, frozen, arena_ctx, sandbox=True)
    print(f"CHECK-INSTANCES ladder_rows={len(frozen)} "
          f"calib_keys={len(arena_ctx['calib_keys'])} "
          f"reserved_keys={len(arena_ctx['used'])}", flush=True)
    for fam, count in rep["counts"].items():
        mark = " (shortfall)" if fam in rep["shortfall"] else ""
        print(f"CHECK-INSTANCES practice {fam}={count}{mark}", flush=True)
    print(f"CHECK-INSTANCES practice total={rep['total']} "
          f"sha256={rep['rows_sha256']} "
          f"matches_config_sha="
          f"{rep['rows_sha256'] == cfg['practice']['rows_sha256']}",
          flush=True)
    print(f"CHECK-INSTANCES practice overlaps={rep['overlaps']} "
          f"calib_by_source={rep['calib_overlap_by_source']} "
          f"duplicates={rep['duplicates']}", flush=True)
    if rep["sandbox"]:
        print(f"CHECK-INSTANCES practice sandbox "
              f"ok={rep['sandbox']['ok']}/{rep['sandbox']['n']} "
              f"failures={rep['sandbox']['n_failures']}", flush=True)
    split_ctx = family_splits(cfg, arena_ctx["eval_rows"])
    print(f"CHECK-INSTANCES eval n={len(arena_ctx['eval_rows'])} "
          f"learn={len(split_ctx['learn_rows'])} "
          f"hold={len(split_ctx['hold_rows'])} "
          f"ids_match_r1={arena_ctx['eval_ids_match_r1']} "
          f"ids_match_r2={arena_ctx['eval_ids_match_r2']}", flush=True)
    problems.extend(rep["problems"])
    if not arena_ctx["eval_ids_match_r1"]:
        problems.append("eval ids differ from r1 rows ids")
    if not arena_ctx["eval_ids_match_r2"]:
        problems.append("eval ids differ from r2 rows ids")
    if len(arena_ctx["eval_rows"]) != 304:
        problems.append("eval instance count != 304")
    if len(split_ctx["learn_rows"]) != 240 or \
            len(split_ctx["hold_rows"]) != 64:
        problems.append("eval learn/hold split != 240/64")
    if problems:
        print("CHECK-INSTANCES FAIL " + "; ".join(problems), flush=True)
        return 1
    print("CHECK-INSTANCES PASS", flush=True)
    return 0


def run(args, cfg) -> int:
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
    arena_ctx = load_arena_instances(cfg, frozen_rows)
    if not arena_ctx["eval_ids_match_r1"] or not arena_ctx["eval_ids_match_r2"]:
        raise SystemExit("eval instances do not match frozen r1/r2 row ids")
    practice_report = build_practice_report(cfg, frozen_rows, arena_ctx,
                                            sandbox=True)
    if practice_report["problems"]:
        raise SystemExit("practice checks failed: "
                         + "; ".join(practice_report["problems"]))
    step(f"practice rows={practice_report['total']} "
         f"sha256={practice_report['rows_sha256'][:16]} "
         f"shortfall={practice_report['shortfall']}")
    eval_rows = arena_ctx["eval_rows"]
    split_ctx = family_splits(cfg, eval_rows)
    if len(eval_rows) != 304 or len(split_ctx["learn_rows"]) != 240 \
            or len(split_ctx["hold_rows"]) != 64:
        raise SystemExit("eval split counts mismatch")

    rows_path = RUNS / ROWS_NAME
    ckpt_path = RUNS / CKPT_NAME
    eval_units = build_units(cfg, split_ctx["families"])
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"missing checkpoint for --resume: {ckpt_path}")
        ckpt = read_json(ckpt_path)
        if not checkpoint_compatible(ckpt, cfg):
            raise SystemExit("checkpoint config hash differs from the current "
                             "frozen config; drop --resume to start a new run")
        kept_lines = []
        records_by_unit = defaultdict(list)
        for rec in read_jsonl(rows_path):
            unit = rec.get("unit")
            if ckpt.get("units", {}).get(unit, {}).get("complete"):
                kept_lines.append(rec)
                records_by_unit[unit].append(rec)
        with rows_path.open("w", encoding="utf-8") as fh:
            for rec in kept_lines:
                fh.write(json.dumps(rec) + "\n")
        step(f"resume: {sum(1 for v in ckpt.get('units', {}).values() if v.get('complete'))} "
             f"units complete, {len(kept_lines)} rows kept")
    else:
        ckpt = new_checkpoint(cfg, device)
        rows_path.write_text("", encoding="utf-8")
        write_json(ckpt_path, ckpt)
        records_by_unit = defaultdict(list)

    practice_rows = practice_report["rows"]
    targets_c3 = [r["canonical_output"] for r in practice_rows]
    seed = int(cfg["training"]["recipe"]["seed"])
    targets_shuffled = shuffle_targets(targets_c3, seed)
    c3_dir = ROOT / cfg["training"]["c3_adapter_dir"]
    shuf_dir = ROOT / cfg["training"]["shuffled_adapter_dir"]
    train_plan = [
        ("C3", "train/C3/seed42", c3_dir, targets_c3),
        ("shuffled", "train/shuffled/seed42", shuf_dir, targets_shuffled),
    ]
    train_summaries = {}
    for name, key, adir, targets in train_plan:
        entry = ckpt["units"].get(key, {})
        if entry.get("complete"):
            step(f"{key} resume-skip")
            train_summaries[name] = entry.get("summary", {})
            if not train_summaries[name]:
                st = read_json(adir / "checkpoints" / "train_state.json")
                train_summaries[name] = st.get("summary", st)
            check_base_sha(f"after_train_{name}")
            continue
        step(f"{key} start n={len(practice_rows)}")
        summary = train_plain_lora(practice_rows, targets, cfg, adir, device,
                                   key, step, resume=args.resume)
        train_summaries[name] = summary
        ckpt["units"][key] = {
            "complete": True,
            "n": len(practice_rows),
            "seed": seed,
            "summary": summary,
        }
        write_json(ckpt_path, ckpt)
        check_base_sha(f"after_train_{name}")
        step(f"{key} done first_grad_norm={summary.get('first_grad_norm')} "
             f"nonzero_grad_steps={summary.get('n_nonzero_grad_steps')} "
             f"final_loss={summary.get('final_mean_loss')}")

    wiring_key = "wiring"
    wiring_entry = ckpt["units"].get(wiring_key, {})
    if wiring_entry.get("complete"):
        wiring = wiring_entry.get("result", {})
        step("wiring resume-skip")
        check_base_sha("after_wiring")
    else:
        step("wiring tests: adapter ON/OFF logits + gradients flow + base SHA")
        wiring = run_wiring_tests(cfg, practice_rows, c3_dir, shuf_dir, device,
                                  train_summaries, step)
        check_base_sha("after_wiring")
        wiring["results"]["base_safetensors_unchanged"] = (
            stage_shas["after_wiring"] == model_sha_before)
        wiring["ok"] = bool(wiring["ok"] and wiring["results"][
            "base_safetensors_unchanged"])
        wiring["slots"] = ["(a) adapter ON vs OFF logits delta > 0",
                           "(b) gradients flow during training",
                           "(c) base safetensors SHA unchanged"]
        ckpt["units"][wiring_key] = {"complete": True, "result": wiring}
        write_json(ckpt_path, ckpt)
        step(f"wiring done ok={wiring['ok']} "
             f"C3_delta={wiring['results']['C3_adapter_changes_logits']['max_abs_delta']} "
             f"shuffled_delta={wiring['results']['shuffled_adapter_changes_logits']['max_abs_delta']}")
    if not wiring.get("ok"):
        checks_ctx = {
            "config_errors": [],
            "ladder_hashes_before": ladder_before,
            "ladder_hashes_after": {
                "ladder_rows": sha256_file(LADDER_ROWS),
                "ladder_hashes": sha256_file(LADDER_HASHES),
            },
        }
        rows_by_c = {c: [] for c in cfg["eval"]["contestants"]}
        partial = {
            "task": cfg["task"],
            "config": {"path": Path(cfg["_path"]).name,
                       "sha256": cfg["_sha256"]},
            "practice": {
                "seed": cfg["practice"]["seed"],
                "target_per_family": cfg["practice"]["target_per_family"],
                "total": practice_report["total"],
                "rows_sha256": practice_report["rows_sha256"],
                "counts": practice_report["counts"],
                "shortfall": practice_report["shortfall"],
                "overlaps": practice_report["overlaps"],
                "duplicates": practice_report["duplicates"],
                "sandbox": practice_report["sandbox"],
            },
            "training": {"recipe": cfg["training"]["recipe"],
                         "C3": train_summaries.get("C3"),
                         "shuffled": train_summaries.get("shuffled")},
            "wiring_tests": wiring,
            "aborted": "wiring tests failed before eval",
            "checks": {"wiring_tests_ok": False},
            "status": "FAIL",
            "safety": {"base_safetensors_sha256_by_stage": stage_shas},
            "outputs": [str(rows_path), str(ckpt_path),
                        str(RUNS / SUMMARY_NAME)],
        }
        write_json(RUNS / SUMMARY_NAME, partial)
        step("ABORT wiring tests failed; summary written")
        return 1

    contests_order = cfg["eval"]["contestants"]
    priors = calib.frozen_priors(frozen_rows)
    for contestant in contests_order:
        if contestant == "prior":
            for family in split_ctx["families"]:
                key = f"eval/prior/{family}"
                if ckpt.get("units", {}).get(key, {}).get("complete"):
                    step(f"{key} resume-skip")
                    continue
                rows = split_ctx["by_family"][family]
                split = "learn" if family in split_ctx["learn"] else "hold"
                step(f"{key} start n={len(rows)}")
                records = prior_records(rows, priors, key, family, split)
                append_records(rows_path, records)
                records_by_unit[key] = records
                n_pass = sum(1 for r in records if r["pass"])
                ckpt["units"][key] = {
                    "complete": True, "n": len(records), "pass": n_pass,
                    "rate": n_pass / len(records) if records else None,
                    "contestant": "prior", "family": family,
                }
                write_json(ckpt_path, ckpt)
                step(f"{key} done pass={n_pass}/{len(records)}")
            continue

        pending = [f for f in split_ctx["families"]
                   if not ckpt.get("units", {}).get(
                       f"eval/{contestant}/{f}", {}).get("complete")]
        if not pending:
            step(f"eval/{contestant} resume-skip (all families complete)")
            check_base_sha(f"after_eval_{contestant}")
            continue
        step(f"eval/{contestant} start families_pending={len(pending)}")
        model, tok = load_model(cfg["model"], device)
        ensure_model_device(model, device)
        if contestant in ("shuffled", "C3"):
            from peft import PeftModel
            adir = shuf_dir if contestant == "shuffled" else c3_dir
            model = PeftModel.from_pretrained(model, str(adir),
                                              is_trainable=False)
        model.eval()
        for family in pending:
            key = f"eval/{contestant}/{family}"
            rows = split_ctx["by_family"][family]
            split = "learn" if family in split_ctx["learn"] else "hold"
            step(f"{key} start n={len(rows)}")
            records = generate_records(model, tok, device, cfg, rows, key,
                                       contestant, family, split)
            append_records(rows_path, records)
            records_by_unit[key] = records
            n_pass = sum(1 for r in records if r["pass"])
            ckpt["units"][key] = {
                "complete": True, "n": len(records), "pass": n_pass,
                "rate": n_pass / len(records) if records else None,
                "contestant": contestant, "family": family,
            }
            write_json(ckpt_path, ckpt)
            step(f"{key} done pass={n_pass}/{len(records)}")
        del model, tok
        import torch
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()
        check_base_sha(f"after_eval_{contestant}")

    ladder_after = {
        "ladder_rows": sha256_file(LADDER_ROWS),
        "ladder_hashes": sha256_file(LADDER_HASHES),
    }
    check_base_sha("final")
    rows_by_contestant = {c: [] for c in contests_order}
    for unit in eval_units:
        key = unit["key"]
        recs = records_by_unit.get(key, [])
        if not ckpt.get("units", {}).get(key, {}).get("complete"):
            raise SystemExit(f"incomplete eval unit: {key}")
        if len(recs) != 16:
            raise SystemExit(f"unit {key} has {len(recs)} rows != 16")
        rows_by_contestant[unit["contestant"]].extend(recs)

    checks_ctx = {
        "config_errors": [],
        "ladder_hashes_before": ladder_before,
        "ladder_hashes_after": ladder_after,
    }
    summary = summarize(
        cfg, practice_report, arena_ctx, rows_by_contestant, records_by_unit,
        ckpt, train_summaries, wiring, stage_shas, checks_ctx, device,
        time.time() - t0)
    summary["hashes"] = {
        ROWS_NAME: sha256_file(rows_path),
        CKPT_NAME: sha256_file(ckpt_path),
    }
    write_docs(cfg, summary)
    summary["hashes"][DOCS_NAME] = sha256_file(DOCS / DOCS_NAME)
    write_json(RUNS / SUMMARY_NAME, summary)
    step(f"done status={summary['status']} gate_pass={summary['gate_pass']} "
         f"gain={summary['gate']['gain']} "
         f"ci={summary['gate']['gain_ci95']} "
         f"majority={summary['gate']['majority_positive']} "
         f"hold_ok={summary['gate']['hold_ok']}")
    return 0 if summary["status"] == "PASS" else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Arena v2 Part A: C3 plain LoRA (write + dry-run only).")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--device", default=None,
                        help="cuda (default) or cpu; model never loaded by "
                             "--dry-run/--check-instances")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-instances", action="store_true")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    print(f"DEVICE {args.device or cfg['device_default']} "
          f"MODEL {cfg['model']} TASK {cfg['task']}", flush=True)
    if args.check_instances:
        return check_instances(cfg)
    if args.dry_run:
        before = _snapshot_outputs()
        ok = dry_run(cfg)
        after = _snapshot_outputs()
        if before != after:
            print("DRYRUN FAIL dry_run_writes_nothing", flush=True)
            ok = False
        else:
            print("DRYRUN PASS dry_run_writes_nothing", flush=True)
        return 0 if ok else 1
    return run(args, cfg)


if __name__ == "__main__":
    raise SystemExit(main())
