"""Stage 1A: loss fix + pack_frame rerun ONCE (b_mix, kl_w=2, scale=1.0).

Fix vs B2-REPAIR Step 1 (see comm/debug/b2_diag_step0_eos_audit.md):
  1. 5x cross-entropy weight on the FIRST unmasked answer token (the
     OUT/ERR decision token) in the new-data CE. Replay CE stays
     unweighted (anchor), KL stays as in Step 1.
  2. EOS excluded from train/val loss: encode_answer_only NEVER appends
     EOS, so the supervised span is exactly the answer tokens that eval
     NLL scores (phase_b_sleep.eval_predict_set -> per_token_nll, target
     = canonical_output only). Step 1 appended EOS, which carried ~25%
     of the loss weight on short ERR targets.
Cached phase_b2 base logits include the EOS predictor row at the end;
KL uses the EOS-free prefix bt[:n_active] (asserted shape).

Data/eval reuse (same as Step 1, no changes to those files):
  train rows   phase_b2_repair_step1._build_train_variants -> train_b
               (20 OUT + 10 library_error + 10 malformed_call, seed 42)
  val rows     phase_b1r5_probes pack_frame (own-topic held-out, early stop)
  replay       phase_b2_sleep.ensure_pool + select_replay(n=40, seed 1000),
               base logits prefix "phase_b2" (cached, EOS row sliced off)
  dev eval     phase_b1r5.eval_predict_set on phase_b2_soak_fresh_{probes,
               retention} pack_frame rows; buckets via repair _split_metrics
  noise floor  adapters/phase_b1r5_pack_frame_rand{0,1,2} on the same dev set
  OFF=null     trained adapter with disable_adapter() must reproduce base
Hyperparams identical to Step 1 b_mix_kl2: r16, alpha=32, dropout=0.05,
lr=5e-5, epochs=4, patience=2, seed=42, ce_replay_w=2.0, kl_w=2.0,
scale=1.0 (no post-hoc lora_B rescaling). Outputs: runs/b2fix_*,
adapters/b2fix_stage1a_pack_frame only. Nothing else is modified.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from phase_b1r3 import compute_kl_loss  # noqa: E402
from phase_b1r4 import ADAPTERS_DIR, DEFAULT_MODEL, RUNS  # noqa: E402
from phase_b1r5 import base_safetensors_sha256, eval_predict_set, read_jsonl  # noqa: E402
from phase_b1r6 import _load_adapter_model  # noqa: E402
from phase_b_sleep import (  # noqa: E402
    _resolve_lora_targets,
    _wrap_chat,
    append_jsonl,
    build_predict_prompt,
    collate_sleep_batch,
    encode_sleep_example,
)
from phase_b2_repair_step1 import _build_train_variants, _dev_sets, _split_metrics  # noqa: E402
from phase_b2_sleep import ensure_pool, precompute_base_logits, select_replay  # noqa: E402

PREFIX = "b2fix_stage1a"
ADAPTER_DIR = ADAPTERS_DIR / "b2fix_stage1a_pack_frame"
FIRST_TOKEN_WEIGHT = 5.0
CE_REPLAY_W = 2.0
KL_W = 2.0
LR = 5e-5
EPOCHS = 4
PATIENCE = 2
SEED = 42
N_STEPS = 8


# ---------------------------------------------------------------------------
# Loss fix: EOS-free encoding + first-token-weighted CE
# ---------------------------------------------------------------------------

def encode_answer_only(tok, code: str, canonical_output: str, max_length: int = 512) -> dict:
    """Like encode_sleep_example but EOS is NEVER appended.

    Supervised span = answer tokens only, identical to the span scored by
    eval per_token_nll (context + canonical_output, no EOS anywhere).
    """
    ctx = _wrap_chat(tok, build_predict_prompt(code))
    full_text = ctx + canonical_output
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
        start_idx = len(tok(ctx, add_special_tokens=False)["input_ids"])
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


def token_loss_weights(labels, first_weight: float = FIRST_TOKEN_WEIGHT):
    """Per-token CE weights: first unmasked token per row = first_weight,
    other unmasked = 1.0, masked (-100) = 0.0. labels: (B, T) tensor."""
    import torch

    active = labels != -100
    w = active.float()
    if active.any():
        first_idx = active.float().argmax(dim=1)  # first True per row
        boost = torch.zeros_like(w)
        boost.scatter_(1, first_idx.unsqueeze(1), 1.0)
        w = w + (first_weight - 1.0) * boost * w
    return w


def weighted_ce(logits, labels, first_weight: float = FIRST_TOKEN_WEIGHT):
    """Weighted-mean CE over shifted labels; weights from token_loss_weights."""
    import torch.nn.functional as F

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    w = token_loss_weights(shift_labels, first_weight)
    tok_loss = F.cross_entropy(
        shift_logits.reshape(-1, shift_logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape(shift_labels.shape)
    return (tok_loss * w).sum() / w.sum().clamp(min=1.0)


def ce_sum_and_count(logits, labels):
    """(summed CE, n_tokens) over shifted unmasked labels; EOS-free spans."""
    import torch.nn.functional as F

    shift_labels = labels[:, 1:]
    tok_loss = F.cross_entropy(
        logits[:, :-1, :].reshape(-1, logits.size(-1)),
        shift_labels.reshape(-1),
        reduction="none",
        ignore_index=-100,
    ).reshape(shift_labels.shape)
    return float(tok_loss.sum().item()), int((shift_labels != -100).sum().item())


def evaluate_val_nll(model, val_enc, pad_id: int, device: str, batch_size: int = 4) -> float:
    """Token-weighted mean CE on EOS-free answer spans (same span as eval NLL)."""
    import torch

    was_training = model.training
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_enc), batch_size):
            batch = {k: v.to(device) for k, v in
                     collate_sleep_batch(val_enc[i:i + batch_size], pad_id).items()}
            logits = model(input_ids=batch["input_ids"],
                           attention_mask=batch["attention_mask"], use_cache=False).logits
            s, n = ce_sum_and_count(logits, batch["labels"])
            total_loss += s
            total_tokens += n
    if was_training:
        model.train()
    return total_loss / max(1, total_tokens)


# ---------------------------------------------------------------------------
# CPU unit test (--unit-test): no model weights, no GPU
# ---------------------------------------------------------------------------

def run_unit_test() -> int:
    import torch

    # (a) weights on a dummy ERR+OUT batch (real token ids via tokenizer below)
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    eos_id = tok.eos_token_id
    err_ids = tok("ERR: TypeError", add_special_tokens=False)["input_ids"]
    out_ids = tok("OUT: None", add_special_tokens=False)["input_ids"]
    labels = torch.tensor([
        [-100, -100] + err_ids + [-100],
        [-100, -100] + out_ids + [-100],
    ])
    w = token_loss_weights(labels)
    row = lambda ids: [0.0, 0.0, 5.0] + [1.0] * (len(ids) - 1) + [0.0]  # noqa: E731
    assert w[0].tolist() == row(err_ids), f"ERR weights {w[0].tolist()} != {row(err_ids)}"
    assert w[1].tolist() == row(out_ids), f"OUT weights {w[1].tolist()} != {row(out_ids)}"
    print("PASS (a1) first unmasked token weight=5.0, later=1.0, masked=0.0 (ERR+OUT dummy)")

    # (a2) numeric: 5x must land on the FIRST shifted token.
    # labels [-100,0,1]; predictor0 -> class0 (CE~0), predictor1 -> class2 (CE~10)
    logits = torch.tensor([[[10.0, 0.0, 0.0], [0.0, 0.0, 10.0], [0.0, 0.0, 0.0]]])
    lab = torch.tensor([[-100, 0, 1]])
    got = float(weighted_ce(logits, lab).item())
    assert abs(got - 10.0 / 6.0) < 0.01, f"weighted_ce={got}, expected ~{10.0/6.0:.4f}"
    plain = float(weighted_ce(logits, lab, first_weight=1.0).item())
    assert abs(plain - 5.0) < 0.01, f"unweighted sanity={plain}, expected ~5.0"
    print(f"PASS (a2) weighted_ce numeric: 5x case={got:.4f} (~10/6), 1x case={plain:.4f} (~5)")

    # (b) EOS: new encode == old encode minus exactly the appended EOS,
    # and supervised span == answer-alone tokens (the eval NLL span).
    code = "import pack_frame\npack_frame.frame(1)"
    for actual in ("ERR: TypeError", "OUT: None"):
        new = encode_answer_only(tok, code, actual)
        old = encode_sleep_example(tok, code, actual)
        assert old["input_ids"][-1] == eos_id, "old encode should end with EOS (audit premise)"
        assert new["input_ids"] == old["input_ids"][:-1], "new encode != old minus EOS"
        assert new["labels"] == old["labels"][:-1], "labels differ beyond EOS removal"
        assert eos_id not in new["input_ids"][new["prompt_len"]:], "EOS in new answer span"
        active = [t for t in new["labels"] if t != -100]
        alone = tok(actual, add_special_tokens=False)["input_ids"]
        assert active == alone, f"span {active} != eval-span tokens {alone}"
    print("PASS (b) EOS excluded: span == eval NLL answer span for ERR and OUT; "
          "old encode = new + EOS exactly")

    # (b2) train-style loss over the EOS-free span ignores a trailing EOS id in input_ids:
    # encode_answer_only output already has none; weighted_ce over it must put
    # zero weight on pad/masked positions and 5.0 on the ERR decision token.
    enc = encode_answer_only(tok, code, "ERR: TypeError")
    lab2 = torch.tensor([enc["labels"]])
    w2 = token_loss_weights(lab2[:, 1:])  # shifted view, as weighted_ce sees it
    first_active = int((lab2[0, 1:] != -100).nonzero()[0].item())
    assert float(w2[0, first_active]) == 5.0
    assert int(enc_ids_eos_count(enc, eos_id)) == 0
    print("PASS (b2) shifted weights: decision token=5.0, EOS count in encoded span=0")
    print("UNIT TEST PASS (all)")
    return 0


def enc_ids_eos_count(enc: dict, eos_id: int) -> int:
    return sum(1 for t in enc["input_ids"][enc["prompt_len"]:] if t == eos_id)


# ---------------------------------------------------------------------------
# Training (adapted from phase_b2_sleep.train_b2_cycle; loss fix applied)
# ---------------------------------------------------------------------------

def _mem_disk_check() -> None:
    out = subprocess.run(["free", "-m"], capture_output=True, text=True, check=True).stdout
    line = next((l for l in out.splitlines() if l.lower().startswith("mem:")), "")
    avail = int(line.split()[6]) if line else 0
    free_disk = shutil.disk_usage(HERE).free
    print(f"MEM free -m available={avail}MiB disk_free={free_disk / 1e9:.1f}GB", flush=True)
    if (HERE.parents[1] / "LOWMEM").exists():
        raise SystemExit("LOWMEM marker present: abort")
    if avail < 3000:
        raise SystemExit(f"Not enough RAM: {avail}MiB available (<3000)")
    if free_disk < 20 * 1024 ** 3:
        raise SystemExit(f"Not enough disk: {free_disk / 1e9:.1f}GB free (<20GB)")


def _free_tensor() -> None:
    gc.collect()
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _complete(path: Path, n: int) -> bool:
    return path.exists() and len(read_jsonl(path)) == n


def train_b2fix(train_rows, val_rows, replay_rows, replay_logit_paths,
                adapter_dir: Path, log_jsonl: Path, summary_json: Path,
                *, unit: str, device: str) -> dict:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    random.seed(SEED)
    torch.manual_seed(SEED)
    use_cuda = str(device).startswith("cuda") and torch.cuda.is_available()
    if use_cuda:
        torch.cuda.manual_seed_all(SEED)
        torch.cuda.reset_peak_memory_stats()
    assert len(replay_logit_paths) == len(replay_rows)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    if log_jsonl.exists():
        log_jsonl.unlink()
    micro_batch, grad_accum = 2, 4
    dtype = (torch.bfloat16 if (use_cuda and torch.cuda.is_bf16_supported())
             else (torch.float16 if use_cuda else torch.float32))
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, torch_dtype=dtype)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = model.to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32,
                     lora_dropout=0.05, target_modules=_resolve_lora_targets(model),
                     bias="none")
    model = get_peft_model(model, cfg)
    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.save_pretrained(str(adapter_dir))  # epoch-0 snapshot (Step-1 parity)

    train_enc = [encode_answer_only(tok, r["code"], r["canonical_output"], 512) for r in train_rows]
    val_enc = [encode_answer_only(tok, r["code"], r["canonical_output"], 512) for r in val_rows]
    replay_enc = [encode_answer_only(tok, r["code"], r["canonical_output"], 512) for r in replay_rows]
    trainable = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = max(1, math.ceil(len(train_enc) / (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * EPOCHS
    warmup_steps = max(1, int(round(total_steps * 0.10)))
    optimizer = torch.optim.AdamW(trainable, lr=LR, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cache: dict = {}

    def get_base(ridx):
        if ridx not in cache:
            cache[ridx] = torch.load(replay_logit_paths[ridx], map_location="cpu",
                                     weights_only=True).float()
        return cache[ridx]

    base_val_nll = evaluate_val_nll(model, val_enc, pad_id, device)
    best_val_nll, best_epoch, no_improve = base_val_nll, 0, 0
    val_by_epoch = [round(base_val_nll, 6)]
    stopped_early = hard_cap_hit = False
    global_step = epoch = 0
    append_jsonl(log_jsonl, {"event": "val", "epoch": 0, "step": 0,
                             "val_nll": round(base_val_nll, 6),
                             "base_val_nll": round(base_val_nll, 6),
                             "elapsed_s": round(time.time() - t0, 2)})
    print(f"  SUBSTEP {unit} epoch0 held-out NLL={base_val_nll:.4f}", flush=True)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(train_enc)))
        random.Random(SEED + epoch * 17).shuffle(order)
        rep_order = list(range(len(replay_enc)))
        random.Random(SEED + epoch * 31 + 7).shuffle(rep_order)
        optimizer.zero_grad(set_to_none=True)
        accum = [0.0, 0.0, 0.0, 0.0, 0]
        n_batches = math.ceil(len(order) / micro_batch)
        rep_per_step = max(micro_batch, math.ceil(len(rep_order) / max(1, n_batches)))
        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch:(b_idx + 1) * micro_batch]
            step_ridxs = [rep_order[(b_idx * rep_per_step + j) % len(rep_order)]
                          for j in range(rep_per_step)]
            batch = {k: v.to(device) for k, v in
                     collate_sleep_batch([train_enc[j] for j in idxs], pad_id).items()}
            logits_new = model(input_ids=batch["input_ids"],
                               attention_mask=batch["attention_mask"], use_cache=False).logits
            ce_new = weighted_ce(logits_new, batch["labels"], FIRST_TOKEN_WEIGHT)

            rep_chunks = [step_ridxs[s:s + micro_batch] for s in range(0, len(step_ridxs), micro_batch)]
            ce_rep_parts, kl_parts = [], []
            for ridxs in rep_chunks:
                rep_batch = {k: v.to(device) for k, v in
                             collate_sleep_batch([replay_enc[j] for j in ridxs], pad_id).items()}
                rep_logits = model(input_ids=rep_batch["input_ids"],
                                   attention_mask=rep_batch["attention_mask"],
                                   use_cache=False).logits
                rlabels = rep_batch["labels"]
                shift_labels = rlabels[:, 1:]
                ce_rep_parts.append(F.cross_entropy(
                    rep_logits[:, :-1, :].reshape(-1, rep_logits.size(-1)),
                    shift_labels.reshape(-1), ignore_index=-100))
                a_parts, b_parts = [], []
                for bi, ridx in enumerate(ridxs):
                    active = (rlabels[bi] != -100).nonzero(as_tuple=False).flatten()
                    if active.numel() == 0:
                        continue
                    bt = get_base(ridx)
                    n = int(active.numel())
                    # Cached logits: answer tokens + EOS predictor row (Step-1
                    # encoding). EOS-free span = first n rows; allow exact or +1.
                    assert bt.shape[0] in (n, n + 1), (unit, ridx, bt.shape[0], n)
                    bt = bt[:n]
                    a_parts.append(rep_logits[bi].index_select(0, active - 1).float())
                    b_parts.append(bt)
                if a_parts:
                    kl_parts.append(compute_kl_loss(torch.cat(a_parts).to(device),
                                                    torch.cat(b_parts).to(device)))
            ce_rep = torch.stack(ce_rep_parts).mean()
            kl = torch.stack(kl_parts).mean() if kl_parts else ce_new.new_zeros(())

            loss = ce_new + CE_REPLAY_W * ce_rep + KL_W * kl
            accum[0] += float(loss.item())
            accum[1] += float(ce_new.item())
            accum[2] += float(ce_rep.item())
            accum[3] += float(kl.item())
            accum[4] += 1
            window_start = (b_idx // grad_accum) * grad_accum
            window_len = min(grad_accum, n_batches - window_start)
            (loss / window_len).backward()
            if accum[4] == window_len:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                append_jsonl(log_jsonl,
                             {"event": "train", "epoch": epoch, "step": global_step,
                              "train_loss": round(accum[0] / max(1, accum[4]), 6),
                              "ce_new_weighted": round(accum[1] / max(1, accum[4]), 6),
                              "ce_replay": round(accum[2] / max(1, accum[4]), 6),
                              "kl": round(accum[3] / max(1, accum[4]), 6),
                              "first_token_weight": FIRST_TOKEN_WEIGHT,
                              "ce_replay_w": CE_REPLAY_W, "kl_w": KL_W,
                              "lr": float(scheduler.get_last_lr()[0]),
                              "grad_norm": round(grad_norm, 4),
                              "elapsed_s": round(time.time() - t0, 2)})
                if global_step % 5 == 0 or b_idx == n_batches - 1:
                    print(f"  SUBSTEP {unit} epoch={epoch}/{EPOCHS} step={global_step}/{total_steps} "
                          f"loss={accum[0]/max(1,accum[4]):.4f} ce_new={accum[1]/max(1,accum[4]):.4f} "
                          f"ce_rep={accum[2]/max(1,accum[4]):.4f} kl={accum[3]/max(1,accum[4]):.4f}",
                          flush=True)
                accum = [0.0, 0.0, 0.0, 0.0, 0]

        val_nll = evaluate_val_nll(model, val_enc, pad_id, device)
        val_by_epoch.append(round(val_nll, 6))
        improved = val_nll < (best_val_nll - 1e-4)
        if improved:
            best_val_nll, best_epoch, no_improve = val_nll, epoch, 0
            model.save_pretrained(str(adapter_dir))
        else:
            no_improve += 1
        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
        append_jsonl(log_jsonl,
                     {"event": "val", "epoch": epoch, "step": global_step,
                      "val_nll": round(val_nll, 6), "base_val_nll": round(base_val_nll, 6),
                      "best_val_nll": round(best_val_nll, 6), "improved": improved,
                      "peak_vram_mib": peak, "elapsed_s": round(time.time() - t0, 2)})
        print(f"  SUBSTEP {unit} STEP {epoch}/{EPOCHS} held-out NLL={val_nll:.4f} "
              f"epoch0={base_val_nll:.4f} best={best_val_nll:.4f}(ep{best_epoch}) vram={peak}MiB",
              flush=True)
        if val_nll > base_val_nll:  # hard cap, as Step 1
            hard_cap_hit = stopped_early = True
            print(f"  SUBSTEP {unit} HARD CAP epoch {epoch}: held-out NLL above epoch0; "
                  f"keeping best epoch {best_epoch}", flush=True)
            break
        if no_improve >= PATIENCE:
            stopped_early = True
            print(f"  SUBSTEP {unit} EARLY STOP epoch {epoch} (best ep{best_epoch})", flush=True)
            break
        _free_tensor()

    peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
    summary = {
        "unit": unit, "model_id": DEFAULT_MODEL, "lora_r": 16, "lora_alpha": 32,
        "lr": LR, "scale": 1.0,
        "loss": "weightedCE(new, first-token x5) + 2.0*CE(replay) + 2.0*KL(adapter||base, EOS-free)",
        "first_token_weight": FIRST_TOKEN_WEIGHT,
        "first_token_weight_applies_to": "ce_new only (replay CE unweighted)",
        "eos_in_loss": False,
        "eval_span_match": "train/val span == answer tokens scored by eval per_token_nll",
        "ce_replay_w": CE_REPLAY_W, "kl_w": KL_W,
        "early_stop_metric": "own-topic held-out probe NLL, EOS-free (epoch0 == base)",
        "hard_cap": "stop epoch if held-out NLL > epoch0 NLL",
        "n_train_new": len(train_enc), "n_val_probes": len(val_enc),
        "n_replay": len(replay_enc), "epochs_max": EPOCHS, "epochs_ran": epoch,
        "best_epoch": best_epoch, "base_val_nll": round(base_val_nll, 6),
        "best_val_nll": round(best_val_nll, 6), "val_nll_by_epoch": val_by_epoch,
        "hard_cap_hit": hard_cap_hit, "stopped_early": stopped_early,
        "patience": PATIENCE, "seed": SEED, "peak_vram_mib": peak,
        "wall_s": round(time.time() - t0, 2), "adapter_dir": str(adapter_dir),
    }
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    del model
    _free_tensor()
    return summary


# ---------------------------------------------------------------------------
# Main: train ONCE, evaluate trained vs noise floor, OFF check, summary
# ---------------------------------------------------------------------------

def _gain_block(trained: dict, noise_blocks: list[dict]) -> dict:
    out = {}
    for k, t in trained.items():
        n = t["n"]
        t_rate = (t["exact"] / n) if n else 0.0
        rates = [(nb[k]["exact"] / nb[k]["n"]) if nb[k]["n"] else 0.0 for nb in noise_blocks]
        noise_rate = sum(rates) / max(1, len(rates))
        out[k] = {
            "trained": t,
            "noise_exact_rate_mean": round(noise_rate, 4),
            "gain_pp_trained_minus_noise": round(100.0 * (t_rate - noise_rate), 2),
            "noise_dnll_mean": round(sum(nb[k]["dnll"] for nb in noise_blocks)
                                     / max(1, len(noise_blocks)), 4),
        }
    return out


def main(device: str = "cuda") -> None:
    _mem_disk_check()
    sha_before = base_safetensors_sha256()
    print(f"STEP 1/{N_STEPS} safety+data: base_sha256_files={len(sha_before)} first={next(iter(sorted(sha_before.values())), '')[:16]}...", flush=True)
    dev_pr, dev_ret = _dev_sets()
    _, train_b = _build_train_variants(dev_pr, dev_ret)
    n_out = sum(1 for r in train_b if not str(r["canonical_output"]).startswith("ERR:"))
    n_lib = sum(1 for r in train_b if r.get("error_class") == "library_error")
    n_mal = sum(1 for r in train_b if r.get("error_class") == "malformed_call")
    assert (n_out, n_lib, n_mal) == (20, 10, 10), (n_out, n_lib, n_mal)
    assert n_mal <= 0.5 * (n_lib + n_mal), "malformed_call must be <=50% of ERR"
    val_rows = [r for r in read_jsonl(RUNS / "phase_b1r5_probes.jsonl") if r["topic"] == "pack_frame"]
    print(f"  SUBSTEP data train OUT={n_out} library_error={n_lib} malformed_call={n_mal} "
          f"val={len(val_rows)} dev_pr={len(dev_pr)} dev_ret={len(dev_ret)}", flush=True)

    print(f"STEP 2/{N_STEPS} replay pool + cached base logits (prefix phase_b2)", flush=True)
    pool = ensure_pool(device, resume=True)
    man = precompute_base_logits(pool, prefix="phase_b2", device=device, out_dir=RUNS, resume=True)
    logit_paths = man["logit_paths"]
    rep_idx = select_replay(pool, "pack_frame", 40, random.Random(1000))
    rep_rows = [pool[i] for i in rep_idx]
    rep_logits = [logit_paths[i] for i in rep_idx]

    print(f"STEP 3/{N_STEPS} base eval on dev set", flush=True)
    base_pr_p = RUNS / f"{PREFIX}_base_pr.jsonl"
    base_ret_p = RUNS / f"{PREFIX}_base_ret.jsonl"
    if _complete(base_pr_p, len(dev_pr)) and _complete(base_ret_p, len(dev_ret)):
        base_pr, base_ret = read_jsonl(base_pr_p), read_jsonl(base_ret_p)
        print("  SUBSTEP base eval cached", flush=True)
    else:
        bm, bt = _load_adapter_model(None, device)
        base_pr = eval_predict_set(bm, bt, device, dev_pr, base_pr_p,
                                   label="b2fix_base_pr", batch_size=8, resume=True)
        base_ret = eval_predict_set(bm, bt, device, dev_ret, base_ret_p,
                                    label="b2fix_base_ret", batch_size=8, resume=True)
        del bm, bt
        _free_tensor()

    print(f"STEP 4/{N_STEPS} train pack_frame ONCE (loss fix, kl_w={KL_W}, scale=1.0)", flush=True)
    train_summary_p = RUNS / f"{PREFIX}_train_summary.json"
    if train_summary_p.exists() and ADAPTER_DIR.exists():
        train_summary = json.loads(train_summary_p.read_text())
        print("  SUBSTEP train already saved, skipping train", flush=True)
    else:
        _mem_disk_check()
        train_summary = train_b2fix(
            train_b, val_rows, rep_rows, rep_logits, ADAPTER_DIR,
            RUNS / f"{PREFIX}_train_log.jsonl", train_summary_p,
            unit=PREFIX, device=device)
    sha_after_train = base_safetensors_sha256()
    assert sha_after_train == sha_before, "base SHA changed during training"

    print(f"STEP 5/{N_STEPS} eval trained adapter on dev set", flush=True)
    pr_p = RUNS / f"{PREFIX}_pr.jsonl"
    ret_p = RUNS / f"{PREFIX}_ret.jsonl"
    if _complete(pr_p, len(dev_pr)) and _complete(ret_p, len(dev_ret)):
        ev_pr, ev_ret = read_jsonl(pr_p), read_jsonl(ret_p)
    else:
        model, tok = _load_adapter_model(ADAPTER_DIR, device)
        ev_pr = eval_predict_set(model, tok, device, dev_pr, pr_p,
                                 label="b2fix_pr", batch_size=8, resume=True)
        ev_ret = eval_predict_set(model, tok, device, dev_ret, ret_p,
                                  label="b2fix_ret", batch_size=8, resume=True)
        del model, tok
        _free_tensor()

    print(f"STEP 6/{N_STEPS} noise floor eval rand0/1/2 on dev set", flush=True)
    noise = {}
    for i in range(3):
        npr_p = RUNS / f"{PREFIX}_noise_rand{i}_pr.jsonl"
        nret_p = RUNS / f"{PREFIX}_noise_rand{i}_ret.jsonl"
        if _complete(npr_p, len(dev_pr)) and _complete(nret_p, len(dev_ret)):
            n_pr, n_ret = read_jsonl(npr_p), read_jsonl(nret_p)
            print(f"  SUBSTEP noise rand{i} cached", flush=True)
        else:
            model, tok = _load_adapter_model(ADAPTERS_DIR / f"phase_b1r5_pack_frame_rand{i}", device)
            n_pr = eval_predict_set(model, tok, device, dev_pr, npr_p,
                                    label=f"b2fix_noise{i}_pr", batch_size=8, resume=True)
            n_ret = eval_predict_set(model, tok, device, dev_ret, nret_p,
                                     label=f"b2fix_noise{i}_ret", batch_size=8, resume=True)
            del model, tok
            _free_tensor()
        noise[f"rand{i}"] = {
            "dev_probes": _split_metrics(dev_pr, n_pr, base_pr),
            "dev_ret": _split_metrics(dev_ret, n_ret, base_ret),
        }

    print(f"STEP 7/{N_STEPS} OFF=null check (disable_adapter vs base) + base SHA", flush=True)
    off_pr_p = RUNS / f"{PREFIX}_off_pr.jsonl"
    off_ret_p = RUNS / f"{PREFIX}_off_ret.jsonl"
    if _complete(off_pr_p, len(dev_pr)) and _complete(off_ret_p, len(dev_ret)):
        off_pr, off_ret = read_jsonl(off_pr_p), read_jsonl(off_ret_p)
    else:
        model, tok = _load_adapter_model(ADAPTER_DIR, device)
        with model.disable_adapter():
            off_pr = eval_predict_set(model, tok, device, dev_pr, off_pr_p,
                                      label="b2fix_off_pr", batch_size=8, resume=True)
            off_ret = eval_predict_set(model, tok, device, dev_ret, off_ret_p,
                                       label="b2fix_off_ret", batch_size=8, resume=True)
        del model, tok
        _free_tensor()

    def _flips(off_rows, base_rows):
        by_idx = {int(r["idx"]): r["predicted"] for r in base_rows}
        assert len(by_idx) == len(off_rows), (len(by_idx), len(off_rows))
        return sum(1 for r in off_rows if r["predicted"] != by_idx[int(r["idx"])])

    off_flips = _flips(off_pr, base_pr) + _flips(off_ret, base_ret)
    sha_after = base_safetensors_sha256()
    sha_ok = (sha_after == sha_before == sha_after_train)

    print(f"STEP 8/{N_STEPS} summary -> runs/{PREFIX}_summary.json", flush=True)
    trained_metrics = {
        "dev_probes": _split_metrics(dev_pr, ev_pr, base_pr),
        "dev_ret": _split_metrics(dev_ret, ev_ret, base_ret),
    }
    summary = {
        "prefix": PREFIX,
        "config": {"topic": "pack_frame", "data": "b_mix (20 OUT + 10 library_error + "
                   "10 malformed_call)", "lora_r": 16, "lora_alpha": 32, "lr": LR,
                   "kl_w": KL_W, "ce_replay_w": CE_REPLAY_W, "scale": 1.0,
                   "epochs_max": EPOCHS, "patience": PATIENCE, "seed": SEED,
                   "first_token_weight": FIRST_TOKEN_WEIGHT,
                   "first_token_weight_applies_to": "ce_new only (replay CE unweighted)",
                   "eos_in_loss": False,
                   "eval_span_match": "train/val span == answer tokens scored by eval NLL"},
        "train_counts": {"OUT": n_out, "library_error": n_lib, "malformed_call": n_mal},
        "train_summary": train_summary,
        "dev_probes": _gain_block(trained_metrics["dev_probes"],
                                  [noise[f"rand{i}"]["dev_probes"] for i in range(3)]),
        "dev_retention": _gain_block(trained_metrics["dev_ret"],
                                     [noise[f"rand{i}"]["dev_ret"] for i in range(3)]),
        "noise_floor": noise,
        "off_check": {"total_flips_vs_base": off_flips, "pass_equal_base": off_flips == 0,
                      "method": "PeftModel.disable_adapter() on dev probes+retention vs fresh base rows"},
        "base_sha256_before": sha_before,
        "base_sha256_after_train": sha_after_train,
        "base_sha256_after": sha_after,
        "sha_ok": sha_ok,
        "gate_dev": {
            "dev_probes_gain_pp_vs_noise_ALL":
                _gain_block(trained_metrics["dev_probes"],
                            [noise[f"rand{i}"]["dev_probes"] for i in range(3)])["ALL"]["gain_pp_trained_minus_noise"],
            "malformed_call_err_to_out_on_dev_retention":
                trained_metrics["dev_ret"]["malformed_call"]["err_to_out"],
            "off_pass": off_flips == 0,
            "sha_ok": sha_ok,
            "note": "retention ERR rows carry no error_class; _split_metrics buckets "
                    "them as malformed_call (Step-1 convention)",
        },
        "adapter_dir": str(ADAPTER_DIR),
        "files": [f"runs/{PREFIX}_base_pr.jsonl", f"runs/{PREFIX}_base_ret.jsonl",
                  f"runs/{PREFIX}_train_log.jsonl", f"runs/{PREFIX}_train_summary.json",
                  f"runs/{PREFIX}_pr.jsonl", f"runs/{PREFIX}_ret.jsonl",
                  f"runs/{PREFIX}_noise_rand{{0,1,2}}_{{pr,ret}}.jsonl",
                  f"runs/{PREFIX}_off_{{pr,ret}}.jsonl", f"runs/{PREFIX}_summary.json"],
    }
    (RUNS / f"{PREFIX}_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    assert sha_ok, "base SHA changed during run"
    print(json.dumps({"dev_probes_ALL": summary["dev_probes"]["ALL"],
                      "dev_retention_malformed_call": summary["dev_retention"]["malformed_call"],
                      "off_pass": off_flips == 0, "sha_ok": sha_ok}, indent=2), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Stage 1A loss fix + pack_frame rerun")
    ap.add_argument("--unit-test", action="store_true", help="CPU-only dummy-batch loss/EOS tests, then exit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.unit_test:
        raise SystemExit(run_unit_test())
    main(device=args.device)
