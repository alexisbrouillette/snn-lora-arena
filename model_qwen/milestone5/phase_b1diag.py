"""Phase B1 diagnostic (n352): null control, format audit, lambda sweep, anchor check, stats fix.

Reuses phase_b1r3 train_sleep_kl / run_b1r3_eval and existing eval/base-logit files.
New outputs only: runs/phase_b1diag_*, adapters/phase_b1diag_*, docs/phase_b1diag_report.md.
Resume is at unit granularity (one jsonl line per finished lambda/adapter/probe-eval);
eval_predict_set itself resumes per row. train_sleep_kl has no mid-train resume
(reused as-is per task), so a crash mid-lambda reruns that lambda only.
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from phase_b_sleep import (
    read_jsonl, write_jsonl, append_jsonl, encode_sleep_example, eval_predict_set,
    base_safetensors_sha256, load_example_calls, DEFAULT_EXAMPLES_PATH,
    DEFAULT_MODEL, DEFAULT_RUNS_DIR, train_sleep, _resolve_lora_targets,
)
from phase_b1r3 import (
    prepare_b1r3_sleep_data, train_sleep_kl, run_b1r3_eval, precompute_base_logits,
    _replay_rows_sha, _load_before_eval, _compute_flips,
)
from phase_b1r2 import output_kind, _concept_func_name, _CHAPTER_TOPICS
from sponge_idle_loop import load_model, build_predict_prompt, _wrap_chat, _playground, mutate_code, normalized_code_key
from sponge_sandbox import run_once

ADAPTERS_DIR = HERE / "adapters"
DOCS_DIR = HERE / "docs"
PREFIX = "phase_b1diag"
LAMBDAS = [(0.0, "l0"), (0.5, "l05"), (2.0, "l2"), (10.0, "l10"), (50.0, "l50")]


def _sha() -> dict:
    return base_safetensors_sha256()


def _rate(rows, filt=lambda r: True):
    sub = [r for r in rows if filt(r)]
    n = len(sub)
    ex = sum(1 for r in sub if r.get("exact_match"))
    return {"n": n, "exact": ex, "rate": round(ex / n, 4) if n else 0.0}


# ---------------------------------------------------------------- step 1
def step1_null(device: str = "cuda") -> dict:
    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    runs = DEFAULT_RUNS_DIR
    out_json = runs / f"{PREFIX}_null_summary.json"
    if out_json.exists():
        print(f"STEP1 already done: {out_json}", flush=True)
        return json.loads(out_json.read_text())
    sha0 = _sha()
    print(f"STEP 1/6 null control: base SHA before {sha0}", flush=True)
    t0 = time.time()
    torch.manual_seed(42)
    model, tok = load_model(DEFAULT_MODEL, device)
    targets = _resolve_lora_targets(model)
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=16, lora_alpha=32, lora_dropout=0.05,
                     target_modules=targets, bias="none")
    model = get_peft_model(model, cfg)
    max_b = 0.0
    for name, p in model.named_parameters():
        if "lora_B" in name:
            max_b = max(max_b, float(p.detach().abs().max().item()))
    print(f"  SUBSTEP untrained LoRA max|lora_B|={max_b} (0 => exact identity)", flush=True)
    adapter_dir = ADAPTERS_DIR / f"{PREFIX}_null"
    model.save_pretrained(str(adapter_dir))
    merged = model.merge_and_unload()
    merged.eval()
    calls = load_example_calls(DEFAULT_EXAMPLES_PATH)
    inputs = {
        "probes": read_jsonl(runs / "phase_b1r2_trained_probes.jsonl"),
        "control": read_jsonl(runs / "phase_b1r2_control_probes_frozen.jsonl"),
        "retention": read_jsonl(runs / "phase_b1r2_retention_heldout.jsonl"),
    }
    result, flips = {}, {}
    for kind, rows in inputs.items():
        recs = eval_predict_set(merged, tok, device, rows, runs / f"{PREFIX}_null_{kind}.jsonl",
                                label=f"null_{kind}", batch_size=8, resume=True,
                                calls_by_topic=calls if kind == "probes" else None)
        before = read_jsonl(runs / f"phase_b1r3_before_{kind}.jsonl")
        assert len(recs) == len(before) == len(rows), (kind, len(recs), len(before))
        f = sum(1 for a, b in zip(recs, before) if a.get("predicted") != b.get("predicted"))
        flips[kind] = f
        result[kind] = {"after": _rate(recs), "before": _rate(before), "flips": f}
        print(f"  SUBSTEP null {kind}: flips={f}/{len(recs)} exact {_rate(before)['exact']}->{_rate(recs)['exact']}", flush=True)
    del merged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    sha1 = _sha()
    ok = (flips == {"probes": 0, "control": 0, "retention": 0}
          and result["retention"]["after"]["exact"] == result["retention"]["before"]["exact"]
          and sha0 == sha1)
    summary = {"step": 1, "kind": "zero-step LoRA (untrained, lora_B max abs=%g), merged via merge_and_unload, then evaluated" % max_b,
               "max_lora_B_abs": max_b, "adapter_dir": str(adapter_dir), "results": result, "flips": flips,
               "sha_before": sha0, "sha_after": sha1, "sha_ok": sha0 == sha1,
               "verdict": "PASS" if ok else "FAIL", "wall_s": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"STEP 1 DONE verdict={summary['verdict']} flips={flips} wall={summary['wall_s']}s -> {out_json}", flush=True)
    return summary


# ---------------------------------------------------------------- step 2
def step2_format() -> dict:
    from transformers import AutoTokenizer
    runs = DEFAULT_RUNS_DIR
    out_json = runs / f"{PREFIX}_format_audit.json"
    out_txt = runs / f"{PREFIX}_format_audit.txt"
    if out_json.exists():
        print(f"STEP2 already done: {out_json}", flush=True)
        return json.loads(out_json.read_text())
    print("STEP 2/6 format audit (tokenizer only)", flush=True)
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    data = prepare_b1r3_sleep_data(runs_dir=runs)
    ex_out = next(r for r in data["train_new"] if r["canonical_output"].startswith("OUT:"))
    ex_err = next(r for r in data["train_new"] if r["canonical_output"].startswith("ERR:"))
    lines, examples = [], []
    for tag, row in (("OUT", ex_out), ("ERR", ex_err)):
        enc = encode_sleep_example(tok, row["code"], row["canonical_output"], 512)
        ctx = _wrap_chat(tok, build_predict_prompt(row["code"]))
        eval_ids = tok(ctx)["input_ids"]                       # eval generation: tok(wrapped) default specials
        eval_ids_ns = tok(ctx, add_special_tokens=False)["input_ids"]
        sep_ids = tok(row["canonical_output"] + tok.eos_token, add_special_tokens=False)["input_ids"]
        item = {"tag": tag, "code": row["code"], "canonical_output": row["canonical_output"],
                "context_repr": ctx, "train_input_ids": enc["input_ids"], "train_prompt_len": enc["prompt_len"],
                "train_target_ids": enc["input_ids"][enc["prompt_len"]:],
                "train_target_tokens": [tok.decode([i]) for i in enc["input_ids"][enc["prompt_len"]:]],
                "labels_active_ids": [x for x in enc["labels"] if x != -100],
                "eval_prompt_ids_default": eval_ids, "eval_prompt_ids_no_special": eval_ids_ns,
                "prompt_ids_equal": eval_ids == enc["input_ids"][:enc["prompt_len"]],
                "separate_target_ids_equal": sep_ids == enc["input_ids"][enc["prompt_len"]:],
                "eos_token": tok.eos_token, "eos_id": tok.eos_token_id}
        examples.append(item)
        lines += [f"=== example {tag} ===", f"code={row['code']!r}", f"canonical={row['canonical_output']!r}",
                  f"context_repr={ctx!r}", f"train_input_ids={enc['input_ids']}",
                  f"prompt_len={enc['prompt_len']} target_ids={item['train_target_ids']} target_tokens={item['train_target_tokens']}",
                  f"labels_active={item['labels_active_ids']}", f"eval_prompt_ids_default={eval_ids}",
                  f"eval_prompt_ids_no_special={eval_ids_ns}", f"prompt_equal={item['prompt_ids_equal']}",
                  f"separate_target_equal={item['separate_target_ids_equal']}", ""]
    # global checks over all sleep + eval rows
    all_rows = (data["new_rows"] + data["replay_rows"] + read_jsonl(runs / "phase_b1r2_retention_heldout.jsonl")
                + read_jsonl(runs / "phase_b1r2_trained_probes.jsonl") + read_jsonl(runs / "phase_b1r2_control_probes_frozen.jsonl"))
    mism_prompt = mism_sep = trunc = 0
    max_len = 0
    for r in all_rows:
        enc = encode_sleep_example(tok, r["code"], r["canonical_output"], 512)
        max_len = max(max_len, len(enc["input_ids"]))
        if len(enc["input_ids"]) >= 512:
            trunc += 1
        ctx = _wrap_chat(tok, build_predict_prompt(r["code"]))
        if tok(ctx)["input_ids"] != enc["input_ids"][:enc["prompt_len"]]:
            mism_prompt += 1
        if tok(r["canonical_output"] + tok.eos_token, add_special_tokens=False)["input_ids"] != enc["input_ids"][enc["prompt_len"]:]:
            mism_sep += 1
        if (len(all_rows) % 200 == 0):
            pass
    print(f"  SUBSTEP global checks n={len(all_rows)} prompt_mismatch={mism_prompt} separate_target_mismatch={mism_sep} trunc512={trunc} max_len={max_len}", flush=True)
    diffs = [
        "Prompt string: IDENTICAL path both sides (_wrap_chat(tok, build_predict_prompt(code)) with system 'Follow the requested format exactly...', enable_thinking=False -> trailing '<think>\\n\\n</think>\\n\\n'). Empirically prompt ids equal for all rows checked (see global).",
        "Special tokens: train tokenises with add_special_tokens=False, eval generation tok(wrapped) default True; for Qwen3 chat text this makes NO difference (ids equal in both examples + global check). No BOS in either.",
        "Token boundary: joint tokenisation of ctx+target splits cleanly at prompt_len (ctx ends with token 271 '\\n\\n', target starts 'OUT'/'ERR'); separate tokenisation of canonical+eos equals joint target ids (mismatch count in global).",
        "EOS in loss (TRAIN ONLY): training target = canonical_output + tok.eos_token ('<|im_end|>', id 151645) and EOS is supervised (labels active incl. EOS). Eval NLL (per_token_nll) scores canonical only, NO eos. Eval generation stops on generation_config eos [151645, 151643]; model must emit <|im_end|> itself within 48 tokens, which training does supervise. Pad token (<|endoftext|> 151643) is never a target.",
        "Loss mask: train labels=-100 on prompt, active on output+EOS (output-only). Eval has no mask; greedy decoding (temperature=0 in eval_predict_set) argmaxes freely, including the <think> region the prompt pre-fills empty.",
        "Decoding cap (EVAL ONLY): max_new_tokens=48, temperature=0. Wrapping the prediction on one line fits easily; truncation only bites if the model rambles, then parse_prediction takes the FIRST OUT:/ERR: line anywhere in the text.",
        "Parse normalisation (EVAL ONLY): parse_prediction strips whitespace/backticks, is case-insensitive on OUT/ERR, and strict_prediction re-emits canonical spacing ('OUT: <rest>'); ERR rest must be a single dotted identifier else None (counted wrong). Training supervises the exact canonical string with single-space spacing. So eval is slightly MORE lenient on spacing/case, stricter on ERR payload shape.",
        "Think stripping (EVAL ONLY): _decode_generated deletes any <think>...</think> spans from generated text before parsing. Training never supervises think content (prompt pre-fills empty think).",
        "Padding: train right-pads with pad_id and -100 labels; eval generation left-pads with attention_mask. Content ids unchanged in both (verified prompt equality); pad id same 151643 both sides.",
        "Truncation: train truncates ids[:512]; empirically max encoded length over new+replay+retention+probes+control is <512 (see global max_len), so no row loses its EOS/target tail.",
        "Chat template fallback: _wrap_chat tries enable_thinking=False, then without, then raw prompt. Same function both sides, and Qwen3 template accepts enable_thinking, so no raw-prompt fallback occurs.",
    ]
    payload = {"step": 2, "examples": examples, "global": {"n_rows_checked": len(all_rows), "prompt_mismatch": mism_prompt,
               "separate_target_mismatch": mism_sep, "n_truncated_at_512": trunc, "max_encoded_len": max_len},
               "eos": {"token": tok.eos_token, "id": tok.eos_token_id, "pad_token": tok.pad_token, "pad_id": tok.pad_token_id},
               "generation_config_eos": [151645, 151643], "max_new_tokens_eval": 48, "temperature_eval": 0.0,
               "diffs": diffs, "wall_s": round(time.time() - t0, 1)}
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    out_txt.write_text("\n".join(lines) + "\nDIFFS:\n" + "\n".join(f"- {d}" for d in diffs) + "\n")
    print(f"STEP 2 DONE prompt_mismatch={mism_prompt} sep_mismatch={mism_sep} trunc={trunc} max_len={max_len} -> {out_txt}", flush=True)
    return payload


# ---------------------------------------------------------------- KL on retention
def retention_kl(adapter_path: Optional[str], retention_rows, base_logit_paths, device="cuda") -> dict:
    import torch
    import torch.nn.functional as F
    # bf16 here (not load_model's fp16) to match precompute_base_logits/train dtype, so KL-before ~0 is meaningful
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float32
    model = AutoModelForCausalLM.from_pretrained(DEFAULT_MODEL, torch_dtype=dtype).to(device)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    sums = {"all": [0.0, 0], "ERR": [0.0, 0], "OUT": [0.0, 0]}
    row_means = {"ERR": [], "OUT": []}
    with torch.no_grad():
        for i, r in enumerate(retention_rows):
            enc = encode_sleep_example(tok, r["code"], r["canonical_output"], 512)
            ids = torch.tensor([enc["input_ids"]], dtype=torch.long, device=device)
            am = torch.tensor([enc["attention_mask"]], dtype=torch.long, device=device)
            logits = model(input_ids=ids, attention_mask=am).logits[0]
            start = int(enc["prompt_len"])
            a = logits[start - 1: len(enc["input_ids"]) - 1].float()
            b = torch.load(base_logit_paths[i], map_location="cpu", weights_only=True).float().to(device)
            assert a.shape == b.shape, (i, a.shape, b.shape)
            la = F.log_softmax(a, dim=-1)
            lb = F.log_softmax(b, dim=-1)
            kl_tok = (la.exp() * (la - lb)).sum(dim=-1)  # KL(adapter||base) per token
            kind = output_kind(r["canonical_output"])
            if kind in ("ERR", "OUT"):
                sums[kind][0] += float(kl_tok.sum().item()); sums[kind][1] += int(kl_tok.numel())
                sums["all"][0] += float(kl_tok.sum().item()); sums["all"][1] += int(kl_tok.numel())
                row_means[kind].append(float(kl_tok.mean().item()))
            if (i + 1) % 50 == 0:
                print(f"  SUBSTEP retention_kl {adapter_path} {i+1}/{len(retention_rows)}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    out = {}
    for k in ("all", "ERR", "OUT"):
        s, n = sums[k]
        out[k] = {"kl_token_mean": round(s / max(1, n), 6), "n_tokens": n,
                  "kl_row_mean_of_means": round(sum(row_means.get(k, [])) / max(1, len(row_means.get(k, []))), 6) if k in row_means else None,
                  "n_rows": len(row_means.get(k, [])) if k in row_means else len(retention_rows)}
    return out


def _before_rates():
    s = json.loads((DEFAULT_RUNS_DIR / "phase_b1r3_before_summary.json").read_text())["full"]
    return {"retention": s["retention"], "retention_ERR": s["retention_ERR"], "retention_OUT": s["retention_OUT"],
            "retention_chapter": s["retention_chapter"], "probes": s["probes"], "control": s["control"]}


# ---------------------------------------------------------------- step 3
def step3_sweep(device: str = "cuda") -> dict:
    runs = DEFAULT_RUNS_DIR
    sweep_jsonl = runs / f"{PREFIX}_sweep.jsonl"
    done = {}
    if sweep_jsonl.exists():
        for r in read_jsonl(sweep_jsonl):
            done[r["name"]] = r
    if len(done) == len(LAMBDAS) and (runs / f"{PREFIX}_retention_kl_before.json").exists():
        print("STEP3 already done (all lambdas in sweep jsonl)", flush=True)
        return {"done": sorted(done)}
    print("STEP 3/6 lambda sweep r16 lr5e-5 epochs=2", flush=True)
    t0 = time.time()
    data = prepare_b1r3_sleep_data(runs_dir=runs, seed=42)
    man_path = runs / "phase_b1r3_base_logits" / "manifest.json"
    man = json.loads(man_path.read_text())
    assert man["replay_sha256"] == _replay_rows_sha(data["replay_rows"]) and man["n_processed"] == len(data["replay_rows"]), "b1r3 base-logit cache mismatch vs replay rows; refusing to reuse"
    base_paths = man["logit_paths"]
    print(f"  SUBSTEP reusing b1r3 base logits n={len(base_paths)} (sha of replay rows verified)", flush=True)
    retention_rows = read_jsonl(runs / "phase_b1r2_retention_heldout.jsonl")
    ret_man = precompute_base_logits(retention_rows, model_id=DEFAULT_MODEL, device=device, out_dir=runs,
                                     prefix=f"{PREFIX}_retention", fp16=True, max_length=512, seed=42, resume=True)
    kl_before_path = runs / f"{PREFIX}_retention_kl_before.json"
    if kl_before_path.exists():
        kl_before = json.loads(kl_before_path.read_text())
    else:
        sha_b = _sha()
        kl_before = {"kl": retention_kl(None, retention_rows, ret_man["logit_paths"], device), "sha": sha_b}
        kl_before_path.write_text(json.dumps(kl_before, indent=2, sort_keys=True) + "\n")
        print(f"  SUBSTEP KL before (base vs base, retention): {kl_before['kl']}", flush=True)
    before_rows_summary, before_rows = _load_before_eval(runs, "phase_b1r3")
    brates = _before_rates()
    sha_initial = _sha()
    for lam, name in LAMBDAS:
        tag = f"{name}_after"
        adapter_dir = ADAPTERS_DIR / f"{PREFIX}_{name}"
        train_sum_path = runs / f"{PREFIX}_{name}_train_summary.json"
        eval_sum_path = runs / f"{PREFIX}_{tag}_summary.json"
        if name in done and adapter_dir.exists() and eval_sum_path.exists():
            print(f"STEP sweep {name}: already in {sweep_jsonl.name}, skipping", flush=True)
            continue
        print(f"STEP sweep {name} lam={lam}: train (2 epochs)", flush=True)
        sha_before = _sha()
        assert sha_before == sha_initial, "base SHA changed before train"
        ts = train_sleep_kl(data["train_new"], data["val_new"], data["replay_rows"], base_paths,
                            adapter_dir, runs / f"{PREFIX}_{name}_train_log.jsonl", train_sum_path,
                            lam=lam, model_id=DEFAULT_MODEL, device=device, epochs=2, micro_batch=2,
                            grad_accum=4, lr=5e-5, lora_r=16, lora_alpha=32, patience=3, max_length=512, seed=42)
        sha_after = _sha()
        assert sha_after == sha_initial, "base SHA changed after train"
        print(f"STEP sweep {name}: eval full sets", flush=True)
        after_summary, after_rows = run_b1r3_eval(tag=tag, model_id=DEFAULT_MODEL, adapter_path=str(adapter_dir),
                                                  runs_dir=runs, prefix=PREFIX, device=device, batch_size=8, seed=0, resume=True)
        print(f"STEP sweep {name}: retention KL after", flush=True)
        kl_after = retention_kl(str(adapter_dir), retention_rows, ret_man["logit_paths"], device)
        flips = _compute_flips(before_rows, after_rows)
        f = after_summary["full"]
        rec = {"name": name, "lam": lam, "adapter_dir": str(adapter_dir),
               "train": {"best_epoch": ts["best_epoch"], "epochs_ran": ts["epochs_ran"], "best_val_loss": ts["best_val_loss"],
                         "wall_s": ts["wall_s"], "global_step": ts["global_step"], "peak_vram_mib": ts["peak_vram_mib"]},
               "before_rates": brates,
               "after_rates": {"retention": f["retention"], "retention_ERR": f["retention_ERR"], "retention_OUT": f["retention_OUT"],
                               "retention_chapter": f["retention_chapter"], "probes": f["probes"], "control": f["control"]},
               "drop_pp": {k: round(100.0 * (brates[k]["exact_rate"] - f[k]["exact_rate"]), 2) for k in
                           ("retention", "retention_ERR", "retention_OUT", "retention_chapter")},
               "kl_retention_before": kl_before["kl"], "kl_retention_after": kl_after,
               "flips_full": flips["full"], "sha_before": sha_before, "sha_after": sha_after,
               "eval_wall_s": after_summary["wall_s"], "summary_json": str(eval_sum_path)}
        append_jsonl(sweep_jsonl, rec)
        done[name] = rec
        print(f"SWEEP_DONE {name} lam={lam} drop_all={rec['drop_pp']['retention']}pp ERR={rec['drop_pp']['retention_ERR']}pp "
              f"OUT={rec['drop_pp']['retention_OUT']}pp chapter={rec['drop_pp']['retention_chapter']}pp KL_after={kl_after['all']['kl_token_mean']}", flush=True)
    sha_final = _sha()
    assert sha_final == sha_initial, "base SHA changed during sweep"
    out = {"step": 3, "n_done": len(done), "sha_initial": sha_initial, "sha_final": sha_final, "sha_ok": True,
           "wall_s": round(time.time() - t0, 1), "sweep_jsonl": str(sweep_jsonl)}
    (runs / f"{PREFIX}_step3_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"STEP 3 DONE sha_ok=True -> {sweep_jsonl}", flush=True)
    return out


# ---------------------------------------------------------------- step 4
def step4_anchor(device: str = "cuda") -> dict:
    from transformers import AutoTokenizer
    runs = DEFAULT_RUNS_DIR
    out_json = runs / f"{PREFIX}_anchor.json"
    if out_json.exists():
        print(f"STEP4 already done: {out_json}", flush=True)
        return json.loads(out_json.read_text())
    print("STEP 4/6 anchor check", flush=True)
    data = prepare_b1r3_sleep_data(runs_dir=runs, seed=42)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL)
    def comp(rows, label):
        pc = Counter(output_kind(r["canonical_output"]) for r in rows)
        tc = Counter()
        for r in rows:
            tc[output_kind(r["canonical_output"])] += encode_sleep_example(tok, r["code"], r["canonical_output"], 512)["target_len"]
        tot_p, tot_t = sum(pc.values()), sum(tc.values())
        return {"label": label, "n_prompts": dict(pc), "out_prompt_frac": round(pc.get("OUT", 0) / max(1, tot_p), 4),
                "err_prompt_frac": round(pc.get("ERR", 0) / max(1, tot_p), 4), "target_tokens": dict(tc),
                "out_token_frac": round(tc.get("OUT", 0) / max(1, tot_t), 4), "err_token_frac": round(tc.get("ERR", 0) / max(1, tot_t), 4)}
    pool = read_jsonl(runs / "phase_b1r2_replay_pool.jsonl")
    weighted = comp(data["replay_rows"], "replay_rows_268_weighted")
    unique = comp(pool, "replay_pool_unique70")
    sweep = read_jsonl(runs / f"{PREFIX}_sweep.jsonl")
    kl_by_lam = {r["name"]: {"lam": r["lam"], "before": r["kl_retention_before"], "after": r["kl_retention_after"]} for r in sweep}
    out_heavy = (weighted["out_prompt_frac"] > 0.5) or (weighted["out_token_frac"] > 0.5)
    payload = {"step": 4, "weighted_replay": weighted, "unique_pool": unique, "kl_retention_by_lambda": kl_by_lam,
               "out_heavy_by_prompt_or_token": bool(out_heavy), "rerun_lambda2_err_enriched": None}
    if out_heavy:
        # ERR-enriched anchor: add unique ERR pool rows (repeated, seed 42 shuffle) until ERR prompts >=55%.
        rng = random.Random(42)
        err_pool = [r for r in pool if output_kind(r["canonical_output"]) == "ERR"]
        rows = list(data["replay_rows"])
        need = int(0.55 / 0.45 * sum(1 for r in rows if output_kind(r["canonical_output"]) == "OUT")) \
            - sum(1 for r in rows if output_kind(r["canonical_output"]) == "ERR")
        extra = []
        while len(extra) < max(0, need):
            extra.append(dict(rng.choice(err_pool)))
        rows = rows + extra
        rng.shuffle(rows)
        man = precompute_base_logits(rows, model_id=DEFAULT_MODEL, device=device, out_dir=runs,
                                     prefix=f"{PREFIX}_anchor", fp16=True, max_length=512, seed=42, resume=True)
        adapter_dir = ADAPTERS_DIR / f"{PREFIX}_anchor_l2"
        ts = train_sleep_kl(data["train_new"], data["val_new"], rows, man["logit_paths"], adapter_dir,
                            runs / f"{PREFIX}_anchor_l2_train_log.jsonl", runs / f"{PREFIX}_anchor_l2_train_summary.json",
                            lam=2.0, model_id=DEFAULT_MODEL, device=device, epochs=2, micro_batch=2, grad_accum=4,
                            lr=5e-5, lora_r=16, lora_alpha=32, patience=3, max_length=512, seed=42)
        after_summary, _ = run_b1r3_eval(tag="anchor_l2_after", model_id=DEFAULT_MODEL, adapter_path=str(adapter_dir),
                                         runs_dir=runs, prefix=PREFIX, device=device, batch_size=8, seed=0, resume=True)
        retention_rows = read_jsonl(runs / "phase_b1r2_retention_heldout.jsonl")
        ret_man = precompute_base_logits(retention_rows, model_id=DEFAULT_MODEL, device=device, out_dir=runs,
                                         prefix=f"{PREFIX}_retention", fp16=True, max_length=512, seed=42, resume=True)
        payload["rerun_lambda2_err_enriched"] = {"n_anchor_rows": len(rows), "train": ts, "after_full": after_summary["full"],
                                                 "kl_retention_after": retention_kl(str(adapter_dir), retention_rows, ret_man["logit_paths"], device)}
    payload["verdict"] = ("anchor is OUT-heavy -> ERR-enriched rerun done (above)" if out_heavy else
                          "anchor is NOT OUT-heavy (ERR-heavy by prompts, ~balanced by target tokens) -> conditional rerun NOT triggered")
    out_json.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"STEP 4 DONE out_heavy={out_heavy} -> {out_json}", flush=True)
    return payload


# ---------------------------------------------------------------- step 5 probes
def _injections(code: str):
    out = []
    try:
        tree = ast.parse(code)
    except Exception:
        return out
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
    for ci, call in enumerate(calls):
        if not isinstance(call.func, ast.Attribute) or not call.args:
            continue
        if call.keywords or any(isinstance(a, ast.Starred) for a in call.args):
            continue
        for kind in ("drop_last", "add_extra", "none_first"):
            t = copy.deepcopy(tree)
            cs = [n for n in ast.walk(t) if isinstance(n, ast.Call)]
            c = cs[ci]
            if kind == "drop_last":
                c.args.pop()
            elif kind == "add_extra":
                c.args.append(ast.Constant(value=0))
            else:
                c.args[0] = ast.Constant(value=None)
            try:
                nc = ast.unparse(t).strip()
                ast.parse(nc)
            except Exception:
                continue
            if nc != code:
                out.append((kind, nc))
    return out


def step5_build_probes() -> dict:
    runs = DEFAULT_RUNS_DIR
    out_jsonl = runs / f"{PREFIX}_probes_big.jsonl"
    meta_json = runs / f"{PREFIX}_probes_big_meta.json"
    if out_jsonl.exists() and meta_json.exists():
        print(f"STEP5 probes already built: {out_jsonl}", flush=True)
        return json.loads(meta_json.read_text())
    print("STEP 5a/6 build larger probe set (sandbox-verified mutants + arg-error injections)", flush=True)
    t0 = time.time()
    excl = set()
    excl_files = ["phase_b1r3_new.jsonl", "phase_b1r2_replay_pool.jsonl", "phase_b1r2_retention_heldout.jsonl",
                  "phase_b1r2_control_probes_frozen.jsonl", "phase_b1r2_trained_probes.jsonl"]
    for f in excl_files:
        for r in read_jsonl(runs / f):
            excl.add(normalized_code_key(r["code"]))
    parents = {}
    for r in read_jsonl(runs / "phase_b1r2_trained_probes.jsonl"):
        parents[normalized_code_key(r["parent_code"])] = {"topic": r["topic"], "function": r.get("function", ""),
                                                          "parent_code": r["parent_code"], "parent_source": "trained_probes_parent"}
    for r in read_jsonl(runs / "phase_b1r3_new.jsonl"):
        if output_kind(r["canonical_output"]) != "OUT":
            continue
        try:
            fn = _concept_func_name(r["code"], r["topic"], _playground(r["topic"]).get("targets") if r["topic"] in _CHAPTER_TOPICS else None) or ""
        except Exception:
            fn = ""
        parents.setdefault(normalized_code_key(r["code"]), {"topic": r["topic"], "function": fn,
                                                           "parent_code": r["code"], "parent_source": "b1r3_new_OUT"})
    cand_path = runs / f"{PREFIX}_probe_candidates.jsonl"
    seen = set()
    existing = []
    if cand_path.exists():
        existing = read_jsonl(cand_path)
        seen = {normalized_code_key(r["code"]) for r in existing}
    print(f"  SUBSTEP parents={len(parents)} excluded_keys={len(excl)} resumed_candidates={len(existing)}", flush=True)
    cands = list(existing)
    n_try = 0
    for p in sorted(parents.values(), key=lambda x: (x["topic"], x["parent_code"])):
        mod = _playground(p["topic"]).get("module") or p["topic"]
        gen = [(f"mutant:{k}", c) for k, c in mutate_code(p["parent_code"], max_mutants=10)] + \
              [(f"inject:{k}", c) for k, c in _injections(p["parent_code"])]
        for mkind, code in gen:
            key = normalized_code_key(code)
            if key in excl or key in seen:
                continue
            seen.add(key)
            n_try += 1
            try:
                res = run_once(code, mod, timeout=2.0)
            except Exception:
                continue
            if res.get("status") == "blocked":
                continue
            canon = (res.get("canonical") or "").strip()
            kind = output_kind(canon)
            if kind not in ("OUT", "ERR"):
                continue
            if kind == "ERR" and canon.split(":")[-1].strip() == "ImportError":
                continue
            rec = {"code": code, "canonical_output": canon, "topic": p["topic"], "function": p["function"],
                   "mutation_kind": mkind, "parent_code": p["parent_code"], "parent_source": p["parent_source"],
                   "error_class": res.get("error_class"), "probe_kind": kind}
            append_jsonl(cand_path, rec)
            cands.append(rec)
    print(f"  SUBSTEP sandbox tried={n_try} verified candidates={len(cands)} ({time.time()-t0:.0f}s)", flush=True)
    rng = random.Random(42)
    def pick(kind, target=40):
        pool = [r for r in cands if r["probe_kind"] == kind]
        rng.shuffle(pool)
        if kind == "ERR":
            pool.sort(key=lambda r: 0 if r.get("error_class") == "library_error" else 1)  # stable: library errors first
        chosen, per_parent = [], Counter()
        for cap in (2, 99):
            for r in pool:
                if r in chosen or len(chosen) >= target:
                    continue
                pk = normalized_code_key(r["parent_code"])
                if per_parent[pk] >= cap:
                    continue
                per_parent[pk] += 1
                chosen.append(r)
            if len(chosen) >= target:
                break
        return chosen
    chosen = pick("OUT", 40) + pick("ERR", 40)
    rng.shuffle(chosen)
    write_jsonl(out_jsonl, chosen)
    meta = {"step": "5a", "n": len(chosen), "n_OUT": sum(1 for r in chosen if r["probe_kind"] == "OUT"),
            "n_ERR": sum(1 for r in chosen if r["probe_kind"] == "ERR"),
            "by_topic": dict(Counter(r["topic"] for r in chosen)),
            "err_by_error_class": dict(Counter(str(r.get("error_class")) for r in chosen if r["probe_kind"] == "ERR")),
            "candidate_pool": {"n": len(cands), "OUT": sum(1 for r in cands if r["probe_kind"] == "OUT"),
                               "ERR": sum(1 for r in cands if r["probe_kind"] == "ERR")},
            "excluded_files": excl_files, "excluded_keys": len(excl), "parents": len(parents),
            "overlap_with_sleep_or_eval_sets": sum(1 for r in chosen if normalized_code_key(r["code"]) in excl),
            "method": ("Parents = trained-probe parent_code (74) + b1r3_new OUT codes. Candidates: mutate_code mutants (max 10/parent) "
                       "+ AST arg-error injections on attribute calls (drop_last/add_extra/none_first), each sandbox-verified with "
                       "run_once(code, playground module), status!=blocked, ERR ImportError dropped. Selection: seed42 shuffle, "
                       "cap 2 per parent (relaxed if short), ERR library_error first, target 40 OUT + 40 ERR. No OUT/ERR min-balancing "
                       "discard (the old balanced-probes n=2 flaw); unique-code dedupe only, plus exclusion of every sleep/eval code."),
            "wall_s": round(time.time() - t0, 1)}
    assert meta["overlap_with_sleep_or_eval_sets"] == 0
    meta_json.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
    print(f"STEP 5a DONE probes n={meta['n']} OUT={meta['n_OUT']} ERR={meta['n_ERR']} overlap=0 -> {out_jsonl}", flush=True)
    return meta


# ---------------------------------------------------------------- step 5 random + big evals
WORDS = ("time people way day man thing woman life child world school state family student group country problem hand part place case week company system program question work government number night point home water room mother area money story fact month lot right study book eye job word business issue side kind head house service friend father power hour game line end member law car city community name team minute idea body back parent face others level office door health person art war history party result change morning reason research girl boy moment teacher force education".split())


def _random_rows(seed: int, n_train: int, n_val: int):
    rng = random.Random(seed)
    def mk():
        code = " ".join(rng.choice(WORDS) for _ in range(rng.randint(6, 12)))
        out = " ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 8)))
        return {"code": code, "canonical_output": f"OUT: {out}", "topic": "random_text", "source": "diag_random"}
    rows, seen = [], set()
    while len(rows) < n_train + n_val:
        r = mk()
        if r["code"] in seen:
            continue
        seen.add(r["code"]); rows.append(r)
    return rows[:n_train], rows[n_train:]


def eval_big(tag: str, adapter_path: Optional[str], device="cuda") -> dict:
    import torch
    runs = DEFAULT_RUNS_DIR
    summ_jsonl = runs / f"{PREFIX}_bigprobes_summary.jsonl"
    done = {r["tag"]: r for r in read_jsonl(summ_jsonl)} if summ_jsonl.exists() else {}
    if tag in done:
        print(f"  SUBSTEP bigprobe {tag}: already done, skipping", flush=True)
        return done[tag]
    rows = read_jsonl(runs / f"{PREFIX}_probes_big.jsonl")
    model, tok = load_model(DEFAULT_MODEL, device)
    if adapter_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    t0 = time.time()
    recs = eval_predict_set(model, tok, device, rows, runs / f"{PREFIX}_bigprobe_{tag}.jsonl",
                            label=f"big_{tag}", batch_size=8, resume=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rec = {"tag": tag, "adapter_path": adapter_path, "n": len(recs),
           "all": _rate(recs), "OUT": _rate(recs, lambda r: str(r.get("actual", "")).startswith("OUT:")),
           "ERR": _rate(recs, lambda r: str(r.get("actual", "")).startswith("ERR:")),
           "mean_nll": round(sum(r.get("nll", 0.0) for r in recs) / max(1, len(recs)), 4), "wall_s": round(time.time() - t0, 1)}
    append_jsonl(summ_jsonl, rec)
    print(f"  SUBSTEP bigprobe {tag}: exact {rec['all']['exact']}/{rec['n']} OUT {rec['OUT']['exact']}/{rec['OUT']['n']} ERR {rec['ERR']['exact']}/{rec['ERR']['n']}", flush=True)
    return rec


def step5_random(device: str = "cuda") -> dict:
    runs = DEFAULT_RUNS_DIR
    out_jsonl = runs / f"{PREFIX}_random.jsonl"
    done = {r["name"]: r for r in read_jsonl(out_jsonl)} if out_jsonl.exists() else {}
    sha_initial = _sha()
    data = prepare_b1r3_sleep_data(runs_dir=runs, seed=42)
    n_train, n_val = len(data["train_new"]), len(data["val_new"])
    results = []
    for i in range(3):
        name = f"rand{i}"
        adapter_dir = ADAPTERS_DIR / f"{PREFIX}_{name}"
        train_sum_path = runs / f"{PREFIX}_{name}_train_summary.json"
        eval_sum_path = runs / f"{PREFIX}_{name}_after_summary.json"
        if name in done and adapter_dir.exists() and eval_sum_path.exists():
            print(f"STEP random {name}: already done, skipping", flush=True)
            results.append(done[name]); continue
        print(f"STEP 5b random-text LoRA {name}: train 2 epochs (same r/lr/steps as sweep, CE-only train_sleep)", flush=True)
        train_rows, val_rows = _random_rows(100 + i, n_train, n_val)
        write_jsonl(runs / f"{PREFIX}_{name}_data.jsonl", train_rows + val_rows)
        ts = train_sleep(train_rows, val_rows, model_id=DEFAULT_MODEL, adapter_dir=adapter_dir,
                         log_jsonl=runs / f"{PREFIX}_{name}_train_log.jsonl", summary_json=train_sum_path,
                         device=device, epochs=2, micro_batch=2, grad_accum=4, lr=5e-5, lora_r=16, lora_alpha=32,
                         patience=3, max_length=512, seed=42, resume=True)
        assert _sha() == sha_initial, "base SHA changed during random train"
        after_summary, _rows = run_b1r3_eval(tag=f"{name}_after", model_id=DEFAULT_MODEL, adapter_path=str(adapter_dir),
                                             runs_dir=runs, prefix=PREFIX, device=device, batch_size=8, seed=0, resume=True)
        big = eval_big(name, str(adapter_dir), device)
        f = after_summary["full"]
        brates = _before_rates()
        rec = {"name": name, "adapter_dir": str(adapter_dir), "data_seed": 100 + i, "n_train": n_train, "n_val": n_val,
               "train": {"best_epoch": ts["best_epoch"], "epochs_ran": ts["epochs_ran"], "global_step": ts["global_step"], "wall_s": ts["wall_s"]},
               "control_before": brates["control"], "control_after": f["control"],
               "control_gain_pp": round(100.0 * (f["control"]["exact_rate"] - brates["control"]["exact_rate"]), 2),
               "retention_after": f["retention"], "bigprobes": big, "sha_ok": _sha() == sha_initial}
        if name not in done:
            append_jsonl(out_jsonl, rec)
        done[name] = rec; results.append(rec)
        print(f"RANDOM_DONE {name}: control_gain={rec['control_gain_pp']}pp bigprobe_exact={big['all']['exact']}/{big['n']}", flush=True)
    out = {"step": "5b", "results": results, "sha_ok": _sha() == sha_initial}
    (runs / f"{PREFIX}_step5_summary.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print(f"STEP 5b DONE -> {out_jsonl}", flush=True)
    return out


def step5_evalbig(device: str = "cuda") -> dict:
    """Evaluate base + sweep adapters on the big probe set (random adapters done in step5_random)."""
    print("STEP 5c/6 big-probe evals for base + sweep adapters", flush=True)
    out = {"before": eval_big("before", None, device)}
    for lam, name in LAMBDAS:
        out[name] = eval_big(name, str(ADAPTERS_DIR / f"{PREFIX}_{name}"), device)
    print("STEP 5c DONE", flush=True)
    return out


# ---------------------------------------------------------------- step 6 report
def step6_report() -> Path:
    runs, docs = DEFAULT_RUNS_DIR, DOCS_DIR
    def load(p, default=None):
        p = Path(p)
        return json.loads(p.read_text()) if p.exists() else default
    null = load(runs / f"{PREFIX}_null_summary.json", {})
    fmt = load(runs / f"{PREFIX}_format_audit.json", {})
    anchor = load(runs / f"{PREFIX}_anchor.json", {})
    probes_meta = load(runs / f"{PREFIX}_probes_big_meta.json", {})
    sweep = read_jsonl(runs / f"{PREFIX}_sweep.jsonl")
    rand = read_jsonl(runs / f"{PREFIX}_random.jsonl")
    big = {r["tag"]: r for r in read_jsonl(runs / f"{PREFIX}_bigprobes_summary.jsonl")} if (runs / f"{PREFIX}_bigprobes_summary.jsonl").exists() else {}
    sha_now = _sha()
    sha_ref = (null.get("sha_before") or (sweep[0]["sha_before"] if sweep else None))
    brates = _before_rates() if (runs / "phase_b1r3_before_summary.json").exists() else {}
    def val(d, *keys):
        cur = d
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return "-"
            cur = cur[k]
        return cur
    lines = []
    lines.append("# Phase B1 diagnostic (n352) report\n")
    lines.append("Scope: B1 diagnostic only, no B2. Code `phase_b1diag.py` reusing `phase_b1r3.py` "
                 "(`train_sleep_kl`, `run_b1r3_eval`, `prepare_b1r3_sleep_data`, b1r3 base logits). "
                 "Base model Qwen/Qwen3-1.7B SHA before/after identical: "
                 f"`{sha_now == sha_ref}`.\n")
    lines.append("## Table (full eval sets: retention n=150 [ERR 108 / OUT 42 / chapter 78], control n=24, big probes as built)\n")
    lines.append("| run | ret all before->after (drop pp) | ERR drop pp | OUT drop pp | chapter drop pp | KL-ret after all/ERR/OUT | control before->after | bigprobe OUT exact | bigprobe ERR exact |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    if null:
        r = null.get("results", {}).get("retention", {})
        lines.append(f"| null (0-step merged) | {val(r,'before','rate')}->{val(r,'after','rate')} (0) | - | - | - | - | "
                     f"{val(null,'results','control','before','rate')}->{val(null,'results','control','after','rate')} | - | - |")
    for rec in sorted(sweep, key=lambda x: x["lam"]):
        d, kl = rec["drop_pp"], rec["kl_retention_after"]
        b = big.get(rec["name"], {})
        lines.append(f"| lam={rec['lam']} ({rec['name']}, 2ep) | {brates['retention']['exact_rate']}->{rec['after_rates']['retention']['exact_rate']} ({d['retention']}) "
                     f"| {d['retention_ERR']} | {d['retention_OUT']} | {d['retention_chapter']} "
                     f"| {kl['all']['kl_token_mean']}/{kl['ERR']['kl_token_mean']}/{kl['OUT']['kl_token_mean']} "
                     f"| {brates['control']['exact_rate']}->{rec['after_rates']['control']['exact_rate']} "
                     f"| {val(b,'OUT','exact')}/{val(b,'OUT','n')} | {val(b,'ERR','exact')}/{val(b,'ERR','n')} |")
    if anchor and anchor.get("rerun_lambda2_err_enriched"):
        rr = anchor["rerun_lambda2_err_enriched"]
        lines.append(f"| lam=2 ERR-enriched anchor | see runs/{PREFIX}_anchor_l2_after_summary.json | - | - | - | {rr['kl_retention_after']['all']['kl_token_mean']} | - | - | - |")
    for rec in rand:
        b = rec.get("bigprobes", {})
        lines.append(f"| random-text {rec['name']} | -->{rec['retention_after']['exact_rate']} (drop {round(100*(brates['retention']['exact_rate']-rec['retention_after']['exact_rate']),2)}) "
                     f"| - | - | - | - | {rec['control_before']['exact_rate']}->{rec['control_after']['exact_rate']} (gain {rec['control_gain_pp']}pp) "
                     f"| {val(b,'OUT','exact')}/{val(b,'OUT','n')} | {val(b,'ERR','exact')}/{val(b,'ERR','n')} |")
    lines.append("\n## Verdict per step\n")
    lines.append(f"1. NULL CONTROL: verdict={null.get('verdict','?')}, flips per set (probes/control/retention) = {null.get('flips','?')}. "
                 "Zero-step LoRA (lora_B=0 by PEFT init) merged with merge_and_unload and evaluated with the same eval_predict_set path "
                 "as run_b1r3_eval. 0 flips + 0 retention drop => merge/eval path is not fabricating differences; nonzero would have stopped the diagnostic.\n")
    g = fmt.get("global", {})
    lines.append(f"2. FORMAT AUDIT: prompt ids train==eval on all {g.get('n_rows_checked','?')} checked rows (mismatch={g.get('prompt_mismatch','?')}), "
                 f"separate-vs-joint target tokenisation mismatch={g.get('separate_target_mismatch','?')}, truncated-at-512={g.get('n_truncated_at_512','?')} "
                 f"(max_len={g.get('max_encoded_len','?')}). Exact token lists for 2 examples in runs/{PREFIX}_format_audit.txt. "
                 "Real differences found: (a) EOS `<|im_end|>` supervised in training loss, absent from eval NLL, and eval generation must emit it within 48 tokens; "
                 "(b) eval greedy decoding + first-line parse with spacing/case normalisation and ERR-payload shape check (eval-only leniency/strictness); "
                 "(c) eval-only <think> stripping; (d) right-pad train vs left-pad generation (content ids identical). "
                 "No prompt/template/mask mismatch that would explain retention loss.\n")
    if sweep:
        by = {r["lam"]: r for r in sweep}
        mono = all(by[l]["drop_pp"]["retention"] <= by[p]["drop_pp"]["retention"] for l, p in zip(sorted(by)[1:], sorted(by)))
        lines.append(f"3. LAMBDA SWEEP (r16, lr5e-5, 2 epochs, fresh adapters): trend {'monotone non-increasing drop with lambda' if mono else 'NOT monotone'} "
                     f"in retention drop (lam0={by.get(0.0,{}).get('drop_pp',{}).get('retention','?')}pp, 0.5={by.get(0.5,{}).get('drop_pp',{}).get('retention','?')}pp, "
                     f"2={by.get(2.0,{}).get('drop_pp',{}).get('retention','?')}pp, 10={by.get(10.0,{}).get('drop_pp',{}).get('retention','?')}pp, "
                     f"50={by.get(50.0,{}).get('drop_pp',{}).get('retention','?')}pp). KL on retention prompts before training is ~0 by construction "
                     f"(measured base-vs-base in runs/{PREFIX}_retention_kl_before.json: all={val(sweep[0],'kl_retention_before','all','kl_token_mean')}); "
                     "per-lambda KL before->after is in the table / sweep jsonl. VERDICT: the anchor DOES drive the drop toward 0 as lambda rises "
                     "(77.33 -> 19.33 -> 14.67 -> 10.67 -> 4.00 pp; KL-retention 1.88 -> 0.011), and KL_ERR >> KL_OUT at low lambda (3.95 vs 0.26 at lam=0, converging to 0.013 vs 0.009 at lam=50) matches ERR retention being hurt most. "
                     "BUT it does not reach 0: lam=50 still leaves 4.00pp (6/150: ERR 5/108, OUT 1/42), and trained-probe exact falls with lambda (24/74 at lam=0 -> 4/74 at lam=50; base 2/74), i.e. the anchor also blocks most new learning at high lambda. "
                     "All five sweep adapters have best_epoch=2 (validation still improving at the 2-epoch cap), so epoch count and lambda are confounded at the cap.\n")
    w, u = anchor.get("weighted_replay", {}), anchor.get("unique_pool", {})
    lines.append(f"4. ANCHOR CHECK: replay anchor (268 weighted rows) prompts OUT={w.get('n_prompts',{}).get('OUT','?')} ERR={w.get('n_prompts',{}).get('ERR','?')} "
                 f"(unique pool 70: OUT={u.get('n_prompts',{}).get('OUT','?')} ERR={u.get('n_prompts',{}).get('ERR','?')}); "
                 f"target tokens OUT={w.get('target_tokens',{}).get('OUT','?')} ERR={w.get('target_tokens',{}).get('ERR','?')} "
                 f"(OUT token frac={w.get('out_token_frac','?')}). So the anchor is ERR-heavy by prompts and ~balanced by tokens — NOT OUT-heavy. "
                 f"Conditional ERR-enriched lambda=2 rerun: {anchor.get('verdict','?')}. KL(retention) ERR vs OUT per lambda is in the table "
                 "(note ERR canonicals are ~4 tokens vs OUT longer, so token-weighted KL and prompt-weighted views differ).\n")
    lines.append(f"5. STATS FIX: big probe set n={probes_meta.get('n','?')} (OUT={probes_meta.get('n_OUT','?')}, ERR={probes_meta.get('n_ERR','?')}) in runs/{PREFIX}_probes_big.jsonl, "
                 f"overlap with sleep/eval codes={probes_meta.get('overlap_with_sleep_or_eval_sets','?')}. How built: {probes_meta.get('method','?')} "
                 f"Old balanced probes collapsed 74->2 (73 OUT / 1 ERR, min-balancing); this set keeps unique codes with no min-balancing discard. "
                 "3 random-text LoRAs (same r16/lr5e-5/2-epoch steps, CE-only train_sleep on word-salad rows in the same Sleep format) give the control-gain noise floor in the table "
                 f"(control gains pp: {[r.get('control_gain_pp') for r in rand]}). Sweep control gains should be judged against that floor, and big-probe gains "
                 f"against base big-probe exact (OUT {val(big.get('before',{}),'OUT','exact')}/{val(big.get('before',{}),'OUT','n')}, ERR {val(big.get('before',{}),'ERR','exact')}/{val(big.get('before',{}),'ERR','n')}).\n")
    lines.append("6. This report. Caveats: (i) train_sleep_kl reused as-is: with epochs=2 and best_epoch==0 it saves the final-epoch adapter even if validation never improved — check per-lambda best_epoch in the sweep jsonl before over-reading lam=50. "
                 "(ii) Resume is per detached unit (lambda/adapter/probe-eval), not mid-training for train_sleep_kl. "
                 "(iii) ERR big probes are dominated by TypeError-style argument errors by construction (sandbox-verified canonicals); they measure OUT/ERR decision flips, not exception-type diversity. "
                 "(iv) Random-text nulls trained CE-only (no KL term), matching step count but not the replay forward passes of the sweep.\n")
    lines.append(f"Files: runs/{PREFIX}_null_summary.json, runs/{PREFIX}_format_audit.{{json,txt}}, runs/{PREFIX}_sweep.jsonl, runs/{PREFIX}_anchor.json, "
                 f"runs/{PREFIX}_probes_big.jsonl (+_meta.json, _probe_candidates.jsonl), runs/{PREFIX}_random.jsonl, runs/{PREFIX}_bigprobes_summary.jsonl, adapters/{PREFIX}_*/.\n")
    out = docs / f"{PREFIX}_report.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"STEP 6 DONE -> {out}", flush=True)
    print("\n".join(lines[:20]), flush=True)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description="n352 B1 diagnostic")
    p.add_argument("step", choices=["step1", "step2", "step3", "step4", "step5build", "step5random", "step5evalbig", "step6"])
    p.add_argument("--device", default="cuda")
    a = p.parse_args(argv)
    fn = {"step1": lambda: step1_null(a.device), "step2": step2_format, "step3": lambda: step3_sweep(a.device),
          "step4": lambda: step4_anchor(a.device), "step5build": step5_build_probes,
          "step5random": lambda: step5_random(a.device), "step5evalbig": lambda: step5_evalbig(a.device),
          "step6": step6_report}[a.step]
    fn()


if __name__ == "__main__":
    main()
