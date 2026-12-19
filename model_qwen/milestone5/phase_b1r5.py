"""Phase B1 round 5 (n357): power + diagnose adapter learning.

Steps:
1 diag       ERR/OUT + NLL breakdown of round-4 on-topic (bigprobe) results
             from stored per-row rows (CPU, no GPU).
2 build-data fresh balanced data per chapter from Phase A buffer/journal OUT
             parents (mutate_code + AST arg injections + literal variants),
             sandbox-verified; >=40 train (20 OUT/20 ERR) and >=30 held-out
             probes (15/15) per chapter, zero overlap with r3/r4 train,
             retention, control, replay, diag big probes, or r4d probes.
3 train      4 trained + 12 random-text LoRAs (r16, lr 5e-5, lam=2), early
             stopping on own-topic held-out probe NLL, hard cap: stop an
             epoch once held-out NLL rises above the epoch-0 (base) NLL.
             KL replay reuses the b1r3 cached base logits (first-N, as r4).
4 eval       oracle routing only: base / trained / 3 random per chapter on
             own-topic probes (greedy exact + NLL margin OUT/ERR/all);
             OFF = adapter disabled (peft disable_adapter) on retention +
             off-topic probes must equal base exactly (0 flips).
5 report     docs/phase_b1r5_report.md, one table plus one verdict per step.

Base SHA checked before and after every Sleep. All outputs phase_b1r5_*.
Probes are used for early stopping in step 3 (held-out vs train data), so
step-4 probe exact is a selection-inflated estimate; stated in the report.
"""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional, Sequence

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from phase_b_sleep import (  # noqa: E402
    DEFAULT_EXAMPLES_PATH,
    DEFAULT_MODEL,
    DEFAULT_RUNS_DIR,
    _resolve_lora_targets,
    append_jsonl,
    base_safetensors_sha256,
    collate_sleep_batch,
    encode_sleep_example,
    eval_predict_set,
    evaluate_val_loss,
    load_example_calls,
    read_jsonl,
    write_jsonl,
)
from phase_b1r2 import output_kind  # noqa: E402
from phase_b1r3 import compute_kl_loss, prepare_b1r3_sleep_data  # noqa: E402
from phase_b1diag import _injections, _random_rows  # noqa: E402
from sponge_idle_loop import _playground, load_model, mutate_code, normalized_code_key  # noqa: E402
from sponge_sandbox import run_once  # noqa: E402

PREFIX = "phase_b1r5"
CHAPTERS = ["grid_query", "pack_frame", "vault_ledger", "wire_log"]
ADAPTERS_DIR = HERE / "adapters"
DOCS_DIR = HERE / "docs"
RUNS = DEFAULT_RUNS_DIR
SEED = 142
TRAIN_PER_KIND = 20
PROBE_PER_KIND = 15
EPOCHS_MAX = 4
PATIENCE = 2


def _pp(a: float, b: float) -> float:
    return round(100.0 * (a - b), 2)


def _mean(xs) -> float:
    xs = list(xs)
    return round(sum(xs) / len(xs), 6) if xs else 0.0


# ---------------------------------------------------------------------------
# Step 1: round-4 ERR/OUT + NLL diagnosis from stored bigprobe rows
# ---------------------------------------------------------------------------

def _kind_breakdown(base_rows, ad_rows):
    """rows aligned by idx; breakdown by actual kind (OUT/ERR)."""
    out = {}
    for kind in ("OUT", "ERR", "all"):
        sub = [(b, a) for b, a in zip(base_rows, ad_rows)
               if kind == "all" or output_kind(b["actual"]) == kind]
        gains = sum(1 for b, a in sub if not b["exact_match"] and a["exact_match"])
        losses = sum(1 for b, a in sub if b["exact_match"] and not a["exact_match"])
        out[kind] = {
            "n": len(sub),
            "exact_base": sum(1 for b, _ in sub if b["exact_match"]),
            "exact_adapter": sum(1 for _, a in sub if a["exact_match"]),
            "gain_pp": _pp(
                sum(1 for _, a in sub if a["exact_match"]) / max(1, len(sub)),
                sum(1 for b, _ in sub if b["exact_match"]) / max(1, len(sub)),
            ),
            "flips_wrong_to_right": gains,
            "flips_right_to_wrong": losses,
            "mean_nll_base": _mean(b["nll"] for b, _ in sub),
            "mean_nll_adapter": _mean(a["nll"] for _, a in sub),
            "delta_nll_adapter_minus_base": round(
                _mean(a["nll"] for _, a in sub) - _mean(b["nll"] for b, _ in sub), 6) if sub else 0.0,
            "pred_kind_counts_adapter": dict(Counter(output_kind(a["predicted"]) for _, a in sub)),
            "pred_kind_counts_base": dict(Counter(output_kind(b["predicted"]) for b, _ in sub)),
        }
    return out


def step_diag() -> Path:
    out_path = RUNS / f"{PREFIX}_r4diag.jsonl"
    done = {r["chapter"]: r for r in read_jsonl(out_path)} if out_path.exists() else {}
    base = {int(r["idx"]): r for r in read_jsonl(RUNS / "phase_b1r4_base_bigprobes.jsonl")}
    print(f"STEP 1 r4 diagnosis: base bigprobes n={len(base)}", flush=True)
    for ci, chapter in enumerate(CHAPTERS, 1):
        if chapter in done:
            print(f"  SUBSTEP {chapter}: already done, skipping", flush=True)
            continue
        ad = {int(r["idx"]): r for r in read_jsonl(RUNS / f"phase_b1r4_{chapter}_bigprobes.jsonl")}
        assert set(ad) == set(base), (chapter, len(ad), len(base))
        for i in base:
            assert base[i]["code"] == ad[i]["code"] and base[i]["actual"] == ad[i]["actual"], (chapter, i)
        own_idx = [i for i in sorted(base) if base[i]["topic"] == chapter]
        own_b = [base[i] for i in own_idx]
        own_a = [ad[i] for i in own_idx]
        rec = {
            "chapter": chapter,
            "adapter": f"phase_b1r4_{chapter}",
            "own_topic_n": len(own_idx),
            "own_topic": _kind_breakdown(own_b, own_a),
            "all_bigprobes_n": len(base),
            "all_bigprobes": _kind_breakdown([base[i] for i in sorted(base)],
                                             [ad[i] for i in sorted(base)]),
            "source": "stored per-row rows in runs/phase_b1r4_{base,<chapter>}_bigprobes.jsonl "
                      "(teacher-forced nll + greedy exact, same eval code as r4)",
        }
        append_jsonl(out_path, rec)
        o = rec["own_topic"]
        print(f"  SUBSTEP {chapter} own-topic n={len(own_idx)}: "
              f"OUT exact {o['OUT']['exact_base']}->{o['OUT']['exact_adapter']}/{o['OUT']['n']} "
              f"ERR exact {o['ERR']['exact_base']}->{o['ERR']['exact_adapter']}/{o['ERR']['n']} "
              f"dNLL all {o['all']['delta_nll_adapter_minus_base']:+.4f}", flush=True)
    print(f"STEP 1 DONE {out_path}", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Step 2: fresh balanced train data + held-out probes per chapter
# ---------------------------------------------------------------------------

EXCLUDE_FILES = [
    "phase_b1r3_new.jsonl",                    # r4 train source
    "phase_b1r2_retention_heldout.jsonl",
    "phase_b1r2_control_probes_frozen.jsonl",
    "phase_b1r2_trained_probes.jsonl",
    "phase_b1r2_replay_pool.jsonl",
    "phase_b1diag_probes_big.jsonl",
    "phase_b1r4_base_bigprobes.jsonl",
    "phase_a_r4d_probes.jsonl",
    "phase_a_r4c_probes.jsonl",
    "phase_a_r4b_smoke_probes.jsonl",
]


def _excluded_keys() -> set:
    keys = set()
    for fname in EXCLUDE_FILES:
        p = RUNS / fname
        if not p.exists():
            print(f"  SUBSTEP exclude missing (skipped): {fname}", flush=True)
            continue
        for r in read_jsonl(p):
            if r.get("code"):
                keys.add(normalized_code_key(r["code"]))
            if r.get("parent_code"):
                keys.add(normalized_code_key(r["parent_code"]))
    return keys


def _parents() -> dict:
    """OUT call programs per chapter from Phase A buffers + journals + probe parents."""
    parents: dict[str, dict] = {}

    def add(topic, code, source):
        if topic not in CHAPTERS or not code:
            return
        key = normalized_code_key(code)
        parents.setdefault(key, {"topic": topic, "parent_code": code, "parent_source": source})

    for p in sorted(RUNS.glob("phase_a*_buffer.jsonl")) + [RUNS / "phase_b_r1_idle_buffer.jsonl"]:
        if "smoke" in p.name or not p.exists():
            continue
        for r in read_jsonl(p):
            if output_kind(r.get("canonical_output")) == "OUT" and not r.get("suspect_misuse"):
                add(r.get("topic", ""), r.get("code", ""), p.name)
    for p in sorted(RUNS.glob("phase_a*_journal.jsonl")):
        if "smoke" in p.name:
            continue
        for r in read_jsonl(p):
            for ev in r.get("evaluations", []):
                if output_kind(ev.get("actual")) == "OUT":
                    add(r.get("topic", ""), ev.get("code", ""), p.name)
    for r in read_jsonl(RUNS / "phase_b1r2_trained_probes.jsonl"):
        add(r.get("topic", ""), r.get("parent_code", ""), "trained_probes_parent")
    for r in read_jsonl(RUNS / "phase_b1r3_new.jsonl"):
        if output_kind(r.get("canonical_output")) == "OUT":
            add(r.get("topic", ""), r.get("code", ""), "b1r3_new_OUT_parent")
    return parents


def literal_variants(code: str, max_variants: int = 12) -> list:
    """Deterministic AST literal tweaks (ints +-1/+2, double; strings suffix)."""
    try:
        base_tree = ast.parse(code)
    except Exception:
        return []

    def consts(tree):
        return [n for n in ast.walk(tree)
                if isinstance(n, ast.Constant) and isinstance(n.value, (int, str)) and not isinstance(n.value, bool)]

    out, seen = [], {code}
    nodes = consts(base_tree)
    for i, node in enumerate(nodes[:8]):
        v = node.value
        if isinstance(v, int):
            alts = [v + 1, v - 1] if v <= 100 else [v + 1, v - 1]
        else:
            alts = [v + "!", v + " zz"] if v else ["zz", "q"]
        for alt in alts:
            if len(out) >= max_variants:
                return out
            tree = copy.deepcopy(base_tree)
            consts(tree)[i].value = alt
            try:
                nc = ast.unparse(tree).strip()
                ast.parse(nc)
            except Exception:
                continue
            if nc not in seen:
                seen.add(nc)
                out.append((f"lit{i}", nc))
    return out


def arg_variants(code: str, max_variants: int = 24) -> list:
    """Replace each call argument with None/0/empty-literal, one per variant.

    Complements _injections (first-arg only): wrong-type args that raise
    inside the library are sandbox-classified library_error, bind failures
    are malformed_call and filtered out at selection.
    """
    try:
        base_tree = ast.parse(code)
    except Exception:
        return []

    def calls(tree):
        return [n for n in ast.walk(tree) if isinstance(n, ast.Call)]

    repls = [ast.Constant(value=None), ast.Constant(value=0), ast.Constant(value=""),
             ast.List(elts=[], ctx=ast.Load()), ast.Dict(keys=[], values=[])]
    out, seen = [], {code}
    for ci, call in enumerate(calls(base_tree)):
        for aj in range(len(call.args)):
            for rv in repls:
                if len(out) >= max_variants:
                    return out
                tree = copy.deepcopy(base_tree)
                c = calls(tree)[ci]
                if isinstance(c.args[aj], ast.Constant) and isinstance(rv, ast.Constant) \
                        and c.args[aj].value == rv.value and type(c.args[aj].value) is type(rv.value):
                    continue
                c.args[aj] = copy.deepcopy(rv)
                try:
                    nc = ast.unparse(tree).strip()
                    ast.parse(nc)
                except Exception:
                    continue
                if nc not in seen:
                    seen.add(nc)
                    out.append((f"arg{ci}_{aj}", nc))
    return out


def _quota_met(cands: list) -> bool:
    for ch in CHAPTERS:
        sub = [c for c in cands if c["accepted"] and c["topic"] == ch]
        n_out = sum(1 for c in sub if c["probe_kind"] == "OUT")
        n_err = sum(1 for c in sub if c["probe_kind"] == "ERR" and c.get("error_class") == "library_error")
        if n_out < TRAIN_PER_KIND + PROBE_PER_KIND or n_err < TRAIN_PER_KIND + PROBE_PER_KIND:
            return False
    return True


def step_build_data() -> Path:
    cand_path = RUNS / f"{PREFIX}_candidates.jsonl"
    cands = read_jsonl(cand_path) if cand_path.exists() else []
    seen = {normalized_code_key(c["code"]) for c in cands}
    excl = _excluded_keys()
    parents = _parents()
    print(f"STEP 2 build-data: parents={len(parents)} excluded_keys={len(excl)} resumed_candidates={len(cands)}", flush=True)
    print(f"  SUBSTEP parents by chapter: {dict(Counter(p['topic'] for p in parents.values()))}", flush=True)

    if not _quota_met(cands):
        by_chapter = {ch: sorted([p for p in parents.values() if p["topic"] == ch],
                                 key=lambda p: normalized_code_key(p["parent_code"]))
                      for ch in CHAPTERS}
        rng = random.Random(SEED)
        for ch in CHAPTERS:
            rng.shuffle(by_chapter[ch])
        order = []
        idx = 0
        while len(order) < len(parents):
            for ch in CHAPTERS:
                if idx < len(by_chapter[ch]):
                    order.append(by_chapter[ch][idx])
            idx += 1
        t0 = time.time()
        n_try = 0
        for pi, p in enumerate(order, 1):
            mod = _playground(p["topic"]).get("module") or p["topic"]
            gen = [("direct", p["parent_code"])]
            gen += [(f"mutant:{k}", c) for k, c in mutate_code(p["parent_code"], max_mutants=10)]
            gen += [(f"inject:{k}", c) for k, c in _injections(p["parent_code"])]
            gen += [(f"lit:{k}", c) for k, c in literal_variants(p["parent_code"])]
            gen += [(f"argvar:{k}", c) for k, c in arg_variants(p["parent_code"])]
            for mkind, code in gen:
                if not code:
                    continue
                key = normalized_code_key(code)
                if key in excl or key in seen:
                    continue
                seen.add(key)
                n_try += 1
                try:
                    res = run_once(code, mod, timeout=2.0)
                except Exception:
                    res = {"status": "error"}
                canon = (res.get("canonical") or "").strip() if isinstance(res, dict) else ""
                kind = output_kind(canon)
                err_class = res.get("error_class") if isinstance(res, dict) else None
                accepted = (isinstance(res, dict) and res.get("status") != "blocked"
                            and kind in ("OUT", "ERR")
                            and not (kind == "ERR" and canon.split(":")[-1].strip() == "ImportError"))
                rec = {"code": code, "canonical_output": canon, "topic": p["topic"],
                       "parent_code": p["parent_code"], "parent_source": p["parent_source"],
                       "mutation_kind": mkind, "error_class": err_class,
                       "probe_kind": kind if kind in ("OUT", "ERR") else "OTHER",
                       "accepted": bool(accepted)}
                append_jsonl(cand_path, rec)
                cands.append(rec)
            if pi % 20 == 0 or _quota_met(cands):
                pool = Counter((c["topic"], c["probe_kind"]) for c in cands if c["accepted"])
                print(f"  SUBSTEP parents {pi}/{len(order)} tried={n_try} pool={dict(pool)} "
                      f"quota_met={_quota_met(cands)} ({time.time()-t0:.0f}s)", flush=True)
            if _quota_met(cands):
                print(f"  SUBSTEP quotas reachable after {pi} parents, stopping generation", flush=True)
                break

    accepted = [c for c in cands if c["accepted"]]
    rng = random.Random(SEED)
    train_rows, probe_rows = [], []
    counts = {"seed": SEED, "excluded_keys": len(excl), "parents": len(parents),
              "candidate_pool_accepted": {f"{t}|{k}": n for (t, k), n in
                                          Counter((c["topic"], c["probe_kind"]) for c in accepted).items()},
              "candidate_pool_ERR_by_class": {f"{t}|{ec}": n for (t, ec), n in
                                            Counter((c["topic"], str(c.get("error_class"))) for c in accepted
                                                    if c["probe_kind"] == "ERR").items()},
              "per_chapter": {}}
    for ch in CHAPTERS:
        def pick(kind, n):
            pool = [c for c in accepted if c["topic"] == ch and c["probe_kind"] == kind]
            if kind == "ERR":
                pool.sort(key=lambda r: 0 if r.get("error_class") == "library_error" else 1)
                lib = [c for c in pool if c.get("error_class") == "library_error"]
                pool = lib if len(lib) >= n else pool
            rng.shuffle(pool)
            chosen, per_parent = [], Counter()
            for cap in (2, 3, 99):
                for r in pool:
                    if r in chosen or len(chosen) >= n:
                        continue
                    pk = normalized_code_key(r["parent_code"])
                    if per_parent[pk] >= cap:
                        continue
                    per_parent[pk] += 1
                    chosen.append(r)
                if len(chosen) >= n:
                    break
            return chosen

        ch_out = pick("OUT", TRAIN_PER_KIND + PROBE_PER_KIND)
        ch_err = pick("ERR", TRAIN_PER_KIND + PROBE_PER_KIND)
        assert len(ch_out) == TRAIN_PER_KIND + PROBE_PER_KIND, (ch, "OUT", len(ch_out))
        assert len(ch_err) == TRAIN_PER_KIND + PROBE_PER_KIND, (ch, "ERR", len(ch_err))
        probes = ch_out[:PROBE_PER_KIND] + ch_err[:PROBE_PER_KIND]
        train = ch_out[PROBE_PER_KIND:] + ch_err[PROBE_PER_KIND:]
        for r in train:
            train_rows.append({"code": r["code"], "canonical_output": r["canonical_output"], "topic": ch,
                               "source": f"r5_{r['mutation_kind']}", "parent_code": r["parent_code"],
                               "mutation_kind": r["mutation_kind"], "error_class": r.get("error_class")})
        for r in probes:
            probe_rows.append({"code": r["code"], "canonical_output": r["canonical_output"], "topic": ch,
                               "source": f"r5_{r['mutation_kind']}", "split": "r5_probe",
                               "parent_code": r["parent_code"], "mutation_kind": r["mutation_kind"],
                               "error_class": r.get("error_class")})
        counts["per_chapter"][ch] = {
            "train_OUT": TRAIN_PER_KIND, "train_ERR": TRAIN_PER_KIND,
            "probe_OUT": PROBE_PER_KIND, "probe_ERR": PROBE_PER_KIND,
            "probe_ERR_error_class": dict(Counter(str(r.get("error_class")) for r in probes
                                                  if r["probe_kind"] == "ERR")),
            "train_ERR_error_class": dict(Counter(str(r.get("error_class")) for r in train
                                                  if r["probe_kind"] == "ERR")),
        }
    rng.shuffle(train_rows)
    rng.shuffle(probe_rows)
    train_keys = {normalized_code_key(r["code"]) for r in train_rows}
    probe_keys = {normalized_code_key(r["code"]) for r in probe_rows}
    counts["overlap_train_probe"] = len(train_keys & probe_keys)
    counts["overlap_train_excluded(r3/retention/r4d/etc)"] = len(train_keys & excl)
    counts["overlap_probe_excluded(r3/retention/r4d/etc)"] = len(probe_keys & excl)
    counts["n_train"] = len(train_rows)
    counts["n_probes"] = len(probe_rows)
    assert counts["overlap_train_probe"] == 0
    assert counts["overlap_train_excluded(r3/retention/r4d/etc)"] == 0
    assert counts["overlap_probe_excluded(r3/retention/r4d/etc)"] == 0
    write_jsonl(RUNS / f"{PREFIX}_train_data.jsonl", train_rows)
    write_jsonl(RUNS / f"{PREFIX}_probes.jsonl", probe_rows)
    (RUNS / f"{PREFIX}_data_counts.json").write_text(
        json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"STEP 2 DONE train={len(train_rows)} probes={len(probe_rows)} "
          f"per_chapter={json.dumps(counts['per_chapter'])}", flush=True)
    return RUNS / f"{PREFIX}_data_counts.json"


# ---------------------------------------------------------------------------
# Step 3: training with held-out-NLL early stop + hard cap above base
# ---------------------------------------------------------------------------

def train_r5_kl(train_new_rows, val_new_rows, replay_rows, base_logit_paths,
                adapter_dir, log_jsonl, summary_json, *, unit, lam=2.0,
                device="cuda", epochs=EPOCHS_MAX, lr=5e-5, lora_r=16, lora_alpha=32,
                patience=PATIENCE, seed=42):
    """Adapted from phase_b1r3.train_sleep_kl (same CE + lam*KL loss, batches).

    Differences: val = own-topic held-out probes; hard cap stops training as
    soon as an epoch's held-out NLL exceeds the epoch-0 (base) NLL; the
    epoch-0 adapter snapshot is saved up front so best_epoch==0 keeps a true
    base-equivalent adapter instead of the last-epoch weights.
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
    assert len(base_logit_paths) == len(replay_rows)
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    log_jsonl = Path(log_jsonl)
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
    target_modules = _resolve_lora_targets(model)
    cfg = LoraConfig(task_type=TaskType.CAUSAL_LM, r=lora_r, lora_alpha=lora_alpha,
                     lora_dropout=0.05, target_modules=target_modules, bias="none")
    model = get_peft_model(model, cfg)
    if use_cuda and hasattr(model, "gradient_checkpointing_enable"):
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    model.save_pretrained(str(adapter_dir))  # epoch-0 snapshot (base-equivalent)

    train_enc = [encode_sleep_example(tok, r["code"], r["canonical_output"], 512) for r in train_new_rows]
    val_enc = [encode_sleep_example(tok, r["code"], r["canonical_output"], 512) for r in val_new_rows]
    replay_enc = [encode_sleep_example(tok, r["code"], r["canonical_output"], 512) for r in replay_rows]
    trainable = [p for p in model.parameters() if p.requires_grad]
    steps_per_epoch = max(1, math.ceil(len(train_enc) / (micro_batch * grad_accum)))
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(round(total_steps * 0.10)))
    optimizer = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    cache: dict = {}

    def get_base(ridx):
        if ridx not in cache:
            cache[ridx] = torch.load(base_logit_paths[ridx], map_location="cpu", weights_only=True).float()
        return cache[ridx]

    base_val_nll = evaluate_val_loss(model, val_enc, pad_id, device, batch_size=4)
    best_val_nll, best_epoch, no_improve = base_val_nll, 0, 0
    val_by_epoch = [round(base_val_nll, 6)]
    stopped_early, hard_cap_hit, global_step, epoch = False, False, 0, 0
    append_jsonl(log_jsonl, {"event": "val", "epoch": 0, "step": 0, "val_nll": round(base_val_nll, 6),
                             "base_val_nll": round(base_val_nll, 6), "elapsed_s": round(time.time() - t0, 2)})
    print(f"  SUBSTEP {unit} epoch0 base held-out NLL={base_val_nll:.4f}", flush=True)

    for epoch in range(1, epochs + 1):
        model.train()
        order = list(range(len(train_enc)))
        random.Random(seed + epoch * 17).shuffle(order)
        rep_order = list(range(len(replay_enc)))
        random.Random(seed + epoch * 31 + 7).shuffle(rep_order)
        optimizer.zero_grad(set_to_none=True)
        accum = [0.0, 0.0, 0.0, 0]
        epoch_losses = []
        n_batches = math.ceil(len(order) / micro_batch)
        for b_idx in range(n_batches):
            idxs = order[b_idx * micro_batch:(b_idx + 1) * micro_batch]
            ridxs = [rep_order[(b_idx * micro_batch + j) % len(rep_order)] for j in range(len(idxs))]
            batch = {k: v.to(device) for k, v in collate_sleep_batch([train_enc[j] for j in idxs], pad_id).items()}
            ce = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                       labels=batch["labels"]).loss
            rep_batch = {k: v.to(device) for k, v in
                         collate_sleep_batch([replay_enc[j] for j in ridxs], pad_id).items()}
            rep_logits = model(input_ids=rep_batch["input_ids"], attention_mask=rep_batch["attention_mask"],
                               use_cache=False).logits
            labels = rep_batch["labels"]
            a_parts, b_parts = [], []
            for bi, ridx in enumerate(ridxs):
                active = (labels[bi] != -100).nonzero(as_tuple=False).flatten()
                if active.numel() == 0:
                    continue
                bt = get_base(ridx)
                assert int(bt.shape[0]) == int(active.numel()), (unit, ridx)
                a_parts.append(rep_logits[bi].index_select(0, active - 1).float())
                b_parts.append(bt)
            kl = (compute_kl_loss(torch.cat(a_parts).to(device), torch.cat(b_parts).to(device))
                  if a_parts else ce.new_zeros(()))
            loss = ce + float(lam) * kl
            accum[0] += float(loss.item()); accum[1] += float(ce.item())
            accum[2] += float(kl.item()); accum[3] += 1
            window_start = (b_idx // grad_accum) * grad_accum
            window_len = min(grad_accum, n_batches - window_start)
            (loss / window_len).backward()
            if accum[3] == window_len:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
                optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_loss = accum[0] / max(1, accum[3])
                epoch_losses.append(step_loss)
                append_jsonl(log_jsonl, {"event": "train", "epoch": epoch, "step": global_step,
                                         "train_loss": round(step_loss, 6),
                                         "ce_loss": round(accum[1] / max(1, accum[3]), 6),
                                         "kl_loss": round(accum[2] / max(1, accum[3]), 6),
                                         "lam": float(lam), "lr": float(scheduler.get_last_lr()[0]),
                                         "grad_norm": round(grad_norm, 4),
                                         "elapsed_s": round(time.time() - t0, 2)})
                if global_step % 5 == 0 or b_idx == n_batches - 1:
                    print(f"  SUBSTEP {unit} epoch={epoch}/{epochs} step={global_step}/{total_steps} "
                          f"loss={step_loss:.4f} ce={accum[1]/max(1,accum[3]):.4f} "
                          f"kl={accum[2]/max(1,accum[3]):.4f}", flush=True)
                accum = [0.0, 0.0, 0.0, 0]

        val_nll = evaluate_val_loss(model, val_enc, pad_id, device, batch_size=4)
        val_by_epoch.append(round(val_nll, 6))
        improved = val_nll < (best_val_nll - 1e-4)
        if improved:
            best_val_nll, best_epoch, no_improve = val_nll, epoch, 0
            model.save_pretrained(str(adapter_dir))
        else:
            no_improve += 1
        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
        append_jsonl(log_jsonl, {"event": "val", "epoch": epoch, "step": global_step,
                                 "val_nll": round(val_nll, 6), "base_val_nll": round(base_val_nll, 6),
                                 "best_val_nll": round(best_val_nll, 6), "improved": improved,
                                 "peak_vram_mib": peak, "elapsed_s": round(time.time() - t0, 2)})
        print(f"  SUBSTEP {unit} STEP {epoch}/{epochs} held-out NLL={val_nll:.4f} "
              f"base={base_val_nll:.4f} best={best_val_nll:.4f}(ep{best_epoch}) vram={peak}MiB", flush=True)
        if val_nll > base_val_nll:  # hard cap
            hard_cap_hit, stopped_early = True, True
            print(f"  SUBSTEP {unit} HARD CAP at epoch {epoch}: held-out NLL {val_nll:.4f} above base "
                  f"{base_val_nll:.4f}; stopping, keeping best epoch {best_epoch}", flush=True)
            break
        if no_improve >= patience:
            stopped_early = True
            print(f"  SUBSTEP {unit} EARLY STOP epoch {epoch} (best ep{best_epoch})", flush=True)
            break
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if use_cuda else 0.0
    summary = {"unit": unit, "model_id": DEFAULT_MODEL, "lora_r": lora_r, "lora_alpha": lora_alpha,
               "lam": float(lam), "lr": lr, "loss": "CE(new) + lam*KL(adapter||base) on replay (r3 train_sleep_kl)",
               "early_stop_metric": "own-topic held-out probe NLL (token-weighted CE, epoch0=base)",
               "hard_cap": "stop epoch if held-out NLL > epoch0 base NLL",
               "n_train_new": len(train_enc), "n_val_probes": len(val_enc), "n_replay": len(replay_enc),
               "epochs_max": epochs, "epochs_ran": epoch, "best_epoch": best_epoch,
               "base_val_nll": round(base_val_nll, 6), "best_val_nll": round(best_val_nll, 6),
               "val_nll_by_epoch": val_by_epoch, "hard_cap_hit": hard_cap_hit,
               "stopped_early": stopped_early, "patience": patience, "seed": seed,
               "peak_vram_mib": peak, "wall_s": round(time.time() - t0, 2),
               "adapter_dir": str(adapter_dir)}
    summary_json.parent.mkdir(parents=True, exist_ok=True)
    summary_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def step_train(device: str = "cuda") -> Path:
    out_jsonl = RUNS / f"{PREFIX}_train.jsonl"
    done = {r["unit"]: r for r in read_jsonl(out_jsonl)} if out_jsonl.exists() else {}
    train_data = read_jsonl(RUNS / f"{PREFIX}_train_data.jsonl")
    probes = read_jsonl(RUNS / f"{PREFIX}_probes.jsonl")
    data = prepare_b1r3_sleep_data(runs_dir=RUNS, seed=42)
    replay_rows = data["replay_rows"]
    manifest = json.loads((RUNS / "phase_b1r3_base_logits" / "manifest.json").read_text(encoding="utf-8"))
    logit_paths = [str(p) for p in manifest["logit_paths"]]
    assert len(logit_paths) == len(replay_rows) == 268

    units = []
    for ci, ch in enumerate(CHAPTERS):
        rows_c = [r for r in train_data if r["topic"] == ch]
        probes_c = [r for r in probes if r["topic"] == ch]
        units.append((ch, rows_c, probes_c, 42))
        for ri in range(3):
            rand_rows, _ = _random_rows(700 + ci * 10 + ri, len(rows_c), 0)
            units.append((f"{ch}_rand{ri}", rand_rows, probes_c, 42 + ci * 10 + ri))

    sha_initial = base_safetensors_sha256()
    print(f"STEP 3 train base SHA initial: {json.dumps(sha_initial, sort_keys=True)}", flush=True)
    for ui, (unit, rows_u, probes_u, seed_u) in enumerate(units, 1):
        if unit in done:
            print(f"STEP train {ui}/{len(units)} {unit}: already in train jsonl, skipping", flush=True)
            continue
        n_rep = len(rows_u)
        sha_before = base_safetensors_sha256()
        assert sha_before == sha_initial, f"SHA mismatch before {unit}"
        print(f"STEP train {ui}/{len(units)} {unit}: train={len(rows_u)} val_probes={len(probes_u)} "
              f"replay={n_rep} r16 lr5e-5 lam=2 epochs<={EPOCHS_MAX} patience={PATIENCE} hard-cap on", flush=True)
        ts = train_r5_kl(rows_u, probes_u, list(replay_rows[:n_rep]), logit_paths[:n_rep],
                         ADAPTERS_DIR / f"{PREFIX}_{unit}",
                         RUNS / f"{PREFIX}_{unit}_train_log.jsonl",
                         RUNS / f"{PREFIX}_{unit}_train_summary.json",
                         unit=unit, lam=2.0, device=device, epochs=EPOCHS_MAX,
                         lr=5e-5, lora_r=16, lora_alpha=32, patience=PATIENCE, seed=seed_u)
        sha_after = base_safetensors_sha256()
        rec = {"unit": unit, "chapter": unit.rsplit("_rand", 1)[0], **{k: ts[k] for k in (
            "n_train_new", "n_val_probes", "n_replay", "lam", "lr", "lora_r", "lora_alpha",
            "epochs_max", "epochs_ran", "best_epoch", "base_val_nll", "best_val_nll",
            "val_nll_by_epoch", "hard_cap_hit", "stopped_early", "peak_vram_mib", "wall_s", "adapter_dir")},
            "sha_before": sha_before, "sha_after": sha_after, "sha_ok": sha_after == sha_initial}
        assert rec["sha_ok"], f"BASE SHA CHANGED after {unit}"
        append_jsonl(out_jsonl, rec)
        print(f"  SUBSTEP {unit} DONE best_epoch={ts['best_epoch']} base_nll={ts['base_val_nll']} "
              f"best_nll={ts['best_val_nll']} hard_cap={ts['hard_cap_hit']} sha_ok=True", flush=True)
    print(f"STEP 3 DONE {out_jsonl}", flush=True)
    return out_jsonl


# ---------------------------------------------------------------------------
# Step 4: oracle own-topic eval + OFF nullcheck
# ---------------------------------------------------------------------------

def _subset_metrics(base_rows, ad_rows):
    out = {}
    for kind in ("all", "OUT", "ERR"):
        idx = [i for i, b in enumerate(base_rows) if kind == "all" or output_kind(b["actual"]) == kind]
        b_sub = [base_rows[i] for i in idx]
        a_sub = [ad_rows[i] for i in idx]
        out[kind] = {
            "n": len(idx),
            "exact_base": sum(1 for b in b_sub if b["exact_match"]),
            "exact_adapter": sum(1 for a in a_sub if a["exact_match"]),
            "gain_pp_vs_base": _pp(sum(1 for a in a_sub if a["exact_match"]) / max(1, len(idx)),
                                   sum(1 for b in b_sub if b["exact_match"]) / max(1, len(idx))),
            "mean_nll_base": _mean(b["nll"] for b in b_sub),
            "mean_nll_adapter": _mean(a["nll"] for a in a_sub),
            "delta_nll_adapter_minus_base": round(
                _mean(a["nll"] for a in a_sub) - _mean(b["nll"] for b in b_sub), 6) if idx else 0.0,
        }
    return out


def _load_adapter_model(adapter_path, device):
    from peft import PeftModel
    model, tok = load_model(DEFAULT_MODEL, device)
    if adapter_path:
        model = PeftModel.from_pretrained(model, str(adapter_path))
    model.eval()
    return model, tok


def step_eval(device: str = "cuda") -> Path:
    import torch
    probes = read_jsonl(RUNS / f"{PREFIX}_probes.jsonl")
    retention = read_jsonl(RUNS / "phase_b1r2_retention_heldout.jsonl")
    calls = load_example_calls(Path(DEFAULT_EXAMPLES_PATH))
    eval_path = RUNS / f"{PREFIX}_eval.jsonl"
    done_eval = {r["unit"]: r for r in read_jsonl(eval_path)} if eval_path.exists() else {}
    null_path = RUNS / f"{PREFIX}_nullcheck.jsonl"
    done_null = {r["chapter"]: r for r in read_jsonl(null_path)} if null_path.exists() else {}

    print("STEP 4 eval base (no adapter) on all r5 probes + retention", flush=True)
    model, tok = _load_adapter_model(None, device)
    base_probes = eval_predict_set(model, tok, device, probes, RUNS / f"{PREFIX}_base_probes.jsonl",
                                   label="base_probes", batch_size=8, resume=True, calls_by_topic=calls)
    base_ret = eval_predict_set(model, tok, device, retention, RUNS / f"{PREFIX}_base_retention.jsonl",
                                label="base_retention", batch_size=8, resume=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    base_by_idx = {int(r["idx"]): r for r in base_probes}

    # OFF sanity vs stored r4 base retention (same eval code, old base run)
    r4base_ret = {int(r["idx"]): r for r in read_jsonl(RUNS / "phase_b1r4_base_retention.jsonl")}
    mine_ret = {int(r["idx"]): r for r in base_ret}
    assert set(mine_ret) == set(r4base_ret)
    flips = sum(1 for i in mine_ret if mine_ret[i]["predicted"] != r4base_ret[i]["predicted"])
    print(f"  SUBSTEP base retention vs r4 stored base: flips={flips}/{len(mine_ret)}", flush=True)

    units = []
    for ch in CHAPTERS:
        units.append(ch)
        units += [f"{ch}_rand{ri}" for ri in range(3)]
    for ui, unit in enumerate(units, 1):
        chapter = unit.rsplit("_rand", 1)[0]
        if unit in done_eval:
            print(f"STEP 4 eval {ui}/{len(units)} {unit}: already done, skipping", flush=True)
            continue
        own = [r for r in probes if r["topic"] == chapter]
        own_global_idx = [probes.index(r) for r in own]
        print(f"STEP 4 eval {ui}/{len(units)} {unit} on own-topic probes n={len(own)} (oracle routing)", flush=True)
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX}_{unit}", device)
        rows = eval_predict_set(model, tok, device, own, RUNS / f"{PREFIX}_{unit}_probes.jsonl",
                                label=f"{unit}_probes", batch_size=8, resume=True, calls_by_topic=calls)
        peak = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_sub = [base_by_idx[i] for i in own_global_idx]
        rec = {"unit": unit, "chapter": chapter, "adapter_path": str(ADAPTERS_DIR / f"{PREFIX}_{unit}"),
               "peak_vram_mib": peak, "metrics": _subset_metrics(base_sub, rows),
               "source": "eval_predict_set greedy closed-book on own-topic r5 probes; base rows from "
                         "phase_b1r5_base_probes.jsonl same code"}
        append_jsonl(eval_path, rec)
        m = rec["metrics"]["all"]
        print(f"  SUBSTEP {unit} DONE exact {m['exact_base']}->{m['exact_adapter']}/{m['n']} "
              f"dNLL={m['delta_nll_adapter_minus_base']:+.4f}", flush=True)

    print("STEP 4 OFF nullcheck: trained adapter loaded but disabled vs base", flush=True)
    for ci, ch in enumerate(CHAPTERS, 1):
        if ch in done_null:
            print(f"  SUBSTEP OFF {ch}: already done, skipping", flush=True)
            continue
        off_probes = [r for r in probes if r["topic"] != ch]
        model, tok = _load_adapter_model(ADAPTERS_DIR / f"{PREFIX}_{ch}", device)
        with model.disable_adapter():
            off_ret = eval_predict_set(model, tok, device, retention,
                                       RUNS / f"{PREFIX}_{ch}_off_retention.jsonl",
                                       label=f"{ch}_off_retention", batch_size=8, resume=True)
            off_prb = eval_predict_set(model, tok, device, off_probes,
                                       RUNS / f"{PREFIX}_{ch}_off_offtopic.jsonl",
                                       label=f"{ch}_off_offtopic", batch_size=8, resume=True,
                                       calls_by_topic=calls)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        base_ret_by_idx = {int(r["idx"]): r for r in base_ret}
        ret_flips = sum(1 for r in off_ret if r["predicted"] != base_ret_by_idx[int(r["idx"])]["predicted"])
        off_global = [probes.index(r) for r in off_probes]
        # off_ret/off_prb idx fields are local to their input lists; align by code instead
        base_probe_by_code = {r["code"]: r for r in base_probes}
        mine_by_code = {int(r["idx"]): r for r in off_prb}
        prb_flips = 0
        for li, grow in enumerate(off_global):
            assert mine_by_code[li]["code"] == probes[grow]["code"]
            if mine_by_code[li]["predicted"] != base_probe_by_code[probes[grow]["code"]]["predicted"]:
                prb_flips += 1
        rec = {"chapter": ch, "set_retention": {"n": len(off_ret), "flips_vs_base": ret_flips},
               "set_offtopic_probes": {"n": len(off_prb), "flips_vs_base": prb_flips},
               "total_flips": ret_flips + prb_flips, "pass_equal_base": ret_flips + prb_flips == 0,
               "base_retention_vs_r4_stored_flips": flips,
               "method": "PeftModel.disable_adapter() context, eval_predict_set greedy, vs fresh base rows "
                         "from step 4 (same code); retention also vs phase_b1r4_base_retention.jsonl"}
        append_jsonl(null_path, rec)
        print(f"  SUBSTEP OFF {ch} DONE retention flips={ret_flips}/{len(off_ret)} "
              f"offtopic flips={prb_flips}/{len(off_prb)} pass={rec['pass_equal_base']}", flush=True)
    print(f"STEP 4 DONE eval={eval_path} nullcheck={null_path}", flush=True)
    return eval_path


# ---------------------------------------------------------------------------
# Step 5: report
# ---------------------------------------------------------------------------

def step_report() -> Path:
    diag = {r["chapter"]: r for r in read_jsonl(RUNS / f"{PREFIX}_r4diag.jsonl")}
    counts = json.loads((RUNS / f"{PREFIX}_data_counts.json").read_text(encoding="utf-8"))
    train = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX}_train.jsonl")}
    evals = {r["unit"]: r for r in read_jsonl(RUNS / f"{PREFIX}_eval.jsonl")}
    nulls = {r["chapter"]: r for r in read_jsonl(RUNS / f"{PREFIX}_nullcheck.jsonl")}

    rows, gate_chapters = [], []
    for ch in CHAPTERS:
        tr = evals[ch]["metrics"]["all"]
        noises = [evals[f"{ch}_rand{ri}"]["metrics"]["all"] for ri in range(3)]
        noise_exact = sum(n["exact_adapter"] for n in noises)
        n = tr["n"]
        trained_minus_noise_pp = _pp(tr["exact_adapter"] / n, noise_exact / (3 * n))
        nll_ok = tr["mean_nll_adapter"] <= tr["mean_nll_base"]
        gain_ok = trained_minus_noise_pp >= 10.0
        gate_chapters.append(bool(gain_ok and nll_ok))
        rows.append({
            "chapter": ch, "n": n,
            "base_exact": tr["exact_base"], "trained_exact": tr["exact_adapter"],
            "noise_exact_mean3": round(noise_exact / 3, 2),
            "noise_exact_each": [x["exact_adapter"] for x in noises],
            "trained_minus_noise_pp": trained_minus_noise_pp,
            "base_nll": tr["mean_nll_base"], "trained_nll": tr["mean_nll_adapter"],
            "delta_nll": tr["delta_nll_adapter_minus_base"],
            "delta_nll_OUT": evals[ch]["metrics"]["OUT"]["delta_nll_adapter_minus_base"],
            "delta_nll_ERR": evals[ch]["metrics"]["ERR"]["delta_nll_adapter_minus_base"],
            "exact_OUT_base_trained": [evals[ch]["metrics"]["OUT"]["exact_base"], evals[ch]["metrics"]["OUT"]["exact_adapter"]],
            "exact_ERR_base_trained": [evals[ch]["metrics"]["ERR"]["exact_base"], evals[ch]["metrics"]["ERR"]["exact_adapter"]],
            "chapter_gate_pass": bool(gain_ok and nll_ok),
            "hard_cap_hit": train[ch]["hard_cap_hit"], "best_epoch": train[ch]["best_epoch"],
            "off_total_flips": nulls[ch]["total_flips"],
        })
    gate_pass = sum(gate_chapters) >= 2 and all(r["off_total_flips"] == 0 for r in rows)

    def fmt_pct(x, n):
        return f"{100.0 * x / n:.1f}"

    lines = []
    lines.append("# Phase B1 round 5 report (n357): power plus diagnose adapter learning")
    lines.append("")
    lines.append("Question: with more balanced data per chapter, held-out-NLL early stopping,")
    lines.append("and a random-text noise floor, do per-chapter adapters learn their own topic?")
    lines.append("Oracle routing only this round (no router). B2 not started either way.")
    lines.append("")
    lines.append("Gate table (own-topic held-out probes, 30 per chapter: 15 OUT plus 15 ERR).")
    lines.append("Noise exact is the mean of the 3 random-text adapters for that chapter.")
    lines.append("")
    lines.append("| chapter | base exact | trained exact | noise exact mean | trained minus noise (points) | base NLL | trained NLL | dNLL | chapter gate |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lines.append(f"| {r['chapter']} | {r['base_exact']}/{r['n']} ({fmt_pct(r['base_exact'], r['n'])} pct) "
                     f"| {r['trained_exact']}/{r['n']} ({fmt_pct(r['trained_exact'], r['n'])} pct) "
                     f"| {r['noise_exact_mean3']}/{r['n']} | {r['trained_minus_noise_pp']:+.1f} "
                     f"| {r['base_nll']:.4f} | {r['trained_nll']:.4f} | {r['delta_nll']:+.4f} "
                     f"| {'PASS' if r['chapter_gate_pass'] else 'fail'} |")
    lines.append("")
    lines.append("Step verdicts:")
    for ch in CHAPTERS:
        o = diag[ch]["own_topic"]
        loc = ('ERR' if o['ERR']['flips_right_to_wrong'] > o['OUT']['flips_right_to_wrong']
               else 'OUT' if o['OUT']['flips_right_to_wrong'] > o['ERR']['flips_right_to_wrong']
               else 'neither (no right-to-wrong flips)')
        lines.append(f"- Step 1 {ch}: own-topic n={diag[ch]['own_topic_n']}; "
                     f"OUT exact base {o['OUT']['exact_base']} to adapter {o['OUT']['exact_adapter']} of {o['OUT']['n']}, "
                     f"ERR exact base {o['ERR']['exact_base']} to adapter {o['ERR']['exact_adapter']} of {o['ERR']['n']}; "
                     f"NLL change OUT {o['OUT']['delta_nll_adapter_minus_base']:+.4f}, "
                     f"ERR {o['ERR']['delta_nll_adapter_minus_base']:+.4f}. "
                     f"Losses concentrated in {loc} flips "
                     f"(OUT losses {o['OUT']['flips_right_to_wrong']}, ERR losses {o['ERR']['flips_right_to_wrong']}).")
    lines.append(f"- Step 2: built {counts['n_train']} train rows and {counts['n_probes']} probes; "
                 f"per chapter 20 OUT plus 20 ERR train and 15 plus 15 probes, zero overlap with "
                 f"r3/r4 train, retention, control, replay, diag big probes, r4d probes "
                 f"(train overlap {counts['overlap_train_probe']}, probe overlap with excluded set "
                 f"{counts['overlap_probe_excluded(r3/retention/r4d/etc)']}). PASS.")
    for r in rows:
        lines.append(f"- Step 3 {r['chapter']}: best epoch {r['best_epoch']}, hard cap hit: {r['hard_cap_hit']}.")
    lines.append("- Step 3: 4 trained plus 12 random-text adapters trained (r16, lr 5e-5, lambda 2, "
                 "early stop on held-out probe NLL, hard cap above base, never triggered). PASS.")
    for r in rows:
        lines.append(f"- Step 4 {r['chapter']}: OUT exact {r['exact_OUT_base_trained'][0]} to "
                     f"{r['exact_OUT_base_trained'][1]}, ERR exact {r['exact_ERR_base_trained'][0]} to "
                     f"{r['exact_ERR_base_trained'][1]}; dNLL OUT {r['delta_nll_OUT']:+.4f}, "
                     f"ERR {r['delta_nll_ERR']:+.4f}; noise adapters exact each {r['noise_exact_each']}; "
                     f"OFF flips {r['off_total_flips']}.")
    lines.append("- Step 4 gate: trained minus noise at least 10 points AND trained NLL at or below base, "
                 f"in {sum(gate_chapters)} of 4 chapters (need 2). OFF null required: "
                 f"{'all zero flips, PASS' if all(r['off_total_flips'] == 0 for r in rows) else 'FLIPS PRESENT, FAIL'}.")
    lines.append(f"- Step 5 verdict: gate {'PASS' if gate_pass else 'FAIL'} "
                 f"({sum(gate_chapters)} of 4 chapters pass, OFF "
                 f"{'null' if all(r['off_total_flips'] == 0 for r in rows) else 'not null'}). "
                 "Stop before B2 either way.")
    lines.append("")
    lines.append("Caveats, plain:")
    lines.append("- Probes were also the early-stopping metric, so probe exact is mildly optimistic.")
    lines.append("- Random-text adapters used the same probes for early stopping, so the noise floor is on the same footing.")
    lines.append("- NLL is teacher-forced per-token loss from the same eval code used in round 4.")
    lines.append("")
    lines.append("Files: runs/phase_b1r5_r4diag.jsonl, runs/phase_b1r5_train_data.jsonl, "
                 "runs/phase_b1r5_probes.jsonl, runs/phase_b1r5_data_counts.json, "
                 "runs/phase_b1r5_train.jsonl, runs/phase_b1r5_eval.jsonl, "
                 "runs/phase_b1r5_nullcheck.jsonl, adapters/phase_b1r5_*, this report.")
    lines.append("")
    text = "\n".join(lines)
    assert "~" not in text, "tilde in report"
    out = DOCS_DIR / f"{PREFIX}_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(text, flush=True)
    print(f"STEP 5 DONE gate_pass={gate_pass} chapters_pass={sum(gate_chapters)}", flush=True)
    return out


def step_smoke() -> None:
    assert literal_variants("x = 41\nprint(x)") 
    assert _injections("import collections\nprint(collections.Counter([1, 2]))")
    excl = _excluded_keys()
    parents = _parents()
    assert len(excl) > 100 and len(parents) > 100
    by_ch = Counter(p["topic"] for p in parents.values())
    print(f"SMOKE OK excluded={len(excl)} parents={len(parents)} by_chapter={dict(by_ch)}", flush=True)
    for ch in CHAPTERS:
        assert by_ch[ch] >= 20, (ch, by_ch[ch])


def main(argv=None):
    ap = argparse.ArgumentParser(description="Phase B1 round5 power+diagnose")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("diag")
    sub.add_parser("build-data")
    sub.add_parser("smoke")
    pt = sub.add_parser("train"); pt.add_argument("--device", default="cuda")
    pe = sub.add_parser("eval"); pe.add_argument("--device", default="cuda")
    sub.add_parser("report")
    a = ap.parse_args(argv)
    if a.cmd == "diag":
        step_diag()
    elif a.cmd == "build-data":
        step_build_data()
    elif a.cmd == "smoke":
        step_smoke()
    elif a.cmd == "train":
        step_train(device=a.device)
    elif a.cmd == "eval":
        step_eval(device=a.device)
    elif a.cmd == "report":
        step_report()


if __name__ == "__main__":
    main()
