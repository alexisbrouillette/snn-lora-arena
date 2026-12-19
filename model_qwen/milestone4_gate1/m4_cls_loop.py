"""Milestone 4 awake/sleep CLS runner (Gate 1: A->B->A2, Gate 2: A..D + re-entry).

Strict Awake/Sleep separation:
  Awake  loads Qwen3-8B (4-bit NF4) only to cache capped text-only teacher
         responses (answer + WHY) into a resumable JSONL, then unloads it.
  Sleep  loads frozen Col 0 + plastic residual columns and consolidates the
         active column with SFT CE + a negative-margin auxiliary loss.
  Eval   is 100% standalone: zero teacher calls, zero docs/hints.

``--dry-teacher`` is a deterministic gold-based teacher restricted to
``--device cpu --model tiny`` for fast unit tests; real runs MUST use Qwen3-8B.

Usage (CPU unit test):
    python m4_cls_loop.py --gate 1 --device cpu --model tiny --dry-teacher
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import sys
from contextlib import contextmanager

import torch
import torch.nn.functional as F

# Keep transformers from fetching remote hub kernels (e.g. kernels-community/activation),
# which fail publisher-trust verification here. Must be set before transformers loads.
os.environ.setdefault("USE_HUB_KERNELS", "NO")

if __package__ in (None, ""):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from col0_loader import (  # noqa: E402
    REAL_MODEL,
    TINY_MODEL,
    hashes_identical,
    load_col0,
    sha256_state_dict,
)
from nl_multishift_bench import (  # noqa: E402
    get_regime_split,
    get_teacher_doc,
    score_response,
)
from proto_router import ProtoKeyRouter  # noqa: E402
from residual_col import ResidualColumnBank  # noqa: E402

TEACHER_MODEL = "Qwen/Qwen3-8B"
GATE_PLANS = {1: ("A", "B", "A2"), 2: ("A", "B", "C", "D", "A2", "B2", "C2", "D2")}
HERE = os.path.dirname(os.path.abspath(__file__))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Milestone 4 awake/sleep CLS runner")
    p.add_argument("--gate", type=int, choices=(1, 2), default=1)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--model", default=REAL_MODEL)
    p.add_argument("--baseline", choices=("frozen", "unfrozen", "both"), default="frozen")
    p.add_argument("--dry-teacher", action="store_true")
    p.add_argument("--teacher-log", default=os.path.join(HERE, "m4_teacher_log.jsonl"))
    p.add_argument("--out-jsonl", default=os.path.join(HERE, "m4_cls_runs.jsonl"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-train", type=int, default=4)
    p.add_argument("--n-eval", type=int, default=4)
    p.add_argument("--sleep-steps", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--alpha-lr", type=float, default=1e-2)
    p.add_argument("--no-lateral", action="store_true")
    p.add_argument("--rank", type=int, default=64)
    p.add_argument("--m-keys", type=int, default=2)
    p.add_argument("--tau-novel", type=float, default=0.3)
    p.add_argument("--lambda-margin", type=float, default=0.1)
    p.add_argument("--margin", type=float, default=0.5)
    p.add_argument("--seq", type=int, default=256)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--teacher-max-new-tokens", type=int, default=96)
    p.add_argument("--conv-tol", type=float, default=1e-3)
    p.add_argument("--conv-patience", type=int, default=2)
    return p.parse_args(argv)


# ---------------------------------------------------------------------------
# Text / tensor helpers
# ---------------------------------------------------------------------------
def encode_prompt(tok, text: str) -> list:
    if tok is None:
        return [b % 256 for b in text.encode("utf-8")]
    ids = tok.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    if not isinstance(ids, list):
        ids = ids["input_ids"]
    return list(ids)


def encode_text(tok, text: str) -> list:
    if tok is None:
        return [b % 256 for b in str(text).encode("utf-8")]
    return list(tok.encode(str(text), add_special_tokens=False))


def _model_device(model) -> torch.device:
    return next(model.parameters()).device


def turn_embedding(model, tok, text: str, cap: int) -> torch.Tensor:
    ids = encode_prompt(tok, text)[-cap:]
    with torch.no_grad():
        t = torch.tensor([ids], device=_model_device(model))
        return model.get_input_embeddings()(t).mean(dim=1)[0].detach().float().cpu()


def turn_embeddings(model, tok, items, cap: int) -> torch.Tensor:
    return torch.stack([turn_embedding(model, tok, it["prompt"], cap) for it in items])


def build_sup(prompt_ids, target_ids, cap: int, regime: str = "", sample_id: str = ""):
    t = list(target_ids) or [0]
    t = t[: cap - 1] if len(t) >= cap else t
    room = max(1, cap - len(t))
    p = list(prompt_ids)[-room:]
    ids = p + t
    labels = [-100] * len(p) + t
    if sum(1 for x in labels[1:] if x != -100) <= 0:
        raise ValueError(
            f"sleep sample has 0 unmasked target tokens "
            f"(regime={regime!r}, id={sample_id!r}, prompt_len={len(prompt_ids)}, target_len={len(target_ids)}, cap={cap})"
        )
    return ids, labels


def sleep_train_step(model, prompt_ids, target_ids, wrong_ids, cap, lam=0.1, margin=0.5):
    dev = _model_device(model)
    ids, labels = build_sup(prompt_ids, target_ids, cap)
    logits = model(input_ids=torch.tensor([ids], device=dev)).logits
    ce = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        torch.tensor([labels[1:]], device=dev).reshape(-1),
        ignore_index=-100,
    )
    wids, wlabels = build_sup(prompt_ids, wrong_ids, cap)
    wlogits = model(input_ids=torch.tensor([wids], device=dev)).logits
    nll_wrong = F.cross_entropy(
        wlogits[:, :-1].reshape(-1, wlogits.size(-1)),
        torch.tensor([wlabels[1:]], device=dev).reshape(-1),
        ignore_index=-100,
    )
    aux = torch.relu(margin + ce - nll_wrong)
    return ce + lam * aux, ce, aux


def _wrong_text(answer: str) -> str:
    nums = list(re.finditer(r"\d+", str(answer)))
    if nums:
        m = nums[-1]
        return answer[: m.start()] + str(int(m.group()) + 1) + answer[m.end():]
    return "I am not sure: " + str(answer)


def _l2(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(p=2).clamp_min(1e-12)


def router_margin(router: ProtoKeyRouter, emb: torch.Tensor):
    if not router.keys:
        return -1.0, 0.0
    e = _l2(emb.float().reshape(-1))
    cos = sorted((float(torch.max(k @ e)) for k in router.keys.values()), reverse=True)
    best = cos[0]
    return best, best - (cos[1] if len(cos) > 1 else 0.0)


@contextmanager
def only_columns(bank: ResidualColumnBank, keep):
    """Run only `keep` columns as outputs; registry stays readable for lateral reads."""
    prev = bank.active_columns
    bank.active_columns = set(keep)
    try:
        yield
    finally:
        bank.active_columns = prev


def _epoch_converged(epoch_means, tol: float, patience: int) -> bool:
    """True after >=2 full epochs when the last `patience` epoch-to-epoch mean
    changes are all below `tol` (trailing streak of stagnant epoch pairs)."""
    if len(epoch_means) < 2:
        return False
    streak = 0
    for prev, curr in zip(reversed(epoch_means[:-1]), reversed(epoch_means[1:])):
        if abs(prev - curr) < tol:
            streak += 1
        else:
            break
    return streak >= patience


def generate(model, prompt_ids, cap, max_new, tok) -> list:
    eos = tok.eos_token_id if tok is not None else getattr(model.config, "eos_token_id", None)
    if eos is not None and not 0 <= int(eos) < int(model.config.vocab_size):
        eos = None
    cur = list(prompt_ids)[-cap:]
    out = []
    with torch.no_grad():
        for _ in range(max_new):
            if len(cur) >= cap:
                break
            t = torch.tensor([cur], device=_model_device(model))
            nxt = int(torch.argmax(model(input_ids=t).logits[0, -1]))
            out.append(nxt)
            cur.append(nxt)
            if eos is not None and nxt == int(eos):
                break
    return out


def decode(tok, ids) -> str:
    if tok is not None:
        return tok.decode(ids, skip_special_tokens=True)
    return bytes(int(i) % 256 for i in ids).decode("utf-8", "replace")


def _peak(args) -> int:
    if args.device == "cuda" and torch.cuda.is_available():
        return int(torch.cuda.max_memory_allocated())
    return 0


def _append_jsonl(path: str, rec: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()


def _load_keys(path: str) -> set:
    keys = set()
    if not path or not os.path.exists(path):
        return keys
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "key" in rec:
                keys.add(rec["key"])
    return keys


def _load_teacher_log(path: str) -> dict:
    cache = {}
    if not path or not os.path.exists(path):
        return cache
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in rec:
                cache[rec["id"]] = rec
    return cache


# ---------------------------------------------------------------------------
# Teacher provider (Awake lifecycle)
# ---------------------------------------------------------------------------
class TeacherProvider:
    def __init__(self, args):
        self.args = args
        self.cache = _load_teacher_log(args.teacher_log)
        self.model = None
        self.tok = None
        self.calls = 0
        self.awake_peak_vram_mb = 0.0

    def _ensure(self):
        if self.model is not None:
            return
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        self.tok = AutoTokenizer.from_pretrained(TEACHER_MODEL)
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        device_map = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            TEACHER_MODEL, quantization_config=bnb, device_map=device_map
        )
        self.model.eval()

    def _ask_qwen(self, item, regime):
        self._ensure()
        msgs = [
            {"role": "system", "content": get_teacher_doc(regime)},
            {
                "role": "user",
                "content": item["prompt"]
                + "\n\nAnswer the request above, then on a new line write "
                "WHY: followed by one short sentence explaining your answer.",
            },
        ]
        ids = self.tok.apply_chat_template(
            msgs, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt",
            truncation=True, max_length=512,
        )
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(self.model.device)
        with torch.inference_mode():
            gen = self.model.generate(
                ids,
                attention_mask=torch.ones_like(ids),
                max_new_tokens=min(self.args.teacher_max_new_tokens, 96),
                do_sample=False,
                pad_token_id=self.tok.pad_token_id,
            )
        text = self.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip()
        if "WHY:" in text:
            answer, why = text.split("WHY:", 1)
            return answer.strip(), why.strip()
        return text, ""

    def get(self, item, regime):
        if item["id"] in self.cache:
            return self.cache[item["id"]]
        if self.args.dry_teacher:
            answer = item["gold"]
            explanation = get_teacher_doc(regime)
        else:
            answer, explanation = self._ask_qwen(item, regime)
        self.calls += 1
        rec = {
            "id": item["id"],
            "regime": regime,
            "answer": answer,
            "explanation": explanation,
            "source": "dry" if self.args.dry_teacher else "qwen3-8b",
        }
        self.cache[item["id"]] = rec
        _append_jsonl(self.args.teacher_log, rec)
        return rec

    def unload(self):
        had = self.model is not None
        self.model = None
        self.tok = None
        if had:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                self.awake_peak_vram_mb = torch.cuda.max_memory_allocated() / 1024**2
                torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def _skill(regime: str) -> str:
    return regime.rstrip("2")


def _key(baseline, gate, regime, kind) -> str:
    return f"{baseline}:g{gate}:{regime}:{kind}"


def _unit_plan(baselines, plan, gate):
    units = []
    for b in baselines:
        for regime, train in plan:
            if train:
                units.append((b, regime, "awake"))
                units.append((b, regime, "sleep"))
            units.append((b, regime, "eval"))
    return units


def _validate(args):
    if args.dry_teacher:
        if args.device != "cpu" or args.model != TINY_MODEL:
            raise SystemExit(
                "--dry-teacher is a CPU unit-test mode: require --device cpu --model tiny"
            )
    elif args.device != "cuda" or args.model != REAL_MODEL:
        raise SystemExit(
            "real runs require --device cuda --model Qwen/Qwen3-0.6B with the Qwen3-8B teacher"
        )


def run(args) -> dict:
    _validate(args)
    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    baselines = ["frozen", "unfrozen"] if args.baseline == "both" else [args.baseline]
    plan = [(r, not r.endswith("2")) for r in GATE_PLANS[args.gate]]
    units = _unit_plan(baselines, plan, args.gate)
    total_units = len(units)
    done = _load_keys(args.out_jsonl) if args.resume else set()

    if args.resume and all(
        _key(b, args.gate, regime, kind) in done for b, regime, kind in units
    ):
        print(f"[resume] all {total_units} units already complete; nothing to do", flush=True)
        return {
            "gate": args.gate,
            "baselines": baselines,
            "units_total": total_units,
            "units_written": 0,
            "units_skipped": total_units,
            "eval_teacher_calls": 0,
            "qwen_calls_saved": 0,
            "bit_identity_ok": True,
            "peak_vram_bytes": _peak(args),
        }

    data = {}
    for regime, train in plan:
        if train:
            data[(regime, "train")] = get_regime_split(
                regime, "train", args.seed, args.n_train
            )
        data[(regime, "eval")] = get_regime_split(regime, "eval", args.seed, args.n_eval)

    teacher = TeacherProvider(args)
    model, tok = load_model(args)
    cap = min(args.seq, int(model.config.max_position_embeddings))
    hidden = int(model.config.hidden_size)
    col0_hash = sha256_state_dict(model)

    counters = {"i": 0, "written": 0, "skipped": 0, "eval_teacher_calls": 0, "saved": 0}
    summaries = {}

    def start(baseline, regime, kind):
        counters["i"] += 1
        key = _key(baseline, args.gate, regime, kind)
        print(
            f"STEP {counters['i']}/{total_units} baseline={baseline} "
            f"phase={regime} kind={kind}",
            flush=True,
        )
        return key

    def emit(baseline, regime, kind, key, rec):
        rec = dict(rec)
        rec.update({"key": key, "gate": args.gate, "baseline": baseline,
                    "phase": regime, "kind": kind})
        if args.resume and key in done:
            counters["skipped"] += 1
            print(f"[resume] cached {key}", flush=True)
            return
        if args.out_jsonl:
            _append_jsonl(args.out_jsonl, rec)
        counters["written"] += 1

    for baseline in baselines:
        entries = {}
        per = {"passed": 0, "n": 0}
        for regime, train in plan:
            if not train:
                continue
            key = start(baseline, regime, "awake")
            before = teacher.calls
            awake_passed = 0
            awake_n = 0
            for k, item in enumerate(data[(regime, "train")], 1):
                entry = teacher.get(item, regime)
                entries[(regime, item["id"])] = entry
                s = score_response(regime, item, entry["answer"])
                if s["pass"]:
                    awake_passed += 1
                awake_n += 1
                print(
                    f"SUBSTEP {k}/{len(data[(regime, 'train')])} teacher "
                    f"id={item['id']}", flush=True,
                )
            teacher.unload()
            pass_rate = awake_passed / awake_n if awake_n else 0.0
            print(
                f"[teacher] phase={regime} pass={awake_passed}/{awake_n} ({pass_rate:.0%})",
                flush=True,
            )
            emit(baseline, regime, "awake", key, {
                "n": len(data[(regime, "train")]),
                "teacher_calls": teacher.calls - before,
                "teacher_pass_rate": pass_rate,
                "peak_vram_bytes": int(teacher.awake_peak_vram_mb * 1024**2) or _peak(args),
            })

        bank = ResidualColumnBank(model, rank=min(args.rank, hidden))
        router = ProtoKeyRouter(bank.hidden_size, m_keys=args.m_keys, tau_novel=args.tau_novel)
        skill_col = {}
        next_col = 1
        frozen_records = {}
        per = {"passed": 0, "n": 0, "routed": 0, "margin": 0.0}

        for regime, train in plan:
            skill = _skill(regime)
            if train:
                if baseline == "frozen":
                    col_id = next_col
                    next_col += 1
                else:
                    col_id = 1
                skill_col[skill] = col_id
                col = bank.columns.get(col_id)
                if col is None:
                    embs = turn_embeddings(model, tok, data[(regime, "train")], cap)
                    ancestors = (
                        router.rank_ancestors(embs)
                        if baseline == "frozen" and col_id > 1 and not getattr(args, "no_lateral", False)
                        else ()
                    )
                    col = bank.add_column(col_id, ancestors=ancestors)
                    router.init_col(col_id, embs)
                    print(
                        f"[lateral] col={col_id} phase={regime} "
                        f"ancestors={list(ancestors)}",
                        flush=True,
                    )
                key = start(baseline, regime, "sleep")
                params = col.trainable_parameters()
                alpha_params = list(col.lateral_alphas.parameters())
                alpha_ids = {id(p) for p in alpha_params}
                res_params = [p for p in params if id(p) not in alpha_ids]
                param_groups = [{"params": res_params, "lr": args.lr}]
                if alpha_params:
                    param_groups.append({"params": alpha_params, "lr": args.alpha_lr})
                opt = torch.optim.AdamW(param_groups, lr=args.lr, weight_decay=0.0)
                items = data[(regime, "train")]
                losses, epoch_means, epoch_losses, converged = [], [], [], False
                for k in range(args.sleep_steps):
                    item = items[k % len(items)]
                    entry = entries[(regime, item["id"])]
                    with only_columns(bank, {col_id}):
                        loss, ce, _aux = sleep_train_step(
                            model,
                            encode_prompt(tok, item["prompt"]),
                            encode_text(tok, entry["answer"]),
                            encode_text(tok, _wrong_text(entry["answer"])),
                            cap,
                            args.lambda_margin,
                            args.margin,
                        )
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    opt.step()
                    if col_id not in router.frozen:
                        router.observe(
                            col_id, turn_embedding(model, tok, item["prompt"], cap)
                        )
                    losses.append(float(ce.detach()))
                    epoch_losses.append(losses[-1])
                    print(
                        f"SUBSTEP {k + 1}/{args.sleep_steps} sleep col={col_id} "
                        f"ce={losses[-1]:.4f}", flush=True,
                    )
                    if len(epoch_losses) == len(items):
                        epoch_means.append(sum(epoch_losses) / len(epoch_losses))
                        epoch_losses = []
                        print(
                            f"[epoch] col={col_id} epoch={len(epoch_means)} "
                            f"mean_ce={epoch_means[-1]:.4f}",
                            flush=True,
                        )
                        if _epoch_converged(epoch_means, args.conv_tol, args.conv_patience):
                            converged = True
                            break
                if baseline == "frozen":
                    bank.freeze_column(col_id)
                    router.freeze_col(col_id)
                    frozen_records[col_id] = {
                        "weights": sha256_state_dict(col),
                        "keys": router.col_key_hash(col_id),
                    }
                emit(baseline, regime, "sleep", key, {
                    "column": col_id,
                    "ancestors": list(col.ancestors),
                    "lateral_alphas": col.lateral_alphas_dict(),
                    "alpha_lr": args.alpha_lr,
                    "steps": len(losses),
                    "loss_first": losses[0],
                    "loss_last": losses[-1],
                    "converged": converged,
                    "weight_hash": (
                        frozen_records.get(col_id, {}).get("weights")
                        or sha256_state_dict(col)
                    ),
                    "key_hash": router.col_key_hash(col_id),
                    "teacher_calls": 0,
                    "peak_vram_bytes": _peak(args),
                })

            key = start(baseline, regime, "eval")
            expected = 1 if baseline == "unfrozen" else skill_col.get(skill, 0)
            before = teacher.calls
            n_pass = n_route = n = n_col0 = 0
            margin_sum = 0.0
            samples = []
            for k, item in enumerate(data[(regime, "eval")], 1):
                pids = encode_prompt(tok, item["prompt"])
                emb = turn_embedding(model, tok, item["prompt"], cap)
                route = router.route(emb)
                _best, margin = router_margin(router, emb)
                keep = {route.column} if route.column in bank.columns else set()
                with only_columns(bank, keep):
                    text = decode(tok, generate(model, pids, cap, args.max_new_tokens, tok))
                with only_columns(bank, set()):
                    text0 = decode(tok, generate(model, pids, cap, args.max_new_tokens, tok))
                n_pass += bool(score_response(regime, item, text)["pass"])
                n_col0 += bool(score_response(regime, item, text0)["pass"])
                if len(samples) < 2:
                    samples.append({"out": text, "col0_out": text0, "expected": item["expected"]})
                n_route += int(route.column == expected)
                margin_sum += margin
                n += 1
                print(
                    f"SUBSTEP {k}/{len(data[(regime, 'eval')])} eval routed="
                    f"{route.column} expected={expected} margin={margin:.4f}", flush=True,
                )
            eval_calls = teacher.calls - before
            counters["eval_teacher_calls"] += eval_calls
            counters["saved"] += n
            per["passed"] += n_pass
            per["routed"] += n_route
            per["n"] += n
            per["margin"] += margin_sum
            emit(baseline, regime, "eval", key, {
                "expected_column": expected,
                "pass_rate": n_pass / n if n else 0.0,
                "col0_pass_rate": n_col0 / n if n else 0.0,
                "samples": samples,
                "router_accuracy": n_route / n if n else 0.0,
                "cosine_margin": margin_sum / n if n else 0.0,
                "n": n,
                "teacher_calls": eval_calls,
                "qwen_calls_saved": n,
                "col0_hash": col0_hash,
                "frozen": {
                    str(cid): {"weights": rec["weights"], "keys": rec["keys"]}
                    for cid, rec in frozen_records.items()
                },
                "peak_vram_bytes": _peak(args),
            })

        if baseline == "frozen":
            ok = hashes_identical(col0_hash, sha256_state_dict(model))
            for cid, rec in frozen_records.items():
                ok &= hashes_identical(rec["weights"], sha256_state_dict(bank.columns[cid]))
                ok &= rec["keys"] == router.col_key_hash(cid)
        else:
            ok = hashes_identical(col0_hash, sha256_state_dict(model))
        bank.close()
        if not ok:
            raise AssertionError(f"{baseline} baseline broke SHA-256 bit-identity")
        summaries[baseline] = {
            "pass_rate": per["passed"] / per["n"] if per["n"] else 0.0,
            "router_accuracy": per["routed"] / per["n"] if per["n"] else 0.0,
            "cosine_margin": per["margin"] / per["n"] if per["n"] else 0.0,
            "n": per["n"],
            "bit_identity_ok": ok,
            "columns": {str(c): v["weights"] for c, v in frozen_records.items()},
        }

    summary = {
        "gate": args.gate,
        "baselines": baselines,
        "units_total": total_units,
        "units_written": counters["written"],
        "units_skipped": counters["skipped"],
        "eval_teacher_calls": counters["eval_teacher_calls"],
        "qwen_calls_saved": counters["saved"],
        "bit_identity_ok": all(s["bit_identity_ok"] for s in summaries.values()),
        "peak_vram_bytes": _peak(args),
        "baselines_metrics": summaries,
    }
    if len(baselines) > 1:
        print("[compare] freeze vs unfrozen baseline:", flush=True)
        for b in baselines:
            s = summaries[b]
            print(
                f"  {b}: pass={s['pass_rate']:.3f} router={s['router_accuracy']:.3f}",
                flush=True,
            )
    return summary


def load_model(args):
    model = load_col0(args.model, args.device)
    if args.model == TINY_MODEL:
        return model, None
    from transformers import AutoTokenizer

    return model, AutoTokenizer.from_pretrained(args.model)


def main(argv=None) -> int:
    args = parse_args(argv)
    summary = run(args)
    print(
        f"[done] gate={summary['gate']} written={summary['units_written']} "
        f"skipped={summary['units_skipped']} bit_identity={summary['bit_identity_ok']} "
        f"eval_teacher_calls={summary['eval_teacher_calls']} "
        f"qwen_calls_saved={summary['qwen_calls_saved']} "
        f"peak_vram={summary['peak_vram_bytes'] / 1024**2:.1f}MiB",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # noqa: BLE001
        print(f"FAILED: {exc}", file=sys.stderr)
        sys.exit(1)
