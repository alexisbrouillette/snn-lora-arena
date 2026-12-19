"""Col 0 (Qwen3-0.6B) baseline pass@k probe on the curated Exercism Python curriculum."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
M4 = os.path.normpath(os.path.join(HERE, "..", "milestone4_gate1"))
for p in (HERE, M4):
    if p not in sys.path:
        sys.path.insert(0, p)

from col0_loader import REAL_MODEL, load_col0  # noqa: E402
from m5_code_bench import extract_python_code, load_exercises, routing_text, verify_solution  # noqa: E402  # noqa: F401 (routing_text re-exported)


SYS_PROMPT = (
    "You are an expert Python developer. Return ONLY valid Python code implementing "
    "the requested functions/classes in the exact module stub provided. No explanation."
)


def _load_intro(data_dir: str, slug: str) -> str:
    root = Path(data_dir) / "exercises"
    for kind in ("concept", "practice"):
        p = root / kind / slug / ".docs" / "introduction.md"
        if p.is_file():
            return p.read_text(encoding="utf-8").strip()[:2500]
    return ""


HINT_SYS = "Give a 2-sentence conceptual hint explaining the bug or algorithm. Do NOT write any Python code."
_HINT_CODE_LINE = re.compile(r"^(\s{4,}|\t|def |class |import |from |>>>)")


def strip_hint_code(text: str):
    """Remove fenced blocks and code-looking lines from a hint. Returns (clean, leaked)."""
    clean = re.sub(r"```.*?(```|$)", "", text, flags=re.DOTALL)
    clean = "\n".join(l for l in clean.splitlines() if not _HINT_CODE_LINE.match(l)).strip()
    return clean, clean != text.strip()


def _load_hinter(model_id: str = "Qwen/Qwen3-8B"):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="cuda").eval()
    return model, AutoTokenizer.from_pretrained(model_id)


def _generate_counted(model, tok, prompt: str, max_new: int, sample: bool, temp: float = 0.6, system: str = None):
    """Like _generate but also returns the number of generated tokens."""
    msgs = [
        {"role": "system", "content": system or SYS_PROMPT},
        {"role": "user", "content": prompt},
    ]
    ids = tok.apply_chat_template(
        msgs, tokenize=True, add_generation_prompt=True,
        enable_thinking=False, return_tensors="pt",
        truncation=True, max_length=2048,
    )
    if not torch.is_tensor(ids):
        ids = ids["input_ids"]
    ids = ids.to(model.device)
    kwargs = dict(
        attention_mask=torch.ones_like(ids),
        max_new_tokens=max_new,
        pad_token_id=tok.pad_token_id,
    )
    if sample:
        kwargs.update(do_sample=True, temperature=temp, top_p=0.9)
    else:
        kwargs.update(do_sample=False)
    with torch.inference_mode():
        gen = model.generate(ids, **kwargs)
    n_new = int(gen.shape[1] - ids.shape[1])
    return tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True).strip(), n_new


def _generate(model, tok, prompt: str, max_new: int, sample: bool, temp: float = 0.6, system: str = None) -> str:
    return _generate_counted(model, tok, prompt, max_new, sample=sample, temp=temp, system=system)[0]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Col 0 closed-book vs open-book probe on Exercism Python")
    p.add_argument("--model", "--base-model", dest="model", default=REAL_MODEL)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    p.add_argument("--pass-k", type=int, default=3)
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--only", default="", help="comma-separated slugs to run (default: all)")
    p.add_argument("--temp", type=float, default=0.6)
    p.add_argument("--hint-k", type=int, default=0, help="Col 0 retries after a Qwen3-8B hint when open@k fails (0=off)")
    p.add_argument("--data-dir", default="data/exercism_python")
    p.add_argument("--output", default=os.path.join(HERE, "runs", "probe_col0.jsonl"))
    args = p.parse_args(argv)

    t0 = time.time()
    from transformers import AutoTokenizer

    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = load_col0(args.model, args.device)
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    exercises = load_exercises(split="all", data_dir=args.data_dir)
    if args.only:
        exercises = [e for e in exercises if e["slug"] in set(args.only.split(","))]
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)

    by_cluster = defaultdict(lambda: [0, 0, 0])  # [closed_pass1, open_passk, total]
    timeouts = []
    zero_open = []
    hinter, hint_calls = None, 0
    with open(args.output, "w", encoding="utf-8") as out_f:
        for idx, ex in enumerate(exercises, 1):
            print(f"STEP {idx}/{len(exercises)} {ex['cluster']}:{ex['split']}:{ex['slug']}", flush=True)
            # (a) Closed-book Col 0 pass@1 (no introduction.md, no retries)
            raw_cb = _generate(model, tok, ex["prompt"], args.max_new_tokens, sample=False)
            res_cb = verify_solution(ex, extract_python_code(raw_cb), timeout_s=5.0)
            cb_pass = bool(res_cb["passed"])
            if res_cb["timed_out"]:
                timeouts.append(f"{ex['slug']}(closed)")
            print(f"  SUBSTEP closed@1 passed={cb_pass} rc={res_cb['returncode']} timeout={res_cb['timed_out']}", flush=True)

            # (b) Open-book Col 0 pass@k (problem prompt + bounded traceback
            # retries only; no introduction/concept text is added)
            ob_base = ex["prompt"]
            ob_pass = False
            last_tb, last_code = "", ""
            ob_attempts = []
            for k in range(args.pass_k):
                cur_prompt = ob_base if not last_tb else (
                    f"{ob_base}\n\nPrevious attempt failed pytest with:\n{last_tb}\nFix the code and return ONLY Python."
                )
                raw = _generate(model, tok, cur_prompt, args.max_new_tokens, sample=(k > 0), temp=args.temp)
                res = verify_solution(ex, extract_python_code(raw), timeout_s=5.0)
                ok = bool(res["passed"])
                if res["timed_out"]:
                    timeouts.append(f"{ex['slug']}(open#{k+1})")
                ob_attempts.append({"k": k + 1, "passed": ok, "timed_out": res["timed_out"], "rc": res["returncode"]})
                print(f"  SUBSTEP open {k + 1}/{args.pass_k} passed={ok} rc={res['returncode']} timeout={res['timed_out']}", flush=True)
                if ok:
                    ob_pass = True
                    break
                last_tb = res.get("traceback", "")
                last_code = extract_python_code(raw)

            hint_attempts, hint_text, hint_leak, hint_pass = [], "", False, False
            if not ob_pass and args.hint_k > 0:
                if hinter is None:
                    hinter = _load_hinter()
                    print("  [hinter] Qwen3-8B 4-bit loaded", flush=True)
                q = f"{ex['prompt']}\n\nFailed code:\n{last_code}\n\npytest output:\n{last_tb}"[:3000]
                raw_hint = _generate(hinter[0], hinter[1], q, 120, sample=False, system=HINT_SYS)
                hint_text, hint_leak = strip_hint_code(raw_hint)
                hint_calls += 1
                print(f"  SUBSTEP hint leak={hint_leak} text={hint_text[:120]!r}", flush=True)
                for k in range(args.hint_k):
                    hp = f"{ob_base}\n\nHint: {hint_text}\n\nPrevious attempt failed pytest with:\n{last_tb}\nFix the code and return ONLY Python."
                    raw = _generate(model, tok, hp, args.max_new_tokens, sample=(k > 0), temp=args.temp)
                    res = verify_solution(ex, extract_python_code(raw), timeout_s=5.0)
                    ok = bool(res["passed"])
                    hint_attempts.append({"k": k + 1, "passed": ok, "timed_out": res["timed_out"], "rc": res["returncode"]})
                    print(f"  SUBSTEP hint {k + 1}/{args.hint_k} passed={ok} rc={res['returncode']}", flush=True)
                    if ok:
                        hint_pass = True
                        break
                    last_tb = res.get("traceback", "")

            if not ob_pass:
                zero_open.append(ex["slug"])

            peak_mib = (
                torch.cuda.max_memory_allocated() / (1024 ** 2)
                if args.device == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            rec = {
                "id": ex["id"],
                "cluster": ex["cluster"],
                "split": ex["split"],
                "slug": ex["slug"],
                "has_intro": False,
                "closed_pass1": cb_pass,
                "closed_rc": res_cb["returncode"],
                "closed_timeout": res_cb["timed_out"],
                "open_passk": ob_pass,
                "open_attempts": ob_attempts,
                "hint_attempts": hint_attempts,
                "hint_pass": hint_pass,
                "hint_text": hint_text,
                "hint_code_leak": hint_leak,
                "peak_vram_mib": round(peak_mib, 1),
            }
            out_f.write(json.dumps(rec, sort_keys=True) + "\n")
            out_f.flush()
            st = by_cluster[ex["cluster"]]
            st[0] += int(cb_pass)
            st[1] += int(ob_pass)
            st[2] += 1

    elapsed = time.time() - t0
    peak_mib = (
        torch.cuda.max_memory_allocated() / (1024 ** 2)
        if args.device == "cuda" and torch.cuda.is_available()
        else 0.0
    )
    print("\n=== COL 0 PROBE SUMMARY ===", flush=True)
    tot_cb = tot_ob = tot_n = 0
    for c in sorted(by_cluster):
        cb, ob, n = by_cluster[c]
        tot_cb += cb
        tot_ob += ob
        tot_n += n
        print(f"  {c:18s} | closed@1={cb}/{n} ({cb/n:.2f}) | open@{args.pass_k}={ob}/{n} ({ob/n:.2f})", flush=True)
    print(f"  {'OVERALL':18s} | closed@1={tot_cb}/{tot_n} ({tot_cb/tot_n:.2f}) | open@{args.pass_k}={tot_ob}/{tot_n} ({tot_ob/tot_n:.2f})", flush=True)
    print(f"[done] elapsed={elapsed:.1f}s peak_vram={peak_mib:.1f}MiB timeouts={timeouts} zero_open={zero_open} hint_calls={hint_calls}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
