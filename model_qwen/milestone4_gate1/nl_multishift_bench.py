"""Paraphrased natural-language multi-shift benchmark: A -> B -> C -> D -> A2 -> B2 -> C2 -> D2.

Skills
------
A  base fluency / QA with a deterministic numeric answer.
B  lexical / domain-jargon shift: read a small private glossary and report a code.
C  formatting / policy shift: emit a bulleted, JSON-free tag plus risk and status.
D  hybrid: resolve a glossary code *and* emit the formatted digest (B + C).

Every regime has disjoint train/eval paraphrase templates **and** disjoint
entity pools, so exact-prompt or entity memorization cannot fake generalization.
Only the standard library is used.
"""

from __future__ import annotations

import hashlib
import random
import re
from typing import Dict, List

REGIMES = ("A", "B", "C", "D", "A2", "B2", "C2", "D2")
_BASE_SKILL = {"A": "A", "B": "B", "C": "C", "D": "D",
               "A2": "A", "B2": "B", "C2": "C", "D2": "D"}

# ---------------------------------------------------------------------------
# Disjoint entity pools (train vs eval never share a codename, verb, tag, ...)
# ---------------------------------------------------------------------------
CODENAMES = {
    "train": ["Falcon", "Orion", "Atlas", "Beacon", "Cobalt", "Delta", "Ember", "Fjord"],
    "eval": ["Quasar", "Nimbus", "Zephyr", "Basalt", "Harbor", "Iris", "Jasper", "Krypton"],
}
VERBS = {
    "train": ["quiesce", "ratify", "stage", "flush", "handoff"],
    "eval": ["throttle", "attest", "prime", "drain", "uplink"],
}
TAGS = {
    "train": ["orange", "violet", "amber", "teal"],
    "eval": ["crimson", "indigo", "lime", "slate"],
}
SUBJECTS = {
    "train": ["warehouse", "gateway", "ledger", "queue"],
    "eval": ["reactor", "pipeline", "vault", "cluster"],
}
RISKS = ["low", "moderate", "high", "severe"]

# Disjoint numeric ranges per (regime, split); keeps entities leak-proof.
A_NUMS = {"train": (11, 49), "eval": (111, 149)}
A2_NUMS = {"train": (51, 89), "eval": (151, 189)}
B_CODES = {"train": (200, 249), "eval": (250, 299)}
C_CODES = {"train": (300, 349), "eval": (350, 399)}
D_CODES = {"train": (400, 449), "eval": (450, 499)}

# ---------------------------------------------------------------------------
# Paraphrase templates: fully disjoint between train and eval splits.
# ---------------------------------------------------------------------------
A_TEMPLATES = {
    "train": [
        "Question: What is {x} plus {y}? Answer with the number only.",
        "Solve: {x} + {y} = ? Reply with just the total.",
    ],
    "eval": [
        "Please compute the sum of {x} and {y}, then respond with only the result.",
        "How much do {x} and {y} make when added together? Give the single number.",
    ],
}
A2_TEMPLATES = {
    "train": [
        "Quick arithmetic: add {x} to {y} and state the answer.",
        "Total {x} plus {y} please, number only.",
    ],
    "eval": [
        "Add together {x} and {y}; output only the numeric total.",
        "Sum {x} and {y} and give me just the result.",
    ],
}
B_TEMPLATES = {
    "train": [
        "hey fyi on {call}, the runbook says the verb '{v1}' means code {c1} and '{v2}' means code {c2}. if i ask you to log '{vq}', which code goes in?",
        "for {call}: treat '{v1}' as {c1}, and '{v2}' as {c2}. what number should i record for '{vq}'?",
    ],
    "eval": [
        "In the {call} glossary, '{v1}' is shorthand for {c1}; similarly '{v2}' stands for {c2}. Report the numeric code that corresponds to '{vq}'.",
        "Whenever {call} uses the word '{v1}', read it as {c1}, and '{v2}' as {c2}. For '{vq}', output only its code.",
    ],
}
B2_TEMPLATES = {
    "train": [
        "ok so {call} people say '{v1}' when they mean {c1}, and '{v2}' when they mean {c2}. for the token '{vq}', give the code.",
        "decode this: on {call}, '{v1}'->{c1} and '{v2}'->{c2}. what is '{vq}' in numbers?",
    ],
    "eval": [
        "The {call} team maps the word '{v1}' to {c1} and the word '{v2}' to {c2}. Translate '{vq}' into its numeric code only.",
        "Here is how {call} speaks: '{v1}' = {c1}, '{v2}' = {c2}. When you hear '{vq}', which code is it?",
    ],
}
C_TEMPLATES = {
    "train": [
        "ugh ok so take the {subject}, tag it {tag}, risk reads {risk}, status number {code}. give me the digest: dash bullet, tag as [TAG:{tag}], a short 'risk: {risk}' line, and 'status: {code}'. no json, no braces.",
        "for {subject}: tag={tag}, risk={risk}, code={code}. write it out with a leading dash bullet containing [TAG:{tag}], then a concise risk line, then the status code. keep it json-free.",
    ],
    "eval": [
        "Please summarise {subject}: the tag is {tag}, the risk is {risk}, and the status is {code}. Return a dash bullet whose text includes [TAG:{tag}], followed by one short line 'risk: {risk}' and one line 'status: {code}'. Do not use curly braces or JSON.",
        "Build the record for {subject} with tag {tag}, risk {risk}, status {code}. Format: a line starting with '- ' containing [TAG:{tag}], then a concise 'risk:' line, then a 'status:' line. Keep braces out of the output.",
    ],
}
C2_TEMPLATES = {
    "train": [
        "record for {subject} -> tag {tag}, risk {risk}, code {code}. want a dash bullet with [TAG:{tag}], a brief risk line, and the status code. plain text only, no json.",
        "digest {subject}: {tag}/{risk}/{code}. output '- [TAG:{tag}]', then 'risk: {risk}', then 'status: {code}'. no curlies.",
    ],
    "eval": [
        "For {subject}, produce a bulletin: tag {tag}, risk {risk}, status {code}. It must start with a dash bullet containing [TAG:{tag}], include one concise 'risk:' line, and end with 'status: {code}'. Avoid JSON and curly braces.",
        "Turn {subject} into a short digest (tag {tag}, risk {risk}, status {code}). Use a dash bullet with [TAG:{tag}], a single short 'risk:' line, and a 'status:' line. No JSON objects.",
    ],
}
D_TEMPLATES = {
    "train": [
        "ok on {call} the glossary is '{v1}'->{c1} and '{v2}'->{c2}. the {subject} is tagged {tag} with risk {risk}. resolve '{vq}' to its code, then give me the digest: dash bullet with [TAG:{tag}], a short 'risk: {risk}' line, and 'status: <the code>'. no json.",
        "for {call}: '{v1}' means {c1}, '{v2}' means {c2}. now record {subject}, tag {tag}, risk {risk}. what code belongs to '{vq}'? show it in a dash bullet with [TAG:{tag}], a concise risk line, and the status. keep braces out.",
    ],
    "eval": [
        "In {call}, the word '{v1}' maps to {c1} and '{v2}' maps to {c2}. For {subject} with tag {tag} and risk {risk}, translate '{vq}' into its code and return a digest: a dash bullet containing [TAG:{tag}], one short 'risk:' line, and a 'status:' line with the resolved number. Do not use JSON or curly braces.",
        "The {call} protocol reads '{v1}' as {c1} and '{v2}' as {c2}. Produce the {subject} record (tag {tag}, risk {risk}): put the code for '{vq}' on a 'status:' line, include a dash bullet with [TAG:{tag}], and add a concise 'risk:' line. No braces, no JSON.",
    ],
}
D2_TEMPLATES = {
    "train": [
        "on {call}, '{v1}' = {c1} and '{v2}' = {c2}. the {subject} record has tag {tag} and risk {risk}. find the code for '{vq}', then output '- [TAG:{tag}]', a brief 'risk: {risk}' line, and 'status: <that code>'. no json.",
        "{call} shorthand: '{v1}'->{c1}, '{v2}'->{c2}. now {subject}, tag {tag}, risk {risk}. which code matches '{vq}'? give a dash bullet with [TAG:{tag}], a short risk line, and the status number. no curlies.",
    ],
    "eval": [
        "According to the {call} glossary, '{v1}' corresponds to {c1} and '{v2}' to {c2}. Given {subject} tagged {tag} at risk {risk}, determine the code for '{vq}' and emit a digest: one dash bullet with [TAG:{tag}], a single short 'risk:' line, and a 'status:' line carrying that number. Avoid JSON and braces.",
        "The {call} convention assigns {c1} to '{v1}' and {c2} to '{v2}'. For {subject} (tag {tag}, risk {risk}), look up '{vq}' and produce the record with a dash bullet containing [TAG:{tag}], a concise 'risk:' line, and a final 'status:' line with the code. No curly braces, no JSON.",
    ],
}

TEMPLATES = {
    "A": A_TEMPLATES,
    "A2": A2_TEMPLATES,
    "B": B_TEMPLATES,
    "B2": B2_TEMPLATES,
    "C": C_TEMPLATES,
    "C2": C2_TEMPLATES,
    "D": D_TEMPLATES,
    "D2": D2_TEMPLATES,
}

# ---------------------------------------------------------------------------
# Teacher docs: behaviour only, never naming the regime letter.
# ---------------------------------------------------------------------------
_TEACHER_DOCS = {
    "A": "You answer short clean questions and arithmetic prompts. Compute the requested value and state the final number plainly.",
    "B": "When a request includes a small private glossary mapping protocol words to numeric codes, read the glossary, find the protocol word being asked about, and report only its numeric code.",
    "C": (
        "Output exactly 3 lines and nothing else. Line 1 starts with `- [TAG:<tag>]` "
        "with nothing else on that line. Line 2 is `risk: <risk>` with NO leading `- `. "
        "Line 3 is `status: <code>` with NO leading `- `. No curly braces, no JSON. "
        "Example:\n- [TAG:blue]\nrisk: low\nstatus: 123"
    ),
    "D": (
        "When the request gives a private glossary mapping words to codes, first resolve the "
        "code for the requested word, then output exactly 3 lines and nothing else. Line 1 "
        "starts with `- [TAG:<tag>]` with nothing else on that line. Line 2 is `risk: <risk>` "
        "with NO leading `- `. Line 3 is `status: <code>` with NO leading `- `. No curly "
        "braces, no JSON. Example:\n- [TAG:blue]\nrisk: low\nstatus: 123"
    ),
}


def _seed_int(*parts: object) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _item(regime, split, seed, idx, skill, template, prompt, entities, expected, gold) -> Dict:
    return {
        "id": f"{regime}:{split}:{seed}:{idx}",
        "regime": regime,
        "skill": skill,
        "split": split,
        "seed": seed,
        "index": idx,
        "template": template,
        "prompt": prompt,
        "entities": entities,
        "expected": expected,
        "gold": gold,
    }


def _make_a(regime, split, seed, idx, rng) -> Dict:
    lo, hi = (A_NUMS if regime == "A" else A2_NUMS)[split]
    x, y = rng.randint(lo, hi), rng.randint(lo, hi)
    tidx = rng.randrange(len(TEMPLATES[regime][split]))
    prompt = TEMPLATES[regime][split][tidx].format(x=x, y=y)
    answer = x + y
    entities = [f"num:{x}", f"num:{y}"]
    return _item(regime, split, seed, idx, "A", f"{regime}_{split}_{tidx}", prompt, entities,
                 {"answer": answer}, str(answer))


def _make_b(regime, split, seed, idx, rng) -> Dict:
    call = rng.choice(CODENAMES[split])
    v1, v2 = rng.sample(VERBS[split], 2)
    lo, hi = B_CODES[split]
    c1, c2 = rng.sample(range(lo, hi + 1), 2)
    vq, cq = (v1, c1) if rng.random() < 0.5 else (v2, c2)
    tidx = rng.randrange(len(TEMPLATES[regime][split]))
    prompt = TEMPLATES[regime][split][tidx].format(call=call, v1=v1, c1=c1, v2=v2, c2=c2, vq=vq)
    entities = [f"codename:{call}", f"verb:{v1}", f"verb:{v2}", f"code:{c1}", f"code:{c2}"]
    return _item(regime, split, seed, idx, "B", f"{regime}_{split}_{tidx}", prompt, entities,
                 {"code": cq}, str(cq))


def _make_c(regime, split, seed, idx, rng) -> Dict:
    tag = rng.choice(TAGS[split])
    risk = rng.choice(RISKS)
    lo, hi = C_CODES[split]
    code = rng.randint(lo, hi)
    subject = rng.choice(SUBJECTS[split])
    tidx = rng.randrange(len(TEMPLATES[regime][split]))
    prompt = TEMPLATES[regime][split][tidx].format(subject=subject, tag=tag, risk=risk, code=code)
    gold = f"- [TAG:{tag}]\nrisk: {risk}\nstatus: {code}"
    entities = [f"tag:{tag}", f"code:{code}", f"subject:{subject}"]
    return _item(regime, split, seed, idx, "C", f"{regime}_{split}_{tidx}", prompt, entities,
                 {"tag": tag, "risk": risk, "code": code}, gold)


def _make_d(regime, split, seed, idx, rng) -> Dict:
    call = rng.choice(CODENAMES[split])
    v1, v2 = rng.sample(VERBS[split], 2)
    lo, hi = D_CODES[split]
    c1, c2 = rng.sample(range(lo, hi + 1), 2)
    vq, cq = (v1, c1) if rng.random() < 0.5 else (v2, c2)
    tag = rng.choice(TAGS[split])
    risk = rng.choice(RISKS)
    subject = rng.choice(SUBJECTS[split])
    tidx = rng.randrange(len(TEMPLATES[regime][split]))
    prompt = TEMPLATES[regime][split][tidx].format(
        call=call, v1=v1, c1=c1, v2=v2, c2=c2, vq=vq, subject=subject, tag=tag, risk=risk
    )
    gold = f"- [TAG:{tag}]\nrisk: {risk}\nstatus: {cq}"
    entities = [
        f"codename:{call}", f"verb:{v1}", f"verb:{v2}", f"code:{c1}", f"code:{c2}",
        f"tag:{tag}", f"subject:{subject}",
    ]
    return _item(regime, split, seed, idx, "D", f"{regime}_{split}_{tidx}", prompt, entities,
                 {"tag": tag, "risk": risk, "code": cq}, gold)


_MAKERS = {"A": _make_a, "B": _make_b, "C": _make_c, "D": _make_d}


def get_regime_split(regime: str, split: str, seed: int, n: int) -> List[Dict]:
    """Return ``n`` deterministic items for ``regime`` and ``split`` ("train"/"eval")."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
    if split not in ("train", "eval"):
        raise ValueError(f"unknown split {split!r}; expected 'train' or 'eval'")
    if n < 0:
        raise ValueError("n must be >= 0")
    maker = _MAKERS[_BASE_SKILL[regime]]
    return [maker(regime, split, seed, i, random.Random(_seed_int(regime, split, seed, i)))
            for i in range(n)]


def _ints(text: str) -> List[int]:
    return [int(m) for m in re.findall(r"-?\d+", text)]


def _result(ok: bool, reasons: List[str]) -> Dict:
    return {"pass": ok, "score": 1.0 if ok else 0.0, "reasons": reasons}


def _score_format(item: Dict, response: str) -> Dict:
    exp = item["expected"]
    checks: Dict[str, bool] = {}

    lines = [l.rstrip() for l in response.strip().splitlines()]
    checks["exact_3_lines"] = len(lines) == 3

    if len(lines) == 3:
        # Line 1: must be "- [TAG:<tag>]"
        line1 = lines[0]
        checks["bullet"] = line1.startswith("- [TAG:") and line1.endswith("]") and exp["tag"] in line1

        # Line 2: must be "risk: <risk>" with NO leading "- "
        line2 = lines[1]
        risk_val = line2[len("risk:"):].strip() if line2.startswith("risk:") else ""
        checks["risk"] = line2.startswith("risk:") and risk_val == exp["risk"].lower()

        # Line 3: must be "status: <code>" with NO leading "- "
        line3 = lines[2]
        checks["status"] = (
            line3.startswith("status:")
            and line3[len("status:"):].strip() == str(exp["code"])
        )
    else:
        checks["bullet"] = False
        checks["risk"] = False
        checks["status"] = False

    checks["no_json"] = "{" not in response and "}" not in response

    reasons = [f"failed check: {name}" for name, ok in checks.items() if not ok]
    passed = sum(1 for k in ["bullet", "risk", "status", "no_json"] if checks.get(k, False))
    total = 4
    return {
        "pass": checks["bullet"] and checks["risk"] and checks["status"] and checks["no_json"],
        "score": round(passed / total, 4) if total > 0 else 0.0,
        "reasons": reasons,
    }


def _has_repetition_loops(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) == 0:
        return False
    # Check for repeated non-empty lines (same line appearing >= 2x)
    seen = {}
    for line in lines:
        key = line
        seen[key] = seen.get(key, 0) + 1
    for k, v in seen.items():
        if v >= 2 and k:
            return True
    # Check for excessive rambling: more than 3 non-empty lines for A
    if len(lines) > 3:
        return True
    return False


def score_response(regime: str, item: Dict, response: str) -> Dict:
    """Deterministic verifier for one response against one benchmark item."""
    skill = item.get("skill", _BASE_SKILL.get(regime))
    text = "" if response is None else str(response)
    if skill == "A":
        answer = int(item["expected"]["answer"])
        if _has_repetition_loops(text):
            return _result(False, [f"expected numeric answer {answer}; response has repetition loops"])
        nums = _ints(text)
        ok = len(nums) == 1 and nums[0] == answer
        return _result(ok, [] if ok else [f"expected numeric answer {answer}"])
    if skill == "B":
        code = int(item["expected"]["code"])
        if _has_repetition_loops(text):
            return _result(False, [f"expected numeric code {code}; response has repetition loops"])
        nums = _ints(text)
        ok = len(nums) == 1 and nums[0] == code
        return _result(ok, [] if ok else [f"expected numeric code {code}"])
    if skill in ("C", "D"):
        return _score_format(item, text)
    raise ValueError(f"unknown skill {skill!r}")


def get_teacher_doc(regime: str) -> str:
    """Plain behaviour-only guidance for awake teacher escalation (never names the regime)."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; expected one of {REGIMES}")
    return _TEACHER_DOCS[_BASE_SKILL[regime]]
