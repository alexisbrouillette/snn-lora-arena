#!/usr/bin/env python3
"""Arena STEP 3: episodic memory and verified rules on the arena.

Write + dry-run only from this agent: no GPU run is launched here.

Protocol (frozen in the round config, default
``b2fix_arena_arena_config.json``; round 2 uses
``b2fix_arena_arena_config_r2.json``)
    Families   arena = LEARN families calibrated in the 15-85% band;
               hold = the ladder HOLD families (no-degradation control).
               Forward direction only, D0-D2 prompt of the calibration.
    Prompt     EXACT frozen forward prompt of ``b2fix_arena_calib``
               (code + ``Input: x = <repr>`` -> one line ``OUT: <literal>``);
               parsing and grading are ``calib.grade_forward`` unchanged.
               Memory / rules are inserted as extra blocks after the code,
               before the ``Input:`` line (empty blocks -> byte-identical
               calibration prompt).
    Episodes   E fresh forward instances per arena family (disjoint from
               the frozen ladder and from the eval / validation sets), worked
               by the base model with the current memory, every episode
               sandbox-verified before being stored.  Failures are stored
               too, with the true output.  Round 2: each memory line carries
               the full episode (function code, input, true output).
    Eval       n fresh forward instances per family (arena and hold).
    C0         base model, no memory, no rules.
    C1         episodic memory, top-k similar episodes in the prompt,
               budget cap with utility eviction (hits x helpfulness).
    C2         natural-language rules distilled from episode clusters by the
               base model (no parser gate: any non-empty text); a rule is
               kept iff leave-one-out over the stored training episodes of
               the family strictly raises the pass count (ties rejected);
               evicted by utility.  The validation split is generated and
               checked but not used for the keep decision.
    Oracle     round-2 control: for each eval row, up to k=4 full episodes of
               the SAME function instance on OTHER inputs (deterministic,
               never the eval row itself), same prompts/generation/grading.
    Controls   C0, shuffled memory (episodes from other families),
               frequency prior, 3 episode-order seeds.
    Gate       gain >= +10pp over max(C0, prior, shuffled), family-clustered
               bootstrap 95% CI above 0, positive in a majority of families,
               no degradation on HOLD families.

Reuses ``b2fix_arena_ladder`` (families, generators, sandbox, canonical
forms) and ``b2fix_arena_calib`` (frozen prompt, grading, model helpers).

Outputs (names from the config; written only when the script actually runs,
never by --dry-run)
    runs/b2fix_arena_eval_rows.jsonl     one graded row per instance
    runs/b2fix_arena_eval_ckpt.json      per (contestant, family, seed) ckpt
    runs/b2fix_arena_eval_summary.json   results, gate, checks, hashes
    docs/b2fix_arena_step3.md           protocol, results, gate

CPU dry-run (synthetic tests of memory, rules, controls, gate, CIs; writes
nothing)::

    python3 b2fix_arena_eval.py --dry-run

GPU run (not launched by this agent)::

    ../../../../.venv_gpu/bin/python b2fix_arena_eval.py --device cuda
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import b2fix_arena_calib as calib
import b2fix_arena_ladder as ladder
from phase_b_sleep import base_safetensors_sha256, read_jsonl
from sponge_idle_loop import load_model

ROOT = HERE
RUNS = ROOT / "runs"
DOCS = ROOT / "docs"

CONFIG_NAME = "b2fix_arena_arena_config.json"
CONFIG_PATH = ROOT / CONFIG_NAME
ROWS_NAME = "b2fix_arena_eval_rows.jsonl"
SUMMARY_NAME = "b2fix_arena_eval_summary.json"
CKPT_NAME = "b2fix_arena_eval_ckpt.json"
DOCS_NAME = "b2fix_arena_step3.md"

LADDER_ROWS = RUNS / "b2fix_arena_ladder.jsonl"
LADDER_HASHES = RUNS / "b2fix_arena_hashes.json"
CALIB_ROWS = (RUNS / "b2fix_arena_calib_rows.jsonl",
              RUNS / "b2fix_arena_calib_v11_rows.jsonl")

TOKEN_RE = re.compile(r"[A-Za-z_]+|-?\d+|[^\sA-Za-z_\d]")
CODE_BLOCK_RE = re.compile(r"```python\n(.*?)\n```", re.S)

MEMORY_CONTESTANTS = ("C1", "C2")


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


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def read_json(path: Path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else {}


def pct(value) -> str:
    return "-" if value is None else f"{100.0 * value:.1f}%"


# ---------------------------------------------------------------------------
# Frozen config
# ---------------------------------------------------------------------------
REQUIRED_KEYS = ("task", "arena_version", "status", "model", "prompt",
                 "families", "instances", "episode_protocol", "contestants",
                 "memory", "rules", "controls", "gate", "efficiency",
                 "generation", "outputs")


def validate_config(cfg) -> list:
    problems = []
    if not isinstance(cfg, dict):
        return ["config is not a JSON object"]
    for key in REQUIRED_KEYS:
        if key not in cfg:
            problems.append(f"missing key {key}")
    if problems:
        return problems
    if cfg["status"] != "frozen":
        problems.append("status must be 'frozen'")
    if cfg["model"] != calib.DEFAULT_MODEL:
        problems.append(f"model must be the calibrated base {calib.DEFAULT_MODEL}")

    prompt = cfg["prompt"]
    expected = sha256_bytes(calib.FORWARD_TEMPLATE.encode())
    if prompt.get("base_template_sha256") != expected:
        problems.append("prompt.base_template_sha256 does not match "
                        "b2fix_arena_calib.FORWARD_TEMPLATE (frozen format)")
    if prompt.get("direction") != "forward":
        problems.append("prompt.direction must be 'forward' for STEP 3 v1")
    mb = prompt.get("memory_block", {})
    if "@@IN@@" not in mb.get("line_format", "") or \
            "@@OUT@@" not in mb.get("line_format", ""):
        problems.append("prompt.memory_block.line_format needs @@IN@@ and @@OUT@@")
    if cfg.get("round", 1) >= 2 and "@@CODE@@" not in mb.get("line_format", ""):
        problems.append("round 2: prompt.memory_block.line_format needs "
                        "@@CODE@@ (full episode: code + input + true output)")
    rb = prompt.get("rule_block", {})
    if "@@RULE@@" not in rb.get("line_format", ""):
        problems.append("prompt.rule_block.line_format needs @@RULE@@")
    tpl = prompt.get("distill_template", "")
    for token in ("@@CODE@@", "@@EXAMPLES@@", "RULE:"):
        if token not in tpl:
            problems.append(f"prompt.distill_template needs {token}")

    fams = cfg["families"]
    arena, hold = fams.get("arena", []), fams.get("hold", [])
    for name in arena + hold:
        if name not in ladder.FAMILY_BY_NAME:
            problems.append(f"unknown family {name}")
    if set(arena) & set(hold):
        problems.append("arena and hold families overlap")
    for name in arena:
        if name in ladder.FAMILY_BY_NAME and ladder.FAMILY_BY_NAME[name]["hold"]:
            problems.append(f"arena family {name} is a ladder HOLD family")
    for name in hold:
        if name in ladder.FAMILY_BY_NAME and not ladder.FAMILY_BY_NAME[name]["hold"]:
            problems.append(f"hold family {name} is not a ladder HOLD family")
    for name in fams.get("excluded_families", {}):
        if name not in ladder.FAMILY_BY_NAME:
            problems.append(f"unknown excluded family {name}")
        if name in arena or name in hold:
            problems.append(f"excluded family {name} is still in arena/hold")
    for name in fams.get("pending_v11", {}).get("new_families", []):
        if name not in ladder.FAMILY_BY_NAME:
            problems.append(f"unknown pending v11 family {name}")
    if not arena:
        problems.append("arena family list is empty")

    inst = cfg["instances"]
    for key in ("episodes_per_family", "eval_per_family",
                "validation_per_family", "episodes_seed", "eval_seed",
                "validation_seed"):
        if not isinstance(inst.get(key), int):
            problems.append(f"instances.{key} must be an int")
        elif key.endswith("_per_family") and inst[key] < 1:
            problems.append(f"instances.{key} must be >= 1")

    mem = cfg["memory"]
    if mem.get("top_k", 0) < 1:
        problems.append("memory.top_k must be >= 1")
    if mem.get("cap", 0) < 1:
        problems.append("memory.cap must be >= 1")
    if any(size > mem.get("cap", 0) for size in mem.get("report_sizes", [])):
        problems.append("memory.report_sizes must be <= memory.cap")

    rules = cfg["rules"]
    if rules.get("cap_total", 0) < 1 or rules.get("cap_per_family", 0) < 1:
        problems.append("rules caps must be >= 1")

    seeds = cfg["episode_protocol"].get("order_seeds", [])
    if not seeds or not all(isinstance(s, int) for s in seeds):
        problems.append("episode_protocol.order_seeds must be a non-empty int list")

    gate = cfg["gate"]
    if not (0.0 < gate.get("min_gain", 0.0) < 1.0):
        problems.append("gate.min_gain must be in (0, 1)")
    if gate.get("bootstrap_n", 0) < 1:
        problems.append("gate.bootstrap_n must be >= 1")

    for key, value in cfg["outputs"].items():
        if not Path(value).name.startswith("b2fix_arena_"):
            problems.append(f"outputs.{key} must keep the b2fix_arena_ prefix")
    return problems


def apply_output_names(cfg) -> None:
    """Output file names come from the frozen config (round 1 or round 2)."""
    global ROWS_NAME, SUMMARY_NAME, CKPT_NAME, DOCS_NAME
    outputs = cfg.get("outputs", {})
    ROWS_NAME = Path(outputs.get("rows", ROWS_NAME)).name
    SUMMARY_NAME = Path(outputs.get("summary", SUMMARY_NAME)).name
    CKPT_NAME = Path(outputs.get("checkpoint", CKPT_NAME)).name
    DOCS_NAME = Path(outputs.get("docs", DOCS_NAME)).name


def load_config(path=CONFIG_PATH) -> dict:
    path = Path(path)
    cfg = read_json(path)
    problems = validate_config(cfg)
    if problems:
        raise SystemExit("invalid arena config: " + "; ".join(problems))
    cfg["_path"] = str(path)
    cfg["_sha256"] = sha256_file(path)
    apply_output_names(cfg)
    return cfg


def family_dicts(names) -> list:
    return [ladder.FAMILY_BY_NAME[name] for name in names]


# ---------------------------------------------------------------------------
# Frozen prompt assembly (base template from the calibration, blocks from cfg)
# ---------------------------------------------------------------------------
def indent_code(code) -> str:
    """Indent the continuation lines of the episode code inside the list item."""
    return str(code).replace("\n", "\n  ")


def memory_line(cfg, entry) -> str:
    fmt = cfg["prompt"]["memory_block"]["line_format"]
    return (fmt.replace("@@CODE@@", indent_code(entry["code"]))
               .replace("@@IN@@", entry["input_expr"])
               .replace("@@OUT@@", entry["canonical_output"]))


def memory_block(cfg, entries) -> str:
    if not entries:
        return ""
    header = cfg["prompt"]["memory_block"]["header"]
    return "\n".join([header] + [memory_line(cfg, e) for e in entries])


def rule_block(cfg, rules) -> str:
    if not rules:
        return ""
    fmt = cfg["prompt"]["rule_block"]["line_format"]
    header = cfg["prompt"]["rule_block"]["header"]
    return "\n".join([header] + [fmt.replace("@@RULE@@", r["text"]) for r in rules])


def forward_prompt(cfg, row, memory_entries=(), rules=()) -> str:
    prompt = calib.forward_prompt(row)
    blocks = [b for b in (rule_block(cfg, rules), memory_block(cfg, memory_entries)) if b]
    if not blocks:
        return prompt
    marker = f"Input: x = {row['input_expr']}"
    if marker not in prompt:
        raise SystemExit(f"frozen prompt lost its Input line for {row['id']}")
    return prompt.replace(marker, "\n\n".join(blocks) + "\n\n" + marker, 1)


def distill_prompt(cfg, code, examples) -> str:
    lines = "\n".join(f"- x = {row['input_expr']} -> {row['canonical_output']}"
                      for row in examples)
    return (cfg["prompt"]["distill_template"]
            .replace("@@CODE@@", code)
            .replace("@@EXAMPLES@@", lines))


def clean_rule(text):
    """Accept any non-empty natural-language rule (round 2: no parser gate).

    Strips an optional leading ``RULE:`` marker, backticks and whitespace;
    rejects only an empty result.
    """
    if not text:
        return None
    rule = str(text).strip()
    rule = rule.strip("`").strip()
    rule = re.sub(r"(?is)^\s*RULE\s*:\s*", "", rule)
    rule = rule.replace("`", "").strip()
    return rule or None


# ---------------------------------------------------------------------------
# Calibration keys (strict no-leakage against the Step 2 calibration rows)
# ---------------------------------------------------------------------------
def calib_forward_key(row):
    """Rebuild the ladder dedupe key of a graded calibration forward row.

    Calibration rows do not store ``code``: it is embedded verbatim in the
    frozen forward prompt between the ```python fence and the closing fence
    (exactly ``ladder.forward_code(fam, param)``).  The input expression is
    ``repr(row['input'])``, as in ``ladder._row_key``.
    """
    prompt = row.get("prompt") or ""
    match = CODE_BLOCK_RE.search(prompt)
    if not match:
        raise SystemExit(f"calibration row {row.get('id')!r} has no code block")
    return ("forward", row["family"], match.group(1), repr(row["input"]))


def load_calib_keys(paths=CALIB_ROWS) -> set:
    """All forward calibration keys (v1.0 and v1.1), for the dedupe set."""
    keys = set()
    for path in paths:
        path = Path(path)
        if not path.exists():
            raise SystemExit(f"missing calibration rows for no-leakage: {path}")
        for row in read_jsonl(path):
            if row.get("direction") != "forward":
                continue
            keys.add(calib_forward_key(row))
    return keys


# ---------------------------------------------------------------------------
# Fresh instances (same generator API and dedupe discipline as calibration)
# ---------------------------------------------------------------------------
def generate_family_rows(frozen_rows, families, target, seed, extra_used=None,
                         split_tag="arena_fresh", max_rounds=400) -> dict:
    used = {ladder._row_key(r) for r in frozen_rows}
    if extra_used:
        used |= set(extra_used)
    rng = random.Random(seed)
    seq = defaultdict(int)
    counts = Counter()
    rows = []
    for _round in range(1, max_rounds + 1):
        if all(counts[fam["name"]] >= target for fam in families):
            break
        for fam in families:
            if counts[fam["name"]] >= target:
                continue
            for param in sorted(fam["params"]):
                if counts[fam["name"]] >= target:
                    break
                row = ladder._make_forward(fam, param, "arena", split_tag,
                                           rng, used, seq[fam["name"]])
                if row is None:
                    continue
                seq[fam["name"]] += 1
                rows.append(row)
                counts[fam["name"]] += 1
    frozen_keys = {ladder._row_key(r) for r in frozen_rows}
    keys = [ladder._row_key(r) for r in rows]
    return {
        "rows": rows,
        "counts": {fam["name"]: counts[fam["name"]] for fam in families},
        "short": {fam["name"]: counts[fam["name"]] for fam in families
                  if counts[fam["name"]] < target},
        "n_overlap_frozen": len(set(keys) & frozen_keys),
        "duplicates": len(keys) - len(set(keys)),
    }


def build_instances(cfg, frozen_rows, calib_keys=None) -> dict:
    inst = cfg["instances"]
    if calib_keys is None:
        calib_keys = load_calib_keys()
    arena = family_dicts(cfg["families"]["arena"])
    hold = family_dicts(cfg["families"]["hold"])
    episodes = generate_family_rows(
        frozen_rows, arena, inst["episodes_per_family"], inst["episodes_seed"],
        extra_used=calib_keys, split_tag="arena_episode")
    eval_used = calib_keys | {ladder._row_key(r) for r in episodes["rows"]}
    evalset = generate_family_rows(
        frozen_rows, arena + hold, inst["eval_per_family"], inst["eval_seed"],
        extra_used=eval_used, split_tag="arena_eval")
    val_used = eval_used | {ladder._row_key(r) for r in evalset["rows"]}
    validation = generate_family_rows(
        frozen_rows, arena, inst["validation_per_family"],
        inst["validation_seed"], extra_used=val_used,
        split_tag="arena_validation")

    ep_keys = {ladder._row_key(r) for r in episodes["rows"]}
    ev_keys = {ladder._row_key(r) for r in evalset["rows"]}
    va_keys = {ladder._row_key(r) for r in validation["rows"]}
    cross = {
        "episodes_vs_eval": len(ep_keys & ev_keys),
        "episodes_vs_validation": len(ep_keys & va_keys),
        "eval_vs_validation": len(ev_keys & va_keys),
    }
    for keys, entry in ((ep_keys, episodes), (ev_keys, evalset),
                        (va_keys, validation)):
        entry["n_overlap_calib"] = len(keys & calib_keys)
        entry["n_calib_keys"] = len(calib_keys)
    return {"episodes": episodes, "eval": evalset,
            "validation": validation, "cross_overlap": cross}


def rows_by_family(rows) -> dict:
    out = defaultdict(list)
    for row in rows:
        out[row["family"]].append(row)
    return dict(out)


# ---------------------------------------------------------------------------
# Episodic memory (C1)
# ---------------------------------------------------------------------------
def tokens(text) -> set:
    return set(TOKEN_RE.findall(text))


def entry_text(item) -> str:
    return item["code"] + "\nInput: x = " + item["input_expr"]


def similarity(a, b) -> float:
    ta, tb = tokens(a), tokens(b)
    union = ta | tb
    if not union:
        return 1.0
    return len(ta & tb) / len(union)


def memory_utility(entry) -> float:
    return entry["hits"] * (entry["helpful"] + 1) / (entry["hits"] + 2)


class EpisodicMemory:
    """Verified episodes with top-k similarity retrieval and utility eviction."""

    def __init__(self, cap, top_k, entries=None, next_seq=0):
        self.cap = int(cap)
        self.top_k = int(top_k)
        self.entries = [dict(e) for e in (entries or [])]
        self.next_seq = int(next_seq)
        self.evicted = 0

    @classmethod
    def from_json(cls, cap, top_k, data):
        return cls(cap, top_k, data.get("entries"), data.get("next_seq", 0))

    def to_json(self) -> dict:
        return {"entries": self.entries, "next_seq": self.next_seq,
                "evicted": self.evicted}

    def add(self, entry) -> dict:
        item = dict(entry)
        item.setdefault("hits", 0)
        item.setdefault("helpful", 0)
        item["seq"] = self.next_seq
        self.next_seq += 1
        self.entries.append(item)
        return item

    def retrieve(self, row, k=None, exclude_family=False) -> list:
        k = self.top_k if k is None else int(k)
        query = entry_text(row)
        scored = []
        for entry in self.entries:
            if exclude_family and entry["family"] == row["family"]:
                continue
            scored.append((similarity(query, entry_text(entry)),
                           -entry["seq"], entry))
        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        top = [item[2] for item in scored[:k]]
        for entry in top:
            entry["hits"] += 1
        return top

    def record_outcome(self, retrieved, true_canon) -> None:
        for entry in retrieved:
            if entry["canonical_output"] == true_canon:
                entry["helpful"] += 1

    def evict_if_needed(self) -> int:
        removed = 0
        while len(self.entries) > self.cap:
            victim = min(self.entries,
                         key=lambda e: (memory_utility(e), e["seq"]))
            self.entries.remove(victim)
            removed += 1
        self.evicted += removed
        return removed

    def ranked(self) -> list:
        return sorted(self.entries,
                      key=lambda e: (-memory_utility(e), e["seq"]))

    def truncated(self, size) -> "EpisodicMemory":
        return EpisodicMemory(self.cap, self.top_k,
                              self.ranked()[:int(size)], self.next_seq)

    def family_counts(self) -> dict:
        return dict(sorted(Counter(e["family"] for e in self.entries).items()))


# ---------------------------------------------------------------------------
# Verified rules (C2)
# ---------------------------------------------------------------------------
def rule_utility(rule) -> float:
    return rule["hits"] * (rule["helpful"] + 1) / (rule["hits"] + 2)


class RuleBook:
    """Family-scoped rules with a total cap, a per-family cap and utility eviction."""

    def __init__(self, cap_total, cap_per_family, rules=None, next_seq=0):
        self.cap_total = int(cap_total)
        self.cap_per_family = int(cap_per_family)
        self.rules = [dict(r) for r in (rules or [])]
        self.next_seq = int(next_seq)
        self.evicted = 0

    @classmethod
    def from_json(cls, cap_total, cap_per_family, data):
        return cls(cap_total, cap_per_family, data.get("rules"),
                   data.get("next_seq", 0))

    def to_json(self) -> dict:
        return {"rules": self.rules, "next_seq": self.next_seq,
                "evicted": self.evicted}

    def add(self, family, text) -> dict:
        rule = {"rule_id": f"rule-{self.next_seq:04d}", "family": family,
                "text": text, "hits": 0, "helpful": 0, "seq": self.next_seq}
        self.next_seq += 1
        self.rules.append(rule)
        return rule

    def retrieve(self, family) -> list:
        chosen = sorted([r for r in self.rules if r["family"] == family],
                        key=lambda r: (-rule_utility(r), r["seq"]))
        chosen = chosen[:self.cap_per_family]
        for rule in chosen:
            rule["hits"] += 1
        return chosen

    def record_outcome(self, chosen, passed) -> None:
        if passed:
            for rule in chosen:
                rule["helpful"] += 1

    def evict_if_needed(self) -> int:
        removed = 0
        while True:
            per_family = defaultdict(list)
            for rule in self.rules:
                per_family[rule["family"]].append(rule)
            over_family = next((fam for fam, rs in sorted(per_family.items())
                                if len(rs) > self.cap_per_family), None)
            if len(self.rules) <= self.cap_total and over_family is None:
                break
            pool = (self.rules if len(self.rules) > self.cap_total
                    else per_family[over_family])
            victim = min(pool, key=lambda r: (rule_utility(r), r["seq"]))
            self.rules.remove(victim)
            removed += 1
        self.evicted += removed
        return removed


def loo_keep_decision(pass_with, pass_without) -> bool:
    """Pre-registered round-2 keep test: strictly more passes with the rule.

    Leave-one-out over the stored training episodes of the family; ties are
    NOT kept.
    """
    return int(pass_with) > int(pass_without)


# ---------------------------------------------------------------------------
# Metrics, bootstrap and gate
# ---------------------------------------------------------------------------
def accuracy(rows):
    if not rows:
        return None
    return sum(1 for r in rows if r["pass"]) / len(rows)


def family_values(rows) -> dict:
    out = defaultdict(list)
    for row in rows:
        out[row["family"]].append(1 if row["pass"] else 0)
    return dict(out)


def family_accuracy(rows) -> dict:
    return {fam: sum(v) / len(v) for fam, v in sorted(family_values(rows).items())}


def family_bootstrap_stats(values_by_family, n_boot, seed) -> list:
    families = sorted(values_by_family)
    if not families:
        return []
    rng = random.Random(seed)
    stats = []
    for _ in range(n_boot):
        values = []
        for _ in families:
            fam = families[rng.randrange(len(families))]
            values.extend(values_by_family[fam])
        stats.append(sum(values) / len(values))
    stats.sort()
    return stats


def ci95(stats) -> list:
    if not stats:
        return [None, None]
    n = len(stats)
    return [stats[int(0.025 * (n - 1))], stats[int(0.975 * (n - 1))]]


def family_diff_values(rows, ref_rows) -> dict:
    ref = {r["id"]: 1 if r["pass"] else 0 for r in ref_rows}
    out = defaultdict(list)
    for row in rows:
        if row["id"] in ref:
            out[row["family"]].append((1 if row["pass"] else 0) - ref[row["id"]])
    return dict(out)


def gate_report(contestant_rows, c0_rows, prior_rows, shuffled_rows,
                hold_rows, hold_c0_rows, n_boot, boot_seed,
                min_gain=0.10, hold_margin=-0.05) -> dict:
    acc = accuracy(contestant_rows)
    controls = {"C0": accuracy(c0_rows), "prior": accuracy(prior_rows),
                "shuffled": accuracy(shuffled_rows)}
    known = [v for v in controls.values() if v is not None]
    max_control = max(known) if known else None
    gain = (acc - max_control) if (acc is not None and max_control is not None) else None

    stats = family_bootstrap_stats(family_values(contestant_rows), n_boot,
                                   boot_seed)
    ci = ci95(stats)
    gain_ci = ([ci[0] - max_control, ci[1] - max_control]
               if ci[0] is not None and max_control is not None else [None, None])

    fam_acc = family_accuracy(contestant_rows)
    ctrl_fam = defaultdict(lambda: -1.0)
    for rows in (c0_rows, prior_rows, shuffled_rows):
        for fam, value in family_accuracy(rows).items():
            ctrl_fam[fam] = max(ctrl_fam[fam], value)
    positive = sorted(fam for fam in fam_acc if fam_acc[fam] > ctrl_fam[fam])
    n_families = len(fam_acc)
    majority = n_families > 0 and len(positive) > n_families / 2

    hold_stats = family_bootstrap_stats(family_diff_values(hold_rows, hold_c0_rows),
                                        n_boot, boot_seed + 1)
    hold_ci = ci95(hold_stats)
    hold_point = None
    diffs = family_diff_values(hold_rows, hold_c0_rows)
    if diffs:
        flat = [v for values in diffs.values() for v in values]
        hold_point = sum(flat) / len(flat)
    # "within CI of C0": 0 lies in (or below) the 95% CI of the paired
    # difference, i.e. the upper bound is >= 0.  The -5pp margin is reported
    # for information only, never used for the gate.
    hold_ok = hold_ci[1] is not None and hold_ci[1] >= 0.0
    hold_within_margin = (hold_ci[1] is not None and hold_ci[1] >= hold_margin)

    gain_ok = gain is not None and gain >= min_gain
    ci_ok = gain_ci[0] is not None and gain_ci[0] > 0
    return {
        "n_contestant": len(contestant_rows),
        "accuracy": acc,
        "control_accuracy": controls,
        "max_control": max_control,
        "gain": gain,
        "gain_ci95": gain_ci,
        "gain_ge_min": gain_ok,
        "ci_above_zero": ci_ok,
        "families_positive": positive,
        "families_total": n_families,
        "majority_positive": majority,
        "hold_accuracy": accuracy(hold_rows),
        "hold_c0_accuracy": accuracy(hold_c0_rows),
        "hold_diff_point": hold_point,
        "hold_diff_ci95": hold_ci,
        "hold_ok": hold_ok,
        "hold_within_5pp": hold_within_margin,
        "pass": bool(gain_ok and ci_ok and majority and hold_ok),
    }


# ---------------------------------------------------------------------------
# Sandbox verification of episodes
# ---------------------------------------------------------------------------
def sandbox_true_output(fam, row):
    res = ladder.run_program(ladder.forward_program(fam, row["param"],
                                                   row["input"]))
    if not res["ok"]:
        return None
    try:
        return ladder.canon(res["value"])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Model-backed evaluation of a set of rows
# ---------------------------------------------------------------------------
class ModelHandle:
    def __init__(self, model_id, device):
        self.model_id = model_id
        self.device = device
        self.model = None
        self.tok = None

    def get(self):
        if self.model is None:
            step(f"loading base model {self.model_id} on {self.device}")
            self.model, self.tok = load_model(self.model_id, self.device)
        return self.model, self.tok


def generate_texts(model, tok, device, prompts, max_new_tokens, batch_size) -> list:
    return calib.generate_texts(model, tok, device, prompts, max_new_tokens,
                                batch_size)


def evaluate_rows(model, tok, device, cfg, rows, memory=None, rulebook=None,
                  exclude_family=False, meta=None) -> list:
    gen = cfg["generation"]
    prompts, mems, rules = [], [], []
    for row in rows:
        mem = (memory.retrieve(row, exclude_family=exclude_family)
               if memory is not None else [])
        rl = rulebook.retrieve(row["family"]) if rulebook is not None else []
        prompts.append(calib.render_prompt(
            tok, forward_prompt(cfg, row, mem, rl)))
        mems.append(mem)
        rules.append(rl)
    texts = generate_texts(model, tok, device, prompts,
                           gen["max_new_tokens"], gen["batch_size"])
    if len(texts) != len(rows):
        raise SystemExit(f"generation count mismatch: {len(texts)} != {len(rows)}")
    records = []
    for row, text, mem, rl in zip(rows, texts, mems, rules):
        res = calib.grade_forward(row, text)
        if memory is not None:
            memory.record_outcome(mem, row["canonical_output"])
            memory.evict_if_needed()
        if rulebook is not None:
            rulebook.record_outcome(rl, res["pass"])
            rulebook.evict_if_needed()
        record = dict(meta or {})
        record.update({
            "id": row["id"],
            "level": row["level"],
            "family": row["family"],
            "direction": row["direction"],
            "pass": bool(res["pass"]),
            "parsed": res.get("parsed"),
            "failure": res["failure"],
            "expected": row["canonical_output"],
            "answer_text": text,
            "n_memory": len(mem),
            "n_rules": len(rl),
        })
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Oracle-memory control (round 2)
# ---------------------------------------------------------------------------
def oracle_entries_for_row(cfg, row, k) -> list:
    """Up to k full episodes of the SAME function instance on OTHER inputs.

    Deterministic from the family fn: fresh inputs sampled with a seed derived
    from the eval row id, excluding the eval row's own input.  The eval row's
    input/output is never stored or used in its own oracle memory.
    """
    fam = ladder.FAMILY_BY_NAME[row["family"]]
    rng = random.Random(f"oracle:{row['id']}")
    seen = {row["input_expr"]}
    entries = []
    tries = 0
    while len(entries) < int(k) and tries < 500:
        tries += 1
        x = fam["sample"](rng)
        key = repr(x)
        if key in seen:
            continue
        seen.add(key)
        try:
            y = fam["fn"](row["param"], x)
        except Exception:
            continue
        entries.append({"family": fam["name"], "level": row["level"],
                        "code": row["code"], "input_expr": key,
                        "canonical_output": ladder.canon(y),
                        "output_type": type(y).__name__, "oracle": True})
    return entries


def evaluate_oracle_rows(model, tok, device, cfg, rows, k, meta=None) -> list:
    """Oracle memory control on the same eval instances, same prompts/grading."""
    gen = cfg["generation"]
    prompts, entries_by_row = [], []
    for row in rows:
        entries = oracle_entries_for_row(cfg, row, k)
        if any(e["input_expr"] == row["input_expr"] for e in entries):
            raise SystemExit(f"oracle memory leaked the eval input for {row['id']}")
        entries_by_row.append(entries)
        prompts.append(calib.render_prompt(
            tok, forward_prompt(cfg, row, entries)))
    texts = generate_texts(model, tok, device, prompts,
                           gen["max_new_tokens"], gen["batch_size"])
    if len(texts) != len(rows):
        raise SystemExit(f"generation count mismatch: {len(texts)} != {len(rows)}")
    records = []
    for row, text, entries in zip(rows, texts, entries_by_row):
        res = calib.grade_forward(row, text)
        record = dict(meta or {})
        record.update({
            "id": row["id"], "level": row["level"], "family": row["family"],
            "direction": row["direction"], "pass": bool(res["pass"]),
            "parsed": res.get("parsed"), "failure": res["failure"],
            "expected": row["canonical_output"], "answer_text": text,
            "n_memory": len(entries), "n_rules": 0,
            "oracle_inputs": [e["input_expr"] for e in entries],
        })
        records.append(record)
    return records


# ---------------------------------------------------------------------------
# Memory wiring preflight (GPU only; real model, real memory; never stubbed)
# ---------------------------------------------------------------------------
def swapped_memory_entries(memory, row, k) -> list:
    """Control memory set: other-family episodes first, then a reversed set."""
    others = [e for e in memory.ranked() if e["family"] != row["family"]]
    if others:
        return others[:k]
    entries = memory.ranked()
    return list(reversed(entries))[:k] if len(entries) >= 2 else []


def wiring_probe(cfg, tok, row, retrieved, memory) -> dict:
    """Build the real and swapped C1 prompts and run the verbatim check (a).

    Round 2: the memory line carries the full verified episode (indented
    function code, input and true output), so every retrieved memory line
    text must appear verbatim in the prompt, together with the indented code
    and the input expression.
    """
    prompt = calib.render_prompt(tok, forward_prompt(cfg, row, retrieved))
    lines = [memory_line(cfg, e) for e in retrieved]
    missing_lines = [e.get("episode_id") for e, line in zip(retrieved, lines)
                     if line not in prompt]
    missing_inputs = [e["input_expr"] for e in retrieved
                      if f"x = {e['input_expr']}" not in prompt]
    if missing_lines:
        raise SystemExit(
            "wiring preflight failed: retrieved memory line missing verbatim "
            f"from the C1 prompt for {row['id']}: {missing_lines}")
    if missing_inputs:
        raise SystemExit(
            "wiring preflight failed: retrieved memory input missing from "
            f"the C1 prompt for {row['id']}: {missing_inputs}")
    present = [line for line in lines if line in prompt]
    swapped = swapped_memory_entries(memory, row, len(retrieved))
    swapped_prompt = (calib.render_prompt(tok, forward_prompt(cfg, row, swapped))
                      if swapped else None)
    return {"prompt": prompt, "memory_lines_present": len(present),
            "memory_lines_total": len(lines),
            "swapped": swapped, "swapped_prompt": swapped_prompt}


def wiring_preflight(model, tok, device, cfg, eval_by_family, memory, step_fn,
                     max_tries=4) -> dict:
    """Real-memory preflight before any contestant evaluation.

    (a) retrieved memory must be inserted verbatim in the C1 prompt,
    (b) greedy generation with the real memory prompt must differ from a
        swapped memory prompt; up to ``max_tries`` fresh LEARN eval rows.
    Any failure aborts the run.
    """
    gen = cfg["generation"]
    tries = []
    for fam_name in list(cfg["families"]["arena"])[:max_tries]:
        rows = eval_by_family.get(fam_name) or []
        if not rows:
            continue
        row = rows[0]
        retrieved = memory.retrieve(row, k=cfg["memory"]["top_k"])
        if len(retrieved) < 2:
            tries.append({"id": row["id"], "skipped": "not_enough_memory"})
            continue
        probe = wiring_probe(cfg, tok, row, retrieved, memory)
        if probe["swapped_prompt"] is None or \
                probe["swapped_prompt"] == probe["prompt"]:
            tries.append({"id": row["id"], "skipped": "no_distinct_swap"})
            continue
        real_text = generate_texts(model, tok, device, [probe["prompt"]],
                                   gen["max_new_tokens"], 1)[0]
        swapped_text = generate_texts(model, tok, device,
                                      [probe["swapped_prompt"]],
                                      gen["max_new_tokens"], 1)[0]
        differ = real_text.strip() != swapped_text.strip()
        tries.append({"id": row["id"], "family": fam_name,
                      "memory_lines_present": probe["memory_lines_present"],
                      "memory_lines_total": probe["memory_lines_total"],
                      "outputs_differ": differ,
                      "real_answer": real_text[:160],
                      "swapped_answer": swapped_text[:160]})
        step_fn(f"wiring preflight {row['id']}: lines="
                f"{probe['memory_lines_present']}/{probe['memory_lines_total']} "
                f"outputs_differ={differ}")
        if differ:
            return {"ok": True, "checked_row": row["id"], "tries": tries}
    raise SystemExit(
        "wiring preflight failed: swapping the retrieved memory never changed "
        f"the greedy output on up to {max_tries} fresh LEARN eval rows: {tries}")


# ---------------------------------------------------------------------------
# Training units: episode working (C1) and rule distillation (C2)
# ---------------------------------------------------------------------------
def work_episodes(model, tok, device, cfg, episodes_by_family, seed, step_fn):
    mem_cfg = cfg["memory"]
    gen = cfg["generation"]
    memory = EpisodicMemory(mem_cfg["cap"], mem_cfg["top_k"])
    order = []
    for fam_name in sorted(episodes_by_family):
        rows = list(episodes_by_family[fam_name])
        random.Random(f"{seed}:{fam_name}").shuffle(rows)
        order.extend(rows)
    stored = skipped = passed = 0
    for i, row in enumerate(order, 1):
        fam = ladder.FAMILY_BY_NAME[row["family"]]
        true_canon = sandbox_true_output(fam, row)
        if true_canon is None:
            skipped += 1
            continue
        retrieved = memory.retrieve(row)
        prompt = calib.render_prompt(tok, forward_prompt(cfg, row, retrieved))
        text = generate_texts(model, tok, device, [prompt],
                              gen["max_new_tokens"], 1)[0]
        res = calib.grade_forward(row, text)
        memory.record_outcome(retrieved, true_canon)
        memory.add({
            "family": row["family"],
            "level": row["level"],
            "code": row["code"],
            "input_expr": row["input_expr"],
            "canonical_output": true_canon,
            "output_type": row.get("output_type"),
            "model_answer": res.get("parsed"),
            "model_pass": bool(res["pass"]),
            "episode_id": row["id"],
        })
        memory.evict_if_needed()
        stored += 1
        passed += 1 if res["pass"] else 0
        if i % 10 == 0 or i == len(order):
            step_fn(f"episodes {i}/{len(order)} stored={stored} "
                    f"mem={len(memory.entries)} evicted={memory.evicted} "
                    f"pass={passed}")
    stats = {"n_order": len(order), "stored": stored,
             "skipped_sandbox": skipped, "pass": passed,
             "pass_rate": passed / stored if stored else None,
             "evicted": memory.evicted,
             "family_counts": memory.family_counts()}
    return memory, stats


def entry_as_row(entry) -> dict:
    """Rebuild the graded forward row of a stored episode (for LOO prompts)."""
    return {"id": entry.get("episode_id"),
            "level": entry.get("level"),
            "family": entry["family"],
            "direction": "forward",
            "code": entry["code"],
            "input_expr": entry["input_expr"],
            "canonical_output": entry["canonical_output"],
            "output_type": entry.get("output_type")}


def leave_one_out_rule(model, tok, device, cfg, memory, family, rule_text) -> dict:
    """Round-2 keep test: leave-one-out over the stored episodes (E=8).

    For each stored episode i of the family, the prompt is built with episode
    i EXCLUDED from memory (so the model cannot copy it), and the base model
    is evaluated with the rule ON vs OFF.  The rule is kept iff the total
    number of passes with the rule is strictly greater than without it (ties
    are not kept).
    """
    cluster = [e for e in memory.entries if e["family"] == family]
    prompts_on, prompts_off, rows = [], [], []
    for entry in cluster:
        row = entry_as_row(entry)
        others = EpisodicMemory(
            memory.cap, memory.top_k,
            [dict(e) for e in memory.entries
             if e.get("episode_id") != entry.get("episode_id")])
        mem_entries = others.retrieve(row)
        rows.append(row)
        prompts_off.append(calib.render_prompt(
            tok, forward_prompt(cfg, row, mem_entries, [])))
        prompts_on.append(calib.render_prompt(
            tok, forward_prompt(cfg, row, mem_entries, [{"text": rule_text}])))
    gen = cfg["generation"]
    texts_off = generate_texts(model, tok, device, prompts_off,
                               gen["max_new_tokens"], gen["batch_size"])
    texts_on = generate_texts(model, tok, device, prompts_on,
                              gen["max_new_tokens"], gen["batch_size"])
    pass_off = sum(1 for row, text in zip(rows, texts_off)
                   if calib.grade_forward(row, text)["pass"])
    pass_on = sum(1 for row, text in zip(rows, texts_on)
                  if calib.grade_forward(row, text)["pass"])
    return {"n": len(cluster), "pass_without": pass_off, "pass_with": pass_on,
            "keep": loo_keep_decision(pass_on, pass_off),
            "episode_ids": [e.get("episode_id") for e in cluster]}


def distill_rules(model, tok, device, cfg, memory, seed, step_fn):
    rules_cfg = cfg["rules"]
    book = RuleBook(rules_cfg["cap_total"], rules_cfg["cap_per_family"])
    candidates = []
    rejected = []
    loo_comparisons = 0
    loo_generations = 0
    for fam_name in sorted(cfg["families"]["arena"]):
        cluster = [e for e in memory.entries if e["family"] == fam_name]
        if not cluster:
            rejected.append({"family": fam_name, "reason": "no_cluster"})
            continue
        examples = cluster[:rules_cfg["cluster_examples"]]
        prompt = calib.render_prompt(
            tok, distill_prompt(cfg, examples[0]["code"], examples))
        text = generate_texts(model, tok, device, [prompt],
                              cfg["generation"]["max_new_tokens"], 1)[0]
        rule_text = clean_rule(text)
        if rule_text is None:
            rejected.append({"family": fam_name, "reason": "empty_rule",
                             "raw": text[:300]})
            continue
        loo = leave_one_out_rule(model, tok, device, cfg, memory, fam_name,
                                 rule_text)
        loo_comparisons += 1
        loo_generations += 2 * loo["n"]
        keep = loo["keep"]
        candidate = {
            "family": fam_name,
            "text": rule_text,
            "raw": text[:300],
            "loo_n": loo["n"],
            "loo_pass_without": loo["pass_without"],
            "loo_pass_with": loo["pass_with"],
            "kept": keep,
        }
        candidates.append(candidate)
        if keep:
            book.add(fam_name, rule_text)
            book.evict_if_needed()
        else:
            rejected.append(candidate)
        step_fn(f"rule {fam_name}: {'KEPT' if keep else 'rejected'} "
                f"LOO without={loo['pass_without']}/{loo['n']} "
                f"with={loo['pass_with']}/{loo['n']}")
    kept = [r["text"] for r in book.rules]
    examples = [c["text"] for c in candidates if c["kept"]][:5]
    examples += [c["text"] for c in candidates if not c["kept"]][:max(0, 5 - len(examples))]
    return book, {"candidates": candidates,
                  "kept": kept,
                  "kept_per_family": dict(sorted(
                      Counter(r["family"] for r in book.rules).items())),
                  "example_rules": examples,
                  "loo_comparisons": loo_comparisons,
                  "loo_generations": loo_generations,
                  "rejected": rejected}


# ---------------------------------------------------------------------------
# Units (checkpoint granularity: contestant x family x seed)
# ---------------------------------------------------------------------------
def build_units(cfg) -> list:
    arena = cfg["families"]["arena"]
    hold = cfg["families"]["hold"]
    seeds = cfg["episode_protocol"]["order_seeds"]
    units = []
    for seed in seeds:
        units.append({"kind": "train", "seed": seed, "key": f"train/seed{seed}"})
        units.append({"kind": "rules", "seed": seed, "key": f"rules/seed{seed}"})
    for fam in arena + hold:
        units.append({"kind": "eval", "contestant": "C0", "seed": None,
                      "mem_size": None, "family": fam,
                      "key": f"eval/C0/{fam}"})
        units.append({"kind": "eval", "contestant": "prior", "seed": None,
                      "mem_size": None, "family": fam,
                      "key": f"eval/prior/{fam}"})
        units.append({"kind": "eval", "contestant": "oracle", "seed": None,
                      "mem_size": None, "family": fam,
                      "key": f"eval/oracle/{fam}"})
    for seed in seeds:
        for fam in arena + hold:
            for contestant in ("C1", "shuffled", "C2"):
                units.append({"kind": "eval", "contestant": contestant,
                              "seed": seed,
                              "mem_size": (cfg["memory"]["cap"]
                                           if contestant == "C1" else None),
                              "family": fam,
                              "key": f"eval/{contestant}/seed{seed}/{fam}"})
    for seed in cfg["memory"]["report_sizes_seeds"]:
        for size in cfg["memory"]["report_sizes"]:
            if size == cfg["memory"]["cap"]:
                continue
            for fam in arena:
                units.append({"kind": "eval", "contestant": "C1",
                              "seed": seed, "mem_size": size, "family": fam,
                              "key": f"eval/C1size{size}/seed{seed}/{fam}"})
    return units


def eval_meta(unit) -> dict:
    return {"contestant": unit["contestant"], "seed": unit["seed"],
            "mem_size": unit["mem_size"], "unit": unit["key"]}


def contestant_label(record) -> str:
    label = record["contestant"]
    if record["seed"] is not None:
        label += f"/seed{record['seed']}"
    if record["mem_size"] is not None:
        label += f"/mem{record['mem_size']}"
    return label


# ---------------------------------------------------------------------------
# Run (GPU path, never launched by this agent)
# ---------------------------------------------------------------------------
def ladder_hashes() -> dict:
    return calib.ladder_hashes()


def _snapshot_outputs() -> dict:
    out = {}
    for folder, pattern in ((RUNS, "b2fix_arena_eval*"),
                            (DOCS, DOCS_NAME)):
        paths = ([folder / pattern] if pattern == DOCS_NAME
                 else sorted(folder.glob(pattern)))
        for path in paths:
            if not path.exists():
                continue
            stat = path.stat()
            out[str(path)] = (stat.st_mtime_ns, stat.st_size,
                              sha256_file(path) if path.is_file() else None)
    return out


def load_existing_rows(rows_path, ckpt) -> dict:
    records = defaultdict(list)
    if not rows_path.exists():
        return records
    for rec in read_jsonl(rows_path):
        unit = rec.get("unit")
        entry = ckpt.get("units", {}).get(unit)
        if entry and entry.get("complete"):
            records[unit].append(rec)
    return records


def new_checkpoint(cfg, device) -> dict:
    return {"config_sha256": cfg["_sha256"], "model": cfg["model"],
            "device": device, "units": {}, "memory": {}, "rules": {},
            "wiring_preflight": {}}


def checkpoint_compatible(ckpt, cfg) -> bool:
    return ckpt.get("config_sha256") == cfg["_sha256"]


def run(args, cfg) -> int:
    t0 = time.time()
    RUNS.mkdir(exist_ok=True)
    DOCS.mkdir(exist_ok=True)
    device = args.device or cfg["device_default"]

    units = build_units(cfg)
    total_steps = 6 + len(units)
    progress = {"i": 0}

    def step_next(msg):
        progress["i"] += 1
        step(f"{progress['i']}/{total_steps} {msg}")

    step_next("hashes + frozen ladder check")
    if not LADDER_ROWS.exists():
        raise SystemExit(f"missing frozen ladder rows: {LADDER_ROWS}")
    frozen_rows = read_jsonl(LADDER_ROWS)
    ladder_before = ladder_hashes()
    frozen_expected = read_json(LADDER_HASHES).get(LADDER_ROWS.name)
    if frozen_expected and ladder_before["ladder_rows"] != frozen_expected:
        raise SystemExit("frozen ladder rows hash does not match "
                         "runs/b2fix_arena_hashes.json")
    model_sha_before = base_safetensors_sha256()

    step_next("building fresh instances")
    instances = build_instances(cfg, frozen_rows)
    for name in ("episodes", "eval", "validation"):
        if instances[name]["short"]:
            raise SystemExit(f"could not reach target instances ({name}): "
                             f"{instances[name]['short']}")
        if instances[name]["n_overlap_frozen"] or instances[name]["duplicates"]:
            raise SystemExit(f"{name} instances overlap frozen ladder rows "
                             "or contain duplicates")
        if instances[name]["n_overlap_calib"]:
            raise SystemExit(f"{name} instances overlap calibration rows")
    if any(instances["cross_overlap"].values()):
        raise SystemExit(f"instance splits overlap: {instances['cross_overlap']}")
    episodes_by_family = rows_by_family(instances["episodes"]["rows"])
    eval_by_family = rows_by_family(instances["eval"]["rows"])
    print(f"INSTANCES episodes={len(instances['episodes']['rows'])} "
          f"eval={len(instances['eval']['rows'])} "
          f"validation={len(instances['validation']['rows'])}", flush=True)

    rows_path = RUNS / ROWS_NAME
    ckpt_path = RUNS / CKPT_NAME
    if args.resume:
        if not ckpt_path.exists():
            raise SystemExit(f"missing checkpoint for --resume: {ckpt_path}")
        ckpt = read_json(ckpt_path)
        if not checkpoint_compatible(ckpt, cfg):
            raise SystemExit("checkpoint config hash differs from the current "
                             "frozen config; drop --resume to start a new run")
        records_by_unit = load_existing_rows(rows_path, ckpt)
        kept_lines = []
        for unit in units:
            if ckpt.get("units", {}).get(unit["key"], {}).get("complete"):
                kept_lines.extend(records_by_unit[unit["key"]])
        with rows_path.open("w", encoding="utf-8") as fh:
            for rec in kept_lines:
                fh.write(json.dumps(rec) + "\n")
        step_next(f"resume: {len(ckpt.get('units', {}))} units in checkpoint")
    else:
        ckpt = new_checkpoint(cfg, device)
        rows_path.write_text("")
        write_json(ckpt_path, ckpt)
    records_by_unit = defaultdict(list)
    for rec in read_jsonl(rows_path):
        records_by_unit[rec["unit"]].append(rec)

    priors = calib.frozen_priors(frozen_rows)
    handle = ModelHandle(cfg["model"], device)

    def need_model():
        return handle.get()

    for unit in units:
        key = unit["key"]
        entry = ckpt["units"].get(key, {})
        if entry.get("complete"):
            step_next(f"{key} resume-skip n={entry.get('n')}")
            continue
        if unit["kind"] == "train":
            step_next(f"{key} start")
            model, tok = need_model()
            memory, stats = work_episodes(
                model, tok, device, cfg, episodes_by_family, unit["seed"],
                step_fn=lambda m: step(f"{key} {m}"))
            ckpt.setdefault("memory", {})[f"seed{unit['seed']}"] = memory.to_json()
            ckpt["units"][key] = {"complete": True, "stored": stats["stored"],
                                 "pass": stats["pass"], "stats": stats}
            write_json(ckpt_path, ckpt)
            step_next(f"{key} done stored={stats['stored']} "
                      f"pass={stats['pass']} evicted={stats['evicted']}")
        elif unit["kind"] == "rules":
            step_next(f"{key} start")
            model, tok = need_model()
            mem_data = ckpt.get("memory", {}).get(f"seed{unit['seed']}")
            if mem_data is None:
                raise SystemExit(f"missing memory snapshot for {key}")
            memory = EpisodicMemory.from_json(cfg["memory"]["cap"],
                                              cfg["memory"]["top_k"], mem_data)
            book, stats = distill_rules(
                model, tok, device, cfg, memory,
                unit["seed"], step_fn=lambda m: step(f"{key} {m}"))
            ckpt.setdefault("rules", {})[f"seed{unit['seed']}"] = book.to_json()
            ckpt["units"][key] = {"complete": True,
                                  "kept": len(book.rules), "stats": stats}
            write_json(ckpt_path, ckpt)
            step_next(f"{key} done kept={len(book.rules)}")
        else:
            if not ckpt.get("wiring_preflight", {}).get("ok"):
                mem_data = ckpt.get("memory", {}).get(
                    f"seed{cfg['episode_protocol']['order_seeds'][0]}")
                if mem_data is None:
                    raise SystemExit("wiring preflight needs the seed-0 "
                                     "memory snapshot")
                preflight_memory = EpisodicMemory.from_json(
                    cfg["memory"]["cap"], cfg["memory"]["top_k"], mem_data)
                model, tok = need_model()
                ckpt["wiring_preflight"] = wiring_preflight(
                    model, tok, device, cfg, eval_by_family, preflight_memory,
                    step_fn=lambda m: step(f"preflight {m}"))
                write_json(ckpt_path, ckpt)
            contestant = unit["contestant"]
            seed = unit["seed"]
            size = unit["mem_size"]
            family = unit["family"]
            rows = eval_by_family[family]
            step_next(f"{key} start n={len(rows)}")
            meta = eval_meta(unit)
            if contestant == "prior":
                records = []
                for row in rows:
                    hit = bool(calib.baseline_correct(row, priors))
                    records.append({**meta, "id": row["id"],
                                    "level": row["level"],
                                    "family": row["family"],
                                    "direction": row["direction"],
                                    "pass": hit, "parsed": None,
                                    "failure": "pass" if hit else "wrong_value",
                                    "expected": row["canonical_output"],
                                    "answer_text": None, "n_memory": 0,
                                    "n_rules": 0})
            else:
                model, tok = need_model()
                if contestant == "oracle":
                    records = evaluate_oracle_rows(
                        model, tok, device, cfg, rows,
                        cfg["memory"]["top_k"], meta=meta)
                else:
                    memory = rulebook = None
                    exclude_family = False
                    if contestant in ("C1", "shuffled"):
                        mem_data = ckpt.get("memory", {}).get(f"seed{seed}")
                        if mem_data is None:
                            raise SystemExit(f"missing memory snapshot for {key}")
                        memory = EpisodicMemory.from_json(
                            cfg["memory"]["cap"], cfg["memory"]["top_k"],
                            mem_data)
                        if size is not None:
                            memory = memory.truncated(size)
                        exclude_family = contestant == "shuffled"
                    elif contestant == "C2":
                        rule_data = ckpt.get("rules", {}).get(f"seed{seed}")
                        if rule_data is None:
                            raise SystemExit(f"missing rules snapshot for {key}")
                        rulebook = RuleBook.from_json(
                            cfg["rules"]["cap_total"],
                            cfg["rules"]["cap_per_family"], rule_data)
                    records = evaluate_rows(
                        model, tok, device, cfg, rows, memory=memory,
                        rulebook=rulebook, exclude_family=exclude_family,
                        meta=meta)
            with rows_path.open("a", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec) + "\n")
                fh.flush()
            records_by_unit[key] = records
            n_pass = sum(1 for r in records if r["pass"])
            ckpt["units"][key] = {"complete": True, "n": len(records),
                                  "pass": n_pass,
                                  "rate": n_pass / len(records) if records else None}
            write_json(ckpt_path, ckpt)
            step_next(f"{key} done pass={n_pass}/{len(records)}")

    step_next("metrics + gate")
    all_rows = [rec for unit in units for rec in records_by_unit[unit["key"]]]
    summary = summarize(cfg, instances, all_rows, ckpt, units, device)

    step_next("safety checks + outputs")
    model_sha_after = base_safetensors_sha256()
    ladder_after = ladder_hashes()
    summary["safety"] = {
        "base_safetensors_sha256_before": model_sha_before,
        "base_safetensors_sha256_after": model_sha_after,
        "ladder_hashes_before": ladder_before,
        "ladder_hashes_after": ladder_after,
    }
    summary["checks"]["base_safetensors_unchanged"] = (
        model_sha_before == model_sha_after)
    summary["checks"]["ladder_hashes_unchanged"] = ladder_before == ladder_after
    summary["checks"]["frozen_ladder_hash_matches"] = (
        not frozen_expected
        or ladder_after["ladder_rows"] == frozen_expected)
    summary["checks"]["all_units_complete"] = all(
        ckpt["units"].get(unit["key"], {}).get("complete") for unit in units)
    summary["checks"]["no_forbidden_contestants"] = not any(
        name in unit["key"] for unit in units for name in ("C3", "C4", "LoRA"))
    summary["runtime_seconds"] = round(time.time() - t0, 1)
    summary["status"] = ("PASS" if all(summary["checks"].values()) else "FAIL")
    summary["hashes"] = {ROWS_NAME: sha256_file(rows_path),
                         CKPT_NAME: sha256_file(ckpt_path)}
    summary["outputs"] = [str(rows_path), str(ckpt_path),
                          str(RUNS / SUMMARY_NAME), str(DOCS / DOCS_NAME)]
    write_docs(cfg, summary)
    summary["hashes"][DOCS_NAME] = sha256_file(DOCS / DOCS_NAME)
    write_json(RUNS / SUMMARY_NAME, summary)
    step(f"done status={summary['status']} units={len(units)} "
         f"gate_pass={[g['label'] for g in summary['gate'] if g['pass']]}")
    return 0 if summary["status"] == "PASS" else 1


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def summarize(cfg, instances, all_rows, ckpt, units, device) -> dict:
    gate_cfg = cfg["gate"]
    boot = gate_cfg["bootstrap_n"]
    boot_seed = gate_cfg["bootstrap_seed"]
    arena = set(cfg["families"]["arena"])
    hold = set(cfg["families"]["hold"])

    def learn(records):
        return [r for r in records if r["family"] in arena]

    def hold_fam(records):
        return [r for r in records if r["family"] in hold]

    by_label = defaultdict(list)
    for rec in all_rows:
        by_label[contestant_label(rec)].append(rec)

    c0_rows = [r for r in all_rows if r["contestant"] == "C0"]
    prior_rows = [r for r in all_rows if r["contestant"] == "prior"]

    gate = []
    for seed in cfg["episode_protocol"]["order_seeds"]:
        shuffled = [r for r in all_rows if r["contestant"] == "shuffled"
                    and r["seed"] == seed]
        for contestant in MEMORY_CONTESTANTS:
            if contestant == "C1":
                rows = [r for r in all_rows if r["contestant"] == "C1"
                        and r["seed"] == seed
                        and r["mem_size"] == cfg["memory"]["cap"]]
            else:
                rows = [r for r in all_rows if r["contestant"] == contestant
                        and r["seed"] == seed]
            report = gate_report(
                learn(rows), learn(c0_rows), learn(prior_rows), learn(shuffled),
                hold_fam(rows), hold_fam(c0_rows), boot, boot_seed,
                min_gain=gate_cfg["min_gain"])
            report["label"] = f"{contestant}/seed{seed}"
            gate.append(report)

    results = {}
    for label, records in sorted(by_label.items()):
        results[label] = {
            "overall": {"n": len(records), "pass": sum(1 for r in records if r["pass"]),
                        "rate": accuracy(records)},
            "families": {fam: {"n": len(rs), "pass": sum(1 for r in rs if r["pass"]),
                               "rate": accuracy(rs)}
                         for fam, rs in sorted(rows_by_family(records).items())},
        }

    curve = {}
    for seed in cfg["memory"]["report_sizes_seeds"]:
        curve[f"seed{seed}"] = {}
        for size in cfg["memory"]["report_sizes"]:
            if size == cfg["memory"]["cap"]:
                sel = [r for r in all_rows if r["contestant"] == "C1"
                       and r["seed"] == seed
                       and r["mem_size"] == cfg["memory"]["cap"]
                       and r["family"] in arena]
            else:
                sel = [r for r in all_rows if r["contestant"] == "C1"
                       and r["seed"] == seed and r["mem_size"] == size
                       and r["family"] in arena]
            curve[f"seed{seed}"][str(size)] = {
                "n": len(sel), "rate": accuracy(sel),
                "families": {fam: accuracy(rs) for fam, rs
                             in sorted(rows_by_family(sel).items())},
            }

    training = {f"seed{seed}": ckpt["units"].get(f"train/seed{seed}", {})
                 .get("stats") for seed in cfg["episode_protocol"]["order_seeds"]}
    rules = {}
    for seed in cfg["episode_protocol"]["order_seeds"]:
        entry = ckpt["units"].get(f"rules/seed{seed}", {})
        rules[f"seed{seed}"] = entry.get("stats")

    oracle = {}
    oracle_rows = [r for r in all_rows if r["contestant"] == "oracle"]
    if oracle_rows:
        c0_fam = family_accuracy(c0_rows)
        for fam, rs in sorted(rows_by_family(oracle_rows).items()):
            rate = accuracy(rs)
            c0_rate = c0_fam.get(fam)
            oracle[fam] = {
                "n": len(rs), "pass": sum(1 for r in rs if r["pass"]),
                "rate": rate, "c0_rate": c0_rate,
                "gain_vs_c0": (rate - c0_rate
                               if rate is not None and c0_rate is not None
                               else None),
            }
        arena_gains = [v["gain_vs_c0"] for fam, v in oracle.items()
                       if fam in arena and v["gain_vs_c0"] is not None]
        oracle_mean_gain = (sum(arena_gains) / len(arena_gains)
                            if arena_gains else None)
        c1_rows = [r for r in all_rows if r["contestant"] == "C1"
                   and r["seed"] == cfg["episode_protocol"]["order_seeds"][0]
                   and r["mem_size"] == cfg["memory"]["cap"]]
        c1_acc = accuracy(learn(c1_rows))
        c0_acc = accuracy(learn(c0_rows))
        c1_gain = (c1_acc - c0_acc
                   if c1_acc is not None and c0_acc is not None else None)
        if oracle_mean_gain is not None and oracle_mean_gain <= 0:
            interpretation = ("oracle fails too: memory cannot help on this "
                              "base model")
        elif (oracle_mean_gain is not None and oracle_mean_gain > 0
              and (c1_gain is None or c1_gain <= 0)):
            interpretation = ("oracle helps while C1 does not: retrieval or "
                              "abstraction issue")
        elif oracle_mean_gain is None:
            interpretation = "no oracle rows"
        else:
            interpretation = ("oracle and C1 both help: memory works and C1 "
                              "retains part of the oracle gain")
        oracle_report = {"per_family": oracle,
                         "mean_gain_vs_c0_arena": oracle_mean_gain,
                         "c1_seed0_gain_vs_c0": c1_gain,
                         "interpretation": interpretation}
    else:
        oracle_report = {"per_family": {},
                         "mean_gain_vs_c0_arena": None,
                         "c1_seed0_gain_vs_c0": None,
                         "interpretation": "no oracle rows"}

    checks = {
        "config_frozen_and_valid": not validate_config(
            {k: v for k, v in cfg.items() if not k.startswith("_")}),
        "prompt_template_frozen": (
            cfg["prompt"]["base_template_sha256"]
            == sha256_bytes(calib.FORWARD_TEMPLATE.encode())),
        "instances_disjoint_from_ladder": all(
            instances[name]["n_overlap_frozen"] == 0
            for name in ("episodes", "eval", "validation")),
        "instances_disjoint_from_calib": all(
            instances[name]["n_overlap_calib"] == 0
            for name in ("episodes", "eval", "validation")),
        "instance_splits_disjoint": not any(instances["cross_overlap"].values()),
        "wiring_gpu_preflight_ok": bool(
            ckpt.get("wiring_preflight", {}).get("ok")),
        "all_rows_graded": len(all_rows) == sum(
            ckpt["units"][unit["key"]]["n"] for unit in units
            if unit["kind"] == "eval"),
        "gate_evaluated": len(gate) == len(MEMORY_CONTESTANTS)
        * len(cfg["episode_protocol"]["order_seeds"]),
    }
    return {
        "task": "b2fix_arena_step3",
        "arena_version": cfg["arena_version"],
        "round": cfg.get("round", 1),
        "model": cfg["model"],
        "device": device,
        "greedy": True,
        "config": {"path": cfg["_path"], "sha256": cfg["_sha256"]},
        "families": {"arena": cfg["families"]["arena"],
                     "hold": cfg["families"]["hold"],
                     "pending_v11": cfg["families"]["pending_v11"]},
        "instances": {
            "episodes_per_family": cfg["instances"]["episodes_per_family"],
            "eval_per_family": cfg["instances"]["eval_per_family"],
            "validation_per_family": cfg["instances"]["validation_per_family"],
            "seeds": {k: cfg["instances"][k] for k in
                      ("episodes_seed", "eval_seed", "validation_seed")},
            "counts": {name: instances[name]["counts"]
                       for name in ("episodes", "eval", "validation")},
            "overlap_frozen": {name: instances[name]["n_overlap_frozen"]
                               for name in ("episodes", "eval", "validation")},
            "overlap_calib": {name: instances[name]["n_overlap_calib"]
                              for name in ("episodes", "eval", "validation")},
            "cross_overlap": instances["cross_overlap"],
            "reuse_flags": {},
            "reuse_note": "no reuse needed: every family reaches its frozen "
                          "count with fresh instances (seeds unchanged)",
        },
        "prompt": {"base_template_sha256":
                   cfg["prompt"]["base_template_sha256"],
                   "memory_block": cfg["prompt"]["memory_block"],
                   "rule_block": cfg["prompt"]["rule_block"]},
        "training": training,
        "rules": rules,
        "oracle": oracle_report,
        "results": results,
        "memory_size_curve": curve,
        "gate": gate,
        "wiring_gpu_preflight": ckpt.get("wiring_preflight", {}),
        "checks": checks,
        "ckpt_units": {key: {k: v for k, v in entry.items() if k != "stats"}
                       for key, entry in sorted(ckpt["units"].items())},
    }


# ---------------------------------------------------------------------------
# Docs
# ---------------------------------------------------------------------------
def write_docs(cfg, summary=None) -> None:
    DOCS.mkdir(exist_ok=True)
    rnd = cfg.get("round", 1)
    lines = [
        f"# Arena STEP 3 (round {rnd}): episodic memory and verified rules",
        "",
        "`b2fix_arena_eval.py` runs the STEP 3 arena on the frozen STEP 1",
        "ladder with the frozen STEP 2 prompt. This document is written by",
        "the script; it is a placeholder until the evaluation runs.",
        "",
        f"## Frozen protocol (`{Path(cfg['_path']).name}`)",
        "",
        f"- arena families (LEARN, eligible): `{cfg['families']['arena']}`",
        f"- HOLD families (no-degradation control): `{cfg['families']['hold']}`",
        f"- excluded families: `{cfg['families'].get('excluded_families', {})}`",
        f"- pending v1.1 new-family list: "
        f"`{cfg['families']['pending_v11']['new_families']}`",
        f"- episodes per family: {cfg['instances']['episodes_per_family']} "
        f"(seed {cfg['instances']['episodes_seed']})",
        f"- eval instances per family: {cfg['instances']['eval_per_family']} "
        f"(seed {cfg['instances']['eval_seed']})",
        f"- validation instances per family: "
        f"{cfg['instances']['validation_per_family']} "
        f"(seed {cfg['instances']['validation_seed']})",
        f"- episode-order seeds: {cfg['episode_protocol']['order_seeds']}",
        f"- memory: cap {cfg['memory']['cap']}, top-k {cfg['memory']['top_k']},",
        "  utility `hits * (helpful + 1) / (hits + 2)`,",
        f"  sizes reported: {cfg['memory']['report_sizes']}",
        f"- memory line format: `{cfg['prompt']['memory_block']['line_format']}`",
        f"- rules: cap {cfg['rules']['cap_total']} total / "
        f"{cfg['rules']['cap_per_family']} per family,",
        "  kept iff leave-one-out over the stored training episodes of the",
        "  family strictly increases the pass count (ties rejected); the",
        "  validation split is generated and checked but not used for keeping",
        f"- gate: gain >= {pct(cfg['gate']['min_gain'])} over max(C0, prior,",
        "  shuffled), family-clustered bootstrap 95% CI above 0, positive in",
        "  a majority of families; HOLD non-degradation = 95%",
        "  family-clustered bootstrap CI of (contestant - C0) accuracy upper",
        "  bound >= 0 (the -5pp margin is reported for information only)",
        "",
        "Prompt: EXACT frozen calibration forward prompt",
        "(`OUT:` line, same parsing and canonical grading); memory and rule",
        "blocks are inserted after the code, before the `Input:` line.",
        "",
    ]
    if cfg.get("round2_changes"):
        lines += ["## Round-2 declared changes", ""]
        lines += [f"- {item}" for item in cfg["round2_changes"]]
        lines += [""]
    lines += [
        "## Results",
        "",
    ]
    if summary is None:
        lines += ["PENDING: no STEP 3 evaluation run yet.", ""]
    else:
        lines += [
            "| contestant | n | pass | rate |",
            "|---|---|---|---|",
        ]
        for label, res in summary["results"].items():
            o = res["overall"]
            lines.append(f"| {label} | {o['n']} | {o['pass']} | {pct(o['rate'])} |")
        lines += ["", "### Gate", "",
                  "| label | acc | max control | gain | gain CI | families positive "
                  "| hold diff CI | pass |",
                  "|---|---|---|---|---|---|---|---|"]
        for g in summary["gate"]:
            lines.append(
                f"| {g['label']} | {pct(g['accuracy'])} "
                f"| {pct(g['max_control'])} | {pct(g['gain'])} "
                f"| [{pct(g['gain_ci95'][0])}, {pct(g['gain_ci95'][1])}] "
                f"| {len(g['families_positive'])}/{g['families_total']} "
                f"| [{pct(g['hold_diff_ci95'][0])}, {pct(g['hold_diff_ci95'][1])}] "
                f"| {'PASS' if g['pass'] else 'FAIL'} |")
        lines += ["", "### Accuracy vs memory size (C1, descriptive)", ""]
        for seed, sizes in summary["memory_size_curve"].items():
            for size, res in sizes.items():
                lines.append(f"- {seed} mem={size}: n={res['n']} "
                             f"rate={pct(res['rate'])}")
        oracle = summary.get("oracle") or {}
        lines += ["", "### Oracle-memory control (same 304 eval instances)", "",
                  "| family | n | oracle pass | oracle rate | C0 rate | gain vs C0 |",
                  "|---|---|---|---|---|---|"]
        for fam, res in oracle.get("per_family", {}).items():
            lines.append(f"| {fam} | {res['n']} | {res['pass']} "
                         f"| {pct(res['rate'])} | {pct(res['c0_rate'])} "
                         f"| {pct(res['gain_vs_c0'])} |")
        lines += ["",
                  f"- mean oracle gain vs C0 (arena): "
                  f"{pct(oracle.get('mean_gain_vs_c0_arena'))}",
                  f"- C1 seed0 gain vs C0 (arena): "
                  f"{pct(oracle.get('c1_seed0_gain_vs_c0'))}",
                  f"- interpretation: {oracle.get('interpretation')}"]
        pre = summary.get("wiring_gpu_preflight") or {}
        lines += ["", "### Memory wiring GPU preflight", "",
                  f"- {'PASS' if pre.get('ok') else 'FAIL/MISSING'} "
                  f"checked row: `{pre.get('checked_row')}`"]
        lines += ["", "### Rules kept", ""]
        for seed, stats in summary["rules"].items():
            kept = (stats or {}).get("kept", [])
            lines.append(f"- {seed}: {len(kept)} kept "
                         f"({(stats or {}).get('loo_comparisons', 0)} LOO "
                         f"comparisons, {(stats or {}).get('loo_generations', 0)} "
                         f"generations)")
            for text in kept:
                lines.append(f"  - {text}")
            examples = (stats or {}).get("example_rules", [])
            if examples:
                lines.append("  - example rule texts (up to 5):")
                for text in examples[:5]:
                    lines.append(f"    - {text}")
        lines += ["", "## Checks", ""]
        for name, ok in summary["checks"].items():
            lines.append(f"- {'PASS' if ok else 'FAIL'} `{name}`")
        lines += ["", "## Safety", "", "```json",
                  json.dumps(summary.get("safety", {}), indent=2, sort_keys=True),
                  "```", ""]
    config_arg = ("" if rnd < 2
                  else f" --config {Path(cfg['_path']).name}")
    lines += [
        "## Run",
        "",
        "GPU (not launched by this agent):",
        "",
        "```bash",
        f"../../../../.venv_gpu/bin/python b2fix_arena_eval.py --device cuda"
        f"{config_arg}",
        "```",
        "",
        "Resume with `--resume`; CPU dry-run (synthetic tests, writes nothing):",
        "",
        "```bash",
        f"python3 b2fix_arena_eval.py --dry-run{config_arg}",
        "```",
        "",
        "## Outputs",
        "",
        f"- `runs/{ROWS_NAME}`",
        f"- `runs/{CKPT_NAME}`",
        f"- `runs/{SUMMARY_NAME}`",
        f"- `docs/{DOCS_NAME}`",
        "",
    ]
    (DOCS / DOCS_NAME).write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Dry-run: synthetic tests, no model, writes nothing
# ---------------------------------------------------------------------------
def _synth_row(family, idx, code="def f(x):\n    return x + 1", x=None,
               canon="0", level="D0"):
    x = idx if x is None else x
    return {"id": f"{level}-{family}-synth-{idx:04d}", "level": level,
            "family": family, "direction": "forward",
            "code": code, "input_expr": repr(x), "input": x,
            "canonical_output": canon, "output_type": "int"}


def _synth_eval(passes_by_family) -> list:
    rows = []
    for family, flags in passes_by_family.items():
        for i, flag in enumerate(flags):
            rows.append({"id": f"{family}-{i}", "family": family,
                         "pass": bool(flag)})
    return rows


def _gate_case(contestant_rate, c0_rate, hold_contestant_rate, hold_c0_rate,
               n_fam=7, n=20, seed=0):
    contestant, c0, prior, shuffled, hold, hold_c0 = [], [], [], [], [], []
    for i in range(n_fam):
        fam = f"F{i}"
        contestant += _synth_eval({fam: [j < round(contestant_rate * n)
                                         for j in range(n)]})
        c0 += _synth_eval({fam: [j < round(c0_rate * n) for j in range(n)]})
        prior += _synth_eval({fam: [j < round(c0_rate * 0.8 * n)
                                    for j in range(n)]})
        shuffled += _synth_eval({fam: [j < round(c0_rate * n) for j in range(n)]})
    for i in range(3):
        fam = f"H{i}"
        hold += _synth_eval({fam: [j < round(hold_contestant_rate * n)
                                   for j in range(n)]})
        hold_c0 += _synth_eval({fam: [j < round(hold_c0_rate * n)
                                      for j in range(n)]})
    return gate_report(contestant, c0, prior, shuffled, hold, hold_c0,
                       n_boot=200, boot_seed=seed)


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

    @check("config_valid_and_families")
    def _():
        assert not validate_config({k: v for k, v in cfg.items()
                                    if not k.startswith("_")})
        arena, hold = cfg["families"]["arena"], cfg["families"]["hold"]
        assert arena and hold
        assert not set(arena) & set(hold)
        assert all(not ladder.FAMILY_BY_NAME[n]["hold"] for n in arena)
        assert all(ladder.FAMILY_BY_NAME[n]["hold"] for n in hold)
        assert cfg["prompt"]["base_template_sha256"] == sha256_bytes(
            calib.FORWARD_TEMPLATE.encode())
        bad = copy.deepcopy({k: v for k, v in cfg.items()
                             if not k.startswith("_")})
        bad["status"] = "draft"
        assert validate_config(bad)

    @check("fresh_instances_deterministic_and_disjoint")
    def _():
        small = copy.deepcopy({k: v for k, v in cfg.items()
                               if not k.startswith("_")})
        small["instances"].update({"episodes_per_family": 2,
                                   "eval_per_family": 2,
                                   "validation_per_family": 1})
        frozen = read_jsonl(LADDER_ROWS)
        first = build_instances(small, frozen)
        second = build_instances(small, frozen)
        for name in ("episodes", "eval", "validation"):
            assert first[name]["n_overlap_frozen"] == 0, name
            assert first[name]["duplicates"] == 0, name
            assert not first[name]["short"], first[name]["short"]
            assert [r["id"] for r in first[name]["rows"]] == [
                r["id"] for r in second[name]["rows"]]
        assert not any(first["cross_overlap"].values())

    @check("memory_retrieval_topk_and_hits")
    def _():
        mem = EpisodicMemory(cap=10, top_k=2)
        mem.add({"family": "A", "code": "def f(x):\n    return x + 1",
                 "input_expr": "1", "canonical_output": "2"})
        mem.add({"family": "A", "code": "def f(x):\n    return x + 1",
                 "input_expr": "2", "canonical_output": "3"})
        mem.add({"family": "B", "code": "def f(x):\n    return x * 5",
                 "input_expr": "3", "canonical_output": "15"})
        query = _synth_row("A", 9, code="def f(x):\n    return x + 1", x=7)
        top = mem.retrieve(query)
        assert len(top) == 2
        assert all(e["family"] == "A" for e in top)
        assert all(e["hits"] == 1 for e in top)
        assert mem.retrieve(query, k=1)[0]["hits"] == 2
        excluded = mem.retrieve(query, exclude_family=True)
        assert [e["family"] for e in excluded] == ["B"]
        assert similarity("abc def", "abc def") == 1.0
        assert similarity("abc", "xyz") == 0.0

    @check("memory_utility_and_eviction")
    def _():
        mem = EpisodicMemory(cap=2, top_k=1)
        a = mem.add({"family": "A", "code": "a", "input_expr": "1",
                     "canonical_output": "1"})
        b = mem.add({"family": "B", "code": "b", "input_expr": "2",
                     "canonical_output": "2"})
        c = mem.add({"family": "C", "code": "c", "input_expr": "3",
                     "canonical_output": "3"})
        a["hits"], a["helpful"] = 4, 2
        b["hits"], b["helpful"] = 1, 0
        c["hits"], c["helpful"] = 2, 0
        assert memory_utility(a) == 4 * 3 / 6
        assert memory_utility(b) < memory_utility(c) < memory_utility(a)
        mem.evict_if_needed()
        assert len(mem.entries) == 2
        assert b not in mem.entries
        assert {e["family"] for e in mem.entries} == {"A", "C"}
        mem.entries[0]["hits"] = 0
        mem.cap = 1
        mem.evict_if_needed()
        assert all(e["family"] != "A" for e in mem.entries)

    @check("memory_truncation_by_utility")
    def _():
        mem = EpisodicMemory(cap=5, top_k=1)
        low = mem.add({"family": "L", "code": "l", "input_expr": "1",
                       "canonical_output": "1"})
        high = mem.add({"family": "H", "code": "h", "input_expr": "2",
                        "canonical_output": "2"})
        low["hits"], low["helpful"] = 1, 0
        high["hits"], high["helpful"] = 5, 3
        assert [e["family"] for e in mem.ranked()] == ["H", "L"]
        assert mem.truncated(0).entries == []
        assert [e["family"] for e in mem.truncated(1).entries] == ["H"]
        assert len(mem.truncated(9).entries) == 2

    @check("prompt_insertion_frozen")
    def _():
        frozen = [r for r in read_jsonl(LADDER_ROWS)
                  if r["direction"] == "forward"]
        row = frozen[0]
        assert forward_prompt(cfg, row) == calib.forward_prompt(row)
        entry = {"code": "def f(x):\n    return x + 4",
                 "input_expr": "5", "canonical_output": "9"}
        rule = {"text": "output is input plus 4"}
        prompt = forward_prompt(cfg, row, [entry], [rule])
        assert cfg["prompt"]["rule_block"]["header"] in prompt
        assert cfg["prompt"]["memory_block"]["header"] in prompt
        assert "output is input plus 4" in prompt.lower()
        assert f"Input: x = {entry['input_expr']}" in prompt
        assert memory_line(cfg, entry) in prompt
        if cfg.get("round", 1) >= 2:
            assert indent_code(entry["code"]) in prompt
            assert "```python" in memory_line(cfg, entry)
        assert prompt.index(cfg["prompt"]["memory_block"]["header"]) < \
            prompt.index(f"Input: x = {row['input_expr']}")
        assert calib.FORWARD_TEMPLATE.split("@@CODE@@")[0] in prompt
        assert "Shown:" not in prompt
        assert calib.grade_forward(row, f"OUT: {row['canonical_output']}")["pass"]

    @check("rule_clean_and_loo_keep_decision")
    def _():
        assert clean_rule("RULE: the output is x plus one") == \
            "the output is x plus one"
        assert clean_rule("```RULE: `x + 1` ```") == "x + 1"
        assert clean_rule("just a sentence") == "just a sentence"
        assert clean_rule("") is None
        assert clean_rule("  ```  ") is None
        assert loo_keep_decision(8, 7)
        assert not loo_keep_decision(7, 7)
        assert not loo_keep_decision(5, 7)

    @check("rulebook_scope_cap_and_eviction")
    def _():
        book = RuleBook(cap_total=3, cap_per_family=1)
        a1 = book.add("A", "rule a1")
        a2 = book.add("A", "rule a2")
        b1 = book.add("B", "rule b1")
        a1["hits"], a1["helpful"] = 5, 3
        a2["hits"], a2["helpful"] = 1, 0
        b1["hits"], b1["helpful"] = 2, 1
        book.evict_if_needed()
        assert len(book.rules) == 2
        assert a2 not in book.rules
        a_retrieved = book.retrieve("A")
        assert [r["text"] for r in a_retrieved] == ["rule a1"]
        assert a_retrieved[0]["hits"] == 6
        assert book.retrieve("B")[0]["family"] == "B"
        assert book.retrieve("C") == []

    @check("oracle_memory_same_function_other_inputs")
    def _():
        fam = ladder.FAMILY_BY_NAME["add_const"]
        row = _synth_row("add_const", 0, code=ladder.forward_code(fam, 2),
                         x=5, canon=str(2 + 5))
        row["param"] = 2
        k = cfg["memory"]["top_k"]
        entries = oracle_entries_for_row(cfg, row, k)
        assert len(entries) == k
        assert all(e["code"] == row["code"] for e in entries)
        assert all(e["input_expr"] != row["input_expr"] for e in entries)
        assert len({e["input_expr"] for e in entries}) == len(entries)
        for e in entries:
            assert e["canonical_output"] == ladder.canon(
                fam["fn"](2, int(e["input_expr"])))
        again = oracle_entries_for_row(cfg, row, k)
        assert [e["input_expr"] for e in again] == [
            e["input_expr"] for e in entries]

    @check("rule_loo_over_stored_episodes")
    def _():
        mem = EpisodicMemory(cap=20, top_k=2)
        for i in range(4):
            mem.add({"family": "A", "level": "D0",
                     "code": "def f(x):\n    return x + 1",
                     "input_expr": str(i), "canonical_output": str(i + 1),
                     "output_type": "int", "episode_id": f"ep{i}"})
        original = globals()["generate_texts"]
        try:
            def fake_with_rule(model, tok, device, prompts, max_new, batch):
                out = []
                for p in prompts:
                    n = int(re.findall(r"Input: x = (-?\d+)", p)[-1])
                    out.append(f"OUT: {n + 1}" if "Verified rules:" in p
                               else "OUT: 999")
                return out

            globals()["generate_texts"] = fake_with_rule
            res = leave_one_out_rule(None, None, "cpu", cfg, mem, "A",
                                     "x plus one")
            assert res["n"] == 4
            assert res["pass_with"] == 4 and res["pass_without"] == 0
            assert res["keep"]

            def fake_always_wrong(model, tok, device, prompts, max_new, batch):
                return ["OUT: 999" for _ in prompts]

            globals()["generate_texts"] = fake_always_wrong
            tie = leave_one_out_rule(None, None, "cpu", cfg, mem, "A", "bad")
            assert tie["pass_with"] == tie["pass_without"]
            assert not tie["keep"]
        finally:
            globals()["generate_texts"] = original

    @check("gate_conditions")
    def _():
        strong = _gate_case(0.9, 0.5, 0.6, 0.6)
        assert strong["pass"], strong
        assert strong["gain_ge_min"] and strong["ci_above_zero"]
        assert strong["majority_positive"] and strong["hold_ok"]
        weak = _gate_case(0.55, 0.5, 0.5, 0.5)
        assert not weak["pass"] and not weak["gain_ge_min"]
        degraded = _gate_case(0.9, 0.5, 0.1, 0.6)
        assert not degraded["hold_ok"] and not degraded["pass"]
        no_majority = _gate_case(0.6, 0.6, 0.6, 0.6)
        assert not no_majority["majority_positive"]
        same = _gate_case(0.9, 0.5, 0.6, 0.6)
        assert same["gain_ci95"] == strong["gain_ci95"]

    @check("bootstrap_ci_deterministic_and_sane")
    def _():
        values = {"a": [1, 1, 0, 1], "b": [0, 1, 0], "c": [1, 1]}
        first = ci95(family_bootstrap_stats(values, 300, 7))
        second = ci95(family_bootstrap_stats(values, 300, 7))
        flat = [v for vs in values.values() for v in vs]
        point = sum(flat) / len(flat)
        assert first == second
        assert 0.0 <= first[0] <= point <= first[1] <= 1.0
        assert ci95(family_bootstrap_stats({}, 10, 0)) == [None, None]

    @check("outputs_prefixed_and_placeholders")
    def _():
        names = [Path(v).name for v in cfg["outputs"].values()]
        assert all(name.startswith("b2fix_arena_") for name in names)
        assert len(set(names)) == len(names)

    @check("wiring_synthetic_and_gpu_preflight")
    def _():
        units = build_units(cfg)
        keys = [u["key"] for u in units]
        assert len(keys) == len(set(keys))
        seeds = cfg["episode_protocol"]["order_seeds"]
        kinds = [u["kind"] for u in units]
        last_setup = max(i for i, k in enumerate(kinds) if k in ("train", "rules"))
        first_eval = min(i for i, k in enumerate(kinds) if k == "eval")
        assert last_setup < first_eval, "training must precede evaluation"
        for seed in seeds:
            assert keys.index(f"train/seed{seed}") < keys.index(f"rules/seed{seed}")
        for fam in cfg["families"]["arena"] + cfg["families"]["hold"]:
            for contestant in ("C0", "prior", "oracle"):
                assert f"eval/{contestant}/{fam}" in keys
            for seed in seeds:
                for contestant in ("C1", "shuffled", "C2"):
                    assert f"eval/{contestant}/seed{seed}/{fam}" in keys
        sizes = {u["mem_size"] for u in units
                 if u.get("contestant") == "C1"
                 and u["mem_size"] != cfg["memory"]["cap"]}
        assert sizes == {s for s in cfg["memory"]["report_sizes"]
                         if s != cfg["memory"]["cap"]}
        args = parse_args(["--device", "cuda"])
        assert args.device == "cuda"
        assert cfg["device_default"] == "cuda"
        assert cfg["model"] == calib.DEFAULT_MODEL
        handle = ModelHandle(cfg["model"], "cuda")
        assert handle.model is None and handle.tok is None
        ckpt = new_checkpoint(cfg, "cuda")
        assert set(ckpt) == {"config_sha256", "model", "device", "units",
                             "memory", "rules", "wiring_preflight"}

    @check("wiring_prompt_insertion_and_memory_swap")
    def _():
        frozen = [r for r in read_jsonl(LADDER_ROWS)
                  if r["direction"] == "forward"]
        row = frozen[0]
        mem = EpisodicMemory(cap=8, top_k=4)
        mem.add({"family": row["family"], "code": row["code"],
                 "input_expr": "917", "canonical_output": "918"})
        mem.add({"family": "other_family",
                 "code": "def f(x):\n    return x", "input_expr": "313",
                 "canonical_output": "314"})
        retrieved = mem.retrieve(row, k=2)
        probe = wiring_probe(cfg, None, row, retrieved, mem)
        lines = [memory_line(cfg, e) for e in retrieved]
        assert probe["memory_lines_present"] == len(lines)
        assert all(line in probe["prompt"] for line in lines)
        assert all(f"x = {e['input_expr']}" in probe["prompt"]
                   for e in retrieved)
        if cfg.get("round", 1) >= 2:
            assert all(indent_code(e["code"]) in probe["prompt"]
                       for e in retrieved)
        # entry_text (code + unindented input line) is never verbatim: the
        # memory block indents the code and the Input line.
        assert all(entry_text(e) not in probe["prompt"] for e in retrieved)
        assert probe["swapped_prompt"] is not None
        assert probe["swapped_prompt"] != probe["prompt"]
        assert lines[0] not in probe["swapped_prompt"]

        def fake_model(prompt):
            return "OUT: 918" if lines[0] in prompt else "OUT: 314"

        assert fake_model(probe["prompt"]) != fake_model(probe["swapped_prompt"])
        assert fake_model(probe["prompt"]) == "OUT: 918"

    @check("wiring_preflight_aborts_without_output_change")
    def _():
        row = _synth_row("add_const", 0,
                         code="def f(x):\n    return x + 1", x=5, canon="6")
        mem = EpisodicMemory(cap=8, top_k=4)
        mem.add({"family": "add_const", "code": row["code"],
                 "input_expr": "917", "canonical_output": "918"})
        mem.add({"family": "other_family", "code": "def f(x):\n    return x",
                 "input_expr": "313", "canonical_output": "314"})
        eval_by_family = {"add_const": [row]}
        original = globals()["generate_texts"]
        try:
            globals()["generate_texts"] = (
                lambda model, tok, device, prompts, max_new, batch: [
                    "OUT: same" for _ in prompts])
            try:
                wiring_preflight(None, None, "cpu", cfg, eval_by_family, mem,
                                 lambda m: None, max_tries=1)
                assert False, "preflight must abort when the output never changes"
            except SystemExit as exc:
                assert "wiring preflight failed" in str(exc)
            globals()["generate_texts"] = (
                lambda model, tok, device, prompts, max_new, batch: [
                    "OUT: 918" if "917" in p else "OUT: 314" for p in prompts])
            result = wiring_preflight(None, None, "cpu", cfg, eval_by_family,
                                      mem, lambda m: None, max_tries=1)
            assert result["ok"] and result["checked_row"] == row["id"]
            assert result["tries"][0]["outputs_differ"]
        finally:
            globals()["generate_texts"] = original

    @check("calib_keys_match_ladder_format")
    def _():
        by_family = {fam["name"]: {ladder.forward_code(fam, p)
                                   for p in fam["params"]}
                     for fam in ladder.FAMILIES}
        n = 0
        for path in CALIB_ROWS:
            for row in read_jsonl(path):
                if row.get("direction") != "forward":
                    continue
                key = calib_forward_key(row)
                assert key[0] == "forward"
                assert key[2] in by_family[key[1]], row["id"]
                assert key[3] == repr(row["input"])
                assert key == ladder._row_key(
                    {"direction": "forward", "family": row["family"],
                     "code": key[2], "input_expr": key[3]})
                n += 1
        assert n == len(load_calib_keys()) > 0
        # a matching known row: a ladder forward row rebuilt calib-style
        lad = next(r for r in read_jsonl(LADDER_ROWS)
                   if r["direction"] == "forward")
        fake = {"id": lad["id"], "family": lad["family"],
                "input": lad["input"], "direction": "forward",
                "prompt": calib.forward_prompt(lad)}
        assert calib_forward_key(fake) == ladder._row_key(lad)

    @check("full_config_instance_feasibility")
    def _():
        frozen = read_jsonl(LADDER_ROWS)
        inst = build_instances(cfg, frozen)
        for name in ("episodes", "eval", "validation"):
            assert not inst[name]["short"], (name, inst[name]["short"])
            assert inst[name]["n_overlap_frozen"] == 0, name
            assert inst[name]["n_overlap_calib"] == 0, name
            assert inst[name]["duplicates"] == 0, name
        assert not any(inst["cross_overlap"].values())

    @check("no_leakage_fresh_seeds_and_retrieval")
    def _():
        small = copy.deepcopy({k: v for k, v in cfg.items()
                               if not k.startswith("_")})
        small["instances"].update({"episodes_per_family": 2,
                                   "eval_per_family": 2,
                                   "validation_per_family": 1})
        frozen = read_jsonl(LADDER_ROWS)
        inst = build_instances(small, frozen)
        seeds = {small["instances"][k] for k in
                 ("episodes_seed", "eval_seed", "validation_seed")}
        assert len(seeds) == 3 and ladder.SEED not in seeds
        assert not any(inst["cross_overlap"].values())
        for name in ("episodes", "eval", "validation"):
            assert inst[name]["n_overlap_frozen"] == 0, name
            assert inst[name]["n_overlap_calib"] == 0, name
        eval_ids = {r["id"] for r in inst["eval"]["rows"]}
        episode_ids = {r["id"] for r in inst["episodes"]["rows"]}
        assert not (eval_ids & episode_ids)
        mem = EpisodicMemory(cap=cfg["memory"]["cap"],
                             top_k=cfg["memory"]["top_k"])
        for row in inst["episodes"]["rows"]:
            mem.add({"family": row["family"], "code": row["code"],
                     "input_expr": row["input_expr"],
                     "canonical_output": row["canonical_output"],
                     "episode_id": row["id"]})
        query = inst["eval"]["rows"][0]
        retrieved = mem.retrieve(query)
        assert retrieved
        assert all(e["episode_id"] not in eval_ids for e in retrieved)
        assert all(e["episode_id"] in episode_ids for e in retrieved)
        assert any(e["family"] == query["family"] for e in mem.entries)
        assert all(e["family"] != query["family"]
                   for e in mem.retrieve(query, exclude_family=True))

    @check("config_hash_frozen")
    def _():
        assert cfg["_sha256"] == sha256_file(Path(cfg["_path"]))
        assert cfg["status"] == "frozen"
        assert cfg["prompt"]["base_template_sha256"] == sha256_bytes(
            calib.FORWARD_TEMPLATE.encode())
        ckpt = new_checkpoint(cfg, "cpu")
        assert checkpoint_compatible(ckpt, cfg)
        assert not checkpoint_compatible(
            {**ckpt, "config_sha256": "0" * 64}, cfg)

    @check("controls_on_same_instances")
    def _():
        contestant = _synth_eval({"F0": [1, 0, 1], "F1": [0, 1, 1]})
        ctrl_a = _synth_eval({"F0": [0, 0, 1], "F1": [1, 0, 0]})
        ctrl_b = _synth_eval({"F0": [0, 1, 1], "F1": [0, 0, 1]})
        ctrl_c = _synth_eval({"F0": [1, 0, 0], "F1": [1, 1, 0]})
        hold = _synth_eval({"H0": [1, 1], "H1": [0, 1]})
        hold_c0 = _synth_eval({"H0": [0, 1], "H1": [0, 0]})
        report = gate_report(contestant, ctrl_a, ctrl_b, ctrl_c, hold, hold_c0,
                             n_boot=100, boot_seed=3)
        assert report["families_total"] == 2
        diffs = family_diff_values(hold, hold_c0)
        assert sum(len(v) for v in diffs.values()) == 4
        diffs2 = family_diff_values(hold, hold_c0[:-1])
        assert sum(len(v) for v in diffs2.values()) == 3
        arena = cfg["families"]["arena"]
        seeds = cfg["episode_protocol"]["order_seeds"]
        n_sizes = len([s for s in cfg["memory"]["report_sizes"]
                       if s != cfg["memory"]["cap"]]) * len(
                           cfg["memory"]["report_sizes_seeds"])
        units = build_units(cfg)
        for fam in arena + cfg["families"]["hold"]:
            expected = 3 + 3 * len(seeds) + (n_sizes if fam in arena else 0)
            got = sum(1 for u in units if u.get("family") == fam)
            assert got == expected, (fam, got, expected)

    for name, ok, detail in results:
        line = f"DRYRUN {'PASS' if ok else 'FAIL'} {name}"
        if detail:
            line += f" :: {detail}"
        print(line, flush=True)
    passed = sum(1 for _, ok, _ in results if ok)
    print(f"DRYRUN SUMMARY {passed}/{len(results)} "
          f"{'PASS' if passed == len(results) else 'FAIL'}", flush=True)
    return passed == len(results)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def check_instances(cfg) -> int:
    """CPU feasibility self-check: real build_instances with the frozen config.

    No GPU, no model: asserts every requested count is met and that there is
    no overlap with the ladder or the calibration rows.  Writes nothing.
    """
    if not LADDER_ROWS.exists():
        raise SystemExit(f"missing frozen ladder rows: {LADDER_ROWS}")
    frozen_rows = read_jsonl(LADDER_ROWS)
    calib_keys = load_calib_keys()
    per_source = {Path(path).name: {
        calib_forward_key(row) for row in read_jsonl(path)
        if row.get("direction") == "forward"} for path in CALIB_ROWS}
    instances = build_instances(cfg, frozen_rows, calib_keys)
    print(f"CHECK-INSTANCES ladder_rows={len(frozen_rows)} "
          f"calib_forward_keys={len(calib_keys)}", flush=True)
    problems = []
    for name in ("episodes", "eval", "validation"):
        entry = instances[name]
        per_family = " ".join(f"{fam}={entry['counts'][fam]}"
                              for fam in entry["counts"])
        row_keys = {ladder._row_key(r) for r in entry["rows"]}
        by_source = {src: len(row_keys & keys)
                     for src, keys in per_source.items()}
        print(f"CHECK-INSTANCES {name} n={len(entry['rows'])}: {per_family}",
              flush=True)
        print(f"CHECK-INSTANCES {name} overlap_ladder="
              f"{entry['n_overlap_frozen']} overlap_calib="
              f"{entry['n_overlap_calib']} calib_by_source={by_source} "
              f"duplicates={entry['duplicates']}", flush=True)
        if entry["short"]:
            problems.append(f"{name} short: {entry['short']}")
        if entry["n_overlap_frozen"]:
            problems.append(f"{name} overlaps ladder: "
                            f"{entry['n_overlap_frozen']}")
        if entry["n_overlap_calib"] or any(by_source.values()):
            problems.append(f"{name} overlaps calibration: "
                            f"{entry['n_overlap_calib']} {by_source}")
        if entry["duplicates"]:
            problems.append(f"{name} duplicates: {entry['duplicates']}")
    print(f"CHECK-INSTANCES cross_overlap: {instances['cross_overlap']}",
          flush=True)
    if any(instances["cross_overlap"].values()):
        problems.append(f"cross overlap: {instances['cross_overlap']}")
    if problems:
        print("CHECK-INSTANCES FAIL " + "; ".join(problems), flush=True)
        return 1
    print("CHECK-INSTANCES PASS", flush=True)
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Arena STEP 3 v1: episodic memory + verified rules "
                    "(write + dry-run only).")
    parser.add_argument("--config", default=str(CONFIG_PATH))
    parser.add_argument("--device", default=None,
                        help="cuda (default) or cpu; the model is never "
                             "loaded by --dry-run")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--check-instances", action="store_true",
                        help="CPU feasibility build of the frozen instances")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    cfg = load_config(args.config)
    print(f"DEVICE {args.device or cfg['device_default']} "
          f"MODEL {cfg['model']} ARENA {cfg['arena_version']}", flush=True)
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
