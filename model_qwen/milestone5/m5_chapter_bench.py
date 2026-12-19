"""Chapter bench: 4 novel-convention chapters, 20 tasks each (14 train + 6 eval).

Same exercise-dict format as m5_code_bench.load_exercises (plus a "doc" key
holding the chapter document text), so m5_code_bench.verify_solution works
unchanged. Prompts never contain the chapter document.
"""
from pathlib import Path
from typing import Dict, List, Optional

BASE = Path(__file__).resolve().parent
CHAPTERS_DIR = BASE / "chapters"

CHAPTER_SPLITS = {'wire_log': {'train': ['checksum2', 'escape-payload', 'unescape-payload', 'format-line', 'parse-line', 'parse-log', 'count-valid', 'payloads-for-tag', 'first-payload', 'last-payload', 'tags-in-order', 'count-by-tag', 'longest-payload', 'total-payload-len'], 'eval': ['is-valid-line', 'valid-lines', 'nth-payload', 'replace-payload', 'tag-of-line', 'common-tag']}, 'vault_ledger': {'train': ['fee-for', 'debit-total', 'balance-of', 'apply-deposit', 'apply-withdraw', 'apply-transfer', 'freeze-account', 'unfreeze-account', 'is-frozen', 'frozen-accounts', 'total-balance', 'apply-ops', 'final-balance', 'richest-account'], 'eval': ['can-withdraw', 'total-fees', 'successful-ops', 'unfrozen-total', 'accounts-below', 'frozen-balance-total']}, 'grid_query': {'train': ['match-row', 'filter-rows', 'count-matches', 'first-match', 'last-match', 'field-present-count', 'values-of', 'sum-int-field', 'min-int-field', 'max-int-field', 'agg-value', 'query-agg', 'distinct-count', 'any-match'], 'eval': ['all-rows-match', 'no-rows-match', 'avg-int-field', 'sorted-values', 'matched-field-count', 'first-value']}, 'pack_frame': {'train': ['parity-of', 'encode-frame', 'parse-frame', 'is-valid-frame', 'frame-payload-len', 'decode-frames', 'count-valid-frames', 'first-valid-payload', 'encode-frames', 'longest-payload', 'decode-stream', 'stream-valid-len', 'valid-frame-lengths', 'shortest-valid-payload'], 'eval': ['reencode-frame', 'replace-payload-frame', 'frame-at', 'sum-payload-lengths', 'all-valid-frames', 'nth-valid-payload']}}


def load_chapter_tasks(split: str = "all", chapters_dir: Optional[str] = None) -> List[Dict]:
    if split not in ("all", "train", "eval"):
        raise ValueError(f"split must be 'all', 'train' or 'eval', got {split!r}")
    base = Path(chapters_dir) if chapters_dir else CHAPTERS_DIR
    out: List[Dict] = []
    for chapter, splits in CHAPTER_SPLITS.items():
        doc = (base / chapter / "doc.md").read_text(encoding="utf-8").strip()
        for sp, slugs in splits.items():
            if split != "all" and sp != split:
                continue
            for slug in slugs:
                d = base / chapter / slug
                instr = (d / "instructions.md").read_text(encoding="utf-8").strip()
                stub_code = (d / "stub.py").read_text(encoding="utf-8")
                prompt = (
                    f"Write Python code for chapter exercise '{slug}' "
                    f"(cluster: {chapter}).\n"
                    f"The file stub.py will be tested with pytest. "
                    f"Return only Python code.\n\n{instr}\n\nStub:\n{stub_code}"
                )
                out.append({
                    "id": f"{chapter}:{sp}:{slug}",
                    "slug": slug,
                    "cluster": chapter,
                    "split": sp,
                    "tier": "A" if sp == "train" else "C",
                    "instructions": instr,
                    "prompt": prompt,
                    "stub_filename": "stub.py",
                    "stub_code": stub_code,
                    "test_filename": "test.py",
                    "test_code": (d / "test.py").read_text(encoding="utf-8"),
                    "exemplar_code": (d / "example.py").read_text(encoding="utf-8"),
                    "doc": doc,
                })
    return out
