"""Week-2 data prep: clean and bucket parallel pairs into per-direction JSONL.

Input format: Samanantar-style exports, one JSON object per line with
``src``, ``tgt``, ``src_lang``, ``tgt_lang`` (the HF ``ai4bharat/samanantar``
dump is converted to this shape by the Kaggle notebook in ``notebooks/``).
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from indic_mt.data.scripts import char_script, is_indic_char


@dataclass
class PrepStats:
    kept: int = 0
    dropped_empty: int = 0
    dropped_too_long: int = 0
    dropped_script_mismatch: int = 0
    per_pair: dict[str, int] = field(default_factory=dict)


def clean_pair(src: str, tgt: str, src_lang_is_indic: bool, max_chars: int = 180) -> tuple[bool, str]:
    """Return (keep, reason). Length and script checks only; LaBSE filtering runs on GPU."""
    if not src.strip() or not tgt.strip():
        return False, "empty"
    if len(src) > max_chars or len(tgt) > max_chars:
        return False, "too_long"
    if src_lang_is_indic and not any(is_indic_char(c) for c in src):
        return False, "script_mismatch"
    if not src_lang_is_indic and not any(char_script(c) == "latin" for c in src):
        return False, "script_mismatch"
    return True, "ok"


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                yield json.loads(line)


def write_direction_files(rows: Iterable[dict[str, Any]], out_dir: Path, stats: PrepStats) -> dict[str, int]:
    """Bucket rows into data/derived/<pair>.jsonl; returns per-pair counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    handles: dict[str, Any] = {}
    try:
        for row in rows:
            pair = row["pair"]
            keep, reason = clean_pair(row["src"], row["tgt"], row.get("src_is_indic", True))
            if not keep:
                if reason == "empty":
                    stats.dropped_empty += 1
                elif reason == "too_long":
                    stats.dropped_too_long += 1
                else:
                    stats.dropped_script_mismatch += 1
                continue
            if pair not in handles:
                handles[pair] = (out_dir / f"{pair}.jsonl").open("w", encoding="utf-8")
            handles[pair].write(json.dumps({"src": row["src"], "tgt": row["tgt"]}, ensure_ascii=False) + "\n")
            stats.kept += 1
            stats.per_pair[pair] = stats.per_pair.get(pair, 0) + 1
    finally:
        for fh in handles.values():
            fh.close()
    return dict(stats.per_pair)


def main() -> None:
    ap = argparse.ArgumentParser(description="Bucket raw parallel exports into per-direction JSONL")
    ap.add_argument("--input", required=True, help="converted Samanantar/PHINC export jsonl")
    ap.add_argument("--out-dir", default="data/derived")
    args = ap.parse_args()
    stats = PrepStats()
    counts = write_direction_files(iter_jsonl(args.input), Path(args.out_dir), stats)
    print(json.dumps({"counts": counts, "stats": stats.__dict__}, indent=2))


if __name__ == "__main__":
    main()
