"""Non-neural baselines: dictionary/phrase-memory translation.

These exist so the QE head can be checked against a trivial predictor (if QE's
AUROC is barely above what overlap features give on baseline output, the learned
head is not earning its compute) and as a latency floor for the service.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from indic_mt.config import PairSpec


class DictionaryBaseline:
    """Word-level glossary substitution; unknown words pass through."""

    name = "dict-baseline"

    def __init__(self, lexicon: Mapping[str, str]) -> None:
        self.lexicon = dict(lexicon)

    @classmethod
    def from_jsonl(cls, path: str | Path, src_field: str = "src", tgt_field: str = "tgt") -> DictionaryBaseline:
        lex: dict[str, str] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            for s_word, t_word in zip(row[src_field].lower().split(), row[tgt_field].lower().split(), strict=False):
                lex.setdefault(s_word, t_word)
        return cls(lex)

    def translate(self, texts: list[str], pair: PairSpec) -> list[str]:
        out = []
        for text in texts:
            words = [self.lexicon.get(w.lower(), w) for w in text.split()]
            out.append(" ".join(words))
        return out


class PhraseMemory:
    """Exact-match translation memory over a parallel file; misses echo the source
    (which the QE heuristics should reliably flag as untranslated)."""

    name = "phrase-memory"

    def __init__(self, memory: Mapping[str, str]) -> None:
        self.memory = dict(memory)
        self.hits = 0
        self.misses = 0

    @classmethod
    def from_jsonl(cls, path: str | Path, src_field: str = "src", tgt_field: str = "tgt") -> PhraseMemory:
        mem: dict[str, str] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            mem[row[src_field].strip()] = row[tgt_field].strip()
        return cls(mem)

    def translate(self, texts: list[str], pair: PairSpec) -> list[str]:
        out = []
        for t in texts:
            hit = self.memory.get(t.strip())
            if hit is None:
                self.misses += 1
                out.append(t)
            else:
                self.hits += 1
                out.append(hit)
        return out
