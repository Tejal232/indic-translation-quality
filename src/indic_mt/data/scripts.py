"""Script detection utilities: Unicode-range classification and tokenization-cost analysis.

The fragmentation study here quantifies the claim that romanized (Latin-script)
Indic text is a materially easier distribution for subword tokenizers than
native-script text, which motivates the Hinglish handling strategy.
"""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field

# (start, end) inclusive codepoint ranges for the scripts we serve.
SCRIPT_RANGES: dict[str, tuple[int, int]] = {
    "devanagari": (0x0900, 0x097F),
    "bengali": (0x0980, 0x09FF),
    "gurmukhi": (0x0A00, 0x0A7F),
    "gujarati": (0x0A80, 0x0AFF),
    "odia": (0x0B00, 0x0B7F),
    "tamil": (0x0B80, 0x0BFF),
    "telugu": (0x0C00, 0x0C7F),
    "kannada": (0x0C80, 0x0CFF),
    "malayalam": (0x0D00, 0x0D7F),
    "sinhala": (0x0D80, 0x0DFF),
}

_LATIN_RANGES = ((0x0041, 0x005A), (0x0061, 0x007A), (0x00C0, 0x024F))

INDIC_SCRIPTS: frozenset[str] = frozenset(SCRIPT_RANGES)


def char_script(ch: str) -> str:
    """Classify one character into a script name; letters of unknown scripts map to 'other'."""
    cp = ord(ch)
    for name, (lo, hi) in SCRIPT_RANGES.items():
        if lo <= cp <= hi:
            return name
    if any(lo <= cp <= hi for lo, hi in _LATIN_RANGES):
        return "latin"
    if unicodedata.category(ch).startswith(("L",)):
        return "other"
    return "common"  # digits, punctuation, whitespace, currency signs


def is_indic_char(ch: str) -> bool:
    return char_script(ch) in INDIC_SCRIPTS


def script_histogram(text: str, letters_only: bool = True) -> dict[str, int]:
    """Count characters per script. With letters_only=True, 'common' chars are excluded."""
    counts: Counter[str] = Counter()
    for ch in unicodedata.normalize("NFC", text):
        s = char_script(ch)
        if letters_only and s == "common":
            continue
        counts[s] += 1
    return dict(counts)


def dominant_script(text: str) -> str:
    """Script with most letters; 'latin' when no Indic letters present at all."""
    hist = script_histogram(text)
    letters = {k: v for k, v in hist.items() if k not in ("common",)}
    if not letters:
        return "none"
    return max(letters, key=lambda k: (letters[k], k == "latin"))


def latin_share(text: str) -> float:
    """Fraction of letter characters that are Latin. 0.0 for pure-native, 1.0 for pure-romanized."""
    hist = script_histogram(text)
    total = sum(v for k, v in hist.items() if k != "common")
    if total == 0:
        return 0.0
    return hist.get("latin", 0) / total


@dataclass
class ScriptFragmentationStats:
    """Tokens-per-word and tokens-per-char per script group."""

    script: str
    words: int = 0
    chars: int = 0
    subwords: int = 0
    oov_words: int = 0

    @property
    def tokens_per_word(self) -> float:
        return self.subwords / self.words if self.words else 0.0

    @property
    def tokens_per_char(self) -> float:
        return self.subwords / self.chars if self.chars else 0.0


@dataclass
class FragmentationReport:
    per_script: dict[str, ScriptFragmentationStats] = field(default_factory=dict)

    def ratio(self, script_a: str, script_b: str = "latin") -> float | None:
        """tokens-per-char of script_a over script_b; the headline fragmentation number."""
        a, b = self.per_script.get(script_a), self.per_script.get(script_b)
        if a is None or b is None or b.tokens_per_char == 0 or a.chars == 0:
            return None
        return a.tokens_per_char / b.tokens_per_char


def fragmentation_report(
    texts: Iterable[str],
    tokenize_word: Callable[[str], Sequence[str]],
    vocab: set[str] | None = None,
) -> FragmentationReport:
    """Run a word-level tokenizer callable over each word and bucket results by word script.

    ``tokenize_word`` receives one whitespace-delimited word and returns subword
    strings (no specials). ``vocab`` optionally provides surface forms to count OOV words.
    """
    report = FragmentationReport()
    for text in texts:
        for word in text.split():
            script = dominant_script(word)
            if script == "none":
                continue
            stats = report.per_script.setdefault(script, ScriptFragmentationStats(script=script))
            stats.words += 1
            stats.chars += sum(1 for c in word if char_script(c) not in ("common", "none"))
            stats.subwords += len(tokenize_word(word))
            if vocab is not None and word not in vocab:
                stats.oov_words += 1
    return report
