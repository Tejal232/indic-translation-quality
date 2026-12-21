"""Code-switch / romanized input handling for Indic text.

Classifies an incoming string as native-script, fully romanized, or code-mixed,
and prepares the form that actually goes to the translator. The classification
feeds three places: normalization, QE uncertainty reporting, and the script-mix
monitor in the API stats.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from indic_mt.config import PairSpec
from indic_mt.data.romanization import romanized_to_devanagari
from indic_mt.data.scripts import is_indic_char, latin_share, script_histogram

InputCategory = Literal["native", "romanized_latin", "code_mixed", "latin_english", "no_letters"]

_INDIC_DOMINANT_SHARE = 0.1  # any Indic letters at all => Indic-dominant sentence


def has_indic_letters(text: str) -> bool:
    return any(is_indic_char(ch) for ch in text)


def alpha_tokens(text: str) -> list[str]:
    """Whitespace tokens containing at least one letter."""
    return [tok for tok in text.split() if any(ch.isalpha() for ch in tok)]


def code_switch_density(text: str) -> float:
    """Share of letter-bearing tokens written in Latin, for Indic-dominant sentences.

    0.0 for pure-native input, 1.0 for pure-romanized input (no Indic letters).
    """
    tokens = alpha_tokens(text)
    if not tokens:
        return 0.0
    latin = sum(1 for tok in tokens if latin_share(tok) >= 0.5)
    return latin / len(tokens)


def classify_input(text: str) -> InputCategory:
    if not any(ch.isalpha() for ch in text):
        return "no_letters"
    if has_indic_letters(text):
        return "code_mixed" if latin_share(text) > _INDIC_DOMINANT_SHARE else "native"
    return "romanized_latin"


@dataclass(frozen=True)
class PreparedInput:
    original: str
    text: str  # what is sent to the translator
    category: InputCategory
    latin_share: float
    code_switch_density: float
    transliterated: bool
    histogram: dict[str, int]


def prepare_for_mt(text: str, pair: PairSpec, enable_romanization: bool = True) -> PreparedInput:
    """Normalize romanized input for Indic->English pairs; keep everything else verbatim.

    Code-mixed sentences are passed through untouched: the translator is augmented
    with code-mixed data (PHINC / WMT22 MixMT style) rather than destructively split.
    """
    category = classify_input(text)
    transliterated = False
    normalized = text
    if category == "romanized_latin" and pair.direction == "indic_to_en" and enable_romanization:
        normalized = romanized_to_devanagari(text)
        transliterated = True
    elif category == "romanized_latin" and pair.direction == "en_to_indic":
        category = "latin_english"
    return PreparedInput(
        original=text,
        text=normalized,
        category=category,
        latin_share=latin_share(text),
        code_switch_density=code_switch_density(text) if has_indic_letters(text) else 0.0,
        transliterated=transliterated,
        histogram=script_histogram(text),
    )
