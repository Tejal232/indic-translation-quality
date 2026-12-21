"""Deterministic romanization (Latin -> Devanagari) for romanized-Hindi input.

Conventions (documented, not guessed):
  * Consonants carry the implicit schwa: ``k`` -> ``क``.
  * A single ``a`` after a consonant just closes it with the implicit schwa
    (no matra); use ``aa`` for the ``ा`` matra. ``ii``/``uu`` are long matras.
  * Halants (्) are NOT recoverable from casual Hinglish ("namaste" -> ``नमसते``);
    an explicit ``'`` after a pending consonant forces a halant.
  * Unknown characters pass through unchanged; output is NFC-normalized.

This module deliberately exposes the ambiguity instead of hiding it: the QE
uncertainty analysis in the README builds on these documented gaps.
"""

from __future__ import annotations

import unicodedata

# Longest-first application order is derived from these dicts.
INDEPENDENT_VOWELS: dict[str, str] = {
    "a": "अ", "aa": "आ", "A": "आ", "i": "इ", "ii": "ई", "I": "ई",
    "u": "उ", "uu": "ऊ", "U": "ऊ", "e": "ए", "ai": "ऐ", "o": "ओ",
    "au": "औ", "ri": "ऋ",
}
MATRAS: dict[str, str] = {
    "aa": "ा", "A": "ा", "i": "ि", "ii": "ी", "I": "ी", "u": "ु", "uu": "ू",
    "U": "ू", "e": "े", "ai": "ै", "o": "ो", "au": "ौ",
}
CONSONANTS: dict[str, str] = {
    "chh": "छ", "ksh": "क्ष", "Sh": "ष", "kh": "ख", "gh": "घ", "jh": "झ",
    "th": "थ", "dh": "ध", "ph": "फ", "bh": "भ", "sh": "श", "ng": "ङ",
    "k": "क", "g": "ग", "c": "च", "j": "ज", "T": "ट", "D": "ड", "N": "ण",
    "t": "त", "d": "द", "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य",
    "r": "र", "l": "ल", "v": "व", "w": "व", "s": "स", "h": "ह", "z": "ज़",
    "f": "फ",
}

# Multi-char keys sorted longest-first for greedy matching.
_KEYS = sorted({*CONSONANTS, *MATRAS, *INDEPENDENT_VOWELS, "'"}, key=len, reverse=True)

_HALANT = "्"
_VOWELS = set(MATRAS) | set(INDEPENDENT_VOWELS)


def _convert_word(word: str) -> str:
    out: list[str] = []
    i = 0
    pending_consonant = False  # last emitted char is a consonant with implicit schwa
    while i < len(word):
        for key in _KEYS:
            if not word.startswith(key, i):
                continue
            token = key
            break
        else:
            # unknown char: flush pending schwa (emit nothing extra, it is implicit)
            out.append(word[i])
            pending_consonant = False
            i += 1
            continue

        if token == "'":
            if pending_consonant:
                out.append(_HALANT)
                pending_consonant = True  # cluster continues
            else:
                out.append("'")
        elif token in CONSONANTS:
            out.append(CONSONANTS[token])
            pending_consonant = True
        else:  # vowel token
            if pending_consonant:
                # short 'a' = implicit schwa (already there); others become matras
                matra = "" if token == "a" else MATRAS[token]
                out.append(matra)
                pending_consonant = False
            else:
                out.append(INDEPENDENT_VOWELS[token])
                pending_consonant = False
        i += len(token)
    return "".join(out)


def romanized_to_devanagari(text: str) -> str:
    """Transliterate Latin runs to Devanagari; non-Latin runs pass through."""
    result: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            word = "".join(run)
            if word.isascii() and any(ch.isalpha() for ch in word):
                result.append(_convert_word(word))
            else:
                result.append(word)
            run.clear()

    for ch in text:
        if ch.isascii() and (ch.isalpha() or ch == "'"):
            run.append(ch)
        else:
            flush()
            result.append(ch)
    flush()
    return unicodedata.normalize("NFC", "".join(result))


def looks_like_romanized_indic(text: str, min_latin_share: float = 0.9) -> bool:
    """Heuristic gate for applying romanization: pure-Latin input that is a candidate for transliteration."""
    from indic_mt.data.scripts import latin_share

    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    return latin_share(text) >= min_latin_share
