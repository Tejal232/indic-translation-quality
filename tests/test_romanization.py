"""Romanization behavior: documented deterministic expansions and pass-throughs."""

from __future__ import annotations

import unicodedata

from indic_mt.data.romanization import looks_like_romanized_indic, romanized_to_devanagari


def test_casual_hinglish_word_expands_with_documented_table():
    # halants are not recoverable from casual romanization; this exact output is
    # the documented convention (README: "namaste" -> नमसते, not नमस्ते).
    assert romanized_to_devanagari("namaste") == "नमसते"


def test_long_a_becomes_aa_matra():
    # single 'a' = inherent schwa, 'aa' = the ा matra (documented convention)
    assert romanized_to_devanagari("khaana") == "खान"
    assert romanized_to_devanagari("khaanaa") == "खाना"


def test_diphthong_ai_becomes_ai_matra_after_consonant():
    assert romanized_to_devanagari("hai") == "है"


def test_explicit_apostrophe_forces_halant():
    assert romanized_to_devanagari("mat'b") == "मत्ब"


def test_native_script_passes_through_unchanged():
    text = "नमस्ते"
    assert romanized_to_devanagari(text) == text


def test_digits_and_punctuation_are_preserved():
    out = romanized_to_devanagari("123! order #45")
    assert "123!" in out and "#45" in out


def test_output_is_nfc_normalized():
    decomposed = unicodedata.normalize("NFD", "khaana")
    out = romanized_to_devanagari(decomposed)
    assert out == unicodedata.normalize("NFC", out)


def test_gate_only_flags_pure_latin_text():
    assert looks_like_romanized_indic("mera order cancel karo")
    assert not looks_like_romanized_indic("मेरा order cancel")
    assert not looks_like_romanized_indic("12345")
