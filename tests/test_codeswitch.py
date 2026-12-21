"""Code-switch classification and MT input preparation behavior."""

from __future__ import annotations

from indic_mt.config import get_pair
from indic_mt.data.codeswitch import classify_input, code_switch_density, prepare_for_mt


def test_mixed_sentence_is_classified_code_mixed():
    assert classify_input("मेरा order pending है") == "code_mixed"


def test_code_switch_density_counts_latin_tokens_in_indic_sentence():
    # 2 of 4 letter tokens are Latin
    assert abs(code_switch_density("मेरा order pending है") - 0.5) < 1e-9


def test_pure_native_sentence_has_zero_density():
    assert code_switch_density("मेरा आर्डर लंबित है") == 0.0


def test_pure_latin_input_classified_romanized():
    assert classify_input("mera order cancel karo") == "romanized_latin"


def test_romanized_hindi_is_transliterated_for_indic_source_pair():
    pair = get_pair("hi", "en")
    prepared = prepare_for_mt("karo", pair)
    assert prepared.category == "romanized_latin"
    assert prepared.transliterated
    assert "करो" in prepared.text


def test_latin_input_for_english_source_pair_is_treated_as_english():
    pair = get_pair("en", "hi")
    prepared = prepare_for_mt("Track my order", pair)
    assert prepared.category == "latin_english"
    assert prepared.text == "Track my order"
    assert not prepared.transliterated


def test_code_mixed_input_passes_through_without_destructive_split():
    pair = get_pair("hi", "en")
    text = "मेरा order pending है"
    prepared = prepare_for_mt(text, pair)
    assert prepared.text == text
    assert prepared.histogram.get("latin", 0) > 0


def test_no_letter_input_is_flagged():
    assert classify_input("12345 !!!") == "no_letters"
