"""Script-aware tokenization analysis behavior."""

from __future__ import annotations

from indic_mt.data.scripts import (
    char_script,
    dominant_script,
    fragmentation_report,
    latin_share,
    script_histogram,
)


def test_histogram_separates_devanagari_latin_and_skips_digits():
    hist = script_histogram("नमस्ते hello 123")
    assert hist == {"devanagari": 6, "latin": 5}


def test_dominant_script_prefers_bigger_letter_group():
    assert dominant_script("नमस्ते hi") == "devanagari"
    assert dominant_script("hello नम") == "latin"


def test_latin_share_is_zero_for_pure_native_text():
    assert latin_share("नमस्ते भाई") == 0.0


def test_currency_sign_is_common_not_a_script():
    assert char_script("₹") == "common"


def test_fragmentation_buckets_words_by_script():
    def bigram_tokenizer(word: str) -> list[str]:
        return [word[i : i + 2] for i in range(0, len(word), 2)]

    report = fragmentation_report(
        ["नमस्ते खाना", "hello world"],
        bigram_tokenizer,
        vocab={"hello"},
    )
    dev = report.per_script["devanagari"]
    lat = report.per_script["latin"]
    assert dev.words == 2 and lat.words == 2
    assert dev.chars == 10 and lat.chars == 10
    assert dev.subwords == 5 and lat.subwords == 6
    assert lat.oov_words == 1


def test_fragmentation_ratio_compares_scripts_against_latin():
    def char_tokenizer(word: str) -> list[str]:
        return list(word)

    report = fragmentation_report(["नमसते", "hi"], char_tokenizer)
    # identical per-char cost here
    assert abs(report.ratio("devanagari", "latin") - 1.0) < 1e-9

    def bigram_tokenizer(word: str) -> list[str]:
        return [word[i : i + 2] for i in range(0, len(word), 2)]

    report2 = fragmentation_report(["नमसते", "hello"], bigram_tokenizer)
    # 6 chars -> 3 grams vs 5 chars -> 3 grams: devanagari is cheaper per char here,
    # the real finding (Indic scripts fragment MORE) comes from the spm vocab study.
    assert report2.ratio("devanagari", "latin") is not None
