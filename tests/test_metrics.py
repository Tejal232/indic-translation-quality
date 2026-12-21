"""Metric implementations verified against hand-computed values."""

from __future__ import annotations

import pytest

from indic_mt.eval.metrics import (
    auroc,
    chrf,
    corpus_bleu,
    error_span_f1,
    expected_calibration_error,
    wilson_interval,
)


def test_chrf_is_exactly_one_for_identical_sentences():
    hyps = ["मेरा आर्डर लंबित है", "refund initiated"]
    assert chrf(hyps, list(hyps)) == pytest.approx(1.0)


def test_chrf_of_disjoint_words_is_small_but_not_zero_due_to_space_ngrams():
    # padded ' ' character n-grams match; chrF must stay low
    score = chrf(["abc def"], ["xyz pqr"])
    assert 0.0 < score < 0.2


def test_bleu_is_one_for_identical_and_zero_for_disjoint():
    assert corpus_bleu(["the cat sat"], ["the cat sat"]) == pytest.approx(1.0)
    assert corpus_bleu(["the cat sat"], ["dog ran fast"]) == 0.0


def test_bleu_brevity_penalty_punishes_short_output():
    full = corpus_bleu(["the quick brown fox jumps"], ["the quick brown fox jumps over"])
    clipped = corpus_bleu(["the quick"], ["the quick brown fox jumps over"])
    assert clipped < full


def test_auroc_matches_hand_computed_value_with_ties():
    # classic example: scores [.1,.4,.3,.8], labels [0,0,1,1] -> 0.75
    assert auroc([0.1, 0.4, 0.3, 0.8], [0, 0, 1, 1]) == pytest.approx(0.75)


def test_auroc_of_perfect_ranking_is_one():
    assert auroc([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0]) == pytest.approx(1.0)


def test_auroc_of_full_tie_is_half():
    assert auroc([0.5, 0.5], [0, 1]) == pytest.approx(0.5)


def test_auroc_requires_both_classes():
    with pytest.raises(ValueError):
        auroc([0.1, 0.2], [1, 1])


def test_error_span_hit_uses_jaccard_threshold():
    # pred (0,4) vs gold (0,5): jaccard 4/5 = 0.8 >= 0.5 -> hit
    res = error_span_f1([(0, 4)], [(0, 5)])
    assert res["f1"] == pytest.approx(1.0)


def test_error_span_partial_recall():
    res = error_span_f1([(0, 4)], [(0, 5), (10, 12)])
    assert res["precision"] == pytest.approx(1.0)
    assert res["recall"] == pytest.approx(0.5)
    assert res["f1"] == pytest.approx(2 / 3)


def test_error_span_disjoint_scores_zero():
    assert error_span_f1([(6, 8)], [(0, 5)])["f1"] == 0.0


def test_ece_matches_hand_computed_value():
    # one bin: confidence 0.8, accuracy 0.5 -> ECE 0.3
    assert expected_calibration_error([0.8, 0.8], [1, 0]) == pytest.approx(0.3)


def test_ece_is_zero_for_perfect_calibration_signal():
    assert expected_calibration_error([0.5, 0.5], [1, 0]) == pytest.approx(0.0)


def test_wilson_interval_matches_known_80_percent_bounds():
    lo, hi = wilson_interval(80, 100)
    assert 0.71 < lo < 0.72
    assert 0.86 < hi < 0.87
