"""Publish-gate behavior: thresholds, BIO decoding, heuristic QE signals."""

from __future__ import annotations

import pytest

from indic_mt.models.quality import (
    HeuristicQEPredictor,
    decode_bio,
    gate_decision,
    project_subword_bio,
)

TAU_PUB, TAU_BLOCK = 0.15, 0.75


def test_low_risk_routes_to_publish():
    assert gate_decision(0.05, TAU_PUB, TAU_BLOCK) == "publish"


def test_middle_band_routes_to_review():
    assert gate_decision(0.40, TAU_PUB, TAU_BLOCK) == "review"


def test_high_risk_routes_to_retranslate():
    assert gate_decision(0.90, TAU_PUB, TAU_BLOCK) == "retranslate"


def test_boundary_risk_equals_tau_publish_is_not_auto_published():
    assert gate_decision(TAU_PUB, TAU_PUB, TAU_BLOCK) == "review"


def test_inverted_thresholds_are_rejected():
    with pytest.raises(ValueError):
        gate_decision(0.5, 0.8, 0.2)


def test_risk_outside_probability_is_rejected():
    with pytest.raises(ValueError):
        gate_decision(1.2, TAU_PUB, TAU_BLOCK)


def test_bio_decoding_merges_contiguous_error_tokens():
    spans = decode_bio(["B-ERR", "I-ERR", "O", "B-ERR"])
    assert [(s.start_token, s.end_token) for s in spans] == [(0, 2), (3, 4)]


def test_bio_decoding_treats_orphan_i_as_span_start():
    spans = decode_bio(["O", "I-ERR", "I-ERR", "O"])
    assert [(s.start_token, s.end_token) for s in spans] == [(1, 3)]


def test_bio_decoding_closes_span_at_end_of_sequence():
    assert decode_bio(["O", "B-ERR"])[-1].end_token == 2


def test_bio_decoding_all_o_yields_no_spans():
    assert decode_bio(["O", "O", "unknown-tag"]) == []


def test_heuristic_flags_empty_translation_as_critical():
    pred = HeuristicQEPredictor().predict("मेरा आर्डर कहाँ है", "")
    assert pred.sentence_risk == pytest.approx(0.95)
    assert pred.spans[0].severity == "critical"


def test_heuristic_passes_clean_normal_output():
    pred = HeuristicQEPredictor().predict("काला धान उपलब्ध", "black rice available")
    assert pred.sentence_risk < TAU_PUB
    assert pred.spans == ()


def test_heuristic_catches_length_blowup_and_degeneration():
    pred = HeuristicQEPredictor().predict("ठीक", "aaaaaaaaaaaa")
    assert pred.sentence_risk == pytest.approx(1.0)
    labels = {s.label for s in pred.spans}
    assert {"length_anomaly", "degeneration"} <= labels


def test_subword_projection_identity_mode():
    assert project_subword_bio([10, 11, 12], [0, 1, 2]) == ["O", "B-ERR", "I-ERR"]


def test_subword_projection_merges_words_with_any_error():
    # subwords [a,b] belong to word 0 (error), [c,d] word 1 (clean)
    tags = project_subword_bio([1, 2, 3, 4], [1, 2, 0, 0], word_of_subword=[0, 0, 1, 1])
    assert tags == ["B-ERR", "O"]
