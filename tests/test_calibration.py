"""Calibration behavior: temperature scaling and threshold selection on gold rows."""

from __future__ import annotations

import pytest

from indic_mt.eval.calibrate import logits, pick_thresholds, temperature_scale


def test_logits_and_sigmoid_roundtrip():
    assert logits(0.5) == pytest.approx(0.0)
    from indic_mt.eval.calibrate import sigmoid

    assert sigmoid(logits(0.3)) == pytest.approx(0.3, abs=1e-6)


def test_temperature_scale_returns_valid_range_and_scaled_scores():
    scores = [0.9, 0.85, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    t, scaled = temperature_scale(scores, labels)
    assert 0 < t <= 50
    assert len(scaled) == 4
    assert all(0.0 <= p <= 1.0 for p in scaled)
    assert scaled[0] > scaled[3]  # ordering preserved


def test_pick_thresholds_maximizes_publish_volume_under_error_budget():
    risks = [0.01, 0.05, 0.10, 0.20, 0.50, 0.90]
    labels = [0, 0, 0, 0, 1, 1]
    out = pick_thresholds(risks, labels, max_publish_error_rate=0.0, min_block_recall=0.5)
    assert out["tau_publish"] == pytest.approx(0.2, abs=1e-6)
    assert out["tau_block"] == pytest.approx(0.9, abs=1e-6)
    assert out["publish_share"] == pytest.approx(4 / 6, abs=1e-3)
    assert out["tau_publish"] <= out["tau_block"]


def test_pick_thresholds_respects_nonzero_error_budget():
    risks = [0.01, 0.05, 0.10, 0.20]
    labels = [0, 1, 0, 0]
    out = pick_thresholds(risks, labels, max_publish_error_rate=0.30, min_block_recall=0.5)
    # with the 0.3 budget, publishing the 0.05 item (1 error in 2 = 0.5 > 0.3)
    # is not allowed, so tau_publish stays at the 0.01 boundary
    assert out["tau_publish"] == pytest.approx(0.01, abs=1e-6)
