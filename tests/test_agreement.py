"""Inter-annotator agreement against hand-computed cases."""

from __future__ import annotations

import pytest

from indic_mt.eval.agreement import cohens_kappa, krippendorff_alpha_nominal, percent_agreement


def test_kappa_matches_hand_computed_example():
    a = [1, 1, 1, 0, 0, 0, 1, 0]
    b = [1, 0, 1, 0, 0, 0, 1, 1]
    # po = 0.75, pe = 0.5 -> kappa = 0.5
    assert cohens_kappa(a, b) == pytest.approx(0.5)


def test_kappa_is_one_for_identical_labelings():
    labels = [1, 0, 1, 1, 0]
    assert cohens_kappa(labels, labels) == pytest.approx(1.0)


def test_kappa_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        cohens_kappa([1, 0], [1])


def test_alpha_is_one_for_unanimous_units():
    assert krippendorff_alpha_nominal([[1, 1], [0, 0]]) == pytest.approx(1.0)


def test_alpha_is_one_minus_ratio_for_all_disagreeing_units():
    # Do = 1, De = 2/3 -> alpha = -0.5 (negative values are valid)
    assert krippendorff_alpha_nominal([[0, 1], [0, 1]]) == pytest.approx(-0.5)


def test_alpha_is_zero_when_within_unit_matches_chance():
    # Do = 1/3, De = 1/3 -> alpha = 0
    assert krippendorff_alpha_nominal([[1, 1], [1, 1], [0, 1]]) == pytest.approx(0.0)


def test_percent_agreement_simple():
    assert percent_agreement([1, 1, 0], [1, 0, 0]) == pytest.approx(2 / 3)
