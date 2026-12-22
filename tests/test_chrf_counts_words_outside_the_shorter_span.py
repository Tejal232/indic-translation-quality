"""chrF has to see the words a hypothesis dropped or invented.

The inner loop paired hypothesis and reference words with `zip(..., strict=False)`,
so every word past `min(len(hyp), len(ref))` left both denominators instead of
landing in them. A translation that deleted 3 of 5 reference words scored the
same 1.0 as a perfect one, and the same for 4 hallucinated extras — which is the
exact failure mode chrF is gated on (README "chrF >= 55", docs/evaluation-plan.md
row "own impl in eval/metrics.py"). Truncation also manufactured the
BLEU-vs-chrF disagreement story: corpus_bleu sees the missing tail and reports
0.22 for a sentence chrF calls perfect.
"""
from __future__ import annotations

import pytest

from indic_mt.eval.metrics import chrf

# Padded trigrams of a one-letter word are {" ": 2, "a": 1, " a": 1, "a ": 1, " a ": 1}
# = 6 grams, so the cases below are hand-computable end to end.
_PER_WORD = 6.0


def test_deleting_reference_words_lowers_the_score() -> None:
    """hyp "a b" vs ref "a b c": P = 1.0, R = 12/18 -> F(beta=2) = 10/14."""
    score = chrf(["a b"], ["a b c"])
    assert score == pytest.approx(10 / 14)


def test_adding_words_the_reference_lacks_lowers_the_score() -> None:
    """chrF is recall-weighted, so insertions cost less than deletions but not zero."""
    score = chrf(["a b c"], ["a b"])
    assert score == pytest.approx(10 / 11)


def test_truncation_is_not_a_free_perfect_score() -> None:
    truncated = chrf(["alpha beta"], ["alpha beta gamma delta epsilon"])
    hallucinated = chrf(["alpha beta gamma delta epsilon"], ["alpha beta"])
    perfect = chrf(["alpha beta"], ["alpha beta"])
    assert perfect == pytest.approx(1.0)
    assert truncated < 1.0, "a 2-of-5-word answer must not score as a perfect translation"
    assert hallucinated < 1.0, "4 invented words must not score as a perfect translation"
    # beta=2 weights recall: dropping content is worse than adding it.
    assert truncated < hallucinated


def test_extra_words_only_degrade_precision_never_recall() -> None:
    """The reference denominator must not shrink when the hypothesis grows."""
    clean = chrf(["a b"], ["a b"])
    padded = chrf(["a b c"], ["a b"])
    assert padded < clean


def test_corpus_aggregate_still_accounts_for_ragged_lengths() -> None:
    hyps = ["a b", "a b c"]
    refs = ["a b c", "a b"]
    per_pair = [chrf([h], [r]) for h, r in zip(hyps, refs, strict=True)]
    # Corpus chrF pools counts, so it must sit between the two per-pair scores.
    pooled = chrf(hyps, refs)
    assert min(per_pair) <= pooled <= max(per_pair)
    # Pooled over both pairs: 30 hypothesis grams, 30 reference grams, 24 matched
    # -> P = R = 0.8 and F(beta=2) = 5*0.64/4.0.
    assert pooled == pytest.approx(5 * 0.8 * 0.8 / (4 * 0.8 + 0.8))
