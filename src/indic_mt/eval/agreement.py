"""Inter-annotator agreement for the human MQM evaluation (docs/evaluation-plan.md §4).

The gold set is only trusted when agreement clears the pre-registered gate
(kappa / Krippendorff alpha >= 0.60); these implementations are pure Python and
unit-tested against hand-computed values.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def percent_agreement(a: Sequence, b: Sequence) -> float:
    if len(a) != len(b) or not a:
        raise ValueError("sequences must be equal length and non-empty")
    return sum(1 for x, y in zip(a, b, strict=True) if x == y) / len(a)


def cohens_kappa(a: Sequence, b: Sequence) -> float:
    """Cohen's kappa for two complete labelings over nominal categories."""
    if len(a) != len(b) or not a:
        raise ValueError("sequences must be equal length and non-empty")
    n = len(a)
    p_o = percent_agreement(a, b)
    ca, cb = Counter(a), Counter(b)
    p_e = sum((ca[c] / n) * (cb[c] / n) for c in set(ca) | set(cb))
    if p_e == 1.0:
        return 1.0 if p_o == 1.0 else 0.0
    return (p_o - p_e) / (1 - p_e)


def krippendorff_alpha_nominal(units: Sequence[Sequence]) -> float:
    """Krippendorff's alpha, nominal level, complete-case units (>= 2 values each).

    units[u][r] = value of reliability-sample u from rater r (missing values are
    out of scope here; the annotation export enforces completeness).
    """
    usable = [u for u in units if len(u) >= 2]
    if not usable:
        raise ValueError("need at least one unit with >= 2 values")
    pair_mismatch = 0.0
    pair_count = 0.0
    pooled: Counter = Counter()
    for u in usable:
        m = len(u)
        for i in range(m):
            for j in range(i + 1, m):
                pair_count += 1
                if u[i] != u[j]:
                    pair_mismatch += 1
        pooled.update(u)
    do = pair_mismatch / pair_count
    total = sum(pooled.values())
    de = 1.0 - sum(c * (c - 1) for c in pooled.values()) / (total * (total - 1)) if total > 1 else 0.0
    if de == 0.0:
        return 1.0 if do == 0.0 else 0.0
    return 1.0 - do / de
