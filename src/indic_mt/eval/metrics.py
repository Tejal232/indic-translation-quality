"""MT and QE metrics, pure Python (no torch/numpy needed in CI).

These are the gating numbers for the project (README, docs/evaluation-plan.md).
Real runs cross-check chrf/corpus_bleu against sacrebleu and add COMET via
unbabel-comet (guarded in run_eval).

Known simplification: chrF here uses padded-word character n-grams without
sacrebleu's exact whitespace handling; deltas < 1 point vs sacrebleu are
expected and fine for target tracking.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import zip_longest


def _char_ngrams(word: str, max_n: int) -> Counter[str]:
    padded = f" {word} "
    grams: Counter[str] = Counter()
    for n in range(1, max_n + 1):
        for i in range(len(padded) - n + 1):
            grams[padded[i : i + n]] += 1
    return grams


def chrf(
    hypotheses: Sequence[str],
    references: Sequence[str],
    max_n: int = 6,
    beta: float = 2.0,
) -> float:
    """Corpus chrF (recall-weighted char n-gram F), 1:1 sentence pairs.

    Every word counts on its own side, so truncation and hallucination are
    charged: with beta=2 a dropped reference word costs more than an extra one.
    """
    if len(hypotheses) != len(references) or not hypotheses:
        raise ValueError("chrf needs equal-length non-empty hyp/ref lists")
    total_matches = total_h = total_r = 0
    for hyp, ref in zip(hypotheses, references, strict=True):
        # zip_longest, not zip: a word the hypothesis dropped still has reference
        # n-grams to charge recall against, and an invented word still charges
        # precision. Pairing only the overlapping prefix made both free.
        for h_word, r_word in zip_longest(hyp.split(), ref.split(), fillvalue=""):
            if not h_word and not r_word:
                continue
            hg = _char_ngrams(h_word, max_n) if h_word else Counter()
            rg = _char_ngrams(r_word, max_n) if r_word else Counter()
            total_matches += sum(min(c, rg[g]) for g, c in hg.items())
            total_h += sum(hg.values())
            total_r += sum(rg.values())
    if total_h == 0 or total_r == 0:
        return 0.0
    precision = total_matches / total_h
    recall = total_matches / total_r
    if precision == 0 or recall == 0:
        return 0.0
    b2 = beta * beta
    return (1 + b2) * precision * recall / (b2 * precision + recall)


def corpus_bleu(hypotheses: Sequence[str], references: Sequence[str], max_n: int = 4) -> float:
    """Corpus BLEU (unsmoothed, clipped n-gram precisions, exp brevity penalty).

    Reported for the metric-disagreement analysis only — never gated on (see
    docs/evaluation-plan.md §1).
    """
    if len(hypotheses) != len(references) or not hypotheses:
        raise ValueError("bleu needs equal-length non-empty hyp/ref lists")
    matches = [0] * max_n
    totals = [0] * max_n
    hyp_len = ref_len = 0
    for hyp, ref in zip(hypotheses, references, strict=True):
        h_tokens, r_tokens = hyp.split(), ref.split()
        hyp_len += len(h_tokens)
        ref_len += len(r_tokens)
        for n in range(1, max_n + 1):
            hg = Counter(tuple(h_tokens[i : i + n]) for i in range(len(h_tokens) - n + 1))
            rg = Counter(tuple(r_tokens[i : i + n]) for i in range(len(r_tokens) - n + 1))
            matches[n - 1] += sum(min(c, rg[g]) for g, c in hg.items())
            totals[n - 1] += sum(hg.values())
    precisions = []
    for n in range(max_n):
        if totals[n] == 0:
            # vacuously perfect precision for n-grams no hypothesis can produce
            continue
        if matches[n] == 0:
            return 0.0
        precisions.append(matches[n] / totals[n])
    if not precisions:
        return 0.0
    geo = math.exp(sum(math.log(p) for p in precisions) / len(precisions))
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    return bp * geo


def error_span_f1(
    predicted: Iterable[tuple[int, int]],
    gold: Iterable[tuple[int, int]],
    jaccard_threshold: float = 0.5,
) -> dict[str, float]:
    """Span-level F1 for ONE sentence; a prediction matches gold at token-set Jaccard >= threshold.

    Spans are (start, end) token-index pairs, end exclusive. Greedy 1-1 matching,
    best-Jaccard pairs first. Both lists must belong to the same sentence: the indices
    are positional, so a span from one sentence can sit on top of a span from another.
    Use error_span_f1_per_sentence to score a whole test set.
    """
    preds, golds = list(predicted), list(gold)

    def _jaccard(a: tuple[int, int], b: tuple[int, int]) -> float:
        ta = set(range(a[0], a[1]))
        tb = set(range(b[0], b[1]))
        union = ta | tb
        return len(ta & tb) / len(union) if union else 0.0

    scored = sorted(
        ((_jaccard(p, g), i, j) for i, p in enumerate(preds) for j, g in enumerate(golds)),
        reverse=True,
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    tp = 0
    for jac, i, j in scored:
        if jac < jaccard_threshold or i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tp += 1
    precision = tp / len(preds) if preds else 0.0
    recall = tp / len(golds) if golds else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": float(tp)}


def error_span_f1_per_sentence(
    groups: Iterable[tuple[Iterable[tuple[int, int]], Iterable[tuple[int, int]]]],
    jaccard_threshold: float = 0.5,
) -> dict[str, float]:
    """Micro-averaged span F1 over (predicted, gold) span lists, one per sentence.

    Matching stays inside a sentence because span coordinates are token *positions
    within that sentence*: pooled across sentences, a false alarm on a row annotated as
    clean lands on the coordinates of a gold span missed on a different row and scores
    as a hit, so one FN plus one FP - a predictor wrong on both rows - reads as perfect.
    Counts, not ratios, are what average across rows.
    """
    tp = n_pred = n_gold = 0
    for preds, golds in groups:
        preds, golds = list(preds), list(golds)
        n_pred += len(preds)
        n_gold += len(golds)
        tp += int(error_span_f1(preds, golds, jaccard_threshold)["tp"])
    precision = tp / n_pred if n_pred else 0.0
    recall = tp / n_gold if n_gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": float(tp)}


def auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    pairs = list(zip(scores, labels, strict=True))
    pos = [s for s, y in pairs if y == 1]
    neg = [s for s, y in pairs if y == 0]
    if not pos or not neg:
        raise ValueError("auroc needs both classes present")
    order = sorted(pairs, key=lambda p: p[0])
    ranks: dict[int, float] = {}
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and order[j + 1][0] == order[i][0]:
            j += 1
        avg_rank = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[id(order[k])] = avg_rank
        i = j + 1
    n1, n2 = len(pos), len(neg)
    sum_pos = sum(ranks[id(p)] for p in pairs if p[1] == 1)
    return (sum_pos - n1 * (n1 + 1) / 2) / (n1 * n2)


def expected_calibration_error(probs: Sequence[float], labels: Sequence[int], n_bins: int = 10) -> float:
    """Bin-and-weight |accuracy - confidence|; target <= 0.08 after temperature scaling."""
    if len(probs) != len(labels) or not probs:
        raise ValueError("ece needs equal-length non-empty inputs")
    bins: list[list[tuple[float, int]]] = [[] for _ in range(n_bins)]
    for p, y in zip(probs, labels, strict=True):
        idx = min(int(p * n_bins), n_bins - 1)
        bins[idx].append((p, y))
    n = len(probs)
    ece = 0.0
    for b in bins:
        if not b:
            continue
        conf = sum(p for p, _ in b) / len(b)
        acc = sum(y for _, y in b) / len(b)
        ece += len(b) / n * abs(acc - conf)
    return ece


def wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson 95% score interval — every human-eval rate is reported with this."""
    if n <= 0:
        raise ValueError("n must be positive")
    ph = successes / n
    denom = 1 + z * z / n
    center = (ph + z * z / (2 * n)) / denom
    half = z * math.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))
