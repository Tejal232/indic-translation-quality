"""Threshold calibration on the human gold set (week 5, `make gate-calib`).

Pure Python: temperature-scale the QE scores (grid search over T minimizing ECE),
then choose tau_publish = largest publish volume with corrected-after-publish
proxy (1 - precision of needs_edit=0 inside the publish band) <= max_error_rate,
and tau_block so the retranslate band captures >= target_block_recall of
critical items. Emits a JSON consumed by the API config.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def logits(p: float, eps: float = 1e-6) -> float:
    p = min(max(p, eps), 1 - eps)
    return math.log(p / (1 - p))


def temperature_scale(
    scores: list[float],
    labels: list[int],
    grid: list[float] | None = None,
) -> tuple[float, list[float]]:
    """Grid-search T minimizing ECE of softmax-adjusted probabilities."""
    from indic_mt.eval.metrics import expected_calibration_error

    base_logits = [logits(s) for s in scores]
    best_t, best = 1.0, float("inf")
    for t in grid or [round(0.1 * k, 1) for k in range(1, 51)]:
        scaled = [sigmoid(z / t) for z in base_logits]
        ece = expected_calibration_error(scaled, labels)
        if ece < best:
            best_t, best = t, ece
    return best_t, [sigmoid(z / best_t) for z in base_logits]


def pick_thresholds(
    risks: list[float],
    needs_edit: list[int],
    max_publish_error_rate: float = 0.02,
    min_block_recall: float = 0.6,
) -> dict[str, float]:
    """Choose (tau_publish, tau_block) on the gold set. Deterministic."""
    order = sorted(range(len(risks)), key=lambda i: risks[i])
    n = len(order)
    tau_publish, tau_block = 0.15, 0.75

    # largest publish volume with error rate inside the band <= max_publish_error_rate
    best_k = 0
    for k in range(1, n + 1):
        band = order[:k]
        errors = sum(needs_edit[i] for i in band) / k
        if errors <= max_publish_error_rate:
            best_k = k
        else:
            break
    if best_k:
        tau_publish = risks[order[best_k - 1]] + 1e-9

    # block band should catch min_block_recall of all needs_edit items, with volume <= 15%
    total_edit = sum(needs_edit)
    caught = 0
    for k in range(1, max(1, int(0.15 * n)) + 1):
        i = order[n - k]
        caught += needs_edit[i]
        if total_edit and caught / total_edit >= min_block_recall:
            tau_block = max(risks[i] - 1e-9, tau_publish)
            break
    return {
        "tau_publish": round(min(tau_publish, tau_block), 4),
        "tau_block": round(tau_block, 4),
        "publish_share": round(best_k / n, 4) if n else 0.0,
        "gold_publish_error_rate": round(
            (sum(needs_edit[order[i]] for i in range(best_k)) / best_k) if best_k else 0.0, 4
        ),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True, help="jsonl rows with qe_risk + needs_edit")
    ap.add_argument("--out", default="metrics/gate_thresholds.json")
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.gold).read_text(encoding="utf-8").splitlines() if line.strip()]
    scores = [float(r["qe_risk"]) for r in rows]
    labels = [int(r["needs_edit"]) for r in rows]
    t, scaled = temperature_scale(scores, labels)
    thresholds = pick_thresholds(scaled, labels)
    result = {"temperature": t, **thresholds, "n": len(rows)}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
