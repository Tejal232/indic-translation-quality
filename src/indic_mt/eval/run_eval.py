"""Metric sweep -> metrics/<run_id>.json (README results table is generated here).

Test file rows: {"pair", "src", "ref", "hyp" (optional; else translated live),
"needs_edit": 0|1 (optional), "qe_risk": float (optional),
"gold_spans": [[s,e],...] (optional)}.

COMET is computed when unbabel-comet is importable (week-4 runs on Kaggle);
chrF/BLEU/QE metrics are pure Python and run anywhere.

Span prediction comes from the `qe` predictor passed to `evaluate_rows`; a row's own
``pred_spans`` overrides it. With neither, ``error_span`` is left out of the report
instead of being printed as 0.0. Rows are matched span-to-span *within* their own row and
only the counts are pooled, because ``[s, e]`` indexes tokens inside one sentence.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import time
import uuid
from collections import defaultdict
from pathlib import Path

from indic_mt.eval.metrics import (
    auroc,
    chrf,
    corpus_bleu,
    error_span_f1_per_sentence,
    expected_calibration_error,
)
from indic_mt.models.quality import HeuristicQEPredictor


def _row_pred_spans(row: dict, qe) -> list[tuple[int, int]] | None:
    """Where a row's predicted error spans come from.

    ``pred_spans`` on the row is the override (hand-built test sets use it). With no
    predictor and no override the span was *never scored*, which is not the same fact
    as "scored and found wrong", so this returns None and the caller omits the row.
    """
    if "pred_spans" in row:
        return [tuple(s) for s in row["pred_spans"]]
    if qe is None:
        return None
    pred = qe.predict(row["src"], row["hyp"])
    return [(s.start_token, s.end_token) for s in pred.spans]


def evaluate_rows(rows: list[dict], translate=None, qe=None) -> dict:
    """`qe` is a QEPredictor used to produce the span-level prediction; rows that
    carry their own ``pred_spans`` win over it."""
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if translate is not None and "hyp" not in row:
            row = dict(row)
            row["hyp"] = translate([row["src"]], row["pair"])[0]
        by_pair[row["pair"]].append(row)

    out: dict = {"run_id": uuid.uuid4().hex[:8], "generated_at": time.time(), "pairs": {}}
    for pair, prows in sorted(by_pair.items()):
        hyps = [r["hyp"] for r in prows]
        refs = [r["ref"] for r in prows]
        entry: dict = {
            "n": len(prows),
            "chrf": round(chrf(hyps, refs), 4),
            "bleu": round(corpus_bleu(hyps, refs), 4),
        }
        scored = [(r["qe_risk"], r["needs_edit"]) for r in prows if "qe_risk" in r and "needs_edit" in r]
        if scored:
            entry["qe_auroc"] = round(auroc([s for s, _ in scored], [y for _, y in scored]), 4)
            entry["qe_ece"] = round(expected_calibration_error([s for s, _ in scored], [y for _, y in scored]), 4)
        gilded = [r for r in prows if "gold_spans" in r]
        if gilded:
            spans = [(_row_pred_spans(r, qe), [tuple(s) for s in r["gold_spans"]])
                     for r in gilded]
            if all(p is not None for p, _ in spans):
                entry["error_span"] = {
                    k: round(v, 4) for k, v in error_span_f1_per_sentence(spans).items()
                }
        out["pairs"][pair] = entry

    macro = [m for m in ("chrf", "bleu", "qe_auroc") if all(m in e for e in out["pairs"].values())]
    out["macro"] = {m: round(sum(e[m] for e in out["pairs"].values()) / len(out["pairs"]), 4) for m in macro}

    if translate is not None and importlib.util.find_spec("comet") is not None:
        from comet import download_model, load_from_checkpoint  # guarded: heavy

        ckpt = download_model("Unbabel/wmt22-comet-da")
        model = load_from_checkpoint(ckpt)
        samples = [
            {"src": r["src"], "mt": r["hyp"], "ref": r["ref"]}
            for r in rows
            if {"src", "hyp", "ref"} <= set(r)
        ]
        if samples:
            out["comet"] = round(model.predict(samples, batch_size=8, gpus=0)["system_score"], 4)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-set", required=True)
    ap.add_argument("--out-dir", default="metrics")
    args = ap.parse_args()
    rows = [json.loads(line) for line in Path(args.test_set).read_text(encoding="utf-8").splitlines() if line.strip()]
    result = evaluate_rows(rows, qe=HeuristicQEPredictor())
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['run_id']}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
