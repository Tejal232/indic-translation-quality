"""The error-span row was computed from a key nothing in the repo writes.

README's marquee comparison ("a model can win +2 BLEU while its error-span F1 and
critical-error rate get worse") and the >= 0.45 span gate are printed by
`evaluate_rows`, which read predictions off `row["pred_spans"]` -- a key no loader,
model, or CLI path produces. Every real run therefore reported precision 0 /
recall 0 / f1 0, and the one test that asserted 1.0 supplied the key by hand.
"""

from __future__ import annotations

import sys

from indic_mt.eval.run_eval import evaluate_rows
from indic_mt.models.quality import HeuristicQEPredictor

CLEAN_ROW = {"pair": "hi-en", "src": "ek lamba vakya", "ref": "a long sentence",
             "hyp": "a long sentence"}
# HeuristicQEPredictor: empty hypothesis -> ErrorSpan(0, 5); "???" -> ErrorSpan(0, 4),
# which is a Jaccard 0.25 hit against the single-token gold and so correctly misses.
OMISSION = {"pair": "hi-en", "src": "one two three four five", "ref": "one two three four five",
            "hyp": "", "gold_spans": [[0, 5]]}
PLACEHOLDER = {"pair": "hi-en", "src": "the order shipped today", "ref": "the order shipped today",
               "hyp": "the ??? shipped today", "gold_spans": [[1, 2]]}


def entry(rows, **kwargs):
    return evaluate_rows([dict(r) for r in rows], **kwargs)["pairs"]["hi-en"]


def test_a_gold_span_with_no_prediction_is_not_reported_as_a_zero():
    """"Never scored" and "scored, all wrong" cannot share a value."""
    assert "error_span" not in entry([OMISSION])


def test_the_predictor_supplies_the_spans_that_get_scored():
    result = entry([OMISSION, PLACEHOLDER], qe=HeuristicQEPredictor())["error_span"]
    assert result == {"precision": 0.5, "recall": 0.5, "f1": 0.5, "tp": 1.0}


def test_a_perfect_predictor_scores_one():
    class Perfect:
        name = "perfect"

        def predict(self, source, hypothesis):
            from indic_mt.models.quality import ErrorSpan, QEPrediction

            return QEPrediction(0.9, (ErrorSpan(0, len(source.split())),), self.name)

    assert entry([OMISSION], qe=Perfect())["error_span"]["f1"] == 1.0


def test_a_rows_own_pred_spans_override_the_predictor():
    rows = [{**OMISSION, "pred_spans": [[0, 5]]}, {**PLACEHOLDER, "pred_spans": [[1, 2]]}]
    assert entry(rows, qe=HeuristicQEPredictor())["error_span"]["f1"] == 1.0


def test_unlabelled_rows_are_excluded_and_empty_gold_is_a_real_negative():
    """Absence of `gold_spans` means "not annotated"; an empty list means "no errors".

    The old loop took predictions from every row in the pair, so a span predicted on
    an unannotated row was charged as a false positive against the labelled rows.
    """
    unlabelled = {"pair": "hi-en", "src": "kuch nahi", "ref": "nothing here",
                  "hyp": "nothing here", "pred_spans": [[0, 2]]}
    rows = [{**OMISSION, "pred_spans": [[0, 5]]}, unlabelled]
    assert entry(rows)["error_span"]["f1"] == 1.0

    negative = {**PLACEHOLDER, "gold_spans": [], "pred_spans": [[1, 2]]}
    scored = entry([{**OMISSION, "pred_spans": [[0, 5]]}, negative])["error_span"]
    assert scored == {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "tp": 1.0}


def test_the_cli_reports_a_measured_span_number(tmp_path, monkeypatch, capsys):
    """The shipped path, not just the library call: `run_eval --test-set` prints it."""
    import json

    from indic_mt.eval import run_eval

    path = tmp_path / "test.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False)
                  for r in (CLEAN_ROW, OMISSION, PLACEHOLDER)),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["run_eval", "--test-set", str(path),
                                      "--out-dir", str(tmp_path / "metrics")])
    run_eval.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["pairs"]["hi-en"]["error_span"]["f1"] == 0.5
