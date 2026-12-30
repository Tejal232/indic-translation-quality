"""Span matching crossed sentence boundaries, so wrong predictions cancelled out.

`evaluate_rows` flattened every predicted and gold span in a pair into two lists and
scored them together. Spans are (start, end) *token indices within a sentence*, so two
unrelated sentences share the same index space: a false alarm on a row annotated as
clean lands on the exact coordinates of a gold span the predictor missed on another
row, and the greedy matcher calls that a true positive. The headline `error-span F1`
(README.md:77, docs/evaluation-plan.md:26) therefore reported 1.0 for a predictor wrong
on every sentence in the set, and its `precision` key -- the input to the "span recall
at 80% precision" gate, whose stated purpose is that "highlighted spans must be
trustworthy" -- measured nothing.
"""

from __future__ import annotations

import json
import sys

from indic_mt.eval.run_eval import evaluate_rows

# A real error over tokens 0-5 that the predictor misses (a genuine false negative).
MISSED = {"pair": "hi-en", "src": "ek lamba vakya hai", "ref": "a long sentence here",
          "hyp": "a long sentence here", "gold_spans": [[0, 5]], "pred_spans": []}
# A row annotated as having no errors, where the predictor invents one at the very
# same token indices (a genuine false positive).
FALSE_ALARM = {"pair": "hi-en", "src": "order deliver hua", "ref": "the order was delivered",
               "hyp": "the order was delivered", "gold_spans": [], "pred_spans": [[0, 5]]}


def span_row(rows):
    return evaluate_rows([dict(r) for r in rows])["pairs"]["hi-en"]["error_span"]


def test_a_miss_cannot_be_paid_for_by_a_false_alarm_on_another_sentence():
    """One FN + one FP is a worthless predictor, not a perfect one."""
    assert span_row([MISSED, FALSE_ALARM]) == {
        "precision": 0.0, "recall": 0.0, "f1": 0.0, "tp": 0.0,
    }


def test_a_hit_is_only_creditable_on_the_sentence_that_predicted_it():
    """Same coordinates, different sentences: still no match."""
    other = {"pair": "hi-en", "src": "do", "ref": "two words", "hyp": "two words",
             "gold_spans": [], "pred_spans": [[0, 5]]}
    hit = {"pair": "hi-en", "src": "teen", "ref": "three words", "hyp": "three words",
           "gold_spans": [[0, 5]], "pred_spans": [[0, 5]]}
    scored = span_row([hit, other])
    assert scored == {"precision": 0.5, "recall": 1.0, "f1": 0.6667, "tp": 1.0}


def test_true_positives_accumulate_across_sentences():
    """Two rows, one hit and one miss: micro counts, not a pooled index set."""
    second = {"pair": "hi-en", "src": "order deliver hua", "ref": "the order",
              "hyp": "the order", "gold_spans": [[2, 4]], "pred_spans": []}
    good = {"pair": "hi-en", "src": "ek", "ref": "one", "hyp": "one",
            "gold_spans": [[0, 1]], "pred_spans": [[0, 1]]}
    assert span_row([good, second]) == {
        "precision": 1.0, "recall": 0.5, "f1": 0.6667, "tp": 1.0,
    }


def test_the_cli_prints_the_per_sentence_number(tmp_path, monkeypatch, capsys):
    """The shipped path, not just the library call: `make eval` prints the fix."""
    from indic_mt.eval import run_eval

    path = tmp_path / "test.jsonl"
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in (MISSED, FALSE_ALARM)),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv",
                        ["run_eval", "--test-set", str(path),
                         "--out-dir", str(tmp_path / "metrics")])
    run_eval.main()
    printed = json.loads(capsys.readouterr().out)
    assert printed["pairs"]["hi-en"]["error_span"]["f1"] == 0.0
