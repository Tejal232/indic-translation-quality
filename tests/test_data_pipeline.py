"""Data prep and end-to-end metric sweep behavior (pure Python paths)."""

from __future__ import annotations

import json

from indic_mt.data.prepare import PrepStats, clean_pair, write_direction_files
from indic_mt.eval.run_eval import evaluate_rows


def test_clean_pair_drops_empty_and_oversized():
    assert clean_pair("", "x", True) == (False, "empty")
    assert clean_pair("x" * 200, "ok", False) == (False, "too_long")


def test_clean_pair_enforces_source_script_expectation():
    assert clean_pair("mera order", "my order", src_lang_is_indic=True) == (False, "script_mismatch")
    assert clean_pair("मेरा आर्डर", "my order", src_lang_is_indic=True)[0] is True
    assert clean_pair("my order", "मेरा आर्डर", src_lang_is_indic=False)[0] is True


def test_write_direction_files_buckets_and_counts(tmp_path):
    rows = [
        {"pair": "hi-en", "src": "मेरा आर्डर", "tgt": "my order", "src_is_indic": True},
        {"pair": "hi-en", "src": "mere order", "tgt": "bad script row", "src_is_indic": True},
        {"pair": "ta-en", "src": "வண்டி", "tgt": "vehicle", "src_is_indic": True},
    ]
    stats = PrepStats()
    counts = write_direction_files(rows, tmp_path, stats)
    assert counts == {"hi-en": 1, "ta-en": 1}
    assert stats.dropped_script_mismatch == 1
    lines = (tmp_path / "hi-en.jsonl").read_text(encoding="utf-8").splitlines()
    assert json.loads(lines[0])["tgt"] == "my order"


def test_evaluate_rows_computes_all_local_metrics():
    rows = [
        {"pair": "hi-en", "src": "ए", "ref": "one", "hyp": "one", "qe_risk": 0.05, "needs_edit": 0},
        {"pair": "hi-en", "src": "दो", "ref": "two", "hyp": "too", "qe_risk": 0.9, "needs_edit": 1,
         "gold_spans": [[0, 1]], "pred_spans": [[0, 1]]},
    ]
    out = evaluate_rows(rows)
    entry = out["pairs"]["hi-en"]
    assert entry["chrf"] > 0.5
    assert entry["qe_auroc"] == 1.0
    assert entry["error_span"]["f1"] == 1.0
    assert out["macro"]["chrf"] == entry["chrf"]
