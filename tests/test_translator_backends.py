"""Backend behavior: fakes/baselines work everywhere; real backends fail fast without torch."""

from __future__ import annotations

import importlib.util
import json

import pytest

from indic_mt.config import get_pair
from indic_mt.models.baselines import DictionaryBaseline, PhraseMemory
from indic_mt.models.translator import FakeTranslator, IndicTrans2Backend


def test_fake_translator_is_deterministic_and_tagged():
    ft = FakeTranslator()
    pair = get_pair("hi", "en")
    assert ft.translate(["एक", "दो"], pair) == ["[hi-en] एक", "[hi-en] दो"]


def test_dictionary_baseline_substitutes_glossary_words():
    baseline = DictionaryBaseline({"kharidaari": "purchase", "lal": "red"})
    out = baseline.translate(["Kharidaari lal hai"], get_pair("hi", "en"))
    assert out == ["purchase red hai"]


def test_dictionary_baseline_learns_lexicon_from_parallel_jsonl(tmp_path):
    path = tmp_path / "lex.jsonl"
    path.write_text(
        json.dumps({"src": "kharidaari lal", "tgt": "purchase red"}) + "\n",
        encoding="utf-8",
    )
    baseline = DictionaryBaseline.from_jsonl(path)
    assert baseline.translate(["kharidaari"], get_pair("hi", "en")) == ["purchase"]


def test_phrase_memory_echoes_misses_so_qe_can_flag_them(tmp_path):
    path = tmp_path / "tm.jsonl"
    path.write_text(json.dumps({"src": "track order", "tgt": "आर्डर ट्रैक करें"}) + "\n", encoding="utf-8")
    tm = PhraseMemory.from_jsonl(path)
    out = tm.translate(["track order", "refund status"], get_pair("en", "hi"))
    assert out[0] == "आर्डर ट्रैक करें"
    assert out[1] == "refund status"  # untranslated echo
    assert (tm.hits, tm.misses) == (1, 1)


def test_real_translator_backend_fails_fast_without_torch():
    backend = IndicTrans2Backend("ai4bharat/indictrans2-indic-en-dist-200M")
    if importlib.util.find_spec("torch") is not None:
        pytest.skip("torch present: this test guards the CPU/dev install path only")
    with pytest.raises(RuntimeError, match="train"):
        backend.translate(["नमस्ते"], get_pair("hi", "en"))
