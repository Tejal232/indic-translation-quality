"""Settings/registry behavior: env parsing, threshold validation, pair registry."""

from __future__ import annotations

import pytest

from indic_mt.config import SUPPORTED_PAIRS, Settings, get_pair


def test_ten_directions_are_registered():
    assert len(SUPPORTED_PAIRS) == 10
    assert {"hi-en", "en-hi", "bn-en", "ta-en", "te-en", "mr-en"} <= set(SUPPORTED_PAIRS)


def test_nllb_script_codes_match_the_scaffold_in_readme():
    assert get_pair("hi", "en").nllb_tag == ("hin_Deva", "eng_Latn")
    assert get_pair("ta", "en").nllb_tag == ("tam_Taml", "eng_Latn")


def test_unknown_pair_error_lists_supported_ids():
    with pytest.raises(ValueError, match="supported"):
        get_pair("xx", "en")


def test_from_env_reads_typed_overrides():
    s = Settings.from_env({"QE_TAU_PUBLISH": "0.2", "MAX_SEQ_LEN": "96", "DEVICE": "cuda"})
    assert s.qe_tau_publish == pytest.approx(0.2)
    assert s.max_seq_len == 96
    assert s.device == "cuda"


def test_empty_env_values_fall_back_to_defaults():
    s = Settings.from_env({"DEVICE": "  "})
    assert s.device == "cpu"


def test_settings_reject_inverted_gate_thresholds():
    with pytest.raises(ValueError, match="tau_publish"):
        Settings(qe_tau_publish=0.8, qe_tau_block=0.3)


def test_defaults_match_env_example():
    s = Settings()
    assert s.translator_model_id == "ai4bharat/indictrans2-indic-en-dist-200M"
    assert s.qe_encoder_id == "google/muril-base-cased"
    assert (s.qe_tau_publish, s.qe_tau_block) == (0.15, 0.75)
