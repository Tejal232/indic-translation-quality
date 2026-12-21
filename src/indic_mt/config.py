"""Environment-driven settings and the supported language-pair registry.

Pure stdlib + dataclasses so it imports everywhere (Kaggle, CI, containers)
without pydantic/torch in the loop.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

Direction = Literal["indic_to_en", "en_to_indic"]


@dataclass(frozen=True)
class PairSpec:
    pair_id: str  # canonical form, e.g. "hi-en"
    source: str  # ISO 639-1 of source
    target: str  # ISO 639-1 of target
    nllb_tag: tuple[str, str]  # NLLB-200 style codes (script-aware)
    indictrans_name: tuple[str, str]  # IndicTrans2 language names
    direction: Direction


def _pair(source: str, target: str, nllb_s: str, nllb_t: str, name_s: str, name_t: str) -> PairSpec:
    direction: Direction = "indic_to_en" if target == "en" else "en_to_indic"
    return PairSpec(f"{source}-{target}", source, target, (nllb_s, nllb_t), (name_s, name_t), direction)


SUPPORTED_PAIRS: dict[str, PairSpec] = {
    p.pair_id: p
    for p in [
        _pair("hi", "en", "hin_Deva", "eng_Latn", "Hindi", "English"),
        _pair("en", "hi", "eng_Latn", "hin_Deva", "English", "Hindi"),
        _pair("bn", "en", "ben_Beng", "eng_Latn", "Bengali", "English"),
        _pair("en", "bn", "eng_Latn", "ben_Beng", "English", "Bengali"),
        _pair("ta", "en", "tam_Taml", "eng_Latn", "Tamil", "English"),
        _pair("en", "ta", "eng_Latn", "tam_Taml", "English", "Tamil"),
        _pair("te", "en", "tel_Telu", "eng_Latn", "Telugu", "English"),
        _pair("en", "te", "eng_Latn", "tel_Telu", "English", "Telugu"),
        _pair("mr", "en", "mar_Deva", "eng_Latn", "Marathi", "English"),
        _pair("en", "mr", "eng_Latn", "mar_Deva", "English", "Marathi"),
    ]
}


def get_pair(source: str, target: str) -> PairSpec:
    """Return the PairSpec for a code pair; raises ValueError listing valid ids."""
    spec = SUPPORTED_PAIRS.get(f"{source.lower()}-{target.lower()}")
    if spec is None:
        valid = ", ".join(sorted(SUPPORTED_PAIRS))
        raise ValueError(f"unsupported pair {source}-{target}; supported: {valid}")
    return spec


@dataclass(frozen=True)
class Settings:
    translator_model_id: str = "ai4bharat/indictrans2-indic-en-dist-200M"
    translator_model_id_en_indic: str = "ai4bharat/indictrans2-en-indic-dist-200M"
    qe_encoder_id: str = "google/muril-base-cased"
    comet_model_id: str = "Unbabel/wmt22-comet-da"
    hf_token: str | None = None
    device: str = "cpu"
    redis_url: str | None = None
    qe_tau_publish: float = 0.15
    qe_tau_block: float = 0.75
    max_seq_len: int = 128
    lora_r: int = 16
    lora_alpha: int = 32
    train_subsample_per_direction: int = 150_000
    max_batch_chars: int = 20_000
    api_port: int = 8000

    def __post_init__(self) -> None:
        if not 0.0 <= self.qe_tau_publish <= self.qe_tau_block <= 1.0:
            raise ValueError(
                "gate thresholds must satisfy 0 <= tau_publish <= tau_block <= 1, got "
                f"tau_publish={self.qe_tau_publish}, tau_block={self.qe_tau_block}"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        e = os.environ if env is None else env

        def _f(key: str, default: float) -> float:
            raw = e.get(key, "").strip()
            return float(raw) if raw else default

        def _i(key: str, default: int) -> int:
            raw = e.get(key, "").strip()
            return int(raw) if raw else default

        def _s(key: str, default: str | None) -> str | None:
            raw = e.get(key, "").strip()
            return raw if raw else default

        return cls(
            translator_model_id=_s("TRANSLATOR_MODEL_ID", cls.translator_model_id) or "",
            translator_model_id_en_indic=_s("TRANSLATOR_MODEL_ID_EN_INDIC", cls.translator_model_id_en_indic) or "",
            qe_encoder_id=_s("QE_ENCODER_ID", cls.qe_encoder_id) or "",
            comet_model_id=_s("COMET_MODEL_ID", cls.comet_model_id) or "",
            hf_token=_s("HF_TOKEN", None),
            device=_s("DEVICE", "cpu") or "cpu",
            redis_url=_s("REDIS_URL", None),
            qe_tau_publish=_f("QE_TAU_PUBLISH", 0.15),
            qe_tau_block=_f("QE_TAU_BLOCK", 0.75),
            max_seq_len=_i("MAX_SEQ_LEN", 128),
            lora_r=_i("LORA_R", 16),
            lora_alpha=_i("LORA_ALPHA", 32),
            train_subsample_per_direction=_i("TRAIN_SUBSAMPLE_PER_DIRECTION", 150_000),
            max_batch_chars=_i("MAX_BATCH_CHARS", 20_000),
            api_port=_i("API_PORT", 8000),
        )
