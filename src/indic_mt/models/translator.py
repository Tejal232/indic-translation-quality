"""Translation backends.

Protocol + fake/dev backends are pure Python and fully functional.
IndicTrans2Backend wraps the fine-tuned model and requires the ``train``
extra (torch/transformers); it fails fast with install guidance otherwise.
"""

from __future__ import annotations

import importlib.util
from typing import Protocol

from indic_mt.config import PairSpec

_TORCH_HINT = (
    "torch/transformers not installed: pip install -r requirements.txt (or the 'train' extra). "
    "GPU runs happen on Kaggle per the README budget."
)


def _require(module: str) -> None:
    if importlib.util.find_spec(module) is None:
        raise RuntimeError(f"{module} is required for the real backend. {_TORCH_HINT}")


class TranslatorBackend(Protocol):
    name: str

    def translate(self, texts: list[str], pair: PairSpec) -> list[str]: ...


class FakeTranslator:
    """Dev/CI backend: deterministic, no weights. Used by `make dev` and the test suite."""

    name = "fake"

    def translate(self, texts: list[str], pair: PairSpec) -> list[str]:
        return [f"[{pair.pair_id}] {t}" for t in texts]


class IndicTrans2Backend:
    """fp16 generation for IndicTrans2 (dist-200M) checkpoints, base or LoRA-merged.

    Sized for the free-GPU plan in the README: ~6-8 GB weights+activations, fits a
    single Kaggle T4 (16 GB); also serves on CPU with int8 via optimum (stretch).
    """

    name = "indictrans2-lora"

    def __init__(self, model_id: str, device: str = "cpu", max_new_tokens: int = 192) -> None:
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        _require("torch")
        _require("transformers")
        import torch  # noqa: F401  (guarded import)
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_id)
        if self.device == "cuda":
            self.model = self.model.half()
        self.model.to(self.device)
        self.model.eval()
        self._loaded = True

    def translate(self, texts: list[str], pair: PairSpec) -> list[str]:
        self._load()
        import torch

        enc = self.tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=256)
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            gen = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                num_beams=4,
                do_sample=False,
            )
        return [t.strip() for t in self.tokenizer.batch_decode(gen, skip_special_tokens=True)]
