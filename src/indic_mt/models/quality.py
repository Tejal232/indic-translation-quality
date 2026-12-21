"""Quality estimation: data model, BIO span decoding, the publish gate, and backends.

The gate is the product. Everything here besides the MuRIL head is pure Python:
it runs in CI, in containers, and under tests with zero GPU.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

GateRoute = Literal["publish", "review", "retranslate"]


@dataclass(frozen=True)
class ErrorSpan:
    start_token: int  # inclusive
    end_token: int  # exclusive
    label: str = "translation_error"
    severity: str = "minor"


@dataclass(frozen=True)
class QEPrediction:
    sentence_risk: float  # P(post-editing needed), calibrated to [0, 1]
    spans: tuple[ErrorSpan, ...] = ()
    model_version: str = "unknown"
    degraded: bool = False


class QEPredictor(Protocol):
    name: str

    def predict(self, source: str, hypothesis: str) -> QEPrediction: ...


def gate_decision(sentence_risk: float, tau_publish: float, tau_block: float) -> GateRoute:
    """Three-band calibrated gate. Middle band routes to the human review queue."""
    if not 0.0 <= tau_publish <= tau_block <= 1.0:
        raise ValueError(f"invalid thresholds: tau_publish={tau_publish}, tau_block={tau_block}")
    if not 0.0 <= sentence_risk <= 1.0:
        raise ValueError(f"sentence_risk must be a probability, got {sentence_risk}")
    if sentence_risk < tau_publish:
        return "publish"
    if sentence_risk < tau_block:
        return "review"
    return "retranslate"


def decode_bio(tags: Sequence[str]) -> list[ErrorSpan]:
    """Decode BIO tag sequences ('B-ERR'/'I-ERR'/'O') into token spans.

    An 'I' without a preceding 'B' starts a span (robustness to head-miss);
    unknown tags are treated as 'O'.
    """
    spans: list[ErrorSpan] = []
    start: int | None = None
    for i, tag in enumerate(tags):
        if tag == "B-ERR":
            if start is not None:
                spans.append(ErrorSpan(start, i))
            start = i
        elif tag == "I-ERR":
            if start is None:
                start = i
        else:
            if start is not None:
                spans.append(ErrorSpan(start, i))
                start = None
    if start is not None:
        spans.append(ErrorSpan(start, len(tags)))
    return spans


class HeuristicQEPredictor:
    """Deterministic CPU-safe stand-in used by `make dev` and tests.

    Encodes the cheap-but-real signals (deletions, length blowups, degenerate
    repetition, placeholder leakage) that the learned head must beat.
    """

    name = "heuristic"

    def __init__(self, min_ratio: float = 0.35, max_ratio: float = 3.0) -> None:
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio

    def predict(self, source: str, hypothesis: str) -> QEPrediction:
        risk = 0.05
        spans: list[ErrorSpan] = []
        src_tokens = max(1, len(source.split()))

        if not hypothesis.strip():
            return QEPrediction(0.95, (ErrorSpan(0, src_tokens, "omission", "critical"),), self.name)

        ratio = len(hypothesis) / max(1, len(source))
        if ratio < self.min_ratio or ratio > self.max_ratio:
            risk += 0.55
            spans.append(ErrorSpan(0, src_tokens, "length_anomaly", "major"))
        if "???" in hypothesis or "#" in hypothesis:
            risk += 0.45
            spans.append(ErrorSpan(0, src_tokens, "placeholder_leak", "critical"))
        if len(hypothesis) >= 8 and len(set(hypothesis)) <= 2:
            risk += 0.6
            spans.append(ErrorSpan(0, src_tokens, "degeneration", "critical"))

        return QEPrediction(min(1.0, max(0.0, risk)), tuple(spans), self.name)


class MurilQEHead:
    """MuRIL-base two-head QE: sentence risk (post-edit needed) + BIO error spans.

    180M params, fp16 ~4 GB -> trains on Kaggle T4 in hours; inference runs on CPU
    in the serving container within the 40 ms budget (docs/architecture.md).
    """

    name = "muril-qe"

    def __init__(self, encoder_id: str = "google/muril-base-cased", device: str = "cpu") -> None:
        self.encoder_id = encoder_id
        self.device = device
        self.tokenizer = None
        self.model = None
        self._loaded = False

    def _load(self) -> None:
        if self._loaded:
            return
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
            raise RuntimeError("torch/transformers required for MurilQEHead. See requirements.txt 'train' extra.")
        from torch import nn
        from transformers import AutoModel

        class _Heads(nn.Module):
            def __init__(self, encoder: nn.Module, hidden: int) -> None:
                super().__init__()
                self.encoder = encoder
                self.sentence = nn.Linear(hidden, 2)
                self.tokens = nn.Linear(hidden, 3)  # O / B-ERR / I-ERR

            def forward(self, input_ids, attention_mask):  # type: ignore[no-untyped-def]
                out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
                return self.sentence(out.pooler_output), self.tokens(out.last_hidden_state)

        encoder = AutoModel.from_pretrained(self.encoder_id)
        self.model = _Heads(encoder, encoder.config.hidden_size)
        self.model.to(self.device)
        self._loaded = True

    def load_checkpoint(self, path: str) -> None:
        """Load head weights + tokenizer produced by models.train_quality (epoch checkpoints from HF Hub)."""
        self._load()
        import torch

        state = torch.load(path, map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.tokenizer = state["tokenizer"]
        self.model.to(self.device).eval()

    def predict(self, source: str, hypothesis: str) -> QEPrediction:
        self._load()
        if self.tokenizer is None:
            raise RuntimeError("call load_checkpoint() from models.train_quality output first")
        import torch

        enc = self.tokenizer(
            [f"{source} [SEP] {hypothesis}"],
            return_tensors="pt",
            truncation=True,
            max_length=256,
        )
        enc = {k: v.to(self.device) for k, v in enc.items()}
        with torch.no_grad():
            logits_sent, logits_tok = self.model(
                input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]
            )
        probs = torch.softmax(logits_sent, dim=-1)[0, 1].item()
        tags = logits_tok.argmax(dim=-1)[0].tolist()
        word_tags = project_subword_bio(enc["input_ids"][0].tolist(), tags)
        return QEPrediction(float(probs), tuple(decode_bio(word_tags)), self.name)


def project_subword_bio(
    input_ids: list[int],
    tag_ids: list[int],
    word_of_subword: list[int] | None = None,
) -> list[str]:
    """Project subword BIO tags onto whitespace words.

    A word is error-tagged when any of its subwords is (first error subword ->
    ``B-ERR``, later ones -> ``I-ERR``). ``word_of_subword`` gives, per subword
    position, the word index it belongs to; without it the projection is the
    identity (each subword is its own word — used for tests).
    """
    labels = {0: "O", 1: "B-ERR", 2: "I-ERR"}
    if word_of_subword is None:
        return [labels.get(int(t), "O") for t in tag_ids[: len(input_ids)]]

    n_words = max(word_of_subword[: len(input_ids)], default=-1) + 1
    word_has_error = [False] * n_words
    for pos, tag in enumerate(tag_ids[: len(input_ids)]):
        if int(tag) != 0:
            w = word_of_subword[pos]
            if 0 <= w < n_words:
                word_has_error[w] = True

    tags_out: list[str] = []
    in_span = False
    for err in word_has_error:
        if err and not in_span:
            tags_out.append("B-ERR")
            in_span = True
        elif err:
            tags_out.append("I-ERR")
        else:
            tags_out.append("O")
            in_span = False
    return tags_out
