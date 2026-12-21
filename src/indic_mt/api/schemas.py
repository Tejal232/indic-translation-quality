"""Request/response models for the translate+gate service."""

from __future__ import annotations

from pydantic import BaseModel, Field

MAX_TEXTS = 32


class TranslateRequest(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=MAX_TEXTS)
    source_lang: str = Field(min_length=2, max_length=2, examples=["hi"])
    target_lang: str = Field(min_length=2, max_length=2, examples=["en"])
    glossary_id: str | None = None


class ErrorSpanModel(BaseModel):
    start_token: int
    end_token: int
    label: str
    severity: str


class TranslationItem(BaseModel):
    source: str
    normalized_source: str
    input_category: str
    translation: str
    qe_risk: float
    route: str  # publish | review | retranslate
    spans: list[ErrorSpanModel] = []
    translator: str
    qe_model: str
    latency_ms: float


class TranslationResponse(BaseModel):
    pair: str
    results: list[TranslationItem]
    degraded: bool = False


class ReviewRecord(BaseModel):
    id: str
    pair: str
    source: str
    translation: str
    qe_risk: float
    spans: list[ErrorSpanModel] = []
    created_at: float
    resolved: bool = False
    outcome: str | None = None


class StatsResponse(BaseModel):
    requests: int
    items: int
    route_counts: dict[str, int]
    avg_latency_ms: float
    romanized_share: float
    code_mixed_share: float
    degraded: bool
