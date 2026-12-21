"""FastAPI service: analyze -> translate -> QE -> calibrated gate -> review queue.

Backends are injected; the module-level ``app`` resolves them from the
environment so `make dev`/Docker work without weights (Heuristic/Fake), and a
T4/CPU deployment wires IndicTrans2Backend + MurilQEHead via ``build_real_app``.
"""

from __future__ import annotations

import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException

from indic_mt import __version__
from indic_mt.api.schemas import (
    ErrorSpanModel,
    ReviewRecord,
    StatsResponse,
    TranslateRequest,
    TranslationItem,
    TranslationResponse,
)
from indic_mt.config import Settings, get_pair
from indic_mt.data.codeswitch import prepare_for_mt
from indic_mt.models.quality import HeuristicQEPredictor, QEPrediction, gate_decision
from indic_mt.models.translator import FakeTranslator, TranslatorBackend


class _MemoryQueue:
    def __init__(self) -> None:
        self.items: dict[str, ReviewRecord] = {}

    def add(self, record: ReviewRecord) -> None:
        self.items[record.id] = record

    def list(self) -> list[ReviewRecord]:
        return [self.items[k] for k in sorted(self.items)]

    def resolve(self, rid: str, outcome: str) -> ReviewRecord | None:
        rec = self.items.get(rid)
        if rec is None:
            return None
        rec.resolved = True
        rec.outcome = outcome
        return rec


class _RedisQueue:
    """Redis-backed variant (docker-compose path); same surface as _MemoryQueue."""

    def __init__(self, url: str) -> None:
        import redis  # guarded: only imported when REDIS_URL is set

        self.client = redis.Redis.from_url(url, decode_responses=True)
        self.client.ping()
        self.key = "indic-qe:reviews"

    def add(self, record: ReviewRecord) -> None:
        self.client.hset(self.key, record.id, record.model_dump_json())

    def list(self) -> list[ReviewRecord]:
        return [ReviewRecord.model_validate(v) for v in self.client.hgetall(self.key).values()]

    def resolve(self, rid: str, outcome: str) -> ReviewRecord | None:
        raw = self.client.hget(self.key, rid)
        if raw is None:
            return None
        rec = ReviewRecord.model_validate(raw)
        rec.resolved = True
        rec.outcome = outcome
        self.client.hset(self.key, rid, rec.model_dump_json())
        return rec


def _make_queue(url: str | None) -> tuple[Any, bool]:
    if url:
        try:
            return _RedisQueue(url), False
        except Exception:  # redis down -> degraded in-memory, alarm in monitoring
            return _MemoryQueue(), True
    return _MemoryQueue(), False


def create_app(
    translator: TranslatorBackend | None = None,
    estimator: Any | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    translator = translator or FakeTranslator()
    estimator = estimator or HeuristicQEPredictor()
    queue, degraded = _make_queue(settings.redis_url)

    app = FastAPI(title="Indic MT + QE gate", version=__version__)
    state: dict[str, Any] = {
        "requests": 0,
        "items": 0,
        "route_counts": {},
        "latency_sum_ms": 0.0,
        "romanized": 0,
        "code_mixed": 0,
    }

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "translator": translator.name, "qe": estimator.name, "version": __version__}

    @app.post("/v1/translate", response_model=TranslationResponse)
    def translate(req: TranslateRequest) -> TranslationResponse:
        try:
            pair = get_pair(req.source_lang, req.target_lang)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        prepared = []
        for text in req.texts:
            if len(text) > settings.max_batch_chars:
                raise HTTPException(status_code=413, detail="single text exceeds max_batch_chars")
            prepared.append(prepare_for_mt(text, pair))

        t0 = time.perf_counter()
        outputs = translator.translate([p.text for p in prepared], pair)
        batch_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = batch_ms / max(1, len(outputs))

        results = []
        for prep, hyp in zip(prepared, outputs, strict=True):
            prediction: QEPrediction = estimator.predict(prep.text, hyp)
            route = gate_decision(prediction.sentence_risk, settings.qe_tau_publish, settings.qe_tau_block)
            results.append(
                TranslationItem(
                    source=prep.original,
                    normalized_source=prep.text,
                    input_category=prep.category,
                    translation=hyp,
                    qe_risk=round(prediction.sentence_risk, 4),
                    route=route,
                    spans=[ErrorSpanModel(**vars(s)) for s in prediction.spans],
                    translator=translator.name,
                    qe_model=prediction.model_version,
                    latency_ms=round(per_item_ms, 2),
                )
            )
            if route == "review":
                queue.add(
                    ReviewRecord(
                        id=uuid.uuid4().hex,
                        pair=pair.pair_id,
                        source=prep.original,
                        translation=hyp,
                        qe_risk=prediction.sentence_risk,
                        spans=[ErrorSpanModel(**vars(s)) for s in prediction.spans],
                        created_at=time.time(),
                    )
                )

        state["requests"] += 1
        state["items"] += len(results)
        state["latency_sum_ms"] += batch_ms
        for r in results:
            state["route_counts"][r.route] = state["route_counts"].get(r.route, 0) + 1
            if r.input_category == "romanized_latin":
                state["romanized"] += 1
            elif r.input_category == "code_mixed":
                state["code_mixed"] += 1

        return TranslationResponse(pair=pair.pair_id, results=results, degraded=degraded)

    @app.get("/v1/reviews", response_model=list[ReviewRecord])
    def reviews() -> list[ReviewRecord]:
        return queue.list()

    @app.post("/v1/reviews/{review_id}/resolve", response_model=ReviewRecord)
    def resolve(review_id: str, outcome: str = "edited") -> ReviewRecord:
        rec = queue.resolve(review_id, outcome)
        if rec is None:
            raise HTTPException(status_code=404, detail="unknown review id")
        return rec

    @app.get("/v1/stats", response_model=StatsResponse)
    def stats() -> StatsResponse:
        items = max(1, state["items"])
        return StatsResponse(
            requests=state["requests"],
            items=state["items"],
            route_counts=dict(state["route_counts"]),
            avg_latency_ms=round(state["latency_sum_ms"] / max(1, state["requests"]), 2),
            romanized_share=state["romanized"] / items,
            code_mixed_share=state["code_mixed"] / items,
            degraded=degraded,
        )

    return app


def build_real_app(settings: Settings | None = None) -> FastAPI:
    """Wire IndicTrans2 + MuRIL QE; call from an entrypoint on a machine with weights."""
    from indic_mt.models.quality import MurilQEHead
    from indic_mt.models.translator import IndicTrans2Backend

    settings = settings or Settings.from_env()
    backend = IndicTrans2Backend(settings.translator_model_id, device=settings.device)
    qe = MurilQEHead(settings.qe_encoder_id, device=settings.device)
    qe.load_checkpoint("checkpoints/qe_head.pt")
    return create_app(backend, qe, settings)


app = create_app()
