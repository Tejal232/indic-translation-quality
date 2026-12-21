"""HTTP behavior of the translate+gate service (Fake/Heuristic backends, no weights)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from indic_mt.api.main import create_app
from indic_mt.config import Settings

client = TestClient(create_app(settings=Settings()))


def test_healthz_reports_active_backends():
    body = client.get("/healthz").json()
    assert body["status"] == "ok"
    assert body["translator"] == "fake"
    assert body["qe"] == "heuristic"


def test_translate_returns_route_and_latency_per_item():
    resp = client.post(
        "/v1/translate",
        json={"texts": ["मेरा आर्डर लंबित है", "रिफंड कब मिलेगा"], "source_lang": "hi", "target_lang": "en"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["pair"] == "hi-en"
    assert len(body["results"]) == 2
    for item in body["results"]:
        assert item["route"] in {"publish", "review", "retranslate"}
        assert item["latency_ms"] >= 0
        assert item["input_category"] == "native"


def test_unknown_language_pair_is_rejected_with_guidance():
    resp = client.post("/v1/translate", json={"texts": ["hi"], "source_lang": "xx", "target_lang": "en"})
    assert resp.status_code == 400
    assert "unsupported pair" in resp.json()["detail"]


def test_romanized_input_is_transliterated_before_translation():
    from indic_mt.data.romanization import romanized_to_devanagari

    resp = client.post("/v1/translate", json={"texts": ["khaana"], "source_lang": "hi", "target_lang": "en"})
    item = resp.json()["results"][0]
    assert item["input_category"] == "romanized_latin"
    assert item["normalized_source"] == romanized_to_devanagari("khaana")
    assert any("\u0900" <= ch <= "\u097f" for ch in item["normalized_source"])


def test_flagged_items_land_in_the_review_queue_and_can_be_resolved():
    before = len(client.get("/v1/reviews").json())
    resp = client.post("/v1/translate", json={"texts": ["अ"], "source_lang": "hi", "target_lang": "en"})
    item = resp.json()["results"][0]
    assert item["route"] == "review"  # length anomaly -> middle band

    queue = client.get("/v1/reviews").json()
    assert len(queue) == before + 1
    resolved = client.post(f"/v1/reviews/{queue[0]['id']}/resolve", params={"outcome": "edited"}).json()
    assert resolved["resolved"] is True
    assert resolved["outcome"] == "edited"


def test_stats_track_route_mix_and_script_mix():
    client.post("/v1/translate", json={"texts": ["mera order late"], "source_lang": "hi", "target_lang": "en"})
    stats = client.get("/v1/stats").json()
    assert stats["items"] >= 1
    assert stats["romanized_share"] > 0
    assert set(stats["route_counts"]) <= {"publish", "review", "retranslate"}


def test_batch_over_limit_is_rejected_by_schema():
    resp = client.post(
        "/v1/translate",
        json={"texts": ["मेरा"] * 33, "source_lang": "hi", "target_lang": "en"},
    )
    assert resp.status_code == 422


def test_resolution_of_unknown_review_id_is_404():
    assert client.post("/v1/reviews/nope/resolve").status_code == 404
