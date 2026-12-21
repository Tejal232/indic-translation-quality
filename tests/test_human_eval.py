"""Human-eval task bookkeeping: bands, deterministic sampling, export/import, summary."""

from __future__ import annotations

from indic_mt.eval.human_eval import (
    Annotation,
    CandidateItem,
    read_annotations,
    stratified_sample,
    summarize_annotations,
    write_tasks,
)


def _item(i: int, risk: float) -> CandidateItem:
    return CandidateItem(
        id=f"item-{i:03d}",
        pair="hi-en",
        source=f"स्रोत {i}",
        hypothesis=f"source {i}",
        reference=None,
        qe_risk=risk,
    )


def test_candidate_band_assignment_uses_gate_thresholds():
    assert _item(1, 0.05).band(0.15, 0.75) == "publish"
    assert _item(2, 0.50).band(0.15, 0.75) == "review"
    assert _item(3, 0.99).band(0.15, 0.75) == "retranslate"


def test_stratified_sample_is_deterministic_and_respects_band_sizes():
    items = [_item(i, 0.05 if i % 2 else 0.5) for i in range(20)]
    sample = stratified_sample(items, {"publish": 3, "review": 2})
    again = stratified_sample(items, {"publish": 3, "review": 2})
    assert [s.id for s in sample] == [s.id for s in again]
    bands = [s.band(0.15, 0.75) for s in sample]
    assert bands.count("publish") == 3 and bands.count("review") == 2


def test_write_then_read_roundtrip(tmp_path):
    items = [_item(i, 0.5) for i in range(4)]
    tasks_path = tmp_path / "tasks.jsonl"
    assert write_tasks(items, tasks_path) == 4
    anns = [
        Annotation(item_id=f"item-{i:03d}", annotator="a1", needs_edit=i % 2, adequacy=4)
        for i in range(4)
    ]
    ann_path = tmp_path / "ann.jsonl"
    ann_path.write_text(
        "\n".join(
            __import__("json").dumps(
                {"item_id": a.item_id, "annotator": a.annotator, "needs_edit": a.needs_edit,
                 "adequacy": a.adequacy, "spans": list(a.spans), "notes": a.notes},
                ensure_ascii=False,
            )
            for a in anns
        ),
        encoding="utf-8",
    )
    reloaded = list(read_annotations(ann_path))
    assert [(a.item_id, a.needs_edit) for a in reloaded] == [(a.item_id, a.needs_edit) for a in anns]


def test_summarize_reports_agreement_gate_on_double_annotated_overlap():
    anns = []
    ids = set()
    for i in range(4):
        ids.add(f"item-{i:03d}")
        anns.append(Annotation(f"item-{i:03d}", "a1", needs_edit=1, adequacy=3))
        anns.append(Annotation(f"item-{i:03d}", "a2", needs_edit=1, adequacy=3))
    summary = summarize_annotations(anns, double_annotated_ids=ids)
    assert summary["n_items"] == 4
    assert summary["needs_edit_kappa"] == 1.0
    assert summary["adequacy_ge4_rate"] == 0.0
    assert summary["agreement_gate_passed"] is True
