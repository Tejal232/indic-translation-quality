"""Annotation task construction and human-eval bookkeeping.

Pure Python: band assignment, deterministic stratified sampling (so the week-4
annotation sprints are reproducible), JSONL export/import, and summarizing
collected labels with Wilson intervals + agreement gates.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from indic_mt.eval.agreement import cohens_kappa, krippendorff_alpha_nominal
from indic_mt.eval.metrics import wilson_interval
from indic_mt.models.quality import gate_decision

MQM_SEVERITIES = ("critical", "major", "minor", "neutral")
MQM_CATEGORIES = ("accuracy", "fluency", "terminology", "style")


@dataclass(frozen=True)
class CandidateItem:
    id: str
    pair: str
    source: str
    hypothesis: str
    reference: str | None
    qe_risk: float
    qe_spans: tuple[tuple[int, int, str], ...] = ()

    def band(self, tau_publish: float, tau_block: float) -> str:
        return gate_decision(self.qe_risk, tau_publish, tau_block)


@dataclass(frozen=True)
class Annotation:
    item_id: str
    annotator: str
    needs_edit: int  # 0/1
    adequacy: int  # 1-5
    spans: tuple[tuple[int, int, str, str], ...] = ()  # (start, end, category, severity)
    notes: str = ""


def stratified_sample(
    items: Iterable[CandidateItem],
    per_band: dict[str, int],
    tau_publish: float = 0.15,
    tau_block: float = 0.75,
) -> list[CandidateItem]:
    """Deterministic band-stratified sample: sort by id, stride evenly."""
    by_band: dict[str, list[CandidateItem]] = {}
    for it in items:
        by_band.setdefault(it.band(tau_publish, tau_block), []).append(it)
    out: list[CandidateItem] = []
    for band, want in sorted(per_band.items()):
        pool = sorted(by_band.get(band, []), key=lambda i: i.id)
        if want <= 0 or not pool:
            continue
        if want >= len(pool):
            out.extend(pool)
            continue
        stride = len(pool) / want
        out.extend(pool[int(k * stride)] for k in range(want))
    return out


def write_tasks(items: Sequence[CandidateItem], path: str | Path) -> int:
    """Export annotation tasks as JSONL; returns count written."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_annotations(path: str | Path) -> Iterator[Annotation]:
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        d["spans"] = tuple(tuple(s) for s in d.get("spans", []))
        yield Annotation(**d)


def summarize_annotations(annotations: Sequence[Annotation], double_annotated_ids: set[str]) -> dict:
    """Adequacy rate + agreement on overlap items; the alpha/kappa gate lives here."""
    per_item: dict[str, list[Annotation]] = {}
    for ann in annotations:
        per_item.setdefault(ann.item_id, []).append(ann)

    rated = [anns for anns in per_item.values() if anns]
    adequate = sum(1 for anns in rated if max(a.adequacy for a in anns) >= 4)
    n = len(rated)
    lo, hi = wilson_interval(adequate, n) if n else (0.0, 0.0)

    pairs = []
    for anns in per_item.values():
        if len({a.annotator for a in anns}) >= 2 and anns[0].item_id in double_annotated_ids:
            pairs.append((anns[0].needs_edit, anns[1].needs_edit))
    kappa = cohens_kappa([p[0] for p in pairs], [p[1] for p in pairs]) if pairs else None
    overlap_units = []
    for anns in per_item.values():
        if len({a.annotator for a in anns}) >= 2:
            overlap_units.append([a.needs_edit for a in anns])
    alpha = krippendorff_alpha_nominal(overlap_units) if overlap_units else None

    return {
        "n_items": n,
        "adequacy_ge4_rate": adequate / n if n else 0.0,
        "adequacy_wilson95": (lo, hi),
        "needs_edit_kappa": kappa,
        "needs_edit_alpha": alpha,
        "agreement_gate_passed": bool(kappa is not None and kappa >= 0.60),
    }
