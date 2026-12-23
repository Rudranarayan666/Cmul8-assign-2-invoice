"""Multi-page aggregation, abstention/conflict tagging, and document-level extraction resolution."""

from __future__ import annotations

import collections
from dataclasses import dataclass
from typing import Any

from invoice_lab.config import CANONICAL_FIELDS, pdf_source_url
from invoice_lab.extraction.candidates import FieldCandidate

DEFAULT_ABSTAIN_THRESHOLDS: dict[str, float] = {
    "invoice_number": 0.48,
    "purchase_order_number": 0.52,
    "invoice_date": 0.48,
    "due_date": 0.56,
    "amount_due": 0.50,
    "total_amount": 0.46,
    "total_tax": 0.54,
}


@dataclass
class ResolvedField:
    field: str
    selected: FieldCandidate | None
    status: str  # accepted_auto | low_confidence | conflicting_candidate | no_candidate
    margin_top2: float | None
    all_candidates: list[FieldCandidate]


def resolve_document_fields(
    document_id: str,
    page_candidates: list[FieldCandidate],
    abstain_thresholds: dict[str, float] | None = None,
    conflict_margin: float = 0.04,
    auto_accept_threshold: float = 0.72,
    strict_abstain: bool = False,
) -> tuple[dict[str, Any], list[ResolvedField]]:
    """Aggregate candidates across ALL pages into one extraction record + per-field resolution."""
    thresholds = abstain_thresholds or DEFAULT_ABSTAIN_THRESHOLDS
    by_field: dict[str, list[FieldCandidate]] = collections.defaultdict(list)
    for c in page_candidates:
        by_field[c.field].append(c)

    resolved_list: list[ResolvedField] = []
    fields_out: dict[str, str | None] = {}

    for field in CANONICAL_FIELDS:
        cands = by_field.get(field, [])
        if not cands:
            fields_out[field] = None
            resolved_list.append(
                ResolvedField(
                    field=field,
                    selected=None,
                    status="no_candidate",
                    margin_top2=None,
                    all_candidates=[],
                )
            )
            continue

        # Sort by score descending; tie-break by earlier page only when tied closely, else prefer anchored & OCR conf.
        cands_sorted = sorted(
            cands,
            key=lambda c: (
                -c.score,
                -c.features.get("has_anchor", 0.0),
                -c.features.get("ocr_conf", 0.0),
                c.page,
                c.bbox[1],
                c.bbox[0],
            ),
        )
        top = cands_sorted[0]
        # Find best distinct normalized value for conflict margin check.
        distinct_second = next(
            (c for c in cands_sorted[1:] if c.normalized_value != top.normalized_value),
            None,
        )
        margin = (top.score - distinct_second.score) if distinct_second is not None else None
        thr = thresholds.get(field, 0.45)

        if strict_abstain and top.score < thr:
            selected = None
            status = "low_confidence"
        elif distinct_second is not None and margin is not None and margin < conflict_margin and top.score < auto_accept_threshold:
            selected = top
            status = "conflicting_candidate"
        elif top.score >= auto_accept_threshold:
            selected = top
            status = "accepted_auto"
        else:
            selected = top
            status = "low_confidence"

        # Output normalized string when available (or raw_value fallback if validator produced it).
        fields_out[field] = selected.normalized_value if (selected and selected.normalized_value is not None) else None
        resolved_list.append(
            ResolvedField(
                field=field,
                selected=selected,
                status=status,
                margin_top2=round(margin, 5) if margin is not None else None,
                all_candidates=cands_sorted,
            )
        )

    extraction_record = {
        "id": document_id,
        "filename": f"{document_id}.pdf",
        "fileurl": pdf_source_url(document_id),
        "fields": fields_out,
    }
    return extraction_record, resolved_list


def build_failed_extraction_record(document_id: str) -> dict[str, Any]:
    return {
        "id": document_id,
        "filename": f"{document_id}.pdf",
        "fileurl": pdf_source_url(document_id),
        "fields": {f: None for f in CANONICAL_FIELDS},
    }
