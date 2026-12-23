"""Build immutable grounded proposal JSONL preserving EVERY candidate occurrence."""

from __future__ import annotations

from typing import Any

from invoice_lab.extraction.field_resolver import ResolvedField


def resolved_to_proposals(
    resolved_fields: list[ResolvedField],
    confidence_type: str = "heuristic",
) -> list[dict[str, Any]]:
    proposals: list[dict[str, Any]] = []
    for rf in resolved_fields:
        selected_id = rf.selected.candidate_id if rf.selected is not None else None
        for rank, c in enumerate(rf.all_candidates, start=1):
            proposals.append(
                {
                    "proposal_id": f"prop_{c.candidate_id}",
                    "document_id": c.document_id,
                    "page": c.page,
                    "field": c.field,
                    "raw_value": c.raw_value,
                    "normalized_value": c.normalized_value,
                    "bbox": [round(float(x), 2) for x in c.bbox],
                    "coordinate_system": "page_image_pixels",
                    "page_width": int(c.page_width),
                    "page_height": int(c.page_height),
                    "source_token_ids": list(c.source_token_ids),
                    "evidence_text": c.evidence_text,
                    "candidate_score": round(float(c.score), 5),
                    "confidence_type": confidence_type,
                    "model_or_rule_version": c.rule_or_model_version,
                    "selected_for_document": c.candidate_id == selected_id,
                    "proposal_rank": rank,
                    "review_status": rf.status if c.candidate_id == selected_id else c.status,
                }
            )
    return proposals
