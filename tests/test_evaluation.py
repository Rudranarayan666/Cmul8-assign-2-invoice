"""Tests for bipartite matching, IoU >= 0.50 joint scoring, and absent vs unknown handling."""

from __future__ import annotations

import json
import pathlib

from invoice_lab.data.split_guard import SplitRecord
from invoice_lab.evaluation.scorer import score_predictions


def test_bipartite_and_joint_scoring_value_right_box_wrong(tmp_path: pathlib.Path, monkeypatch) -> None:
    anno_dir = tmp_path / "annos"
    anno_dir.mkdir()
    # Synthetic GT: invoice_number + two duplicate Invoice_date boxes (tests one-to-one matching).
    anno = {
        "image_dims": "[1000, 1000, 1]",
        "Fields": [
            {
                "value": {"label": "Invoice_number", "tag": "INV-9", "bbox": {"xmin": 100, "ymin": 100, "xmax": 200, "ymax": 150}},
                "key": {"tag": "Inv No", "bbox": {"xmin": 10, "ymin": 100, "xmax": 90, "ymax": 150}},
            },
            {
                "value": {"label": "Invoice_date", "tag": "05/21/1997", "bbox": {"xmin": 100, "ymin": 200, "xmax": 250, "ymax": 240}},
                "key": {"tag": "Date", "bbox": {"xmin": 10, "ymin": 200, "xmax": 90, "ymax": 240}},
            },
            {
                "value": {"label": "Invoice_date", "tag": "05/21/1997", "bbox": {"xmin": 100, "ymin": 300, "xmax": 250, "ymax": 340}},
                "key": {"tag": "Date", "bbox": {"xmin": 10, "ymin": 300, "xmax": 90, "ymax": 340}},
            },
        ],
    }
    (anno_dir / "s1.json").write_text(json.dumps(anno), encoding="utf-8")

    ext_p = tmp_path / "ext.jsonl"
    ext_p.write_text(
        json.dumps({
            "id": "s1", "filename": "s1.pdf", "fileurl": "https://example.org/s1.pdf",
            "fields": {
                "invoice_number": "INV-9",
                "purchase_order_number": None,
                "invoice_date": "1997-05-21",
                "due_date": None,
                "amount_due": None,
                "total_amount": "50.00",  # unannotated in GT
                "total_tax": None,
            },
        }) + "\n",
        encoding="utf-8",
    )
    prop_p = tmp_path / "props.jsonl"
    props = [
        # Correct value, WRONG box -> value TP=1, joint TP=0!
        {"proposal_id": "p1", "document_id": "s1", "page": 1, "field": "invoice_number", "raw_value": "INV-9", "normalized_value": "INV-9", "bbox": [600, 600, 700, 650], "coordinate_system": "page_image_pixels", "page_width": 1000, "page_height": 1000, "source_token_ids": [], "evidence_text": "", "candidate_score": 0.9, "confidence_type": "heuristic", "model_or_rule_version": "v1", "selected_for_document": True, "proposal_rank": 1},
        # Matches only ONE of the two GT date occurrences -> TP=1, FN=1!
        {"proposal_id": "p2", "document_id": "s1", "page": 1, "field": "invoice_date", "raw_value": "05/21/1997", "normalized_value": "1997-05-21", "bbox": [100, 200, 250, 240], "coordinate_system": "page_image_pixels", "page_width": 1000, "page_height": 1000, "source_token_ids": [], "evidence_text": "", "candidate_score": 0.9, "confidence_type": "heuristic", "model_or_rule_version": "v1", "selected_for_document": True, "proposal_rank": 1},
    ]
    prop_p.write_text("\n".join(json.dumps(x) for x in props) + "\n", encoding="utf-8")

    sr = SplitRecord("s1", "dev", "grp_001", "sha", "s1.pdf", "https://example.org/s1.pdf", 1, "v", "l", "s", 1, "r")
    monkeypatch.setattr("invoice_lab.evaluation.scorer.assert_ids_in_split", lambda *a, **k: None)
    monkeypatch.setattr("invoice_lab.data.split_guard.assert_ids_in_split", lambda *a, **k: None)

    rep, _dis = score_predictions("dev", "synth", ext_p, prop_p, anno_dir, [sr])
    # invoice_number: value correct, box wrong!
    assert rep["value_metrics"]["per_field"]["invoice_number"]["tp"] == 1
    assert rep["joint_metrics"]["per_field"]["invoice_number"]["tp"] == 0
    assert rep["joint_metrics"]["per_field"]["invoice_number"]["fp"] == 1
    assert rep["joint_metrics"]["per_field"]["invoice_number"]["fn"] == 1
    # invoice_date: matched AT MOST 1 of 2 duplicate GT occurrences!
    assert rep["value_metrics"]["per_field"]["invoice_date"]["tp"] == 1
    assert rep["value_metrics"]["per_field"]["invoice_date"]["fn"] == 1
    # total_amount: tracked separately as unannotated, NOT conflated with annotated FP!
    assert rep["value_metrics"]["per_field"]["total_amount"]["predictions_on_unannotated"] == 1
    assert rep["value_metrics_closed_world_strict"]["per_field"]["total_amount"]["fp"] == 1
