"""Validate all committed JSON Schemas and synthetic contract examples."""

from __future__ import annotations

import json

import jsonschema

from invoice_lab.config import SCHEMAS_DIR
from invoice_lab.label_studio.export import compute_review_changes


def test_all_json_schemas_are_valid_draft202012() -> None:
    schema_files = sorted(SCHEMAS_DIR.glob("*.schema.json"))
    assert len(schema_files) >= 9
    for sp in schema_files:
        schema = json.loads(sp.read_text(encoding="utf-8"))
        jsonschema.Draft202012Validator.check_schema(schema)


def test_extraction_and_review_change_schemas() -> None:
    ext_schema = json.loads((SCHEMAS_DIR / "extraction.schema.json").read_text(encoding="utf-8"))
    chg_schema = json.loads((SCHEMAS_DIR / "review_change.schema.json").read_text(encoding="utf-8"))
    sample_ext = {
        "id": "synth_001",
        "filename": "synth_001.pdf",
        "fileurl": "https://example.org/synth_001.pdf",
        "fields": {
            "invoice_number": "INV-1",
            "purchase_order_number": None,
            "invoice_date": "2026-01-15",
            "due_date": None,
            "amount_due": "100.00",
            "total_amount": "100.00",
            "total_tax": "10.00",
        },
    }
    jsonschema.validate(sample_ext, ext_schema)

    orig = {
        "prop_1": {
            "proposal_id": "prop_1", "document_id": "synth_001", "page": 1,
            "field": "invoice_number", "raw_value": "INV-I", "normalized_value": "INV-I",
            "bbox": [100, 100, 200, 130], "selected_for_document": True,
        },
        "prop_2": {
            "proposal_id": "prop_2", "document_id": "synth_001", "page": 1,
            "field": "total_tax", "raw_value": "99.00", "normalized_value": "99.00",
            "bbox": [500, 500, 600, 530], "selected_for_document": True,
        },
    }
    reviewed = [
        {
            "id": 1,
            "data": {"document_id": "synth_001", "page": 1, "page_width": 1000, "page_height": 1000},
            "annotations": [
                {
                    "id": 10,
                    "updated_at": "2026-12-23T06:00:00Z",
                    "result": [
                        {"id": "prop_1", "from_name": "label", "value": {"x": 10, "y": 10, "width": 10, "height": 3, "rectanglelabels": ["invoice_number"]}},
                        {"id": "prop_1", "from_name": "transcription", "value": {"text": ["INV-1"]}},
                        {"id": "new_due", "from_name": "label", "value": {"x": 20, "y": 20, "width": 10, "height": 3, "rectanglelabels": ["due_date"]}},
                        {"id": "new_due", "from_name": "transcription", "value": {"text": ["2026-02-15"]}},
                    ],
                }
            ],
        }
    ]
    changes = compute_review_changes(reviewed, orig, reviewer="tester")
    actions = {c["action"] for c in changes}
    assert actions == {"corrected_value", "added_missing_field", "rejected"}
    for c in changes:
        jsonschema.validate(c, chg_schema)
