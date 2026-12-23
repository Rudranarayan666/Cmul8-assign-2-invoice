"""Tests for lossless INV-CDIP annotation parsing (synthetic fixtures + schema rules)."""

from __future__ import annotations

import json
import pathlib

from invoice_lab.data.annotation_parser import parse_annotation_file, parse_image_dims


def test_parse_image_dims_string() -> None:
    assert parse_image_dims("[2100, 1600, 1]") == (2100, 1600, 1)
    assert parse_image_dims([2245, 1692, 1]) == (2245, 1692, 1)


def test_preserves_duplicate_labels_and_null_key(tmp_path: pathlib.Path) -> None:
    # Synthetic fixture testing parser contract (NOT real dataset output).
    synth = {
        "image_dims": "[1000, 800, 1]",
        "Fields": [
            {
                "value": {"label": "Invoice_date", "tag": "01/15/1995", "bbox": {"xmin": 100, "ymin": 50, "xmax": 220, "ymax": 80}},
                "key": {"tag": "Date", "bbox": {"xmin": 40, "ymin": 50, "xmax": 90, "ymax": 80}},
            },
            {
                "value": {"label": "Invoice_date", "tag": "01/16/1995", "bbox": {"xmin": 100, "ymin": 100, "xmax": 220, "ymax": 130}},
                "key": {"tag": None},
            },
            {
                "value": {"label": "total_tax_amount", "tag": "5.00", "bbox": {"xmin": 500, "ymin": 800, "xmax": 560, "ymax": 830}},
                "key": {"tag": "Tax", "bbox": {"xmin": 440, "ymin": 800, "xmax": 490, "ymax": 830}},
            },
            {
                "value": {"label": "Purchase_order", "tag": "00421", "bbox": {"xmin": 200, "ymin": 150, "xmax": 280, "ymax": 180}},
                "key": {"tag": "PO", "bbox": {"xmin": 150, "ymin": 150, "xmax": 190, "ymax": 180}},
            },
        ],
    }
    p = tmp_path / "synth001.json"
    p.write_text(json.dumps(synth), encoding="utf-8")

    parsed = parse_annotation_file(p)
    assert parsed.image_height == 1000
    assert parsed.image_width == 800
    by_f = parsed.by_field()
    assert len(by_f["invoice_date"]) == 2
    assert by_f["invoice_date"][1].key_text is None
    assert by_f["invoice_date"][1].key_bbox is None
    assert by_f["total_tax"][0].raw_label == "total_tax_amount"
    assert by_f["purchase_order_number"][0].value_text == "00421"
