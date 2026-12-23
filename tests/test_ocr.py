"""Tests for Tesseract TSV parsing, scaling, empty pages, and invalid entries."""

from __future__ import annotations

from invoice_lab.ocr.tesseract_engine import parse_tesseract_tsv

HEADER = "level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"


def test_parse_tsv_basic_and_scale() -> None:
    tsv = (
        HEADER
        + "1\t1\t0\t0\t0\t0\t0\t0\t1500\t2000\t-1\t\n"
        + "5\t1\t1\t1\t1\t1\t150\t300\t90\t30\t92.5\tInvoice\n"
        + "5\t1\t1\t1\t1\t2\t255\t300\t120\t30\t88.0\tINV-007\n"
        + "5\t1\t1\t1\t1\t3\t400\t300\t0\t30\t50.0\tbadzero\n"
        + "5\t1\t1\t1\t1\t4\t410\t300\t50\t30\t-1\t\n"
    )
    words = parse_tesseract_tsv(
        tsv,
        document_id="synth_doc",
        page=1,
        page_width=1000,
        page_height=1333,
        scale_x=1.5,
        scale_y=1.5,
        engine_label="tesseract_upscale_150",
    )
    assert len(words) == 2
    assert words[0].text == "Invoice"
    assert round(words[0].x1, 1) == 100.0
    assert round(words[0].x2, 1) == 160.0
    assert words[1].text == "INV-007"
    assert words[1].confidence == 88.0
    assert words[0].token_id != words[1].token_id


def test_parse_tsv_empty_page() -> None:
    assert parse_tesseract_tsv("", "synth", 1, 1000, 1000) == []
    assert parse_tesseract_tsv(HEADER, "synth", 1, 1000, 1000) == []
