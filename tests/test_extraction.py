"""Tests for field normalization, validation, repeated amounts, and multi-page aggregation."""

from __future__ import annotations

from invoice_lab.config import CANONICAL_FIELDS
from invoice_lab.extraction.candidates import extract_candidates_spatial
from invoice_lab.extraction.field_resolver import resolve_document_fields
from invoice_lab.extraction.normalization import (
    normalize_amount,
    normalize_date,
    normalize_identifier,
)
from invoice_lab.layout.grouping import build_page_layout
from invoice_lab.ocr.tesseract_engine import OCRWord


def _mk_word(tid: str, page: int, txt: str, x1: float, y1: float, x2: float, y2: float) -> OCRWord:
    return OCRWord(
        token_id=tid,
        document_id="synth_inv",
        page=page,
        text=txt,
        x1=x1,
        y1=y1,
        x2=x2,
        y2=y2,
        page_width=1700,
        page_height=2200,
        confidence=93.0,
        block_num=1,
        par_num=1,
        line_num=1,
        word_num=1,
        reading_order=1,
        engine="synthetic",
    )


def test_leading_zeros_preserved() -> None:
    res = normalize_identifier("000482-A")
    assert res.is_valid
    assert res.normalized == "000482-A"


def test_date_ambiguity_not_guessed() -> None:
    unambig = normalize_date("03/24/1995")
    assert unambig.normalized == "1995-03-24" and not unambig.ambiguous
    iso_m = normalize_date("Jan 5, 1998")
    assert iso_m.normalized == "1998-01-05" and not iso_m.ambiguous
    ambig = normalize_date("03/04/1995")
    assert ambig.ambiguous is True
    assert ambig.normalized == "03/04/1995"


def test_decimal_amount_normalization() -> None:
    assert normalize_amount("$1,234.56").normalized == "1234.56"
    assert normalize_amount("$1,234.56").currency == "USD"
    assert normalize_amount("(45.10)").normalized == "-45.10"
    assert normalize_amount("1.234,56").normalized == "1234.56"
    assert normalize_amount("15.50").currency is None  # never infer currency


def test_repeated_amounts_and_multipage_extraction() -> None:
    # Synthetic two-page invoice: header on p1, totals footer on p2.
    p1_words = [
        _mk_word("w1", 1, "Invoice", 100, 100, 220, 130),
        _mk_word("w2", 1, "No:", 230, 100, 280, 130),
        _mk_word("w3", 1, "00123", 300, 100, 400, 130),
        _mk_word("w4", 1, "Invoice", 100, 160, 220, 190),
        _mk_word("w5", 1, "Date:", 230, 160, 300, 190),
        _mk_word("w6", 1, "05/21/1997", 320, 160, 470, 190),
    ]
    p2_words = [
        _mk_word("w7", 2, "Subtotal", 900, 1600, 1050, 1630),
        _mk_word("w8", 2, "$100.00", 1300, 1600, 1450, 1630),
        _mk_word("w9", 2, "Sales", 900, 1660, 990, 1690),
        _mk_word("w10", 2, "Tax", 1000, 1660, 1060, 1690),
        _mk_word("w11", 2, "$8.00", 1300, 1660, 1450, 1690),
        _mk_word("w12", 2, "Grand", 900, 1720, 1000, 1750),
        _mk_word("w13", 2, "Total", 1010, 1720, 1100, 1750),
        _mk_word("w14", 2, "$108.00", 1300, 1720, 1450, 1750),
        _mk_word("w15", 2, "Amount", 900, 1780, 1020, 1810),
        _mk_word("w16", 2, "Due", 1030, 1780, 1100, 1810),
        _mk_word("w17", 2, "$108.00", 1300, 1780, 1450, 1810),
    ]
    l1 = build_page_layout("synth_inv", 1, 1700, 2200, p1_words)
    l2 = build_page_layout("synth_inv", 2, 1700, 2200, p2_words)
    cands = extract_candidates_spatial(l1, True) + extract_candidates_spatial(l2, True)
    rec, resolved = resolve_document_fields("synth_inv", cands)

    assert set(rec["fields"].keys()) == set(CANONICAL_FIELDS)
    assert rec["fields"]["invoice_number"] == "00123"
    assert rec["fields"]["invoice_date"] == "1997-05-21"
    assert rec["fields"]["total_tax"] == "8.00"
    assert rec["fields"]["total_amount"] == "108.00"
    assert rec["fields"]["amount_due"] == "108.00"
    assert rec["fields"]["due_date"] is None
    tot_res = next(r for r in resolved if r.field == "total_amount")
    assert tot_res.selected is not None and tot_res.selected.page == 2
