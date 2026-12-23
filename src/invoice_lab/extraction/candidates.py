"""Field-specific candidate generation with geometry, layout grouping, and explainable scoring.

Supports controlled ablation modes matching assignment experiments:
- `baseline_regex` (E1): Flat keyword + regex scan on raw OCR lines (frozen baseline).
- `spatial_lines` (E2): E1 + line grouping & geometric right/below key-value proximity.
- `spatial_rows` (E3): E2 + visual row/column grouping, table/footer zone priors, negative-label guards,
  and repeated-amount disambiguation.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from dataclasses import field as dc_field
from typing import Any

from rapidfuzz import fuzz

from invoice_lab.config import CANONICAL_FIELDS
from invoice_lab.extraction.normalization import clean_ws_unicode
from invoice_lab.extraction.validation import validate_candidate_value
from invoice_lab.layout.geometry import page_region, union_bboxes
from invoice_lab.layout.grouping import PageLayout, TextLine
from invoice_lab.ocr.tesseract_engine import OCRWord

RULES_VERSION_BASELINE = "baseline_e1_keyword_regex_v1"
RULES_VERSION_SPATIAL_LINES = "spatial_e2_lines_v1"
RULES_VERSION_SPATIAL_ROWS = "spatial_e3_rows_cols_v1"
RULES_VERSION_SPATIAL_ROWS_V2 = "spatial_e3b_rows_cols_v2"
RULES_VERSION_SPATIAL_ROWS_V3 = "spatial_e3c_rows_cols_pobox_v3"

FIELD_KEYWORDS: dict[str, tuple[tuple[str, float], ...]] = {
    "invoice_number": (
        ("invoice number", 1.0),
        ("invoice no.", 1.0),
        ("invoice no", 1.0),
        ("invoice #", 1.0),
        ("inv number", 0.95),
        ("inv no.", 0.95),
        ("inv no", 0.95),
        ("inv #", 0.95),
        ("inv.", 0.85),
        ("invoice id", 0.92),
        ("bill no", 0.80),
        ("bill number", 0.80),
        ("document no", 0.72),
        ("doc no", 0.70),
        ("invoice", 0.60),
        ("number", 0.50),
    ),
    "purchase_order_number": (
        ("purchase order number", 1.0),
        ("purchase order no", 1.0),
        ("purchase order #", 1.0),
        ("purchase order", 0.96),
        ("customer order no", 0.94),
        ("your order number", 0.94),
        ("your order no", 0.92),
        ("agency p.o.", 0.96),
        ("customer p.o.", 0.96),
        ("p.o. number", 1.0),
        ("p.o. no", 1.0),
        ("p.o. #", 1.0),
        ("p.o.#", 0.98),
        ("po number", 1.0),
        ("po no", 0.98),
        ("po #", 0.98),
        ("po#", 0.98),
        ("order number", 0.86),
        ("order no", 0.84),
        ("customer po", 0.95),
        ("your order", 0.80),
        ("p.o.", 0.78),
        ("po", 0.62),
    ),
    "invoice_date": (
        ("invoice date", 1.0),
        ("date of invoice", 1.0),
        ("date of inv", 0.96),
        ("inv date", 0.95),
        ("inv. date", 0.95),
        ("bill date", 0.85),
        ("billing date", 0.82),
        ("date issued", 0.88),
        ("issue date", 0.88),
        ("issued", 0.68),
        ("date", 0.62),
    ),
    "due_date": (
        ("payment due date", 1.0),
        ("due date", 1.0),
        ("payment due", 0.94),
        ("pay by", 0.88),
        ("due on", 0.88),
        ("date due", 0.96),
        ("net due", 0.85),
        ("payable by", 0.85),
    ),
    "amount_due": (
        ("total amount due upon receipt", 1.0),
        ("total amount due", 1.0),
        ("amount due", 1.0),
        ("balance due", 0.98),
        ("total due", 0.96),
        ("net payable", 0.92),
        ("amount payable", 0.92),
        ("please pay", 0.88),
        ("pay this amount", 0.96),
        ("remit this amount", 0.92),
        ("amt due", 0.94),
        ("balance", 0.62),
    ),
    "total_amount": (
        ("grand total", 1.0),
        ("invoice total", 1.0),
        ("total invoice", 0.96),
        ("invoice amount", 0.96),
        ("total amount", 0.98),
        ("pay this amount", 0.92),
        ("total charges", 0.90),
        ("total usd", 0.92),
        ("total", 0.72),
    ),
    "total_tax": (
        ("total tax amount", 1.0),
        ("total taxes", 0.98),
        ("total tax", 1.0),
        ("tax total", 0.96),
        ("sales tax", 0.96),
        ("tax amount", 0.96),
        ("state tax", 0.88),
        ("local tax", 0.85),
        ("taxes", 0.88),
        ("vat", 0.88),
        ("gst", 0.88),
        ("hst", 0.85),
        ("tax", 0.70),
    ),
}

# Conflicting neighboring keywords that strongly indicate a DIFFERENT field.
NEGATIVE_KEYWORDS: dict[str, tuple[str, ...]] = {
    "invoice_number": ("order", "p.o", "po ", "date", "phone", "fax", "account", "page", "zip", "tax id", "fed id", "vendor", "discard"),
    "purchase_order_number": ("invoice", "inv ", "date", "phone", "fax", "account", "page", "check", "p.o. box", "po box", "box "),
    "invoice_date": ("due", "ship", "order date", "received", "printed", "period", "thru", "through", "paid"),
    "due_date": ("invoice date", "inv date", "ship", "order date", "period"),
    "amount_due": ("subtotal", "sub-total", "sub total", "tax", "vat", "gst", "discount", "freight", "shipping", "paid", "credit", "previous", "gross", "weight", "kg"),
    "total_amount": ("subtotal", "sub-total", "sub total", "tax", "vat", "gst", "discount", "freight", "shipping", "quantity", "qty", "unit price", "rate", "gross", "weight", "kg", "lbs", "total for "),
    "total_tax": ("subtotal", "sub-total", "sub total", "grand total", "invoice total", "balance due", "amount due", "tax id", "tax exempt", "taxable", "rate", "%"),
}

_DATE_SPAN_RE = re.compile(
    r"(?:\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b"
    r"|\b\d{1,2}\s*[-/.]\s*\d{1,2}\s*[-/.]\s*(?:\d{4}|\d{2})\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s*\d{1,2}(?:st|nd|rd|th)?[,\s]+(?:\d{4}|\d{2})\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?\s*\d{1,2}\s*[-/.]\s*(?:\d{4}|\d{2})\b"
    r"|\b\d{1,2}(?:st|nd|rd|th)?[\s\-/]+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)[a-z]*\.?[\s\-/,]+(?:\d{4}|\d{2})\b)",
    re.IGNORECASE,
)

# Capture full digits before decimal (fixes truncation bug like '41769 .00' -> '417') and leading-dot '.00'.
_AMOUNT_SPAN_RE = re.compile(
    r"(?<![\d.])"
    r"(?:\(?-?[\$€£]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)\s?\.\d{2}\)?"
    r"|\(?-?[\$€£]\s*(?:\d{1,3}(?:,\d{3})+|\d+)\)?"
    r"|\(?-?[\$€£]?\s*\.\d{2}\)?"
    r"|\(?-?\d{1,3}(?:\.\d{3})+,\d{2}\)?)"
    r"(?!\d)",
)

_ID_SPAN_RE = re.compile(r"\b[A-Z0-9][A-Z0-9\-/_#]{1,28}\b", re.IGNORECASE)
_ID_SPACED_HYPHEN_RE = re.compile(r"\b([A-Z]{1,5})\s+-\s+(\d{1,12})\b", re.IGNORECASE)


@dataclass
class FieldCandidate:
    candidate_id: str
    document_id: str
    page: int
    field: str
    raw_value: str
    normalized_value: str | None
    bbox: list[float]
    page_width: int
    page_height: int
    source_token_ids: list[str]
    evidence_text: str
    matched_key_text: str | None
    matched_key_bbox: list[float] | None
    features: dict[str, float]
    score: float
    score_type: str = "heuristic"
    status: str = "low_confidence"
    rule_or_model_version: str = RULES_VERSION_SPATIAL_ROWS
    extra_meta: dict[str, Any] = dc_field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "document_id": self.document_id,
            "page": self.page,
            "field": self.field,
            "raw_value": self.raw_value,
            "normalized_value": self.normalized_value,
            "bbox": [round(x, 2) for x in self.bbox],
            "coordinate_system": "page_image_pixels",
            "page_width": self.page_width,
            "page_height": self.page_height,
            "source_token_ids": self.source_token_ids,
            "evidence_text": self.evidence_text,
            "matched_key_text": self.matched_key_text,
            "matched_key_bbox": [round(x, 2) for x in self.matched_key_bbox] if self.matched_key_bbox else None,
            "features": {k: round(float(v), 5) for k, v in self.features.items()},
            "score": round(float(self.score), 5),
            "score_type": self.score_type,
            "status": self.status,
            "rule_or_model_version": self.rule_or_model_version,
        }


def _match_key_phrases(line: TextLine, field: str) -> list[tuple[str, float, list[float], int, int]]:
    """Find keyword spans inside a TextLine; returns (matched_text, kw_conf, bbox, start_idx, end_idx)."""
    toks = line.words
    low_toks = [re.sub(r"[^a-z0-9#./\-]", "", w.text.lower()) for w in toks]
    matches: list[tuple[str, float, list[float], int, int]] = []
    used_spans: set[tuple[int, int]] = set()

    for kw, weight in FIELD_KEYWORDS[field]:
        kw_parts = kw.split()
        klen = len(kw_parts)
        for i in range(0, len(toks) - klen + 1):
            span = (i, i + klen)
            if any(s <= i < e or s < i + klen <= e for s, e in used_spans):
                continue
            cand_str = " ".join(low_toks[i : i + klen]).strip()
            if not cand_str:
                continue
            # Exact token match or strong fuzzy match (OCR error resilience on multi-char keywords).
            exact = cand_str == kw
            if exact:
                sim = 1.0
            elif len(kw) >= 5 and abs(len(cand_str) - len(kw)) <= 2:
                ratio = fuzz.ratio(cand_str, kw) / 100.0
                if ratio < 0.84:
                    continue
                sim = ratio
            else:
                continue
            # Guard "total" from matching inside "subtotal" or "sub-total".
            if field == "total_amount" and kw == "total":
                prev_tok = low_toks[i - 1] if i > 0 else ""
                if "sub" in cand_str or prev_tok in ("sub", "sub-", "line", "item"):
                    continue
            # Guard "date" from matching "due date" when target is invoice_date.
            if field == "invoice_date" and kw == "date":
                prev_tok = low_toks[i - 1] if i > 0 else ""
                if prev_tok in ("due", "ship", "order", "pay", "received", "print", "birth"):
                    continue
            # Guard "po" / "p.o." from matching mailing addresses ("PO Box", "P.O. Box", "P. O. Box").
            if field == "purchase_order_number" and kw in ("po", "p.o.", "p.o.#", "po#", "po no"):
                next_tok = low_toks[i + klen] if i + klen < len(toks) else ""
                if next_tok in ("box", "box.", "box,", "b0x", "bx", "drawer"):
                    continue
                if kw == "po" and toks[i].text.upper() not in ("PO", "P.O.", "P.O", "PO:", "PO#"):
                    continue
            # Guard "tax" from "tax id" / "federal tax id".
            if field == "total_tax" and kw == "tax":
                next_tok = low_toks[i + klen] if i + klen < len(toks) else ""
                if next_tok in ("id", "no", "number", "exempt", "reg", "rate", "#"):
                    continue
            # Guard generic "number" keyword so it only matches in header/top half and not after "phone"/"order"/"po".
            if field == "invoice_number" and kw == "number":
                prev_tok = low_toks[i - 1] if i > 0 else ""
                if prev_tok in ("order", "p.o.", "po", "account", "acct", "phone", "tel", "fax", "page", "reference", "ref", "id", "tax", "vendor", "customer", "routing", "check", "contract", "job", "policy", "license"):
                    continue
                if toks[i].y1 > 0.45 * toks[i].page_height:
                    continue
            kb = union_bboxes([[w.x1, w.y1, w.x2, w.y2] for w in toks[i : i + klen]])
            ktxt = " ".join(w.text for w in toks[i : i + klen])
            matches.append((ktxt, weight * sim, kb, i, i + klen))
            used_spans.add(span)
    return matches


def _extract_value_spans_from_words(
    words: list[OCRWord],
    field: str,
) -> list[tuple[str, list[OCRWord]]]:
    """Extract contiguous multi-word or single-word typed candidate spans from a word list."""
    if not words:
        return []
    spans: list[tuple[str, list[OCRWord]]] = []
    # Build joined text with character offsets mapping back to OCRWord indices.
    joined_parts: list[str] = []
    char_ranges: list[tuple[int, int, int]] = []
    pos = 0
    for idx, w in enumerate(words):
        t = w.text
        joined_parts.append(t)
        char_ranges.append((pos, pos + len(t), idx))
        pos += len(t) + 1
    joined = " ".join(joined_parts)

    if field in ("invoice_date", "due_date"):
        pat = _DATE_SPAN_RE
    elif field in ("amount_due", "total_amount", "total_tax"):
        pat = _AMOUNT_SPAN_RE
    else:
        pat = _ID_SPAN_RE

    seen_tok_sets: set[tuple[str, ...]] = set()
    # Spaced-hyphen identifier spans like "CO - 06" -> "CO-06" (evaluated first so they win over "06").
    if field in ("invoice_number", "purchase_order_number"):
        for m in _ID_SPACED_HYPHEN_RE.finditer(joined):
            s, e = m.start(), m.end()
            matched_words = [words[widx] for (cs, ce, widx) in char_ranges if ce > s and cs < e]
            if not matched_words:
                continue
            tids = tuple(w.token_id for w in matched_words)
            if tids in seen_tok_sets:
                continue
            raw_txt = f"{m.group(1)}-{m.group(2)}"
            is_ok, _norm, _reason = validate_candidate_value(field, raw_txt)
            if is_ok:
                seen_tok_sets.add(tids)
                spans.append((raw_txt, matched_words))

    for m in pat.finditer(joined):
        s, e = m.start(), m.end()
        matched_words = [
            words[widx] for (cs, ce, widx) in char_ranges if ce > s and cs < e
        ]
        if not matched_words:
            continue
        tids = tuple(w.token_id for w in matched_words)
        if tids in seen_tok_sets:
            continue
        raw_txt = m.group(0).strip()
        # Normalize OCR space inside decimal ("41769 .00" -> "41769.00").
        if field in ("amount_due", "total_amount", "total_tax"):
            raw_txt = re.sub(r"\s+\.", ".", raw_txt)
        is_ok, _norm, _reason = validate_candidate_value(field, raw_txt)
        if is_ok:
            seen_tok_sets.add(tids)
            spans.append((raw_txt, matched_words))
    return spans


def _word_conf_mean(words: list[OCRWord]) -> float:
    vals = [w.confidence for w in words if w.confidence is not None]
    if not vals:
        return 0.5
    return sum(vals) / (100.0 * len(vals))


def _region_prior(field: str, bbox: list[float], pw: int, ph: int) -> float:
    reg = page_region(bbox, pw, ph)
    vert = reg.split("_")[0]
    horiz = reg.split("_")[1]
    if field in ("invoice_number", "purchase_order_number", "invoice_date"):
        p = 1.0 if vert == "header" else (0.55 if vert == "middle" else 0.25)
        if horiz == "right":
            p = min(1.0, p + 0.1)
        return p
    if field == "due_date":
        return 0.9 if vert in ("header", "middle") else 0.65
    if field in ("total_amount", "amount_due", "total_tax"):
        p = 1.0 if vert == "footer" else (0.75 if vert == "middle" else 0.35)
        if horiz == "right":
            p = min(1.0, p + 0.1)
        return p
    return 0.5


def _negative_context_penalty(field: str, context_text: str, matched_key: str) -> float:
    low = (matched_key + " " + context_text).lower()
    pen = 0.0
    for neg in NEGATIVE_KEYWORDS[field]:
        if neg in low:
            # Don't penalize "amount due" for seeing "due" in its own key; only distinct negs are listed.
            pen += 0.35
    return min(1.0, pen)


def extract_candidates_baseline_e1(
    layout: PageLayout,
) -> list[FieldCandidate]:
    """E1 Frozen OCR baseline: simple flat line keyword + regex (no cross-line/row/column reasoning)."""
    candidates: list[FieldCandidate] = []
    cid_counter = 0
    for field in CANONICAL_FIELDS:
        for ln in layout.lines:
            ltxt = ln.text
            low = ltxt.lower()
            matched_kw = None
            kw_w = 0.0
            for kw, w in FIELD_KEYWORDS[field]:
                if kw in low:
                    matched_kw = kw
                    kw_w = w
                    break
            if matched_kw is None:
                continue
            # Restrict search strictly to tokens after the first keyword substring on this SAME OCR line.
            idx = low.find(matched_kw)
            after_pos = idx + len(matched_kw)
            # Find words whose end lies after after_pos in joined string.
            pos = 0
            after_words: list[OCRWord] = []
            key_words: list[OCRWord] = []
            for w in ln.words:
                wend = pos + len(w.text)
                if wend <= after_pos and pos >= idx:
                    key_words.append(w)
                elif pos >= after_pos - 1:
                    after_words.append(w)
                pos = wend + 1
            if not after_words:
                continue
            spans = _extract_value_spans_from_words(after_words, field)
            if not spans:
                continue
            raw_val, val_words = spans[0]
            ok, norm_val, reason = validate_candidate_value(field, raw_val)
            if not ok:
                continue
            vb = union_bboxes([[w.x1, w.y1, w.x2, w.y2] for w in val_words])
            kb = union_bboxes([[w.x1, w.y1, w.x2, w.y2] for w in key_words]) if key_words else None
            ocr_c = _word_conf_mean(val_words)
            feats = {
                "keyword_weight": kw_w,
                "ocr_conf": ocr_c,
                "same_line": 1.0,
                "char_offset_rank": 1.0,
            }
            score = 0.65 * kw_w + 0.35 * ocr_c
            cid_counter += 1
            candidates.append(
                FieldCandidate(
                    candidate_id=f"{layout.document_id}_p{layout.page:03d}_b_{cid_counter:04d}",
                    document_id=layout.document_id,
                    page=layout.page,
                    field=field,
                    raw_value=raw_val,
                    normalized_value=norm_val,
                    bbox=vb,
                    page_width=layout.page_width,
                    page_height=layout.page_height,
                    source_token_ids=[w.token_id for w in val_words],
                    evidence_text=clean_ws_unicode(ltxt),
                    matched_key_text=matched_kw,
                    matched_key_bbox=kb,
                    features=feats,
                    score=score,
                    score_type="heuristic",
                    status="accepted_auto" if score >= 0.72 else "low_confidence",
                    rule_or_model_version=RULES_VERSION_BASELINE,
                    extra_meta={"validation_note": reason},
                )
            )
    return candidates


def extract_candidates_spatial(
    layout: PageLayout,
    use_rows_and_cols: bool = True,
) -> list[FieldCandidate]:
    """E2 (`use_rows_and_cols=False`) and E3 (`use_rows_and_cols=True`) spatial candidate generator."""
    version = RULES_VERSION_SPATIAL_ROWS_V3 if use_rows_and_cols else RULES_VERSION_SPATIAL_LINES
    pw, ph = layout.page_width, layout.page_height
    diag = math.hypot(pw, ph)
    row_by_id = {r.row_id: r for r in layout.rows}
    candidates: list[FieldCandidate] = []
    cid_counter = 0

    for field in CANONICAL_FIELDS:
        # 1. Key-anchored candidates (right-of-key, same-line, same-row across columns, below-key/same-column).
        seen_key_val: set[tuple[str, tuple[str, ...]]] = set()
        for ln in layout.lines:
            key_matches = _match_key_phrases(ln, field)
            for ktxt, kw_conf, kb, k_start, k_end in key_matches:
                kc_x, kc_y = 0.5 * (kb[0] + kb[2]), 0.5 * (kb[1] + kb[3])
                kh = max(10.0, kb[3] - kb[1])
                key_col_id = layout.word_to_col.get(ln.words[k_start].token_id, -1)
                key_row_id = layout.word_to_row.get(ln.words[k_start].token_id, -1)

                search_pools: list[tuple[str, list[OCRWord], str]] = []
                # Pool A: remainder of the same TextLine to the right of the key.
                if k_end < len(ln.words):
                    search_pools.append(("same_line", ln.words[k_end:], ln.text))

                # Pool B: same visual row across column gap (crucial for right-aligned invoice totals!).
                if use_rows_and_cols and key_row_id in row_by_id:
                    r_obj = row_by_id[key_row_id]
                    key_tids = {x.token_id for x in ln.words[k_start:k_end]}
                    right_row_words = [
                        w for w in r_obj.words
                        if w.x1 >= kb[2] - 4.0 and w.token_id not in key_tids
                    ]
                    if right_row_words:
                        search_pools.append(("same_row", right_row_words, r_obj.text))
                    # Pool B2: tight y-band slice across the whole page (catches multi-word dates/amounts
                    # split between adjacent TextLines like "DATE May" | "31, 1990").
                    band_words = sorted(
                        [
                            w for w in layout.words
                            if abs(0.5 * (w.y1 + w.y2) - kc_y) <= 0.75 * kh
                            and w.x1 >= kb[2] - 8.0
                            and w.token_id not in key_tids
                        ],
                        key=lambda w: w.x1,
                    )
                    if band_words:
                        search_pools.append(("same_row_band", band_words, " ".join(w.text for w in band_words[:12])))

                # Pool C: lines visually below the key within vertical window & horizontal proximity.
                for other_ln in layout.lines:
                    if other_ln.line_id == ln.line_id:
                        continue
                    dy = other_ln.bbox[1] - kb[3]
                    if dy < -0.25 * kh or dy > min(0.10 * ph, 4.5 * kh):
                        continue
                    # Must overlap horizontally or be slightly right/below.
                    h_gap = max(0.0, other_ln.bbox[0] - kb[2], kb[0] - other_ln.bbox[2])
                    if h_gap > 0.22 * pw:
                        continue
                    rel = "below_line"
                    if use_rows_and_cols and any(
                        layout.word_to_col.get(w.token_id, -2) == key_col_id for w in other_ln.words
                    ):
                        rel = "below_same_col"
                    search_pools.append((rel, other_ln.words, f"{ln.text} | {other_ln.text}"))

                for rel_kind, pool_words, evidence in search_pools:
                    spans = _extract_value_spans_from_words(pool_words, field)
                    for span_idx, (raw_val, val_words) in enumerate(spans[:5]):
                        tids = tuple(w.token_id for w in val_words)
                        dedup_key = (f"{k_start}:{k_end}:{ln.line_id}", tids)
                        if dedup_key in seen_key_val:
                            continue
                        ok, norm_val, val_note = validate_candidate_value(field, raw_val)
                        if not ok:
                            continue
                        seen_key_val.add(dedup_key)

                        vb = union_bboxes([[w.x1, w.y1, w.x2, w.y2] for w in val_words])
                        vc_x, vc_y = 0.5 * (vb[0] + vb[2]), 0.5 * (vb[1] + vb[3])
                        dx = vc_x - kc_x
                        dy = vc_y - kc_y
                        dist_norm = min(1.0, math.hypot(dx, dy) / max(diag, 1.0))
                        dir_right = 1.0 if vb[0] >= kb[2] - 6.0 and abs(dy) <= max(kh, 18.0) else 0.0
                        dir_below = 1.0 if vb[1] >= kb[3] - 6.0 and dx >= -0.06 * pw else 0.0
                        same_line = 1.0 if rel_kind == "same_line" else 0.0
                        same_row = 1.0 if rel_kind in ("same_line", "same_row", "same_row_band") else 0.0
                        same_col = 1.0 if rel_kind == "below_same_col" else 0.0
                        ocr_c = _word_conf_mean(val_words)
                        reg_p = _region_prior(field, vb, pw, ph)
                        neg_pen = _negative_context_penalty(field, evidence, ktxt) if use_rows_and_cols else 0.0
                        # Zero-amount detection (valid for total_tax, usually wrong for total_amount/amount_due).
                        is_zero = 0.0
                        if field in ("amount_due", "total_amount", "total_tax") and norm_val is not None:
                            try:
                                from decimal import Decimal
                                is_zero = 1.0 if Decimal(norm_val) == 0 else 0.0
                            except Exception:
                                is_zero = 0.0
                        zero_pen = 0.35 if (is_zero and field in ("amount_due", "total_amount")) else 0.0
                        # Penalty for intermediate competing tokens between key and value on same row.
                        gap_penalty = min(1.0, 0.12 * span_idx)
                        # Check footer zone for monetary fields.
                        v_row_id = layout.word_to_row.get(val_words[0].token_id, -1)
                        in_footer_zone = 1.0 if (use_rows_and_cols and v_row_id in row_by_id and row_by_id[v_row_id].zone == "totals_footer") else 0.0
                        # Check explicit currency sign for amounts.
                        has_currency = 1.0 if any(c in raw_val for c in "$€£") else 0.0
                        # Prefer ISO/explicit-month dates over ambiguous numeric dates slightly (tie-break only).
                        is_ambiguous_date = 1.0 if val_note == "ambiguous_day_month" else 0.0
                        # Proximity feature (higher is closer).
                        prox = max(0.0, 1.0 - 2.4 * dist_norm)
                        # Token count & bbox aspect sanity.
                        bw = max(1.0, vb[2] - vb[0])
                        bh = max(1.0, vb[3] - vb[1])

                        features = {
                            "kw_conf": kw_conf,
                            "geom_prox": prox,
                            "dist_norm": dist_norm,
                            "same_line": same_line,
                            "same_row": same_row,
                            "same_col": same_col,
                            "dir_right": dir_right,
                            "dir_below": dir_below,
                            "ocr_conf": ocr_c,
                            "region_prior": reg_p,
                            "in_footer_zone": in_footer_zone,
                            "has_currency": has_currency,
                            "is_zero_amount": is_zero,
                            "neg_context_penalty": neg_pen,
                            "gap_penalty": gap_penalty,
                            "is_ambiguous_date": is_ambiguous_date,
                            "bbox_rel_w": bw / pw,
                            "bbox_rel_h": bh / ph,
                            "rel_y": vc_y / ph,
                            "rel_x": vc_x / pw,
                            "has_anchor": 1.0,
                            "span_idx": float(span_idx),
                            "val_char_len": float(len(raw_val)),
                        }

                        if use_rows_and_cols:
                            score = (
                                0.34 * kw_conf
                                + 0.16 * prox
                                + 0.13 * same_line
                                + 0.08 * same_row
                                + 0.06 * same_col
                                + 0.05 * dir_right
                                + 0.03 * dir_below
                                + 0.10 * ocr_c
                                + 0.07 * reg_p
                                + (0.06 * in_footer_zone + 0.03 * has_currency if field in ("amount_due", "total_amount", "total_tax") else 0.0)
                                - 0.25 * neg_pen
                                - zero_pen
                                - 0.08 * gap_penalty
                            )
                        else:
                            score = (
                                0.40 * kw_conf
                                + 0.20 * prox
                                + 0.18 * same_line
                                + 0.07 * dir_below
                                + 0.10 * ocr_c
                                + 0.05 * reg_p
                            )
                        score = max(0.0, min(1.0, score))
                        cid_counter += 1
                        candidates.append(
                            FieldCandidate(
                                candidate_id=f"{layout.document_id}_p{layout.page:03d}_c_{cid_counter:04d}",
                                document_id=layout.document_id,
                                page=layout.page,
                                field=field,
                                raw_value=raw_val,
                                normalized_value=norm_val,
                                bbox=vb,
                                page_width=pw,
                                page_height=ph,
                                source_token_ids=list(tids),
                                evidence_text=clean_ws_unicode(evidence),
                                matched_key_text=ktxt,
                                matched_key_bbox=kb,
                                features=features,
                                score=score,
                                score_type="heuristic",
                                status="accepted_auto" if score >= 0.72 else "low_confidence",
                                rule_or_model_version=version,
                                extra_meta={"rel_kind": rel_kind, "validation_note": val_note},
                            )
                        )

        # 2. Anchorless fallback candidates (low prior) for candidate recall diagnostics.
        if use_rows_and_cols and field in ("invoice_date", "total_amount", "amount_due"):
            existing_tids = {tuple(c.source_token_ids) for c in candidates if c.field == field}
            for ln in layout.lines:
                spans = _extract_value_spans_from_words(ln.words, field)
                for raw_val, val_words in spans[:2]:
                    tids = tuple(w.token_id for w in val_words)
                    if tids in existing_tids:
                        continue
                    vb = union_bboxes([[w.x1, w.y1, w.x2, w.y2] for w in val_words])
                    reg_p = _region_prior(field, vb, pw, ph)
                    if field in ("total_amount", "amount_due") and reg_p < 0.7:
                        continue
                    if field == "invoice_date" and reg_p < 0.8:
                        continue
                    ok, norm_val, val_note = validate_candidate_value(field, raw_val)
                    if not ok:
                        continue
                    ocr_c = _word_conf_mean(val_words)
                    vc_x, vc_y = 0.5 * (vb[0] + vb[2]), 0.5 * (vb[1] + vb[3])
                    feats = {
                        "kw_conf": 0.0,
                        "geom_prox": 0.0,
                        "dist_norm": 1.0,
                        "same_line": 0.0,
                        "same_row": 0.0,
                        "same_col": 0.0,
                        "dir_right": 0.0,
                        "dir_below": 0.0,
                        "ocr_conf": ocr_c,
                        "region_prior": reg_p,
                        "in_footer_zone": 1.0 if vc_y / ph >= 0.60 else 0.0,
                        "has_currency": 1.0 if any(c in raw_val for c in "$€£") else 0.0,
                        "neg_context_penalty": 0.0,
                        "gap_penalty": 0.0,
                        "is_ambiguous_date": 1.0 if val_note == "ambiguous_day_month" else 0.0,
                        "bbox_rel_w": max(1.0, vb[2] - vb[0]) / pw,
                        "bbox_rel_h": max(1.0, vb[3] - vb[1]) / ph,
                        "rel_y": vc_y / ph,
                        "rel_x": vc_x / pw,
                        "has_anchor": 0.0,
                        "span_idx": 0.0,
                        "val_char_len": float(len(raw_val)),
                    }
                    score = round(0.18 * reg_p + 0.12 * ocr_c, 5)
                    cid_counter += 1
                    candidates.append(
                        FieldCandidate(
                            candidate_id=f"{layout.document_id}_p{layout.page:03d}_fb_{cid_counter:04d}",
                            document_id=layout.document_id,
                            page=layout.page,
                            field=field,
                            raw_value=raw_val,
                            normalized_value=norm_val,
                            bbox=vb,
                            page_width=pw,
                            page_height=ph,
                            source_token_ids=list(tids),
                            evidence_text=clean_ws_unicode(ln.text),
                            matched_key_text=None,
                            matched_key_bbox=None,
                            features=feats,
                            score=score,
                            score_type="heuristic",
                            status="low_confidence",
                            rule_or_model_version=version,
                            extra_meta={"rel_kind": "anchorless_fallback", "validation_note": val_note},
                        )
                    )

    # 3. Annotate repeated-value ambiguity across candidates of monetary/date fields.
    if use_rows_and_cols:
        val_counts_per_field: dict[tuple[str, str], int] = {}
        for c in candidates:
            if c.normalized_value is not None:
                val_counts_per_field[(c.field, c.normalized_value)] = (
                    val_counts_per_field.get((c.field, c.normalized_value), 0) + 1
                )
        for c in candidates:
            if c.normalized_value is not None:
                cnt = val_counts_per_field.get((c.field, c.normalized_value), 1)
                c.features["repeated_value_count"] = float(cnt)
            else:
                c.features["repeated_value_count"] = 1.0

    # Deduplicate exact same (field, page, source_token_ids) keeping highest-scoring anchor.
    best_by_span: dict[tuple[str, int, tuple[str, ...]], FieldCandidate] = {}
    for c in candidates:
        k = (c.field, c.page, tuple(c.source_token_ids))
        prev = best_by_span.get(k)
        if prev is None or c.score > prev.score:
            best_by_span[k] = c

    out = list(best_by_span.values())
    out.sort(key=lambda c: (c.field, -c.score, c.page, c.bbox[1], c.bbox[0]))
    return out
