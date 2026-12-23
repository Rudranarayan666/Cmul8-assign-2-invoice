"""Field-specific syntactic and semantic validity checks."""

from __future__ import annotations

import re

from invoice_lab.extraction.normalization import (
    normalize_amount,
    normalize_date,
    normalize_identifier,
)

_ID_STOPWORDS = {
    "INVOICE", "NUMBER", "NO", "NUM", "DATE", "PAGE", "OF", "TOTAL", "TAX",
    "AMOUNT", "DUE", "BALANCE", "ORDER", "PURCHASE", "PO", "BILL", "TO",
    "FROM", "SHIP", "SOLD", "TERMS", "NET", "DAYS", "PLEASE", "REMIT", "PAY",
    "PAYMENT", "ACCOUNT", "CUSTOMER", "CLIENT", "PHONE", "FAX", "TEL", "EMAIL",
    "SUBTOTAL", "DESCRIPTION", "QTY", "QUANTITY", "PRICE", "UNIT", "RATE", "ITEM",
    "USD", "EUR", "GBP", "PAID", "CHECK", "REFERENCE", "REF", "VENDOR", "ADDRESS",
    "STREET", "AVE", "BOX", "SUITE", "STATE", "ZIP", "COPY", "ORIGINAL", "DUPLICATE",
    "FOR", "THE", "AND", "WITH", "YOUR", "OUR", "THIS", "THAT", "THANK", "YOU",
}

_PHONE_RE = re.compile(r"^\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}$")


def validate_candidate_value(field: str, raw_text: str) -> tuple[bool, str | None, str | None]:
    """Validate candidate text for a canonical field.

    Returns (is_valid, normalized_value, rejection_reason).
    """
    txt = raw_text.strip()
    if not txt:
        return False, None, "empty"

    if field in ("invoice_number", "purchase_order_number"):
        res = normalize_identifier(txt)
        if not res.is_valid or not res.normalized:
            return False, None, res.reason or "invalid_id"
        norm = res.normalized
        upper = norm.upper()
        if upper in _ID_STOPWORDS:
            return False, None, "stopword"
        if _PHONE_RE.match(norm):
            return False, None, "phone_number"
        # Require at least one digit for typical invoice/PO identifiers.
        if not re.search(r"\d", norm):
            return False, None, "no_digit"
        # Reject pure currency amounts like "$123.45" or "123.45".
        if re.fullmatch(r"[\$€£]?\d{1,3}(?:,\d{3})*\.\d{2}", norm):
            return False, None, "looks_like_amount"
        # Reject dates mistaken as IDs (slashes, hyphens, or dots).
        if re.fullmatch(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}", norm):
            return False, None, "looks_like_date"
        if re.fullmatch(r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}", norm):
            return False, None, "looks_like_date"
        if len(norm) < 2 or len(norm) > 32:
            return False, None, "length_out_of_bounds"
        return True, norm, None

    if field in ("invoice_date", "due_date"):
        res = normalize_date(txt, allow_us_default=False)
        if not res.is_valid or not res.normalized:
            return False, None, res.reason or "invalid_date"
        return True, res.normalized, "ambiguous_day_month" if res.ambiguous else None

    if field in ("amount_due", "total_amount", "total_tax"):
        res = normalize_amount(txt)
        if not res.is_valid or res.normalized is None:
            return False, None, res.reason or "invalid_amount"
        # Reject bare integers without decimal/currency unless plausible (years like 1995 or page numbers like 1).
        has_dec_or_cur = ("." in txt) or ("," in txt) or any(c in txt for c in "$€£")
        if not has_dec_or_cur:
            return False, None, "no_decimal_or_currency"
        return True, res.normalized, None

    return False, None, f"unknown_field:{field}"
