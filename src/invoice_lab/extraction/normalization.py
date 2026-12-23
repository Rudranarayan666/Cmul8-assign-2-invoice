"""Conservative field-specific normalization (Decimal amounts, unambiguous ISO dates, lossless IDs).

Principle:
- Never coerce identifiers to int (preserves leading zeros and meaningful punctuation).
- Never guess ambiguous day/month ordering (e.g. 03/04/98 stays normalized=None or raw flagged ambiguous;
  raw text is always preserved).
- Always parse monetary amounts with `decimal.Decimal`, never float.
- Never infer a currency that is not printed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation

NORMALIZATION_VERSION = "norm_v1"

MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}


@dataclass(frozen=True)
class NormalizedResult:
    raw_text: str
    normalized: str | None
    canonical_kind: str
    is_valid: bool
    ambiguous: bool = False
    currency: str | None = None
    reason: str | None = None


def clean_ws_unicode(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    return re.sub(r"\s+", " ", norm).strip()


def normalize_identifier(raw_text: str) -> NormalizedResult:
    cleaned = clean_ws_unicode(raw_text)
    # Strip only trailing punctuation noise like ':' or ',' or '.'; keep internal '-', '/', '#', leading zeros.
    cleaned = cleaned.strip(":;,.\"'|[](){}")
    cleaned = re.sub(r"^(?:no\.?|#|num\.?)\s*", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return NormalizedResult(raw_text, None, "identifier", False, reason="empty")
    if len(cleaned) > 48:
        return NormalizedResult(raw_text, None, "identifier", False, reason="too_long")
    # Must contain at least one alphanumeric char; reject pure punctuation.
    if not re.search(r"[A-Za-z0-9]", cleaned):
        return NormalizedResult(raw_text, None, "identifier", False, reason="no_alnum")
    return NormalizedResult(raw_text, cleaned, "identifier", True)


def _expand_year(y_str: str) -> int | None:
    y = int(y_str)
    if len(y_str) == 4:
        return y if 1950 <= y <= 2028 else None
    if len(y_str) == 2:
        # INV-CDIP spans historical tobacco litigation records (~1960-2005) plus modern test fixtures.
        # Reject OCR-corrupted years like '36' (e.g. '86' misread) instead of emitting 2036 or 1936.
        expanded = 1900 + y if y >= 50 else 2000 + y
        return expanded if 1950 <= expanded <= 2028 else None
    return None


def normalize_date(raw_text: str, allow_us_default: bool = False) -> NormalizedResult:
    """Parse date conservatively to ISO 8601 (YYYY-MM-DD).

    When `allow_us_default=False` (strict mode, default for storage/scoring comparison),
    numeric dates where BOTH first and second components are <= 12 (e.g. 03/04/1995)
    are marked ambiguous and returned without guessing.
    """
    cleaned = clean_ws_unicode(raw_text).strip(":;,.\"'|")
    if not cleaned:
        return NormalizedResult(raw_text, None, "date", False, reason="empty")

    # 1. ISO YYYY-MM-DD / YYYY/MM/DD
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", cleaned)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            iso = date(y, mo, d).isoformat()
            return NormalizedResult(raw_text, iso, "date", True)
        except ValueError:
            return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")

    # 2. Month name DD, YYYY  (e.g. "Jan 15, 1995", "January 5 94", "Feb. 12, 1998")
    m = re.fullmatch(
        r"([A-Za-z]{3,9})\.?\s*(\d{1,2})(?:st|nd|rd|th)?[,\s]+(\d{2}|\d{4})",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m and m.group(1).lower() in MONTH_MAP:
        mo = MONTH_MAP[m.group(1).lower()]
        d = int(m.group(2))
        y = _expand_year(m.group(3))
        if y is not None:
            try:
                return NormalizedResult(raw_text, date(y, mo, d).isoformat(), "date", True)
            except ValueError:
                return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")

    # 2b. Compact MonthDD/YY or MonthDD-YY (e.g. "FEB12/03", "MAR05/98")
    m = re.fullmatch(
        r"([A-Za-z]{3,9})\.?\s*(\d{1,2})\s*[-/.]\s*(\d{2}|\d{4})",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m and m.group(1).lower() in MONTH_MAP:
        mo = MONTH_MAP[m.group(1).lower()]
        d = int(m.group(2))
        y = _expand_year(m.group(3))
        if y is not None:
            try:
                return NormalizedResult(raw_text, date(y, mo, d).isoformat(), "date", True)
            except ValueError:
                return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")

    # 3. DD Month YYYY / DD-Mon-YY (e.g. "15 Jan 1995", "12-MAR-94")
    m = re.fullmatch(
        r"(\d{1,2})(?:st|nd|rd|th)?[\s\-/]+([A-Za-z]{3,9})\.?[\s\-/,]+(\d{2}|\d{4})",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m and m.group(2).lower() in MONTH_MAP:
        d = int(m.group(1))
        mo = MONTH_MAP[m.group(2).lower()]
        y = _expand_year(m.group(3))
        if y is not None:
            try:
                return NormalizedResult(raw_text, date(y, mo, d).isoformat(), "date", True)
            except ValueError:
                return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")

    # 4. Numeric A/B/Y (strict ambiguity handling)
    m = re.fullmatch(r"(\d{1,2})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{2}|\d{4})", cleaned)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        y = _expand_year(m.group(3))
        if y is None or a < 1 or b < 1 or a > 31 or b > 31:
            return NormalizedResult(raw_text, None, "date", False, reason="out_of_range")
        if a > 12 and b <= 12:
            # Unambiguously DD/MM/YYYY
            try:
                return NormalizedResult(raw_text, date(y, b, a).isoformat(), "date", True)
            except ValueError:
                return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")
        if b > 12 and a <= 12:
            # Unambiguously MM/DD/YYYY
            try:
                return NormalizedResult(raw_text, date(y, a, b).isoformat(), "date", True)
            except ValueError:
                return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")
        if a == b and a <= 12:
            try:
                return NormalizedResult(raw_text, date(y, a, b).isoformat(), "date", True)
            except ValueError:
                return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")
        if a <= 12 and b <= 12:
            if allow_us_default:
                try:
                    return NormalizedResult(raw_text, date(y, a, b).isoformat(), "date", True, ambiguous=True, reason="us_mm_dd_assumption")
                except ValueError:
                    return NormalizedResult(raw_text, None, "date", False, reason="invalid_calendar_date")
            # Preserve raw text cleanly without guessing day/month order.
            return NormalizedResult(
                raw_text,
                f"{a:02d}/{b:02d}/{y:04d}",
                "date",
                True,
                ambiguous=True,
                reason="ambiguous_day_month",
            )

    return NormalizedResult(raw_text, None, "date", False, reason="unrecognized_date_format")


_CURRENCY_SYMBOLS = {
    "$": "USD",
    "€": "EUR",
    "£": "GBP",
    "¥": "JPY",
}


def normalize_amount(raw_text: str) -> NormalizedResult:
    """Parse monetary amount using Decimal; preserves negative sign and never infers currency."""
    cleaned = clean_ws_unicode(raw_text)
    if not cleaned:
        return NormalizedResult(raw_text, None, "amount", False, reason="empty")

    currency: str | None = None
    for sym, code in _CURRENCY_SYMBOLS.items():
        if sym in cleaned:
            currency = code
            cleaned = cleaned.replace(sym, "")
            break
    m_cur = re.search(r"\b(USD|EUR|GBP|CAD|AUD|CHF|JPY)\b", cleaned, flags=re.IGNORECASE)
    if m_cur:
        currency = m_cur.group(1).upper()
        cleaned = re.sub(r"\b(USD|EUR|GBP|CAD|AUD|CHF|JPY)\b", "", cleaned, flags=re.IGNORECASE)

    cleaned = cleaned.strip()
    negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1].strip()
    if cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:].strip()
    elif cleaned.endswith("-") or cleaned.upper().endswith("CR"):
        negative = True
        cleaned = re.sub(r"(?:-|CR)$", "", cleaned, flags=re.IGNORECASE).strip()

    cleaned = cleaned.replace(" ", "")
    if cleaned.startswith(".") and re.fullmatch(r"\.\d{2}", cleaned):
        cleaned = "0" + cleaned
    # Common OCR fix only on decimal separator edge: disallow silent letter replacement here!
    if not re.fullmatch(r"[\d,\.]+", cleaned):
        return NormalizedResult(raw_text, None, "amount", False, currency=currency, reason="non_numeric_chars")

    # Determine thousands vs decimal separator unambiguously.
    has_comma = "," in cleaned
    has_dot = "." in cleaned
    if has_comma and has_dot:
        last_comma = cleaned.rfind(",")
        last_dot = cleaned.rfind(".")
        if last_dot > last_comma:
            # US: 1,234.56
            num_str = cleaned.replace(",", "")
        else:
            # EU: 1.234,56
            num_str = cleaned.replace(".", "").replace(",", ".")
    elif has_comma and not has_dot:
        parts = cleaned.split(",")
        if len(parts[-1]) == 2 and all(len(p) == 3 for p in parts[1:-1]):
            # Looks like decimal comma: 123,45 or 1,234,56
            num_str = "".join(parts[:-1]) + "." + parts[-1]
        elif all(len(p) == 3 for p in parts[1:]):
            # Thousands separator: 1,234 or 1,234,567
            num_str = "".join(parts)
        else:
            return NormalizedResult(raw_text, None, "amount", False, currency=currency, reason="ambiguous_comma")
    elif has_dot and not has_comma:
        parts = cleaned.split(".")
        if len(parts) > 2:
            if all(len(p) == 3 for p in parts[1:]):
                num_str = "".join(parts)
            else:
                return NormalizedResult(raw_text, None, "amount", False, currency=currency, reason="multiple_dots")
        else:
            num_str = cleaned
    else:
        num_str = cleaned

    if not num_str or num_str == ".":
        return NormalizedResult(raw_text, None, "amount", False, currency=currency, reason="empty_number")

    try:
        dec = Decimal(num_str)
    except InvalidOperation:
        return NormalizedResult(raw_text, None, "amount", False, currency=currency, reason="invalid_decimal")

    if negative and dec > 0:
        dec = -dec

    # Preserve original scale if <= 2 decimals -> format to 2 decimals only if 0 or 1 or 2 decimals?
    # Wait: prompt says "Do not silently change decimal scale." Keep exact Decimal str when >2 decimals,
    # normalize integer? Wait: 100 vs 100.00 — keep as-is exponent if >= 2 digits, else keep original scale.
    sign, digits, exp = dec.as_tuple()
    if isinstance(exp, int) and exp == -2:
        norm_str = f"{dec:.2f}"
    elif isinstance(exp, int) and exp < -2:
        norm_str = format(dec, "f")
    else:
        norm_str = format(dec, "f")
    return NormalizedResult(raw_text, norm_str, "amount", True, currency=currency)


def normalize_field_value(field: str, raw_text: str) -> NormalizedResult:
    if field in ("invoice_number", "purchase_order_number"):
        return normalize_identifier(raw_text)
    if field in ("invoice_date", "due_date"):
        return normalize_date(raw_text, allow_us_default=False)
    if field in ("amount_due", "total_amount", "total_tax"):
        return normalize_amount(raw_text)
    raise ValueError(f"Unknown canonical field: {field!r}")


def canonical_compare_key(field: str, text: str | None) -> str | None:
    """Canonical comparison key used ONLY by the evaluation scorer (symmetric for GT & pred)."""
    if text is None:
        return None
    s = clean_ws_unicode(text)
    if not s:
        return None
    if field in ("invoice_number", "purchase_order_number"):
        res = normalize_identifier(s)
        if not res.normalized:
            return s.upper()
        return re.sub(r"\s+", "", res.normalized).upper()
    if field in ("invoice_date", "due_date"):
        res = normalize_date(s, allow_us_default=False)
        if res.normalized:
            return res.normalized
        return re.sub(r"\s+", " ", s).upper()
    if field in ("amount_due", "total_amount", "total_tax"):
        res = normalize_amount(s)
        if res.normalized is not None:
            d = Decimal(res.normalized)
            return f"{d:.2f}" if d.as_tuple().exponent >= -2 else format(d, "f")
        return re.sub(r"[\s,$]", "", s)
    return s
