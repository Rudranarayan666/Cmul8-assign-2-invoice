"""End-to-end smoke test verifying real dev artifacts once generated (skips cleanly beforehand)."""

from __future__ import annotations

from invoice_lab.config import EXTRACTIONS_DIR, PROPOSALS_DIR, SPLIT_MANIFEST_CSV
from invoice_lab.pipeline import validate_outputs_split


def test_dev_outputs_validate_if_present() -> None:
    import pytest

    if not SPLIT_MANIFEST_CSV.exists() or not (EXTRACTIONS_DIR / "dev.jsonl").exists():
        pytest.skip("Dev extraction outputs not generated yet.")
    if not (PROPOSALS_DIR / "dev.jsonl").exists():
        pytest.skip("Dev proposals not generated yet.")
    res = validate_outputs_split("dev", "final")
    assert res["valid"] is True
    assert res["extraction_records"] == 200
    assert res["expected_records"] == 200
