"""Unit tests for post-freeze hardening: canonical LF hash, run_config schema, proposal hash gate, failure retention."""

from __future__ import annotations

import json
import pathlib

import jsonschema
import pytest
from typer.testing import CliRunner

from invoice_lab.cli import app
from invoice_lab.config import (
    CANONICAL_FIELDS,
    FINAL_CONFIG_PATH,
    SCHEMAS_DIR,
    SPLIT_MANIFEST_CSV,
    sha256_file_canonical_lf,
)
from invoice_lab.data.split_guard import SplitRecord
from invoice_lab.pdf.renderer import render_pdf_all_pages
from invoice_lab.pipeline import run_predict_split


def test_canonical_lf_sha256_matches_across_line_endings(tmp_path: pathlib.Path) -> None:
    lf_file = tmp_path / "m_lf.csv"
    crlf_file = tmp_path / "m_crlf.csv"
    body = "a,b\n1,2\n3,4\n"
    lf_file.write_bytes(body.encode("utf-8"))
    crlf_file.write_bytes(body.replace("\n", "\r\n").encode("utf-8"))
    assert sha256_file_canonical_lf(lf_file) == sha256_file_canonical_lf(crlf_file)
    if SPLIT_MANIFEST_CSV.exists():
        assert sha256_file_canonical_lf(SPLIT_MANIFEST_CSV) == (
            "08636fd3f9dc5291f17663e5dabfbf463027de2504faaf7e97ae4c2f8a6bc071"
        )


def test_run_config_schema_validates_frozen_config() -> None:
    schema = json.loads((SCHEMAS_DIR / "run_config.schema.json").read_text(encoding="utf-8"))
    cfg = json.loads(FINAL_CONFIG_PATH.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator(schema).validate(cfg)


def test_cmd_score_rejects_tampered_proposals_hash(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ext_p = tmp_path / "test_final.jsonl"
    prop_p = tmp_path / "test_final_proposals.jsonl"
    status_p = tmp_path / "test_final_status.json"
    ext_p.write_text("{}\n", encoding="utf-8")
    prop_p.write_text('{"proposal_id":"orig"}\n', encoding="utf-8")

    # Record matching extraction hash but mismatched proposals hash.
    from invoice_lab.config import sha256_file

    fake_hashes = {
        "artifacts": {
            "test_final_extraction": {"sha256": sha256_file(ext_p)},
            "test_final_proposals": {"sha256": "0" * 64},
        }
    }
    hash_dir = tmp_path / "artifacts"
    hash_dir.mkdir()
    (hash_dir / "test_prediction_hashes.json").write_text(json.dumps(fake_hashes), encoding="utf-8")

    monkeypatch.setattr("invoice_lab.cli.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("invoice_lab.cli.validate_split_manifest", lambda *a, **k: {"valid": True})
    monkeypatch.setattr("invoice_lab.cli.resolve_output_paths", lambda *a, **k: (ext_p, prop_p, status_p))

    runner = CliRunner()
    res = runner.invoke(app, ["score", "--split", "test", "--system", "final"])
    assert res.exit_code == 1
    assert "test_final_proposals" in res.output


def test_corrupt_pdf_and_missing_ocr_retain_failed_extraction_record(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_pdf = tmp_path / "bad_001.pdf"
    bad_pdf.write_bytes(b"NOT-A-VALID-PDF-HEADER-%%%%")

    render_meta = render_pdf_all_pages(bad_pdf, "bad_001", tmp_path / "rendered", dpi=72, overwrite=True)
    assert render_meta["status"] == "failed"
    assert len(render_meta["errors"]) == 1
    assert render_meta["errors"][0]["page"] is None
    assert render_meta["errors"][0]["error"]

    fake_rec = SplitRecord(
        document_id="bad_001",
        split="dev",
        duplicate_group_id="grp_bad",
        pdf_sha256="deadbeef",
        source_file="bad_001.pdf",
        source_url="https://example.org/bad_001.pdf",
        page_count=1,
        vendor_group="v",
        layout_group="l",
        scan_quality_group="s",
        selection_seed=1,
        selection_reason="unit_test",
    )
    ext_out = tmp_path / "ext" / "dev_baseline.jsonl"
    prop_out = tmp_path / "prop" / "dev_baseline.jsonl"
    status_out = tmp_path / "cfg" / "dev_baseline_status.json"

    monkeypatch.setattr("invoice_lab.pipeline.PROJECT_ROOT", tmp_path)
    monkeypatch.setattr("invoice_lab.pipeline.validate_split_manifest", lambda *a, **k: {"valid": True})
    monkeypatch.setattr("invoice_lab.pipeline.get_split_records", lambda *a, **k: [fake_rec])
    monkeypatch.setattr("invoice_lab.pipeline.resolve_output_paths", lambda *a, **k: (ext_out, prop_out, status_out))

    sidecar = run_predict_split(
        split="dev",
        system="baseline",
        ocr_root=tmp_path / "ocr_missing",
        overwrite=True,
    )
    assert sidecar["docs_attempted"] == 1
    assert sidecar["docs_completed"] == 0
    assert sidecar["docs_failed"] == 1
    assert sidecar["failed_document_ids"] == ["bad_001"]
    assert sidecar["failed_details"][0]["document_id"] == "bad_001"
    assert "Missing ocr_meta.json" in sidecar["failed_details"][0]["error"]

    lines = ext_out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    rec = json.loads(lines[0])
    assert rec["id"] == "bad_001"
    assert rec["filename"] == "bad_001.pdf"
    assert rec["fileurl"].startswith("https://")
    assert set(rec["fields"].keys()) == set(CANONICAL_FIELDS)
    assert all(v is None for v in rec["fields"].values())
