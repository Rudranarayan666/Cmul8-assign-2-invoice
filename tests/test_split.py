"""Tests for frozen 200/150 split integrity and duplicate-group preservation."""

from __future__ import annotations

import pathlib

import pytest

from invoice_lab.config import SPLIT_MANIFEST_CSV, SPLIT_MANIFEST_JSON, TEST_SET_LIST_PATH
from invoice_lab.data.split import build_duplicate_groups
from invoice_lab.data.split_guard import SplitValidationError, validate_split_manifest


def test_duplicate_grouping_merges_exact_sha_and_near_dup() -> None:
    import numpy as np

    v1 = np.ones(1024, dtype=np.float32) / 32.0
    v2 = np.zeros(1024, dtype=np.float32)
    v2[:512] = 1.0 / np.sqrt(512.0)
    feats = [
        {"document_id": "a", "pdf_sha256": "same", "page1_img_sha256": "i1", "dhash64": 0, "vec32": v1},
        {"document_id": "b", "pdf_sha256": "same", "page1_img_sha256": "i2", "dhash64": 999, "vec32": v2},
        {"document_id": "c", "pdf_sha256": "diff1", "page1_img_sha256": "i3", "dhash64": 0b101, "vec32": v1},
        {"document_id": "d", "pdf_sha256": "diff2", "page1_img_sha256": "i4", "dhash64": 0xFFFFFFFFFFFFFFFF, "vec32": v2},
    ]
    gmap, _edges = build_duplicate_groups(feats, dhash_threshold=4, corr_threshold=0.92)
    assert gmap["a"] == gmap["b"]
    assert gmap["a"] == gmap["c"]
    assert gmap["d"] != gmap["a"]


def test_real_frozen_split_validates_if_present() -> None:
    if not SPLIT_MANIFEST_CSV.exists():
        pytest.skip("Frozen split manifest not yet created.")
    res = validate_split_manifest(SPLIT_MANIFEST_CSV, SPLIT_MANIFEST_JSON, TEST_SET_LIST_PATH)
    assert res["valid"] is True
    assert res["dev_count"] == 200
    assert res["test_count"] == 150
    assert res["unique_ids"] == 350
    assert res["overlap_count"] == 0
    assert res["cross_boundary_groups"] == []
    assert res["cross_boundary_pdf_sha256"] == []


def test_split_validator_catches_cross_boundary_cluster(tmp_path: pathlib.Path) -> None:
    csv_p = tmp_path / "bad.csv"
    header = "document_id,split,duplicate_group_id,pdf_sha256,source_file,source_url,page_count,vendor_group,layout_group,scan_quality_group,selection_seed,selection_reason\n"
    rows = [
        "d001,dev,grp_001,sha1,f1,https://example.org/1,1,v,l,s,1,r",
        "d002,test,grp_001,sha2,f2,https://example.org/2,1,v,l,s,1,r",
    ]
    csv_p.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(SplitValidationError):
        validate_split_manifest(csv_p, tmp_path / "missing.json", tmp_path / "missing.txt", 1, 1, 2)
