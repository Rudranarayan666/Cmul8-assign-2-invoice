"""Frozen split loader, validator, and test-set leakage guard."""

from __future__ import annotations

import csv
import json
import pathlib
from dataclasses import dataclass

from invoice_lab.config import (
    EXPECTED_DEV_SIZE,
    EXPECTED_TEST_SIZE,
    EXPECTED_TOTAL_IDS,
    SPLIT_MANIFEST_CSV,
    SPLIT_MANIFEST_JSON,
    TEST_SET_LIST_PATH,
    sha256_file,
    sha256_file_canonical_lf,
    utc_now_iso,
)

VALID_SPLITS = ("dev", "test")

# Runtime guard flag used by prediction/training entrypoints to prove test GT is blocked.
_TEST_GT_ACCESS_FORBIDDEN = False


class SplitValidationError(RuntimeError):
    """Raised when the frozen split manifest fails integrity checks."""


class TestSetLeakageError(RuntimeError):
    """Raised when dev/prediction/training code attempts to touch test IDs or test GT."""


@dataclass(frozen=True)
class SplitRecord:
    document_id: str
    split: str
    duplicate_group_id: str
    pdf_sha256: str | None
    source_file: str
    source_url: str
    page_count: int | None
    vendor_group: str
    layout_group: str
    scan_quality_group: str
    selection_seed: int
    selection_reason: str


def forbid_test_gt_access(enabled: bool = True) -> None:
    """Enable strict guard blocking test annotation reads in current process."""
    global _TEST_GT_ACCESS_FORBIDDEN
    _TEST_GT_ACCESS_FORBIDDEN = enabled


def is_test_gt_access_forbidden() -> bool:
    return _TEST_GT_ACCESS_FORBIDDEN


def assert_split_name(split: str) -> str:
    if split not in VALID_SPLITS:
        raise ValueError(f"Invalid split {split!r}; expected one of {VALID_SPLITS}")
    return split


def load_split_manifest(manifest_path: pathlib.Path | None = None) -> list[SplitRecord]:
    path = manifest_path or SPLIT_MANIFEST_CSV
    if not path.exists():
        raise SplitValidationError(f"Frozen split manifest not found: {path}")
    records: list[SplitRecord] = []
    if path.suffix.lower() == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        for r in rows:
            records.append(
                SplitRecord(
                    document_id=str(r["document_id"]),
                    split=str(r["split"]),
                    duplicate_group_id=str(r["duplicate_group_id"]),
                    pdf_sha256=r.get("pdf_sha256"),
                    source_file=str(r["source_file"]),
                    source_url=str(r["source_url"]),
                    page_count=None if r.get("page_count") is None else int(r["page_count"]),
                    vendor_group=str(r["vendor_group"]),
                    layout_group=str(r["layout_group"]),
                    scan_quality_group=str(r["scan_quality_group"]),
                    selection_seed=int(r["selection_seed"]),
                    selection_reason=str(r["selection_reason"]),
                )
            )
    else:
        with path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                records.append(
                    SplitRecord(
                        document_id=r["document_id"],
                        split=r["split"],
                        duplicate_group_id=r["duplicate_group_id"],
                        pdf_sha256=r["pdf_sha256"] or None,
                        source_file=r["source_file"],
                        source_url=r["source_url"],
                        page_count=int(r["page_count"]) if r["page_count"] != "" else None,
                        vendor_group=r["vendor_group"],
                        layout_group=r["layout_group"],
                        scan_quality_group=r["scan_quality_group"],
                        selection_seed=int(r["selection_seed"]),
                        selection_reason=r["selection_reason"],
                    )
                )
    return records


def validate_split_manifest(
    manifest_csv: pathlib.Path | None = None,
    manifest_json: pathlib.Path | None = None,
    expected_ids_path: pathlib.Path | None = None,
    expected_dev: int = EXPECTED_DEV_SIZE,
    expected_test: int = EXPECTED_TEST_SIZE,
    expected_total: int = EXPECTED_TOTAL_IDS,
) -> dict:
    """Validate every integrity invariant of the frozen split manifest."""
    csv_path = manifest_csv or SPLIT_MANIFEST_CSV
    json_path = manifest_json or SPLIT_MANIFEST_JSON
    records = load_split_manifest(csv_path)

    errors: list[str] = []
    ids = [r.document_id for r in records]
    unique_ids = set(ids)
    if len(ids) != len(unique_ids):
        dups = [d for d in unique_ids if ids.count(d) > 1]
        errors.append(f"Duplicate document_ids in manifest: {sorted(dups)}")

    dev_ids = {r.document_id for r in records if r.split == "dev"}
    test_ids = {r.document_id for r in records if r.split == "test"}
    invalid_splits = {r.split for r in records if r.split not in VALID_SPLITS}
    if invalid_splits:
        errors.append(f"Invalid split labels found: {sorted(invalid_splits)}")
    overlap = dev_ids & test_ids
    if overlap:
        errors.append(f"Dev/test overlap detected: {sorted(overlap)}")
    if len(dev_ids) != expected_dev:
        errors.append(f"Expected {expected_dev} dev IDs, got {len(dev_ids)}")
    if len(test_ids) != expected_test:
        errors.append(f"Expected {expected_test} test IDs, got {len(test_ids)}")
    if len(unique_ids) != expected_total:
        errors.append(f"Expected {expected_total} unique IDs, got {len(unique_ids)}")

    # Duplicate-group boundary invariant.
    group_splits: dict[str, set[str]] = {}
    for r in records:
        group_splits.setdefault(r.duplicate_group_id, set()).add(r.split)
    cross_groups = sorted(g for g, ss in group_splits.items() if len(ss) > 1)
    if cross_groups:
        errors.append(f"Duplicate clusters cross dev/test boundary: {cross_groups}")

    # Exact-SHA256 boundary invariant (defense in depth).
    sha_splits: dict[str, set[str]] = {}
    for r in records:
        if r.pdf_sha256:
            sha_splits.setdefault(r.pdf_sha256, set()).add(r.split)
    cross_shas = sorted(s for s, ss in sha_splits.items() if len(ss) > 1)
    if cross_shas:
        errors.append(f"Identical pdf_sha256 crosses dev/test boundary: {cross_shas}")

    # Full coverage against expected ID list (if present).
    exp_path = expected_ids_path or TEST_SET_LIST_PATH
    missing_from_manifest: list[str] = []
    extra_in_manifest: list[str] = []
    if exp_path.exists():
        expected_set = {
            line.strip()
            for line in exp_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        missing_from_manifest = sorted(expected_set - unique_ids)
        extra_in_manifest = sorted(unique_ids - expected_set)
        if missing_from_manifest:
            errors.append(f"Missing expected IDs: {missing_from_manifest[:10]}")
        if extra_in_manifest:
            errors.append(f"Extra unexpected IDs: {extra_in_manifest[:10]}")

    # Check CSV and JSON parity if JSON exists.
    json_matches_csv = None
    json_sha = None
    json_lf_sha = None
    if json_path.exists():
        json_sha = sha256_file(json_path)
        json_lf_sha = sha256_file_canonical_lf(json_path)
        j_records = load_split_manifest(json_path)
        csv_pairs = {(r.document_id, r.split, r.duplicate_group_id) for r in records}
        json_pairs = {(r.document_id, r.split, r.duplicate_group_id) for r in j_records}
        json_matches_csv = csv_pairs == json_pairs
        if not json_matches_csv:
            errors.append("CSV and JSON split manifests disagree on (document_id, split, duplicate_group_id)")

    seeds = sorted({r.selection_seed for r in records})
    if len(seeds) != 1:
        errors.append(f"Inconsistent selection_seed values in manifest: {seeds}")

    result = {
        "validated_at_utc": utc_now_iso(),
        "valid": len(errors) == 0,
        "errors": errors,
        "manifest_csv": csv_path.name,
        "manifest_csv_sha256": sha256_file(csv_path),
        "manifest_csv_canonical_lf_sha256": sha256_file_canonical_lf(csv_path),
        "manifest_json_sha256": json_sha,
        "manifest_json_canonical_lf_sha256": json_lf_sha,
        "json_matches_csv": json_matches_csv,
        "total_records": len(records),
        "unique_ids": len(unique_ids),
        "dev_count": len(dev_ids),
        "test_count": len(test_ids),
        "overlap_count": len(overlap),
        "duplicate_group_count": len(group_splits),
        "cross_boundary_groups": cross_groups,
        "cross_boundary_pdf_sha256": cross_shas,
        "missing_expected_ids": missing_from_manifest,
        "extra_unexpected_ids": extra_in_manifest,
        "selection_seeds": seeds,
    }
    if errors:
        raise SplitValidationError("Split validation failed: " + "; ".join(errors))
    return result


def get_split_records(split: str, manifest_path: pathlib.Path | None = None) -> list[SplitRecord]:
    split = assert_split_name(split)
    records = load_split_manifest(manifest_path)
    return [r for r in records if r.split == split]


def get_split_ids(split: str, manifest_path: pathlib.Path | None = None) -> list[str]:
    return [r.document_id for r in get_split_records(split, manifest_path)]


def assert_ids_in_split(
    doc_ids: list[str],
    split: str,
    manifest_path: pathlib.Path | None = None,
) -> None:
    split = assert_split_name(split)
    allowed = set(get_split_ids(split, manifest_path))
    forbidden = sorted(set(doc_ids) - allowed)
    if forbidden:
        raise TestSetLeakageError(
            f"IDs do not belong to split={split!r}: {forbidden[:10]} (total {len(forbidden)})"
        )


def assert_dev_only_training(doc_ids: list[str], manifest_path: pathlib.Path | None = None) -> None:
    """Reject any non-dev IDs from entering training, tuning, or calibration."""
    dev_ids = set(get_split_ids("dev", manifest_path))
    leaked = sorted(set(doc_ids) - dev_ids)
    if leaked:
        raise TestSetLeakageError(
            f"Training/tuning attempted on non-dev IDs: {leaked[:10]} (total {len(leaked)})"
        )


def guarded_load_annotations(
    doc_ids: list[str],
    split: str,
    anno_dir: pathlib.Path,
    manifest_path: pathlib.Path | None = None,
):
    """Load ground-truth annotations strictly respecting split guard and runtime lock."""
    split = assert_split_name(split)
    if split == "test" and _TEST_GT_ACCESS_FORBIDDEN:
        raise TestSetLeakageError("Test annotation access is forbidden in prediction/training mode.")
    assert_ids_in_split(doc_ids, split, manifest_path)
    from invoice_lab.data.annotation_parser import load_annotations_for_ids

    return load_annotations_for_ids(doc_ids, anno_dir)
