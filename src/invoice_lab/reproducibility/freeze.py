"""Freeze configuration creation and pre-scoring test prediction hashing."""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

from invoice_lab.config import (
    CANONICAL_FIELDS,
    DEFAULT_RENDER_DPI,
    FINAL_CONFIG_PATH,
    PROJECT_ROOT,
    SPLIT_MANIFEST_CSV,
    TEST_HASHES_PATH,
    git_commit_hash,
    git_is_dirty,
    sha256_file,
    utc_now_iso,
)
from invoice_lab.evaluation.scorer import SCORING_VERSION
from invoice_lab.extraction.normalization import NORMALIZATION_VERSION
from invoice_lab.ocr.tesseract_engine import get_tesseract_version
from invoice_lab.reproducibility.env import find_tesseract_binary


def create_final_solution_freeze(
    chosen_system: str,
    rules_version: str,
    preprocess_mode: str,
    models: list[dict[str, Any]],
    cross_encoder_decision: str,
    confidence_thresholds: dict[str, float],
    notes: list[str] | None = None,
    out_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    target = out_path or FINAL_CONFIG_PATH
    uv_lock = PROJECT_ROOT / "uv.lock"
    tess_bin = find_tesseract_binary()
    tess_ver = get_tesseract_version(tess_bin) if tess_bin else "missing"
    payload = {
        "frozen_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "git_dirty": git_is_dirty(),
        "split_manifest_csv": str(SPLIT_MANIFEST_CSV.relative_to(PROJECT_ROOT).as_posix()),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_CSV),
        "python_version": sys.version,
        "uv_lock_sha256": sha256_file(uv_lock) if uv_lock.exists() else None,
        "fields": list(CANONICAL_FIELDS),
        "render_dpi": DEFAULT_RENDER_DPI,
        "ocr_engine": "tesseract",
        "ocr_version": tess_ver,
        "ocr_lang": "eng",
        "ocr_psm": 3,
        "ocr_oem": 3,
        "preprocessing": {"mode": preprocess_mode},
        "final_system": chosen_system,
        "rules_version": rules_version,
        "models": models,
        "cross_encoder_decision": cross_encoder_decision,
        "confidence_thresholds": confidence_thresholds,
        "normalization_version": NORMALIZATION_VERSION,
        "scoring_version": SCORING_VERSION,
        "notes": notes or [],
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def hash_test_predictions(
    files: dict[str, pathlib.Path],
    out_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    target = out_path or TEST_HASHES_PATH
    hashes = {}
    for label, p in files.items():
        if not p.exists():
            raise FileNotFoundError(f"Cannot hash missing prediction artifact ({label}): {p}")
        hashes[label] = {
            "path": str(p.relative_to(PROJECT_ROOT).as_posix()),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
    payload = {
        "hashed_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_CSV),
        "final_config_sha256": sha256_file(FINAL_CONFIG_PATH) if FINAL_CONFIG_PATH.exists() else None,
        "artifacts": hashes,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
