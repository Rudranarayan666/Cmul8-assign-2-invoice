"""Tests proving test-set ground-truth protection and dev-only training guards."""

from __future__ import annotations

import pathlib

import pytest

from invoice_lab.config import SPLIT_MANIFEST_CSV
from invoice_lab.data.split_guard import (
    TestSetLeakageError,
    assert_dev_only_training,
    assert_ids_in_split,
    forbid_test_gt_access,
    get_split_ids,
    guarded_load_annotations,
)


def test_prediction_module_does_not_import_annotation_parser() -> None:
    import ast

    tree = ast.parse(pathlib.Path("src/invoice_lab/pipeline.py").read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
    assert not any("annotation_parser" in m for m in imported)
    assert not any("evaluation" in m for m in imported)


def test_split_guards_block_leakage(tmp_path: pathlib.Path) -> None:
    if not SPLIT_MANIFEST_CSV.exists():
        pytest.skip("Frozen split manifest not yet created.")
    test_id = get_split_ids("test")[0]
    dev_id = get_split_ids("dev")[0]

    with pytest.raises(TestSetLeakageError):
        assert_ids_in_split([test_id], "dev")

    with pytest.raises(TestSetLeakageError):
        assert_dev_only_training([dev_id, test_id])

    try:
        forbid_test_gt_access(True)
        with pytest.raises(TestSetLeakageError):
            guarded_load_annotations([test_id], "test", tmp_path)
    finally:
        forbid_test_gt_access(False)
