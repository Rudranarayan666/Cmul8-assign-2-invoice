"""Grouped-CV tabular candidate ranker trained strictly on dev documents.

Compares LogisticRegression and HistGradientBoostingClassifier against heuristic rule score
using GroupKFold grouped by duplicate_group_id so candidates from the same document/cluster
never leak across folds.
"""

from __future__ import annotations

import json
import pathlib
import pickle
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from invoice_lab.config import CANONICAL_FIELDS
from invoice_lab.data.annotation_parser import DocumentAnnotation
from invoice_lab.data.split_guard import SplitRecord, assert_dev_only_training
from invoice_lab.extraction.candidates import FieldCandidate
from invoice_lab.extraction.normalization import canonical_compare_key
from invoice_lab.layout.geometry import bbox_iou, scale_bbox

FEATURE_NAMES: tuple[str, ...] = (
    "kw_conf",
    "geom_prox",
    "dist_norm",
    "same_line",
    "same_row",
    "same_col",
    "dir_right",
    "dir_below",
    "ocr_conf",
    "region_prior",
    "in_footer_zone",
    "has_currency",
    "is_zero_amount",
    "neg_context_penalty",
    "gap_penalty",
    "is_ambiguous_date",
    "bbox_rel_w",
    "bbox_rel_h",
    "rel_y",
    "rel_x",
    "has_anchor",
    "span_idx",
    "val_char_len",
    "repeated_value_count",
    "rule_score",
)

# One-hot field indicators let a single pooled ranker specialize per field on 200 docs.
ALL_MODEL_FEATURES: tuple[str, ...] = FEATURE_NAMES + tuple(f"is_field__{f}" for f in CANONICAL_FIELDS)


def candidate_to_vector(cand: FieldCandidate) -> list[float]:
    vec = [float(cand.features.get(k, 0.0)) for k in FEATURE_NAMES[:-1]]
    vec.append(float(cand.score))
    for f in CANONICAL_FIELDS:
        vec.append(1.0 if cand.field == f else 0.0)
    return vec


def label_candidates_with_dev_gt(
    candidates_by_doc: dict[str, list[FieldCandidate]],
    dev_annotations: dict[str, DocumentAnnotation],
    dev_split_records: list[SplitRecord],
    iou_positive_min: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[FieldCandidate], dict[str, int]]:
    """Build supervised pair matrix strictly from dev annotations."""
    doc_ids = list(candidates_by_doc.keys())
    assert_dev_only_training(doc_ids)
    grp_map = {r.document_id: r.duplicate_group_id for r in dev_split_records}

    X_rows: list[list[float]] = []
    y_rows: list[int] = []
    groups: list[str] = []
    kept: list[FieldCandidate] = []
    stats = {"positives": 0, "negatives": 0, "unannotated_skipped": 0, "val_only_pos": 0}

    for doc_id in sorted(doc_ids):
        ann = dev_annotations.get(doc_id)
        if ann is None:
            continue
        ann_by_f = ann.by_field()
        gid = grp_map[doc_id]
        for cand in candidates_by_doc[doc_id]:
            gt_occs = ann_by_f.get(cand.field, [])
            if not gt_occs:
                stats["unannotated_skipped"] += 1
                continue
            c_key = canonical_compare_key(cand.field, cand.normalized_value or cand.raw_value)
            is_pos = 0
            for occ in gt_occs:
                g_key = canonical_compare_key(cand.field, occ.value_text)
                if c_key is None or g_key is None or c_key != g_key:
                    continue
                if cand.page != occ.page:
                    continue
                g_box = scale_bbox(
                    occ.value_bbox.as_list(),
                    occ.annotation_image_width,
                    occ.annotation_image_height,
                    cand.page_width,
                    cand.page_height,
                )
                iou = bbox_iou(g_box, cand.bbox)
                if iou >= iou_positive_min:
                    is_pos = 1
                    break
                # Value matches on page 1 even if OCR box slightly clipped.
                is_pos = 1
                stats["val_only_pos"] += 1
                break
            X_rows.append(candidate_to_vector(cand))
            y_rows.append(is_pos)
            groups.append(gid)
            kept.append(cand)
            if is_pos:
                stats["positives"] += 1
            else:
                stats["negatives"] += 1

    return (
        np.asarray(X_rows, dtype=np.float32),
        np.asarray(y_rows, dtype=np.int32),
        np.asarray(groups),
        kept,
        stats,
    )


def build_model(kind: str, seed: int = 20261223) -> Pipeline:
    if kind == "logreg":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=seed)),
            ]
        )
    if kind == "hgb":
        return Pipeline(
            [
                ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=4,
                        learning_rate=0.05,
                        max_iter=160,
                        min_samples_leaf=12,
                        l2_regularization=1.0,
                        random_state=seed,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown ranker kind: {kind!r}")


def train_and_eval_oof_ranker(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    kind: str = "logreg",
    n_splits: int = 5,
    seed: int = 20261223,
) -> tuple[np.ndarray, Pipeline, dict[str, Any]]:
    """Return out-of-fold probabilities, final model fit on ALL dev rows, and CV metadata."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_stats = []
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups), start=1):
        model = build_model(kind, seed=seed)
        model.fit(X[tr_idx], y[tr_idx])
        probs = model.predict_proba(X[va_idx])[:, 1]
        oof[va_idx] = probs
        fold_stats.append(
            {
                "fold": fold,
                "train_rows": int(len(tr_idx)),
                "val_rows": int(len(va_idx)),
                "val_pos": int(y[va_idx].sum()),
                "val_groups": int(len(set(groups[va_idx]))),
            }
        )
    final_model = build_model(kind, seed=seed)
    final_model.fit(X, y)
    return oof, final_model, {"kind": kind, "n_splits": n_splits, "seed": seed, "folds": fold_stats}


def save_ranker(model: Pipeline, path: pathlib.Path, metadata: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump(model, fh)
    path.with_suffix(".meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def load_ranker(path: pathlib.Path) -> Pipeline:
    with path.open("rb") as fh:
        return pickle.load(fh)
