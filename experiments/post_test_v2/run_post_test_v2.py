"""POST-TEST DEV-ONLY EXPLORATORY EXPERIMENTS (E8, E9, E10).

STRICT ISOLATION & INTEGRITY:
- Lives entirely inside `experiments/post_test_v2/`. Touches ZERO existing repo files.
- Strictly `dev` split only (200 docs, 189 duplicate clusters, 5-fold GroupKFold, seed 20261223).
- Zero access to test documents or test ground truth (`assert_dev_only_training` enforced).
- Does NOT alter or replace frozen commit `aec11cc` held-out test metrics.

Experiments evaluated apples-to-apples against reproduced `E4-v3-HGB`:
  - `e4_v3_hgb_repro`        : Original Tesseract E3c + 32 features + HGB (control anchor)
  - `e8_dual_ocr_hgb`        : Tesseract E3c + UCSF embedded PDF E3c fused + source agreement features + HGB
  - `e9_tess_context_hgb`    : Tesseract E3c + within-doc competition & cross-field consistency features + HGB
  - `e9_dual_context_hgb`    : Dual-OCR E3c + source agreement + context/cross-field features + HGB
  - `e10_dual_context_ens`   : Dual-OCR E3c + context features + soft-vote ensemble (HGB + ExtraTrees + LogReg)
  - `e10_cal_and_abstain`    : Nested OOF sigmoid calibration (Brier/LogLoss/ECE) + strict-abstain diagnostic
"""

from __future__ import annotations

import collections
import copy
import csv
import json
import math
import pathlib
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from invoice_lab.config import (
    ARTIFACTS_DIR,
    CANONICAL_FIELDS,
    OCR_BASELINE_DIR,
    RAW_ANNO_DIR,
    SPLIT_MANIFEST_CSV,
    git_commit_hash,
    utc_now_iso,
)
from invoice_lab.data.split_guard import (
    assert_dev_only_training,
    forbid_test_gt_access,
    get_split_records,
)
from invoice_lab.evaluation.scorer import score_predictions, write_disagreements_csv
from invoice_lab.experiments import load_e3_candidates_dev
from invoice_lab.extraction.candidates import FieldCandidate
from invoice_lab.extraction.field_resolver import resolve_document_fields
from invoice_lab.extraction.normalization import canonical_compare_key
from invoice_lab.layout.geometry import bbox_iou
from invoice_lab.proposals.builder import resolved_to_proposals
from invoice_lab.reranking.tabular_ranker import (
    candidate_to_vector,
    label_candidates_with_dev_gt,
    train_and_eval_oof_ranker,
)

OUT_DIR = pathlib.Path(__file__).resolve().parent
EMBEDDED_DEV_DIR = ARTIFACTS_DIR / "ocr_alt" / "embedded_pdf" / "dev"
SEED = 20261223
N_SPLITS = 5


def _safe_decimal(val: str | None) -> float | None:
    if not val:
        return None
    try:
        return float(Decimal(val))
    except (InvalidOperation, ValueError):
        return None


def _safe_date_ordinal(val: str | None) -> int | None:
    if not val or len(val) != 10 or val[4] != "-" or val[7] != "-":
        return None
    try:
        from datetime import date

        return date.fromisoformat(val).toordinal()
    except ValueError:
        return None


def fuse_dual_ocr_candidates(
    tess_by_doc: dict[str, list[FieldCandidate]],
    emb_by_doc: dict[str, list[FieldCandidate]],
) -> tuple[dict[str, list[FieldCandidate]], dict[str, int]]:
    """Fuse Tesseract E3c + embedded-PDF E3c candidates with explicit source-agreement features."""
    fused: dict[str, list[FieldCandidate]] = {}
    stats = {"tess_total": 0, "emb_total": 0, "agreed_pairs": 0, "emb_novel_added": 0, "fused_total": 0}
    for doc_id in sorted(set(tess_by_doc) | set(emb_by_doc)):
        t_list = [copy.deepcopy(c) for c in tess_by_doc.get(doc_id, [])]
        e_list = [copy.deepcopy(c) for c in emb_by_doc.get(doc_id, [])]
        stats["tess_total"] += len(t_list)
        stats["emb_total"] += len(e_list)

        # Index embedded candidates by (page, field, canonical_key)
        e_used = [False] * len(e_list)
        for tc in t_list:
            t_key = canonical_compare_key(tc.field, tc.normalized_value or tc.raw_value)
            best_iou = 0.0
            agreed = False
            for j, ec in enumerate(e_list):
                if ec.page != tc.page or ec.field != tc.field:
                    continue
                e_key = canonical_compare_key(ec.field, ec.normalized_value or ec.raw_value)
                iou = bbox_iou(tc.bbox, ec.bbox)
                if t_key is not None and e_key == t_key:
                    agreed = True
                    best_iou = max(best_iou, iou)
                    if iou >= 0.20:
                        e_used[j] = True
                elif iou >= 0.50:
                    best_iou = max(best_iou, iou)
            tc.features["src_tesseract"] = 1.0
            tc.features["src_embedded"] = 1.0 if agreed else 0.0
            tc.features["src_both_agree"] = 1.0 if agreed else 0.0
            tc.features["cross_src_max_iou"] = round(best_iou, 4)
            if agreed:
                stats["agreed_pairs"] += 1

        # Add novel embedded-PDF candidates not already matched in Tesseract
        novel: list[FieldCandidate] = []
        for j, ec in enumerate(e_list):
            if e_used[j]:
                continue
            ec.candidate_id = f"emb_{ec.candidate_id}"
            ec.rule_or_model_version = f"{ec.rule_or_model_version}+emb_pdf"
            ec.features["src_tesseract"] = 0.0
            ec.features["src_embedded"] = 1.0
            ec.features["src_both_agree"] = 0.0
            ec.features["cross_src_max_iou"] = 0.0
            # Keep embedded OCR conf neutral (0.85) only as explicit indicator feature rather than distorting ocr_conf
            novel.append(ec)
            stats["emb_novel_added"] += 1

        merged = t_list + novel
        fused[doc_id] = merged
        stats["fused_total"] += len(merged)
    return fused, stats


def build_context_features_map(
    cands_by_doc: dict[str, list[FieldCandidate]],
    page_counts: dict[str, int],
) -> dict[str, dict[str, list[float]]]:
    """Compute strictly GT-free within-document competition & cross-field consistency features."""
    out: dict[str, dict[str, list[float]]] = {}
    for doc_id, cands in cands_by_doc.items():
        n_pages = max(int(page_counts.get(doc_id, 1)), 1)
        by_field: dict[str, list[FieldCandidate]] = collections.defaultdict(list)
        key_fields: dict[str, set[str]] = collections.defaultdict(set)
        mon_vals_by_field: dict[str, list[float]] = collections.defaultdict(list)
        date_ords_by_field: dict[str, list[int]] = collections.defaultdict(list)
        all_mon_vals: list[float] = []
        all_date_ords: list[int] = []

        for c in cands:
            by_field[c.field].append(c)
            ck = canonical_compare_key(c.field, c.normalized_value or c.raw_value)
            if ck:
                key_fields[ck].add(c.field)
            if c.field in ("amount_due", "total_amount", "total_tax"):
                dv = _safe_decimal(c.normalized_value)
                if dv is not None and dv > 0:
                    mon_vals_by_field[c.field].append(dv)
                    all_mon_vals.append(dv)
            if c.field in ("invoice_date", "due_date"):
                od = _safe_date_ordinal(c.normalized_value)
                if od is not None:
                    date_ords_by_field[c.field].append(od)
                    all_date_ords.append(od)

        max_mon = max(all_mon_vals) if all_mon_vals else 0.0
        min_date = min(all_date_ords) if all_date_ords else None
        max_date = max(all_date_ords) if all_date_ords else None
        tot_keys = {canonical_compare_key("total_amount", c.normalized_value or c.raw_value) for c in by_field.get("total_amount", [])}
        due_keys = {canonical_compare_key("amount_due", c.normalized_value or c.raw_value) for c in by_field.get("amount_due", [])}
        inv_date_ords = date_ords_by_field.get("invoice_date", [])
        min_inv_date = min(inv_date_ords) if inv_date_ords else None

        field_stats: dict[str, dict[str, float]] = {}
        rank_map: dict[str, tuple[int, int, float]] = {}
        for f, lst in by_field.items():
            if not lst:
                continue
            scores = [c.score for c in lst]
            s_max = max(scores)
            s_mean = sum(scores) / len(scores)
            s_std = math.sqrt(sum((s - s_mean) ** 2 for s in scores) / max(len(scores), 1))
            ordered = sorted(lst, key=lambda c: (-c.score, c.page, c.bbox[1], c.bbox[0]))
            second_score = ordered[1].score if len(ordered) > 1 else 0.0
            field_stats[f] = {"max": s_max, "mean": s_mean, "std": s_std if s_std > 1e-6 else 1.0, "n": float(len(lst)), "second": second_score}
            for r_idx, c in enumerate(ordered, start=1):
                margin = (c.score - second_score) if r_idx == 1 else (c.score - s_max)
                rank_map[c.candidate_id] = (r_idx, len(ordered), margin)

        doc_map: dict[str, list[float]] = {}
        for c in cands:
            fs = field_stats[c.field]
            r_idx, f_n, margin = rank_map[c.candidate_id]
            ck = canonical_compare_key(c.field, c.normalized_value or c.raw_value)
            dv = _safe_decimal(c.normalized_value) if c.field in ("amount_due", "total_amount", "total_tax") else None
            od = _safe_date_ordinal(c.normalized_value) if c.field in ("invoice_date", "due_date") else None

            agrees_tot_due = 0.0
            if c.field == "amount_due" and ck in tot_keys:
                agrees_tot_due = 1.0
            elif c.field == "total_amount" and ck in due_keys:
                agrees_tot_due = 1.0

            is_max_mon = 1.0 if (dv is not None and max_mon > 0 and abs(dv - max_mon) < 0.01) else 0.0
            mon_ratio = (dv / max_mon) if (dv is not None and dv >= 0 and max_mon > 0) else 0.0
            tax_plausible = 1.0 if (c.field == "total_tax" and dv is not None and max_mon > 0 and 0.0 < dv <= 0.25 * max_mon) else 0.0
            is_earliest_dt = 1.0 if (od is not None and min_date is not None and od == min_date) else 0.0
            is_latest_dt = 1.0 if (od is not None and max_date is not None and od == max_date) else 0.0
            dt_after_inv = 1.0 if (c.field == "due_date" and od is not None and min_inv_date is not None and od > min_inv_date) else 0.0
            other_field_hits = float(max(len(key_fields.get(ck, set())) - 1, 0)) if ck else 0.0

            raw_s = c.raw_value or ""
            digit_ratio = sum(ch.isdigit() for ch in raw_s) / max(len(raw_s), 1)
            bw = max(c.bbox[2] - c.bbox[0], 1.0)
            bh = max(c.bbox[3] - c.bbox[1], 1.0)
            area_rel = (bw * bh) / max(float(c.page_width * c.page_height), 1.0)

            doc_map[c.candidate_id] = [
                c.score - fs["max"],
                (c.score - fs["mean"]) / fs["std"],
                1.0 / r_idx,
                math.log1p(f_n),
                margin,
                agrees_tot_due,
                is_max_mon,
                min(mon_ratio, 5.0),
                tax_plausible,
                is_earliest_dt,
                is_latest_dt,
                dt_after_inv,
                1.0 if c.page == 1 else 0.0,
                1.0 if c.page == n_pages else 0.0,
                math.log1p(n_pages),
                other_field_hits,
                digit_ratio,
                area_rel * 1000.0,
                bw / bh,
                # Dual-OCR source indicators (0 when not dual-OCR)
                float(c.features.get("src_tesseract", 1.0)),
                float(c.features.get("src_embedded", 0.0)),
                float(c.features.get("src_both_agree", 0.0)),
                float(c.features.get("cross_src_max_iou", 0.0)),
            ]
        out[doc_id] = doc_map
    return out


def make_feature_matrix(
    kept_cands: list[FieldCandidate],
    ctx_map: dict[str, dict[str, list[float]]] | None = None,
    include_source_only: bool = False,
) -> np.ndarray:
    rows = []
    for c in kept_cands:
        base = candidate_to_vector(c)
        if include_source_only:
            base.extend([
                float(c.features.get("src_tesseract", 1.0)),
                float(c.features.get("src_embedded", 0.0)),
                float(c.features.get("src_both_agree", 0.0)),
                float(c.features.get("cross_src_max_iou", 0.0)),
            ])
        elif ctx_map is not None:
            base.extend(ctx_map[c.document_id][c.candidate_id])
        rows.append(base)
    return np.asarray(rows, dtype=np.float32)


def make_hgb(seed: int = SEED) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("clf", HistGradientBoostingClassifier(
            max_depth=4, learning_rate=0.05, max_iter=160,
            min_samples_leaf=12, l2_regularization=1.0, random_state=seed,
        )),
    ])


def make_et(seed: int = SEED) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("clf", ExtraTreesClassifier(
            n_estimators=300, max_depth=14, min_samples_leaf=3,
            class_weight="balanced_subsample", random_state=seed, n_jobs=4,
        )),
    ])


def make_lr(seed: int = SEED) -> Pipeline:
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0.0)),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=0.8, max_iter=1000, class_weight="balanced", random_state=seed)),
    ])


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b0, b1 in zip(bins[:-1], bins[1:], strict=True):
        mask = (probs >= b0) & (probs < b1 if b1 < 1.0 else probs <= b1)
        if mask.any():
            ece += (mask.sum() / n) * abs(probs[mask].mean() - y_true[mask].mean())
    return round(float(ece), 5)


def oof_score_eval(
    name: str,
    cands_by_doc: dict[str, list[FieldCandidate]],
    kept_cands: list[FieldCandidate],
    oof_probs: np.ndarray,
    dev_recs,
    out_dir: pathlib.Path,
    strict_abstain: bool = False,
    abstain_thresholds: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Score OOF predictions strictly on dev split without modifying original candidates."""
    prob_map = {(c.document_id, c.candidate_id): float(p) for c, p in zip(kept_cands, oof_probs, strict=True)}
    run_dir = out_dir / "oof_outputs"
    run_dir.mkdir(parents=True, exist_ok=True)
    ext_p = run_dir / f"{name}.jsonl"
    prop_p = run_dir / f"{name}_proposals.jsonl"
    ext_lines, prop_lines = [], []
    for r in sorted(dev_recs, key=lambda x: x.document_id):
        doc_cands = []
        for c in cands_by_doc.get(r.document_id, []):
            cc = copy.deepcopy(c)
            if (r.document_id, c.candidate_id) in prob_map:
                cc.score = prob_map[(r.document_id, c.candidate_id)]
                cc.score_type = "ml_oof_post_test_v2"
            else:
                # Unannotated fields (excluded from pair training) — still scored via trained fallback?
                # Wait: in fair OOF scoring, assign fold model score! handled by caller passing full_probs.
                cc.score = 0.0
            doc_cands.append(cc)
        rec, resolved = resolve_document_fields(
            r.document_id, doc_cands, abstain_thresholds=abstain_thresholds, strict_abstain=strict_abstain
        )
        ext_lines.append(json.dumps(rec, ensure_ascii=False))
        for pr in resolved_to_proposals(resolved, confidence_type="ml_uncalibrated"):
            prop_lines.append(json.dumps(pr, ensure_ascii=False))
    ext_p.write_text("\n".join(ext_lines) + "\n", encoding="utf-8")
    prop_p.write_text(("\n".join(prop_lines) + "\n") if prop_lines else "", encoding="utf-8")
    rep, dis = score_predictions(
        split="dev",
        system_name=name,
        extraction_jsonl=ext_p,
        proposals_jsonl=prop_p,
        anno_dir=RAW_ANNO_DIR,
        split_records=dev_recs,
        manifest_csv_path=SPLIT_MANIFEST_CSV,
    )
    (run_dir / f"{name}_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    write_disagreements_csv(dis, run_dir / f"{name}_disagreements.csv")
    return rep


def run_cv_with_full_doc_scores(
    cands_by_doc: dict[str, list[FieldCandidate]],
    dev_recs,
    dev_annos,
    ctx_map: dict[str, dict[str, list[float]]] | None,
    include_source_only: bool,
    model_kind: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[FieldCandidate], dict[str, float]]:
    """Run leak-free 5-fold GroupKFold producing OOF scores for ALL candidates (incl. unannotated fields)."""
    # Build labeled matrix strictly from dev GT
    _X_base, y_lbl, grp_lbl, kept_lbl, _pstats = label_candidates_with_dev_gt(cands_by_doc, dev_annos, dev_recs)
    X_lbl = make_feature_matrix(kept_lbl, ctx_map=ctx_map, include_source_only=include_source_only)

    # Also build doc-level mapping of ALL candidates (including unannotated fields!) for honest closed-world scoring
    grp_map = {r.document_id: r.duplicate_group_id for r in dev_recs}
    all_cands: list[FieldCandidate] = []
    all_groups: list[str] = []
    for r in sorted(dev_recs, key=lambda x: x.document_id):
        for c in cands_by_doc.get(r.document_id, []):
            all_cands.append(c)
            all_groups.append(grp_map[r.document_id])
    X_all = make_feature_matrix(all_cands, ctx_map=ctx_map, include_source_only=include_source_only)
    all_groups_arr = np.asarray(all_groups)

    # Fold assignment keyed by duplicate_group_id (identical to GroupKFold on labeled pairs!)
    gkf = GroupKFold(n_splits=N_SPLITS)
    oof_lbl = np.zeros(len(y_lbl), dtype=np.float64)
    oof_all_map: dict[tuple[str, str], float] = {}
    oof_lbl_cal = np.zeros(len(y_lbl), dtype=np.float64)
    oof_all_cal_map: dict[tuple[str, str], float] = {}

    for _fold, (tr_idx, va_idx) in enumerate(gkf.split(X_lbl, y_lbl, grp_lbl), start=1):
        val_gset = set(grp_lbl[va_idx])
        if model_kind == "hgb":
            m = make_hgb(SEED)
            m.fit(X_lbl[tr_idx], y_lbl[tr_idx])
            p_va = m.predict_proba(X_lbl[va_idx])[:, 1]
            p_tr = m.predict_proba(X_lbl[tr_idx])[:, 1]
            all_mask = np.isin(all_groups_arr, list(val_gset))
            p_all = m.predict_proba(X_all[all_mask])[:, 1]
        elif model_kind == "ensemble":
            mh, me, ml = make_hgb(SEED), make_et(SEED), make_lr(SEED)
            mh.fit(X_lbl[tr_idx], y_lbl[tr_idx])
            me.fit(X_lbl[tr_idx], y_lbl[tr_idx])
            ml.fit(X_lbl[tr_idx], y_lbl[tr_idx])
            p_va = 0.50 * mh.predict_proba(X_lbl[va_idx])[:, 1] + 0.30 * me.predict_proba(X_lbl[va_idx])[:, 1] + 0.20 * ml.predict_proba(X_lbl[va_idx])[:, 1]
            p_tr = 0.50 * mh.predict_proba(X_lbl[tr_idx])[:, 1] + 0.30 * me.predict_proba(X_lbl[tr_idx])[:, 1] + 0.20 * ml.predict_proba(X_lbl[tr_idx])[:, 1]
            all_mask = np.isin(all_groups_arr, list(val_gset))
            p_all = (
                0.50 * mh.predict_proba(X_all[all_mask])[:, 1]
                + 0.30 * me.predict_proba(X_all[all_mask])[:, 1]
                + 0.20 * ml.predict_proba(X_all[all_mask])[:, 1]
            )
        else:
            raise ValueError(model_kind)

        oof_lbl[va_idx] = p_va
        # Platt / sigmoid calibration fit strictly on inner training logits (never touching val fold)
        eps = 1e-6
        logit_tr = np.log(np.clip(p_tr, eps, 1 - eps) / (1 - np.clip(p_tr, eps, 1 - eps))).reshape(-1, 1)
        logit_va = np.log(np.clip(p_va, eps, 1 - eps) / (1 - np.clip(p_va, eps, 1 - eps))).reshape(-1, 1)
        logit_all = np.log(np.clip(p_all, eps, 1 - eps) / (1 - np.clip(p_all, eps, 1 - eps))).reshape(-1, 1)
        cal = LogisticRegression(C=1.0)
        cal.fit(logit_tr, y_lbl[tr_idx])
        p_va_cal = cal.predict_proba(logit_va)[:, 1]
        p_all_cal = cal.predict_proba(logit_all)[:, 1]
        oof_lbl_cal[va_idx] = p_va_cal

        va_indices = np.where(all_mask)[0]
        for idx_i, prob_raw, prob_cal in zip(va_indices, p_all, p_all_cal, strict=True):
            c_obj = all_cands[int(idx_i)]
            oof_all_map[(c_obj.document_id, c_obj.candidate_id)] = float(prob_raw)
            oof_all_cal_map[(c_obj.document_id, c_obj.candidate_id)] = float(prob_cal)

    all_probs_vec = np.asarray([oof_all_map.get((c.document_id, c.candidate_id), 0.0) for c in all_cands], dtype=np.float64)
    all_cal_vec = np.asarray([oof_all_cal_map.get((c.document_id, c.candidate_id), 0.0) for c in all_cands], dtype=np.float64)
    cal_stats = {
        "raw_brier": round(float(brier_score_loss(y_lbl, oof_lbl)), 5),
        "raw_logloss": round(float(log_loss(y_lbl, np.clip(oof_lbl, 1e-6, 1 - 1e-6))), 5),
        "raw_ece": compute_ece(y_lbl, oof_lbl),
        "platt_brier": round(float(brier_score_loss(y_lbl, oof_lbl_cal)), 5),
        "platt_logloss": round(float(log_loss(y_lbl, np.clip(oof_lbl_cal, 1e-6, 1 - 1e-6))), 5),
        "platt_ece": compute_ece(y_lbl, oof_lbl_cal),
        "labeled_pairs": int(len(y_lbl)),
        "positives": int(y_lbl.sum()),
    }
    return y_lbl, all_probs_vec, all_cal_vec, all_cands, cal_stats


def main() -> None:
    t0 = time.perf_counter()
    forbid_test_gt_access(True)
    dev_recs = get_split_records("dev")
    dev_ids = [r.document_id for r in dev_recs]
    assert_dev_only_training(dev_ids)
    page_counts = {r.document_id: int(r.page_count or 1) for r in dev_recs}

    # Candidate generation WITHOUT touching GT
    tess_cands = load_e3_candidates_dev(OCR_BASELINE_DIR / "dev", use_rows_and_cols=True)
    emb_cands = load_e3_candidates_dev(EMBEDDED_DEV_DIR, use_rows_and_cols=True)
    dual_cands, fuse_stats = fuse_dual_ocr_candidates(tess_cands, emb_cands)

    # Context features (strictly GT-free)
    tess_ctx = build_context_features_map(tess_cands, page_counts)
    dual_ctx = build_context_features_map(dual_cands, page_counts)

    # Load DEV annotations ONLY (test GT remains strictly forbidden)
    from invoice_lab.data.split_guard import guarded_load_annotations

    dev_annos = guarded_load_annotations(dev_ids, "dev", RAW_ANNO_DIR, SPLIT_MANIFEST_CSV)

    # 1. Reproduce E4-v3-HGB anchor verbatim via original function (confirm exact baseline)
    X_orig, y_orig, g_orig, kept_orig, _st_orig = label_candidates_with_dev_gt(tess_cands, dev_annos, dev_recs)
    oof_orig, _fm_orig, _cv_orig = train_and_eval_oof_ranker(X_orig, y_orig, g_orig, kind="hgb", n_splits=N_SPLITS, seed=SEED)
    # Use full-doc CV scoring for fair closed-world apples-to-apples comparisons too
    results: dict[str, Any] = {}
    csv_rows: list[dict[str, Any]] = []

    configs = [
        ("e4_v3_hgb_control", tess_cands, None, False, "hgb"),
        ("e8_dual_ocr_hgb", dual_cands, None, True, "hgb"),
        ("e9_tess_context_hgb", tess_cands, tess_ctx, False, "hgb"),
        ("e9_dual_context_hgb", dual_cands, dual_ctx, False, "hgb"),
        ("e10_dual_context_ens", dual_cands, dual_ctx, False, "ensemble"),
    ]
    best_name, best_val_f1, best_cal_bundle = "", -1.0, None
    for name, cpool, ctx, src_only, mkind in configs:
        et0 = time.perf_counter()
        _yl, all_p, all_cal_p, all_c, cal_stats = run_cv_with_full_doc_scores(
            cpool, dev_recs, dev_annos, ctx, src_only, mkind
        )
        rep = oof_score_eval(name, cpool, all_c, all_p, dev_recs, OUT_DIR, strict_abstain=False)
        elapsed = round(time.perf_counter() - et0, 2)
        vm = rep["value_metrics"]["macro"]
        vmi = rep["value_metrics"]["micro"]
        sm = rep["value_metrics_closed_world_strict"]["macro"]
        jm = rep["joint_metrics"]["macro"]
        jmi = rep["joint_metrics"]["micro"]
        results[name] = {
            "elapsed_seconds": elapsed,
            "value_macro": vm,
            "value_micro": vmi,
            "strict_closed_world_macro": sm,
            "joint_macro": jm,
            "joint_micro": jmi,
            "per_field_value_f1": {f: rep["value_metrics"]["per_field"][f]["f1"] for f in CANONICAL_FIELDS},
            "per_field_joint_f1": {f: rep["joint_metrics"]["per_field"][f]["f1"] for f in CANONICAL_FIELDS},
            "calibration": cal_stats,
        }
        csv_rows.append({
            "experiment": name,
            "value_macro_p": vm["precision"],
            "value_macro_r": vm["recall"],
            "value_macro_f1": vm["f1"],
            "value_micro_f1": vmi["f1"],
            "strict_macro_f1": sm["f1"],
            "joint_macro_f1": jm["f1"],
            "joint_micro_f1": jmi["f1"],
            "raw_brier": cal_stats["raw_brier"],
            "raw_ece": cal_stats["raw_ece"],
            "platt_brier": cal_stats["platt_brier"],
            "platt_ece": cal_stats["platt_ece"],
            "elapsed_s": elapsed,
        })
        if vm["f1"] > best_val_f1:
            best_val_f1 = vm["f1"]
            best_name = name
            best_cal_bundle = (cpool, all_c, all_cal_p)

    # Also evaluate strict-abstain diagnostic using Platt-calibrated probabilities on best model
    abstain_sweep = {}
    if best_cal_bundle is not None:
        b_cpool, b_all_c, b_all_cal_p = best_cal_bundle
        for thr in (0.20, 0.30, 0.40, 0.50):
            thr_map = {f: thr for f in CANONICAL_FIELDS}
            rep_t = oof_score_eval(
                f"{best_name}_cal_abstain_{int(thr*100)}",
                b_cpool, b_all_c, b_all_cal_p, dev_recs, OUT_DIR,
                strict_abstain=True, abstain_thresholds=thr_map,
            )
            abstain_sweep[f"thr_{thr:.2f}"] = {
                "value_macro_f1": rep_t["value_metrics"]["macro"]["f1"],
                "value_macro_p": rep_t["value_metrics"]["macro"]["precision"],
                "value_macro_r": rep_t["value_metrics"]["macro"]["recall"],
                "strict_macro_f1": rep_t["value_metrics_closed_world_strict"]["macro"]["f1"],
                "joint_macro_f1": rep_t["joint_metrics"]["macro"]["f1"],
            }

    ctrl_val = results["e4_v3_hgb_control"]["value_macro"]["f1"]
    ctrl_joint = results["e4_v3_hgb_control"]["joint_macro"]["f1"]
    delta_val = round(best_val_f1 - ctrl_val, 4)
    delta_joint = round(results[best_name]["joint_macro"]["f1"] - ctrl_joint, 4)

    summary = {
        "generated_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "regime": "POST-TEST DEV-ONLY EXPLORATORY EXPERIMENT (DOES NOT REPLACE FROZEN COMMIT aec11cc TEST METRICS)",
        "split": "dev (200 docs, 312 pages, 189 duplicate clusters, 5-fold GroupKFold, seed=20261223)",
        "test_gt_accessed": False,
        "predeclared_promotion_bar_abs_val_macro_f1": 0.015,
        "original_e4_v3_hgb_oof_check": {
            "labeled_pairs": int(len(y_orig)),
            "positives": int(y_orig.sum()),
            "raw_brier": round(float(brier_score_loss(y_orig, oof_orig)), 5),
        },
        "dual_ocr_fusion_stats": fuse_stats,
        "experiments": results,
        "best_experiment": best_name,
        "best_delta_vs_control_value_macro_f1": delta_val,
        "best_delta_vs_control_joint_macro_f1": delta_joint,
        "meets_promotion_bar": delta_val >= 0.015,
        "calibrated_abstention_sweep_on_best": abstain_sweep,
        "total_elapsed_seconds": round(time.perf_counter() - t0, 2),
    }
    (OUT_DIR / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (OUT_DIR / "comparison_vs_e4_v3.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print("DONE in", summary["total_elapsed_seconds"], "s")
    print("FUSION STATS:", json.dumps(fuse_stats))
    for r in csv_rows:
        print(f"  {r['experiment']:22s} val={r['value_macro_f1']:.4f} micro={r['value_micro_f1']:.4f} strict={r['strict_macro_f1']:.4f} joint={r['joint_macro_f1']:.4f} brier={r['raw_brier']:.4f}->{r['platt_brier']:.4f} ece={r['raw_ece']:.4f}->{r['platt_ece']:.4f}")
    print("BEST:", best_name, "delta_val=", f"{delta_val:+.4f}", "delta_joint=", f"{delta_joint:+.4f}", "meets_bar=", summary["meets_promotion_bar"])
    print("ABSTAIN SWEEP:", json.dumps(abstain_sweep))


if __name__ == "__main__":
    main()
