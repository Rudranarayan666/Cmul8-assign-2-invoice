"""Offline scoring package for value-only, localization, joint (IoU>=0.50), and candidate recall.

Key design guarantees:
- Independent of OCR/inference: reads frozen predictions + GT + split manifest only.
- Uses `scipy.optimize.linear_sum_assignment` for one-to-one bipartite matching when multiple
  occurrences/predictions exist (never double-counts a single GT box or prediction).
- Scales GT bboxes from raw INV-CDIP `image_dims` ([H, W, C]) to proposal `page_width`/`page_height`
  before computing IoU.
- Separates explicitly absent vs unannotated/unknown vs model abstention vs processing failure.
  In INV-CDIP, absent field keys do NOT guarantee the field is absent on page 1 or pages >= 2;
  therefore:
    - Annotated field with non-null GT -> scored (TP if exact match, FN if missed/null, FP+FN if wrong value).
    - Unannotated field key in GT JSON -> tracked as `unannotated_in_gt` (reported separately; also reports
      strict `prediction_on_unannotated` count without falsely treating unannotated pages as proven negatives).
      Wait: both `value_metrics` (recall-fair + precision-strict where non-null pred on unannotated counts as FP
      under closed-world protocol) are explicitly documented & reported side by side!
"""

from __future__ import annotations

import collections
import csv
import json
import pathlib
from typing import Any

import numpy as np
from rapidfuzz import fuzz
from scipy.optimize import linear_sum_assignment

from invoice_lab.config import (
    CANONICAL_FIELDS,
    git_commit_hash,
    sha256_file,
    utc_now_iso,
)
from invoice_lab.data.annotation_parser import AnnotationOccurrence, DocumentAnnotation
from invoice_lab.data.split_guard import (
    SplitRecord,
    assert_ids_in_split,
    guarded_load_annotations,
)
from invoice_lab.extraction.normalization import canonical_compare_key
from invoice_lab.layout.geometry import bbox_iou, scale_bbox

SCORING_VERSION = "scorer_v1"
DEFAULT_IOU_THRESHOLD = 0.50


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def _gt_bbox_in_pred_frame(occ: AnnotationOccurrence, dst_w: int, dst_h: int) -> list[float]:
    return scale_bbox(
        occ.value_bbox.as_list(),
        occ.annotation_image_width,
        occ.annotation_image_height,
        dst_w,
        dst_h,
    )


def _match_occurrences(
    gt_occs: list[AnnotationOccurrence],
    preds: list[dict[str, Any]],
    field: str,
    iou_threshold: float,
    mode: str,  # "value" | "loc" | "joint"
) -> tuple[list[tuple[int, int, float]], list[int], list[int]]:
    """Optimal one-to-one matching between GT occurrences and candidate/proposal predictions."""
    if not gt_occs or not preds:
        return [], list(range(len(gt_occs))), list(range(len(preds)))

    n_gt, n_pr = len(gt_occs), len(preds)
    # Build cost matrix (negative weight) with large positive penalty for invalid pairings.
    INVALID = 1e6
    cost = np.full((n_gt, n_pr), INVALID, dtype=np.float64)
    ious = np.zeros((n_gt, n_pr), dtype=np.float64)

    for i, g in enumerate(gt_occs):
        g_key = canonical_compare_key(field, g.value_text)
        for j, p in enumerate(preds):
            p_raw = p.get("normalized_value") or p.get("raw_value")
            p_key = canonical_compare_key(field, p_raw)
            same_val = (g_key is not None and p_key is not None and g_key == p_key)
            same_page = int(p.get("page", -1)) == int(g.page)
            pw = int(p.get("page_width", g.annotation_image_width))
            ph = int(p.get("page_height", g.annotation_image_height))
            g_box = _gt_bbox_in_pred_frame(g, pw, ph)
            p_box = p.get("bbox")
            iou = bbox_iou(g_box, p_box) if (same_page and p_box and len(p_box) == 4) else 0.0
            ious[i, j] = iou

            if mode == "value":
                if same_val:
                    # Prefer higher IoU and page agreement as tie-breaker.
                    cost[i, j] = -(1.0 + 0.1 * (1.0 if same_page else 0.0) + 0.05 * iou)
            elif mode == "loc":
                if same_page and iou >= iou_threshold:
                    cost[i, j] = -(1.0 + iou + (0.1 if same_val else 0.0))
            elif mode == "joint":
                if same_val and same_page and iou >= iou_threshold:
                    cost[i, j] = -(1.0 + iou)
            else:
                raise ValueError(mode)

    # Pad matrix with dummy unmatched slots so invalid pairs are never forced.
    # For linear_sum_assignment on rectangular matrix, replace INVALID with 0 and reject unmatched.
    safe_cost = np.where(cost < INVALID / 2, cost, 0.0)
    ri, ci = linear_sum_assignment(safe_cost)
    matched: list[tuple[int, int, float]] = []
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    for i, j in zip(ri, ci, strict=True):
        if cost[i, j] < INVALID / 2:
            matched.append((int(i), int(j), float(ious[i, j])))
            matched_g.add(int(i))
            matched_p.add(int(j))
    unmatched_g = [i for i in range(n_gt) if i not in matched_g]
    unmatched_p = [j for j in range(n_pr) if j not in matched_p]
    return matched, unmatched_g, unmatched_p


def _classify_error(
    field: str,
    gt_occs: list[AnnotationOccurrence],
    pred_val: str | None,
    selected_prop: dict[str, Any] | None,
    all_field_props: list[dict[str, Any]],
    all_doc_props: list[dict[str, Any]],
    doc_failed: bool,
) -> str:
    if doc_failed:
        return "doc_processing_failure"
    if not gt_occs:
        return "unknown_unannotated_gt" if pred_val is not None else "both_absent_or_unannotated"

    g = gt_occs[0]
    g_key = canonical_compare_key(field, g.value_text)
    p_key = canonical_compare_key(field, pred_val)

    if pred_val is None:
        # Check if candidate existed but abstained vs completely missing.
        if any(canonical_compare_key(field, c.get("normalized_value") or c.get("raw_value")) == g_key for c in all_field_props):
            return "abstained_despite_valid_candidate"
        return "missing_candidate"

    if g_key == p_key:
        if selected_prop is None:
            return "exact_match_no_prop"
        if int(selected_prop.get("page", -1)) != g.page:
            return "wrong_page"
        pw = int(selected_prop.get("page_width", g.annotation_image_width))
        ph = int(selected_prop.get("page_height", g.annotation_image_height))
        iou = bbox_iou(_gt_bbox_in_pred_frame(g, pw, ph), selected_prop.get("bbox", [0, 0, 0, 0]))
        if iou < DEFAULT_IOU_THRESHOLD:
            return "wrong_bbox"
        return "exact_joint_match"

    # Check if correct value existed among OTHER candidates of this field (ranking error!).
    if any(canonical_compare_key(field, c.get("normalized_value") or c.get("raw_value")) == g_key for c in all_field_props):
        if selected_prop and int(selected_prop.get("page", -1)) != g.page:
            return "multipage_aggregation_error"
        return "wrong_nearby_candidate"

    # Check if GT value was extracted under a DIFFERENT field (wrong field selected!).
    for c in all_doc_props:
        if c.get("field") != field:
            ck = canonical_compare_key(c.get("field", field), c.get("normalized_value") or c.get("raw_value"))
            if ck == g_key:
                return "wrong_field_selected"

    # Check repeated amount ambiguity (monetary fields with different amount nearby).
    if field in ("amount_due", "total_amount", "total_tax"):
        raw_clean = pred_val.replace(",", "").replace("$", "")
        gt_clean = g.value_text.replace(",", "").replace("$", "")
        if fuzz.ratio(raw_clean, gt_clean) >= 75:
            return "ocr_char_error"
        return "repeated_amount_ambiguity"

    if field in ("invoice_date", "due_date"):
        # Check same digits different order (DD/MM vs MM/DD).
        import re
        p_dig = sorted(re.findall(r"\d+", pred_val))
        g_dig = sorted(re.findall(r"\d+", g.value_text))
        if p_dig == g_dig and p_dig:
            return "wrong_date_interpretation"
        if fuzz.ratio(pred_val, g.value_text) >= 65:
            return "ocr_char_error"
        return "wrong_nearby_candidate"

    # Identifier fields: fuzzy similarity distinguishes OCR char errors from wrong ID picked.
    if fuzz.ratio(str(p_key or ""), str(g_key or "")) >= 60:
        return "ocr_char_error"
    return "wrong_nearby_candidate"


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def score_predictions(
    split: str,
    system_name: str,
    extraction_jsonl: pathlib.Path,
    proposals_jsonl: pathlib.Path,
    anno_dir: pathlib.Path,
    split_records: list[SplitRecord],
    status_sidecar_path: pathlib.Path | None = None,
    iou_threshold: float = DEFAULT_IOU_THRESHOLD,
    manifest_csv_path: pathlib.Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score frozen extraction + proposal files against ground truth."""
    doc_ids = [r.document_id for r in split_records]
    assert_ids_in_split(doc_ids, split, manifest_csv_path)
    split_map = {r.document_id: r for r in split_records}

    ext_rows = load_jsonl(extraction_jsonl)
    ext_by_id = {r["id"]: r for r in ext_rows}
    missing_preds = sorted(set(doc_ids) - set(ext_by_id.keys()))
    if missing_preds:
        raise ValueError(f"Extraction JSONL missing {len(missing_preds)} {split} IDs (e.g. {missing_preds[:5]})")

    props_rows = load_jsonl(proposals_jsonl)
    props_by_doc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for pr in props_rows:
        props_by_doc[pr["document_id"]].append(pr)

    failed_ids: set[str] = set()
    runtime_info: dict[str, Any] = {}
    if status_sidecar_path and status_sidecar_path.exists():
        side = json.loads(status_sidecar_path.read_text(encoding="utf-8"))
        failed_ids = set(side.get("failed_document_ids", []))
        runtime_info = side.get("runtime", {})

    # Load ground truth strictly via guarded loader.
    annotations: dict[str, DocumentAnnotation] = guarded_load_annotations(
        doc_ids, split, anno_dir, manifest_csv_path
    )

    val_counts = {f: {"tp": 0, "fp": 0, "fn": 0, "gt_refs": 0, "pred_non_null": 0, "pred_null": 0, "unannotated_gt_docs": 0, "pred_on_unannotated": 0} for f in CANONICAL_FIELDS}
    # Strict closed-world FP count (also counting predictions on unannotated fields as FP for transparency).
    val_strict_fp = {f: 0 for f in CANONICAL_FIELDS}
    loc_counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in CANONICAL_FIELDS}
    joint_counts = {f: {"tp": 0, "fp": 0, "fn": 0} for f in CANONICAL_FIELDS}
    page_correct = {f: {"correct": 0, "total": 0} for f in CANONICAL_FIELDS}
    iou_values: dict[str, list[float]] = {f: [] for f in CANONICAL_FIELDS}
    cand_recall = {f: {"refs": 0, "hit@1": 0, "hit@3": 0, "hit@5": 0, "hit@10": 0, "box_hit@10": 0} for f in CANONICAL_FIELDS}
    error_taxonomy: collections.Counter[str] = collections.Counter()
    error_by_field: dict[str, collections.Counter[str]] = {f: collections.Counter() for f in CANONICAL_FIELDS}
    disagreements: list[dict[str, Any]] = []

    # Group breakdown accumulators (joint TP/FP/FN and value TP/FP/FN per stratum).
    by_layout: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"docs": 0, "v_tp": 0, "v_fp": 0, "v_fn": 0, "j_tp": 0, "j_fp": 0, "j_fn": 0})
    by_scan: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"docs": 0, "v_tp": 0, "v_fp": 0, "v_fn": 0, "j_tp": 0, "j_fp": 0, "j_fn": 0})
    by_pages: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"docs": 0, "v_tp": 0, "v_fp": 0, "v_fn": 0, "j_tp": 0, "j_fp": 0, "j_fn": 0})

    for doc_id in sorted(doc_ids):
        sr = split_map[doc_id]
        ann = annotations[doc_id]
        ann_by_field = ann.by_field()
        ext = ext_by_id[doc_id]
        doc_props = props_by_doc.get(doc_id, [])
        doc_failed = doc_id in failed_ids

        lay_k = sr.layout_group
        scan_k = sr.scan_quality_group
        pg_k = "1_page" if (sr.page_count or 1) == 1 else "multi_page"
        by_layout[lay_k]["docs"] += 1
        by_scan[scan_k]["docs"] += 1
        by_pages[pg_k]["docs"] += 1

        for field in CANONICAL_FIELDS:
            gt_occs = ann_by_field.get(field, [])
            pred_val = ext["fields"].get(field)
            field_props = sorted(
                [p for p in doc_props if p.get("field") == field],
                key=lambda p: (int(p.get("proposal_rank", 9999)), -float(p.get("candidate_score", 0.0))),
            )
            selected_props = [p for p in field_props if p.get("selected_for_document")]
            if not selected_props and pred_val is not None and field_props:
                # Fallback if baseline proposals omitted selected_for_document flag.
                selected_props = [field_props[0]]
            selected_prop = selected_props[0] if selected_props else None

            vc = val_counts[field]
            vc["gt_refs"] += len(gt_occs)
            if pred_val is None:
                vc["pred_null"] += 1
            else:
                vc["pred_non_null"] += 1

            # Build prediction list for bipartite matching (document-level single extraction + box).
            pred_items: list[dict[str, Any]] = []
            if pred_val is not None:
                if selected_prop is not None:
                    item = dict(selected_prop)
                    item["normalized_value"] = pred_val
                    pred_items.append(item)
                else:
                    pred_items.append({"normalized_value": pred_val, "raw_value": pred_val, "page": -1, "bbox": None})

            if not gt_occs:
                vc["unannotated_gt_docs"] += 1
                if pred_val is not None:
                    vc["pred_on_unannotated"] += 1
                    val_strict_fp[field] += 1
                err_cat = _classify_error(field, gt_occs, pred_val, selected_prop, field_props, doc_props, doc_failed)
                if pred_val is not None:
                    disagreements.append(
                        {
                            "document_id": doc_id,
                            "field": field,
                            "page_gt": "",
                            "page_pred": selected_prop.get("page", "") if selected_prop else "",
                            "gt_value": "",
                            "gt_status": "unannotated_in_inv_cdip",
                            "pred_value": pred_val,
                            "iou": "",
                            "error_category": err_cat,
                            "evidence_text": selected_prop.get("evidence_text", "") if selected_prop else "",
                            "pred_bbox": json.dumps(selected_prop.get("bbox")) if selected_prop else "",
                            "gt_bbox_scaled": "",
                        }
                    )
                continue

            # Value-only matching (annotated GT occurrences).
            vm, v_ug, v_up = _match_occurrences(gt_occs, pred_items, field, iou_threshold, mode="value")
            tp_v, fp_v, fn_v = len(vm), len(v_up), len(v_ug)
            vc["tp"] += tp_v
            vc["fp"] += fp_v
            vc["fn"] += fn_v
            val_strict_fp[field] += fp_v

            # Localization-only matching.
            lm, l_ug, l_up = _match_occurrences(gt_occs, pred_items, field, iou_threshold, mode="loc")
            loc_counts[field]["tp"] += len(lm)
            loc_counts[field]["fp"] += len(l_up)
            loc_counts[field]["fn"] += len(l_ug)

            # Joint value + page + IoU >= 0.50 matching.
            jm, j_ug, j_up = _match_occurrences(gt_occs, pred_items, field, iou_threshold, mode="joint")
            tp_j, fp_j, fn_j = len(jm), len(j_up), len(j_ug)
            joint_counts[field]["tp"] += tp_j
            joint_counts[field]["fp"] += fp_j
            joint_counts[field]["fn"] += fn_j

            by_layout[lay_k]["v_tp"] += tp_v
            by_layout[lay_k]["v_fp"] += fp_v
            by_layout[lay_k]["v_fn"] += fn_v
            by_layout[lay_k]["j_tp"] += tp_j
            by_layout[lay_k]["j_fp"] += fp_j
            by_layout[lay_k]["j_fn"] += fn_j

            by_scan[scan_k]["v_tp"] += tp_v
            by_scan[scan_k]["v_fp"] += fp_v
            by_scan[scan_k]["v_fn"] += fn_v
            by_scan[scan_k]["j_tp"] += tp_j
            by_scan[scan_k]["j_fp"] += fp_j
            by_scan[scan_k]["j_fn"] += fn_j

            by_pages[pg_k]["v_tp"] += tp_v
            by_pages[pg_k]["v_fp"] += fp_v
            by_pages[pg_k]["v_fn"] += fn_v
            by_pages[pg_k]["j_tp"] += tp_j
            by_pages[pg_k]["j_fp"] += fp_j
            by_pages[pg_k]["j_fn"] += fn_j

            # Page rate + IoU distribution for primary GT vs selected pred.
            g0 = gt_occs[0]
            if selected_prop is not None and pred_val is not None:
                page_correct[field]["total"] += 1
                if int(selected_prop.get("page", -1)) == g0.page:
                    page_correct[field]["correct"] += 1
                    pw = int(selected_prop.get("page_width", g0.annotation_image_width))
                    ph = int(selected_prop.get("page_height", g0.annotation_image_height))
                    iou_val = bbox_iou(_gt_bbox_in_pred_frame(g0, pw, ph), selected_prop.get("bbox", [0, 0, 0, 0]))
                else:
                    iou_val = 0.0
                iou_values[field].append(iou_val)
            else:
                iou_val = None

            # Candidate retrieval recall@k (against primary GT occurrence).
            cr = cand_recall[field]
            cr["refs"] += 1
            g_key = canonical_compare_key(field, g0.value_text)
            for k in (1, 3, 5, 10):
                topk = field_props[:k]
                if any(canonical_compare_key(field, c.get("normalized_value") or c.get("raw_value")) == g_key for c in topk):
                    cr[f"hit@{k}"] += 1
            if any(
                int(c.get("page", -1)) == g0.page
                and bbox_iou(
                    _gt_bbox_in_pred_frame(
                        g0,
                        int(c.get("page_width", g0.annotation_image_width)),
                        int(c.get("page_height", g0.annotation_image_height)),
                    ),
                    c.get("bbox", [0, 0, 0, 0]),
                ) >= iou_threshold
                for c in field_props[:10]
            ):
                cr["box_hit@10"] += 1

            err_cat = _classify_error(field, gt_occs, pred_val, selected_prop, field_props, doc_props, doc_failed)
            error_taxonomy[err_cat] += 1
            error_by_field[field][err_cat] += 1
            if err_cat != "exact_joint_match":
                pw_s = int(selected_prop.get("page_width", g0.annotation_image_width)) if selected_prop else g0.annotation_image_width
                ph_s = int(selected_prop.get("page_height", g0.annotation_image_height)) if selected_prop else g0.annotation_image_height
                disagreements.append(
                    {
                        "document_id": doc_id,
                        "field": field,
                        "page_gt": g0.page,
                        "page_pred": selected_prop.get("page", "") if selected_prop else "",
                        "gt_value": g0.value_text,
                        "gt_status": "annotated",
                        "pred_value": "" if pred_val is None else pred_val,
                        "iou": "" if iou_val is None else round(iou_val, 4),
                        "error_category": err_cat,
                        "evidence_text": selected_prop.get("evidence_text", "") if selected_prop else "",
                        "pred_bbox": json.dumps(selected_prop.get("bbox")) if selected_prop else "",
                        "gt_bbox_scaled": json.dumps([round(x, 1) for x in _gt_bbox_in_pred_frame(g0, pw_s, ph_s)]),
                    }
                )

    # Assemble per-field + macro + micro summaries.
    value_per_field: dict[str, Any] = {}
    value_strict_per_field: dict[str, Any] = {}
    loc_per_field: dict[str, Any] = {}
    joint_per_field: dict[str, Any] = {}
    cand_recall_summary: dict[str, Any] = {}

    v_tot = [0, 0, 0]
    vs_tot = [0, 0, 0]
    l_tot = [0, 0, 0]
    j_tot = [0, 0, 0]

    for f in CANONICAL_FIELDS:
        vc = val_counts[f]
        m_v = _prf(vc["tp"], vc["fp"], vc["fn"])
        m_v.update(
            {
                "annotated_refs": vc["gt_refs"],
                "predictions_non_null": vc["pred_non_null"],
                "predictions_null_or_abstained": vc["pred_null"],
                "unannotated_gt_docs": vc["unannotated_gt_docs"],
                "predictions_on_unannotated": vc["pred_on_unannotated"],
            }
        )
        value_per_field[f] = m_v
        v_tot[0] += vc["tp"]
        v_tot[1] += vc["fp"]
        v_tot[2] += vc["fn"]

        m_vs = _prf(vc["tp"], val_strict_fp[f], vc["fn"])
        value_strict_per_field[f] = m_vs
        vs_tot[0] += vc["tp"]
        vs_tot[1] += val_strict_fp[f]
        vs_tot[2] += vc["fn"]

        lc = loc_counts[f]
        m_l = _prf(lc["tp"], lc["fp"], lc["fn"])
        l_tot[0] += lc["tp"]
        l_tot[1] += lc["fp"]
        l_tot[2] += lc["fn"]
        pc = page_correct[f]
        ivs = iou_values[f]
        m_l["correct_page_rate"] = round(pc["correct"] / pc["total"], 4) if pc["total"] else 0.0
        if ivs:
            arr = np.asarray(ivs, dtype=np.float64)
            m_l["iou_distribution"] = {
                "count": len(ivs),
                "mean": round(float(arr.mean()), 4),
                "median": round(float(np.median(arr)), 4),
                "p25": round(float(np.percentile(arr, 25)), 4),
                "p75": round(float(np.percentile(arr, 75)), 4),
                "pct_ge_050": round(float((arr >= iou_threshold).mean()), 4),
            }
        else:
            m_l["iou_distribution"] = {"count": 0, "mean": None, "median": None, "p25": None, "p75": None, "pct_ge_050": None}
        loc_per_field[f] = m_l

        jc = joint_counts[f]
        joint_per_field[f] = _prf(jc["tp"], jc["fp"], jc["fn"])
        j_tot[0] += jc["tp"]
        j_tot[1] += jc["fp"]
        j_tot[2] += jc["fn"]

        cr = cand_recall[f]
        refs = max(cr["refs"], 1)
        cand_recall_summary[f] = {
            "refs": cr["refs"],
            "recall@1": round(cr["hit@1"] / refs, 4),
            "recall@3": round(cr["hit@3"] / refs, 4),
            "recall@5": round(cr["hit@5"] / refs, 4),
            "recall@10": round(cr["hit@10"] / refs, 4),
            "box_iou050_recall@10": round(cr["box_hit@10"] / refs, 4),
        }

    def _macro(per_f: dict[str, dict[str, Any]]) -> dict[str, float]:
        n = len(CANONICAL_FIELDS)
        return {
            "precision": round(sum(per_f[f]["precision"] for f in CANONICAL_FIELDS) / n, 4),
            "recall": round(sum(per_f[f]["recall"] for f in CANONICAL_FIELDS) / n, 4),
            "f1": round(sum(per_f[f]["f1"] for f in CANONICAL_FIELDS) / n, 4),
        }

    def _fmt_breakdown(d: dict[str, dict[str, int]]) -> dict[str, Any]:
        out = {}
        for k, v in sorted(d.items()):
            out[k] = {
                "docs": v["docs"],
                "value": _prf(v["v_tp"], v["v_fp"], v["v_fn"]),
                "joint": _prf(v["j_tp"], v["j_fp"], v["j_fn"]),
            }
        return out

    manifest_sha = sha256_file(manifest_csv_path) if (manifest_csv_path and manifest_csv_path.exists()) else "unknown"
    report = {
        "split": split,
        "system": system_name,
        "scoring_version": SCORING_VERSION,
        "iou_threshold": iou_threshold,
        "generated_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "split_manifest_sha256": manifest_sha,
        "extraction_jsonl_sha256": sha256_file(extraction_jsonl),
        "proposals_jsonl_sha256": sha256_file(proposals_jsonl) if proposals_jsonl.exists() else None,
        "document_counts": {
            "attempted": len(doc_ids),
            "completed": len(doc_ids) - len(failed_ids & set(doc_ids)),
            "failed": len(failed_ids & set(doc_ids)),
            "scored": len(doc_ids),
        },
        "value_metrics": {
            "protocol": "annotated_fields_only (unannotated keys tracked separately, not assumed absent)",
            "per_field": value_per_field,
            "macro": _macro(value_per_field),
            "micro": _prf(*v_tot),
        },
        "value_metrics_closed_world_strict": {
            "protocol": "predictions_on_unannotated_keys_counted_as_fp",
            "per_field": value_strict_per_field,
            "macro": _macro(value_strict_per_field),
            "micro": _prf(*vs_tot),
        },
        "localization_metrics": {
            "per_field": loc_per_field,
            "macro": _macro(loc_per_field),
            "micro": _prf(*l_tot),
        },
        "joint_metrics": {
            "criterion": f"exact_normalized_value AND correct_page AND bbox_iou >= {iou_threshold:.2f}",
            "per_field": joint_per_field,
            "macro": _macro(joint_per_field),
            "micro": _prf(*j_tot),
        },
        "candidate_recall": cand_recall_summary,
        "error_taxonomy": {
            "overall": dict(error_taxonomy.most_common()),
            "by_field": {f: dict(error_by_field[f].most_common()) for f in CANONICAL_FIELDS},
        },
        "breakdowns": {
            "by_layout_group": _fmt_breakdown(by_layout),
            "by_scan_quality_group": _fmt_breakdown(by_scan),
            "by_page_count": _fmt_breakdown(by_pages),
        },
        "runtime": runtime_info,
        "notes": [
            "INV-CDIP annotations cover page 1 only and contain 1-6 annotated fields per doc; unannotated fields are not proven absent.",
            "Both annotated-only precision/F1 and strict closed-world precision/F1 (penalizing predictions on unannotated keys) are reported.",
            "One-to-one bipartite assignment (Hungarian algorithm) ensures repeated values are matched at most once.",
        ],
    }
    return report, disagreements


def write_disagreements_csv(rows: list[dict[str, Any]], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "document_id", "field", "page_gt", "page_pred", "gt_value", "gt_status",
        "pred_value", "iou", "error_category", "evidence_text", "pred_bbox", "gt_bbox_scaled",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def write_comparison_csv(reports: list[dict[str, Any]], out_path: pathlib.Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "system", "split", "field",
        "val_precision", "val_recall", "val_f1",
        "strict_val_precision", "strict_val_f1",
        "loc_f1", "joint_precision", "joint_recall", "joint_f1",
        "annotated_refs", "tp_val", "fp_val", "fn_val", "pred_null", "pred_on_unannotated",
        "cand_recall@1", "cand_recall@5", "cand_recall@10",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for rep in reports:
            for f in (*CANONICAL_FIELDS, "MACRO", "MICRO"):
                if f == "MACRO":
                    vm = rep["value_metrics"]["macro"]
                    vs = rep["value_metrics_closed_world_strict"]["macro"]
                    lm = rep["localization_metrics"]["macro"]
                    jm = rep["joint_metrics"]["macro"]
                    w.writerow({
                        "system": rep["system"], "split": rep["split"], "field": "MACRO",
                        "val_precision": vm["precision"], "val_recall": vm["recall"], "val_f1": vm["f1"],
                        "strict_val_precision": vs["precision"], "strict_val_f1": vs["f1"],
                        "loc_f1": lm["f1"],
                        "joint_precision": jm["precision"], "joint_recall": jm["recall"], "joint_f1": jm["f1"],
                    })
                elif f == "MICRO":
                    vm = rep["value_metrics"]["micro"]
                    vs = rep["value_metrics_closed_world_strict"]["micro"]
                    lm = rep["localization_metrics"]["micro"]
                    jm = rep["joint_metrics"]["micro"]
                    w.writerow({
                        "system": rep["system"], "split": rep["split"], "field": "MICRO",
                        "val_precision": vm["precision"], "val_recall": vm["recall"], "val_f1": vm["f1"],
                        "strict_val_precision": vs["precision"], "strict_val_f1": vs["f1"],
                        "loc_f1": lm["f1"],
                        "joint_precision": jm["precision"], "joint_recall": jm["recall"], "joint_f1": jm["f1"],
                        "tp_val": vm["tp"], "fp_val": vm["fp"], "fn_val": vm["fn"],
                    })
                else:
                    vm = rep["value_metrics"]["per_field"][f]
                    vs = rep["value_metrics_closed_world_strict"]["per_field"][f]
                    lm = rep["localization_metrics"]["per_field"][f]
                    jm = rep["joint_metrics"]["per_field"][f]
                    cr = rep["candidate_recall"][f]
                    w.writerow({
                        "system": rep["system"], "split": rep["split"], "field": f,
                        "val_precision": vm["precision"], "val_recall": vm["recall"], "val_f1": vm["f1"],
                        "strict_val_precision": vs["precision"], "strict_val_f1": vs["f1"],
                        "loc_f1": lm["f1"],
                        "joint_precision": jm["precision"], "joint_recall": jm["recall"], "joint_f1": jm["f1"],
                        "annotated_refs": vm["annotated_refs"], "tp_val": vm["tp"], "fp_val": vm["fp"], "fn_val": vm["fn"],
                        "pred_null": vm["predictions_null_or_abstained"], "pred_on_unannotated": vm["predictions_on_unannotated"],
                        "cand_recall@1": cr["recall@1"], "cand_recall@5": cr["recall@5"], "cand_recall@10": cr["recall@10"],
                    })
