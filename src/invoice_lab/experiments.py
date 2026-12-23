"""Controlled development-only experiment suite (E0–E5, tabular rankers, preprocessing ablation).

Strict leakage rule:
- Every function asserts `dev`-only document IDs via `assert_dev_only_training`.
- Zero access to test documents or test annotations.
"""

from __future__ import annotations

import collections
import json
import pathlib
import time
from typing import Any

import numpy as np

from invoice_lab.config import (
    CONFIGS_DIR,
    OCR_BASELINE_DIR,
    PROJECT_ROOT,
    RAW_ANNO_DIR,
    REPORTS_DIR,
    SPLIT_MANIFEST_CSV,
    git_commit_hash,
    utc_now_iso,
)
from invoice_lab.data.split_guard import (
    assert_dev_only_training,
    get_split_records,
    guarded_load_annotations,
)
from invoice_lab.evaluation.scorer import (
    score_predictions,
    write_comparison_csv,
    write_disagreements_csv,
)
from invoice_lab.extraction.candidates import (
    FieldCandidate,
    extract_candidates_spatial,
)
from invoice_lab.extraction.field_resolver import resolve_document_fields
from invoice_lab.layout.grouping import build_page_layout
from invoice_lab.ocr.tesseract_engine import load_ocr_words_from_meta
from invoice_lab.proposals.builder import resolved_to_proposals
from invoice_lab.reranking.tabular_ranker import (
    candidate_to_vector,
    label_candidates_with_dev_gt,
    save_ranker,
    train_and_eval_oof_ranker,
)


def load_e3_candidates_dev(
    ocr_dev_dir: pathlib.Path,
    use_rows_and_cols: bool = True,
) -> dict[str, list[FieldCandidate]]:
    dev_recs = get_split_records("dev")
    dev_ids = [r.document_id for r in dev_recs]
    assert_dev_only_training(dev_ids)
    out: dict[str, list[FieldCandidate]] = {}
    for doc_id in dev_ids:
        ometa_p = ocr_dev_dir / doc_id / "ocr_meta.json"
        if not ometa_p.exists():
            out[doc_id] = []
            continue
        ometa = json.loads(ometa_p.read_text(encoding="utf-8"))
        words_by_page = load_ocr_words_from_meta(ometa_p, PROJECT_ROOT)
        page_dims = {
            int(p["page"]): (int(p["page_width"]), int(p["page_height"]))
            for p in ometa.get("pages", [])
            if not p.get("error")
        }
        cands: list[FieldCandidate] = []
        for pnum in sorted(words_by_page.keys()):
            if pnum not in page_dims:
                continue
            pw, ph = page_dims[pnum]
            layout = build_page_layout(doc_id, pnum, pw, ph, words_by_page[pnum])
            cands.extend(extract_candidates_spatial(layout, use_rows_and_cols=use_rows_and_cols))
        out[doc_id] = cands
    return out


def score_in_memory_dev_candidates(
    system_name: str,
    cands_by_doc: dict[str, list[FieldCandidate]],
    out_dir: pathlib.Path,
    confidence_type: str = "heuristic",
    strict_abstain: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    dev_recs = get_split_records("dev")
    dev_ids = [r.document_id for r in dev_recs]
    assert_dev_only_training(dev_ids)
    out_dir.mkdir(parents=True, exist_ok=True)
    ext_p = out_dir / f"dev_{system_name}.jsonl"
    prop_p = out_dir / f"dev_{system_name}_proposals.jsonl"
    ext_lines: list[str] = []
    prop_lines: list[str] = []
    for doc_id in sorted(dev_ids):
        rec, resolved = resolve_document_fields(
            doc_id,
            cands_by_doc.get(doc_id, []),
            strict_abstain=strict_abstain,
        )
        ext_lines.append(json.dumps(rec, ensure_ascii=False))
        for pr in resolved_to_proposals(resolved, confidence_type=confidence_type):
            prop_lines.append(json.dumps(pr, ensure_ascii=False))
    ext_p.write_text("\n".join(ext_lines) + "\n", encoding="utf-8")
    prop_p.write_text(("\n".join(prop_lines) + "\n") if prop_lines else "", encoding="utf-8")
    rep, dis = score_predictions(
        split="dev",
        system_name=system_name,
        extraction_jsonl=ext_p,
        proposals_jsonl=prop_p,
        anno_dir=RAW_ANNO_DIR,
        split_records=dev_recs,
        manifest_csv_path=SPLIT_MANIFEST_CSV,
    )
    (out_dir / f"dev_{system_name}_metrics.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    write_disagreements_csv(dis, out_dir / f"dev_{system_name}_disagreements.csv")
    return rep, dis


def run_ocr_only_stats_dev(ocr_dev_dir: pathlib.Path) -> dict[str, Any]:
    """E0: OCR-only diagnostics (word counts, confidence stats, GT value substring recall in raw OCR)."""
    from invoice_lab.config import CANONICAL_FIELDS
    from invoice_lab.extraction.normalization import canonical_compare_key

    dev_recs = get_split_records("dev")
    dev_ids = [r.document_id for r in dev_recs]
    assert_dev_only_training(dev_ids)
    annos = guarded_load_annotations(dev_ids, "dev", RAW_ANNO_DIR, SPLIT_MANIFEST_CSV)

    word_counts = []
    confs = []
    empty_pages = 0
    total_pages = 0
    # Upper-bound substring recall of GT values inside raw page-1 OCR text.
    gt_refs = {f: 0 for f in CANONICAL_FIELDS}
    gt_raw_hits = {f: 0 for f in CANONICAL_FIELDS}
    gt_alnum_hits = {f: 0 for f in CANONICAL_FIELDS}

    for doc_id in dev_ids:
        ometa_p = ocr_dev_dir / doc_id / "ocr_meta.json"
        if not ometa_p.exists():
            continue
        words_by_page = load_ocr_words_from_meta(ometa_p, PROJECT_ROOT)
        for _pnum, ws in words_by_page.items():
            total_pages += 1
            word_counts.append(len(ws))
            if not ws:
                empty_pages += 1
            confs.extend([w.confidence for w in ws if w.confidence is not None])
        p1_words = words_by_page.get(1, [])
        p1_txt = " ".join(w.text for w in p1_words).upper()
        p1_alnum = "".join(ch for ch in p1_txt if ch.isalnum())
        ann_by_f = annos[doc_id].by_field()
        for f, occs in ann_by_f.items():
            g0 = occs[0]
            gt_refs[f] += 1
            g_str = g0.value_text.strip().upper()
            g_key = str(canonical_compare_key(f, g0.value_text) or "").upper()
            g_alnum = "".join(ch for ch in g_str if ch.isalnum())
            if (g_str and g_str in p1_txt) or (g_key and g_key in p1_txt):
                gt_raw_hits[f] += 1
            if g_alnum and g_alnum in p1_alnum:
                gt_alnum_hits[f] += 1

    return {
        "ocr_dir": str(ocr_dev_dir.relative_to(PROJECT_ROOT).as_posix()) if ocr_dev_dir.is_relative_to(PROJECT_ROOT) else str(ocr_dev_dir),
        "docs": len(dev_ids),
        "total_pages": total_pages,
        "empty_pages": empty_pages,
        "mean_words_per_page": round(float(np.mean(word_counts)), 2) if word_counts else 0.0,
        "median_words_per_page": round(float(np.median(word_counts)), 2) if word_counts else 0.0,
        "mean_word_conf": round(float(np.mean(confs)), 2) if confs else None,
        "median_word_conf": round(float(np.median(confs)), 2) if confs else None,
        "page1_gt_substring_recall_upper_bound": {
            f: {
                "refs": gt_refs[f],
                "exact_hits": gt_raw_hits[f],
                "alnum_hits": gt_alnum_hits[f],
                "exact_rate": round(gt_raw_hits[f] / max(gt_refs[f], 1), 4),
                "alnum_rate": round(gt_alnum_hits[f] / max(gt_refs[f], 1), 4),
            }
            for f in CANONICAL_FIELDS
        },
    }


def run_tabular_ranker_ablation_dev(
    ocr_dev_dir: pathlib.Path,
    out_dir: pathlib.Path,
    seed: int = 20261223,
) -> dict[str, Any]:
    """E4: GroupKFold(5) CV comparing LogisticRegression and HistGradientBoosting over E3 candidates."""
    dev_recs = get_split_records("dev")
    dev_ids = [r.document_id for r in dev_recs]
    assert_dev_only_training(dev_ids)
    dev_annos = guarded_load_annotations(dev_ids, "dev", RAW_ANNO_DIR, SPLIT_MANIFEST_CSV)

    cands_by_doc = load_e3_candidates_dev(ocr_dev_dir, use_rows_and_cols=True)
    X, y, groups, kept_cands, pair_stats = label_candidates_with_dev_gt(
        cands_by_doc, dev_annos, dev_recs
    )

    results: dict[str, Any] = {
        "generated_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "ocr_dir": str(ocr_dev_dir.relative_to(PROJECT_ROOT).as_posix()) if ocr_dev_dir.is_relative_to(PROJECT_ROOT) else str(ocr_dev_dir),
        "pair_stats": pair_stats,
        "total_labeled_pairs": int(len(y)),
        "unique_groups": int(len(set(groups))),
        "models": {},
    }

    for kind in ("logreg", "hgb"):
        t0 = time.perf_counter()
        oof, final_model, cv_meta = train_and_eval_oof_ranker(X, y, groups, kind=kind, n_splits=5, seed=seed)
        elapsed = round(time.perf_counter() - t0, 3)

        # Build OOF-scored candidate dict without mutating original candidate scores.
        # For unannotated candidate spans (skipped during training), use full-model prediction?
        # No — strict leakage-free: fit a quick mapping from doc_id -> fold model? Even simpler:
        # for scoring annotated fields ONLY (value_metrics), OOF predictions cover 100% of annotated field candidates!
        oof_score_map: dict[str, float] = {
            c.candidate_id: float(p) for c, p in zip(kept_cands, oof, strict=True)
        }
        # For unannotated candidate fields only (so strict closed-world FP stays realistic), use full model?
        # Better: clone candidates and score missing ones with full model, flagging clearly.
        oof_cands_by_doc: dict[str, list[FieldCandidate]] = collections.defaultdict(list)
        all_missing: list[FieldCandidate] = []
        for did, clist in cands_by_doc.items():
            for c in clist:
                clone = FieldCandidate(**{**c.__dict__, "features": dict(c.features)})
                if c.candidate_id in oof_score_map:
                    clone.score = oof_score_map[c.candidate_id]
                    clone.score_type = "ml_oof_uncalibrated"
                    clone.rule_or_model_version = f"{c.rule_or_model_version}+{kind}_oof"
                else:
                    all_missing.append(clone)
                oof_cands_by_doc[did].append(clone)
        if all_missing:
            Xm = np.asarray([candidate_to_vector(c) for c in all_missing], dtype=np.float32)
            pm = final_model.predict_proba(Xm)[:, 1]
            for c, prob in zip(all_missing, pm, strict=True):
                c.score = float(prob)
                c.score_type = "ml_oof_uncalibrated"
                c.rule_or_model_version = f"{c.rule_or_model_version}+{kind}_full_unann"

        rep, _dis = score_in_memory_dev_candidates(
            system_name=f"e4_{kind}_oof",
            cands_by_doc=oof_cands_by_doc,
            out_dir=out_dir,
            confidence_type="ml_uncalibrated",
        )
        # Save model artifact for potential freeze.
        model_p = CONFIGS_DIR / f"ranker_{kind}.pkl"
        n_params = int(X.shape[1] + 1) if kind == "logreg" else "hgb_160_trees_depth4"
        save_ranker(
            final_model,
            model_p,
            {
                "kind": kind,
                "parameter_count": n_params,
                "license": "BSD-3-Clause (scikit-learn)",
                "train_docs": len(dev_ids),
                "cv": cv_meta,
                "elapsed_seconds": elapsed,
            },
        )
        results["models"][kind] = {
            "elapsed_seconds": elapsed,
            "model_path": str(model_p.relative_to(PROJECT_ROOT).as_posix()),
            "value_macro": rep["value_metrics"]["macro"],
            "value_strict_macro": rep["value_metrics_closed_world_strict"]["macro"],
            "joint_macro": rep["joint_metrics"]["macro"],
            "loc_macro": rep["localization_metrics"]["macro"],
            "value_per_field_f1": {f: rep["value_metrics"]["per_field"][f]["f1"] for f in rep["value_metrics"]["per_field"]},
            "joint_per_field_f1": {f: rep["joint_metrics"]["per_field"][f]["f1"] for f in rep["joint_metrics"]["per_field"]},
            "cv": cv_meta,
        }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "e4_tabular_ranker_ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def run_dev_core_ablations() -> dict[str, Any]:
    """Run E0, E1 (baseline), E2 (lines), E3 (rows+cols), E4 (LogReg/HGB) on all 200 dev docs."""
    from invoice_lab.pipeline import run_predict_split

    out_dir = REPORTS_DIR / "development" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)

    # E0 OCR-only upper bound.
    e0 = run_ocr_only_stats_dev(OCR_BASELINE_DIR / "dev")
    (out_dir / "e0_ocr_only_stats.json").write_text(json.dumps(e0, indent=2), encoding="utf-8")

    # E1 Frozen baseline via official pipeline.
    run_predict_split(split="dev", system="baseline", overwrite=True)
    dev_recs = get_split_records("dev")
    from invoice_lab.config import EXTRACTIONS_DIR, PROPOSALS_DIR

    rep_e1, dis_e1 = score_predictions(
        split="dev",
        system_name="e1_baseline_tesseract",
        extraction_jsonl=EXTRACTIONS_DIR / "dev_baseline.jsonl",
        proposals_jsonl=PROPOSALS_DIR / "dev_baseline.jsonl",
        anno_dir=RAW_ANNO_DIR,
        split_records=dev_recs,
        status_sidecar_path=CONFIGS_DIR / "dev_baseline_status.json",
        manifest_csv_path=SPLIT_MANIFEST_CSV,
    )
    (out_dir / "dev_e1_baseline_metrics.json").write_text(json.dumps(rep_e1, indent=2), encoding="utf-8")
    write_disagreements_csv(dis_e1, out_dir / "dev_e1_baseline_disagreements.csv")

    # E2 Lines only.
    cands_e2 = load_e3_candidates_dev(OCR_BASELINE_DIR / "dev", use_rows_and_cols=False)
    rep_e2, _ = score_in_memory_dev_candidates("e2_spatial_lines", cands_e2, out_dir)

    # E3 Rows + cols + guards + footer zone.
    cands_e3 = load_e3_candidates_dev(OCR_BASELINE_DIR / "dev", use_rows_and_cols=True)
    rep_e3, _ = score_in_memory_dev_candidates("e3_spatial_rows", cands_e3, out_dir)

    # E4 Tabular rankers (OOF grouped CV).
    e4 = run_tabular_ranker_ablation_dev(OCR_BASELINE_DIR / "dev", out_dir)
    rep_lr = json.loads((out_dir / "dev_e4_logreg_oof_metrics.json").read_text(encoding="utf-8"))
    rep_hgb = json.loads((out_dir / "dev_e4_hgb_oof_metrics.json").read_text(encoding="utf-8"))

    write_comparison_csv(
        [rep_e1, rep_e2, rep_e3, rep_lr, rep_hgb],
        out_dir / "dev_core_ablation_comparison.csv",
    )
    summary = {
        "e0": e0["page1_gt_substring_recall_upper_bound"],
        "e1_baseline": {"value_macro": rep_e1["value_metrics"]["macro"], "joint_macro": rep_e1["joint_metrics"]["macro"]},
        "e2_spatial_lines": {"value_macro": rep_e2["value_metrics"]["macro"], "joint_macro": rep_e2["joint_metrics"]["macro"]},
        "e3_spatial_rows": {"value_macro": rep_e3["value_metrics"]["macro"], "joint_macro": rep_e3["joint_metrics"]["macro"]},
        "e4_logreg_oof": e4["models"]["logreg"]["value_macro"],
        "e4_logreg_oof_joint": e4["models"]["logreg"]["joint_macro"],
        "e4_hgb_oof": e4["models"]["hgb"]["value_macro"],
        "e4_hgb_oof_joint": e4["models"]["hgb"]["joint_macro"],
    }
    (out_dir / "dev_core_ablation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
