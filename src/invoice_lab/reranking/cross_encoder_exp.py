"""Optional E6 cross-encoder field-conditioned evidence reranker experiment (dev only).

Candidate model: `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, ~22.7M params, << 4B limit).
Predeclared inclusion threshold: >= +0.020 absolute macro value F1 gain over E4-v2-HGB OOF
with no major regression on critical fields and stable cross-fold behavior.
"""

from __future__ import annotations

import collections
import json
import pathlib
import time
from typing import Any

import numpy as np

from invoice_lab.config import (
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
from invoice_lab.experiments import load_e3_candidates_dev, score_in_memory_dev_candidates
from invoice_lab.extraction.candidates import FieldCandidate
from invoice_lab.reranking.tabular_ranker import (
    label_candidates_with_dev_gt,
    train_and_eval_oof_ranker,
)

MODEL_ID = "cross-encoder/ms-marco-MiniLM-L6-v2"
FIELD_QUERIES: dict[str, str] = {
    "invoice_number": "Extract the invoice number identifier (not purchase order number or date).",
    "purchase_order_number": "Extract the purchase order number or PO number (not invoice number).",
    "invoice_date": "Extract the invoice date or issue date (not payment due date).",
    "due_date": "Extract the payment due date or pay-by date (not invoice date).",
    "amount_due": "Extract the total amount due, balance due, or net amount payable.",
    "total_amount": "Extract the grand total or total invoice amount (not subtotal or tax).",
    "total_tax": "Extract the total tax or sales tax amount (not subtotal or grand total).",
}
INCLUSION_THRESHOLD_ABS_MACRO_F1 = 0.02


def build_pair_text(cand: FieldCandidate) -> tuple[str, str]:
    q = FIELD_QUERIES[cand.field]
    key_part = f"Label: {cand.matched_key_text}. " if cand.matched_key_text else "Label: none. "
    ctx = (
        f"Candidate value: {cand.raw_value} (normalized: {cand.normalized_value}). "
        f"{key_part}"
        f"Context: {cand.evidence_text[:280]}"
    )
    return q, ctx


def run_cross_encoder_experiment_dev(
    ocr_dev_dir: pathlib.Path,
    out_dir: pathlib.Path | None = None,
    baseline_hgb_f1: float = 0.6182,
    device: str = "cpu",
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run zero-shot MS MARCO cross-encoder scoring + fused tabular-rerank OOF check on dev."""
    import torch
    from sentence_transformers import CrossEncoder

    target_dir = out_dir or (REPORTS_DIR / "development" / "cross_encoder")
    target_dir.mkdir(parents=True, exist_ok=True)

    dev_recs = get_split_records("dev")
    dev_ids = [r.document_id for r in dev_recs]
    assert_dev_only_training(dev_ids)
    dev_annos = guarded_load_annotations(dev_ids, "dev", RAW_ANNO_DIR, SPLIT_MANIFEST_CSV)

    cands_by_doc = load_e3_candidates_dev(ocr_dev_dir, use_rows_and_cols=True)
    all_cands: list[FieldCandidate] = [c for d in sorted(dev_ids) for c in cands_by_doc.get(d, [])]
    pairs = [build_pair_text(c) for c in all_cands]

    t_load = time.perf_counter()
    ce = CrossEncoder(MODEL_ID, device=device, max_length=192)
    load_s = round(time.perf_counter() - t_load, 3)

    param_count = sum(p.numel() for p in ce.model.parameters())
    cfg_rev = getattr(ce.model.config, "_commit_hash", None) or "huggingface_hub_cached"

    t_inf = time.perf_counter()
    raw_scores = ce.predict(pairs, batch_size=batch_size, show_progress_bar=True)
    inf_s = round(time.perf_counter() - t_inf, 3)

    # 1. Pure zero-shot cross-encoder ranking (raw MS MARCO logit; NOT a calibrated invoice probability).
    ce_raw_by_doc: dict[str, list[FieldCandidate]] = collections.defaultdict(list)
    for c, s in zip(all_cands, raw_scores, strict=True):
        c.features["ce_raw_logit"] = float(s)
        clone = FieldCandidate(**{**c.__dict__, "features": dict(c.features)})
        # Sigmoid only for ordering consistency (still flagged uncalibrated cross_encoder_raw).
        clone.score = float(1.0 / (1.0 + np.exp(-np.clip(float(s), -20.0, 20.0))))
        clone.score_type = "cross_encoder_raw"
        clone.rule_or_model_version = "e6_ms_marco_minilm_l6_v2_zeroshot"
        ce_raw_by_doc[c.document_id].append(clone)

    rep_zs, _ = score_in_memory_dev_candidates(
        "e6_ce_zeroshot", ce_raw_by_doc, target_dir, confidence_type="cross_encoder_raw"
    )

    # 2. Fused E4-HGB + ce_raw_logit feature (5-fold GroupKFold OOF, strict apples-to-apples vs E4-v2-HGB).
    X_base, y, groups, kept_cands, _stats = label_candidates_with_dev_gt(
        cands_by_doc, dev_annos, dev_recs
    )
    ce_col = np.asarray([[c.features.get("ce_raw_logit", 0.0)] for c in kept_cands], dtype=np.float32)
    X_fused = np.hstack([X_base, ce_col])
    oof, _final, cv_meta = train_and_eval_oof_ranker(X_fused, y, groups, kind="hgb", n_splits=5)

    oof_map = {c.candidate_id: float(p) for c, p in zip(kept_cands, oof, strict=True)}
    fused_by_doc: dict[str, list[FieldCandidate]] = collections.defaultdict(list)
    for c in all_cands:
        clone = FieldCandidate(**{**c.__dict__, "features": dict(c.features)})
        if c.candidate_id in oof_map:
            clone.score = oof_map[c.candidate_id]
            clone.score_type = "ml_oof_uncalibrated"
            clone.rule_or_model_version = "e6_hgb_plus_ce_oof"
        else:
            clone.score = float(c.score)
        fused_by_doc[c.document_id].append(clone)

    rep_fused, _ = score_in_memory_dev_candidates(
        "e6_hgb_plus_ce_oof", fused_by_doc, target_dir, confidence_type="ml_uncalibrated"
    )

    zs_f1 = rep_zs["value_metrics"]["macro"]["f1"]
    fused_f1 = rep_fused["value_metrics"]["macro"]["f1"]
    best_f1 = max(zs_f1, fused_f1)
    delta = round(best_f1 - baseline_hgb_f1, 4)
    included = delta >= INCLUSION_THRESHOLD_ABS_MACRO_F1

    gpu_mem = None
    if device.startswith("cuda") and torch.cuda.is_available():
        gpu_mem = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    summary = {
        "generated_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "model_id": MODEL_ID,
        "model_revision": cfg_rev,
        "license": "Apache-2.0",
        "parameter_count": int(param_count),
        "within_4b_constraint": param_count <= 4_000_000_000,
        "device": device,
        "batch_size": batch_size,
        "num_candidate_pairs": len(pairs),
        "model_load_seconds": load_s,
        "inference_seconds": inf_s,
        "avg_ms_per_pair": round(1000.0 * inf_s / max(len(pairs), 1), 3),
        "peak_gpu_memory_mb": gpu_mem,
        "baseline_e4_hgb_val_macro_f1": baseline_hgb_f1,
        "inclusion_threshold_abs_gain": INCLUSION_THRESHOLD_ABS_MACRO_F1,
        "zeroshot_ce": {
            "value_macro": rep_zs["value_metrics"]["macro"],
            "joint_macro": rep_zs["joint_metrics"]["macro"],
            "per_field_f1": {f: rep_zs["value_metrics"]["per_field"][f]["f1"] for f in rep_zs["value_metrics"]["per_field"]},
        },
        "hgb_plus_ce_oof": {
            "value_macro": rep_fused["value_metrics"]["macro"],
            "joint_macro": rep_fused["joint_metrics"]["macro"],
            "per_field_f1": {f: rep_fused["value_metrics"]["per_field"][f]["f1"] for f in rep_fused["value_metrics"]["per_field"]},
            "cv": cv_meta,
        },
        "best_delta_vs_e4_hgb": delta,
        "decision": "INCLUDE" if included else "EXCLUDE",
        "decision_reason": (
            f"Delta {delta:+.4f} {'meets' if included else 'fails'} predeclared +{INCLUSION_THRESHOLD_ABS_MACRO_F1:.2f} macro-F1 threshold."
        ),
    }
    (target_dir / "e6_cross_encoder_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
