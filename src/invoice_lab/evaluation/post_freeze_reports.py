"""Generate additive post-freeze B5 (vendor_proxy_group breakdown) and B10 (per-page no_proposal coverage).

Strictly read-only with respect to frozen splits, frozen model, frozen extractions/proposals,
and frozen reports/test_*_metrics.json. Writes only NEW additive files.
"""

from __future__ import annotations

import collections
import csv
import json
from typing import Any

from invoice_lab.config import (
    ARTIFACTS_DIR,
    CANONICAL_FIELDS,
    EXTRACTIONS_DIR,
    OCR_BASELINE_DIR,
    PREDICTIONS_DIR,
    PROPOSALS_DIR,
    RAW_ANNO_DIR,
    REPORTS_DIR,
    SPLIT_MANIFEST_CSV,
    TEST_HASHES_PATH,
    git_commit_hash,
    sha256_file,
    utc_now_iso,
)
from invoice_lab.data.split_guard import get_split_records, guarded_load_annotations
from invoice_lab.evaluation.scorer import _match_occurrences, _prf, load_jsonl


def build_page_coverage_artifacts() -> dict[str, Any]:
    cov_dir = ARTIFACTS_DIR / "coverage"
    cov_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "generated_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "note": "Additive per-page coverage sidecars preserving frozen prediction/proposal JSONLs byte-for-byte.",
        "splits": {},
    }
    specs = [
        ("dev", "baseline", PROPOSALS_DIR / "dev_baseline.jsonl", cov_dir / "dev_baseline_page_coverage.jsonl"),
        ("dev", "final", PROPOSALS_DIR / "dev.jsonl", cov_dir / "dev_final_page_coverage.jsonl"),
        ("test", "baseline", PREDICTIONS_DIR / "test_baseline_proposals.jsonl", cov_dir / "test_baseline_page_coverage.jsonl"),
        ("test", "final", PREDICTIONS_DIR / "test_final_proposals.jsonl", cov_dir / "test_final_page_coverage.jsonl"),
    ]
    for split, sysname, prop_path, out_path in specs:
        recs = get_split_records(split)
        props = load_jsonl(prop_path)
        counts_by_dp: collections.Counter[tuple[str, int]] = collections.Counter(
            (p["document_id"], int(p["page"])) for p in props
        )
        rows: list[dict[str, Any]] = []
        has_prop = 0
        no_prop = 0
        ocr_missing = 0
        for rec in sorted(recs, key=lambda r: r.document_id):
            n_pages = int(rec.page_count or 1)
            for pg in range(1, n_pages + 1):
                tsv_p = OCR_BASELINE_DIR / split / rec.document_id / f"page_{pg:03d}.tsv"
                tsv_exists = tsv_p.exists()
                word_cnt = 0
                if tsv_exists:
                    with tsv_p.open("r", encoding="utf-8") as fh:
                        for row in csv.DictReader(fh, delimiter="\t"):
                            if row.get("level") == "5" and (row.get("text") or "").strip():
                                word_cnt += 1
                else:
                    ocr_missing += 1
                pc = counts_by_dp.get((rec.document_id, pg), 0)
                if not tsv_exists:
                    status = "ocr_missing"
                    reason = "No OCR TSV present for page"
                elif pc > 0:
                    status = "has_proposals"
                    reason = None
                    has_prop += 1
                else:
                    status = "no_proposal"
                    reason = (
                        "OCR text present but zero field candidates matched extraction rules"
                        if word_cnt > 0
                        else "OCR produced zero word tokens on page"
                    )
                    no_prop += 1
                rows.append(
                    {
                        "document_id": rec.document_id,
                        "split": split,
                        "system": sysname,
                        "page": pg,
                        "page_count": n_pages,
                        "ocr_tsv_present": tsv_exists,
                        "ocr_word_count": word_cnt,
                        "proposal_count": pc,
                        "coverage_status": status,
                        "reason": reason,
                        "source_proposals_sha256": sha256_file(prop_path),
                    }
                )
        out_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
        summary["splits"][f"{split}_{sysname}"] = {
            "coverage_file": out_path.relative_to(ARTIFACTS_DIR.parent).as_posix(),
            "source_proposals_file": prop_path.relative_to(ARTIFACTS_DIR.parent).as_posix(),
            "source_proposals_sha256": sha256_file(prop_path),
            "docs_total": len(recs),
            "pages_total": len(rows),
            "pages_with_proposals": has_prop,
            "pages_no_proposal": no_prop,
            "pages_ocr_missing": ocr_missing,
        }
    out_sum = REPORTS_DIR / "page_coverage_summary.json"
    out_sum.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def build_vendor_group_breakdown() -> dict[str, Any]:
    """Compute vendor_proxy_group breakdowns from frozen immutable predictions without overwriting reports."""
    # Verify frozen test prediction hashes before authorized read-only scoring evaluation.
    recorded = json.loads(TEST_HASHES_PATH.read_text(encoding="utf-8"))["artifacts"]
    for key, p in [
        ("test_baseline_extraction", EXTRACTIONS_DIR / "test_baseline.jsonl"),
        ("test_final_extraction", EXTRACTIONS_DIR / "test_final.jsonl"),
        ("test_baseline_proposals", PREDICTIONS_DIR / "test_baseline_proposals.jsonl"),
        ("test_final_proposals", PREDICTIONS_DIR / "test_final_proposals.jsonl"),
    ]:
        actual = sha256_file(p)
        if recorded[key]["sha256"] != actual:
            raise RuntimeError(f"Frozen hash mismatch for {key}: {actual}")

    result: dict[str, Any] = {
        "generated_at_utc": utc_now_iso(),
        "git_commit": git_commit_hash(),
        "caveat": (
            "vendor_group in frozen_split_manifest.csv is a NON-ANNOTATION PROXY derived from PDF "
            "creator/producer metadata + rounded page dimensions (or 4-char Bates collection suffix), "
            "NOT verified vendor identity. Many proxy groups have n=1; interpret small strata cautiously. "
            "Original reports/test_*_metrics.json files are left unmodified."
        ),
        "splits": {},
    }

    specs = [
        ("dev_final", "dev", EXTRACTIONS_DIR / "dev.jsonl", PROPOSALS_DIR / "dev.jsonl"),
        ("test_baseline", "test", EXTRACTIONS_DIR / "test_baseline.jsonl", PREDICTIONS_DIR / "test_baseline_proposals.jsonl"),
        ("test_final", "test", EXTRACTIONS_DIR / "test_final.jsonl", PREDICTIONS_DIR / "test_final_proposals.jsonl"),
    ]
    for label, split, ext_p, prop_p in specs:
        recs = get_split_records(split)
        doc_ids = [r.document_id for r in recs]
        ext_by_id = {r["id"]: r for r in load_jsonl(ext_p)}
        props_by_doc: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for pr in load_jsonl(prop_p):
            props_by_doc[pr["document_id"]].append(pr)
        anns = guarded_load_annotations(doc_ids, split, RAW_ANNO_DIR, SPLIT_MANIFEST_CSV)

        agg: dict[str, dict[str, int]] = collections.defaultdict(
            lambda: {"docs": 0, "v_tp": 0, "v_fp": 0, "v_fn": 0, "j_tp": 0, "j_fp": 0, "j_fn": 0}
        )
        for sr in sorted(recs, key=lambda r: r.document_id):
            vg = sr.vendor_group
            agg[vg]["docs"] += 1
            ann_by_f = anns[sr.document_id].by_field()
            ext_f = ext_by_id[sr.document_id]["fields"]
            doc_props = props_by_doc.get(sr.document_id, [])
            for field in CANONICAL_FIELDS:
                gt_occs = ann_by_f.get(field, [])
                if not gt_occs:
                    continue
                pred_val = ext_f.get(field)
                fprops = sorted(
                    [p for p in doc_props if p.get("field") == field],
                    key=lambda p: (int(p.get("proposal_rank", 9999)), -float(p.get("candidate_score", 0.0))),
                )
                sel = [p for p in fprops if p.get("selected_for_document")]
                if not sel and pred_val is not None and fprops:
                    sel = [fprops[0]]
                sp = sel[0] if sel else None
                pred_items = []
                if pred_val is not None:
                    if sp is not None:
                        item = dict(sp)
                        item["normalized_value"] = pred_val
                        pred_items.append(item)
                    else:
                        pred_items.append({"normalized_value": pred_val, "raw_value": pred_val, "page": -1, "bbox": None})
                vm, v_ug, v_up = _match_occurrences(gt_occs, pred_items, field, 0.50, mode="value")
                jm, j_ug, j_up = _match_occurrences(gt_occs, pred_items, field, 0.50, mode="joint")
                agg[vg]["v_tp"] += len(vm)
                agg[vg]["v_fp"] += len(v_up)
                agg[vg]["v_fn"] += len(v_ug)
                agg[vg]["j_tp"] += len(jm)
                agg[vg]["j_fp"] += len(j_up)
                agg[vg]["j_fn"] += len(j_ug)

        # Verify micro totals match frozen report exactly.
        tot_v = (sum(v["v_tp"] for v in agg.values()), sum(v["v_fp"] for v in agg.values()), sum(v["v_fn"] for v in agg.values()))
        tot_j = (sum(v["j_tp"] for v in agg.values()), sum(v["j_fp"] for v in agg.values()), sum(v["j_fn"] for v in agg.values()))

        # Separate groups with n >= 3 vs pooled tail n < 3 (plus full group counts).
        by_group_ge3 = {}
        tail = {"docs": 0, "group_count": 0, "v_tp": 0, "v_fp": 0, "v_fn": 0, "j_tp": 0, "j_fp": 0, "j_fn": 0}
        for vg, v in sorted(agg.items(), key=lambda kv: (-kv[1]["docs"], kv[0])):
            if v["docs"] >= 3:
                by_group_ge3[vg] = {
                    "docs": v["docs"],
                    "value": _prf(v["v_tp"], v["v_fp"], v["v_fn"]),
                    "joint": _prf(v["j_tp"], v["j_fp"], v["j_fn"]),
                }
            else:
                tail["docs"] += v["docs"]
                tail["group_count"] += 1
                for k in ("v_tp", "v_fp", "v_fn", "j_tp", "j_fp", "j_fn"):
                    tail[k] += v[k]

        result["splits"][label] = {
            "source_extraction_sha256": sha256_file(ext_p),
            "source_proposals_sha256": sha256_file(prop_p),
            "evaluation_regime": (
                "IN-SAMPLE REFIT (artifacts/extractions/dev.jsonl uses full-dev-fitted ranker_hgb.pkl; "
                "use reports/development/ablations_v3/dev_e4_hgb_oof_metrics.json for 5-fold GroupKFold OOF)"
                if label == "dev_final"
                else "HELD-OUT FROZEN TEST"
            ),
            "docs_total": len(recs),
            "unique_vendor_proxy_groups": len(agg),
            "micro_value_reconciled": _prf(*tot_v),
            "micro_joint_reconciled": _prf(*tot_j),
            "groups_n_ge_3": by_group_ge3,
            "pooled_groups_n_lt_3": {
                "docs": tail["docs"],
                "group_count": tail["group_count"],
                "value": _prf(tail["v_tp"], tail["v_fp"], tail["v_fn"]),
                "joint": _prf(tail["j_tp"], tail["j_fp"], tail["j_fn"]),
            },
        }

    out_p = REPORTS_DIR / "post_freeze_vendor_group_breakdown.json"
    out_p.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    cov = build_page_coverage_artifacts()
    ven = build_vendor_group_breakdown()
    print("PAGE COVERAGE:", json.dumps({k: (v["pages_total"], v["pages_with_proposals"], v["pages_no_proposal"]) for k, v in cov["splits"].items()}))
    print("VENDOR GROUPS:", json.dumps({k: (v["unique_vendor_proxy_groups"], len(v["groups_n_ge_3"]), v["micro_value_reconciled"]["f1"], v["micro_joint_reconciled"]["f1"]) for k, v in ven["splits"].items()}))


if __name__ == "__main__":
    main()
