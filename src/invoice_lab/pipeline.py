"""Split-enforced prediction, rendering, OCR, and schema validation pipeline.

STRICT LEAKAGE BOUNDARY:
- This module NEVER imports `annotation_parser` or reads any annotation JSON file.
- Every prediction call invokes `forbid_test_gt_access(True)` before touching data.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import jsonschema
import psutil
from tqdm import tqdm

from invoice_lab.config import (
    CANONICAL_FIELDS,
    CONFIGS_DIR,
    DEFAULT_RENDER_DPI,
    EXTRACTIONS_DIR,
    OCR_BASELINE_DIR,
    OCR_PREPROCESSED_DIR,
    PREDICTIONS_DIR,
    PROJECT_ROOT,
    PROPOSALS_DIR,
    RAW_PDF_DIR,
    RENDERED_DIR,
    SCHEMAS_DIR,
    SPLIT_MANIFEST_CSV,
    git_commit_hash,
    sha256_file,
    utc_now_iso,
)
from invoice_lab.data.split_guard import (
    assert_split_name,
    forbid_test_gt_access,
    get_split_records,
    validate_split_manifest,
)
from invoice_lab.extraction.candidates import (
    FieldCandidate,
    extract_candidates_baseline_e1,
    extract_candidates_spatial,
)
from invoice_lab.extraction.field_resolver import (
    build_failed_extraction_record,
    resolve_document_fields,
)
from invoice_lab.layout.grouping import build_page_layout
from invoice_lab.ocr.tesseract_engine import (
    get_tesseract_version,
    load_ocr_words_from_meta,
    run_tesseract_on_image,
    save_doc_ocr_meta,
)
from invoice_lab.pdf.renderer import render_pdf_all_pages
from invoice_lab.proposals.builder import resolved_to_proposals
from invoice_lab.reproducibility.env import find_tesseract_binary


def _rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def run_render_split(
    split: str,
    dpi: int = DEFAULT_RENDER_DPI,
    pdf_dir: pathlib.Path | None = None,
    out_root: pathlib.Path | None = None,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    split = assert_split_name(split)
    forbid_test_gt_access(True)
    validate_split_manifest()
    records = get_split_records(split)
    if limit is not None:
        records = records[:limit]
    pdir = pdf_dir or RAW_PDF_DIR
    odir = (out_root or RENDERED_DIR) / split
    t0 = time.perf_counter()
    peak_rss = _rss_mb()
    pages_total = 0
    failed_docs = []

    for rec in tqdm(records, desc=f"render[{split}]", unit="doc"):
        meta = render_pdf_all_pages(
            pdf_path=pdir / f"{rec.document_id}.pdf",
            document_id=rec.document_id,
            out_dir=odir,
            dpi=dpi,
            overwrite=overwrite,
        )
        pages_total += int(meta.get("page_count", 0))
        if meta.get("status") == "failed":
            failed_docs.append(rec.document_id)
        peak_rss = max(peak_rss, _rss_mb())

    elapsed = round(time.perf_counter() - t0, 2)
    return {
        "split": split,
        "dpi": dpi,
        "docs_attempted": len(records),
        "docs_failed": len(failed_docs),
        "failed_document_ids": failed_docs,
        "pages_rendered": pages_total,
        "elapsed_seconds": elapsed,
        "peak_rss_mb": round(peak_rss, 2),
        "git_commit": git_commit_hash(),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_CSV),
    }


def run_ocr_split(
    split: str,
    preprocess_mode: str = "original",
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    out_root: pathlib.Path | None = None,
    rendered_root: pathlib.Path | None = None,
    limit: int | None = None,
    overwrite: bool = False,
    workers: int = 4,
) -> dict[str, Any]:
    import concurrent.futures

    split = assert_split_name(split)
    forbid_test_gt_access(True)
    validate_split_manifest()
    records = get_split_records(split)
    if limit is not None:
        records = records[:limit]

    t_bin = find_tesseract_binary()
    if not t_bin:
        raise FileNotFoundError("Tesseract binary not found.")
    t_ver = get_tesseract_version(t_bin)

    rdir = (rendered_root or RENDERED_DIR) / split
    base_out = out_root or (OCR_BASELINE_DIR if preprocess_mode == "original" else OCR_PREPROCESSED_DIR / preprocess_mode)
    odir = base_out / split
    tmp_dir = PROJECT_ROOT / "artifacts" / "tmp"

    t0 = time.perf_counter()
    peak_rss = _rss_mb()
    pages_processed = 0
    pages_failed = 0
    failed_docs = []

    def _ocr_one_doc(doc_id: str) -> tuple[str, bool, int, int]:
        rmeta_p = rdir / doc_id / "render_meta.json"
        if not rmeta_p.exists():
            return doc_id, True, 0, 0
        rmeta = json.loads(rmeta_p.read_text(encoding="utf-8"))
        doc_out = odir / doc_id
        doc_pages = []
        doc_t0 = time.perf_counter()
        p_ok = 0
        p_fail = 0
        for pinfo in rmeta.get("pages", []):
            pnum = int(pinfo["page"])
            if pinfo.get("error"):
                p_fail += 1
                doc_pages.append({"page": pnum, "tsv_path": None, "error": pinfo["error"]})
                continue
            img_p = rdir / doc_id / pinfo["image_filename"]
            tsv_p = doc_out / f"page_{pnum:03d}.tsv"
            res = run_tesseract_on_image(
                image_path=img_p,
                out_tsv_path=tsv_p,
                lang=lang,
                psm=psm,
                oem=oem,
                preprocess_mode=preprocess_mode,
                tesseract_bin=t_bin,
                overwrite=overwrite,
                tmp_dir=tmp_dir,
            )
            rel_tsv = str(tsv_p.relative_to(PROJECT_ROOT).as_posix()) if tsv_p.is_relative_to(PROJECT_ROOT) else str(tsv_p.as_posix())
            res["tsv_path"] = rel_tsv
            res["page"] = pnum
            if res.get("error"):
                p_fail += 1
            p_ok += 1
            doc_pages.append(res)
        doc_failed = bool(doc_pages and all(p.get("error") for p in doc_pages))
        save_doc_ocr_meta(
            doc_out / "ocr_meta.json",
            {
                "document_id": doc_id,
                "split": split,
                "engine": "tesseract",
                "engine_version": t_ver,
                "engine_label": f"tesseract_{preprocess_mode}",
                "lang": lang,
                "psm": psm,
                "oem": oem,
                "preprocess_mode": preprocess_mode,
                "page_count": len(doc_pages),
                "elapsed_seconds": round(time.perf_counter() - doc_t0, 4),
                "pages": doc_pages,
            },
        )
        return doc_id, doc_failed, p_ok, p_fail

    if workers <= 1:
        for rec in tqdm(records, desc=f"ocr[{split}:{preprocess_mode}]", unit="doc"):
            did, dfail, pok, pfail = _ocr_one_doc(rec.document_id)
            pages_processed += pok
            pages_failed += pfail
            if dfail:
                failed_docs.append(did)
            peak_rss = max(peak_rss, _rss_mb())
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_ocr_one_doc, rec.document_id) for rec in records]
            for fut in tqdm(concurrent.futures.as_completed(futs), total=len(futs), desc=f"ocr[{split}:{preprocess_mode}]", unit="doc"):
                did, dfail, pok, pfail = fut.result()
                pages_processed += pok
                pages_failed += pfail
                if dfail:
                    failed_docs.append(did)
                peak_rss = max(peak_rss, _rss_mb())

    failed_docs.sort()
    elapsed = round(time.perf_counter() - t0, 2)
    summary = {
        "generated_at_utc": utc_now_iso(),
        "split": split,
        "engine": "tesseract",
        "engine_version": t_ver,
        "lang": lang,
        "psm": psm,
        "oem": oem,
        "preprocess_mode": preprocess_mode,
        "workers": workers,
        "docs_attempted": len(records),
        "docs_failed": len(failed_docs),
        "failed_document_ids": failed_docs,
        "pages_processed": pages_processed,
        "pages_failed": pages_failed,
        "elapsed_seconds": elapsed,
        "avg_seconds_per_doc": round(elapsed / max(len(records), 1), 3),
        "avg_seconds_per_page": round(elapsed / max(pages_processed, 1), 3),
        "peak_rss_mb_parent_proc": round(peak_rss, 2),
        "gpu_memory_mb": None,
        "hardware_used": "CPU (Tesseract subprocesses, OMP_THREAD_LIMIT=1)",
        "git_commit": git_commit_hash(),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_CSV),
    }
    sum_path = odir / "_ocr_run_summary.json"
    sum_path.parent.mkdir(parents=True, exist_ok=True)
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def resolve_output_paths(split: str, system: str) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path]:
    if split == "dev":
        if system == "baseline":
            return (
                EXTRACTIONS_DIR / "dev_baseline.jsonl",
                PROPOSALS_DIR / "dev_baseline.jsonl",
                CONFIGS_DIR / "dev_baseline_status.json",
            )
        if system == "final":
            return (
                EXTRACTIONS_DIR / "dev.jsonl",
                PROPOSALS_DIR / "dev.jsonl",
                CONFIGS_DIR / "dev_final_status.json",
            )
        return (
            EXTRACTIONS_DIR / f"dev_{system}.jsonl",
            PROPOSALS_DIR / f"dev_{system}.jsonl",
            CONFIGS_DIR / f"dev_{system}_status.json",
        )
    if system == "baseline":
        return (
            EXTRACTIONS_DIR / "test_baseline.jsonl",
            PREDICTIONS_DIR / "test_baseline_proposals.jsonl",
            CONFIGS_DIR / "test_baseline_status.json",
        )
    if system == "final":
        return (
            EXTRACTIONS_DIR / "test_final.jsonl",
            PREDICTIONS_DIR / "test_final_proposals.jsonl",
            CONFIGS_DIR / "test_final_status.json",
        )
    raise ValueError(f"Unsupported test system {system!r}; expected 'baseline' or 'final'.")


def run_predict_split(
    split: str,
    system: str,
    ocr_root: pathlib.Path | None = None,
    ranker_model_path: pathlib.Path | None = None,
    preprocess_mode: str = "original",
    strict_abstain: bool = False,
    limit: int | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run extraction + grounded proposal generation for one split without touching GT."""
    split = assert_split_name(split)
    forbid_test_gt_access(True)
    validate_split_manifest()
    records = get_split_records(split)
    if limit is not None:
        records = records[:limit]

    ext_path, prop_path, status_path = resolve_output_paths(split, system)
    if split == "test" and ext_path.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite frozen test output {ext_path}. Pass --overwrite explicitly if intentional."
        )

    base_ocr = ocr_root or (
        OCR_BASELINE_DIR if preprocess_mode == "original" else OCR_PREPROCESSED_DIR / preprocess_mode
    )
    odir = base_ocr / split

    ranker_model = None
    if ranker_model_path is not None:
        from invoice_lab.reranking.tabular_ranker import load_ranker

        ranker_model = load_ranker(ranker_model_path)

    # Determine extraction method.
    mode = system
    if system == "final":
        # Check frozen config if present; otherwise default to spatial_rows.
        cfg_p = PROJECT_ROOT / "artifacts" / "final_solution_config.json"
        if cfg_p.exists():
            fcfg = json.loads(cfg_p.read_text(encoding="utf-8"))
            mode = fcfg.get("final_system", "spatial_rows")
            if not preprocess_mode or preprocess_mode == "original":
                preprocess_mode = fcfg.get("preprocessing", {}).get("mode", "original")
                base_ocr = (
                    OCR_BASELINE_DIR if preprocess_mode == "original" else OCR_PREPROCESSED_DIR / preprocess_mode
                )
                odir = base_ocr / split
            if ranker_model is None:
                for m in fcfg.get("models", []):
                    if m.get("role") == "candidate_ranker" and m.get("path"):
                        mp = PROJECT_ROOT / m["path"]
                        if mp.exists():
                            from invoice_lab.reranking.tabular_ranker import load_ranker

                            ranker_model = load_ranker(mp)
        else:
            mode = "spatial_rows"

    t0 = time.perf_counter()
    peak_rss = _rss_mb()
    extractions: list[dict[str, Any]] = []
    all_proposals: list[dict[str, Any]] = []
    failed_docs: list[dict[str, str]] = []
    pages_processed = 0
    confidence_type = "ml_uncalibrated" if ranker_model is not None else "heuristic"

    for rec in tqdm(records, desc=f"predict[{split}:{system}]", unit="doc"):
        doc_id = rec.document_id
        ometa_p = odir / doc_id / "ocr_meta.json"
        if not ometa_p.exists():
            extractions.append(build_failed_extraction_record(doc_id))
            failed_docs.append({"document_id": doc_id, "error": f"Missing ocr_meta.json at {ometa_p}"})
            continue
        try:
            ometa = json.loads(ometa_p.read_text(encoding="utf-8"))
            words_by_page = load_ocr_words_from_meta(ometa_p, PROJECT_ROOT)
            page_dims = {int(p["page"]): (int(p["page_width"]), int(p["page_height"])) for p in ometa.get("pages", []) if not p.get("error")}
            doc_cands: list[FieldCandidate] = []
            for pnum in sorted(words_by_page.keys()):
                if pnum not in page_dims:
                    continue
                pw, ph = page_dims[pnum]
                layout = build_page_layout(doc_id, pnum, pw, ph, words_by_page[pnum])
                pages_processed += 1
                if mode == "baseline":
                    cands = extract_candidates_baseline_e1(layout)
                elif mode == "spatial_lines":
                    cands = extract_candidates_spatial(layout, use_rows_and_cols=False)
                else:
                    cands = extract_candidates_spatial(layout, use_rows_and_cols=True)
                doc_cands.extend(cands)

            if ranker_model is not None and doc_cands:
                import numpy as np

                from invoice_lab.reranking.tabular_ranker import candidate_to_vector

                X = np.asarray([candidate_to_vector(c) for c in doc_cands], dtype=np.float32)
                probs = ranker_model.predict_proba(X)[:, 1]
                for c, prob in zip(doc_cands, probs, strict=True):
                    c.features["rule_score_orig"] = c.score
                    c.score = float(prob)
                    c.score_type = "ml_oof_uncalibrated"
                    c.rule_or_model_version = f"{c.rule_or_model_version}+{mode}"

            ext_rec, resolved = resolve_document_fields(
                document_id=doc_id,
                page_candidates=doc_cands,
                strict_abstain=strict_abstain,
            )
            extractions.append(ext_rec)
            all_proposals.extend(resolved_to_proposals(resolved, confidence_type=confidence_type))
        except Exception as e:
            extractions.append(build_failed_extraction_record(doc_id))
            failed_docs.append({"document_id": doc_id, "error": f"{type(e).__name__}: {e}"})
        peak_rss = max(peak_rss, _rss_mb())

    ext_path.parent.mkdir(parents=True, exist_ok=True)
    prop_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.parent.mkdir(parents=True, exist_ok=True)

    ext_lines = [json.dumps(r, ensure_ascii=False) for r in extractions]
    ext_path.write_text("\n".join(ext_lines) + "\n", encoding="utf-8")

    prop_lines = [json.dumps(p, ensure_ascii=False) for p in all_proposals]
    prop_path.write_text(("\n".join(prop_lines) + "\n") if prop_lines else "", encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 3)
    sidecar = {
        "generated_at_utc": utc_now_iso(),
        "split": split,
        "system": system,
        "mode_used": mode,
        "preprocess_mode": preprocess_mode,
        "strict_abstain": strict_abstain,
        "git_commit": git_commit_hash(),
        "split_manifest_sha256": sha256_file(SPLIT_MANIFEST_CSV),
        "extraction_jsonl": str(ext_path.relative_to(PROJECT_ROOT).as_posix()),
        "extraction_jsonl_sha256": sha256_file(ext_path),
        "proposals_jsonl": str(prop_path.relative_to(PROJECT_ROOT).as_posix()),
        "proposals_jsonl_sha256": sha256_file(prop_path),
        "docs_attempted": len(records),
        "docs_completed": len(records) - len(failed_docs),
        "docs_failed": len(failed_docs),
        "failed_document_ids": [d["document_id"] for d in failed_docs],
        "failed_details": failed_docs,
        "total_proposals": len(all_proposals),
        "runtime": {
            "extraction_seconds": elapsed,
            "avg_ms_per_doc": round(1000.0 * elapsed / max(len(records), 1), 2),
            "pages_processed": pages_processed,
            "peak_rss_mb": round(peak_rss, 2),
            "gpu_memory_mb": None,
            "hardware_used": "CPU",
        },
    }
    status_path.write_text(json.dumps(sidecar, indent=2), encoding="utf-8")
    return sidecar


def validate_outputs_split(split: str, system: str = "final") -> dict[str, Any]:
    """Validate extraction JSONL and proposals JSONL against JSON Schemas & split manifest."""
    split = assert_split_name(split)
    validate_split_manifest()
    records = get_split_records(split)
    expected_ids = {r.document_id for r in records}

    ext_path, prop_path, _status = resolve_output_paths(split, system)
    if not ext_path.exists():
        raise FileNotFoundError(f"Extraction JSONL missing: {ext_path}")

    ext_schema = json.loads((SCHEMAS_DIR / "extraction.schema.json").read_text(encoding="utf-8"))
    prop_schema = json.loads((SCHEMAS_DIR / "proposal.schema.json").read_text(encoding="utf-8"))
    ext_val = jsonschema.Draft202012Validator(ext_schema, format_checker=jsonschema.FormatChecker())
    prop_val = jsonschema.Draft202012Validator(prop_schema, format_checker=jsonschema.FormatChecker())

    seen_ids: list[str] = []
    ext_errors: list[str] = []
    for lineno, line in enumerate(ext_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        obj = json.loads(line)
        for err in ext_val.iter_errors(obj):
            ext_errors.append(f"ext line {lineno}: {err.message}")
        seen_ids.append(obj["id"])
        for f in CANONICAL_FIELDS:
            if f not in obj["fields"]:
                ext_errors.append(f"ext line {lineno}: missing field {f}")

    dups = sorted({i for i in seen_ids if seen_ids.count(i) > 1})
    missing = sorted(expected_ids - set(seen_ids))
    extra = sorted(set(seen_ids) - expected_ids)
    if dups:
        ext_errors.append(f"Duplicate IDs in extraction JSONL: {dups[:10]}")
    if missing:
        ext_errors.append(f"Missing {split} IDs: {missing[:10]} (total {len(missing)})")
    if extra:
        ext_errors.append(f"Extra non-{split} IDs: {extra[:10]} (total {len(extra)})")

    prop_count = 0
    prop_errors: list[str] = []
    if prop_path.exists():
        prop_ids = set()
        for lineno, line in enumerate(prop_path.read_text(encoding="utf-8").splitlines(), start=1):
            if not line.strip():
                continue
            obj = json.loads(line)
            prop_count += 1
            for err in prop_val.iter_errors(obj):
                prop_errors.append(f"prop line {lineno}: {err.message}")
                if len(prop_errors) >= 20:
                    break
            if obj["document_id"] not in expected_ids:
                prop_errors.append(f"prop line {lineno}: document_id {obj['document_id']} not in {split}")
            if obj["proposal_id"] in prop_ids:
                prop_errors.append(f"prop line {lineno}: duplicate proposal_id {obj['proposal_id']}")
            prop_ids.add(obj["proposal_id"])

    valid = not ext_errors and not prop_errors
    result = {
        "valid": valid,
        "split": split,
        "system": system,
        "extraction_records": len(seen_ids),
        "expected_records": len(expected_ids),
        "proposal_records": prop_count,
        "extraction_errors": ext_errors[:25],
        "proposal_errors": prop_errors[:25],
        "extraction_sha256": sha256_file(ext_path),
        "proposals_sha256": sha256_file(prop_path) if prop_path.exists() else None,
        "validated_at_utc": utc_now_iso(),
    }
    if not valid:
        raise ValueError(f"Validation failed for {split}/{system}: {ext_errors[:5] + prop_errors[:5]}")
    return result
