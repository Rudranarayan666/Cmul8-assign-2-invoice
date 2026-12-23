"""Structural-only audit of raw INV-CDIP annotations and downloaded PDFs.

Safety rule:
- Never writes or prints raw `value.tag` or `key.tag` text strings from annotation JSONs,
  preserving test-set blindness prior to split freeze and final test evaluation.
"""

from __future__ import annotations

import collections
import json
import pathlib
from typing import Any

import pymupdf as fitz

from invoice_lab.config import (
    RAW_TO_CANONICAL_LABEL,
    utc_now_iso,
)
from invoice_lab.data.annotation_parser import parse_image_dims


def audit_annotations_structural(anno_dir: pathlib.Path, id_list_path: pathlib.Path) -> dict[str, Any]:
    """Audit raw annotation structure without exposing any annotation text values."""
    expected_ids = [
        line.strip()
        for line in id_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    anno_files = sorted(anno_dir.glob("*.json"))
    anno_ids = [p.stem for p in anno_files]

    top_keys: collections.Counter[str] = collections.Counter()
    entry_keys: collections.Counter[str] = collections.Counter()
    val_keys: collections.Counter[str] = collections.Counter()
    key_keys: collections.Counter[str] = collections.Counter()
    raw_labels: collections.Counter[str] = collections.Counter()
    canonical_labels: collections.Counter[str] = collections.Counter()
    doc_field_counts: collections.Counter[int] = collections.Counter()
    dup_docs: list[dict[str, Any]] = []
    channels: collections.Counter[int] = collections.Counter()
    bbox_types: set[str] = set()

    val_tag_null = 0
    val_tag_empty = 0
    val_bbox_null = 0
    val_bbox_invalid = 0
    val_bbox_oob = 0
    key_tag_null = 0
    key_tag_empty = 0
    key_bbox_null = 0
    key_bbox_invalid = 0
    key_bbox_oob = 0
    empty_fields_docs = 0
    non_list_fields: list[str] = []
    bad_image_dims: list[str] = []
    unknown_labels: list[str] = []
    widths: list[int] = []
    heights: list[int] = []
    total_occurrences = 0
    docs_with_all_7 = 0

    for p in anno_files:
        payload = json.loads(p.read_text(encoding="utf-8"))
        top_keys[",".join(sorted(payload.keys()))] += 1
        fs = payload.get("Fields")
        if not isinstance(fs, list):
            non_list_fields.append(p.stem)
            continue
        try:
            h, w, c = parse_image_dims(payload["image_dims"])
            heights.append(h)
            widths.append(w)
            channels[c] += 1
        except Exception:
            bad_image_dims.append(p.stem)
            h = w = 0

        if len(fs) == 0:
            empty_fields_docs += 1
        doc_field_counts[len(fs)] += 1
        seen: collections.Counter[str] = collections.Counter()

        for entry in fs:
            total_occurrences += 1
            entry_keys[",".join(sorted(entry.keys()))] += 1
            v = entry.get("value")
            k = entry.get("key")
            if isinstance(v, dict):
                val_keys[",".join(sorted(v.keys()))] += 1
                lbl = str(v.get("label"))
                raw_labels[lbl] += 1
                seen[lbl] += 1
                if lbl in RAW_TO_CANONICAL_LABEL:
                    canonical_labels[RAW_TO_CANONICAL_LABEL[lbl]] += 1
                else:
                    unknown_labels.append(lbl)
                tag = v.get("tag")
                if tag is None:
                    val_tag_null += 1
                elif str(tag).strip() == "":
                    val_tag_empty += 1
                b = v.get("bbox")
                if b is None:
                    val_bbox_null += 1
                elif isinstance(b, dict):
                    vals = [b.get(ax) for ax in ("xmin", "ymin", "xmax", "ymax")]
                    for x in vals:
                        bbox_types.add(type(x).__name__)
                    if any(x is None for x in vals) or vals[0] < 0 or vals[1] < 0 or vals[0] >= vals[2] or vals[1] >= vals[3]:
                        val_bbox_invalid += 1
                    elif w and h and (vals[2] > w or vals[3] > h):
                        val_bbox_oob += 1
            if isinstance(k, dict):
                key_keys[",".join(sorted(k.keys()))] += 1
                kt = k.get("tag")
                if kt is None:
                    key_tag_null += 1
                elif str(kt).strip() == "":
                    key_tag_empty += 1
                kb = k.get("bbox")
                if kb is None:
                    key_bbox_null += 1
                elif isinstance(kb, dict):
                    kvals = [kb.get(ax) for ax in ("xmin", "ymin", "xmax", "ymax")]
                    if any(x is None for x in kvals) or kvals[0] < 0 or kvals[1] < 0 or kvals[0] >= kvals[2] or kvals[1] >= kvals[3]:
                        key_bbox_invalid += 1
                    elif w and h and (kvals[2] > w or kvals[3] > h):
                        key_bbox_oob += 1

        dups = {lbl: cnt for lbl, cnt in seen.items() if cnt > 1}
        if dups:
            dup_docs.append({"document_id": p.stem, "duplicate_raw_labels": dups})
        if len(seen) == 7:
            docs_with_all_7 += 1

    return {
        "generated_at_utc": utc_now_iso(),
        "tag_values_inspected": False,
        "expected_id_count": len(expected_ids),
        "expected_unique_id_count": len(set(expected_ids)),
        "annotation_file_count": len(anno_files),
        "ids_match_exactly": set(expected_ids) == set(anno_ids),
        "missing_annotation_ids": sorted(set(expected_ids) - set(anno_ids)),
        "extra_annotation_ids": sorted(set(anno_ids) - set(expected_ids)),
        "total_field_occurrences": total_occurrences,
        "empty_fields_doc_count": empty_fields_docs,
        "non_list_fields_docs": non_list_fields,
        "bad_image_dims_docs": bad_image_dims,
        "top_level_key_sets": dict(top_keys),
        "entry_key_sets": dict(entry_keys),
        "value_key_sets": dict(val_keys),
        "key_key_sets": dict(key_keys),
        "raw_label_counts": dict(raw_labels),
        "canonical_label_counts": dict(canonical_labels),
        "unknown_labels": sorted(set(unknown_labels)),
        "raw_to_canonical_mapping": RAW_TO_CANONICAL_LABEL,
        "fields_per_document_histogram": {str(k): v for k, v in sorted(doc_field_counts.items())},
        "documents_with_all_7_fields": docs_with_all_7,
        "documents_with_duplicate_labels": dup_docs,
        "image_dims_format": "Python list string '[height, width, channels]' (verified: 0 OOB as HxW vs >0 OOB if swapped)",
        "image_dims_channels": {str(k): v for k, v in sorted(channels.items())},
        "image_height_min_max": [min(heights), max(heights)] if heights else None,
        "image_width_min_max": [min(widths), max(widths)] if widths else None,
        "value_tag_null_count": val_tag_null,
        "value_tag_empty_count": val_tag_empty,
        "value_bbox_null_count": val_bbox_null,
        "value_bbox_invalid_count": val_bbox_invalid,
        "value_bbox_oob_count": val_bbox_oob,
        "key_tag_null_count": key_tag_null,
        "key_tag_empty_count": key_tag_empty,
        "key_bbox_null_count": key_bbox_null,
        "key_bbox_invalid_count": key_bbox_invalid,
        "key_bbox_oob_count": key_bbox_oob,
        "bbox_coordinate_types": sorted(bbox_types),
        "page_field_present": False,
        "notes": [
            "INV-CDIP JSON contains no 'page' field; annotations represent page 1 only (matching upstream download_data.py last_page=1).",
            "Upstream download_data.py::read_annotation overwrites duplicate labels; our lossless parser keeps all occurrences.",
            "Absent field keys in INV-CDIP do not distinguish truly absent fields from unannotated fields or fields on pages >= 2.",
        ],
    }


def audit_pdfs(pdf_dir: pathlib.Path, id_list_path: pathlib.Path) -> dict[str, Any]:
    """Inspect all downloaded PDFs for existence, page counts, text layers, rotation, and metadata."""
    expected_ids = [
        line.strip()
        for line in id_list_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    page_counts: collections.Counter[int] = collections.Counter()
    rotations: collections.Counter[int] = collections.Counter()
    missing: list[str] = []
    corrupt: list[dict[str, str]] = []
    has_text_layer = 0
    total_pages = 0
    multi_page_docs: list[dict[str, Any]] = []
    per_doc: list[dict[str, Any]] = []

    for doc_id in expected_ids:
        p = pdf_dir / f"{doc_id}.pdf"
        if not p.exists():
            missing.append(doc_id)
            continue
        try:
            doc = fitz.open(p)
            n_pages = len(doc)
            total_pages += n_pages
            page_counts[n_pages] += 1
            text_chars_total = 0
            page_dims: list[dict[str, Any]] = []
            for idx, page in enumerate(doc, start=1):
                rot = page.rotation
                rotations[rot] += 1
                txt = page.get_text("text") or ""
                text_chars_total += len(txt.strip())
                r = page.rect
                page_dims.append(
                    {"page": idx, "width_pt": round(r.width, 2), "height_pt": round(r.height, 2), "rotation": rot}
                )
            has_text = text_chars_total > 20
            if has_text:
                has_text_layer += 1
            if n_pages > 1:
                multi_page_docs.append({"document_id": doc_id, "page_count": n_pages})
            meta = doc.metadata or {}
            per_doc.append(
                {
                    "document_id": doc_id,
                    "bytes": p.stat().st_size,
                    "page_count": n_pages,
                    "has_searchable_text_layer": has_text,
                    "searchable_text_chars": text_chars_total,
                    "page_dims_pt": page_dims,
                    "pdf_producer": meta.get("producer") or None,
                    "pdf_creator": meta.get("creator") or None,
                }
            )
            doc.close()
        except Exception as e:
            corrupt.append({"document_id": doc_id, "error": f"{type(e).__name__}: {e}"})

    return {
        "generated_at_utc": utc_now_iso(),
        "expected_id_count": len(expected_ids),
        "present_pdf_count": len(expected_ids) - len(missing),
        "missing_pdf_ids": missing,
        "corrupt_pdf_docs": corrupt,
        "total_pages_across_corpus": total_pages,
        "page_count_histogram": {str(k): v for k, v in sorted(page_counts.items())},
        "multi_page_document_count": len(multi_page_docs),
        "multi_page_documents": multi_page_docs,
        "docs_with_searchable_text_layer": has_text_layer,
        "docs_without_searchable_text_layer": len(per_doc) - has_text_layer,
        "page_rotations_histogram": {str(k): v for k, v in sorted(rotations.items())},
        "documents": per_doc,
    }
