"""PyMuPDF multi-page PDF renderer preserving exact page metadata and rotation."""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import pymupdf as fitz

from invoice_lab.config import DEFAULT_RENDER_DPI, utc_now_iso


def render_pdf_all_pages(
    pdf_path: pathlib.Path,
    document_id: str,
    out_dir: pathlib.Path,
    dpi: int = DEFAULT_RENDER_DPI,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Render every page of a PDF to PNG and write per-document metadata JSON."""
    doc_dir = out_dir / document_id
    meta_path = doc_dir / "render_meta.json"
    if meta_path.exists() and not overwrite:
        cached = json.loads(meta_path.read_text(encoding="utf-8"))
        if cached.get("render_dpi") == dpi and cached.get("status") == "completed":
            if all((doc_dir / p["image_filename"]).exists() for p in cached.get("pages", [])):
                return cached

    doc_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    pages_meta: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    if not pdf_path.exists():
        meta = {
            "document_id": document_id,
            "source_pdf": str(pdf_path.as_posix()),
            "render_dpi": dpi,
            "status": "failed",
            "page_count": 0,
            "pages": [],
            "errors": [{"page": None, "error": f"PDF missing: {pdf_path}"}],
            "elapsed_seconds": round(time.perf_counter() - t0, 4),
            "rendered_at_utc": utc_now_iso(),
        }
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    try:
        pdf = fitz.open(pdf_path)
        n_pages = len(pdf)
        pdf_meta = dict(pdf.metadata or {})
        for idx in range(n_pages):
            page_num = idx + 1
            img_name = f"page_{page_num:03d}.png"
            img_path = doc_dir / img_name
            try:
                page = pdf[idx]
                rect = page.rect
                rot = int(page.rotation)
                # PyMuPDF get_pixmap applies page.rotation automatically, matching visual upright orientation.
                pix = page.get_pixmap(dpi=dpi, colorspace=fitz.csRGB, alpha=False)
                pix.save(str(img_path))
                searchable_chars = len((page.get_text("text") or "").strip())
                pages_meta.append(
                    {
                        "page": page_num,
                        "image_filename": img_name,
                        "image_width": int(pix.width),
                        "image_height": int(pix.height),
                        "pdf_width_pt": round(float(rect.width), 3),
                        "pdf_height_pt": round(float(rect.height), 3),
                        "page_rotation": rot,
                        "searchable_text_chars": searchable_chars,
                        "scale_x_px_per_pt": round(pix.width / max(float(rect.width), 1e-6), 6),
                        "scale_y_px_per_pt": round(pix.height / max(float(rect.height), 1e-6), 6),
                        "error": None,
                    }
                )
            except Exception as e:
                err_msg = f"{type(e).__name__}: {e}"
                errors.append({"page": page_num, "error": err_msg})
                pages_meta.append(
                    {
                        "page": page_num,
                        "image_filename": img_name,
                        "image_width": None,
                        "image_height": None,
                        "error": err_msg,
                    }
                )
        pdf.close()
        status = "completed" if not errors else ("partial" if any(p["error"] is None for p in pages_meta) else "failed")
    except Exception as e:
        n_pages = 0
        pdf_meta = {}
        errors.append({"page": None, "error": f"{type(e).__name__}: {e}"})
        status = "failed"

    meta = {
        "document_id": document_id,
        "source_pdf": str(pdf_path.as_posix()),
        "render_dpi": dpi,
        "status": status,
        "page_count": n_pages,
        "pdf_producer": pdf_meta.get("producer") or None,
        "pdf_creator": pdf_meta.get("creator") or None,
        "pages": pages_meta,
        "errors": errors,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "rendered_at_utc": utc_now_iso(),
        "renderer": f"pymupdf_{fitz.VersionBind}",
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta
