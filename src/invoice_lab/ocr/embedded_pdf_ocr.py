"""Extract word-level tokens + bounding boxes from PDF embedded searchable text layer.

Used as a development-only OCR-source ablation (E5) comparing legacy UCSF embedded OCR
against fresh Tesseract 5.4.0 TSV OCR. Never substitutes silently for Tesseract.
"""

from __future__ import annotations

import json
import pathlib
import time
from typing import Any

import pymupdf as fitz

from invoice_lab.config import PROJECT_ROOT, RAW_PDF_DIR, RENDERED_DIR, utc_now_iso
from invoice_lab.data.split_guard import assert_split_name, forbid_test_gt_access, get_split_records
from invoice_lab.ocr.tesseract_engine import OCRWord


def extract_embedded_words_page(
    pdf_page: fitz.Page,
    document_id: str,
    page_num: int,
    page_width_px: int,
    page_height_px: int,
) -> list[OCRWord]:
    rect = pdf_page.rect
    sx = page_width_px / max(float(rect.width), 1e-6)
    sy = page_height_px / max(float(rect.height), 1e-6)
    raw_words = pdf_page.get_text("words") or []
    words: list[OCRWord] = []
    # raw_words tuple: (x0, y0, x1, y1, word, block_no, line_no, word_no)
    for idx, rw in enumerate(raw_words, start=1):
        x0, y0, x1, y1, txt, bno, lno, wno = rw[:8]
        t = str(txt).strip()
        if not t:
            continue
        px1 = max(0.0, min(float(page_width_px), float(x0) * sx))
        py1 = max(0.0, min(float(page_height_px), float(y0) * sy))
        px2 = max(px1, min(float(page_width_px), float(x1) * sx))
        py2 = max(py1, min(float(page_height_px), float(y1) * sy))
        if px2 <= px1 or py2 <= py1:
            continue
        words.append(
            OCRWord(
                token_id=f"{document_id}_p{page_num:03d}_e{idx:05d}",
                document_id=document_id,
                page=page_num,
                text=t,
                x1=px1,
                y1=py1,
                x2=px2,
                y2=py2,
                page_width=page_width_px,
                page_height=page_height_px,
                confidence=None,  # PDF text layer carries no calibrated OCR confidence
                block_num=int(bno),
                par_num=0,
                line_num=int(lno),
                word_num=int(wno),
                reading_order=idx,
                engine="pdf_embedded_text",
            )
        )
    return words


def dump_embedded_ocr_as_tsv_split(
    split: str,
    out_root: pathlib.Path,
    pdf_dir: pathlib.Path | None = None,
    rendered_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Emit Tesseract-compatible TSV files from embedded PDF text layer for controlled E5 ablation."""
    split = assert_split_name(split)
    forbid_test_gt_access(True)
    records = get_split_records(split)
    pdir = pdf_dir or RAW_PDF_DIR
    rdir = (rendered_root or RENDERED_DIR) / split
    odir = out_root / split
    t0 = time.perf_counter()
    pages_total = 0
    docs_with_words = 0

    for rec in records:
        doc_id = rec.document_id
        pdf_p = pdir / f"{doc_id}.pdf"
        rmeta_p = rdir / doc_id / "render_meta.json"
        if not pdf_p.exists() or not rmeta_p.exists():
            continue
        rmeta = json.loads(rmeta_p.read_text(encoding="utf-8"))
        pdf = fitz.open(pdf_p)
        doc_out = odir / doc_id
        doc_out.mkdir(parents=True, exist_ok=True)
        doc_pages = []
        any_words = False
        for pinfo in rmeta.get("pages", []):
            if pinfo.get("error"):
                continue
            pnum = int(pinfo["page"])
            pw = int(pinfo["image_width"])
            ph = int(pinfo["image_height"])
            words = extract_embedded_words_page(pdf[pnum - 1], doc_id, pnum, pw, ph)
            if words:
                any_words = True
            tsv_lines = ["level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext"]
            for w in words:
                tsv_lines.append(
                    f"5\t{pnum}\t{w.block_num}\t{w.par_num}\t{w.line_num}\t{w.word_num}\t"
                    f"{int(round(w.x1))}\t{int(round(w.y1))}\t{max(1, int(round(w.x2 - w.x1)))}\t{max(1, int(round(w.y2 - w.y1)))}\t"
                    f"-1\t{w.text.replace(chr(9), ' ')}"
                )
            tsv_p = doc_out / f"page_{pnum:03d}.tsv"
            tsv_p.write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
            rel_tsv = str(tsv_p.relative_to(PROJECT_ROOT).as_posix()) if tsv_p.is_relative_to(PROJECT_ROOT) else str(tsv_p.as_posix())
            doc_pages.append(
                {
                    "page": pnum,
                    "tsv_path": rel_tsv,
                    "page_width": pw,
                    "page_height": ph,
                    "preprocess": {"mode": "embedded_pdf_text", "scale_x": 1.0, "scale_y": 1.0},
                    "error": None,
                }
            )
            pages_total += 1
        pdf.close()
        if any_words:
            docs_with_words += 1
        (doc_out / "ocr_meta.json").write_text(
            json.dumps(
                {
                    "document_id": doc_id,
                    "split": split,
                    "engine": "pdf_embedded_text",
                    "engine_version": f"pymupdf_{fitz.VersionBind}",
                    "engine_label": "pdf_embedded_text",
                    "page_count": len(doc_pages),
                    "pages": doc_pages,
                    "saved_at_utc": utc_now_iso(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "split": split,
        "engine": "pdf_embedded_text",
        "docs": len(records),
        "docs_with_words": docs_with_words,
        "pages": pages_total,
        "elapsed_seconds": elapsed,
    }
