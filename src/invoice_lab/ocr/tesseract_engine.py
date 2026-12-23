"""Tesseract TSV OCR runner and lossless word-level TSV parser."""

from __future__ import annotations

import csv
import io
import json
import os
import pathlib
import subprocess
import time
from dataclasses import dataclass
from typing import Any

from PIL import Image

from invoice_lab.config import utc_now_iso
from invoice_lab.preprocessing.image_ops import apply_preprocessing
from invoice_lab.reproducibility.env import find_tesseract_binary


@dataclass(frozen=True)
class OCRWord:
    token_id: str
    document_id: str
    page: int
    text: str
    x1: float
    y1: float
    x2: float
    y2: float
    page_width: int
    page_height: int
    confidence: float | None
    block_num: int
    par_num: int
    line_num: int
    word_num: int
    reading_order: int
    engine: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_id": self.token_id,
            "document_id": self.document_id,
            "page": self.page,
            "text": self.text,
            "bbox": [round(self.x1, 2), round(self.y1, 2), round(self.x2, 2), round(self.y2, 2)],
            "coordinate_system": "page_image_pixels",
            "page_width": self.page_width,
            "page_height": self.page_height,
            "confidence": self.confidence,
            "block_num": self.block_num,
            "par_num": self.par_num,
            "line_num": self.line_num,
            "word_num": self.word_num,
            "reading_order": self.reading_order,
            "engine": self.engine,
        }


def get_tesseract_version(tesseract_bin: str) -> str:
    try:
        out = subprocess.check_output(
            [tesseract_bin, "--version"], stderr=subprocess.STDOUT, text=True, timeout=10
        )
        return out.splitlines()[0].strip() if out else "unknown"
    except Exception:
        return "unknown"


def parse_tesseract_tsv(
    tsv_text: str,
    document_id: str,
    page: int,
    page_width: int,
    page_height: int,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    engine_label: str = "tesseract",
) -> list[OCRWord]:
    """Parse raw Tesseract TSV into word-level OCRWord objects in original page pixel coordinates."""
    if not tsv_text.strip():
        return []
    reader = csv.DictReader(io.StringIO(tsv_text), delimiter="\t", quoting=csv.QUOTE_NONE)
    words: list[OCRWord] = []
    order = 0
    for row in reader:
        try:
            level = int(row.get("level", "0"))
        except ValueError:
            continue
        if level != 5:
            continue
        txt = (row.get("text") or "").strip()
        if not txt:
            continue
        try:
            left = float(row["left"]) / scale_x
            top = float(row["top"]) / scale_y
            width = float(row["width"]) / scale_x
            height = float(row["height"]) / scale_y
            conf_raw = float(row["conf"])
            block_num = int(row["block_num"])
            par_num = int(row["par_num"])
            line_num = int(row["line_num"])
            word_num = int(row["word_num"])
        except (KeyError, ValueError, TypeError):
            continue
        if width <= 0 or height <= 0:
            continue
        x1 = max(0.0, min(float(page_width), left))
        y1 = max(0.0, min(float(page_height), top))
        x2 = max(x1, min(float(page_width), left + width))
        y2 = max(y1, min(float(page_height), top + height))
        if x2 <= x1 or y2 <= y1:
            continue
        conf: float | None = None if conf_raw < 0 else round(min(100.0, conf_raw), 2)
        order += 1
        token_id = f"{document_id}_p{page:03d}_w{order:05d}"
        words.append(
            OCRWord(
                token_id=token_id,
                document_id=document_id,
                page=page,
                text=txt,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
                page_width=page_width,
                page_height=page_height,
                confidence=conf,
                block_num=block_num,
                par_num=par_num,
                line_num=line_num,
                word_num=word_num,
                reading_order=order,
                engine=engine_label,
            )
        )
    return words


def run_tesseract_on_image(
    image_path: pathlib.Path,
    out_tsv_path: pathlib.Path,
    lang: str = "eng",
    psm: int = 3,
    oem: int = 3,
    preprocess_mode: str = "original",
    tesseract_bin: str | None = None,
    overwrite: bool = False,
    tmp_dir: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run Tesseract CLI producing unmodified TSV output for one page image."""
    t_bin = tesseract_bin or find_tesseract_binary()
    if not t_bin:
        raise FileNotFoundError("Tesseract binary not found. Install UB-Mannheim.TesseractOCR or add to PATH.")

    out_tsv_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as im:
        orig_w, orig_h = im.size
        if out_tsv_path.exists() and not overwrite and preprocess_mode == "original":
            return {
                "cached": True,
                "tsv_path": str(out_tsv_path.as_posix()),
                "page_width": orig_w,
                "page_height": orig_h,
                "preprocess": {"mode": "original", "scale_x": 1.0, "scale_y": 1.0, "deskew_angle_deg": 0.0},
                "lang": lang,
                "psm": psm,
                "oem": oem,
                "elapsed_seconds": 0.0,
                "error": None,
            }
        proc_img, transform = apply_preprocessing(im, preprocess_mode)

    t0 = time.perf_counter()
    input_path = image_path
    cleanup_tmp: pathlib.Path | None = None
    try:
        if preprocess_mode != "original":
            import uuid
            tdir = tmp_dir or out_tsv_path.parent
            tdir.mkdir(parents=True, exist_ok=True)
            cleanup_tmp = tdir / f".tmp_{out_tsv_path.parent.name}_{out_tsv_path.stem}_{preprocess_mode}_{uuid.uuid4().hex[:8]}.png"
            proc_img.save(cleanup_tmp)
            input_path = cleanup_tmp

        out_base = out_tsv_path.with_suffix("")
        cmd = [
            t_bin,
            str(input_path),
            str(out_base),
            "-l",
            lang,
            "--oem",
            str(oem),
            "--psm",
            str(psm),
            "tsv",
        ]
        env = dict(os.environ)
        env["OMP_THREAD_LIMIT"] = "1"
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
        if proc.returncode != 0:
            raise RuntimeError(f"Tesseract failed (rc={proc.returncode}): {proc.stderr.strip()[:400]}")
        if not out_tsv_path.exists():
            raise RuntimeError(f"Tesseract did not emit TSV at {out_tsv_path}")
        error = None
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
    finally:
        if cleanup_tmp is not None and cleanup_tmp.exists():
            try:
                cleanup_tmp.unlink()
            except OSError:
                pass

    return {
        "cached": False,
        "tsv_path": str(out_tsv_path.as_posix()),
        "page_width": orig_w,
        "page_height": orig_h,
        "preprocess": transform,
        "lang": lang,
        "psm": psm,
        "oem": oem,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "error": error,
    }


def load_ocr_words_from_meta(
    ocr_meta_path: pathlib.Path,
    project_root: pathlib.Path | None = None,
) -> dict[int, list[OCRWord]]:
    """Load word-level OCR tokens for all pages of a document from its ocr_meta.json."""
    meta = json.loads(ocr_meta_path.read_text(encoding="utf-8"))
    doc_id = meta["document_id"]
    engine = meta.get("engine_label", "tesseract")
    by_page: dict[int, list[OCRWord]] = {}
    for pinfo in meta.get("pages", []):
        pnum = int(pinfo["page"])
        if pinfo.get("error") or not pinfo.get("tsv_path"):
            by_page[pnum] = []
            continue
        tsv_p = pathlib.Path(pinfo["tsv_path"])
        if not tsv_p.is_absolute() and project_root is not None:
            tsv_p = project_root / tsv_p
        if not tsv_p.exists():
            by_page[pnum] = []
            continue
        tsv_text = tsv_p.read_text(encoding="utf-8", errors="replace")
        tr = pinfo.get("preprocess") or {}
        by_page[pnum] = parse_tesseract_tsv(
            tsv_text=tsv_text,
            document_id=doc_id,
            page=pnum,
            page_width=int(pinfo["page_width"]),
            page_height=int(pinfo["page_height"]),
            scale_x=float(tr.get("scale_x", 1.0)),
            scale_y=float(tr.get("scale_y", 1.0)),
            engine_label=engine,
        )
    return by_page


def save_doc_ocr_meta(path: pathlib.Path, payload: dict[str, Any]) -> None:
    payload.setdefault("saved_at_utc", utc_now_iso())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
