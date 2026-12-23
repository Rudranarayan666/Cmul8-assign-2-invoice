# ---
# jupyter:
#   jupytext:
#     formats: py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
# ---

# %% [markdown]
# # 03 — OCR Preprocessing Ablation (7 Modes, Stratified 40-Doc Dev Screening)
#
# - **Purpose**: Test whether grayscale contrast, median denoising, CLAHE-like local contrast, adaptive thresholding, deskew, or 1.5x upscaling improves Tesseract 5.4.0 OCR recall and `E3b` extraction F1 over `original` 200 DPI renders.
# - **Data source**: `reports/development/preprocessing_ablation/screening_40_results.json` (`screening_40_doc_ids.txt`, seed `20261223`).
# - **Split used**: Stratified 40-doc subset of `dev` (24 `standard_scan`, 12 `low_contrast_or_degraded`, 2 `clean_sharp`, 2 `heavy_ink_or_noisy`), page 1 only for fast screening (since INV-CDIP GT is page 1 only). Zero test access.
# - **Note on screening scope**: Explicitly labeled as a 40-doc screening pass; no preprocessing mode is promoted to full 200-doc dev or final test unless it clearly beats `original` on both OCR recall and extraction F1.
# - **Reproduction command**: `uv run --locked python notebooks/03_ocr_preprocessing.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
res = json.loads((ROOT / "reports/development/preprocessing_ablation/screening_40_results.json").read_text(encoding="utf-8"))

print(f"{'Mode':20s} {'s/40p1':>7s} {'Err':>4s} {'E0_exact':>9s} {'E0_alnum':>9s} {'E3b_P':>7s} {'E3b_R':>7s} {'E3b_F1':>7s}")
for mode, st in res.items():
    print(
        f"{mode:20s} {st['elapsed_s_40p1']:7.2f} {st['errors']:4d} "
        f"{st['e0_exact_recall']:9.4f} {st['e0_alnum_recall']:9.4f} "
        f"{st['e3b_micro_precision']:7.4f} {st['e3b_micro_recall']:7.4f} {st['e3b_micro_f1']:7.4f}"
    )

# %% [markdown]
# ## Bug Caught & Fixed During Experiment
# - Initial parallel screening run (4 worker threads) collapsed all non-`original` modes to `0.10–0.20` F1 because `cleanup_tmp` used `.tmp_page_001_<mode>.png` without a unique per-call filename, causing threads to overwrite each other's temp PNG mid-OCR.
# - Fixed immediately in `src/invoice_lab/ocr/tesseract_engine.py` with `out_tsv_path.parent.name` + `uuid4` suffix; re-ran cleanly with `0` errors. Initial corrupted numbers were discarded.
#
# ## Observations, Limitations & Decision
# - **`original` dominates raw OCR recall**: `E0` exact recall `0.7203` / alnum `0.7832` vs `0.5455–0.6434` exact and `0.6224–0.7133` alnum for every transformed mode.
# - Why? Most UCSF IDL PDFs already store clean binary/1-bit archival TIFF images; extra spatial filtering (median blur, local stretch, adaptive Sauvola thresholding, bicubic rotation) erodes thin glyph strokes and breaks decimals.
# - `denoise` edged `original` by +0.54 pt micro F1 on 40 docs (+1 TP out of 143 refs) while **losing 8.4 pts of raw OCR alnum recall** — classic small-sample noise, not a real OCR win.
# - **Decision**: Keep `preprocess_mode = "original"` for the frozen pipeline and avoid adding unnecessary image distortion or latency.
