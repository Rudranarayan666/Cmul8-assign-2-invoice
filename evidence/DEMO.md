# 15-Minute Technical Demonstration Guide (`evidence/DEMO.md`)

> **Reminder**: Navigate the actual artifacts live with **both camera and shared screen visible**. Do **not** read a prepared script verbatim.

## Recording Link & Metadata
- **Recording URL**: `[ADD ACCESSIBLE ZOOM RECORDING LINK HERE BEFORE SUBMISSION]`
- **Date recorded**: `[YYYY-MM-DD]`
- **Frozen split commit**: `a84fe63` (`tag: split-freeze-v1`, Windows CRLF SHA256 `18828882a5fe3ba50bacb5a694816d0ecdc8fea0c188ed1060af438e7cf22730`, Canonical LF SHA256 `08636fd3f9dc5291f17663e5dabfbf463027de2504faaf7e97ae4c2f8a6bc071`)
- **Frozen solution commit**: `aec11cc` (`tag: final-solution-freeze-v1`)

## Timestamped Walkthrough Outline (15:00)

- **0:00–1:00 — Problem & Real Data Constraints**
  - Explain the CMUL8 invoice extraction scenario, 7 chosen fields (`artifacts/chosen_fields.json`), local CPU constraint (<=4B params, no paid APIs, 2.1–2.7 GB free RAM), and UCSF copyright handling (raw PDFs/GT gitignored).
- **1:00–2:30 — 350-ID Source, Schema Audit & Frozen 200/150 Split**
  - Open `notebooks/01_dataset_audit.py` and `reports/annotation_schema_audit.json`.
  - Show upstream discrepancies (`test_set.txt` = all 350 IDs, `download_data.py` placeholder URL & duplicate-overwrite bug on `hmfk0009`, `image_dims` `[H,W,C]`, 74 multi-page docs / 541 total pages, 350 embedded text layers).
  - Show `data/splits/split_rationale.md` (9 visual near-duplicate clusters kept intact, seed `20261223`, `tag_values_inspected: false`, `split-freeze-v1` tag).
- **2:30–4:00 — OCR Output & Word-Level Bounding Boxes**
  - Open `artifacts/ocr_baseline/dev/jnkn0094/page_001.tsv` and `notebooks/02_ocr_baseline.py`.
  - Mention 200/200 dev rendered dims match INV-CDIP `image_dims` within 5 px, portable Tesseract 5.4.0 (`0.79s/doc` dev, `0.72s/doc` test), and why E0 alnum recall vs E1 flat regex motivated spatial layout.
- **4:00–6:00 — Candidate Extraction, Spatial Reasoning & Repeated Amounts**
  - Walk through `src/invoice_lab/layout/grouping.py`, `src/invoice_lab/extraction/candidates.py`, and `evidence/screenshots/dev_jnkn0094_p1_proposal_overlay.png`.
  - Show `reports/development/ablations_v3/dev_progression_v1_to_v3.csv`: E1 (`0.1797`) → E2 lines (`0.2840`) → E3 rows/cols (`0.5671`) → E3b (`0.5887`) → E3c `PO Box` guard (`0.6029`) → E4-HGB OOF (`0.6339`).
- **6:00–7:30 — Failure Modes: OCR Correct vs Wrong Field vs OCR Error**
  - Open `evidence/screenshots/dev_fjvp0060_p1_proposal_overlay.png` (repeated/credit amount `-333.40`, work order `W/O` picked as PO, handwritten `1,666.67`).
  - Open `evidence/screenshots/dev_frvp0060_p1_proposal_overlay.png` (dot-matrix OCR misread `04/15/1993` → `94 71571993`, stolen by `invoice_number`).
  - Mention `wrong_bbox` tight Tesseract ink boxes vs padded human GT boxes (deliberately unpadded).
- **7:30–9:30 — Live Label Studio Review (5 Required Actions)**
  - Navigate running local Label Studio (`http://127.0.0.1:8080`, project loaded from `label_studio/label_config.xml` + `label_studio/import_tasks.json`).
  - Demonstrate live: (1) accept (`jnkn0094`), (2) reject (`fjvp0060` work order), (3) correct value (`frvp0060`), (4) correct box (`ffyb0108`), (5) add missing field (`frvp0060` / `msnp0115`).
  - Export `reviewed_export.json` and run `uv run --locked invoice-lab label-studio diff`.
- **9:30–11:30 — Frozen Test Outputs, Hash Proof & Per-Field Metrics**
  - Show `artifacts/test_prediction_hashes.json` (timestamped before scoring) and `reports/test_summary.md` / `reports/test_comparison.csv`.
  - Contrast baseline (`0.1901` val macro F1, `0.1312` joint) vs final (`0.5876` val macro F1, **`0.6416` micro F1**, `0.3812` joint macro F1, `0.4162` micro joint). Discuss rare-field variance (`due_date` n=26, `total_tax` n=25) and page-1-only GT limitation on multi-page docs.
- **11:30–13:00 — Experiments Rejected Honestly**
  - `notebooks/03_ocr_preprocessing.py`: temp-file race bug caught & fixed; `original` beat all 6 transforms on archival 1-bit scans.
  - `notebooks/05_spatial_relationships.py`: legacy UCSF embedded PDF text lost `-5.66` F1 pts to fresh Tesseract 5.4.0.
  - `notebooks/09_cross_encoder_optional.py`: `ms-marco-MiniLM-L6-v2` (22.7M, Apache-2.0) zero-shot `0.4862`; fused `+0.0008` val / `-0.0039` joint — **EXCLUDED**.
  - `notebooks/07_table_row_grouping.py`: heavy neural table model skipped (geometric rows already +30.5 pts CPU).
- **13:00–14:15 — Reproducibility & Engineering Guardrails**
  - Run `uv run --locked invoice-lab split validate`, `uv run --locked invoice-lab validate --split test --system final`, `uv run --locked pytest` (21 passed), show `git log --oneline --decorate`, `schemas/`, `DATA_CONTRACTS.md`, `uv.lock`, and `agent_traces/README.md`.
- **14:15–15:00 — Limitations, Decisions & Next Steps**
  - Summarize honest production recommendation (auto-accept confident dates/IDs, human review on sparse/low-conf/credit/handwritten/multi-page invoices), uncalibrated HGB caveat, and next steps (LayoutLMv3/compact VLM on unlabeled 200k corpus, probability calibration).
