# CMUL8 Invoice Understanding & Extraction (`invoice-lab`)

End-to-end, reproducible, local-CPU document-understanding pipeline for extracting seven canonical invoice fields with grounded pixel bounding boxes, offline Label Studio review exports, and leakage-safe held-out evaluation on the 350 labeled **INV-CDIP** invoices.

## Key Results at a Glance

| Split | System | Value Macro F1 | Value Micro F1 | Closed-World Strict Macro F1 | Joint Macro F1 (IoU≥0.50) | Joint Micro F1 |
|---|---|---:|---:|---:|---:|---:|
| **Dev (200 docs, 312 pages)** | `E1` Frozen Tesseract baseline | `0.1797` | `0.2070` | `0.1642` | `0.1410` | `0.1542` |
| **Dev (200 docs, 312 pages)** | `E4-v3-HGB` (5-fold GroupKFold OOF) | `0.6339` | `0.6505` | `0.5297` | `0.4235` | `0.4214` |
| **Test (150 docs, 229 pages)** | `test_baseline` (Frozen `E1`) | `0.1901` | `0.2353` | `0.1714` | `0.1312` | `0.1538` |
| **Test (150 docs, 229 pages)** | **`test_final` (Frozen `E3c + ranker_hgb`)** | **`0.5876`** | **`0.6416`** | **`0.4908`** | **`0.3812`** | **`0.4162`** |

*Zero post-test tuning. Test predictions were saved, validated, and SHA256-hashed before accessing held-out test annotations. Primary metrics evaluate **annotated INV-CDIP fields only**; Closed-World Strict metrics are a **conservative diagnostic** counting predictions on unannotated keys as FP (unannotated ≠ proven absent).*

## Key Links & Provenance
- **Frozen split commit**: `a84fe63` (`tag: split-freeze-v1`) — manifest Windows CRLF SHA256 `18828882a5fe3ba50bacb5a694816d0ecdc8fea0c188ed1060af438e7cf22730` | **Canonical LF / Git blob SHA256** `08636fd3f9dc5291f17663e5dabfbf463027de2504faaf7e97ae4c2f8a6bc071` ([`reports/split_manifest_canonical_lf.sha256`](reports/split_manifest_canonical_lf.sha256))
- **Frozen solution commit**: `aec11cc` (`tag: final-solution-freeze-v1`) — config [`artifacts/final_solution_config.json`](artifacts/final_solution_config.json) | post-freeze exact HGB/split addendum [`artifacts/post_freeze_metadata.json`](artifacts/post_freeze_metadata.json)
- **Test prediction hashes**: [`artifacts/test_prediction_hashes.json`](artifacts/test_prediction_hashes.json)
- **Final Report**: [`reports/FINAL_REPORT.md`](reports/FINAL_REPORT.md) | **Test Summary**: [`reports/test_summary.md`](reports/test_summary.md)
- **Process Log**: [`PROCESS.md`](PROCESS.md) | **Data Contracts**: [`DATA_CONTRACTS.md`](DATA_CONTRACTS.md) | **Licences**: [`LICENSES_AND_DATA.md`](LICENSES_AND_DATA.md)
- **Split Rationale**: [`data/splits/split_rationale.md`](data/splits/split_rationale.md) | **Chosen Fields**: [`artifacts/chosen_fields.json`](artifacts/chosen_fields.json)
- **Label Studio Integration**: [`label_studio/README.md`](label_studio/README.md) | **Evidence & Status**: [`evidence/label_studio/README.md`](evidence/label_studio/README.md)
- **15-min Demo Guide**: [`evidence/DEMO.md`](evidence/DEMO.md) | **Agent Traces**: [`agent_traces/README.md`](agent_traces/README.md) ([build](agent_traces/session_2026-12-23_build.jsonl), [audit & remediation](agent_traces/session_2026-12-25_audit_remediation.jsonl))

## Problem Statement, Dataset Source & Limitations
- **Dataset**: `salesforce/inv-cdip@80a7c2cfb6838f4a02d04257444b528837d6fda9` (CC BY-NC 4.0) referencing UCSF Industry Documents Library Tobacco Collections PDFs (`https://ucsf-idl-dataset.s3.amazonaws.com/{a}/{b}/{c}/{d}/{id}/{id}.pdf`).
- **Verified limitations**:
  - Upstream `test_set.txt` lists all **350** labeled documents (not the 150-doc assignment test split).
  - Upstream `download_data.py` contains `URL_root = '<placeholder>'`, renders page 1 only, and overwrites duplicate labels (`hmfk0009` has 2 `Invoice_date` entries — our parser keeps all occurrences).
  - Raw corpus has **541 pages** across 350 PDFs (`74` multi-page docs, max 13 pages), while INV-CDIP JSON contains no `page` field and annotates page 1 only (`1–6` fields/doc; `0` docs have all 7 fields). Unannotated keys are tracked separately from proven-absent fields.
  - All 350 UCSF PDFs already embed a legacy searchable text layer (tested as `E5` and outperformed by fresh Tesseract 5.4.0).
- **Redistribution caveat**: Individual UCSF PDFs retain original corporate copyright (litigation disclosures). `data/raw/` PDFs, rendered PNGs, and raw annotation JSONs are **gitignored**; reproduce via `git clone` + `src/invoice_lab/data/fetch.py`.

## Chosen Fields (`artifacts/chosen_fields.json`)
All seven canonical fields selected (assignment requires ≥ 5): `invoice_number` (`Invoice_number`, 337), `purchase_order_number` (`Purchase_order`, 85), `invoice_date` (`Invoice_date`, 343), `due_date` (`due_date`, 55), `amount_due` (`amount_due`, 147), `total_amount` (`total_amount`, 223), `total_tax` (`total_tax_amount`, 73).

## Architecture

```
PDF (all pages)
  -> PyMuPDF 200 DPI upright render (exact match to INV-CDIP image_dims within 5 px)
  -> Tesseract 5.4.0 TSV (original, eng, PSM 3, OEM 3, CPU 4 workers)
  -> Geometric layout (lines, blocks, visual rows, x-aligned columns, footer zone)
  -> Field-specific candidate generation (spatial_e3c_rows_cols_pobox_v3)
  -> HistGradientBoostingClassifier candidate ranker (ranker_hgb.pkl, 5-fold GroupKFold OOF)
  -> Conservative normalization (Decimal, unambiguous ISO date, leading-zero ID)
  -> Multi-page aggregation + immutable grounded proposals JSONL
  -> Offline Label Studio review (percentage coords) + review_changes.jsonl diff
  -> Independent Hungarian one-to-one scorer (value-only + IoU>=0.50 joint metrics)
```

- **OCR Baseline (`E1`)**: Tesseract 5.4.0 TSV + flat same-line keyword/regex (`baseline_e1_keyword_regex_v1`), preserved frozen.
- **Final System (`E3c + ranker_hgb`)**: Visual row/column + tight y-band slicing + field synonym/negative/`PO Box` guards + tabular `HistGradientBoostingClassifier` (`scikit-learn 1.9.1`, `160` trees, `max_depth=4`, `3,802` nodes, `1,981` leaves, uncalibrated ML ranking scores). Vendor-specific templates were **not implemented or tested** (60 dev / 57 test vendor-proxy groups; generic layout + ranker prioritized to avoid overfitting small vendor strata). Cross-encoder (`E6`), preprocessing transforms (`E5b`), embedded PDF text (`E5`), and neural table detector (`E7`) were evaluated/considered and **excluded** on measured dev evidence.

## Frozen 200 / 150 Split Strategy & Enforcement
- Deterministic `group_aware_stratified_greedy_v1` (seed `20261223`), built strictly from non-annotation metadata and visual fingerprints (`exact_pdf_sha256`, `exact_page1_image_sha256`, `dHash64 <= 4`, `pixel_corr_32 >= 0.92`).
- **9 multi-doc visual near-duplicate clusters** (20 docs; all sharing 4-char Bates suffix) kept intact across **339 clusters**; `0` cross-boundary groups, `0` overlap. See [`data/splits/split_rationale.md`](data/splits/split_rationale.md).
- **Software enforcement**: `src/invoice_lab/pipeline.py` never imports `annotation_parser` (AST-tested in `tests/test_test_set_guard.py`), calls `forbid_test_gt_access(True)`, validates split manifest SHA256 before every CLI run, and refuses `invoice-lab score --split test` unless `artifacts/test_prediction_hashes.json` matches exact prediction file SHA256s.

## Environment, Hardware & Setup
- **Measured hardware**: Windows 11 Home 64-bit, AMD Ryzen 7 7435HS (8c/16t), 15.82 GB RAM (2.14–2.70 GB free during run), 147.7 GB free disk, RTX 3050 Laptop 4 GB (unused by final CPU pipeline).
- **Python**: `3.11.9` locked via `pyproject.toml` + `uv.lock` (49 packages; PyTorch **not** required for core pipeline).
- **System dependency**: Tesseract OCR `v5.4.0.20240606` with `eng` traineddata (Windows: `UB-Mannheim.TesseractOCR` or 7-Zip portable extract to `~/Tesseract-OCR`; Ubuntu/Debian: `sudo apt install tesseract-ocr tesseract-ocr-eng`; macOS: `brew install tesseract`).
- **Install & verify**:
  ```bash
  uv sync --locked --extra dev
  uv run --locked pytest
  uv run --locked ruff check src tests
  uv run --locked invoice-lab --help
  ```
- **Reproduce raw data (gitignored)**:
  ```bash
  git clone --depth 1 https://github.com/salesforce/inv-cdip data/raw/inv_cdip
  uv run --locked python src/invoice_lab/data/fetch.py
  ```

## CLI Commands (Exact Reproducible Workflow)

### Development (200 docs)
```bash
uv run --locked invoice-lab inventory
uv run --locked invoice-lab split validate
uv run --locked invoice-lab render --split dev --dpi 200
uv run --locked invoice-lab ocr --split dev --engine tesseract --preprocess original
uv run --locked invoice-lab predict --split dev --system baseline
uv run --locked invoice-lab predict --split dev --system final --ranker-model artifacts/configs/ranker_hgb.pkl
uv run --locked invoice-lab validate --split dev --system final
uv run --locked invoice-lab score --split dev --system final
uv run --locked invoice-lab label-studio export --split dev --doc-ids-file label_studio/review_subset_dev_ids.txt
```

### Freeze & Held-Out Test (150 docs)
```bash
uv run --locked invoice-lab render --split test --dpi 200
uv run --locked invoice-lab ocr --split test --engine tesseract --preprocess original
uv run --locked invoice-lab predict --split test --system baseline
uv run --locked invoice-lab predict --split test --system final
uv run --locked invoice-lab validate --split test --system baseline
uv run --locked invoice-lab validate --split test --system final
uv run --locked invoice-lab hash-test
uv run --locked invoice-lab score --split test --system baseline
uv run --locked invoice-lab score --split test --system final
```

## Outputs & Repository Layout
- **Extractions**: [`artifacts/extractions/dev.jsonl`](artifacts/extractions/dev.jsonl), [`test_baseline.jsonl`](artifacts/extractions/test_baseline.jsonl), [`test_final.jsonl`](artifacts/extractions/test_final.jsonl)
- **Grounded proposals**: [`artifacts/proposals/dev.jsonl`](artifacts/proposals/dev.jsonl) (5,008 records), [`artifacts/predictions/test_baseline_proposals.jsonl`](artifacts/predictions/test_baseline_proposals.jsonl) (293), [`test_final_proposals.jsonl`](artifacts/predictions/test_final_proposals.jsonl) (3,200)
- **Review artifacts**: [`artifacts/review/original_proposals.jsonl`](artifacts/review/original_proposals.jsonl), [`original_proposals_e3b_pre_pobox.jsonl`](artifacts/review/original_proposals_e3b_pre_pobox.jsonl)
- **Reports**: [`reports/test_baseline_metrics.json`](reports/test_baseline_metrics.json), [`test_final_metrics.json`](reports/test_final_metrics.json), [`test_comparison.csv`](reports/test_comparison.csv), [`test_per_document_disagreements.csv`](reports/test_per_document_disagreements.csv), [`reports/error_taxonomy.json`](reports/error_taxonomy.json), [`reports/post_freeze_vendor_group_breakdown.json`](reports/post_freeze_vendor_group_breakdown.json), [`reports/page_coverage_summary.json`](reports/page_coverage_summary.json), [`reports/development/ablations_v3/dev_progression_v1_to_v3.csv`](reports/development/ablations_v3/dev_progression_v1_to_v3.csv)
- **Per-page coverage sidecars** (explicit `has_proposals` / `no_proposal` for every page): [`artifacts/coverage/`](artifacts/coverage/)
- **Schemas**: 11 Draft 2020-12 schemas under [`schemas/`](schemas/)
- **Jupytext percent-format notebooks (`.py`, zero `.ipynb`)**:
  - [`01_dataset_audit.py`](notebooks/01_dataset_audit.py) | [`02_ocr_baseline.py`](notebooks/02_ocr_baseline.py) | [`03_ocr_preprocessing.py`](notebooks/03_ocr_preprocessing.py) | [`04_field_candidate_generation.py`](notebooks/04_field_candidate_generation.py) | [`05_spatial_relationships.py`](notebooks/05_spatial_relationships.py)
  - [`06_repeated_amount_analysis.py`](notebooks/06_repeated_amount_analysis.py) | [`07_table_row_grouping.py`](notebooks/07_table_row_grouping.py) | [`08_candidate_ranker_ablation.py`](notebooks/08_candidate_ranker_ablation.py) | [`09_cross_encoder_optional.py`](notebooks/09_cross_encoder_optional.py) | [`10_development_error_analysis.py`](notebooks/10_development_error_analysis.py)
- **Visual overlays**: [`evidence/screenshots/`](evidence/screenshots/) (offline Python proposal overlays on `jnkn0094`, `fjvp0060`, `frvp0060`).
- **Models & licences**: Tesseract 5.4.0 (Apache-2.0, CPU), scikit-learn `1.9.1` `HistGradientBoostingClassifier` (BSD-3-Clause, `160` trees, `max_depth=4`, `3,802` nodes, `1,981` leaves, CPU; see [`artifacts/post_freeze_metadata.json`](artifacts/post_freeze_metadata.json)), optional tested/excluded `cross-encoder/ms-marco-MiniLM-L6-v2` (Apache-2.0, `22,713,601` params, rev `233902d25c440f23af6f7d6e94d2946bac0bee0a`).

## Metrics, Normalization & Scoring Definitions
- **Primary metric — Annotated-Field Value Exact Match** (`Value Precision / Recall / F1`): Exact match on annotated INV-CDIP fields only after symmetric conservative normalization (`decimal.Decimal` for amounts, unambiguous ISO 8601 for dates, leading-zero-preserving strings for IDs). Unknown/unannotated keys are NOT treated as proven absent.
- **Conservative diagnostic — Closed-World Strict F1**: Additionally counts non-null predictions on unannotated INV-CDIP keys as FP for transparency.
- **Joint metric**: Exact normalized value **AND** correct page **AND** bounding-box `IoU >= 0.50` (scaled from INV-CDIP `image_dims` to rendered pixels), matched **at most once** via Hungarian bipartite assignment (`scipy.optimize.linear_sum_assignment`).
- **Runtime (test, CPU)**: OCR `108.01s` (`0.72 s/doc`, `89.81 MB` parent RSS); final extraction `18.67s` (`124.47 ms/doc`, `192.71 MB` peak RSS); GPU unused.

## Pending Manual Steps Before Public Submission
1. Flip GitHub repository visibility from **Private → Public** (`https://github.com/Rudranarayan666/Cmul8-assign-2-invoice`).
2. Complete the 5-minute interactive review in local Label Studio (`http://127.0.0.1:8080`), save genuine captioned UI screenshots to `evidence/label_studio/`, export `artifacts/review/reviewed_export.json`, and run `invoice-lab label-studio diff` (details in [`evidence/label_studio/README.md`](evidence/label_studio/README.md)).
3. Record the 15-minute unscripted Zoom walkthrough using [`evidence/DEMO.md`](evidence/DEMO.md) and paste the accessible link + date there.
