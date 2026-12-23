# Engineering Process Log (`PROCESS.md`)

All timestamps are real UTC/IST execution times recorded as work occurred. Nothing is backdated.

## Day 1 — 2026-12-23 (Inventory, Schema Audit, Frozen Split, Package & Schemas)

### Environment & Dataset Inventory
- **UTC start**: `2026-12-23T05:43:37Z` (`11:13:37+05:30`)
- **Workspace**: Empty directory initially; initialized Git repository (`core.autocrlf=input`).
- **Assignment PDF located**: `CMUL8-AI-Engineering-Assignment.pdf` (3 pages, inspected verbatim).
- **Hardware**: Windows 11 Home 64-bit, AMD Ryzen 7 7435HS (8 cores / 16 logical), 15.82 GB RAM (2.14–2.70 GB free during session — noted as memory constraint), 147.8 GB free disk, NVIDIA GeForce RTX 3050 Laptop GPU (4096 MiB VRAM, driver 566.07, CUDA 12.7).
- **Initial tools missing**: `uv`, `tesseract`, `pdftoppm`, `pdfinfo`, `gs`, `label-studio`. Installed `uv 0.14.0` via winget; created `.venv` with CPython `3.11.9`.
- **Blocker encountered**: `winget install UB-Mannheim.TesseractOCR` exited with code 2 leaving an incomplete stub (`tesseract.exe` + `libtesseract-5.dll` only, missing `tessdata`). Installing UB-Mannheim Tesseract 5.4.0.20240606 to `<USER_HOME>\Tesseract-OCR` in progress.

### Upstream INV-CDIP Verification & Download
- Cloned `https://github.com/salesforce/inv-cdip` at commit `80a7c2cfb6838f4a02d04257444b528837d6fda9` (CC BY-NC 4.0).
- Verified upstream `test_set.txt` lists all **350** labeled IDs (not the 150-doc held-out split).
- Verified upstream `download_data.py` contains `URL_root = '<placeholder>'`, renders only `last_page=1`, and overwrites duplicate labels inside `read_annotation()`.
- Discovered live public PDF host: UCSF Industry Documents Library AWS Open Data Registry (`https://ucsf-idl-dataset.s3.amazonaws.com/{a}/{b}/{c}/{d}/{id}/{id}.pdf`). Note: `download.industrydocuments.ucsf.edu` failed SSL certificate verification (expired cert); S3 HTTPS endpoint succeeded with valid SSL.
- Downloaded **350/350** valid `%PDF-` files (`22.64 MB`, `0` failed) in `59.92s` via `src/invoice_lab/data/fetch.py`. Recorded SHA256 hashes and URLs in `data/metadata/download_manifest.json`. Raw PDFs and raw annotations kept gitignored.

### Structural Schema Audit (`tag_values_inspected: false`)
- `350/350` JSONs match `test_set.txt` IDs exactly; `1,263` total occurrences.
- Top-level keys: `Fields` (list) and `image_dims` (Python-list string `"[height, width, channels]"`, verified 0 OOB as H×W vs 176 OOB if swapped).
- Exact raw labels differ from README prose: `Invoice_number` (337), `Invoice_date` (343), `Purchase_order` (85), `amount_due` (147), `total_amount` (223), `total_tax_amount` (73), `due_date` (55).
- Duplicate label doc: **`hmfk0009`** has 2 `Invoice_date` occurrences (lossless parser preserves both).
- Field coverage per doc: 1–6 fields (`documents_with_all_7_fields: 0`); `key.tag` is null with no `key.bbox` in 40 occurrences.
- PDF corpus audit: **541 total pages** across 350 PDFs; **74 multi-page docs** (max 13 pages); **0 corrupt PDFs**; **350/350 PDFs contain an embedded searchable text layer** (recorded as an experimental baseline observation — fresh Tesseract TSV still run first).
- Field selection: All 7 canonical fields chosen (`artifacts/chosen_fields.json`).

### Frozen 200 / 150 Split (BEFORE any extraction experiments)
- Created at UTC `2026-12-23T05:55:16Z` using `group_aware_stratified_greedy_v1`, seed `20261223`, non-annotation metadata + visual fingerprints only (`exact_pdf_sha256`, `exact_page1_image_sha256`, `dHash64 <= 4`, `pixel_corr_32 >= 0.92`).
- Detected **9 multi-doc visual near-duplicate clusters** (339 total clusters; all 9 share 4-char Bates suffix, 0 exact PDF SHA256 collisions). Kept all clusters intact.
- Validated at UTC `2026-12-23T05:55:18Z`: 200 dev, 150 test, 350 unique, 0 overlap, 0 cross-boundary clusters.
- `frozen_split_manifest.csv` SHA256: `18828882a5fe3ba50bacb5a694816d0ecdc8fea0c188ed1060af438e7cf22730`
- `frozen_split_manifest.json` SHA256: `e1426aee864308bc697b6c1e8e94f3a9fd60ed7e295f457fd56463001f415c8e`
- Noted layout imbalance compromise on tiny rare strata (detailed in `data/splits/split_rationale.md`); no post-hoc edits.

### Package, Schemas & Tests
- Created `pyproject.toml`, `uv.lock` (Python 3.11.9, 49 packages locked), 11 Draft 2020-12 JSON Schemas under `schemas/`, modular `src/invoice_lab/` package, `DATA_CONTRACTS.md`, `LICENSES_AND_DATA.md`, and 9 test files under `tests/`.
- `ruff check src tests`: 0 errors (fixed 20 auto-fixable lint issues + ignored Typer `B008`).
- `pytest`: 20 passed, 1 skipped (real dev outputs not yet run), 0 warnings.
- Fixed test `test_prediction_module_does_not_import_annotation_parser` to use AST import checking instead of naive substring search (docstring false positive).

### Development Pipeline, Experiments & Visual Review (UTC `2026-12-23T05:57Z–06:32Z`)
- **Portable Tesseract 5.4.0 fix**: `7-Zip` extracted official `UB-Mannheim` `tesseract-ocr-w64-setup-5.4.0.20240606.exe` into `<USER_HOME>\Tesseract-OCR` (`eng`, `osd`, leptonica-1.84.1, AVX2).
- **Coordinate alignment check**: `200/200` dev docs rendered at `200 DPI` (`312` pages, `0` failed, `99.86s`, `350.48 MB` peak RSS) matched INV-CDIP `image_dims` within 5 px (`199/200` exact `1.000×1.000`).
- **Frozen Tesseract baseline OCR (`dev`)**: `200/200` docs, `312/312` pages, `0` failed, `158.21s` (`0.791 s/doc`, `0.507 s/page`, `91.25 MB` parent RSS, `OMP_THREAD_LIMIT=1`, 4 workers).
- **Controlled dev ablation progression (all 200 dev docs, 312 pages)**:
  - `E0` raw OCR alnum recall upper bound: `0.6042` (`purchase_order_number`) to `0.9167` (`total_tax`).
  - `E1` frozen baseline (`baseline_e1_keyword_regex_v1`): **0.1797** macro value F1 | **0.1642** strict | **0.1410** joint (IoU≥0.50).
  - `E2` spatial line grouping (`spatial_e2_lines_v1`): **0.2840** val F1 | **0.1706** joint F1 (`+10.43` pts).
  - `E3` visual rows/cols + footer zone + negative guards (`spatial_e3_rows_cols_v1`): **0.5671** val F1 | **0.4777** strict | **0.3904** joint F1 (`+38.74` pts vs E1).
  - `E3b` dev-error-driven fixes (amount truncation regex `41769 .00`, tight y-band slice for split dates like `May 31, 1990`, spaced-hyphen IDs `CO - 06`, missing synonyms `taxes`/`inv.`/`p.o.#`, hyphen-date ID guard, `0.00` total penalty, year bound `1950–2028`): **0.5887** val F1 | **0.3887** joint F1.
  - `E3c` visual-inspection fix (`PO Box` guard after inspecting `jnkn0094` revealed **45/200** dev docs matched `PO Box` as `purchase_order_number`): **0.6029** val F1 | **0.5092** strict | **0.4014** joint F1 (`PO` F1 `0.2857 -> 0.3855`, `pred_on_unannotated` `71 -> 41`).
  - `E4-v3-LogReg` (5-fold `GroupKFold` OOF, 2,955 pairs, 189 clusters): **0.6205** val F1 | **0.5198** strict | **0.4091** joint F1 (`0.277s` CPU).
  - `E4-v3-HGB` (5-fold `GroupKFold` OOF, 2,955 pairs, 189 clusters): **0.6339** val F1 (**+45.42 pts vs E1**) | **0.5297** strict | **0.4235** joint F1 (**+28.25 pts vs E1**, `2.069s` CPU).
  - `E5` legacy UCSF embedded PDF text + `E3`: **0.5105** val F1 (`-5.66` vs Tesseract `E3`), **0.3642** joint F1 — excluded.
  - `E5b` 7-mode preprocessing screening (40 stratified dev docs, p1): initial parallel run hit temp-file collision bug (`cleanup_tmp` shared `.tmp_page_001_<mode>.png` across 4 threads); fixed with unique per-call uuid name and re-ran cleanly (`0` errors). `original` dominated raw OCR alnum recall (`0.7832` vs `0.6224–0.7133`). Excluded all transforms (`preprocess_mode = "original"` retained).
  - `E6` optional cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`, rev `233902d25c440f23af6f7d6e94d2946bac0bee0a`, `22,713,601` params, Apache-2.0, CPU isolated venv, 5,008 `E3c` candidate pairs, `45.55s` infer + `76.84s` cold load): zero-shot CE `0.4862` val F1 / `0.3142` joint F1; fused `HGB + CE` `0.6347` val F1 (`+0.0008` apples-to-apples vs `E4-v3-HGB` `0.6339`), `0.4196` joint F1 (`-0.0039`). **EXCLUDED** (fails predeclared `+0.020` threshold).
  - `E7` neural table/layout detector: skipped intentionally (lightweight geometric row/col grouping already recovered `+30.5` F1 pts over line grouping in `<0.1 s/doc` CPU; invoice-level task does not need line-item table parsing).
- **Important localization observation**: Dev `wrong_bbox` analysis showed most failures on exact-value TPs sit right on top of the target text with IoU `0.35–0.49` because Tesseract wraps ink tightly while human INV-CDIP annotators drew ~8–12 px padding. Left boxes **unpadded** intentionally to avoid gaming IoU.
- **Label Studio integration**: Installed `label-studio==1.23.2` as isolated `uv` tool (pinned `sentry-sdk<2.30` to bypass upstream `send_default_pii` incompatibility with `sentry-sdk 3.x`). Exported 14 tasks across 10 varied dev docs (`label_studio/import_tasks.json`, `0` schema errors, `41/41` coordinate round-trips IoU≥0.99). Kept pre-PO-Box proposals as `artifacts/review/original_proposals_e3b_pre_pobox.jsonl` and current `e3c+hgb` proposals as `artifacts/review/original_proposals.jsonl`.
- **Verification**: `pytest` **21 passed** (`0` skipped), `ruff check src tests` **0 errors**, all **10/10 Jupytext `.py` notebooks** executed cleanly (`0` `.ipynb` files).

### Freeze & Held-Out Test Evaluation (UTC `2026-12-23T06:34Z–06:40Z`)
- **Pre-test dev commit**: `9bf3bbc` + CLI path fix `c3890cf` (`git_dirty: false`).
- **Final solution freeze commit**: `aec11cc9c20560b6b21a53a5bd1d48759cbdafab` (`tag: final-solution-freeze-v1`, UTC `2026-12-23T06:35:22Z`, `artifacts/final_solution_config.json`, `uv_lock_sha256: 5b3351ec55f42881d2bfdab4452907ffa6ec1f2c4f0e504e751c88ce4904a004`, `ranker_hgb.pkl` sha256 `2fd9a9f8...`).
- **Test rendering & Tesseract 5.4.0 OCR**: `150/150` docs, `229/229` pages, `0` failed, `108.01s` (`0.720 s/doc`, `0.472 s/page`, `89.81 MB` parent RSS).
- **Test baseline inference (`E1`)**: `150/150` records, `293` proposals, `10.457s` (`69.71 ms/doc`, `91.90 MB` peak RSS), schema-valid (`0` errors).
- **Test final inference (`E3c + ranker_hgb`)**: `150/150` records, `3,200` proposals, `18.670s` (`124.47 ms/doc`, `192.71 MB` peak RSS), schema-valid (`0` errors).
- **Pre-scoring hash lock (`artifacts/test_prediction_hashes.json`)**: UTC `2026-12-23T06:39:21.874623Z`.
- **First & only held-out test scoring**:
  - `test_baseline`: `0.1901` val macro F1 | `0.1714` strict macro F1 | `0.1312` joint macro F1.
  - `test_final`: **`0.5876` val macro F1** (`+39.75 pts`) | **`0.6416` val micro F1** | **`0.4908` strict macro F1** | **`0.3812` joint macro F1** (`+25.00 pts`) | **`0.4162` joint micro F1**.
- **Post-test changes**: None. Zero rules, weights, thresholds, or models modified after scoring test.
- **Reports completed**: `reports/test_summary.md`, `reports/test_comparison.csv`, `reports/test_per_document_disagreements.csv`, `reports/FINAL_REPORT.md`, `README.md`, `evidence/DEMO.md`.

### Remaining Manual User Actions
- Complete 5-minute manual review in running local Label Studio (`http://127.0.0.1:8080`) for genuine UI screenshots, `reviewed_export.json`, and `review_changes.jsonl`.
- Record 15-minute Zoom walkthrough (`evidence/DEMO.md`) and add link.
- Optionally export & redact real coding-agent session JSONL into `agent_traces/`.
