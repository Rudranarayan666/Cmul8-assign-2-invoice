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

### Next Steps
- Complete split-freeze commit and record commit hash.
- Verify Tesseract user-dir install (`--version` and `eng` traineddata).
- Render all pages of all 200 dev PDFs and run Tesseract TSV baseline OCR.
