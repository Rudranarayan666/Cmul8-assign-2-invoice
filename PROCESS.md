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
- **Post-test changes**: None to code, rules, thresholds, weights, or frozen model/predictions.
- **Post-test repository housekeeping**:
  - `2026-12-23T12:14:37+05:30` (`06:44:37Z`): Commit `79358d8` — hardened `.gitignore` for `*.pdf`, `.env`, `*.log`, credential patterns, and assignment PDF. Zero code/data/prediction changes.
  - `2026-12-23T07:24:45Z` (`12:54:45+05:30`): Re-run of split validator produced uncommitted timestamp-only diff in `reports/split_validation.json` (`validated_at_utc`: `05:56:45Z` → `07:24:45Z`, `valid: true`, identical manifest SHA256). Left uncommitted/preserved during audit and remediation.
- **Measured Day 1 wall-clock window** (from recorded UTC artifact/commit timestamps; active human focus minutes were NOT separately instrumented, so no active-hours figure is invented):
  - First recorded UTC timestamp: `2026-12-23T05:43:37Z` (inventory start)
  - Split manifest created: `2026-12-23T05:55:16Z` (`a84fe63` committed `05:56:56Z`)
  - Final solution freeze: `2026-12-23T06:35:22Z` (`aec11cc` committed `06:35:23Z`)
  - First test evaluation: `2026-12-23T06:39:59Z` (baseline) / `06:40:02Z` (final), after hash lock `06:39:21Z`
  - Last Day 1 commit (`79358d8`): `2026-12-23T06:44:37Z` (**61 min wall-clock span** `05:43Z–06:44Z`; last uncommitted file update `07:24:45Z`).
- **Vendor-specific template rules decision (B9)**: Vendor-specific extraction templates were **NOT implemented or tested**. Generic spatial row/column grouping + HGB ranking was chosen instead because the corpus spans `60` dev / `57` test vendor-proxy groups (most with `n=1`), making per-vendor templates prone to overfitting without reliable vendor ground truth. No vendor-template experiment results are claimed.
- **Reports completed**: `reports/test_summary.md`, `reports/test_comparison.csv`, `reports/test_per_document_disagreements.csv`, `reports/FINAL_REPORT.md`, `README.md`, `evidence/DEMO.md`.

## Day 2 — 2026-12-25 (Master Read-Only Audit & Targeted Post-Freeze P0/P1 Remediation)
- **Read-only audit**: Audited all 187 rows of `CMUL8_Implementation_Audit_Tracker.xlsx` outside repo (`../cmul8_audit_output/`). Verdict: `NOT READY` (`140 Complete / 26 Partial / 20 Missing / 1 N/A`).
- **Key findings fixed post-freeze (zero changes to frozen split, model, rules, thresholds, or test predictions)**:
  - **B1**: Updated `schemas/run_config.schema.json` to accept `frozen_at_utc` or `timestamp_utc` (`artifacts/final_solution_config.json` preserved byte-for-byte, SHA256 `38770bbf...`).
  - **B2**: Added `sha256_file_canonical_lf()` in `config.py`, dual CRLF/LF hash output in `split_guard.py` + `reports/split_manifest_canonical_lf.sha256` (Windows CRLF `18828882...` vs Git LF `08636fd3...`; identical content after LF normalization across all 6 commits).
  - **B4**: Hardened `cli.py::cmd_score` to verify BOTH `test_{system}_extraction` and `test_{system}_proposals` SHA256s before test scoring.
  - **B5**: Added `reports/post_freeze_vendor_group_breakdown.json` using non-annotation `vendor_group` proxy (caveat: not verified vendor identity; `n>=3` vs pooled tail; `test_baseline`/`test_final` micro reconciled identically to frozen reports; `dev_final` flagged as in-sample refit).
  - **B6 / B7**: Added `split_git_commit` (`a84fe63`) and canonical LF hashes to `data/splits/split_metadata.json`; added `artifacts/post_freeze_metadata.json` recording exact `ranker_hgb.pkl` specs (`scikit-learn 1.9.1`, `n_iter_=160`, `n_trees=160`, `total_nodes=3802`, `total_leaves=1981`).
  - **B8**: Added `tests/test_post_freeze_hardening.py` covering canonical LF hash, `run_config.schema.json`, proposal hash gate, and corrupt-PDF / missing-OCR failure-record retention.
  - **B9**: Documented explicitly that vendor-specific templates were NOT implemented or tested.
  - **B10**: Added explicit per-page `has_proposals` / `no_proposal` coverage sidecars under `artifacts/coverage/` + `reports/page_coverage_summary.json` (dev final: `303/9`, test final: `222/7`) without modifying frozen proposal JSONLs.
  - **B11**: Clarified metric labels (`Value Macro F1` / `Value Micro F1`) and annotated-field vs conservative closed-world diagnostic semantics across docs.
  - **A1**: Secret/redistribution scan passed (`0` API keys/tokens/private keys, `0` tracked PDFs/PNGs/GT/env/sqlite). Note: GitHub repo is currently private (unauth API HTTP 404) — manual visibility flip required.
  - **A3**: Exporting redacted genuine Google Antigravity session JSONL traces (build session `f16b46ef` + audit/remediation session `6a004fcc`) into `agent_traces/`.
- **Wall-clock time tracking**: Active human focus time not separately instrumented; exact UTC timestamps recorded in Git log and commit metadata.

### Remaining Manual User Actions
- Flip GitHub repository `https://github.com/Rudranarayan666/Cmul8-assign-2-invoice` from **Private → Public** (`A1`; `gh` CLI unavailable).
- Complete interactive 5-action review in local Label Studio (`http://127.0.0.1:8080`), save genuine captioned UI screenshots under `evidence/label_studio/`, export `artifacts/review/reviewed_export.json`, and run `invoice-lab label-studio diff` (`A2`).
- Record 15-minute unscripted Zoom demo (camera + shared screen) and paste accessible link + date in `evidence/DEMO.md` (`A4`).
