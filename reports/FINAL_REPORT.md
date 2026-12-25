# Final Engineering Report (`reports/FINAL_REPORT.md`)

## 1. System Overview
`invoice-lab` is a reproducible, CPU-friendly, page-aware document-understanding pipeline for extracting seven canonical invoice-level fields from scanned INV-CDIP PDFs (`invoice_number`, `purchase_order_number`, `invoice_date`, `due_date`, `amount_due`, `total_amount`, `total_tax`), emitting grounded pixel bounding-box proposals across every page, offline Label Studio review exports, and leakage-safe evaluation reports.

Final frozen pipeline (`tag: final-solution-freeze-v1`, commit `aec11cc`):
`PyMuPDF 200 DPI render` → `Tesseract 5.4.0 TSV (original, PSM 3, OEM 3)` → `Geometric line/block/row/column layout` → `Field-specific spatial candidate generation (spatial_e3c_rows_cols_pobox_v3)` → `scikit-learn HistGradientBoostingClassifier candidate ranker (ranker_hgb.pkl, BSD-3-Clause, 160 trees, depth 4)` → `Conservative Decimal/ISO-date/identifier normalization` → `Document-level aggregation + grounded proposals JSONL`.

## 2. Dataset Audit & Frozen Split
- **Source**: `salesforce/inv-cdip@80a7c2cfb6838f4a02d04257444b528837d6fda9` (CC BY-NC 4.0) + UCSF IDL AWS Open Data (`350/350` valid PDFs, `541` pages, `74` multi-page docs up to 13 pages, `0` corrupt PDFs).
- **Upstream discrepancies caught**:
  1. `test_set.txt` lists all 350 labeled IDs (not a 150-doc held-out split).
  2. `download_data.py` has `URL_root = '<placeholder>'`, renders only page 1, and overwrites duplicate labels (`hmfk0009` has two `Invoice_date` entries — our parser preserves all occurrences).
  3. Raw labels are mixed-case (`Invoice_number`, `Purchase_order`, `Invoice_date`, `total_tax_amount`).
  4. `image_dims` is stored as a Python-list string `"[height, width, channels]"` (verified 0 OOB vs 176 OOB if swapped).
  5. All 350 UCSF PDFs already embed a legacy searchable text layer.
- **Frozen 200/150 split** (commit `a84fe63`, tag `split-freeze-v1`, seed `20261223`, SHA256 `18828882a5fe3ba50bacb5a694816d0ecdc8fea0c188ed1060af438e7cf22730`):
  - Built purely from non-annotation metadata and visual fingerprints (`exact_pdf_sha256`, `exact_page1_image_sha256`, `dHash64 <= 4`, `pixel_corr_32 >= 0.92`).
  - Detected **9 multi-doc near-duplicate clusters** (20 docs; all sharing 4-char Bates suffix). Zero cross-boundary clusters, zero overlap, 200 dev / 150 test exact.
  - Compromise noted: tiny rare layout strata favored `dev` under greedy allocation; `test` holds all 5 major layout strata.

## 3. Development Results (200 Dev Docs, 312 Pages — Separate from Test!)

| Experiment | Method | Value Macro F1 | Value Micro F1 | Closed-World Strict Macro F1 | Joint Macro F1 (IoU≥0.50) | Decision |
|---|---|---|---|---|---|---|
| `E0` | Raw Tesseract alnum substring recall | `0.604–0.917` (upper bound) | — | — | — | Baseline anchor |
| `E1` | Frozen Tesseract + flat keyword/regex | `0.1797` | `0.2070` | `0.1642` | `0.1410` | **Baseline** |
| `E2` | + Line grouping & right/below proximity | `0.2840` | `0.3376` | `0.2557` | `0.1706` | Superseded |
| `E3` | + Visual rows/cols + footer zone + negative guards | `0.5671` | `0.5936` | `0.4777` | `0.3904` | Superseded |
| `E3b` | + Multi-digit amount fix, y-band slice, synonyms, `0.00`/year guards | `0.5887` | `0.6161` | `0.4952` | `0.3887` | Superseded |
| `E3c` | + `PO Box` guard (45/200 dev docs affected) | `0.6029` | `0.6241` | `0.5092` | `0.4014` | **Candidate generator** |
| `E4-LogReg` | `E3c` + 5-fold GroupKFold LogisticRegression | `0.6205` | `0.6432` | `0.5198` | `0.4091` | Rejected (behind HGB) |
| **`E4-HGB`** | **`E3c` + 5-fold GroupKFold HistGradientBoosting** | **`0.6339`** | **`0.6505`** | **`0.5297`** | **`0.4235`** | **SELECTED** |
| `E5` | Legacy UCSF embedded PDF text + `E3` | `0.5105` | — | — | `0.3642` | Excluded (-5.66 vs `E3`) |
| `E5b` | 7-mode preprocessing screening (40 stratified dev docs, p1) | best alnum `0.7133` vs `0.7832` (`original`) | — | — | — | Excluded (all hurt raw OCR) |
| `E6` | `ms-marco-MiniLM-L6-v2` zero-shot / fused `HGB+CE` | `0.4862` / `0.6347` | — | — | `0.3142` / `0.4196` | **Excluded** (+0.0008 val, -0.0039 joint) |
| `E7` | Heavy neural table/layout detector | Not run | — | — | — | Skipped (geometric rows already +30.5 pts CPU) |

## 4. Held-Out Test Results (150 Test Docs, 229 Pages — Hashed Before Scoring!)

*(Test predictions saved & SHA256-hashed at `2026-12-23T06:39:21Z` under commit `aec11cc` before opening any test ground truth. Zero post-test tuning.)*

- **Baseline (`test_baseline`)**: Value Macro F1 **`0.1901`** | Value Micro F1 **`0.2353`** | Closed-World Strict Macro F1 `0.1714` | Joint Macro F1 **`0.1312`** | Joint Micro F1 `0.1538`
- **Final (`test_final`)**: Value Macro F1 **`0.5876`** (**+39.75 pts**) | **Value Micro F1 `0.6416`** | Closed-World Strict Macro F1 **`0.4908`** (**+31.94 pts**) | Joint Macro F1 **`0.3812`** (**+25.00 pts**) | **Joint Micro F1 `0.4162`**

*(Primary metrics score annotated INV-CDIP fields only; Closed-World Strict metrics are conservative diagnostics treating predictions on unannotated keys as FP without assuming unknown = proven absent. Original `reports/test_*_metrics.json` remain unmodified.)*

### Generalization Analysis (Dev OOF vs Held-Out Test)
- **Micro Value F1**: Dev `0.6505` → Test **`0.6416`** (`-0.89 pt` gap — strong generalization!).
- **Micro Joint F1**: Dev `0.4214` → Test **`0.4162`** (`-0.52 pt` gap — strong generalization!).
- **Macro Value F1**: Dev `0.6339` → Test **`0.5876`** (`-4.63 pt` gap), driven largely by small-sample variance on the two rarest fields:
  - `due_date` (`n=26` test refs): `0.7451 → 0.4737`
  - `total_tax` (`n=25` test refs): `0.5823 → 0.4878`
  - Meanwhile `invoice_date` (`n=144`) rose `0.7066 → 0.7846` and `purchase_order_number` (`n=37`) rose `0.3855 → 0.5152`!

### Test Breakdowns by Subgroup (`test_final`)
- **By page count**: `1_page` (`n=115`) Val F1 **`0.6551`**, Joint F1 **`0.4545`** | `multi_page` (`n=35`) Val F1 **`0.5992`**, Joint F1 **`0.2954`** (page-1-only GT penalizes multi-page hits on pages ≥ 2).
- **By layout**: `single_page__portrait__sparse_header` (`n=101`) Val F1 **`0.6728`** | `two_pages__portrait__sparse_header` (`n=21`) **`0.6525`** | `single_page__portrait__dense_header` (`n=10`) **`0.5797`** | `multi_3plus__portrait__sparse_header` (`n=14`) **`0.5208`** | `single_page__landscape__sparse_header` (`n=4`) **`0.3636`**.
- **By scan quality**: `low_contrast_or_degraded` (`n=44`) **`0.7067`** | `standard_scan` (`n=103`) **`0.6120`** | `heavy_ink_or_noisy` (`n=2`) **`0.7692`** | `clean_sharp` (`n=1`) **`0.6667`**.
- **By vendor proxy group** (post-freeze diagnostic addendum [`reports/post_freeze_vendor_group_breakdown.json`](post_freeze_vendor_group_breakdown.json); PDF metadata/Bates proxy, NOT verified vendor identity): `57` unique test proxy groups (`9` with `n>=3`, `48` pooled tail `n<3`).
- **Vendor-specific templates**: **Not implemented or tested** (`60` dev / `57` test proxy groups, mostly `n=1`; generic layout + HGB ranker prioritized to avoid overfitting rare vendors).

### Candidate Retrieval vs Ranking (Test)
`total_amount` R@10 **`0.7423`** vs R@1 `0.6495`; `amount_due` R@10 **`0.7069`** vs R@1 `0.5690`; `invoice_date` R@10 **`0.7343`** vs R@1 `0.7133`; `invoice_number` R@10 **`0.6434`** vs R@1 `0.5734`; `purchase_order_number` R@10 **`0.5135`**; `total_tax` R@10 **`0.4800`**; `due_date` R@10 **`0.4231`**.

## 5. What Worked, What Didn't, and Honest Failure Modes
- **Helped most**:
  1. Visual row/column grouping across column gaps (`+28.31` dev val F1 over line-only grouping).
  2. Tabular `HistGradientBoosting` learning nonlinear interactions between `kw_conf`, `rel_y`, `is_zero_amount`, `repeated_value_count`, and field indicators (`+3.10` dev val F1 over heuristic rule score in 2.07s CPU).
  3. Visual inspection of `dev` overlays catching `PO Box` false positives (`45/200` dev docs → `purchase_order_number` dev F1 `+10.0 pts`, test F1 `0.5152`).
- **Did NOT help**:
  1. **Image preprocessing transforms** (all 6 hurt raw Tesseract E0 recall on archival 1-bit scans; fixed a thread-safe temp-file collision bug during testing).
  2. **Legacy embedded PDF text layer** (`-5.66` dev val F1 vs fresh Tesseract 5.4.0).
  3. **Zero-shot / fused cross-encoder (`ms-marco-MiniLM-L6-v2`)** (`-14.77` zero-shot; `+0.0008` val / `-0.0039` joint fused).
- **Primary remaining failure modes (test)**:
  1. **`wrong_bbox` (93)**: Majority are tight Tesseract ink boxes vs padded human GT boxes (IoU 0.35–0.49), deliberately left unpadded rather than gaming IoU.
  2. **`missing_candidate` (74)** & **`ocr_char_error` (38)**: Degraded dot-matrix/faxed glyphs (`04/15/1993` → `94 71571993`), stamps, and handwritten overwrites (`frvp0060`, `fjvp0060`).
  3. **`wrong_nearby_candidate` (65)** & **`repeated_amount_ambiguity` (22)**: Credit adjustments, weights, subtotals, and work orders (`W/O`).
  4. **`wrong_page` (18)** & **`multipage_aggregation_error` (13)**: Multi-page documents scored against page-1-only INV-CDIP ground truth.

## 6. Runtime, Memory & Constraints
- **Total corpus processed**: `350/350` PDFs, `541/541` pages, `0` failures.
- **Test OCR**: `108.01s` (`0.720 s/doc`, `0.472 s/page`, `89.81 MB` parent RSS, CPU 4 workers).
- **Test Final Extraction**: `18.670s` (`124.47 ms/doc`, `192.71 MB` peak RSS, CPU only, no GPU used).
- **Parameter / Licence constraint**: Tesseract 5.4.0 (Apache-2.0) + scikit-learn `HistGradientBoostingClassifier` (BSD-3-Clause, 160 trees, depth 4) — well within `<= 4B` params, zero paid APIs, 100% local CPU runnable.

## 7. Label Studio Review & Human-in-the-Loop Status
- **Offline export verified**: 14 tasks covering 10 varied `dev` docs (`0` schema errors, `41/41` pixel↔percentage round-trips IoU≥0.99).
- **Local server**: `label-studio==1.23.2` (pinned `sentry-sdk==2.29.1`) running on `http://127.0.0.1:8080`.
- **Honest blocker**: Automated Chrome UI interaction/screenshots were blocked because Chrome remote debugging (`DevToolsActivePort`) was unavailable; no fabricated review logs or screenshots were created. Manual 5-minute capture steps documented in [`evidence/label_studio/README.md`](../evidence/label_studio/README.md).
- **Visual inspection already drove a real pipeline improvement**: inspecting `dev_jnkn0094_p1_proposal_overlay.png` caught `PO Box 10529`, eliminating 45 dev FPs before freeze.

## 8. Recommendations & Next Steps
- **Auto-accept safely**: High-agreement header dates (`invoice_date` test P `0.8793`) and well-anchored IDs with wide top-2 margin.
- **Route to human review**: Sparse fields (`due_date`, `total_tax`, `purchase_order_number`), low OCR confidence, negative/credit amounts, handwritten overrides, and multi-page invoices.
- **Next engineering investments** (strictly post-test experiments, not tuned on current test split):
  1. Fine-tune a small Apache-2.0 OCR-aware layout/token classifier (e.g., LayoutLMv3-base, ~133M params) or compact VLM (<= 2B) **only** on dev + synthetic/unlabeled INV-CDIP (`train_set.txt` 200k docs) to handle handwriting/stamps and missing labels.
  2. Calibrate HGB probabilities via out-of-fold Platt/isotonic scaling for principled auto-accept thresholds.
  3. Add explicit page-1 vs document-level annotation metadata in multi-page benchmarks so later pages aren't penalized as errors.
  4. Replace `pytest` fixture gaps with genuine exported `reviewed_export.json` + `review_changes.jsonl` and captioned Label Studio UI screenshots before final repo submission.

## 9. Post-Test Experiments
- None performed. Held-out test scores above reflect the exact first and only run of commit `aec11cc`. Post-freeze repository housekeeping (`.gitignore` hardening `79358d8`, schema/hash/coverage/documentation remediation) modified zero models, rules, thresholds, split IDs, or frozen test predictions.
