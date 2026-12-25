# Held-Out Test Evaluation Summary (`reports/test_summary.md`)

- **Frozen solution commit**: `aec11cc9c20560b6b21a53a5bd1d48759cbdafab` (`tag: final-solution-freeze-v1`, parent clean code commit `c3890cf0f3c341b751c019d9ae118100ce003377`)
- **Frozen split manifest SHA256**: Windows CRLF `18828882a5fe3ba50bacb5a694816d0ecdc8fea0c188ed1060af438e7cf22730` | Canonical LF / Git blob `08636fd3f9dc5291f17663e5dabfbf463027de2504faaf7e97ae4c2f8a6bc071`
- **Prediction hashing UTC**: `2026-12-23T06:39:21.874623+00:00` (`artifacts/test_prediction_hashes.json`)
- **Documents attempted / completed / failed / scored**: `150 / 150 / 0 / 150` (`229` total pages rendered and OCR'd; `222` pages with proposals, `7` continuation pages explicitly tracked as `no_proposal` in `artifacts/coverage/test_final_page_coverage.jsonl`)
- **Zero post-test tuning performed.** *(Primary metrics score annotated INV-CDIP fields only; Closed-World Strict metrics are conservative diagnostics treating predictions on unannotated keys as FP — unannotated ≠ proven absent.)*

## Macro & Micro Comparison (Same 150 Docs, 229 Pages, 7 Fields)

| System | Value Macro P / R / F1 | Value Micro F1 | Closed-World Strict Macro F1 | Joint Macro F1 (IoU≥0.50) | Joint Micro F1 |
|---|---|---|---|---|---|
| `test_baseline` (Tesseract 5.4.0 + flat E1) | `0.7466 / 0.1252 / 0.1901` | `0.2353` | `0.1714` | `0.1312` | `0.1538` |
| **`test_final` (Tesseract 5.4.0 + E3c + HGB)** | **`0.6796 / 0.5294 / 0.5876`** | **`0.6416`** | **`0.4908`** | **`0.3812`** | **`0.4162`** |
| **Delta (`final - baseline`)** | **`+0.3975` macro F1** | **`+0.4063` micro F1** | **`+0.3194`** | **`+0.2500`** | **`+0.2624`** |

## Per-Field Test Results (`test_final` vs `test_baseline`)

| Field | Refs | Base Value F1 | Final Value P | Final Value R | Final Value F1 | Δ vs Base | Final Joint F1 (IoU≥0.50) | Cand R@10 |
|---|---|---|---|---|---|---|---|---|
| `invoice_number` | 143 | `0.3158` | `0.5899` | `0.5734` | `0.5816` | `+0.2658` | `0.3546` | `0.6434` |
| `purchase_order_number` | 37 | `0.3000` | `0.5862` | `0.4595` | `0.5152` | `+0.2152` | `0.3636` | `0.5135` |
| `invoice_date` | 144 | `0.2659` | `0.8793` | `0.7083` | `0.7846` | `+0.5187` | `0.6000` | `0.7343` |
| `due_date` | 26 | `0.0741` | `0.7500` | `0.3462` | `0.4737` | `+0.3996` | `0.3684` | `0.4231` |
| `amount_due` | 58 | `0.0984` | `0.6346` | `0.5690` | `0.6000` | `+0.5016` | `0.3273` | `0.7069` |
| `total_amount` | 97 | `0.1333` | `0.6923` | `0.6495` | `0.6702` | `+0.5369` | `0.3617` | `0.7423` |
| `total_tax` | 25 | `0.1429` | `0.6250` | `0.4000` | `0.4878` | `+0.3449` | `0.2927` | `0.4800` |

## Runtime & Memory (Test, CPU)
- **Tesseract 5.4.0 OCR** (4 workers, `OMP_THREAD_LIMIT=1`): `108.01s` total (`0.720 s/doc`, `0.472 s/page`, `89.81 MB` parent RSS).
- **Baseline extraction (`E1`)**: `10.457s` (`69.71 ms/doc`, `91.90 MB` peak RSS).
- **Final extraction (`E3c + ranker_hgb`)**: `18.670s` (`124.47 ms/doc`, `192.71 MB` peak RSS).
- **GPU memory**: `null` (final inference runs 100% on CPU).

## Test Error Taxonomy (`test_final`, Annotated Refs)
`exact_joint_match: 205`, `wrong_bbox: 93`, `missing_candidate: 74`, `wrong_nearby_candidate: 65`, `ocr_char_error: 38`, `repeated_amount_ambiguity: 22`, `wrong_page: 18`, `multipage_aggregation_error: 13`, `wrong_field_selected: 1`.

*Note on `candidate_recall.refs`*: `invoice_date` shows `144` annotated occurrences (`hmfk0009` has 2 `Invoice_date` entries) vs `143` unique documents in `candidate_recall` (evaluates primary occurrence `g0` per doc).

Machine-readable sources: [`test_baseline_metrics.json`](test_baseline_metrics.json), [`test_final_metrics.json`](test_final_metrics.json), [`test_comparison.csv`](test_comparison.csv), [`test_per_document_disagreements.csv`](test_per_document_disagreements.csv), [`post_freeze_vendor_group_breakdown.json`](post_freeze_vendor_group_breakdown.json).
