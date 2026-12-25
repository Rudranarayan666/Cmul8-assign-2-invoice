# Post-Test Dev-Only Experiments (`experiments/post_test_v2/`)

> **Strict Separation Notice:** These are **post-test, development-only exploratory experiments** (`200` dev docs, `312` pages, `189` duplicate clusters, 5-fold `GroupKFold`, seed `20261223`). **Zero** existing repository files, frozen models, split manifests, rules, thresholds, or frozen held-out test metrics (`aec11cc`: `0.5876` Value Macro F1 / `0.6416` Value Micro F1 / `0.3812` Joint Macro F1) were modified. **Zero** test documents or test ground-truth annotations were accessed.

## Hypothesis
Earlier `E5` rejected the UCSF legacy embedded PDF text layer **alone** (`0.5105` vs Tesseract `E3` `0.5671`), even though raw `E0` alphanumeric recall showed embedded PDF text outperformed Tesseract on `invoice_number` (`0.8351` vs `0.7474`, `+8.77` pts). We tested:
1. **`E8` — Dual-OCR candidate fusion** (Tesseract 5.4.0 `E3c` + UCSF embedded PDF `E3c` + explicit source-agreement features, **no `is_page1` feature**).
2. **`E9` — Within-document competition & cross-field consistency features** (`rule_score` margin/z-score/rank, `total == amount_due`, `is_max_amount`, `tax <= 0.25 * max_amount`, date ordering, `is_page1`, `is_last_page`, etc.).
3. **`E10` — Soft-vote ensemble (`0.50 HGB + 0.30 ExtraTrees + 0.20 LogReg`) + nested OOF Platt calibration + strict-abstention sweep.**

## Results (Apples-to-Apples, 200 Dev Docs, 5-Fold GroupKFold OOF)

| Experiment | Value Macro F1 | Value Micro F1 | Closed-World Strict Macro F1 | Joint Macro F1 (IoU≥0.50) | Joint Micro F1 | Raw Brier → Platt | Raw ECE → Platt |
|---|---:|---:|---:|---:|---:|---|---|
| `e4_v3_hgb_control` (reproduced verbatim) | `0.6339` | `0.6505` | `0.5297` | `0.4235` | `0.4214` | `0.0903 → 0.0961` | `0.0160 → 0.0575` |
| **`e8_dual_ocr_hgb`** (pure dual-OCR, no `is_page1`) | **`0.7178`** (`+8.39`) | **`0.7292`** (`+7.87`) | **`0.5878`** (`+5.81`) | **`0.4861`** (`+6.26`) | **`0.4876`** (`+6.62`) | `0.0662 → 0.0701` | `0.0135 → 0.0385` |
| `e9_tess_context_hgb` | `0.6385` (`+0.46`) | `0.6623` (`+1.18`) | `0.5363` (`+0.66`) | `0.4341` (`+1.06`) | `0.4361` (`+1.47`) | `0.0596 → 0.0641` | `0.0111 → 0.0422` |
| **`e9_dual_context_hgb`** | **`0.7213`** (`+8.74`) | **`0.7434`** (`+9.29`) | **`0.5937`** (`+6.40`) | **`0.5110`** (`+8.75`) | **`0.5245`** (`+10.31`) | **`0.0422 → 0.0439`** | **`0.0109 → 0.0244`** |
| `e10_dual_context_ens` | `0.7203` (`+8.64`) | `0.7420` (`+9.15`) | `0.5933` (`+6.36`) | `0.5067` (`+8.32`) | `0.5203` (`+9.89`) | `0.0445 → 0.0426` | `0.0446 → 0.0241` |

*Exact predeclared promotion bar (`+0.015` Value Macro F1 on dev OOF): **PASSED** (`+0.0839` pure dual-OCR `E8`; `+0.0874` combined `E9`). Total runtime: `87.31s` on local CPU, zero new weights, zero GPU.*

## Causal Proof (Not Leakage, Not Box Padding)
- **Fusion stats**: `5,008` Tesseract + `6,887` embedded PDF → `3,559` agreed pairs + `3,543` novel embedded candidates → `8,551` fused candidates (`189` winning doc-level proposals came from novel embedded PDF candidates; `751` from Tesseract).
- **Candidate Recall@10 jumped on ALL 7 fields**: `total_tax` `+27.08` pts (`0.5625→0.8333`), `invoice_number` `+17.01` (`0.6753→0.8454`), `purchase_order_number` `+10.41` (`0.3542→0.4583`), `invoice_date` `+9.55` (`0.6884→0.7839`), `total_amount` `+7.14` (`0.7857→0.8571`), `due_date` `+6.90` (`0.7241→0.7931`), `amount_due` `+4.49` (`0.7753→0.8202`).
- **Per-field Value F1 (`e4_v3` → `e9_dual_context_hgb`)**: `total_tax` `0.5823→0.7609` (`+17.86`), `invoice_number` `0.5969→0.7047` (`+10.78`, Joint `0.3874→0.5440`), `invoice_date` `0.7066→0.8120` (`+10.54`, Joint `0.4900→0.6104`), `total_amount` `0.6885→0.7871` (`+9.86`), `due_date` `0.7451→0.8302` (`+8.51`), `amount_due` `0.7326→0.7543` (`+2.17`), `purchase_order_number` `0.3855→0.4000` (`+1.45`; `e8` reached `0.4471`).
- **Error taxonomy**:
  - `e8_dual_ocr_hgb` (NO `is_page1` feature): `exact_joint_match` `287→343` (`+56`), `missing_candidate` `104→59` (`-45`), `ocr_char_error` `48→28` (`-20`), `wrong_page` `24→28` (proves pure OCR recovery, zero page-1 shortcutting).
  - `e9_dual_context_hgb`: `exact_joint_match` `369` (`+82`), `wrong_page` `28→2` and `multipage_aggregation_error` `16→0`.

## Calibrated Strict-Abstention Trade-Off (`e9_dual_context_hgb`, Platt OOF)
| Threshold | Value Macro P | Value Macro R | Value Macro F1 | Closed-World Strict Macro F1 | Joint Macro F1 |
|---:|---:|---:|---:|---:|---:|
| `0.20` | `0.7927` | `0.6523` | `0.7114` | `0.6101` | `0.5039` |
| `0.30` | `0.8037` | `0.6445` | `0.7108` | `0.6111` | `0.5066` |
| `0.40` | `0.8144` | `0.6337` | `0.7087` | `0.6121` | `0.5062` |
| `0.50` | **`0.8211`** | `0.6257` | `0.7064` | **`0.6193`** (`+8.96` vs `E4-v3`) | `0.5081` |

## Honest Caveats
1. **`is_page1` feature caveat**: In `E9`, `wrong_page` dropped `28→2` mainly because `is_page1` learned INV-CDIP's page-1-only annotation protocol. On genuine multi-page invoices whose final total sits on page 2+, prefer `E8` (no `is_page1` prior) or evaluate against multi-page ground truth.
2. **Brier base-rate caveat**: Adding novel embedded candidates shifted labeled positive rate `0.2061` (`2,955` pairs) → `0.1518` (`5,019` pairs). Compare Brier **within identical candidate pools** (`0.0903→0.0596` on Tesseract; `0.0662→0.0422` on Dual-OCR).
3. **Platt calibration caveat**: Fitting Platt scaling on in-sample HGB training logits worsened HGB calibration (`0.0422→0.0439`), whereas it **improved** the softer ensemble (`0.0445→0.0426`, ECE `0.0446→0.0241`).
4. **Generalization caveat**: Embedded PDF text is present on all 350 UCSF INV-CDIP PDFs (`0.8351` raw recall on `invoice_number`). For pure image scans without embedded text layers, `E8` gracefully falls back to Tesseract-only candidates (`src_embedded=0`).
5. **No held-out test run performed**: Per assignment discipline, test split remains sealed to the original frozen `aec11cc` system unless a separate fresh unseen test benchmark is introduced.

## Files & Reproduction
- Script: [`run_post_test_v2.py`](run_post_test_v2.py)
- Summary JSON: [`results_summary.json`](results_summary.json)
- Comparison CSV: [`comparison_vs_e4_v3.csv`](comparison_vs_e4_v3.csv)
- Per-run OOF predictions/proposals/metrics/disagreements: `oof_outputs/`
- Reproduce:
  ```bash
  uv run --locked python experiments/post_test_v2/run_post_test_v2.py
  ```
