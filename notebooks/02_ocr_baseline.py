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
# # 02 — Tesseract 5.4.0 OCR Baseline & E0 Upper-Bound Diagnostics
#
# - **Purpose**: Evaluate the frozen Tesseract 5.4.0 TSV OCR baseline (`original` rendered 200 DPI pages) and E1 flat keyword/regex extractor across all 200 development documents (312 pages).
# - **Data source**: `artifacts/ocr_baseline/dev/` (unmodified Tesseract TSV) + `reports/development/ablations/e0_ocr_only_stats.json` + `dev_e1_baseline_metrics.json`.
# - **Split used**: `dev` (200 documents; zero test access).
# - **Experiment config**: Tesseract `v5.4.0.20240606`, `eng`, PSM 3, OEM 3, `OMP_THREAD_LIMIT=1`, 4 workers, CPU.
# - **Reproduction command**:
#   ```bash
#   uv run --locked invoice-lab render --split dev --dpi 200
#   uv run --locked invoice-lab ocr --split dev --engine tesseract --preprocess original
#   uv run --locked python notebooks/02_ocr_baseline.py
#   ```

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
ocr_sum = json.loads((ROOT / "artifacts" / "ocr_baseline" / "dev" / "_ocr_run_summary.json").read_text(encoding="utf-8"))
e0 = json.loads((ROOT / "reports" / "development" / "ablations" / "e0_ocr_only_stats.json").read_text(encoding="utf-8"))
e1 = json.loads((ROOT / "reports" / "development" / "ablations" / "dev_e1_baseline_metrics.json").read_text(encoding="utf-8"))

print("=== TESSERACT RUN SUMMARY ===")
for k in ("engine_version", "lang", "psm", "oem", "docs_attempted", "docs_failed", "pages_processed", "pages_failed", "elapsed_seconds", "avg_seconds_per_doc", "avg_seconds_per_page", "peak_rss_mb_parent_proc"):
    print(f"  {k}: {ocr_sum[k]}")

print("\n=== E0 RAW OCR SUBSTRING RECALL (UPPER BOUND ON PAGE 1) ===")
print(f"mean words/page: {e0['mean_words_per_page']} (median {e0['median_words_per_page']}), empty pages: {e0['empty_pages']}")
print(f"mean word conf: {e0['mean_word_conf']} (median {e0['median_word_conf']})")
for field, st in e0["page1_gt_substring_recall_upper_bound"].items():
    print(f"  {field:24s} refs={st['refs']:3d} exact={st['exact_rate']:.4f} alnum={st['alnum_rate']:.4f}")

print("\n=== E1 FROZEN BASELINE (FLAT KEYWORD + SAME-LINE REGEX) ===")
print("value macro:", e1["value_metrics"]["macro"], "micro:", e1["value_metrics"]["micro"])
print("joint macro:", e1["joint_metrics"]["macro"], "micro:", e1["joint_metrics"]["micro"])
for field, fm in e1["value_metrics"]["per_field"].items():
    jf1 = e1["joint_metrics"]["per_field"][field]["f1"]
    print(f"  {field:24s} P={fm['precision']:.4f} R={fm['recall']:.4f} F1={fm['f1']:.4f} JointF1={jf1:.4f} null={fm['predictions_null_or_abstained']}")

# %% [markdown]
# ## Observations, Limitations & Decision
# - All 200 dev documents (312 pages) completed with 0 OCR failures in `158.21s` (`0.791s/doc`, `0.507s/page`).
# - E0 alnum substring recall shows **substantial OCR availability**: `total_tax` (`0.9167`), `total_amount` (`0.8730`), `due_date` (`0.8621`), `amount_due` (`0.8427`), `invoice_date` (`0.7990`), `invoice_number` (`0.7474`), `purchase_order_number` (`0.6042`).
# - Yet E1 flat same-line extraction collapses to **0.1797 macro value F1** (**0.1410 joint F1**), especially on monetary fields (`amount_due`: 0.0430, `total_amount`: 0.0299, `total_tax`: 0.0392) because invoice totals sit across column gaps or below headers, not immediately adjacent in raw Tesseract line text.
# - **Decision**: Keep `artifacts/ocr_baseline/` and `e1_baseline_tesseract` **frozen** as our baseline comparison anchor; address spatial line/row/column gaps next.
