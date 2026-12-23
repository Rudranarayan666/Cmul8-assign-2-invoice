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
# # 10 — Development Error Analysis (`E4-v2-HGB OOF`)
#
# - **Purpose**: Break down remaining failure modes on the 200 development documents by field, error taxonomy category, IoU distribution, scan quality, layout group, and page count before freezing the final solution.
# - **Data source**: `reports/development/ablations_v2/dev_e4_hgb_oof_metrics.json` and `dev_e4_hgb_oof_disagreements.csv`.
# - **Split used**: `dev` (200 documents; zero test access).
# - **Reproduction command**: `uv run --locked python notebooks/10_development_error_analysis.py`

# %%
import csv
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
m = json.loads((ROOT / "reports/development/ablations_v3/dev_e4_hgb_oof_metrics.json").read_text(encoding="utf-8"))

print("=== OVERALL ERROR TAXONOMY (ANNOTATED GT REFS) ===")
for cat, cnt in m["error_taxonomy"]["overall"].items():
    print(f"  {cat:34s}: {cnt}")

print("\n=== IoU DISTRIBUTION ON SELECTED PREDICTIONS ===")
for f, lm in m["localization_metrics"]["per_field"].items():
    print(f"  {f:24s} page_acc={lm['correct_page_rate']:.4f} iou={lm['iou_distribution']}")

print("\n=== BREAKDOWN BY SCAN QUALITY GROUP ===")
for grp, vals in m["breakdowns"]["by_scan_quality_group"].items():
    print(f"  {grp:28s} docs={vals['docs']:3d} val_F1={vals['value']['f1']:.4f} joint_F1={vals['joint']['f1']:.4f}")

print("\n=== BREAKDOWN BY PAGE COUNT ===")
for grp, vals in m["breakdowns"]["by_page_count"].items():
    print(f"  {grp:28s} docs={vals['docs']:3d} val_F1={vals['value']['f1']:.4f} joint_F1={vals['joint']['f1']:.4f}")

# %%
# Diagnostic: among wrong_bbox disagreements where value IS exact match, how many have IoU in [0.30, 0.50)?
with (ROOT / "reports/development/ablations_v3/dev_e4_hgb_oof_disagreements.csv").open(encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
wb = [r for r in rows if r["error_category"] == "wrong_bbox" and r["iou"] != ""]
ious = [float(r["iou"]) for r in wb]
near_miss = sum(1 for x in ious if 0.30 <= x < 0.50)
zero_miss = sum(1 for x in ious if x < 0.05)
print(f"\nwrong_bbox total={len(wb)} | IoU in [0.30,0.50)={near_miss} ({near_miss/max(len(wb),1):.1%}) | IoU < 0.05 (different occurrence on page)={zero_miss}")

# %% [markdown]
# ## Key Failure-Mode Takeaways
# 1. **Tight OCR box vs padded human GT box**: A substantial share of `wrong_bbox` cases sit directly on the exact correct text with IoU `0.30–0.49` because Tesseract tightly wraps ink pixels while human annotators drew ~8–12 px padding. Boxes are intentionally left **unpadded** so we do not game IoU against test GT.
# 2. **OCR character errors on degraded historical scans**: Missing digits/letters (`8`->`3`, `O`->`0`, broken decimals) remain hard limits of CPU Tesseract 5.4.0 on faxed/stamped 1980s–1990s scans.
# 3. **Sparse / ambiguous fields**: `purchase_order_number` (48 dev refs) and `total_tax` (48 dev refs) carry high variance and benefit most from human review in Label Studio.
# 4. **Multi-page aggregation**: Because INV-CDIP annotates page 1 only while our pipeline processes all pages (312 dev pages across 200 docs), later-page matches produce `wrong_page` / `multipage_aggregation_error` against page-1 GT even when the later page genuinely contains an invoice summary.
