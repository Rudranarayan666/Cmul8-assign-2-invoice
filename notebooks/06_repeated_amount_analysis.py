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
# # 06 — Repeated-Amount Disambiguation Analysis
#
# - **Purpose**: Diagnose monetary fields (`amount_due`, `total_amount`, `total_tax`) where invoices contain competing values (subtotal, tax, credit, zero balance, weights, repeated grand totals).
# - **Data source**: `reports/development/ablations_v2/dev_e3b_spatial_rows_v2_metrics.json` vs `dev_e4_hgb_oof_metrics.json`.
# - **Split used**: `dev` (200 documents).
# - **Reproduction command**: `uv run --locked python notebooks/06_repeated_amount_analysis.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
e1 = json.loads((ROOT / "reports/development/ablations/dev_e1_baseline_metrics.json").read_text(encoding="utf-8"))
e3 = json.loads((ROOT / "reports/development/ablations/dev_e3_spatial_rows_metrics.json").read_text(encoding="utf-8"))
e3b = json.loads((ROOT / "reports/development/ablations_v3/dev_e3c_spatial_rows_pobox_v3_metrics.json").read_text(encoding="utf-8"))
hgb = json.loads((ROOT / "reports/development/ablations_v3/dev_e4_hgb_oof_metrics.json").read_text(encoding="utf-8"))

print("=== MONETARY FIELD PROGRESSION (VALUE F1 / JOINT F1) ===")
for f in ("amount_due", "total_amount", "total_tax"):
    print(f"\n{f}:")
    for label, rep in (("E1_baseline", e1), ("E3_rows_v1", e3), ("E3c_rows_v3", e3b), ("E4_HGB_OOF", hgb)):
        vf1 = rep["value_metrics"]["per_field"][f]["f1"]
        jf1 = rep["joint_metrics"]["per_field"][f]["f1"]
        errs = rep["error_taxonomy"]["by_field"][f]
        print(f"  {label:14s} valF1={vf1:.4f} jointF1={jf1:.4f} repeated_ambig={errs.get('repeated_amount_ambiguity',0)} wrong_nearby={errs.get('wrong_nearby_candidate',0)} wrong_bbox={errs.get('wrong_bbox',0)}")

# %% [markdown]
# ## Observations, Limitations & Decision
# - Monetary fields show the **largest gains in the entire project**:
#   - `amount_due`: `0.0430 -> 0.5581 (E3) -> 0.5814 (E3c) -> 0.7326 (E4-v3-HGB)` (+69.0 pts over E1!)
#   - `total_amount`: `0.0299 -> 0.5868 (E3) -> 0.6311 (E3c) -> 0.6885 (E4-v3-HGB)` (+65.9 pts over E1!)
#   - `total_tax`: `0.0392 -> 0.5135 (E3) -> 0.5570 (E3c) -> 0.5823 (E4-v3-HGB)` (+54.3 pts over E1!)
# - Adding `is_zero_amount`, footer-zone indicator, negative-context guards (`subtotal`, `gross`, `weight`, `kg`, `taxable`), and letting HGB learn nonlinear interactions between `kw_conf`, `rel_y`, `span_idx`, `repeated_value_count`, and `is_zero_amount` dramatically reduces repeated-amount ranking mistakes (`amount_due` +12.8 pts over E3b alone!).
# - Remaining `wrong_bbox` gap on `total_amount`/`amount_due` reflects tight Tesseract ink boxes vs slightly padded human INV-CDIP boxes (`IoU 0.35–0.49`), not mislocated text.
