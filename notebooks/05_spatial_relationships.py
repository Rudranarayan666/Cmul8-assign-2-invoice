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
# # 05 — Spatial Relationships & OCR Source Ablation (E2 vs E3 vs E5 Embedded PDF)
#
# - **Purpose**: Measure the impact of geometric line/row/column reasoning and compare fresh Tesseract 5.4.0 TSV OCR against the legacy UCSF embedded PDF text layer (`pymupdf` word boxes).
# - **Data source**: `reports/development/ablations/` + `e5_embedded_ocr_stats.json` + `dev_e5_embedded_pdf_e3_metrics.json`.
# - **Split used**: `dev` (200 documents, all 312 pages).
# - **Reproduction command**: `uv run --locked python notebooks/05_spatial_relationships.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
paths = {
    "E1_flat_tesseract": ROOT / "reports/development/ablations/dev_e1_baseline_metrics.json",
    "E2_lines_tesseract": ROOT / "reports/development/ablations/dev_e2_spatial_lines_metrics.json",
    "E3_rows_cols_tesseract": ROOT / "reports/development/ablations/dev_e3_spatial_rows_metrics.json",
    "E5_rows_cols_embedded_pdf": ROOT / "reports/development/ablations/dev_e5_embedded_pdf_e3_metrics.json",
}
print(f"{'System':28s} {'Val_P':>7s} {'Val_R':>7s} {'Val_F1':>7s} {'Strict_F1':>9s} {'Joint_F1':>8s}")
for name, p in paths.items():
    m = json.loads(p.read_text(encoding="utf-8"))
    vm = m["value_metrics"]["macro"]
    vs = m["value_metrics_closed_world_strict"]["macro"]
    jm = m["joint_metrics"]["macro"]
    print(f"{name:28s} {vm['precision']:7.4f} {vm['recall']:7.4f} {vm['f1']:7.4f} {vs['f1']:9.4f} {jm['f1']:8.4f}")

# %% [markdown]
# ## Observations, Limitations & Decision
# - **Line grouping (E2 vs E1)**: `+10.43` macro value F1 (`0.1797 -> 0.2840`).
# - **Visual row + column + footer zone + negative guards (E3 vs E2)**: `+28.31` macro value F1 (`0.2840 -> 0.5671`), `+21.98` joint macro F1 (`0.1706 -> 0.3904`).
# - **OCR source (E5 embedded PDF vs E3 fresh Tesseract 5.4.0)**: Legacy embedded PDF OCR scored **0.5105** macro value F1 (**-5.66 pts** worse than Tesseract `0.5671`) and **0.3642** joint macro F1 (-2.62 pts). Embedded OCR splits punctuation/decimals differently (`total_amount` exact substring hit rate `0.4365` vs Tesseract `0.7302`!) and carries no confidence score.
# - **Decision**: Keep fresh Tesseract 5.4.0 TSV as the primary OCR engine and exclude legacy embedded PDF text from the final pipeline.
