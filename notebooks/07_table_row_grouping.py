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
# # 07 — Lightweight Table & Visual-Row Grouping Ablation
#
# - **Purpose**: Test whether geometric row/column grouping (without a heavy neural table detector) recovers invoice-level fields across column gaps, and decide whether an optional neural table model is justified.
# - **Data source**: `reports/development/ablations/` (`E1`, `E2`, `E3`) and `reports/development/ablations_v2/` (`E3b`).
# - **Split used**: `dev` (200 documents).
# - **Reproduction command**: `uv run --locked python notebooks/07_table_row_grouping.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
e2 = json.loads((ROOT / "reports/development/ablations/dev_e2_spatial_lines_metrics.json").read_text(encoding="utf-8"))
e3 = json.loads((ROOT / "reports/development/ablations/dev_e3_spatial_rows_metrics.json").read_text(encoding="utf-8"))
e3b = json.loads((ROOT / "reports/development/ablations_v3/dev_e3c_spatial_rows_pobox_v3_metrics.json").read_text(encoding="utf-8"))

print("E2 (lines only)   val_macro_F1:", e2["value_metrics"]["macro"]["f1"], "joint_macro_F1:", e2["joint_metrics"]["macro"]["f1"])
print("E3 (rows+cols v1) val_macro_F1:", e3["value_metrics"]["macro"]["f1"], "joint_macro_F1:", e3["joint_metrics"]["macro"]["f1"])
print("E3b (rows+cols+band v2):", e3b["value_metrics"]["macro"]["f1"], "joint_macro_F1:", e3b["joint_metrics"]["macro"]["f1"])
print("\nPer-field delta E3 -> E2:")
for f in e3["value_metrics"]["per_field"]:
    d = e3["value_metrics"]["per_field"][f]["f1"] - e2["value_metrics"]["per_field"][f]["f1"]
    print(f"  {f:24s}: {d:+.4f}")

# %% [markdown]
# ## Decision on Optional Neural Table/Layout Model (E7)
# - Lightweight deterministic geometric row/column grouping + tight y-band slicing already recovered **+30.5 F1 points** over line-only grouping (`0.2840 -> 0.5887`) in **< 0.1 s/doc CPU** with zero extra model parameters, zero licence risk, and zero VRAM requirement.
# - Remember: the task extracts **invoice-level fields**, not line-item table grids. Given our 15.8 GB / 2.6 GB-free RAM budget and the large measured win from geometric row/column grouping, **no heavy neural table detector (E7) was added**; logged explicitly as a scope/compute decision.
