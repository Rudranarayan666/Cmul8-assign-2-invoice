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
# # 08 — Candidate Ranker Ablation (Rule Score vs LogReg vs HistGradientBoosting)
#
# - **Purpose**: Compare hand-weighted heuristic candidate scoring (`E3b`) against leakage-safe 5-fold `GroupKFold` (grouped by `duplicate_group_id`) tabular rankers (`LogisticRegression`, `HistGradientBoostingClassifier`) trained strictly on the 200 dev documents.
# - **Data source**: `reports/development/ablations_v2/e4_tabular_ranker_ablation.json` and `dev_progression_v1_to_v2.csv`.
# - **Split used**: `dev` (200 documents; `GroupKFold(n_splits=5)` by `duplicate_group_id`; zero test access).
# - **Reproduction command**: `uv run --locked python notebooks/08_candidate_ranker_ablation.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
e3b = json.loads((ROOT / "reports/development/ablations_v3/dev_e3c_spatial_rows_pobox_v3_metrics.json").read_text(encoding="utf-8"))
e4 = json.loads((ROOT / "reports/development/ablations_v3/e4_tabular_ranker_ablation.json").read_text(encoding="utf-8"))

print("Training pair stats:", e4["pair_stats"], "total_pairs:", e4["total_labeled_pairs"], "unique_groups:", e4["unique_groups"])
print(f"\n{'Model':18s} {'Val_F1':>8s} {'Strict_F1':>10s} {'Joint_F1':>9s} {'Train_s':>8s}")
print(f"{'E3c_heuristic':18s} {e3b['value_metrics']['macro']['f1']:8.4f} {e3b['value_metrics_closed_world_strict']['macro']['f1']:10.4f} {e3b['joint_metrics']['macro']['f1']:9.4f} {0.0:8.3f}")
for kind, info in e4["models"].items():
    print(f"{'E4_' + kind + '_oof':18s} {info['value_macro']['f1']:8.4f} {info['value_strict_macro']['f1']:10.4f} {info['joint_macro']['f1']:9.4f} {info['elapsed_seconds']:8.3f}")

print("\nPer-field Value F1 (E3b vs LogReg vs HGB):")
for f in e3b["value_metrics"]["per_field"]:
    r0 = e3b["value_metrics"]["per_field"][f]["f1"]
    rl = e4["models"]["logreg"]["value_per_field_f1"][f]
    rh = e4["models"]["hgb"]["value_per_field_f1"][f]
    print(f"  {f:24s} rule={r0:.4f} logreg={rl:.4f} hgb={rh:.4f} (delta={rh-r0:+.4f})")

# %% [markdown]
# ## Observations, Limitations & Decision
# - **HGB OOF beats E3c heuristic by +3.10 macro value F1 points** (`0.6029 -> 0.6339`) and **+2.21 joint macro F1 points** (`0.4014 -> 0.4235`), raising strict closed-world F1 (`0.5092 -> 0.5297`).
# - **LogReg OOF** also improves (`0.6205`, +1.76 pts) but lags HGB on `total_tax` (`0.5063` vs `0.5823`) and `amount_due` (`0.6977` vs `0.7326`).
# - **Runtime**: HGB trains 5 folds + final model on CPU in `2.07s` (BSD-3-Clause licence, <<4B parameter limit).
# - **Caveat**: HGB probabilities are **uncalibrated** (`ml_uncalibrated` / `ml_oof_uncalibrated`); do not treat them as calibrated extraction accuracy without Platt/isotonic validation.
# - **Decision**: Promote `e3c_spatial_rows_pobox_v3 + ranker_hgb` as the final pipeline (cross-encoder E6 excluded — see notebook 09).
