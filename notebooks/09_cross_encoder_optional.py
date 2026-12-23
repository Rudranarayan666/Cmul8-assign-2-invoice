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
# # 09 — Optional Cross-Encoder Reranker Experiment (`E6`, Dev Only)
#
# - **Purpose**: Test whether a compact, Apache-2.0 cross-encoder (`cross-encoder/ms-marco-MiniLM-L6-v2`, 22.7M params, << 4B limit) improves field-conditioned candidate ranking over `E4-v3-HGB` (`0.6339` macro value F1, `0.4235` joint macro F1) by at least the predeclared **+0.020 absolute macro value F1** threshold.
# - **Data source**: `reports/development/cross_encoder/e6_cross_encoder_summary.json` (executed in isolated CPU venv so core `uv.lock` stays PyTorch-free).
# - **Split used**: `dev` (200 docs, 5,008 candidate pairs, 2,955 labeled pairs across 189 duplicate groups; `GroupKFold(n_splits=5)`). Zero test access.
# - **Reproduction command**: `uv run --locked python notebooks/09_cross_encoder_optional.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
s = json.loads((ROOT / "reports/development/cross_encoder/e6_cross_encoder_summary.json").read_text(encoding="utf-8"))
e4 = json.loads((ROOT / "reports/development/ablations_v3/e4_tabular_ranker_ablation.json").read_text(encoding="utf-8"))

print("Model:", s["model_id"], "| revision:", s["model_revision"])
print("License:", s["license"], "| params:", s["parameter_count"], "| <=4B:", s["within_4b_constraint"])
print("Device:", s["device"], "| load_s:", s["model_load_seconds"], "| infer_s:", s["inference_seconds"], f"({s['avg_ms_per_pair']} ms/pair)")
print("\nApples-to-apples comparison (E3c candidate pool, 5,008 pairs / 2,955 labeled / 189 groups):")
print(f"  E4-v3-HGB (tabular only): val_F1={e4['models']['hgb']['value_macro']['f1']:.4f}  joint_F1={e4['models']['hgb']['joint_macro']['f1']:.4f}")
print(f"  E6 Zero-shot CE only    : val_F1={s['zeroshot_ce']['value_macro']['f1']:.4f}  joint_F1={s['zeroshot_ce']['joint_macro']['f1']:.4f}")
print(f"  E6 HGB + CE logit (OOF) : val_F1={s['hgb_plus_ce_oof']['value_macro']['f1']:.4f}  joint_F1={s['hgb_plus_ce_oof']['joint_macro']['f1']:.4f}")
print("\nPer-field Value F1 (E4-v3-HGB vs E6 zero-shot vs E6 fused):")
for f in e4["models"]["hgb"]["value_per_field_f1"]:
    h = e4["models"]["hgb"]["value_per_field_f1"][f]
    z = s["zeroshot_ce"]["per_field_f1"][f]
    c = s["hgb_plus_ce_oof"]["per_field_f1"][f]
    print(f"  {f:24s} hgb={h:.4f} zs_ce={z:.4f} hgb+ce={c:.4f} (delta={c-h:+.4f})")
print("\nDecision:", s["decision"], "-", s["decision_reason"])

# %% [markdown]
# ## Go / No-Go Decision: **EXCLUDE**
# - Zero-shot MS MARCO scores lag tabular HGB by **-14.77 pts** (`0.4862` vs `0.6339`) because MS MARCO relevance scoring was not trained for invoice key/value roles.
# - Adding the cross-encoder logit as a feature to `HGB` yields only **+0.0008 macro value F1** (`0.6339 -> 0.6347`) while **decreasing joint macro F1** (`0.4235 -> 0.4196`, `-0.0039`) and hurting `total_tax` (`0.5823 -> 0.5570`), far below our predeclared `+0.020` threshold.
# - Excluding it avoids shipping PyTorch + Transformers + 22.7M weights + ~45.5s CPU overhead (+76.8s cold load) for no meaningful gain. Experiment and metrics preserved honestly.
