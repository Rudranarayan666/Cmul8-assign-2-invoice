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
# # 04 — Field-Specific Candidate Generation & Recall Analysis
#
# - **Purpose**: Compare candidate recall@1/3/5/10 and box-hit@10 between E1 (flat keyword regex), E3 (initial row/col rules), and E3b (bugfixed dictionary + tight row-band + spaced-hyphen ID + fixed multi-digit amount regex) on all 200 dev documents.
# - **Data source**: `reports/development/ablations/` and `reports/development/ablations_v2/`.
# - **Split used**: `dev` (200 documents; zero test access).
# - **Experiment config**: `baseline_e1_keyword_regex_v1` vs `spatial_e3_rows_cols_v1` vs `spatial_e3b_rows_cols_v2`.
# - **Reproduction command**: `uv run --locked python notebooks/04_field_candidate_generation.py`

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
e0 = json.loads((ROOT / "reports/development/ablations/e0_ocr_only_stats.json").read_text(encoding="utf-8"))
e1 = json.loads((ROOT / "reports/development/ablations/dev_e1_baseline_metrics.json").read_text(encoding="utf-8"))
e3 = json.loads((ROOT / "reports/development/ablations/dev_e3_spatial_rows_metrics.json").read_text(encoding="utf-8"))
e3b = json.loads((ROOT / "reports/development/ablations_v3/dev_e3c_spatial_rows_pobox_v3_metrics.json").read_text(encoding="utf-8"))

print(f"{'Field':24s} {'E0_alnum':>8s} {'E1_R@10':>8s} {'E3_R@10':>8s} {'E3c_R@1':>8s} {'E3c_R@5':>8s} {'E3c_R@10':>8s} {'Box@10':>8s}")
for f in e3b["candidate_recall"]:
    print(
        f"{f:24s} "
        f"{e0['page1_gt_substring_recall_upper_bound'][f]['alnum_rate']:8.4f} "
        f"{e1['candidate_recall'][f]['recall@10']:8.4f} "
        f"{e3['candidate_recall'][f]['recall@10']:8.4f} "
        f"{e3b['candidate_recall'][f]['recall@1']:8.4f} "
        f"{e3b['candidate_recall'][f]['recall@5']:8.4f} "
        f"{e3b['candidate_recall'][f]['recall@10']:8.4f} "
        f"{e3b['candidate_recall'][f]['box_iou050_recall@10']:8.4f}"
    )

# %% [markdown]
# ## Observations, Limitations & Decision
# - Fixing regex truncation (`41769 .00` -> `417`), spaced-hyphen IDs (`CO - 06`), tight y-band row slicing (`May 31, 1990` split across lines), and missing dev key synonyms (`taxes`, `inv.`, `p.o.#`, `invoice amount`) raised **candidate recall@10** on every single field, notably `total_tax` (`0.4375 -> 0.5625`), `due_date` (`0.6552 -> 0.7241`), and `total_amount` (`0.7381 -> 0.7857`).
# - Largest remaining gap between E0 OCR recall and E3b candidate recall@10 is `total_tax` (`0.9167` vs `0.5625`) and `purchase_order_number` (`0.6042` vs `0.3542`), driven by sparse/noisy OCR labels and zero-dollar tax rows.
# - **Decision**: Keep `spatial_e3c_rows_cols_pobox_v3` (adding the `PO Box` guard discovered visually on `jnkn0094`) as the candidate generator feeding reranking (`purchase_order_number` F1 `0.2857 -> 0.3855`, `pred_on_unannotated` `71 -> 41`).
