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
# # 01 — Dataset Audit & Frozen Split Verification
#
# - **Purpose**: Verify the 350 labeled INV-CDIP IDs, raw annotation JSON schema, PDF page counts, embedded text layers, duplicate clusters, and frozen 200/150 split manifest (without inspecting any test annotation values).
# - **Data source**: `salesforce/inv-cdip@80a7c2cfb6838f4a02d04257444b528837d6fda9` (CC BY-NC 4.0) + UCSF IDL AWS Open Data (`s3://ucsf-idl-dataset`).
# - **Split used**: Pre-split structural audit (all 350 IDs, `tag_values_inspected=False`) + frozen split manifest (`seed=20261223`).
# - **Experiment config**: `group_aware_stratified_greedy_v1`, `dHash64 <= 4`, `pixel_corr_32 >= 0.92`.
# - **Reproduction command**:
#   ```bash
#   uv run --locked invoice-lab inventory
#   uv run --locked invoice-lab split validate
#   uv run --locked python notebooks/01_dataset_audit.py
#   ```

# %%
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
anno_audit = json.loads((ROOT / "reports" / "annotation_schema_audit.json").read_text(encoding="utf-8"))
pdf_audit = json.loads((ROOT / "reports" / "dataset_inventory.json").read_text(encoding="utf-8"))
split_meta = json.loads((ROOT / "data" / "splits" / "split_metadata.json").read_text(encoding="utf-8"))
split_val = json.loads((ROOT / "reports" / "split_validation.json").read_text(encoding="utf-8"))

print("=== ANNOTATION SCHEMA SUMMARY (NO TAG VALUES INSPECTED) ===")
print("tag_values_inspected:", anno_audit["tag_values_inspected"])
print("docs / exact ID match:", anno_audit["annotation_file_count"], anno_audit["ids_match_exactly"])
print("total occurrences:", anno_audit["total_field_occurrences"])
print("raw -> canonical label counts:")
for raw, canon in anno_audit["raw_to_canonical_mapping"].items():
    print(f"  {raw:20s} -> {canon:24s}: {anno_audit['raw_label_counts'][raw]}")
print("fields per doc histogram:", anno_audit["fields_per_document_histogram"])
print("docs with all 7 fields:", anno_audit["documents_with_all_7_fields"])
print("duplicate label docs:", anno_audit["documents_with_duplicate_labels"])
print("key.tag null / no key.bbox:", anno_audit["key_tag_null_count"])
print("value bbox invalid / OOB:", anno_audit["value_bbox_invalid_count"], anno_audit["value_bbox_oob_count"])
print("image_dims height range:", anno_audit["image_height_min_max"], "width range:", anno_audit["image_width_min_max"])

# %%
print("\n=== PDF CORPUS INVENTORY ===")
print("present PDFs:", pdf_audit["present_pdf_count"], "corrupt:", len(pdf_audit["corrupt_pdf_docs"]))
print("total pages:", pdf_audit["total_pages_across_corpus"])
print("multi-page docs (>=2 pages):", pdf_audit["multi_page_document_count"])
print("page count histogram:", pdf_audit["page_count_histogram"])
print("docs with embedded searchable text layer:", pdf_audit["docs_with_searchable_text_layer"])
print("page rotations:", pdf_audit["page_rotations_histogram"])

# %%
print("\n=== FROZEN 200 / 150 SPLIT VERIFICATION ===")
print("valid:", split_val["valid"], "dev:", split_val["dev_count"], "test:", split_val["test_count"])
print("manifest CSV SHA256:", split_val["manifest_csv_sha256"])
print("clusters:", split_meta["cluster_count"], "multi-doc clusters:", split_meta["multi_doc_cluster_count"])
for gid, members in split_meta["multi_doc_clusters"].items():
    print(f"  {gid}: {members}")
print("cross-boundary groups:", split_val["cross_boundary_groups"])
print("scan quality dev:", split_meta["coverage_by_scan_quality_group"]["dev"])
print("scan quality test:", split_meta["coverage_by_scan_quality_group"]["test"])
print("layout dev buckets:", len(split_meta["coverage_by_layout_group"]["dev"]),
      "test buckets:", len(split_meta["coverage_by_layout_group"]["test"]))

# %% [markdown]
# ## Key Observations, Limitations & Decisions
# 1. **Upstream schema differs from upstream README prose**: Raw labels are mixed-case (`Invoice_number`, `Invoice_date`, `Purchase_order`, `total_tax_amount`). Canonical mapping verified before parsing.
# 2. **Upstream parser bug caught**: `hmfk0009` has 2 `Invoice_date` annotations; `download_data.py::read_annotation()` silently overwrites duplicates. Our parser preserves all occurrences.
# 3. **Page coverage gap**: 74/350 PDFs (21.1%) are multi-page (541 total pages, max 13 pages), while INV-CDIP JSON contains no `page` field and covers page 1 only. Pipeline processes **every** page; scorer reports page-1 annotation limitation honestly without treating unannotated pages as proven negatives.
# 4. **Embedded text layers**: All 350 UCSF PDFs carry an embedded text layer. Still run fresh Tesseract TSV as baseline OCR so box provenance is verifiable and fresh OCR vs embedded text can be evaluated honestly on dev.
# 5. **Decision**: All 7 canonical fields retained (`artifacts/chosen_fields.json`). Frozen split committed at tag `split-freeze-v1` (`a84fe63`) before any extraction experiments.
