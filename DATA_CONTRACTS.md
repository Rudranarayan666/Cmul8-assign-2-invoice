# Data Contracts (`DATA_CONTRACTS.md`)

All contracts are formally defined as JSON Schema Draft 2020-12 files under [`schemas/`](schemas/).

| Artifact | Path | Schema |
|---|---|---|
| Raw INV-CDIP annotation | `data/raw/inv_cdip/annotation/{id}.json` (gitignored) | [`schemas/source_annotation.schema.json`](schemas/source_annotation.schema.json) |
| Frozen split manifest | `data/splits/frozen_split_manifest.json` / `.csv` | [`schemas/split_manifest.schema.json`](schemas/split_manifest.schema.json) |
| OCR word token | parsed from `artifacts/ocr_baseline/{split}/{id}/page_{p:03d}.tsv` | [`schemas/ocr_word.schema.json`](schemas/ocr_word.schema.json) |
| Candidate record | internal/ablation JSONL | [`schemas/candidate.schema.json`](schemas/candidate.schema.json) |
| Extraction JSONL (dev/test) | `artifacts/extractions/{dev,test_baseline,test_final}.jsonl` | [`schemas/extraction.schema.json`](schemas/extraction.schema.json) |
| Grounded proposals JSONL | `artifacts/proposals/dev.jsonl`, `artifacts/predictions/test_*_proposals.jsonl` | [`schemas/proposal.schema.json`](schemas/proposal.schema.json) |
| Label Studio task/prediction import | `label_studio/import_tasks.json` | [`schemas/label_studio_task.schema.json`](schemas/label_studio_task.schema.json) |
| Label Studio reviewed export | `artifacts/review/reviewed_export.json` | [`schemas/reviewed_export.schema.json`](schemas/reviewed_export.schema.json) |
| Review change record | `artifacts/review/review_changes.jsonl` | [`schemas/review_change.schema.json`](schemas/review_change.schema.json) |
| Evaluation report | `reports/development/*.json`, `reports/test_*_metrics.json` | [`schemas/evaluation.schema.json`](schemas/evaluation.schema.json) |
| Run / freeze config | `artifacts/final_solution_config.json` | [`schemas/run_config.schema.json`](schemas/run_config.schema.json) |

## Canonical Fields & Raw Source Mapping

Verified structurally across all 350 INV-CDIP JSON files (zero tag values inspected before split freeze):

| Canonical field | Raw INV-CDIP `value.label` | Type | Normalization rule |
|---|---|---|---|
| `invoice_number` | `Invoice_number` | Identifier string | NFKC trim, strip edge punctuation, preserve leading zeros & internal punctuation; never integer-cast |
| `purchase_order_number` | `Purchase_order` | Identifier string | Same as `invoice_number` |
| `invoice_date` | `Invoice_date` | Date string | ISO 8601 (`YYYY-MM-DD`) when unambiguous; ambiguous `DD/MM` vs `MM/DD` preserved as `AA/BB/YYYY` (never guessed) |
| `due_date` | `due_date` | Date string | Same as `invoice_date` |
| `amount_due` | `amount_due` | Decimal string | `decimal.Decimal` (never float), preserves negatives, strips unambiguous thousands separators, never infers currency |
| `total_amount` | `total_amount` | Decimal string | Same as `amount_due` |
| `total_tax` | `total_tax_amount` | Decimal string | Same as `amount_due` |

## Coordinate Systems & Conversions

Four distinct coordinate spaces exist; code never mixes them:

1. **PDF page points** (`pdf_width_pt`, `pdf_height_pt`): PyMuPDF `page.rect` dimensions (72 pt/in).
2. **Rendered page-image pixels** (`page_image_pixels`, canonical proposal frame): upright PNG rendered via PyMuPDF `page.get_pixmap(dpi=200)` (rotation applied automatically). Box format: `[x1, y1, x2, y2]` top-left to bottom-right, pages 1-indexed.
3. **Annotation image pixels** (raw INV-CDIP JSON): `image_dims` is stored as Python-list string `"[height, width, channels]"`. Scaled linearly into `page_image_pixels` during scoring:
   - `x_dst = x_src * (page_width / ann_width)`
   - `y_dst = y_src * (page_height / ann_height)`
4. **Label Studio percentage coordinates**:
   - `LS_x = 100 * x1 / page_width`
   - `LS_y = 100 * y1 / page_height`
   - `LS_width = 100 * (x2 - x1) / page_width`
   - `LS_height = 100 * (y2 - y1) / page_height`
   - `original_width = page_width`, `original_height = page_height`, `image_rotation = 0` (since rendered PNG is already upright).

## Extraction JSONL Rules
- One complete JSON object per line, no wrapping array, no trailing commas.
- Exactly one record per PDF in the split, including failed documents (all chosen fields set to `null`; failures recorded in status sidecar JSON under `artifacts/configs/`).
- Every chosen field key is always present; value is `string` or `null`.
- Multi-page aggregation collects candidates across **all** pages and selects the highest-scoring grounded candidate per field; all remaining occurrences stay preserved in proposals JSONL.

## Grounded Proposals & Review Immutability
- `artifacts/proposals/dev.jsonl` and `artifacts/review/original_proposals.jsonl` are immutable once generated.
- Every candidate occurrence is preserved with `proposal_id`, `selected_for_document`, `proposal_rank`, `source_token_ids`, `evidence_text`, `bbox`, `page`, `page_width`, `page_height`, `candidate_score`, `confidence_type`, and `model_or_rule_version`.
- Human edits are never written back into original proposals; they are diffed into `artifacts/review/review_changes.jsonl` using five explicit actions: `accepted`, `rejected`, `corrected_value`, `corrected_box`, `added_missing_field`.

## Validation Command
```bash
uv run --locked invoice-lab split validate
uv run --locked invoice-lab validate --split dev --system final
uv run --locked invoice-lab validate --split test --system baseline
uv run --locked invoice-lab validate --split test --system final
```

Real examples from actual dataset outputs are linked from [`README.md`](README.md). Post-freeze metadata addendum: [`artifacts/post_freeze_metadata.json`](artifacts/post_freeze_metadata.json). Per-page `has_proposals`/`no_proposal` coverage sidecars: [`artifacts/coverage/`](artifacts/coverage/).
