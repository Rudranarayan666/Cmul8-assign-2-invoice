# Offline Label Studio Integration (`label_studio/`)

This integration runs **completely offline** without a live ML backend and without copying the Label Studio source repository into this repo.

## Files
- `label_config.xml` — Versioned XML labeling interface (`Image`, `RectangleLabels`, per-region `TextArea` transcription, `Choices` review action covering all 5 required actions, optional `reviewer_notes`).
- `import_tasks.json` — Import-ready tasks (one rendered page image per task, **development split only**) with pre-loaded percentage-coordinate predictions attached.
- `import_predictions.json` — Standalone prediction array for attaching to existing tasks if imported separately.

## Coordinate Convention
Raw proposal boxes live in `page_image_pixels` `[x1, y1, x2, y2]` relative to the upright PyMuPDF rendered PNG (`200 DPI`). Label Studio expects percentages of `original_width` × `original_height`:
- `x = 100 * x1 / image_width`
- `y = 100 * y1 / image_height`
- `width = 100 * (x2 - x1) / image_width`
- `height = 100 * (y2 - y1) / image_height`
- `image_rotation = 0` (rendered PNG already applies PDF page rotation).

## Step-by-Step Setup & Review Workflow
1. Install Label Studio in a separate environment (or `uv tool`), **not** inside the core repo:
   ```bash
   uv tool install --python 3.11 --with "sentry-sdk<2.30" label-studio
   ```
   *(Note: `label-studio==1.23.2` hits `TypeError: Unknown option 'send_default_pii'` with `sentry-sdk>=3.0`; pinning `sentry-sdk<2.30` fixes startup.)*
2. Start Label Studio with local file serving pointing at `artifacts/`:
   ```bash
   # PowerShell:
   $env:LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED = "true"
   $env:LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT = "$PWD\artifacts"
   label-studio start
   ```
3. Create a project, paste `label_studio/label_config.xml` into **Settings → Labeling Interface**.
4. **Smoke-test 1 task first**: import a single-page task, confirm the invoice scan renders, confirm boxes align with values, edit one value and one box, export JSON, and verify `uv run --locked invoice-lab label-studio diff`.
5. Import the selected development subset (`label_studio/import_tasks.json`) and complete all five reviewer actions:
   - `accepted`
   - `rejected`
   - `corrected_value`
   - `corrected_box`
   - `added_missing_field`
6. Export reviewed JSON to `artifacts/review/reviewed_export.json` and run:
   ```bash
   uv run --locked invoice-lab label-studio diff \
     --reviewed artifacts/review/reviewed_export.json \
     --originals artifacts/review/original_proposals.jsonl \
     --out artifacts/review/review_changes.jsonl
   ```
7. Original proposals (`artifacts/review/original_proposals.jsonl`) remain **immutable**.
