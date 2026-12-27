# Label Studio Evidence (`evidence/label_studio/`)

## Current Verified Status
- **Label Studio server**: `label-studio==1.23.2` installed as isolated `uv` tool (with `sentry-sdk==2.29.1` pin fixing upstream `send_default_pii` startup error) and started locally against `artifacts/` document root (`http://127.0.0.1:8080`).
- **Offline export verified**:
  - `label_studio/label_config.xml`
  - `label_studio/import_tasks.json` (14 tasks covering 10 varied `dev` documents, including multi-page `fflb0108` 4p and `fklk0189` 2p; `0` JSON Schema errors; `41/41` pixel↔percentage round-trips at IoU ≥ 0.99)
  - `label_studio/import_predictions.json`
  - `artifacts/review/original_proposals.jsonl` (immutable `e3c + ranker_hgb` proposals)
  - `artifacts/review/original_proposals_e3b_pre_pobox.jsonl` (immutable pre-`PO Box`-fix snapshot)
- **Genuine Label Studio UI screenshots captured (`http://127.0.0.1:8080`, Project 3, `label-studio==1.23.2`)**:
  - [`01_task09_frvp0060_proposals_loaded.jpg`](01_task09_frvp0060_proposals_loaded.jpg) — Task `#9` (`frvp0060`, page 1/1): pre-loaded offline proposals overlaid on Fairway scan (illustrates OCR slash→`7` misread on `04/15/1993` and handwritten `$8,333.35`).
  - [`02_task13_jnkn0094_accepted.jpg`](02_task13_jnkn0094_accepted.jpg) — Task `#13` (`jnkn0094`, page 1/1): **`accepted`** on `invoice_number` (`99-D06018A`, `prop_jnkn0094_p001_c_0001`).
  - [`03_task06_fjvp0060_rejected.jpg`](03_task06_fjvp0060_rejected.jpg) — Task `#6` (`fjvp0060`, page 1/1): **`rejected`** on `purchase_order_number` (`1-694/494`, `prop_fjvp0060_p001_c_0004` — actually work order `W/O`).
  - [`04_task09_frvp0060_corrected_value.jpg`](04_task09_frvp0060_corrected_value.jpg) — Task `#9` (`frvp0060`, page 1/1): **`corrected_value`** on `total_amount` (`→ 8333.35`).
  - *Still pending*: `corrected_box` screenshot (Task `#5` `ffyb0108`), `added_missing_field` screenshot (Task `#9` `frvp0060` `invoice_date`), `artifacts/review/reviewed_export.json`, and `artifacts/review/review_changes.jsonl`.
- **Offline visual overlays** (clearly labeled as rendered Python overlays, **not** Label Studio UI screenshots):
  - `evidence/screenshots/dev_jnkn0094_p1_proposal_overlay.png` (before fix caught `PO Box 10529` FP; refreshed after `PO Box` guard cleanly removes it)
  - `evidence/screenshots/dev_fjvp0060_p1_proposal_overlay.png` (repeated/credit amount `-333.40` vs handwritten `1,666.67`)
  - `evidence/screenshots/dev_frvp0060_p1_proposal_overlay.png` (OCR slash→`7` error causing wrong field selection + handwritten `$8,333.35`)

## Honest Blocker for Automated UI Review & Screenshots
- Chrome DevTools remote debugging (`DevToolsActivePort`) was unavailable during automated execution, so automated browser interaction and screenshot capture could not run.
- Per strict integrity rules, **no synthetic/fabricated `reviewed_export.json`, `review_changes.jsonl`, or mock UI screenshots were created**.

## Exact Steps to Capture Genuine Review Evidence (5 Minutes)
1. Open `http://127.0.0.1:8080` (sign in or create local account).
2. Create project → **Settings → Labeling Interface** → paste `label_studio/label_config.xml`.
3. Import `label_studio/import_tasks.json` (smoke-test Task 1 `fflb0108` or `jnkn0094` first to verify image rendering + box alignment).
4. Complete and submit the 5 required review actions on varied dev tasks:
   - **accepted**: `jnkn0094` `invoice_number` / `invoice_date` / `total_amount`
   - **rejected**: `fjvp0060` `purchase_order_number` (`1-694/494`, actually work order `W/O`)
   - **corrected_value**: `frvp0060` `total_amount` (`900` → `8333.35`) or `invoice_number` (`71571993` → `3040004`)
   - **corrected_box**: `ffyb0108` tight OCR box expanded to full text bounds
   - **added_missing_field**: `frvp0060` missing `invoice_date` (`04/15/1993`) or `msnp0115` missed field
5. Save captioned screenshots into `evidence/label_studio/` naming document ID + task ID + action.
6. Export JSON → save to `artifacts/review/reviewed_export.json`.
7. Run:
   ```bash
   uv run --locked invoice-lab label-studio diff \
     --reviewed artifacts/review/reviewed_export.json \
     --originals artifacts/review/original_proposals.jsonl \
     --out artifacts/review/review_changes.jsonl
   ```
