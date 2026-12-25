# Licences, Attribution, and Data Handling (`LICENSES_AND_DATA.md`)

## 1. Datasets & Underlying Documents

### INV-CDIP Annotations & Split IDs
- **Source**: https://github.com/salesforce/inv-cdip (pinned commit `80a7c2cfb6838f4a02d04257444b528837d6fda9`)
- **Paper**: Gao et al., *"Field Extraction from Forms with Unlabeled Data"*, ACL Spa-NLP Workshop, 2022.
- **Licence**: **CC BY-NC 4.0** (Creative Commons Attribution-NonCommercial 4.0 International; see `LICENSE.txt` in upstream repo).
- **Redistribution policy in this repo**: Raw annotation JSONs under `data/raw/inv_cdip/` are **gitignored** to avoid redistributing raw ground-truth labels (especially held-out test ground truth) in the public repo. Reproduce by cloning the pinned upstream commit.

### Underlying Scanned Invoice PDFs
- **Source**: UCSF Industry Documents Library (IDL) — Tobacco Collections, served via AWS Open Data Registry (`s3://ucsf-idl-dataset`, HTTPS root `https://ucsf-idl-dataset.s3.amazonaws.com/{a}/{b}/{c}/{d}/{id}/{id}.pdf`).
- **Registry attribution**: https://registry.opendata.aws/idl
- **Document landing page**: `https://www.industrydocuments.ucsf.edu/docs/{id}`
- **Copyright status** (per UCSF IDL Data on AWS README):
  > *"University of California, San Francisco have been authorized to serve as the public document repository for documents disclosed in certain litigation according to court orders and to agreements with various state attorneys general. However, ownership of the copyright in these documents has not changed as a result of these court orders and agreements, so copyright in a document is still generally held by the company whose employee(s) created it."*
- **Redistribution policy in this repo**: Raw PDFs and rendered page PNGs are **gitignored**. Only document IDs, source URLs, SHA256 hashes, and derived assignment deliverables are tracked in Git. Note: Label Studio screenshots under `evidence/label_studio/` show selected development document pages purely as required assignment review evidence with source attribution.

## 2. OCR, Rendering, and ML Models

*(Exact installed versions and optional model parameter counts/revisions are updated after each run.)*

| Component | Role | Licence | Params / Constraint | Source |
|---|---|---|---|---|
| Tesseract OCR (`UB-Mannheim.TesseractOCR` 5.4.0.20240606) | Baseline OCR engine (CPU) | Apache-2.0 | Classical LSTM/line OCR (<< 4B; no GPU required) | https://github.com/tesseract-ocr/tesseract |
| PyMuPDF (`pymupdf`) | PDF inspection & multi-page rendering | AGPL-3.0 (commercial licence option) | Non-ML library | https://github.com/pymupdf/PyMuPDF |
| scikit-learn `1.9.1` (`LogisticRegression`, `HistGradientBoostingClassifier`) | Candidate ranker (dev CV / frozen HGB) | BSD-3-Clause | `160` trees, `max_depth=4`, `3,802` nodes, `1,981` leaves (CPU; see `artifacts/post_freeze_metadata.json`) | https://scikit-learn.org/ |
| `rapidocr-onnxruntime` (optional extra `ocr-alt`, **not evaluated**) | Optional OCR comparison | Apache-2.0 | Not run in final submission | https://github.com/RapidAI/RapidOCR |
| `cross-encoder/ms-marco-MiniLM-L6-v2` (optional extra `rerank`, **evaluated & excluded**) | Optional field-evidence reranker (`E6`) | Apache-2.0 | `22,713,601` params, rev `233902d25c440f23af6f7d6e94d2946bac0bee0a` | https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2 |

## 3. Core Python Dependencies

Exact locked versions reside in `uv.lock`. Key licences:
- `pillow` (MIT-CMU / HPND)
- `pytesseract` (Apache-2.0)
- `numpy`, `pandas`, `scipy` (BSD-3-Clause)
- `pydantic`, `jsonschema`, `typer`, `rapidfuzz`, `pytest`, `ruff`, `jupytext` (MIT)
- `tqdm` (MPL-2.0 / MIT)
- `psutil` (BSD-3-Clause)
- Label Studio (Apache-2.0, installed/run separately; upstream repository is **never** copied into this repo).

## 4. Processing & Safety Rules
- No paid APIs or cloud document-processing credits used anywhere.
- No credentials, tokens, or secrets committed.
- All raw data downloads use documented public endpoints without bypassing any access control.
