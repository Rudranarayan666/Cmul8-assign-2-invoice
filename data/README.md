# Data Directory (`data/`)

## Source & Reproducibility
- **Dataset**: INV-CDIP (`https://github.com/salesforce/inv-cdip`), pinned at commit `80a7c2cfb6838f4a02d04257444b528837d6fda9`.
- **Annotations**: 350 labeled JSON files under `data/raw/inv_cdip/annotation/` (listed in `test_set.txt` — upstream filename refers to the full 350-document labeled set, **not** the 150-document held-out test split created for this assignment).
- **Underlying PDFs**: Fetched reproducibly from the public UCSF Industry Documents Library AWS Open Data bucket:
  `https://ucsf-idl-dataset.s3.amazonaws.com/{a}/{b}/{c}/{d}/{id}/{id}.pdf`
  Landing page: `https://www.industrydocuments.ucsf.edu/docs/{id}`
  (Note: upstream `download_data.py` contains `URL_root = '<placeholder>'` and only renders page 1.)
- **Redistribution**: `data/raw/` is **gitignored**. Raw scans and raw ground-truth JSONs are NOT committed to the public repository. Reproduce via:
  ```bash
  git clone --depth 1 https://github.com/salesforce/inv-cdip data/raw/inv_cdip
  uv run python src/invoice_lab/data/fetch.py
  ```

## Tracked Contents
- `data/splits/frozen_split_manifest.csv` — Frozen 200 dev / 150 test manifest (SHA256 verified before every run).
- `data/splits/frozen_split_manifest.json` — Parity JSON representation of the manifest.
- `data/splits/split_metadata.json` — Duplicate clusters, seed, algorithm, and non-annotation coverage distributions.
- `data/splits/split_rationale.md` — Selection rationale and duplicate-cluster compromises.
- `data/metadata/download_manifest.json` — Per-PDF download status, byte size, HTTP status, source URL, and SHA256.
