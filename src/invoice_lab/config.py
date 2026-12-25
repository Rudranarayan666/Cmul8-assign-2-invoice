"""Central configuration, canonical field mapping, paths, and provenance helpers."""

from __future__ import annotations

import hashlib
import pathlib
import subprocess
from datetime import UTC, datetime

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_PDF_DIR = DATA_DIR / "raw" / "pdfs"
RAW_INV_CDIP_DIR = DATA_DIR / "raw" / "inv_cdip"
RAW_ANNO_DIR = RAW_INV_CDIP_DIR / "annotation"
TEST_SET_LIST_PATH = RAW_INV_CDIP_DIR / "test_set.txt"
DOWNLOAD_MANIFEST_PATH = DATA_DIR / "metadata" / "download_manifest.json"

SPLITS_DIR = DATA_DIR / "splits"
SPLIT_MANIFEST_CSV = SPLITS_DIR / "frozen_split_manifest.csv"
SPLIT_MANIFEST_JSON = SPLITS_DIR / "frozen_split_manifest.json"
SPLIT_METADATA_JSON = SPLITS_DIR / "split_metadata.json"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
RENDERED_DIR = ARTIFACTS_DIR / "rendered"
OCR_BASELINE_DIR = ARTIFACTS_DIR / "ocr_baseline"
OCR_PREPROCESSED_DIR = ARTIFACTS_DIR / "ocr_preprocessed"
EXTRACTIONS_DIR = ARTIFACTS_DIR / "extractions"
PROPOSALS_DIR = ARTIFACTS_DIR / "proposals"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
REVIEW_DIR = ARTIFACTS_DIR / "review"
CONFIGS_DIR = ARTIFACTS_DIR / "configs"
HASHES_DIR = ARTIFACTS_DIR / "hashes"
CHOSEN_FIELDS_PATH = ARTIFACTS_DIR / "chosen_fields.json"
FINAL_CONFIG_PATH = ARTIFACTS_DIR / "final_solution_config.json"
TEST_HASHES_PATH = ARTIFACTS_DIR / "test_prediction_hashes.json"

REPORTS_DIR = PROJECT_ROOT / "reports"
SCHEMAS_DIR = PROJECT_ROOT / "schemas"
LABEL_STUDIO_DIR = PROJECT_ROOT / "label_studio"

INV_CDIP_REPO_URL = "https://github.com/salesforce/inv-cdip"
INV_CDIP_COMMIT = "80a7c2cfb6838f4a02d04257444b528837d6fda9"
UCSF_S3_ROOT = "https://ucsf-idl-dataset.s3.amazonaws.com"
UCSF_DOCS_ROOT = "https://www.industrydocuments.ucsf.edu/docs"

DEFAULT_RENDER_DPI = 200
DEFAULT_SPLIT_SEED = 20261223
EXPECTED_TOTAL_IDS = 350
EXPECTED_DEV_SIZE = 200
EXPECTED_TEST_SIZE = 150

# Verified directly against all 350 annotation JSONs in salesforce/inv-cdip@80a7c2cf.
CANONICAL_FIELDS: tuple[str, ...] = (
    "invoice_number",
    "purchase_order_number",
    "invoice_date",
    "due_date",
    "amount_due",
    "total_amount",
    "total_tax",
)

RAW_TO_CANONICAL_LABEL: dict[str, str] = {
    "Invoice_number": "invoice_number",
    "Purchase_order": "purchase_order_number",
    "Invoice_date": "invoice_date",
    "due_date": "due_date",
    "amount_due": "amount_due",
    "total_amount": "total_amount",
    "total_tax_amount": "total_tax",
}

CANONICAL_TO_RAW_LABEL: dict[str, str] = {v: k for k, v in RAW_TO_CANONICAL_LABEL.items()}

TESSERACT_DEFAULT_CANDIDATES: tuple[str, ...] = (
    str(pathlib.Path.home() / "Tesseract-OCR" / "tesseract.exe"),
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_file_canonical_lf(path: pathlib.Path) -> str:
    """Compute SHA256 after normalizing CRLF/CR line endings to LF for cross-platform parity."""
    raw = path.read_bytes().replace(b"\r\n", b"\n").replace(b"\r", b"\n")
    return hashlib.sha256(raw).hexdigest()


def git_commit_hash(repo_root: pathlib.Path | None = None) -> str:
    root = repo_root or PROJECT_ROOT
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out
    except (subprocess.SubprocessError, FileNotFoundError):
        return "uncommitted"


def git_is_dirty(repo_root: pathlib.Path | None = None) -> bool | None:
    root = repo_root or PROJECT_ROOT
    try:
        out = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return bool(out.strip())
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def pdf_source_url(doc_id: str) -> str:
    prefix = "/".join(doc_id[:4])
    return f"{UCSF_S3_ROOT}/{prefix}/{doc_id}/{doc_id}.pdf"


def doc_landing_url(doc_id: str) -> str:
    return f"{UCSF_DOCS_ROOT}/{doc_id}"


def resolve_split_manifest_sha256() -> str | None:
    if SPLIT_MANIFEST_CSV.exists():
        return sha256_file(SPLIT_MANIFEST_CSV)
    return None


def resolve_split_manifest_canonical_lf_sha256() -> str | None:
    if SPLIT_MANIFEST_CSV.exists():
        return sha256_file_canonical_lf(SPLIT_MANIFEST_CSV)
    return None
