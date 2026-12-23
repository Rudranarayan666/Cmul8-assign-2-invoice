"""Reproducible fetcher for the 350 labeled INV-CDIP PDFs from UCSF IDL AWS Open Data."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import pathlib
import time
import urllib.error
import urllib.request
from datetime import UTC, datetime

INV_CDIP_COMMIT = "80a7c2cfb6838f4a02d04257444b528837d6fda9"
INV_CDIP_REPO_URL = "https://github.com/salesforce/inv-cdip"
UCSF_S3_ROOT = "https://ucsf-idl-dataset.s3.amazonaws.com"
UCSF_DOCS_ROOT = "https://www.industrydocuments.ucsf.edu/docs"


def pdf_s3_url(doc_id: str) -> str:
    prefix = "/".join(doc_id[:4])
    return f"{UCSF_S3_ROOT}/{prefix}/{doc_id}/{doc_id}.pdf"


def doc_landing_url(doc_id: str) -> str:
    return f"{UCSF_DOCS_ROOT}/{doc_id}"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_one(
    doc_id: str, out_dir: pathlib.Path, timeout: int = 30, retries: int = 3
) -> dict:
    url = pdf_s3_url(doc_id)
    dest = out_dir / f"{doc_id}.pdf"
    if dest.exists() and dest.stat().st_size > 100:
        header = dest.read_bytes()[:5]
        if header == b"%PDF-":
            return {
                "document_id": doc_id,
                "status": "cached",
                "source_url": url,
                "landing_url": doc_landing_url(doc_id),
                "bytes": dest.stat().st_size,
                "pdf_sha256": sha256_file(dest),
                "pdf_header_valid": True,
                "attempts": 0,
                "error": None,
            }

    last_err: str | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "invoice-lab-cmul8-research/1.0"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
                http_status = resp.status
                ctype = resp.headers.get("Content-Type", "")
            is_pdf = data[:5] == b"%PDF-"
            if not is_pdf:
                raise ValueError(f"Non-PDF payload (content-type={ctype}, head={data[:16]!r})")
            tmp = out_dir / f".{doc_id}.pdf.tmp"
            tmp.write_bytes(data)
            tmp.replace(dest)
            return {
                "document_id": doc_id,
                "status": "downloaded",
                "http_status": http_status,
                "content_type": ctype,
                "source_url": url,
                "landing_url": doc_landing_url(doc_id),
                "bytes": len(data),
                "pdf_sha256": sha256_bytes(data),
                "pdf_header_valid": True,
                "attempts": attempt,
                "error": None,
            }
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, OSError) as e:
            last_err = f"{type(e).__name__}: {e}"
            if attempt < retries:
                time.sleep(0.8 * attempt)

    return {
        "document_id": doc_id,
        "status": "failed",
        "source_url": url,
        "landing_url": doc_landing_url(doc_id),
        "bytes": 0,
        "pdf_sha256": None,
        "pdf_header_valid": False,
        "attempts": retries,
        "error": last_err,
    }


def fetch_all_pdfs(
    id_list_path: pathlib.Path,
    out_dir: pathlib.Path,
    manifest_out: pathlib.Path,
    workers: int = 12,
) -> dict:
    doc_ids = [line.strip() for line in id_list_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    results: list[dict] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_one, did, out_dir): did for did in doc_ids}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            results.append(res)
            done += 1
            if done % 50 == 0 or done == len(doc_ids):
                ok = sum(1 for r in results if r["status"] in ("downloaded", "cached"))
                fail = sum(1 for r in results if r["status"] == "failed")
                print(f"[{done}/{len(doc_ids)}] ok={ok} fail={fail}", flush=True)

    results.sort(key=lambda r: r["document_id"])
    elapsed = round(time.perf_counter() - t0, 2)
    ok_count = sum(1 for r in results if r["status"] in ("downloaded", "cached"))
    fail_count = sum(1 for r in results if r["status"] == "failed")
    total_bytes = sum(r["bytes"] for r in results)

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "source_repo": INV_CDIP_REPO_URL,
        "source_repo_commit": INV_CDIP_COMMIT,
        "pdf_source_root": UCSF_S3_ROOT,
        "id_list_file": str(id_list_path.as_posix()),
        "total_ids": len(doc_ids),
        "downloaded_or_cached": ok_count,
        "failed": fail_count,
        "total_bytes": total_bytes,
        "elapsed_seconds": elapsed,
        "documents": results,
    }
    manifest_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = fetch_all_pdfs(
        pathlib.Path("data/raw/inv_cdip/test_set.txt"),
        pathlib.Path("data/raw/pdfs"),
        pathlib.Path("data/metadata/download_manifest.json"),
        workers=12,
    )
    print(f"DONE: {summary['downloaded_or_cached']}/{summary['total_ids']} ok, {summary['failed']} failed, {summary['total_bytes']/1e6:.2f} MB in {summary['elapsed_seconds']}s")
