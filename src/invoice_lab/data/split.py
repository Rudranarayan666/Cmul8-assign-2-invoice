"""Deterministic group-aware 200/150 frozen split builder.

Uses ONLY non-annotation metadata and visual image fingerprints:
- Exact PDF SHA256 hash.
- Exact rendered page-1 grayscale image SHA256.
- 64-bit difference hash (dHash) Hamming distance.
- 32x32 downsampled page-1 grayscale Pearson correlation.
- Page count, image dimensions/aspect ratio, grayscale contrast/entropy scan-quality bucket.
- Deterministic layout bucket (aspect ratio + ink density + page count).
- Vendor/source proxy bucket from PDF creator/producer + page-1 header ink profile (non-annotation).

ZERO annotation JSON files are opened by this module.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import pathlib
import random
from typing import Any

import numpy as np
import pymupdf as fitz
from PIL import Image

from invoice_lab.config import (
    DEFAULT_SPLIT_SEED,
    EXPECTED_DEV_SIZE,
    EXPECTED_TEST_SIZE,
    pdf_source_url,
    sha256_file,
    utc_now_iso,
)


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def compute_dhash64(gray: Image.Image) -> int:
    small = gray.resize((9, 8), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.int16)
    diff = arr[:, 1:] > arr[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(bool(b))
    return bits


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def compute_vec32(gray: Image.Image) -> np.ndarray:
    small = gray.resize((32, 32), Image.Resampling.BILINEAR)
    vec = np.asarray(small, dtype=np.float32).flatten()
    std = float(vec.std())
    if std < 1e-6:
        return np.zeros_like(vec)
    return (vec - float(vec.mean())) / (std * np.sqrt(vec.size))


def compute_scan_quality_group(gray: Image.Image, dpi_est: float, file_bytes: int) -> str:
    arr = np.asarray(gray, dtype=np.float32)
    ink_ratio = float((arr < 200).mean())
    contrast = float(arr.std())
    # Laplacian-like gradient sharpness proxy
    gx = np.abs(np.diff(arr, axis=1)).mean()
    gy = np.abs(np.diff(arr, axis=0)).mean()
    sharp = float(gx + gy)
    if sharp < 8.0 or contrast < 35.0 or file_bytes < 15_000:
        return "low_contrast_or_degraded"
    if ink_ratio > 0.22:
        return "heavy_ink_or_noisy"
    if sharp > 22.0 and contrast > 55.0:
        return "clean_sharp"
    return "standard_scan"


def compute_layout_group(page_count: int, width_pt: float, height_pt: float, gray: Image.Image) -> str:
    aspect = width_pt / max(height_pt, 1.0)
    orient = "landscape" if aspect > 1.1 else ("portrait" if aspect < 0.92 else "square")
    pages_bucket = "single_page" if page_count == 1 else ("two_pages" if page_count == 2 else "multi_3plus")
    arr = np.asarray(gray, dtype=np.float32)
    top_ink = float((arr[: arr.shape[0] // 3, :] < 200).mean())
    density = "dense_header" if top_ink > 0.14 else "sparse_header"
    return f"{pages_bucket}__{orient}__{density}"


def compute_vendor_proxy_group(doc_id: str, width_pt: float, height_pt: float, meta: dict[str, Any]) -> str:
    """Non-annotation visual/metadata proxy (NOT vendor identity, explicitly labeled)."""
    # UCSF bates ID suffix digits often correlate with collection/batch box, not guaranteed vendor.
    suffix = doc_id[-4:]
    creator = (meta.get("creator") or "unknown").strip().lower()[:24]
    w_bin = round(width_pt / 36) * 36
    h_bin = round(height_pt / 36) * 36
    if creator and creator != "unknown":
        return f"meta_{creator}__{w_bin}x{h_bin}"
    return f"batch_{suffix}__{w_bin}x{h_bin}"


def extract_non_annotation_features(doc_ids: list[str], pdf_dir: pathlib.Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for doc_id in sorted(doc_ids):
        p = pdf_dir / f"{doc_id}.pdf"
        if not p.exists():
            records.append(
                {
                    "document_id": doc_id,
                    "pdf_present": False,
                    "pdf_sha256": None,
                    "page1_img_sha256": None,
                    "page_count": None,
                    "width_pt": None,
                    "height_pt": None,
                    "file_bytes": 0,
                    "dhash64": None,
                    "vec32": None,
                    "vendor_group": "missing_pdf",
                    "layout_group": "missing_pdf",
                    "scan_quality_group": "missing_pdf",
                }
            )
            continue
        pdf_sha = sha256_file(p)
        file_bytes = p.stat().st_size
        doc = fitz.open(p)
        page_count = len(doc)
        page = doc[0]
        rect = page.rect
        w_pt, h_pt = float(rect.width), float(rect.height)
        meta = doc.metadata or {}
        pix = page.get_pixmap(dpi=72, colorspace=fitz.csGRAY, alpha=False)
        gray = Image.frombytes("L", [pix.width, pix.height], pix.samples)
        img_sha = hashlib.sha256(pix.samples).hexdigest()
        dhash = compute_dhash64(gray)
        vec32 = compute_vec32(gray)
        scan_q = compute_scan_quality_group(gray, 72.0, file_bytes)
        layout_g = compute_layout_group(page_count, w_pt, h_pt, gray)
        vendor_g = compute_vendor_proxy_group(doc_id, w_pt, h_pt, meta)
        doc.close()
        records.append(
            {
                "document_id": doc_id,
                "pdf_present": True,
                "pdf_sha256": pdf_sha,
                "page1_img_sha256": img_sha,
                "page_count": page_count,
                "width_pt": round(w_pt, 2),
                "height_pt": round(h_pt, 2),
                "file_bytes": file_bytes,
                "dhash64": dhash,
                "vec32": vec32,
                "vendor_group": vendor_g,
                "layout_group": layout_g,
                "scan_quality_group": scan_q,
            }
        )
    return records


def build_duplicate_groups(
    features: list[dict[str, Any]],
    dhash_threshold: int = 4,
    corr_threshold: float = 0.92,
) -> tuple[dict[str, str], list[dict[str, Any]]]:
    """Cluster exact duplicates and strict visual near-duplicates via union-find."""
    ids = [f["document_id"] for f in features]
    uf = _UnionFind(ids)
    match_reasons: list[dict[str, Any]] = []

    # 1. Exact PDF SHA256.
    by_pdf_sha: dict[str, list[str]] = collections.defaultdict(list)
    by_img_sha: dict[str, list[str]] = collections.defaultdict(list)
    for f in features:
        if f["pdf_sha256"]:
            by_pdf_sha[f["pdf_sha256"]].append(f["document_id"])
        if f["page1_img_sha256"]:
            by_img_sha[f["page1_img_sha256"]].append(f["document_id"])

    for sha, members in by_pdf_sha.items():
        if len(members) > 1:
            for m in members[1:]:
                uf.union(members[0], m)
            match_reasons.append({"reason": "exact_pdf_sha256", "sha256": sha, "members": sorted(members)})

    for sha, members in by_img_sha.items():
        if len(members) > 1:
            for m in members[1:]:
                uf.union(members[0], m)
            match_reasons.append({"reason": "exact_page1_image_sha256", "sha256": sha, "members": sorted(members)})

    # 2. Strict visual near-duplicates (both dHash AND normalized 32x32 pixel correlation).
    present = [f for f in features if f["vec32"] is not None and f["dhash64"] is not None]
    n = len(present)
    for i in range(n):
        fi = present[i]
        vi = fi["vec32"]
        di = fi["dhash64"]
        for j in range(i + 1, n):
            fj = present[j]
            if uf.find(fi["document_id"]) == uf.find(fj["document_id"]):
                continue
            hd = hamming64(di, fj["dhash64"])
            if hd > dhash_threshold:
                continue
            corr = float(np.dot(vi, fj["vec32"]))
            if corr >= corr_threshold:
                uf.union(fi["document_id"], fj["document_id"])
                match_reasons.append(
                    {
                        "reason": "visual_near_duplicate",
                        "pair": [fi["document_id"], fj["document_id"]],
                        "dhash64_hamming": hd,
                        "pixel_corr_32": round(corr, 4),
                    }
                )

    # Canonical sequential group IDs.
    root_to_members: dict[str, list[str]] = collections.defaultdict(list)
    for doc_id in sorted(ids):
        root_to_members[uf.find(doc_id)].append(doc_id)

    doc_to_group: dict[str, str] = {}
    for idx, (_root, members) in enumerate(sorted(root_to_members.items()), start=1):
        gid = f"grp_{idx:03d}"
        for m in members:
            doc_to_group[m] = gid
    return doc_to_group, match_reasons


def create_frozen_split(
    id_list_path: pathlib.Path,
    pdf_dir: pathlib.Path,
    out_dir: pathlib.Path,
    dev_size: int = EXPECTED_DEV_SIZE,
    test_size: int = EXPECTED_TEST_SIZE,
    seed: int = DEFAULT_SPLIT_SEED,
    dhash_threshold: int = 4,
    corr_threshold: float = 0.92,
) -> dict[str, Any]:
    """Generate and persist deterministic group-aware stratified 200/150 split."""
    doc_ids = sorted(
        {line.strip() for line in id_list_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    )
    if len(doc_ids) != dev_size + test_size:
        raise ValueError(f"Expected {dev_size + test_size} unique IDs, got {len(doc_ids)}")

    features = extract_non_annotation_features(doc_ids, pdf_dir)
    doc_to_group, dup_edges = build_duplicate_groups(
        features, dhash_threshold=dhash_threshold, corr_threshold=corr_threshold
    )
    feat_by_id = {f["document_id"]: f for f in features}

    clusters: dict[str, list[str]] = collections.defaultdict(list)
    for doc_id, gid in doc_to_group.items():
        clusters[gid].append(doc_id)

    # Deterministic stratified greedy allocation by cluster (keeps every duplicate group intact)
    # balancing (layout_group, scan_quality_group) counts toward target ratio dev_size / total.
    rng = random.Random(seed)
    target_ratio = dev_size / (dev_size + test_size)

    def cluster_stratum(gid: str) -> str:
        rep = sorted(clusters[gid])[0]
        f = feat_by_id[rep]
        return f"{f['layout_group']}|{f['scan_quality_group']}"

    # Shuffle deterministically within each stratum/size tie-break.
    cluster_items = []
    for gid, members in sorted(clusters.items()):
        cluster_items.append((gid, sorted(members), cluster_stratum(gid), rng.random()))

    # Allocate larger clusters first, then strata, using exact remaining-capacity DP/greedy check.
    # For small multi-doc clusters + singletons, assign multi-doc clusters first to avoid sum overshoot.
    cluster_items.sort(key=lambda x: (-len(x[1]), x[2], x[3]))

    dev_clusters: set[str] = set()
    test_clusters: set[str] = set()
    dev_count = 0
    test_count = 0
    stratum_dev: collections.Counter[str] = collections.Counter()
    stratum_total: collections.Counter[str] = collections.Counter()
    for _gid, members, st, _r in cluster_items:
        stratum_total[st] += len(members)

    for gid, members, st, _r in cluster_items:
        sz = len(members)
        can_dev = (dev_count + sz) <= dev_size
        can_test = (test_count + sz) <= test_size
        if can_dev and not can_test:
            pick = "dev"
        elif can_test and not can_dev:
            pick = "test"
        elif not can_dev and not can_test:
            raise RuntimeError(
                f"Indivisible duplicate cluster {gid} (size {sz}) conflicts with exact {dev_size}/{test_size} allocation."
            )
        else:
            desired_dev = stratum_total[st] * target_ratio
            dev_deficit = desired_dev - stratum_dev[st]
            # Secondary balance: overall remaining ratio.
            overall_dev_desired = (dev_count + test_count + sz) * target_ratio
            overall_deficit = overall_dev_desired - dev_count
            if dev_deficit > 0.0:
                pick = "dev"
            elif dev_deficit < 0.0:
                pick = "test"
            elif overall_deficit >= 0.0:
                pick = "dev"
            else:
                pick = "test"
        if pick == "dev":
            dev_clusters.add(gid)
            dev_count += sz
            stratum_dev[st] += sz
        else:
            test_clusters.add(gid)
            test_count += sz

    if dev_count != dev_size or test_count != test_size:
        raise RuntimeError(f"Allocation mismatch: dev={dev_count}, test={test_count}")

    multi_doc_clusters = {g: m for g, m in clusters.items() if len(m) > 1}

    manifest_rows: list[dict[str, Any]] = []
    for doc_id in doc_ids:
        f = feat_by_id[doc_id]
        gid = doc_to_group[doc_id]
        split = "dev" if gid in dev_clusters else "test"
        in_dup = len(clusters[gid]) > 1
        reason = (
            f"group_aware_stratified_seed={seed};cluster_size={len(clusters[gid])}"
            + (";duplicate_cluster_kept_together" if in_dup else "")
        )
        manifest_rows.append(
            {
                "document_id": doc_id,
                "split": split,
                "duplicate_group_id": gid,
                "pdf_sha256": f["pdf_sha256"],
                "source_file": f"data/raw/pdfs/{doc_id}.pdf",
                "source_url": pdf_source_url(doc_id),
                "page_count": f["page_count"],
                "vendor_group": f["vendor_group"],
                "layout_group": f["layout_group"],
                "scan_quality_group": f["scan_quality_group"],
                "selection_seed": seed,
                "selection_reason": reason,
            }
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "frozen_split_manifest.csv"
    json_path = out_dir / "frozen_split_manifest.json"
    meta_path = out_dir / "split_metadata.json"

    fieldnames = [
        "document_id",
        "split",
        "duplicate_group_id",
        "pdf_sha256",
        "source_file",
        "source_url",
        "page_count",
        "vendor_group",
        "layout_group",
        "scan_quality_group",
        "selection_seed",
        "selection_reason",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in manifest_rows:
            writer.writerow(row)

    json_path.write_text(json.dumps(manifest_rows, indent=2), encoding="utf-8")

    # Coverage summaries (non-annotation).
    def dist_by_split(col: str) -> dict[str, dict[str, int]]:
        d: dict[str, dict[str, int]] = {"dev": {}, "test": {}}
        for row in manifest_rows:
            k = str(row[col])
            d[row["split"]][k] = d[row["split"]].get(k, 0) + 1
        return d

    metadata = {
        "created_at_utc": utc_now_iso(),
        "algorithm": "group_aware_stratified_greedy_v1",
        "seed": seed,
        "dev_size": dev_size,
        "test_size": test_size,
        "total_ids": len(doc_ids),
        "duplicate_detection_params": {
            "exact_pdf_sha256": True,
            "exact_page1_image_sha256": True,
            "dhash64_hamming_max": dhash_threshold,
            "pixel_corr_32_min": corr_threshold,
        },
        "annotation_values_used": False,
        "model_predictions_used": False,
        "cluster_count": len(clusters),
        "multi_doc_cluster_count": len(multi_doc_clusters),
        "multi_doc_clusters": {g: sorted(m) for g, m in sorted(multi_doc_clusters.items())},
        "duplicate_edges": dup_edges,
        "coverage_by_layout_group": dist_by_split("layout_group"),
        "coverage_by_scan_quality_group": dist_by_split("scan_quality_group"),
        "coverage_by_page_count": dist_by_split("page_count"),
        "unique_vendor_proxy_groups_dev": len({r["vendor_group"] for r in manifest_rows if r["split"] == "dev"}),
        "unique_vendor_proxy_groups_test": len({r["vendor_group"] for r in manifest_rows if r["split"] == "test"}),
        "manifest_csv_sha256": sha256_file(csv_path),
        "manifest_json_sha256": sha256_file(json_path),
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata
