"""Lossless parser for raw INV-CDIP annotation JSON files.

IMPORTANT:
- Preserves EVERY occurrence in `Fields`, including duplicate field labels.
  (Unlike upstream `download_data.py::read_annotation`, which silently overwrites duplicates.)
- Parses `image_dims` string formatted as `"[height, width, channels]"`.
- Never infers missing fields as explicitly absent without noting annotation semantics.
- Intended to be imported ONLY by schema audit, dev tooling, and post-freeze scoring code.
  Prediction code must never import or call this module.
"""

from __future__ import annotations

import ast
import json
import pathlib
from dataclasses import dataclass

from invoice_lab.config import RAW_TO_CANONICAL_LABEL


@dataclass(frozen=True)
class RawBBox:
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    def as_list(self) -> list[int]:
        return [self.xmin, self.ymin, self.xmax, self.ymax]

    def is_valid(self) -> bool:
        return self.xmin >= 0 and self.ymin >= 0 and self.xmax > self.xmin and self.ymax > self.ymin

    def scale_to(self, src_w: int, src_h: int, dst_w: int, dst_h: int) -> list[float]:
        sx = dst_w / src_w
        sy = dst_h / src_h
        return [self.xmin * sx, self.ymin * sy, self.xmax * sx, self.ymax * sy]


@dataclass(frozen=True)
class AnnotationOccurrence:
    document_id: str
    occurrence_index: int
    raw_label: str
    canonical_field: str
    value_text: str
    value_bbox: RawBBox
    key_text: str | None
    key_bbox: RawBBox | None
    page: int  # INV-CDIP annotations cover page 1 only (no page field in JSON).
    annotation_image_width: int
    annotation_image_height: int
    annotation_image_channels: int
    page_explicitly_annotated: bool = False


@dataclass(frozen=True)
class DocumentAnnotation:
    document_id: str
    image_height: int
    image_width: int
    image_channels: int
    occurrences: tuple[AnnotationOccurrence, ...]

    def by_field(self) -> dict[str, list[AnnotationOccurrence]]:
        grouped: dict[str, list[AnnotationOccurrence]] = {}
        for occ in self.occurrences:
            grouped.setdefault(occ.canonical_field, []).append(occ)
        return grouped


def parse_image_dims(raw_dims: str | list[int]) -> tuple[int, int, int]:
    """Parse INV-CDIP image_dims (serialized as '[height, width, channels]')."""
    if isinstance(raw_dims, str):
        parsed = ast.literal_eval(raw_dims)
    else:
        parsed = raw_dims
    if not isinstance(parsed, (list, tuple)) or len(parsed) != 3:
        raise ValueError(f"Unexpected image_dims format: {raw_dims!r}")
    h, w, c = (int(parsed[0]), int(parsed[1]), int(parsed[2]))
    if h <= 0 or w <= 0 or c <= 0:
        raise ValueError(f"Invalid image_dims values: {(h, w, c)}")
    return h, w, c


def _parse_bbox(raw_bbox: dict | None) -> RawBBox | None:
    if raw_bbox is None:
        return None
    return RawBBox(
        xmin=int(raw_bbox["xmin"]),
        ymin=int(raw_bbox["ymin"]),
        xmax=int(raw_bbox["xmax"]),
        ymax=int(raw_bbox["ymax"]),
    )


def parse_annotation_file(path: pathlib.Path) -> DocumentAnnotation:
    """Parse a single raw INV-CDIP JSON annotation without discarding duplicates."""
    doc_id = path.stem
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "Fields" not in payload or "image_dims" not in payload:
        raise ValueError(f"Malformed annotation file {path}: missing Fields or image_dims")
    if not isinstance(payload["Fields"], list):
        raise ValueError(f"Malformed annotation file {path}: Fields must be a list")

    img_h, img_w, img_c = parse_image_dims(payload["image_dims"])
    occurrences: list[AnnotationOccurrence] = []
    for idx, entry in enumerate(payload["Fields"]):
        val = entry["value"]
        key = entry.get("key") or {}
        raw_label = str(val["label"])
        if raw_label not in RAW_TO_CANONICAL_LABEL:
            raise ValueError(f"Unknown raw label {raw_label!r} in {path}")
        val_bbox = _parse_bbox(val.get("bbox"))
        if val_bbox is None:
            raise ValueError(f"Missing value bbox in {path} entry {idx}")
        key_tag = key.get("tag")
        key_bbox = _parse_bbox(key.get("bbox"))
        occurrences.append(
            AnnotationOccurrence(
                document_id=doc_id,
                occurrence_index=idx,
                raw_label=raw_label,
                canonical_field=RAW_TO_CANONICAL_LABEL[raw_label],
                value_text=str(val["tag"]),
                value_bbox=val_bbox,
                key_text=None if key_tag is None else str(key_tag),
                key_bbox=key_bbox,
                page=1,
                annotation_image_width=img_w,
                annotation_image_height=img_h,
                annotation_image_channels=img_c,
                page_explicitly_annotated=False,
            )
        )
    return DocumentAnnotation(
        document_id=doc_id,
        image_height=img_h,
        image_width=img_w,
        image_channels=img_c,
        occurrences=tuple(occurrences),
    )


def load_annotations_for_ids(
    doc_ids: list[str],
    anno_dir: pathlib.Path,
) -> dict[str, DocumentAnnotation]:
    """Load parsed annotations strictly for the explicitly requested document IDs."""
    loaded: dict[str, DocumentAnnotation] = {}
    for doc_id in doc_ids:
        p = anno_dir / f"{doc_id}.json"
        if not p.exists():
            raise FileNotFoundError(f"Missing annotation JSON for {doc_id}: {p}")
        loaded[doc_id] = parse_annotation_file(p)
    return loaded
