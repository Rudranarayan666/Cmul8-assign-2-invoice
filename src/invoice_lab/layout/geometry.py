"""Strict coordinate conversion, clipping, scaling, and IoU helpers.

Canonical reference frame: `page_image_pixels` = [x1, y1, x2, y2] with origin at top-left
of the upright rendered page PNG (matching PyMuPDF `get_pixmap(dpi=...)`).
"""

from __future__ import annotations

from collections.abc import Sequence


def clip_bbox(bbox: Sequence[float], width: float, height: float) -> list[float]:
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    cx1 = max(0.0, min(float(width), x1))
    cy1 = max(0.0, min(float(height), y1))
    cx2 = max(cx1, min(float(width), x2))
    cy2 = max(cy1, min(float(height), y2))
    return [cx1, cy1, cx2, cy2]


def bbox_area(bbox: Sequence[float]) -> float:
    w = max(0.0, float(bbox[2]) - float(bbox[0]))
    h = max(0.0, float(bbox[3]) - float(bbox[1]))
    return w * h


def bbox_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    iy1 = max(float(a[1]), float(b[1]))
    ix2 = min(float(a[2]), float(b[2]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    union = bbox_area(a) + bbox_area(b) - inter
    if union <= 0.0:
        return 0.0
    return inter / union


def union_bboxes(bboxes: Sequence[Sequence[float]]) -> list[float]:
    if not bboxes:
        raise ValueError("Cannot union empty bbox sequence")
    return [
        min(float(b[0]) for b in bboxes),
        min(float(b[1]) for b in bboxes),
        max(float(b[2]) for b in bboxes),
        max(float(b[3]) for b in bboxes),
    ]


def scale_bbox(
    bbox: Sequence[float],
    src_width: float,
    src_height: float,
    dst_width: float,
    dst_height: float,
) -> list[float]:
    sx = float(dst_width) / max(float(src_width), 1e-9)
    sy = float(dst_height) / max(float(src_height), 1e-9)
    return [
        float(bbox[0]) * sx,
        float(bbox[1]) * sy,
        float(bbox[2]) * sx,
        float(bbox[3]) * sy,
    ]


def pixels_to_label_studio_percent(
    bbox: Sequence[float],
    image_width: float,
    image_height: float,
) -> dict[str, float]:
    """Convert [x1, y1, x2, y2] in pixels to Label Studio percentage x/y/width/height."""
    x1, y1, x2, y2 = clip_bbox(bbox, image_width, image_height)
    return {
        "x": round(100.0 * x1 / float(image_width), 4),
        "y": round(100.0 * y1 / float(image_height), 4),
        "width": round(100.0 * (x2 - x1) / float(image_width), 4),
        "height": round(100.0 * (y2 - y1) / float(image_height), 4),
    }


def label_studio_percent_to_pixels(
    ls_val: dict[str, float],
    image_width: float,
    image_height: float,
) -> list[float]:
    """Convert Label Studio percentage x/y/width/height back to [x1, y1, x2, y2] pixels."""
    x1 = float(ls_val["x"]) * float(image_width) / 100.0
    y1 = float(ls_val["y"]) * float(image_height) / 100.0
    x2 = (float(ls_val["x"]) + float(ls_val["width"])) * float(image_width) / 100.0
    y2 = (float(ls_val["y"]) + float(ls_val["height"])) * float(image_height) / 100.0
    return [round(v, 2) for v in clip_bbox([x1, y1, x2, y2], image_width, image_height)]


def rotate_bbox_cw(
    bbox: Sequence[float],
    width: float,
    height: float,
    degrees_cw: int,
) -> tuple[list[float], float, float]:
    """Rotate [x1, y1, x2, y2] clockwise by 0/90/180/270 degrees."""
    deg = degrees_cw % 360
    x1, y1, x2, y2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if deg == 0:
        return [x1, y1, x2, y2], width, height
    if deg == 90:
        return [height - y2, x1, height - y1, x2], height, width
    if deg == 180:
        return [width - x2, height - y2, width - x1, height - y1], width, height
    if deg == 270:
        return [y1, width - x2, y2, width - x1], height, width
    raise ValueError(f"Unsupported rotation degrees: {degrees_cw}")


def vertical_overlap_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    iy1 = max(float(a[1]), float(b[1]))
    iy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, iy2 - iy1)
    min_h = max(1e-6, min(float(a[3]) - float(a[1]), float(b[3]) - float(b[1])))
    return inter / min_h


def horizontal_overlap_ratio(a: Sequence[float], b: Sequence[float]) -> float:
    ix1 = max(float(a[0]), float(b[0]))
    ix2 = min(float(a[2]), float(b[2]))
    inter = max(0.0, ix2 - ix1)
    min_w = max(1e-6, min(float(a[2]) - float(a[0]), float(b[2]) - float(b[0])))
    return inter / min_w


def page_region(bbox: Sequence[float], page_width: float, page_height: float) -> str:
    cy = 0.5 * (float(bbox[1]) + float(bbox[3])) / max(float(page_height), 1.0)
    cx = 0.5 * (float(bbox[0]) + float(bbox[2])) / max(float(page_width), 1.0)
    vert = "header" if cy < 0.35 else ("middle" if cy < 0.68 else "footer")
    horiz = "left" if cx < 0.38 else ("center" if cx < 0.65 else "right")
    return f"{vert}_{horiz}"
