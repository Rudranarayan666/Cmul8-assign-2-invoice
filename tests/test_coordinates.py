"""Tests for coordinate conversions, clipping, rotation, scaling, and IoU."""

from __future__ import annotations

from invoice_lab.layout.geometry import (
    bbox_iou,
    clip_bbox,
    label_studio_percent_to_pixels,
    pixels_to_label_studio_percent,
    rotate_bbox_cw,
    scale_bbox,
)


def test_pixel_percent_roundtrip() -> None:
    box = [170.0, 220.0, 510.0, 330.0]
    pct = pixels_to_label_studio_percent(box, 1700, 2200)
    assert pct == {"x": 10.0, "y": 10.0, "width": 20.0, "height": 5.0}
    back = label_studio_percent_to_pixels(pct, 1700, 2200)
    assert back == box


def test_clip_and_iou() -> None:
    assert clip_bbox([-10, 5, 1050, 200], 1000, 500) == [0.0, 5.0, 1000.0, 200.0]
    assert bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    assert bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0.0
    assert round(bbox_iou([0, 0, 10, 10], [5, 0, 15, 10]), 4) == round(50 / 150, 4)


def test_rotate_bbox_full_circle() -> None:
    b0 = [10.0, 20.0, 50.0, 40.0]
    b90, w1, h1 = rotate_bbox_cw(b0, 200, 100, 90)
    b180, w2, h2 = rotate_bbox_cw(b90, w1, h1, 90)
    b270, w3, h3 = rotate_bbox_cw(b180, w2, h2, 90)
    b360, w4, h4 = rotate_bbox_cw(b270, w3, h3, 90)
    assert (w4, h4) == (200, 100)
    assert b360 == b0


def test_scale_bbox() -> None:
    assert scale_bbox([100, 200, 300, 400], 1000, 2000, 500, 1000) == [50.0, 100.0, 150.0, 200.0]
