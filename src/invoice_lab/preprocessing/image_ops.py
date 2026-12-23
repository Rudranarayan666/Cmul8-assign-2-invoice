"""Reproducible grayscale, contrast, deskew, denoise, threshold, and upscale transforms.

Implemented with Pillow + NumPy (+ SciPy) so core baseline requires no OpenCV binary;
tracks whether coordinates shifted (e.g. upscale or deskew) so bounding boxes map back
to the original rendered page image pixel frame.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage


def estimate_skew_angle(gray: Image.Image, max_angle: float = 5.0, step: float = 0.5) -> float:
    """Estimate small document skew angle (degrees) via horizontal projection variance."""
    small = gray.copy()
    small.thumbnail((600, 800), Image.Resampling.BILINEAR)
    arr = (np.asarray(small, dtype=np.float32) < 180).astype(np.float32)
    if arr.sum() < 50:
        return 0.0
    best_angle = 0.0
    best_score = -1.0
    angles = np.arange(-max_angle, max_angle + step * 0.5, step)
    for angle in angles:
        rotated = ndimage.rotate(arr, float(angle), reshape=False, order=0, cval=0.0)
        proj = rotated.sum(axis=1)
        score = float(np.var(proj))
        if score > best_score:
            best_score = score
            best_angle = float(angle)
    return best_angle


def adaptive_sauvola_like(gray: Image.Image, window: int = 25, k: float = 0.12) -> Image.Image:
    """Local mean/std adaptive binarization using SciPy uniform_filter (no OpenCV required)."""
    arr = np.asarray(gray, dtype=np.float32)
    mean = ndimage.uniform_filter(arr, size=window)
    mean_sq = ndimage.uniform_filter(arr * arr, size=window)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)
    thresh = mean * (1.0 + k * ((std / 128.0) - 1.0))
    out = np.where(arr > thresh, 255, 0).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def local_contrast_stretch(gray: Image.Image, block: int = 64) -> Image.Image:
    """Mild tile-wise percentile contrast enhancement (CLAHE-like fallback without cv2)."""
    arr = np.asarray(gray, dtype=np.float32)
    mean = ndimage.uniform_filter(arr, size=block)
    centered = arr - mean + 210.0
    out = np.clip(centered, 0, 255).astype(np.uint8)
    return Image.fromarray(out, mode="L")


def apply_preprocessing(image: Image.Image, mode: str) -> tuple[Image.Image, dict]:
    """Apply a named preprocessing pipeline; returns (processed_image, coordinate_transform)."""
    orig_w, orig_h = image.size
    transform = {
        "mode": mode,
        "orig_width": orig_w,
        "orig_height": orig_h,
        "scale_x": 1.0,
        "scale_y": 1.0,
        "deskew_angle_deg": 0.0,
    }

    if mode == "original":
        return image, transform

    gray = image.convert("L")
    if mode == "grayscale":
        return gray, transform

    if mode == "autocontrast":
        return ImageOps.autocontrast(gray, cutoff=1), transform

    if mode == "denoise":
        return gray.filter(ImageFilter.MedianFilter(size=3)), transform

    if mode == "adaptive_threshold":
        return adaptive_sauvola_like(gray, window=25, k=0.12), transform

    if mode == "clahe_like":
        return local_contrast_stretch(gray, block=64), transform

    if mode == "deskew":
        angle = estimate_skew_angle(gray, max_angle=5.0, step=0.5)
        transform["deskew_angle_deg"] = angle
        if abs(angle) < 0.4:
            return gray, transform
        return gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255), transform

    if mode == "upscale_150":
        scale = 1.5
        nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
        transform["scale_x"] = nw / orig_w
        transform["scale_y"] = nh / orig_h
        return gray.resize((nw, nh), Image.Resampling.LANCZOS), transform

    if mode == "gray_autocontrast_upscale150":
        g = ImageOps.autocontrast(gray, cutoff=1)
        scale = 1.5
        nw, nh = int(round(orig_w * scale)), int(round(orig_h * scale))
        transform["scale_x"] = nw / orig_w
        transform["scale_y"] = nh / orig_h
        return g.resize((nw, nh), Image.Resampling.LANCZOS), transform

    if mode == "gray_denoise_autocontrast":
        g = gray.filter(ImageFilter.MedianFilter(size=3))
        return ImageOps.autocontrast(g, cutoff=1), transform

    if mode == "gray_deskew_autocontrast":
        angle = estimate_skew_angle(gray, max_angle=5.0, step=0.5)
        transform["deskew_angle_deg"] = angle
        g = gray if abs(angle) < 0.4 else gray.rotate(angle, resample=Image.Resampling.BICUBIC, fillcolor=255)
        return ImageOps.autocontrast(g, cutoff=1), transform

    raise ValueError(f"Unknown preprocessing mode: {mode!r}")


AVAILABLE_PREPROCESSING_MODES: tuple[str, ...] = (
    "original",
    "grayscale",
    "autocontrast",
    "denoise",
    "adaptive_threshold",
    "clahe_like",
    "deskew",
    "upscale_150",
    "gray_autocontrast_upscale150",
    "gray_denoise_autocontrast",
    "gray_deskew_autocontrast",
)
