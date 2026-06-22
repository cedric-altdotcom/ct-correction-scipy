from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import Calibration


def _normalize_image(image: np.ndarray) -> Image.Image:
    lo, hi = np.percentile(image, [1, 99])
    scaled = (np.clip(image, lo, hi) - lo) / max(1e-6, hi - lo)
    return Image.fromarray(np.uint8(scaled * 255), mode="L").convert("RGB")


def save_overlay(image: np.ndarray, cal: Calibration, path: Path, stride: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = _normalize_image(image)
    draw = ImageDraw.Draw(canvas, "RGBA")
    pitch = np.median(np.linalg.norm(np.diff(cal.ideal_grid_px, axis=1), axis=2))
    ring_r = max(2.0, float(pitch) * 0.24)

    for x, y in cal.ideal_grid_px[::stride, ::stride].reshape(-1, 2):
        draw.ellipse((x - ring_r, y - ring_r, x + ring_r, y + ring_r), outline=(255, 0, 0, 150), width=1)

    for (x, y), ok in zip(cal.observed_grid_px[::stride, ::stride].reshape(-1, 2), cal.inlier_mask[::stride, ::stride].ravel()):
        rr = max(1.0, ring_r * 0.25)
        color = (0, 220, 255, 190) if ok else (255, 210, 0, 210)
        draw.ellipse((x - rr, y - rr, x + rr, y + rr), fill=color)

    canvas.save(path)


def save_vector_field(image: np.ndarray, cal: Calibration, path: Path, stride: int = 8, scale: float = 18.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas = _normalize_image(image)
    draw = ImageDraw.Draw(canvas, "RGBA")
    points = cal.ideal_grid_px[::stride, ::stride]
    residual = cal.filled_residual_grid_px[::stride, ::stride]
    mag = np.sqrt(np.sum(cal.filled_residual_grid_px**2, axis=2))
    max_mag = float(np.percentile(mag, 98)) or 1.0

    for (x, y), (dx, dy) in zip(points.reshape(-1, 2), residual.reshape(-1, 2)):
        strength = min(1.0, float(np.hypot(dx, dy)) / max_mag)
        color = (int(255 * strength), int(70 + 140 * (1.0 - strength)), int(255 * (1.0 - strength)), 220)
        x2 = x + dx * scale
        y2 = y + dy * scale
        draw.line((x, y, x2, y2), fill=color, width=2)
        draw.ellipse((x2 - 2, y2 - 2, x2 + 2, y2 + 2), fill=color)

    canvas.save(path)


def save_distortion_map(cal: Calibration, path: Path, scale: int = 6) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mag = np.sqrt(np.sum(cal.filled_residual_grid_px**2, axis=2))
    lo, hi = np.percentile(mag, [2, 98])
    norm = (np.clip(mag, lo, hi) - lo) / max(1e-6, hi - lo)
    rgb = np.dstack(
        [
            np.uint8(255 * norm),
            np.uint8(80 + 110 * (1.0 - np.abs(norm - 0.5) * 2.0)),
            np.uint8(255 * (1.0 - norm)),
        ]
    )
    img = Image.fromarray(rgb, mode="RGB")
    img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    img.save(path)
