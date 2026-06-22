from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter


@dataclass
class DetectionResult:
    image: np.ndarray
    x_peaks: np.ndarray
    y_peaks: np.ndarray
    center_grid_px: np.ndarray
    pitch_px: float

    @property
    def centers_px(self) -> np.ndarray:
        return self.center_grid_px.reshape(-1, 2)


def load_grayscale(path: str) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def _smooth_1d(values: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return values.astype(float)
    kernel = np.ones(radius * 2 + 1, dtype=float)
    kernel /= kernel.sum()
    return np.convolve(values.astype(float), kernel, mode="same")


def _estimate_pitch(profile: np.ndarray, min_pitch: int = 35, max_pitch: int = 70) -> float:
    values = profile.astype(float) - float(np.mean(profile))
    corr = np.correlate(values, values, mode="full")[len(values) - 1 :]
    hi = min(max_pitch, len(corr) - 1)
    return float(min_pitch + np.argmax(corr[min_pitch : hi + 1]))


def _find_peaks(profile: np.ndarray, pitch: float, min_strength: float = 0.16) -> tuple[np.ndarray, np.ndarray]:
    smooth = _smooth_1d(profile, max(1, int(round(pitch * 0.08))))
    threshold = np.percentile(smooth, 50) + min_strength * (np.percentile(smooth, 99) - np.percentile(smooth, 50))
    distance = max(3, int(round(pitch * 0.62)))
    candidates = np.flatnonzero(
        (smooth[1:-1] >= smooth[:-2]) & (smooth[1:-1] > smooth[2:]) & (smooth[1:-1] > threshold)
    ) + 1

    chosen: list[int] = []
    for idx in candidates[np.argsort(smooth[candidates])[::-1]]:
        if all(abs(int(idx) - old) >= distance for old in chosen):
            chosen.append(int(idx))

    return np.asarray(sorted(chosen), dtype=float), smooth


def _subpixel_peak(profile: np.ndarray, index: float, radius: int = 3) -> float:
    i = int(round(index))
    lo = max(0, i - radius)
    hi = min(len(profile), i + radius + 1)
    xs = np.arange(lo, hi, dtype=float)
    values = profile[lo:hi]
    weights = np.maximum(values - np.percentile(values, 20), 0.0)
    if float(weights.sum()) <= 0.0:
        return float(index)
    return float((xs * weights).sum() / weights.sum())


def _refine_center(image: np.ndarray, x: float, y: float, radius: int) -> tuple[float, float]:
    h, w = image.shape
    xi = int(round(x))
    yi = int(round(y))
    x0 = max(0, xi - radius)
    x1 = min(w, xi + radius + 1)
    y0 = max(0, yi - radius)
    y1 = min(h, yi + radius + 1)
    patch = image[y0:y1, x0:x1]
    if patch.size == 0:
        return x, y

    local_bg = np.percentile(patch, 85)
    weights = np.maximum(local_bg - patch, 0.0)
    weights = np.maximum(weights - np.percentile(weights, 35), 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return x, y

    yy, xx = np.indices(patch.shape)
    cx = float(((xx + x0) * weights).sum() / total)
    cy = float(((yy + y0) * weights).sum() / total)
    return cx, cy


def detect_grid(image: np.ndarray) -> DetectionResult:
    img8 = Image.fromarray(np.clip(image, 0, 255).astype(np.uint8))
    background = np.asarray(img8.filter(ImageFilter.MedianFilter(size=31)), dtype=np.float32)
    darkness = np.maximum(background - image, 0.0)

    col_profile = _smooth_1d(darkness.mean(axis=0), 2)
    row_profile = _smooth_1d(darkness.mean(axis=1), 2)
    pitch = float(np.median([_estimate_pitch(col_profile), _estimate_pitch(row_profile)]))

    x_peaks, col_smooth = _find_peaks(col_profile, pitch)
    y_peaks, row_smooth = _find_peaks(row_profile, pitch)
    x_peaks = np.asarray([_subpixel_peak(col_smooth, x) for x in x_peaks], dtype=float)
    y_peaks = np.asarray([_subpixel_peak(row_smooth, y) for y in y_peaks], dtype=float)

    radius = max(4, int(round(pitch * 0.28)))
    center_grid = np.empty((len(y_peaks), len(x_peaks), 2), dtype=float)
    for iy, y in enumerate(y_peaks):
        for ix, x in enumerate(x_peaks):
            center_grid[iy, ix] = _refine_center(image, x, y, radius)

    return DetectionResult(
        image=image,
        x_peaks=x_peaks,
        y_peaks=y_peaks,
        center_grid_px=center_grid,
        pitch_px=pitch,
    )
