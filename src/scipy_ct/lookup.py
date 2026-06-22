from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from scipy.interpolate import interpn

from .geometry import Calibration


def _interpn_residual(values: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    rows, cols = values.shape[:2]
    uu = np.clip(u, 0.0, cols - 1.0)
    vv = np.clip(v, 0.0, rows - 1.0)
    points = np.column_stack([vv, uu])
    axes = (np.arange(rows, dtype=float), np.arange(cols, dtype=float))
    dx = interpn(axes, values[:, :, 0], points, method="linear", bounds_error=False, fill_value=None)
    dy = interpn(axes, values[:, :, 1], points, method="linear", bounds_error=False, fill_value=None)
    return np.column_stack([dx, dy])


def build_reference_lookup(cal: Calibration, image_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    h, w = image_shape
    inv_h = np.linalg.inv(cal.homography_ref_to_px)
    ref0 = cal.reference_grid_mm[0, 0]
    xs = np.arange(w, dtype=np.float64)
    map_x = np.empty((h, w), dtype=np.float32)
    map_y = np.empty((h, w), dtype=np.float32)

    for y in range(h):
        pixels = np.column_stack([xs, np.full(w, y, dtype=np.float64), np.ones(w, dtype=np.float64)])
        ref_h = (inv_h @ pixels.T).T
        ref = ref_h[:, :2] / ref_h[:, 2:3]
        u = ref[:, 0] - ref0[0]
        v = ref[:, 1] - ref0[1]
        disp = _interpn_residual(cal.filled_residual_grid_px, u, v)
        map_x[y] = (xs + disp[:, 0]).astype(np.float32)
        map_y[y] = (y + disp[:, 1]).astype(np.float32)

    return map_x, map_y


def remap_with_interpn(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, chunk_rows: int = 128) -> np.ndarray:
    h, w = image.shape
    axes = (np.arange(h, dtype=float), np.arange(w, dtype=float))
    output = np.empty((h, w), dtype=np.float32)

    for y0 in range(0, h, chunk_rows):
        y1 = min(h, y0 + chunk_rows)
        sx = np.clip(map_x[y0:y1], 0.0, w - 1.0)
        sy = np.clip(map_y[y0:y1], 0.0, h - 1.0)
        points = np.column_stack([sy.ravel(), sx.ravel()])
        output[y0:y1] = interpn(axes, image, points, method="linear", bounds_error=False, fill_value=0.0).reshape(y1 - y0, w)

    return np.clip(output, 0, 255).astype(np.uint8)


def save_lookup(path: Path, cal: Calibration, image_shape: tuple[int, int], sdd_mm: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    path.parent.mkdir(parents=True, exist_ok=True)
    map_x, map_y = build_reference_lookup(cal, image_shape)
    np.savez_compressed(
        path,
        map_x=map_x,
        map_y=map_y,
        homography_ref_to_px=cal.homography_ref_to_px,
        reference_origin_mm=cal.reference_grid_mm[0, 0],
        inlier_mask=cal.inlier_mask.astype(np.uint8),
        sdd_mm=np.asarray(np.nan if sdd_mm is None else sdd_mm, dtype=float),
    )
    return map_x, map_y


def apply_lookup_to_image(image: np.ndarray, lookup_path: Path) -> np.ndarray:
    with np.load(lookup_path) as data:
        map_x = data["map_x"]
        map_y = data["map_y"]
    return remap_with_interpn(image.astype(np.float32), map_x, map_y)


def save_corrected_outputs(image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray, out_dir: Path) -> None:
    corrected = remap_with_interpn(image.astype(np.float32), map_x, map_y)
    Image.fromarray(corrected, mode="L").save(out_dir / "corrected_dotplate_scipy.tif")
    preview = Image.fromarray(corrected, mode="L")
    preview.thumbnail((1600, 1200))
    preview.save(out_dir / "corrected_preview.png")
