from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .config import SPEC, DotPlateSpec


def regular_grid(spec: DotPlateSpec = SPEC) -> np.ndarray:
    xs = spec.margin_x_mm + 0.5 * spec.dot_pitch_mm + np.arange(spec.regular_cols) * spec.dot_pitch_mm
    ys = spec.margin_y_mm + 0.5 * spec.dot_pitch_mm + np.arange(spec.regular_rows) * spec.dot_pitch_mm
    xx, yy = np.meshgrid(xs, ys)
    return np.column_stack([xx.ravel(), yy.ravel()])


def regular_axes(spec: DotPlateSpec = SPEC) -> tuple[np.ndarray, np.ndarray]:
    xs = spec.margin_x_mm + 0.5 * spec.dot_pitch_mm + np.arange(spec.regular_cols) * spec.dot_pitch_mm
    ys = spec.margin_y_mm + 0.5 * spec.dot_pitch_mm + np.arange(spec.regular_rows) * spec.dot_pitch_mm
    return xs, ys


def write_points_csv(path: Path, points: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["x_mm", "y_mm"])
        writer.writerows(points.tolist())


def write_reference_outputs(out_dir: Path) -> None:
    write_points_csv(out_dir / "reference_regular_points_mm.csv", regular_grid())
