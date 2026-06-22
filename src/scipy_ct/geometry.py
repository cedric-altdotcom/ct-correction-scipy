from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import Rbf
from scipy.optimize import minimize

from .config import SPEC, DotPlateSpec
from .reference import regular_axes


@dataclass
class Calibration:
    col0: int
    row0: int
    homography_ref_to_px: np.ndarray
    reference_grid_mm: np.ndarray
    ideal_grid_px: np.ndarray
    observed_grid_px: np.ndarray
    residual_grid_px: np.ndarray
    inlier_mask: np.ndarray
    filled_residual_grid_px: np.ndarray
    radial_grid_px: np.ndarray
    tangential_grid_px: np.ndarray
    optimizer_success: bool
    optimizer_objective: float
    rbf_control_count: int


def _affine_fit(src: np.ndarray, dst: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xmat = np.column_stack([src[:, 0], src[:, 1], np.ones(len(src))])
    ax = np.linalg.lstsq(xmat, dst[:, 0], rcond=None)[0]
    ay = np.linalg.lstsq(xmat, dst[:, 1], rcond=None)[0]
    pred = np.column_stack([xmat @ ax, xmat @ ay])
    return pred, ax, ay


def _normalize_points(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = points.mean(axis=0)
    distance = np.sqrt(np.sum((points - mean) ** 2, axis=1)).mean()
    scale = np.sqrt(2.0) / max(distance, 1e-12)
    transform = np.array([[scale, 0.0, -scale * mean[0]], [0.0, scale, -scale * mean[1]], [0.0, 0.0, 1.0]])
    homo = np.column_stack([points, np.ones(len(points))])
    normed = (transform @ homo.T).T[:, :2]
    return normed, transform


def _matrix_to_params(matrix: np.ndarray) -> np.ndarray:
    matrix = matrix / matrix[2, 2]
    return np.array([matrix[0, 0], matrix[0, 1], matrix[0, 2], matrix[1, 0], matrix[1, 1], matrix[1, 2], matrix[2, 0], matrix[2, 1]])


def _params_to_matrix(params: np.ndarray) -> np.ndarray:
    return np.array(
        [
            [params[0], params[1], params[2]],
            [params[3], params[4], params[5]],
            [params[6], params[7], 1.0],
        ],
        dtype=float,
    )


def fit_homography_dlt(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    src_n, src_t = _normalize_points(src)
    dst_n, dst_t = _normalize_points(dst)
    rows: list[list[float]] = []
    for (x, y), (u, v) in zip(src_n, dst_n):
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
        rows.append([x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y, -u])
    amat = np.asarray(rows, dtype=float)
    if weights is not None:
        amat *= np.repeat(np.sqrt(weights), 2)[:, None]
    _, _, vh = np.linalg.svd(amat, full_matrices=False)
    h_norm = vh[-1].reshape(3, 3)
    h = np.linalg.inv(dst_t) @ h_norm @ src_t
    return h / h[2, 2]


def apply_homography(matrix: np.ndarray, points: np.ndarray) -> np.ndarray:
    homo = np.column_stack([points, np.ones(len(points))])
    projected = (matrix @ homo.T).T
    return projected[:, :2] / projected[:, 2:3]


def fit_homography_minimize(src: np.ndarray, dst: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, bool, float]:
    src_n, src_t = _normalize_points(src)
    dst_n, dst_t = _normalize_points(dst)
    h0 = fit_homography_dlt(src_n, dst_n, weights)
    p0 = _matrix_to_params(h0)
    if weights is None:
        w = np.ones(len(src_n), dtype=float)
    else:
        w = weights.astype(float) / max(float(np.mean(weights)), 1e-12)

    def objective(params: np.ndarray) -> float:
        projected = apply_homography(_params_to_matrix(params), src_n)
        if not np.all(np.isfinite(projected)):
            return 1e30
        residual = projected - dst_n
        return float(np.mean(w * np.sum(residual**2, axis=1)))

    initial_objective = objective(p0)
    result = minimize(objective, p0, method="BFGS", options={"maxiter": 500, "gtol": 1e-10})
    objective_value = float(result.fun) if np.isfinite(result.fun) else initial_objective
    converged = bool(result.success or objective_value <= max(initial_objective, 1e-12))
    h_norm = _params_to_matrix(result.x if np.isfinite(result.fun) else p0)
    h = np.linalg.inv(dst_t) @ h_norm @ src_t
    return h / h[2, 2], converged, objective_value


def _best_axis_start(observed: np.ndarray, reference: np.ndarray, count: int) -> int:
    best_start = 0
    best_rmse = float("inf")
    for start in range(0, len(reference) - count + 1):
        segment = reference[start : start + count]
        amat = np.column_stack([segment, np.ones(len(segment))])
        coeff = np.linalg.lstsq(amat, observed, rcond=None)[0]
        rmse = float(np.sqrt(np.mean((observed - amat @ coeff) ** 2)))
        if rmse < best_rmse:
            best_rmse = rmse
            best_start = start
    return best_start


def _sample_rbf_controls(coords: np.ndarray, values: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if len(coords) <= max_points:
        return coords, values
    rows = coords[:, 0]
    cols = coords[:, 1]
    edge = (rows == rows.min()) | (rows == rows.max()) | (cols == cols.min()) | (cols == cols.max())
    edge_idx = np.flatnonzero(edge)
    interior_idx = np.flatnonzero(~edge)
    keep_interior = max(0, max_points - len(edge_idx))
    if len(interior_idx) > keep_interior:
        interior_idx = interior_idx[np.linspace(0, len(interior_idx) - 1, keep_interior, dtype=int)]
    keep = np.unique(np.concatenate([edge_idx, interior_idx]))
    if len(keep) > max_points:
        keep = keep[np.linspace(0, len(keep) - 1, max_points, dtype=int)]
    return coords[keep], values[keep]


def fill_residuals_rbf(residual_grid: np.ndarray, valid: np.ndarray, max_control_points: int = 900) -> tuple[np.ndarray, int]:
    rows, cols = valid.shape
    yy, xx = np.indices((rows, cols), dtype=float)
    control_rc = np.argwhere(valid)
    control_xy = np.column_stack([control_rc[:, 1], control_rc[:, 0]]).astype(float)
    control_xy, control_values = _sample_rbf_controls(control_xy, residual_grid[valid], max_control_points)

    rbf_dx = Rbf(control_xy[:, 0], control_xy[:, 1], control_values[:, 0], function="thin_plate", smooth=0.05)
    rbf_dy = Rbf(control_xy[:, 0], control_xy[:, 1], control_values[:, 1], function="thin_plate", smooth=0.05)
    filled = np.dstack([rbf_dx(xx, yy), rbf_dy(xx, yy)]).astype(float)
    return filled, len(control_xy)


def _radial_tangential(positions_px: np.ndarray, residual_px: np.ndarray, center_px: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    rel = positions_px - np.asarray(center_px, dtype=float)
    radius = np.linalg.norm(rel, axis=2)
    er = np.zeros_like(rel)
    ok = radius > 1e-12
    er[ok] = rel[ok] / radius[ok, None]
    et = np.dstack([-er[:, :, 1], er[:, :, 0]])
    radial = np.sum(residual_px * er, axis=2)
    tangential = np.sum(residual_px * et, axis=2)
    return radial, tangential


def register_scipy_style(center_grid_px: np.ndarray, image_shape: tuple[int, int], spec: DotPlateSpec = SPEC) -> Calibration:
    rows, cols, _ = center_grid_px.shape
    ref_x, ref_y = regular_axes(spec)
    obs_x = np.median(center_grid_px[:, :, 0], axis=0)
    obs_y = np.median(center_grid_px[:, :, 1], axis=1)
    col_guess = _best_axis_start(obs_x, ref_x, cols)
    row_guess = _best_axis_start(obs_y, ref_y, rows)

    observed = center_grid_px.reshape(-1, 2)
    best: tuple[float, int, int, np.ndarray] | None = None
    for col0 in range(max(0, col_guess - 10), min(len(ref_x) - cols, col_guess + 10) + 1):
        for row0 in range(max(0, row_guess - 10), min(len(ref_y) - rows, row_guess + 10) + 1):
            xx, yy = np.meshgrid(ref_x[col0 : col0 + cols], ref_y[row0 : row0 + rows])
            reference = np.column_stack([xx.ravel(), yy.ravel()])
            pred, _, _ = _affine_fit(reference, observed)
            mean_residual = float(np.linalg.norm(observed - pred, axis=1).mean())
            if best is None or mean_residual < best[0]:
                best = (mean_residual, col0, row0, reference)

    assert best is not None
    _, col0, row0, reference = best

    weights = None
    optimizer_success = False
    optimizer_objective = float("nan")
    homography = np.eye(3)
    for _ in range(4):
        homography, optimizer_success, optimizer_objective = fit_homography_minimize(reference, observed, weights)
        ideal = apply_homography(homography, reference)
        mag = np.linalg.norm(observed - ideal, axis=1)
        med = float(np.median(mag))
        weights = 1.0 / np.maximum(1.0, mag / max(2.5 * med, 1e-6))

    ideal = apply_homography(homography, reference)
    residual = observed - ideal
    mag = np.linalg.norm(residual, axis=1)
    med = float(np.median(mag))
    mad = float(np.median(np.abs(mag - med)))
    threshold = max(2.5, med + 4.0 * 1.4826 * mad)
    inliers = mag <= threshold

    residual_grid = residual.reshape(rows, cols, 2)
    inlier_grid = inliers.reshape(rows, cols)
    filled_residual, rbf_control_count = fill_residuals_rbf(residual_grid, inlier_grid)
    ideal_grid = ideal.reshape(rows, cols, 2)
    radial, tangential = _radial_tangential(ideal_grid, filled_residual, (image_shape[1] / 2.0, image_shape[0] / 2.0))

    return Calibration(
        col0=col0,
        row0=row0,
        homography_ref_to_px=homography,
        reference_grid_mm=reference.reshape(rows, cols, 2),
        ideal_grid_px=ideal_grid,
        observed_grid_px=center_grid_px,
        residual_grid_px=residual_grid,
        inlier_mask=inlier_grid,
        filled_residual_grid_px=filled_residual,
        radial_grid_px=radial,
        tangential_grid_px=tangential,
        optimizer_success=optimizer_success,
        optimizer_objective=optimizer_objective,
        rbf_control_count=rbf_control_count,
    )
