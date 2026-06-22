from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from scipy_ct.config import SOURCE_ROOT
from scipy_ct.detect import detect_grid, load_grayscale
from scipy_ct.geometry import Calibration, register_scipy_style
from scipy_ct.lookup import save_corrected_outputs, save_lookup
from scipy_ct.reference import write_reference_outputs
from scipy_ct.visualize import save_distortion_map, save_overlay, save_vector_field


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(np.max(values)),
    }


def write_residual_csv(path: Path, cal: Calibration) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ref = cal.reference_grid_mm.reshape(-1, 2)
    ideal = cal.ideal_grid_px.reshape(-1, 2)
    obs = cal.observed_grid_px.reshape(-1, 2)
    res = cal.residual_grid_px.reshape(-1, 2)
    filled = cal.filled_residual_grid_px.reshape(-1, 2)
    mag = np.sqrt(np.sum(res**2, axis=1))
    inlier = cal.inlier_mask.reshape(-1)
    radial = cal.radial_grid_px.reshape(-1)
    tangential = cal.tangential_grid_px.reshape(-1)

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "x_mm",
                "y_mm",
                "x_ideal_px",
                "y_ideal_px",
                "x_observed_px",
                "y_observed_px",
                "dx_px",
                "dy_px",
                "filled_dx_px",
                "filled_dy_px",
                "radial_px",
                "tangential_px",
                "mag_px",
                "inlier",
            ]
        )
        for row in zip(ref, ideal, obs, res, filled, radial, tangential, mag, inlier):
            r, i, o, d, fd, rr, tt, mm, ok = row
            writer.writerow([r[0], r[1], i[0], i[1], o[0], o[1], d[0], d[1], fd[0], fd[1], rr, tt, mm, int(ok)])


def write_summary(path: Path, detection, cal: Calibration, lookup_path: Path, sdd_mm: float | None) -> None:
    mag = np.sqrt(np.sum(cal.residual_grid_px**2, axis=2))
    filled_mag = np.sqrt(np.sum(cal.filled_residual_grid_px**2, axis=2))
    inlier_mag = mag[cal.inlier_mask]
    all_stats = _stats(mag.ravel())
    inlier_stats = _stats(inlier_mag)
    filled_stats = _stats(filled_mag.ravel())
    h = cal.homography_ref_to_px

    lines = [
        "SciPy Luethi-style CT dot-plate detector correction",
        "",
        "Reference paper model:",
        "w = r_actual - r_reference; residuals are decomposed into radial and tangential components.",
        "For this single available dot-plate scan, topography and in-plane terms cannot be separated by SDD.",
        "The saved lookup table is therefore the single-distance reference-position correction map.",
        "",
        "SciPy implementation points:",
        "scipy.optimize.minimize refines the projective registration.",
        "scipy.interpolate.Rbf fills the sparse inlier residual field.",
        "scipy.interpolate.interpn samples the residual field and remaps image pixels.",
        "",
        f"input SDD: {sdd_mm if sdd_mm is not None else 'not supplied'} mm",
        f"detected columns: {len(detection.x_peaks)}",
        f"detected rows: {len(detection.y_peaks)}",
        f"estimated pitch: {detection.pitch_px:.4f} px",
        f"reference crop start: col={cal.col0}, row={cal.row0}",
        f"inlier nodes: {int(cal.inlier_mask.sum())}",
        f"outlier nodes ignored while fitting/filling: {int((~cal.inlier_mask).sum())}",
        f"minimize success: {cal.optimizer_success}",
        f"minimize objective: {cal.optimizer_objective:.12g}",
        f"RBF control nodes: {cal.rbf_control_count}",
        "",
        "Residual before outlier rejection:",
        f"mean={all_stats['mean']:.6f} px, median={all_stats['median']:.6f} px, p95={all_stats['p95']:.6f} px, max={all_stats['max']:.6f} px",
        "Residual on Luethi control inliers:",
        f"mean={inlier_stats['mean']:.6f} px, median={inlier_stats['median']:.6f} px, p95={inlier_stats['p95']:.6f} px, max={inlier_stats['max']:.6f} px",
        "RBF-filled correction-field magnitude:",
        f"mean={filled_stats['mean']:.6f} px, median={filled_stats['median']:.6f} px, p95={filled_stats['p95']:.6f} px, max={filled_stats['max']:.6f} px",
        "",
        "Homography reference-mm to detector-px:",
        f"{h[0, 0]: .12g} {h[0, 1]: .12g} {h[0, 2]: .12g}",
        f"{h[1, 0]: .12g} {h[1, 1]: .12g} {h[1, 2]: .12g}",
        f"{h[2, 0]: .12g} {h[2, 1]: .12g} {h[2, 2]: .12g}",
        "",
        f"lookup table: {lookup_path}",
        "",
        "Overlay colors:",
        "red = fitted reference positions; cyan = inlier measured dot centers; yellow = rejected coded/edge/outlier features.",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="SciPy CT detector distortion correction")
    parser.add_argument("--tif", default=str(SOURCE_ROOT / "Dotplate_500_1000.tif"))
    parser.add_argument("--out", default=str(ROOT / "results"))
    parser.add_argument("--sdd-mm", type=float, default=None, help="Source-detector distance for metadata/future multi-SDD fitting.")
    parser.add_argument("--skip-correction", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[1/6] Writing ideal reference points")
    write_reference_outputs(out_dir)

    print("[2/6] Loading and detecting dot grid")
    image = load_grayscale(args.tif)
    detection = detect_grid(image)

    print("[3/6] Registering reference model with scipy.optimize.minimize")
    cal = register_scipy_style(detection.center_grid_px, image.shape)
    write_residual_csv(out_dir / "residual_vectors_scipy_px.csv", cal)

    print("[4/6] Building dense reference-position lookup table with scipy.interpolate.interpn")
    lookup_path = out_dir / "scipy_reference_lookup.npz"
    map_x, map_y = save_lookup(lookup_path, cal, image.shape, sdd_mm=args.sdd_mm)

    print("[5/6] Writing diagnostics")
    save_overlay(image, cal, out_dir / "overlay_reference_on_tif_scipy.png", stride=1)
    save_vector_field(image, cal, out_dir / "distortion_vector_field_scipy.png", stride=8)
    save_distortion_map(cal, out_dir / "distortion_magnitude_map_scipy.png", scale=6)
    write_summary(out_dir / "summary_scipy.txt", detection, cal, lookup_path, args.sdd_mm)

    if args.skip_correction:
        print("[6/6] Correction skipped")
    else:
        print("[6/6] Applying lookup table with scipy.interpolate.interpn")
        save_corrected_outputs(image, map_x, map_y, out_dir)

    print(f"Done. Results written to {out_dir}")


if __name__ == "__main__":
    main()
