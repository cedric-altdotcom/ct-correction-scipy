from __future__ import annotations

import unittest

import numpy as np

from scipy_ct.geometry import apply_homography, fit_homography_minimize, fill_residuals_rbf
from scipy_ct.lookup import remap_with_interpn


class ScipyCtTests(unittest.TestCase):
    def test_minimize_recovers_projective_transform(self) -> None:
        yy, xx = np.mgrid[0:6, 0:7]
        src = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
        truth = np.array([[2.1, 0.15, 12.0], [-0.05, 1.9, -4.0], [0.001, -0.0007, 1.0]])
        dst = apply_homography(truth, src)
        fit, success, objective = fit_homography_minimize(src, dst)
        self.assertTrue(success)
        self.assertLess(objective, 1e-16)
        np.testing.assert_allclose(apply_homography(fit, src), dst, atol=1e-7)

    def test_rbf_fills_residual_grid(self) -> None:
        yy, xx = np.mgrid[0:8, 0:9]
        residual = np.dstack([0.1 * xx + 0.2 * yy, -0.05 * xx + 0.03 * yy]).astype(float)
        valid = np.ones((8, 9), dtype=bool)
        valid[2:4, 3:5] = False
        filled, controls = fill_residuals_rbf(residual, valid, max_control_points=72)
        self.assertEqual(controls, int(valid.sum()))
        self.assertEqual(filled.shape, residual.shape)
        self.assertTrue(np.all(np.isfinite(filled)))

    def test_interpn_remap_identity(self) -> None:
        image = np.arange(25, dtype=np.float32).reshape(5, 5)
        yy, xx = np.indices(image.shape, dtype=np.float32)
        remapped = remap_with_interpn(image, xx, yy, chunk_rows=2)
        np.testing.assert_array_equal(remapped, image.astype(np.uint8))


if __name__ == "__main__":
    unittest.main()
