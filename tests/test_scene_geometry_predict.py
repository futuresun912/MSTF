"""Compare reusable raw-descriptor prediction against the split-based reference."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from scipy.special import expit

from experiments.scene.scene_contrast import calibrate
from mstf.aligned import deleted_kernel_scores
from experiments.scene.scene_geometry import CHOICE, geometry_views, select_residual, slopes
from experiments.scene.scene_geometry_predict import GeometryMap, fit_scene


class ScenePredictorTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8702)
        self.x = rng.normal(size=(134, 634))
        self.y = rng.integers(2, size=(134, 4)).astype(float)
        self.y[:80, 0] = 0.

    def test_reusable_calibration(self):
        x, yt = self.x[:, :4], self.y[:80]
        mapped, a, b, center, scale = calibrate(x[:80], yt, return_fit=True)
        reference = calibrate(x, yt)
        np.testing.assert_array_equal(mapped, reference[:80])
        assert_allclose((expit(a*x[80:]+b)-center)/scale, reference[80:], atol=1e-12)

    def test_reusable_fit_coefficients(self):
        ids = np.arange(0, 134, 3)[::-1]
        raw = self.x[:, :20]
        k = raw @ raw[ids].T
        default = deleted_kernel_scores(k, ids, self.y[ids], .7)
        scores, alpha, bias = deleted_kernel_scores(k, ids, self.y[ids], .7, return_fit=True)
        np.testing.assert_array_equal(scores, default)
        # Direct constrained normal equations with an unpenalized intercept.
        a = np.ones((len(ids)+1, len(ids)+1))
        a[-1, -1] = 0.
        a[:-1, :-1] = k[ids] + .7*np.eye(len(ids))
        rhs = np.vstack((self.y[ids], np.zeros(self.y.shape[1])))
        solution = np.linalg.solve(a, rhs)
        assert_allclose(alpha, solution[:-1], atol=1e-11)
        assert_allclose(bias, solution[-1], atol=1e-11)
        held = np.setdiff1d(np.arange(len(k)), ids)
        assert_allclose(scores[held], k[held] @ alpha + bias, atol=1e-11)

    def test_training_and_queries(self):
        x, y = self.x, self.y[:80]
        before = x.copy()
        m = GeometryMap(x[:80], y)
        expected = geometry_views(x, y)
        self.assertTrue(np.array_equal(x, before))
        for a, b in zip(expected, m.training_views, strict=True):
            assert_allclose(a[:80], b, atol=1e-4)
        with patch("mstf.aligned.cho_factor", side_effect=AssertionError), \
                patch("experiments.scene.scene_geometry_predict.deleted_kernel_scores", side_effect=AssertionError):
            for query in (slice(80, None), slice(83, 86), slice(100, 101)):
                for a, b in zip(expected, m.transform(x[query]), strict=True):
                    # Tiny changes to float32 GEMM at different batch sizes
                    # are amplified by score standardization on 80 rows.
                    assert_allclose(a[query], b, atol=5e-4)
        # Replacing caller-owned training buffers must not change fitted state.
        pred = m.transform(x[80:])
        x[:80] = np.nan
        y[:] = np.nan
        for a, b in zip(pred, m.transform(x[80:]), strict=True):
            assert_allclose(a, b)

    def test_methods_and_batches(self):
        x, yt, yv = self.x, self.y[:80], self.y[80:110]
        z = geometry_views(x, yt)
        beta = slopes(z, yt)
        for method in ("MSTF", "vMSTF", "ridge"):
            model = fit_scene(x[:80], yt, x[80:110], yv, method, seed=13)
            pred, result = select_residual(method, z, beta, yt, yv, 13, CHOICE[-1])
            expected = pred([a[110:] for a in z])
            for key in ("alpha", "reg", "scale"):
                self.assertEqual(model.selection[key], result[key])
            for chunk in (1, 9, 100):
                assert_allclose(model.predict(x[110:], chunk), expected, atol=1e-4)

    def test_invalid(self):
        x, y = self.x, self.y
        with self.assertRaises(ValueError):
            GeometryMap(x[:-1], y)
        with self.assertRaises(ValueError):
            GeometryMap(x, y + 1.)
        with self.assertRaises(ValueError):
            fit_scene(x[:80], y[:80], x[80:], y[80:], "unavailable")
        model = fit_scene(x[:80], y[:80], x[80:], y[80:], "ridge")
        for size in (0, -1, True, 2.5):
            with self.assertRaises(ValueError):
                model.predict(x, size)
        for query in (x[:0], x[:, :-1], np.full_like(x, np.nan)):
            with self.assertRaises(ValueError):
                model.predict(query)
