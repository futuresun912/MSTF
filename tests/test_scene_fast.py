"""Check ties, training-only transforms and symmetric median selection."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from experiments.scene.scene_fast import gaussian, ranked_cdf, symmetric_median
from experiments.scene.scene_fusion import midcdf, radial, scene_views


class FastSceneTests(unittest.TestCase):
    def test_median_and_kernel(self):
        rng = np.random.default_rng(131)
        for n in (1, 2, 3, 4, 9, 16, 43, 128):
            x = rng.integers(-3, 4, (n+4, 3)).astype(float)
            d = cdist(x[:n], x[:n], "sqeuclidean")
            self.assertEqual(symmetric_median(d), np.median(d))
            assert_allclose(gaussian(x, n), radial(x, np.arange(n), "raw", 1.))
        assert_array_equal(gaussian(np.zeros((8, 3)), 5), np.ones((8, 5)))

    def test_rank_ties_boundaries_and_chunks(self):
        x = np.random.default_rng(60).integers(-2, 3, (50, 73))
        x[:, 31:34] = 0
        for n in (3, 17, 50):
            assert_array_equal(ranked_cdf(x, n), midcdf(x, np.arange(n)))
        with self.assertRaises(ValueError):
            ranked_cdf(x, 0)

    def test_noncontiguous_train_and_unseen_rows(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(65, 634))
        x[:, ::13] = 0
        tr = rng.permutation(len(x))[:44]
        y = rng.normal(size=(len(tr), 6))
        ref = scene_views(x, tr, y)
        fast = scene_views(x, tr, y, fast=True)
        j = np.setdiff1d(np.arange(len(x)), tr)[0]
        x[j] *= -12
        change = scene_views(x, tr, y, fast=True)
        keep = np.arange(len(x)) != j
        for a, b, c in zip(ref, fast, change):
            assert_allclose(a, b, atol=1.e-11)
            assert_allclose(c[keep], b[keep], atol=1.e-11)
        with self.assertRaises(ValueError):
            scene_views(x, tr*0, y, fast=True)
        with self.assertRaises(ValueError):
            scene_views(x, tr, y, (0,)*5, fast=True)


if __name__ == "__main__":
    unittest.main()
