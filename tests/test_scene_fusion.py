"""Tests for the training-only descriptor map on small synthetic inputs."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.scene.scene_fusion import midcdf, scene_views, shifted_root


class SceneFusionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(36)
        self.x = rng.normal(size=(23, 634))
        self.tr = rng.permutation(len(self.x))[:16]
        self.y = rng.integers(0, 2, size=(len(self.tr), 4)).astype(float)

    def test_ties_and_minimum(self):
        z = np.array([[3., 5.], [3., 5.], [0., 5.], [7., 5.], [-2., 4.], [1., 8.]])
        tr = np.arange(4)
        assert_allclose(midcdf(z, tr)[:, 0], [.5, .5, .125, .875, 0., .25])
        assert_allclose(midcdf(z, tr)[:, 1], [.5, .5, .5, .5, 0., 1.])
        mapped = shifted_root(z, tr)
        assert_allclose(mapped[4], 0.)
        assert_allclose(mapped[5], [.5, np.sqrt(.75)])
        assert_allclose((mapped**2).sum(1), [1., 1., 0., 1., 0., 1.])

    def test_holdout_isolation(self):
        x = self.x.copy()
        idx = np.setdiff1d(np.arange(len(x)), self.tr)
        original = scene_views(x, self.tr, self.y)
        x[idx[0]] *= 15
        changed = scene_views(x, self.tr, self.y)
        keep = np.arange(len(x)) != idx[0]
        for a, b in zip(original, changed):
            assert_allclose(a[keep], b[keep], atol=1.e-12)
            assert_allclose(a[self.tr].mean(0), 0., atol=1.e-12)
            assert_allclose(a[self.tr].std(0), 1.)

    def test_independent_views_and_color_symmetry(self):
        x = self.x.copy()
        a, b = scene_views(x, self.tr, self.y)
        x[:, :281] *= -1.
        x[:, 409:] = x[:, 409:].reshape(-1, 5, 5, 9)[:, ::-1].reshape(len(x), -1)
        a1, b1 = scene_views(x, self.tr, self.y)
        self.assertFalse(np.allclose(a, a1))
        assert_allclose(b, b1, atol=1.e-11)
        with self.assertRaises(ValueError):
            scene_views(x[:, :-1], self.tr, self.y)


if __name__ == "__main__":
    unittest.main()
