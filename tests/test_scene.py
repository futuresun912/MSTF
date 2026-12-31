"""Checks for descriptor-specific leave-one-out features and AUC selection."""
import unittest
from unittest.mock import patch

import numpy as np

from experiments.scene.scene import by_auc, descriptor_views


class SceneTests(unittest.TestCase):
    def test_descriptor_separation(self):
        rng = np.random.default_rng(401)
        train = np.arange(30)
        x = rng.normal(size=(50, 634))
        yt = rng.integers(0, 2, size=(30, 4)).astype(float)
        v = descriptor_views(x, train, yt)
        x[40:] = rng.normal(size=(10, 634)) * 100
        changed = descriptor_views(x, train, yt)
        for a, b in zip(v, changed):
            np.testing.assert_allclose(a[:40], b[:40], atol=1e-10)
        x[:, :281] = 0.
        shifted = descriptor_views(x, train, yt)
        np.testing.assert_allclose(changed[1], shifted[1], atol=1e-10)
        self.assertGreater(np.linalg.norm(changed[0] - shifted[0]), .1)

    def test_auc_first(self):
        y = np.array([[0.], [0.], [0.], [1.], [1.], [1.]])
        # First model is perfectly ranked but predicts no positives at .5.
        ordered = np.array([[-6.], [-5.], [-4.], [-3.], [-2.], [-1.]])
        weaker = np.array([[-4.], [-3.], [-1.], [-2.], [1.], [2.]])
        candidates = [(lambda views: ordered, 1), (lambda views: weaker, 1)]
        with patch("experiments.scene.scene.GRIDS", {"MSTF": [(.1, .5, .1), (.1, .5, .2)]}), \
             patch("experiments.scene.scene.fit", side_effect=candidates):
            _, row = by_auc("MSTF", [], y, [], y, 42)
        self.assertEqual(row["reg"], .1)
        self.assertEqual(row["val_auc"], 1.)
        self.assertEqual(row["val_acc"], .5)


if __name__ == "__main__":
    unittest.main()
