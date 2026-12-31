"""Task partition equivalence, validation isolation and fixed-view controls."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from experiments.refine import GRIDS
from experiments.scene.scene_partition_study import independent_heads
from experiments.scene.scene_refit import SceneRefit, _refit


class TaskPartitionTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(411)
        self.x = r.normal(size=(125, 634))
        self.y = r.integers(0, 2, (125, 4)).astype(float)
        self.y[:80, 3] = 1.
        self.z = self.x[110:]
        self.groups = [[2, 0], [1], [3]]
        self.panel = self.fitted(self.y)

    def fitted(self, y):
        return SceneRefit(self.x[:80], y[:80], self.x[80:110], y[80:110])

    def test_independent_models_reordered_tasks(self):
        refs = [self.fitted(self.y[:, idx]) for idx in self.groups]
        for m in GRIDS:
            parts = self.panel.fit_partition(self.groups, m, seed=6)
            for group, (idx, ref) in enumerate(zip(self.groups, refs)):
                for fitted, direct in zip(parts, ref.fit_pair(m, seed=6)):
                    row = fitted.selection["groups"][group]
                    self.assertEqual(row['tasks'], tuple(idx))
                    for name in ('scale', 'reg', 'alpha', 'fitted_rows'):
                        self.assertEqual(row[name], direct.selection[name])
                    assert_allclose(fitted.predict(self.z)[:, idx], direct.predict(self.z),
                                    atol=1.e-6)

    def test_partition_and_joint_do_not_repeat_kernels(self):
        panel = self.panel
        with patch("experiments.scene.scene_refit._grams", side_effect=AssertionError):
            pairs = {"joint": panel.fit_pair("ridge"),
                     "grouped": panel.fit_partition(self.groups, "ridge"),
                     "full": panel.fit_partition([range(4)], "ridge")}
        with patch.object(panel.full, "kernels", wraps=panel.full.kernels) as kernel:
            values = panel.predict_pairs(pairs, self.z, batch_size=6)
            self.assertEqual(kernel.call_count, 3)
        for key, pair in pairs.items():
            for model, pred in zip(pair, values[key]):
                assert_allclose(model.predict(self.z), pred, atol=1.e-6)
        assert_allclose(values["joint"], values["full"], atol=1.e-10)

    def test_other_group_labels_cannot_affect_group(self):
        y = self.y.copy()
        y[:110, 1::2] = 1.-y[:110, 1::2]
        a = self.panel.fit_partition(self.groups)
        b = self.fitted(y).fit_partition(self.groups)
        for u, v in zip(a, b):
            assert_allclose(u.predict(self.z)[:, ::2], v.predict(self.z)[:, ::2],
                            atol=1.e-10)

    def test_bad_partition(self):
        for groups in (None, [], [[], range(4)], [[-1, 0, 1, 2]], [[0, 1, 2, 4]],
                       [[0, 0], [2, 3]], [0, 1, 2, 3], [[0, True, 2, 3]],
                       [[0, 1., 2, 3]], [[0, 1, 2]]):
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                self.panel.fit_partition(groups)
        self.y[80:110, 1] = 1.
        with self.assertRaisesRegex(ValueError, 'nonconstant'):
            self.fitted(self.y).fit_partition(self.groups)

    def test_independent_ridge_identical_with_all_features(self):
        # At a common penalty, multi-output ridge is separable in its targets.
        views = self.panel.full.training_views
        labels = self.panel.labels
        grid = GRIDS['ridge'][2]
        independent = independent_heads(views, labels, 'ridge', 77)(grid)
        row = dict(zip(('scale', 'alpha', 'reg'), grid))
        joint, _ = _refit('ridge', views, labels, 77, row)
        z = self.panel.full.transform(self.z)
        assert_allclose(joint(z), independent(z), atol=1.e-12)


if __name__ == '__main__':
    unittest.main()
