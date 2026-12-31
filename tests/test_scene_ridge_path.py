"""Numerics, isolation and API checks for SceneRidgePath."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.linalg import eigh

from experiments import RESULTS
from experiments.scene.scene_refit import SceneRefit
from experiments.scene.scene_ridge_path import _grid, _path, _Spectrum, SceneRidgePath
from experiments.scene.scene_ridge_study import _reference, summary


class RidgeTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(6371)
        self.x = rng.standard_normal((97, 634))
        self.y = rng.integers(0, 2, (97, 6)).astype(float)
        self.y[:54, 0] = 1.
        self.y[:, 1] = 0.
        self.args = self.x[:54], self.y[:54], self.x[54:78], self.y[54:78]
        self.grid = np.array([.85, .08, 2., .3])

    def test_analytic_deletion_vs_leave_one_out_refits(self):
        x = self.x[:12, :7]
        gram = x @ x.T
        y = self.y[:12]
        choice = _Spectrum(gram, y).choose(self.grid)
        for i, reg in enumerate(self.grid):
            explicit = []
            for j in range(len(x)):
                keep = np.arange(len(x)) != j
                # Unpenalized intercept from centered linear kernel ridge.
                train, target = x[keep], y[keep]
                a = train - train.mean(0)
                w = np.linalg.solve(a.T@a + reg*np.eye(a.shape[1]), a.T@(target-target.mean(0)))
                explicit.append((x[j]-train.mean(0)) @ w + target.mean(0))
            assert_allclose(choice.loss[i], np.mean((y-explicit)**2, axis=0), atol=2.e-12)
        assert_array_equal(choice.penalties[:2], np.repeat(self.grid[0], 2))

    def test_path_matches_shared_cholesky(self):
        z = self.x[:, :7]
        gram = z@z.T
        saved = gram.copy()
        a = _path(gram, self.y[:54], self.y, self.grid)
        b = _reference(gram, self.y[:54], self.y, self.grid)
        assert_allclose(a[0].loss, b[0].loss, atol=2.e-11)
        assert_array_equal(a[0].penalties, b[0].penalties)
        for group, ref in zip(a[1:], b[1:], strict=True):
            for array, exact in zip(group, ref, strict=True):
                assert_allclose(array, exact, atol=2.e-11)
        assert_array_equal(gram, saved)

    def test_frozen_choice_and_prefix(self):
        x, y, xv, yv = self.args
        path = SceneRidgePath(*self.args, penalties=self.grid)
        alt = SceneRidgePath(x, y, xv+100., 1.-yv, penalties=self.grid)
        for i in range(2):
            assert_array_equal(path.choices[i].penalties, alt.choices[i].penalties)
            assert_allclose(path.choices[i].loss, alt.choices[i].loss, atol=1.e-12)
            assert_allclose(path.prefix.training_views[i], alt.prefix.training_views[i],
                            atol=1.e-11)
            # Constant training column varies in the combined population.
            assert_array_equal(path.prefix.training_views[i][:, :2], np.zeros((54, 2)))
            self.assertGreater(np.linalg.norm(path.full.training_views[i][:, 0]), 1.)
            assert_array_equal(path.full.training_views[i][:, 1], np.zeros(78))

    def test_single_penalty_equivalence(self):
        ref = SceneRefit(*self.args)
        with patch("experiments.scene.scene_ridge_path.eigh", wraps=eigh) as solver:
            path = SceneRidgePath(*self.args, penalties=[.85])
            self.assertEqual(solver.call_count, 4)
        for a, b in zip(ref.selection_views + ref.full.training_views,
                        path.selection_views + path.full.training_views, strict=True):
            assert_allclose(a, b, atol=2.e-10)
        for a, b in zip(ref.fit_pair('ridge'), path.fit_pair('ridge'), strict=True):
            assert_allclose(a.predict(self.x[78:]), b.predict(self.x[78:]), atol=1.e-10)

    def test_independent_label_paths(self):
        x, y, xv, yv = self.args
        panel = SceneRidgePath(*self.args)
        cols = [4, 2, 3]
        group = SceneRidgePath(x, y[:, cols], xv, yv[:, cols])
        for a, b in zip(panel.choices, group.choices, strict=True):
            assert_array_equal(a.penalties[cols], b.penalties)
        fits = panel.fit_partition([cols, [0, 1, 5]], 'ridge')
        for a, b in zip(fits, group.fit_pair('ridge'), strict=True):
            assert_allclose(a.predict(self.x[78:])[:, cols], b.predict(self.x[78:]), atol=1.e-11)

    def test_archive(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from pathlib import Path

        with redirect_stdout(StringIO()) as stream:
            summary(RESULTS)
        self.assertIn("Changed choices and decisions 0 0", stream.getvalue())

    def test_bad_penalties_or_spectrum(self):
        for values in ([], [.5, .5], [-1], [0.], [[.1]], [np.nan], [1j], ['a'], True):
            with self.assertRaises(ValueError):
                _grid(values)
        with self.assertRaises(np.linalg.LinAlgError):
            _Spectrum(-3.*np.eye(2), self.y[:2]).choose(self.grid)
