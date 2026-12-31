"""Check nested solves, role separation, raw-query scoring and paired splits."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mstf.aligned import deleted_kernel_scores
from experiments.scene.scene_geometry_predict import fit_scene, _pairs
from experiments.scene.scene_refit import NestedRidge, SceneRefit, _CenteredGaussian, _freeze, _grams
from scipy.linalg import cholesky
from scipy.spatial.distance import cdist
from experiments.scene.scene_refit_study import blocks, separate


class NestedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(637)
        self.x = rng.normal(size=(119, 634))
        self.y = rng.integers(0, 2, size=(119, 5)).astype(float)
        self.y[:, 1] = 1.
        self.args = (self.x[:77], self.y[:77], self.x[77:101], self.y[77:101])

    def test_independent_systems(self):
        x = self.x[:, :8]
        k = x @ x.T
        saved = k.copy()
        with patch('experiments.scene.scene_refit.cholesky', wraps=cholesky) as chol:
            path = NestedRidge(k, .2)
            for n in (2, 36, 77, 101, 119):
                reference = deleted_kernel_scores(k[:n, :n], np.arange(n), self.y[:n],
                                                  .2, return_fit=True)
                for a, b in zip(path.solve(self.y[:n]), reference, strict=True):
                    assert_allclose(a, b, atol=1e-11)
            self.assertEqual(chol.call_count, 1)
        assert_array_equal(k, saved)

    def test_centered_distances(self):
        x = self.x[:, :208].astype(np.float32)
        feature = _CenteredGaussian(x[:77], True)
        raw = np.log1p(50*np.maximum(x - x[:77].min(0), 0.))
        d = cdist(raw, raw[:77], metric='sqeuclidean')
        expected = np.exp(-d/d[:77].mean())
        assert_allclose(feature.gram(), expected[:77], atol=1e-6)
        assert_allclose(feature.gram(x[77:]), expected[77:], atol=1e-6)

    def test_arbitrary_tiles(self):
        fields = _freeze(self.x, 77)
        reference = [k*k for k in _pairs(f.gram() for f in fields)]
        for block in (19, 40, 200):
            for a, b in zip(_grams(fields, 77, block), reference, strict=True):
                assert_allclose(a, b, atol=2e-6)
                assert_array_equal(np.diag(a), np.ones(len(a)))

    def test_no_prefix_leakage(self):
        x, y, xv, yv = self.args
        path = SceneRefit(*self.args)
        flipped = SceneRefit(x, y, xv, 1.-yv)
        shifted = SceneRefit(x, y, 100.*xv+20, yv)
        for trial in [flipped, shifted]:
            for a, b in zip(path.prefix.training_views, trial.prefix.training_views):
                assert_allclose(a, b, atol=1.e-10)
        for a, b in zip(path.selection_views, flipped.selection_views):
            assert_allclose(a, b, atol=1.e-10)
        self.assertGreater(np.max(np.abs(path.full.training_views[0] -
                                         flipped.full.training_views[0])), .01)

    def test_reuse_original_grid_and_batching(self):
        path = SceneRefit(*self.args)
        query = self.x[101:]
        for method in ("MSTF", "vMSTF", "ridge"):
            selected, refit = path.fit_pair(method, seed=2)
            # Match the floating-point translation in both paths. The test
            # above separately checks this against direct squared distances.
            with patch('experiments.scene.scene_geometry_predict._Gaussian', _CenteredGaussian):
                reference = fit_scene(*self.args, method, seed=2)
            for key in ('scale', 'alpha', 'reg'):
                self.assertEqual(selected.selection[key], reference.selection[key])
                self.assertEqual(refit.selection[key], selected.selection[key])
            self.assertEqual(refit.selection['fitted_rows'], 101)
            self.assertEqual(selected.selection['fitted_rows'], 77)
            assert_allclose(selected.predict(query), reference.predict(query), atol=5e-5)
            assert_allclose(refit.predict(query, 4), refit.predict(query), atol=5e-5)

    def test_study_reference(self):
        # The reference and nested builds must use the same power on
        # validation rows as on the training rows in each kernel.
        prefix, final = separate(*self.args)
        pair = SceneRefit(*self.args)
        for v in pair.selection_views + pair.full.training_views:
            assert_array_equal(v[:, 1], 0.)
        assert_allclose(np.hstack(pair.selection_views), prefix, atol=1.e-5)
        assert_allclose(np.hstack(pair.full.training_views), final, atol=1.e-5)

    def test_shared_query(self):
        path = SceneRefit(*self.args)
        fits = {m: path.fit_pair(m) for m in ("ridge", "MSTF", "vMSTF")}
        query = self.x[101:]
        with patch.object(path.full, 'kernels', wraps=path.full.kernels) as kernels:
            scores = path.predict_pairs(fits, query, batch_size=7)
            self.assertEqual(kernels.call_count, 3)
        for m, pair in fits.items():
            for pred, values in zip(pair, scores[m], strict=True):
                assert_allclose(pred.predict(query), values, atol=1.e-5)
        with self.assertRaises(ValueError):
            SceneRefit(*self.args).predict_pairs(fits, query)
        with self.assertRaises(ValueError):
            path.predict_pairs(fits, query, batch_size=False)

    def test_input_mutation(self):
        path = SceneRefit(*self.args)
        query = self.x[101:]
        before = path.fit_pair("ridge")[1].predict(query)
        self.x[:101] = -100.
        self.y[:101] = 0.
        after = path.fit_pair("ridge")[1].predict(query)
        assert_allclose(before, after)

    def test_bad_inputs(self):
        x, y, xv, yv = self.args
        for args in ((x, y, xv, yv+1), (x, y, xv, yv[:-1]), (x, y, xv[:0], yv[:0]),
                     (x[:, :-1], y, xv[:, :-1], yv), (x*1j, y, xv, yv)):
            with self.assertRaises(ValueError):
                SceneRefit(*args)
        with self.assertRaises(ValueError):
            SceneRefit(*self.args).fit_pair('other')
        with self.assertRaises(ValueError):
            NestedRidge(np.eye(5)).solve(self.y)
        for invalid in (self.y[:5]*1j, self.y[:5, :0]):
            with self.assertRaises(ValueError):
                NestedRidge(np.eye(5)).solve(invalid)
        with self.assertRaises(ValueError):
            NestedRidge(np.eye(5), -1)

    def test_disjoint_blocks(self):
        parts = list(blocks())
        self.assertEqual(len(parts), 8)
        ids = np.concatenate([b for row in parts for b in row])
        self.assertEqual(len(np.unique(ids)), 16000)
        self.assertTrue(np.all((0 <= ids) & (ids < 16404)))
        for row in parts:
            self.assertEqual(list(map(len, row)), [1200, 400, 400])


if __name__ == "__main__":
    unittest.main()
