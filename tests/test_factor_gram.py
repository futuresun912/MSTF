"""Equivalence and memory guards for task-contracted ALS systems."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from mstf.factor_gram import _FactorGram, plan
from mstf.model import _factor_step, _groups, fit_mstf


class FactorGramTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4807)
        self.groups = [
            ([self.rng.normal(size=(n, d)) for d in (8, 9, 7)],
             self.rng.normal(size=(n, t))) for n, t in ((149, 19), (51, 9))]
        self.data, self.dims = _groups(self.groups)
        self.ranks = (2, 3, 2)
        self.fs = [self.rng.normal(size=(d, r)) for d, r in zip(self.dims, self.ranks)]
        self.g = self.rng.normal(size=(12, 28))

    def test_unequal_groups_with_zero_rows(self):
        self.fs[0][3] = 0
        self.fs[2][0] = 0
        self.assertTrue(all(isinstance(step, _FactorGram) for step in plan(self.data, self.fs)))
        for k in (1, 2):
            kw = dict(ranks=self.ranks, penalties=(.01, .03, .02), init=self.fs,
                      max_iter=4, tol=0., k=k)
            direct = fit_mstf(self.groups, solver='als_direct', **kw)
            with patch('mstf.factor_gram._factor_step', side_effect=AssertionError('direct')):
                packed = fit_mstf(self.groups, **kw)
            assert_allclose(direct.history, packed.history, atol=1.e-11)
            assert_allclose(direct.weights(), packed.weights(), atol=1.e-9)
            for a, b in zip(direct.scales, packed.scales):
                assert_allclose(a, b, atol=1.e-10)
            self.assertTrue(np.all(packed.weights()[3] == 0))
            self.assertTrue(np.all(packed.weights()[:, :, 0] == 0))

    def test_unequal_blocks_within_each_group(self):
        for v, f in enumerate(self.fs):
            scale = np.linspace(0., 1., len(f))
            args = (self.data, self.fs, self.g, v, scale, .03)
            target = _factor_step(*args)
            step = _FactorGram(self.data, v, *f.shape, 12//f.shape[1], False)
            step.blocks = [[(slice(0, 37), None), (slice(37, None), None)]
                           for _ in self.data]
            assert_allclose(step(*args), target, atol=1.e-12)

    def test_singular_fallback(self):
        args = self.data, self.fs, self.g, 0, np.ones(len(self.fs[0])), .01
        step = plan(self.data, self.fs)[0]
        with patch('mstf.factor_gram.cho_factor', side_effect=np.linalg.LinAlgError):
            assert_allclose(step(*args), _factor_step(*args), atol=1.e-12)

    def test_direct_on_small_or_unshared(self):
        tiny, _ = _groups([(xs, y[:, :2]) for xs, y in self.groups])
        self.assertEqual(plan(tiny, self.fs), [_factor_step]*3)
        singleton, _ = _groups([([x[:1] for x in xs], y[:1]) for xs, y in self.groups])
        self.assertEqual(plan(singleton, self.fs), [_factor_step]*3)

    def test_exceeds_explicit_design_limit(self):
        # 3,200 * 40 * 20 * 5 = 12.8M design entries for a 100x100 system.
        xs = [self.rng.normal(size=(3200, 19)) for _ in range(2)]
        groups = [(xs, self.rng.normal(size=(3200, 40)))]
        with self.assertRaisesRegex(MemoryError, "Large ALS design"):
            fit_mstf(groups, solver='als_direct', ranks=(5, 5), max_iter=1)
        model = fit_mstf(groups, ranks=(5, 5), max_iter=1)
        self.assertTrue(np.isfinite(model.history[0]))
        self.assertTrue(np.isfinite(model.predict([x[:5] for x in xs])).all())

    def test_all_zero_targets(self):
        groups = [(xs, np.zeros_like(y)) for xs, y in self.groups]
        fit = fit_mstf(groups, ranks=self.ranks, max_iter=4)
        self.assertFalse(np.any(fit.weights()))
        self.assertEqual(fit.history[-1], 0.)


class FeatureNormTests(unittest.TestCase):
    def test_factorized_and_full(self):
        from mstf.model import fit_vmstf
        from mstf.restricted import RestrictedViews
        rng = np.random.default_rng(743)
        xs = [rng.normal(size=(40, d)) for d in (5, 3, 4)]
        y = rng.normal(size=(40, 4))
        terms = [[5, 0, 0], [0, 0, 0], [5, 1, 3], [1, 2, 3], [5, 2, 0]]
        path = RestrictedViews(xs, y, terms)
        models = [fit_mstf([(xs, y)], ranks=(4, 3, 1), max_iter=3),
                  fit_vmstf([(xs, y)], (.001,)*2, max_iter=3),
                  path.vmstf((.001,)*2, max_iter=3),
                  RestrictedViews(xs[:2], y, np.unique(np.array(terms)[:, :2], axis=0))
                  .mstf((.001,)*3, alpha=.7, max_iter=3)]
        models[0].factors[0][:, -1] = models[0].factors[0][:, 0]
        models[0].factors[1][2] = 0.
        for model in models:
            w = model.weights()
            with patch.object(model, "weights", side_effect=AssertionError("expanded")):
                norms = model.feature_norms()
            self.assertEqual([len(u) for u in norms], list(model.dims))
            for v, u in enumerate(norms):
                expected = np.linalg.norm(np.moveaxis(w, v, 0).reshape(len(u), -1), axis=1)
                assert_allclose(u, expected, atol=1.e-12, rtol=1.e-10)
                self.assertTrue((u[expected == 0] == 0.).all())

    def test_massive_rank_one(self):
        from mstf.model import Model
        fs = [np.arange(100).reshape(-1, 1)/100 for _ in range(10)]
        m = Model((100,)*10, fs, np.array([[3., 4.]]), [], [])
        with self.assertRaises(MemoryError):
            m.weights()
        exact = 5 * np.linalg.norm(fs[0])**9 * fs[0].ravel()
        for v in m.feature_norms():
            assert_allclose(v, exact, rtol=1.e-12)


class SupportControlTests(unittest.TestCase):
    def test_paired_draws(self):
        from experiments.synthetic.feature_support import controls
        (_, ga, qa, ya, ma), (_, gb, qb, yb, mb) = controls(1)
        self.assertEqual(ga[0][1].shape, (192, 18))
        self.assertEqual(ya.shape, (1000, 18))
        self.assertFalse(np.allclose(ya, yb))
        for x, y, a, b in zip(qa, qb, ma, mb):
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(a, b)
            self.assertEqual(a.sum(), 4)
        for x, y in zip(ga[0][0], gb[0][0]):
            np.testing.assert_array_equal(x, y)

    def test_feature_auc_excludes_constant(self):
        from mstf.model import Model
        from experiments.synthetic.feature_support import statistics
        fs = [np.array([[5.], [1.], [0.], [0.]]) for _ in range(2)]
        model = Model((4, 4), fs, np.array([[1.]]), [], [])
        auc, gap = statistics(model, [np.array([True, False, False])]*2)
        self.assertEqual(auc, 1.)
        self.assertLess(gap, 1.e-12)


if __name__ == '__main__':
    unittest.main()
