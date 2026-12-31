"""Numerical tests for the aligned two-view path."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from mstf.aligned import AlignedViews, deleted_kernel_scores
from mstf.model import _groups, _objective, fit_mstf, fit_vmstf
from experiments.refine import kernel_scores


class AlignedTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(714)
        self.x = [self.rng.normal(size=(130, d)) for d in [6, 4]]
        self.y = self.rng.normal(size=(130, 3))

    def test_value_and_gradient(self):
        data, _ = _groups([(self.x, self.y)])
        cached = AlignedViews(self.x, self.y)
        shapes = [(7, 1), (7, 3), (5, 1), (5, 2), (6, 3)]
        theta = self.rng.normal(size=sum(np.prod(s) for s in shapes))
        options = (.01, .1, .03)
        u, gu = _objective(theta, shapes, data, options)
        v, gv = _objective(theta, shapes, [], options, cached)
        assert_allclose(v, u, atol=1e-11)
        assert_allclose(gv, gu, atol=1e-11)

    def test_both_fit_paths(self):
        cached = AlignedViews(self.x, self.y)
        groups = [(self.x, self.y)]
        for alpha in (.2, .5, .8):
            args = dict(penalties=(.02,)*3, alpha=alpha, max_iter=8, tol=0.)
            ref = fit_mstf(groups, **args, solver='lbfgs', init='supervised')
            result = cached.mstf(**args)
            assert_allclose(ref.history, result.history, atol=1e-10)
            assert_allclose(ref.predict(self.x), result.predict(self.x), atol=1e-8)
        for k in (1, 2):
            args = dict(penalties=(.01, .03), k=k, max_iter=20, tol=0.)
            ref = fit_vmstf(groups, **args)
            result = cached.vmstf(**args)
            assert_allclose(ref.history, result.history, atol=1e-10)
            assert_allclose(ref.predict(self.x), result.predict(self.x), atol=1e-9)

    def test_snapshot_and_zero_residual(self):
        c = AlignedViews(self.x, self.y)
        y = c.x @ c.rhs
        precise = AlignedViews(self.x, y)
        value, gradient = precise._loss(c.rhs)
        assert_allclose(value, 0., atol=1e-18)
        assert_allclose(gradient, 0., atol=1e-13)
        a = c.mstf((.01,)*3, max_iter=3)
        self.x[0][:] = 0
        self.y[:] = 0
        assert_allclose(c.mstf((.01,)*3, max_iter=3).weights(), a.weights())

    def test_triangular_deletion(self):
        x = self.x[0]
        ids = self.rng.permutation(len(x))[:60]
        k = x @ x[ids].T
        before = k.copy()
        pred = deleted_kernel_scores(k, ids, self.y[ids], 1.)
        assert_allclose(pred, kernel_scores(k, ids, self.y[ids], 1.), atol=1.e-10)
        assert_allclose(k, before)
        changed = self.y[ids]
        changed[6] += 10
        assert_allclose(pred[ids[6]], deleted_kernel_scores(k, ids, changed, 1.)[ids[6]],
                        atol=1.e-10)

    def test_guards(self):
        with self.assertRaises(MemoryError):
            AlignedViews([np.zeros((130, 50))]*2, self.y)
        with self.assertRaises(ValueError):
            AlignedViews(self.x+[self.x[0]], self.y)
        with self.assertRaises(ValueError):
            AlignedViews(self.x, self.y).mstf((.1,)*3, alpha=0)
