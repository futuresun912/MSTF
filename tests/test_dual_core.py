import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from mstf import dual_core
from mstf.model import fit_mstf


class DualTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(624)
        self.groups = [(self.views(n), self.rng.normal(size=(n, t)))
                       for n, t in ((13, 2), (17, 1))]
        self.query = self.views(23)

    def views(self, n):
        return [self.rng.normal(size=(n, d)) for d in (4, 3, 6, 5)]

    def test_ragged_equivalence(self):
        for k in (1, 2):
            for method in ("random", "supervised"):
                args = dict(penalties=(.003, .006, .002), ranks=(2, 1, 3, 2),
                            k=k, init=method, max_iter=5, tol=0)
                a = fit_mstf(self.groups, **args)
                b = fit_mstf(self.groups, solver="dual", **args)
                assert_allclose(a.history, b.history, rtol=1.e-7, atol=1.e-10)
                assert_allclose(a.predict(self.query), b.predict(self.query, batch_size=6),
                                rtol=1.e-7, atol=1.e-8)
                assert_allclose(a.core, b.materialize().core, rtol=1.e-7, atol=1.e-9)
                w = a.weights()
                assert_allclose(w, b.weights(), atol=1.e-8)
                for j, norm in enumerate(b.feature_norms()):
                    expected = np.moveaxis(w, j, 0).reshape(len(norm), -1)
                    assert_allclose(norm, np.linalg.norm(expected, axis=1), atol=1.e-8)
                self.assertTrue(np.all(np.diff(b.history) <= 0))

    def test_uncached_and_zero_cross_entries(self):
        init = [np.eye(x.shape[1]+1, 2) for x in self.groups[0][0]]
        init[2][0] = 0
        self.groups[0][0][2][0] = 0
        args = dict(ranks=(2,)*4, init=init, solver="dual", max_iter=4)
        cached = fit_mstf(self.groups, **args)
        real = dual_core._sweep

        def nocache(*args):
            return real(*args[:-1], False)

        with patch.object(dual_core, "_sweep", nocache):
            other = fit_mstf(self.groups, **args)
        assert_allclose(other.history, cached.history, rtol=1.e-9)
        assert_allclose(other.predict(self.query), cached.predict(self.query), atol=1.e-9)
        for xs, y in self.groups:
            for x in xs:
                x.fill(0.)
            y.fill(0.)
        assert_allclose(other.predict(self.query), cached.predict(self.query), atol=1.e-9)
        zero = fit_mstf(self.groups, **args)
        assert_allclose(zero.predict(self.query), 0.)
        self.assertEqual(zero.history[-1], 0.)

    def test_large_product_and_limits(self):
        xs = [self.rng.normal(size=(8, 5)) for _ in range(11)]
        y = self.rng.normal(size=8)
        args = dict(ranks=(5,)*11, max_iter=2, init="supervised")
        with self.assertRaises(MemoryError):
            fit_mstf([(xs, y)], **args)
        with patch.object(dual_core, "_outer", side_effect=AssertionError("dense product")):
            m = fit_mstf([(xs, y)], solver="dual", **args)
            self.assertTrue(np.isfinite(m.predict(xs)).all())
            self.assertTrue(all(np.isfinite(x).all() for x in m.feature_norms()))
        with self.assertRaises(MemoryError):
            m.materialize()
        with self.assertRaises(MemoryError):
            m.weights()
        with self.assertRaises(ValueError):
            m.predict(xs, batch_size=0)
        with self.assertRaises(ValueError):
            m.predict(xs[:-1])
        with self.assertRaises(MemoryError):
            fit_mstf([([np.ones((2001, 1))]*2, np.ones(2001))], solver="dual")

    def test_primal_side_and_two_views(self):
        data = [(self.views(40)[:2], self.rng.normal(size=(40, 4)))]
        args = dict(penalties=(.01, .01, .02), max_iter=7, tol=0, ranks=(2, 2))
        m = fit_mstf(data, solver="dual", **args)
        a = fit_mstf(data, **args)
        assert_allclose(m.history, a.history, atol=1.e-10)
        assert_allclose(m.predict(self.query[:2]), a.predict(self.query[:2]), atol=1.e-10)
