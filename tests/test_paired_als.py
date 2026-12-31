import unittest

import numpy as np

from mstf.model import _penalty, fit_mstf
from mstf.paired_als import _balance


class PairedALS(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(222)
        self.groups = [([rng.normal(size=(31, d)) for d in (4, 5)],
                        rng.normal(size=(31, 3))) for _ in range(2)]

    def test_same_iterates(self):
        for k in (1, 2):
            for groups in (self.groups, [(xs, y[:, 1]) for xs, y in self.groups]):
                kw = dict(ranks=(2, 3), max_iter=6, k=k, penalties=(.003, .002, .0001),
                          tol=0, seed=7)
                a = fit_mstf(groups, **kw)
                b = fit_mstf(groups, solver="paired", **kw)
                np.testing.assert_allclose(a.history, b.history, rtol=1e-10)
                np.testing.assert_allclose(a.weights(), b.weights(), atol=1e-10)
                for x, y in zip(a.scales, b.scales):
                    np.testing.assert_allclose(x, y, atol=1e-10)

    def test_fixed_product_and_first_order_optimality(self):
        rng = np.random.default_rng(55)
        fs = [rng.normal(size=(5, 2)) * 10, rng.normal(size=(6, 3)) * .02]
        core = rng.normal(size=(2, 3))
        for k in (1, 2):
            a, b, c = .003, .02, .004
            new, g = _balance(fs, core, (a, b, c), k)
            np.testing.assert_allclose(fs[0] @ core @ fs[1].T, new[0] @ g @ new[1].T)
            costs = np.array([_penalty(f, a, b, k) for f in new])
            np.testing.assert_allclose(costs*(2*k/(k+2)), 2*c*np.sum(g*g))
            self.assertLess(costs.sum()+c*np.sum(g*g),
                            sum(_penalty(f, a, b, k) for f in fs)+c*np.sum(core**2))

    def test_balanced_history_and_zeros(self):
        for k in (1, 2):
            m = fit_mstf(self.groups, (.001, .005, .003), k=k, ranks=(2, 3),
                         solver="balanced", max_iter=15, tol=0)
            loss = sum(np.sum((m.predict(xs)[:, 3*i:3*i+3]-y)**2)/(2*len(y))
                       for i, (xs, y) in enumerate(self.groups))
            value = loss + .003*np.sum(m.core**2) + sum(
                _penalty(f, .001, .005, k) for f in m.factors)
            self.assertAlmostEqual(m.history[-1], value, places=11)
            self.assertTrue(np.all(np.diff(m.history) <= 0))
            zero = fit_mstf([(xs, y*0) for xs, y in self.groups], k=k, solver="balanced")
            self.assertEqual(zero.history[-1], 0)

    def test_shape_guard(self):
        xs, y = self.groups[0]
        for bad in (self.groups + [(xs, y[:, 0])], [(xs + [xs[0]], y)],
                    self.groups + [([x[:-1] for x in xs], y[:-1])]):
            with self.assertRaises(ValueError):
                fit_mstf(bad, solver="paired")
