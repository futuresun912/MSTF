import unittest

import numpy as np
from numpy.testing import assert_allclose

from mstf.model import _outer, _views, fit_vmstf
from mstf.restricted import RestrictedViews, label_terms


class RestrictedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(254)
        self.xs = [rng.normal(size=(50, 3)) for _ in range(3)]
        self.y = rng.normal(size=(50, 2))

    def test_overflow(self):
        from mstf.aligned import AlignedViews
        large = [np.full((50, 1), 1.e100)] * 2
        with self.assertRaisesRegex(ValueError, "statistics"):
            AlignedViews(large, self.y)
        with self.assertRaisesRegex(ValueError, "statistics"):
            RestrictedViews(large, self.y, [[1, 1]])
        huge = [np.full((50, 1), 1.e200)] * 2
        with self.assertRaisesRegex(ValueError, "products"):
            RestrictedViews(huge, self.y, [[1, 1]])
        fit = RestrictedViews(self.xs, self.y, [[1, 1, 1]])
        with self.assertRaisesRegex(ValueError, "ridge system"):
            fit.vmstf((.1, 1.e308))

    def test_full_grid(self):
        for views in (2, 3):
            xs = self.xs[:views]
            grid = np.array(list(np.ndindex(*(4,)*views)))
            path = RestrictedViews(xs, self.y, grid[::-1])
            for k in (1, 2):
                options = dict(penalties=(.01, .005), max_iter=5, k=k, tol=0)
                model = path.vmstf(**options)
                base = fit_vmstf([(xs, self.y)], **options)
                assert_allclose(model.history, base.history, atol=1.e-10)
                assert_allclose(model.weights(), base.weights(), atol=1.e-10)
                assert_allclose(model.predict(xs, batch_size=3), base.predict(xs), atol=1.e-10)

    def test_refit_and_forbidden_entries(self):
        xs = self.xs[:2]
        for kind, width in (("diagonal", 10), ("additive", 7)):
            terms = label_terms(3, kind)
            path = RestrictedViews(xs, self.y, terms)
            terms[:] = 0
            m = path.vmstf((.01, .02))
            w = m.weights()
            self.assertEqual(len(m.core), width)
            assert_allclose(m.predict(xs), _outer(_views(xs)) @ w.reshape(-1, 2))
            cross = w[1:, 1:]
            self.assertTrue(np.all(cross[~np.eye(3, dtype=bool)] == 0))
            if kind == "additive":
                self.assertTrue(np.all(cross == 0))
            self.assertTrue(np.all(np.diff(m.history) <= 0))

    def test_big_grid_small_design(self):
        xs = [self.xs[0]] * 15
        terms = np.eye(15, dtype=int)
        m = RestrictedViews(xs, self.y, terms).vmstf((.1, .1))
        self.assertEqual(m.predict(xs).shape, (50, 2))
        with self.assertRaises(MemoryError):
            m.weights()
        with self.assertRaises(ValueError):
            m.predict(xs, batch_size=-1)

    def test_bounds(self):
        for bad in ([], [[1]], [[-1, 1]], [[0, 4]], [[1., 1.]], [[1, 1], [1, 1]]):
            with self.assertRaises(ValueError):
                RestrictedViews(self.xs[:2], self.y, bad)
        with self.assertRaises(ValueError):
            label_terms(4, "unknown")
