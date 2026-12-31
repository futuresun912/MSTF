"""Check L-BFGS value, derivative order and complete two-view fits."""
from math import prod
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.benchmarks.fit_speed import reference
from mstf import model


class FitSpeedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(604)
        self.groups = [([rng.normal(size=(n, d))[:, ::-1] for d in (5, 8)],
                        rng.normal(size=(t, n)).T) for n, t in ((1, 1), (54, 4), (40, 2))]
        self.penalties = (.007, .015, .002)

    def test_unequal_groups_and_singleton_ranks(self):
        rng = np.random.default_rng(123)
        data, dims = model._groups(self.groups)
        for a, b in ((1, 1), (1, 6), (4, 1), (4, 7), dims):
            shapes = [(6, 1), (6, a), (9, 1), (9, b), (a*b, 7)]
            theta = rng.normal(size=2*sum(map(prod, shapes)))[::2]
            saved = theta.copy()
            args = theta, shapes, data, self.penalties
            value, gradient = model._objective(*args)
            old, expected = reference(*args)
            assert_allclose(value, old, rtol=1.e-14)
            assert_allclose(gradient, expected, atol=1.e-12, rtol=1.e-14)
            assert_array_equal(theta, saved)

    def test_parts_are_views_in_optimizer_order(self):
        shapes = [(3, 1), (3, 2), (5, 1), (5, 4), (8, 2)]
        x = np.arange(sum(map(prod, shapes)), dtype=float)
        parts = model._parts(x, shapes)
        self.assertEqual([a.shape for a in parts], shapes)
        self.assertTrue(all(np.shares_memory(x, a) for a in parts))
        assert_array_equal(np.concatenate([a.ravel() for a in parts]), x)

    def test_checks_product_size_before_allocation(self):
        data, _ = model._groups(self.groups)
        shapes = [(6, 1), (6, 4), (9, 1), (9, 7), (28, 7)]
        theta = np.ones(sum(map(prod, shapes)))
        with patch.object(model, "_capacity", side_effect=MemoryError) as guard:
            with self.assertRaises(MemoryError):
                model._objective(theta, shapes, data, self.penalties)
        guard.assert_called_once_with(28, "Row product")

    def test_complete_fit(self):
        opts = dict(solver="lbfgs", ranks=(4, 3), init="supervised",
                    penalties=self.penalties, seed=91, tol=0., max_iter=24)
        with patch.object(model, "_objective", reference):
            previous = model.fit_mstf(self.groups, **opts)
        current = model.fit_mstf(self.groups, **opts)
        assert_allclose(current.history, previous.history, atol=1.e-10, rtol=1.e-10)
        for views, _ in self.groups:
            assert_allclose(current.predict(views), previous.predict(views), atol=1.e-8, rtol=1.e-9)
