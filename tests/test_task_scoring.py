"""Regression tests for task-specific scoring and projected design reuse."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mstf import model


class TaskScoringTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5813)

    def test_orientations_types_and_chunks(self):
        tasks, n = 7, 313
        for dims, ranks in [((8, 4), (2, 3)), ((8, 4), (7, 1)),
                            ((8, 4), (8, 4)), ((4, 8), (4, 8)),
                            ((39, 41), (39, 41)), ((40, 40), (36, 35))]:
            factors = ([] if ranks == dims else
                       [self.rng.normal(size=(d, r)) for d, r in zip(dims, ranks)])
            g = self.rng.normal(size=(tasks, np.prod(ranks))).T
            m = model.Model(dims, factors, g, [], [])
            views = [self.rng.normal(size=(tasks, n, dims[0]-1)).astype('f')[:, ::-1],
                     self.rng.integers(-2, 2, size=(tasks, n, dims[1]-1))]
            original = [x.copy() for x in [*views, *factors, g]]
            ref = np.stack([m.predict(pair)[:, t] for t, pair in enumerate(zip(*views))])
            for size in (None, 13, n+1):
                got = m.predict_tasks(views, batch_size=size)
                assert_allclose(got, ref, atol=2.e-11, rtol=1.e-11)
            for x, y in zip([*views, *factors, g], original):
                assert_array_equal(x, y)

    def test_bias_and_main_effects(self):
        core = np.zeros((2, 3, 4))
        core[0, 0] = 1, 2, 3, 4
        core[1, 0] = 1
        core[0, 2] = -2
        m = model.Model((2, 3), [], core.reshape(6, 4), [], [])
        a, b = self.rng.integers(-3, 4, size=(2, 4, 9))
        expected = np.arange(1, 5)[:, None] + a - 2*b
        query = [a[:, :, None], np.stack((a, b), axis=2)]
        assert_array_equal(m.predict_tasks(query, batch_size=2), expected)
        with self.assertRaises(ValueError):
            m.predict_tasks([query[0]*np.nan, query[1]])

    def test_reuse_group_design(self):
        groups = [([self.rng.normal(size=(n, d)) for d in (3, 4, 5)],
                   self.rng.normal(size=(n, t))) for n, t in ((7, 4), (19, 2))]
        data, dims = model._groups(groups)
        factors = [self.rng.normal(size=(d, 2)) for d in dims]
        expected = np.hstack([model._ridge(model._outer(model._project(xs, factors)),
                                            y, 2*len(y)*.3) for xs, y in data])
        with patch('mstf.model._outer', wraps=model._outer) as outer:
            got, loss = model._solve_cores(data, factors, .3, with_loss=True)
            self.assertEqual(outer.call_count, len(groups))
        assert_allclose(got, expected, atol=1.e-13)
        assert_allclose(loss, model._loss(data, factors, expected), atol=1.e-13)
