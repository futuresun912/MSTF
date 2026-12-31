"""Shared-row query parity, chunk bounds and input guards."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.benchmarks.query import reference
from mstf.model import Model, _outer, _query_split


class SharedQueries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(14321)

    def test_against_full_contraction(self):
        for dims, ranks, tasks in (((4, 8), (2, 3), 9),
                                   ((6, 4, 9, 5), (3, 4, 7, 3), 2),
                                   ((5, 4, 3, 4, 3), (), 6),
                                   ((4, 4, 4, 4, 4, 4), (), 1)):
            fs = [self.rng.normal(size=(d, r)) for d, r in zip(dims, ranks)]
            # Exercise noncontiguous coefficients and reversed views.
            g = self.rng.normal(size=(tasks, np.prod(ranks or dims))).T
            m = Model(dims, fs, g, [], [])
            x = [self.rng.normal(size=(27, d-1)).astype("f")[::-1] for d in dims]
            x[0] = x[0].astype(int)
            snapshots = [z.copy() for z in [*x, *fs, g]]
            expected = reference(m, x)
            for size in (1, 5, 28, None):
                assert_allclose(m.predict(iter(x), batch_size=size), expected,
                                atol=1.e-10, rtol=1.e-11)
            for z, before in zip([*x, *fs, g], snapshots):
                assert_array_equal(z, before)

    def test_split_and_batch_bounds(self):
        dims = (4,)*6
        self.assertEqual(_query_split(dims, 8), (4, 400))
        self.assertEqual(_query_split((8, 16), 32), (None, 128))
        x = [np.ones((21, 3)) for _ in dims]
        m = Model(dims, [], np.ones((4096, 8)), [], [])
        with patch("mstf.model._outer", wraps=_outer) as outer:
            y = m.predict(x, batch_size=10)
        assert_array_equal(y, np.full((21, 8), 4096.))
        # Only 4-view and 2-view groups are expanded, even in the last batch.
        calls = [call.args[0] for call in outer.call_args_list]
        self.assertEqual([len(group) for group in calls], [4, 2]*3)
        self.assertEqual([len(group[0]) for group in calls], [10, 10, 10, 10, 1, 1])

    def test_invalid_queries(self):
        x = np.zeros((5, 2))
        m = Model((3, 3), [], np.ones((9, 1)), [], [])
        late = x.copy()
        late[-1, 0] = np.inf
        for views in ([x], [x, x, x], [x, x[:, :1]], [x, x[:-1]], [x, late],
                      [x, x.astype(complex)], [x[:0], x[:0]]):
            with self.assertRaises(ValueError):
                m.predict(views, batch_size=2)
        for size in (0, -5, 1.5):
            with self.assertRaises(ValueError):
                m.predict([x, x], batch_size=size)
