"""Streaming prediction on sparse and paired label terms."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mstf import restricted
from mstf.model import _views
from mstf.restricted import RestrictedModel, _select, label_terms


class RestrictedQueryTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(18231)

    def check(self, views, terms):
        dims = tuple(x.shape[1]+1 for x in views)
        core = self.rng.normal(size=(7, len(terms))).T
        m = RestrictedModel(dims, terms, core, [], [])
        old = [a.copy() for a in [*views, terms, core]]
        ref = _select(_views(views), terms) @ core
        for size in (None, np.int32(37), 1):
            assert_allclose(m.predict(iter(views), batch_size=size), ref, atol=1.e-12, rtol=1.e-12)
        for a, b in zip([*views, terms, core], old, strict=True):
            assert_array_equal(a, b)

    def test_fast_masks_and_noncanonical_order(self):
        xs = [self.rng.standard_normal((263, 16), dtype=np.float32)[::-1, ::2] for _ in range(2)]
        for kind in ("additive", "diagonal"):
            terms = label_terms(8, kind)
            self.check(xs, terms)
            self.check(xs, terms[::-1])
        # Multiplication must promote integer and float32 inputs first.
        self.check([np.full((5, 8), 120, np.int8)]*2, label_terms(8, "diagonal"))
        self.check([np.full((5, 8), 1.e25, np.float32)]*2, label_terms(8, "diagonal"))

    def test_mixed_products_and_inactive_view(self):
        xs = [self.rng.normal(size=(71, 3)) for _ in range(4)]
        xs[1] = xs[1] > 0
        terms = np.array([[0, 0, 0, 0], [0, 0, 1, 3], [0, 3, 1, 1], [0, 3, 0, 0]])
        self.check(xs, terms)
        self.check(xs[::-1], terms[:, ::-1])
        self.check(xs, np.array([[1, 3, 1, 1], [1, 3, 1, 3]]))

    def test_batch_bounds_and_inactive_validation(self):
        xs = [np.ones((502, 9), np.float32)]*2
        terms = np.array([[1, 0], [0, 3]])
        model = RestrictedModel((10, 10), terms, np.ones((2, 3)), [], [])
        lengths = []
        def checked(block, *args):
            lengths.append(len(block[0]))
            return products(block, *args)
        products = restricted._query_products
        with patch.object(restricted, "_query_products", side_effect=checked):
            assert_array_equal(model.predict(xs, batch_size=100), np.full((502, 3), 2.))
        self.assertEqual(lengths, [100]*5+[2])
        xs[1][-1, -1] = np.nan
        empty = RestrictedModel((10, 10), terms[:0], np.empty((0, 3)), [], [])
        for m in (model, empty):
            with self.assertRaises(ValueError):
                m.predict(xs, batch_size=100)

    def test_bad_queries_and_overflow(self):
        terms = label_terms(2, "diagonal")
        model = RestrictedModel((3, 3), terms, np.ones((len(terms), 1)), [], [])
        x = np.ones((4, 2))
        for views in ([x, x.astype(complex)], [x, x[:, :1]], [x, x[:-1]],
                      [x, x, x], [x[:0], x[:0]], [x*1.e200]*2):
            with self.assertRaises(ValueError):
                model.predict(views, batch_size=2)
        for size in (0, -1, 2.5):
            with self.assertRaises(ValueError):
                model.predict([x, x], batch_size=size)
