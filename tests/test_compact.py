"""Exact-zero compression checks for learned product coefficients."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mstf.model import Model, fit_mstf, fit_vmstf


class CompactTests(unittest.TestCase):
    def setUp(self):
        r = np.random.default_rng(18)
        self.views = [r.normal(size=(40, i)) for i in (2, 3, 4)]
        self.y = r.normal(size=(40, 3))

    def test_multi_view_snapshot_and_row_order(self):
        weights = np.zeros((60, 3))
        weights[[0, 17, 59], [1, 2, 0]] = [1., -2., np.nextafter(0., 1.)]
        model = Model((3, 4, 5), [], weights, [7.], [np.zeros(60)])
        compact = model.compact()
        assert_array_equal(compact.terms, [[0, 0, 0], [0, 3, 2], [2, 3, 4]])
        assert_array_equal(compact.weights(), model.weights())
        for a, b in zip(compact.feature_norms(), model.feature_norms(), strict=True):
            assert_allclose(a, b)
        expected = model.predict(self.views)
        weights[:] = 0.
        model.scales[0][:] = 1.
        model.history.clear()
        assert_allclose(compact.predict(self.views, batch_size=7), expected)
        self.assertEqual(compact.history, [7.])
        assert_array_equal(compact.scales[0], np.zeros(3))

    def test_empty_support_and_dimension_checks(self):
        model = fit_vmstf([(self.views, self.y*0.)], (.01, .02), max_iter=3)
        compact = model.compact()
        self.assertEqual(compact.terms.shape, (0, 3))
        assert_array_equal(compact.weights(), model.weights())
        assert_array_equal(compact.predict(self.views), np.zeros_like(self.y))
        for a in compact.feature_norms():
            assert_array_equal(a, np.zeros_like(a))
        with self.assertRaises(ValueError):
            compact.predict(self.views[:2])
        with self.assertRaises(ValueError):
            compact.predict(self.views, batch_size=0)

    def test_fit_unequal_groups(self):
        groups = [(self.views, self.y[:, 0]), ([a[5:] for a in self.views], self.y[5:, 1:])]
        model = fit_vmstf(groups, (.01, .02), max_iter=9)
        compact = model.compact()
        assert_array_equal(compact.weights(), model.weights())
        assert_allclose(compact.predict(self.views), model.predict(self.views), atol=1.e-13)

    def test_reject_latent_core(self):
        model = fit_mstf([(self.views, self.y)], max_iter=1)
        with self.assertRaises(ValueError):
            model.compact()
