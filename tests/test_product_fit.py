"""Compare shared gates and group-specific solves against the row solver."""
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.benchmarks.product_fit import reference, sample
from mstf.aligned import _RidgePath
from mstf.model import _ProductRows, _groups, _product_paths, fit_vmstf


class ProductFitTests(unittest.TestCase):
    def setUp(self):
        self.groups, self.query = sample(103, (3, 3, 2), ((150, 2), (23, 1), (180, 3)))

    def test_mixed_groups_and_starting_gates(self):
        gates = np.linspace(.05, 2., 48)
        for k in (1, 2):
            for start in (None, gates.copy()):
                opts = dict(penalties=(.02, .01), k=k, max_iter=30, tol=1.e-8, init_scale=start)
                previous = reference(self.groups, **opts)
                new = fit_vmstf(iter(self.groups), **opts)
                assert_allclose(new.history, previous.history, atol=1.e-11, rtol=1.e-11)
                assert_allclose(new.core, previous.core, atol=1.e-10, rtol=1.e-9)
                assert_allclose(new.scales[0], previous.scales[0], atol=1.e-10)
                assert_allclose(new.predict(self.query), previous.predict(self.query), atol=1.e-10)
                if start is not None:
                    assert_array_equal(start, gates)

    def test_budget_and_one_step(self):
        data, _ = _groups(self.groups)
        self.assertEqual([type(p) for p in _product_paths(data, 2)],
                         [_RidgePath, _ProductRows, _RidgePath])
        self.assertEqual([type(p) for p in _product_paths(data, 2, budget=48*50)],
                         [_RidgePath, _ProductRows, _ProductRows])
        self.assertTrue(all(isinstance(p, _ProductRows) for p in _product_paths(data, 1)))

    def test_zero_targets(self):
        groups = [(xs, np.zeros_like(y)) for xs, y in self.groups]
        m = fit_vmstf(groups, max_iter=10)
        assert_array_equal(m.core, 0.)
        assert_array_equal(m.scales[0], 0.)
        self.assertEqual(m.history, [0., 0., 0.])

    def test_fallback_to_rows(self):
        options = dict(penalties=(.01, .01), max_iter=8)
        with patch('mstf.aligned.cho_factor', side_effect=np.linalg.LinAlgError):
            model = fit_vmstf(self.groups, **options)
        assert_allclose(model.core, reference(self.groups, **options).core, atol=1.e-11)
        data, _ = _groups(self.groups[:1])
        data[0][0][0][:, 1] = 1.e155
        self.assertIsInstance(_product_paths(data, 2)[0], _ProductRows)
