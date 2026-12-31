"""Independent checks of the response-only pilot and Eq. (9) handoff."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from mstf.model import _groups, fit_vmstf
from experiments.synthetic.sparse_start import _evidence, fit_sparse_start, pilot_scales


class PilotTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(772)
        self.groups = [([rng.normal(size=(n, 3)), rng.normal(size=(n, 2))],
                        rng.normal(size=(n, t))) for n, t in [(20, 2), (13, 1)]]

    def test_evidence_against_explicit_design(self):
        data, shape = _groups(self.groups)
        a = np.array([.5, 2., 1., .7])
        b = np.array([1., .2, .1])
        noise = .01
        response = np.zeros(shape)
        leverage = np.zeros(shape)
        for (x, z), y in data:
            design = np.array([np.kron(u, v) for u, v in zip(x, z)])
            kernel = (design * np.outer(a, b).ravel()) @ design.T
            inverse = np.linalg.inv(kernel+np.eye(len(y))*(noise*np.trace(kernel)/len(y)))
            coeff = design.T @ inverse
            response += np.sum((coeff @ y)**2, axis=1).reshape(shape)
            leverage += np.diag(coeff @ design).reshape(shape) * y.shape[1]
        u, v = _evidence(data, a, b, noise)
        for actual, reference in [(u[0], response @ b), (u[1], leverage @ b),
                                  (v[0], response.T @ a), (v[1], leverage.T @ a)]:
            assert_allclose(actual, reference, rtol=1.e-8, atol=1.e-9)

    def test_order_and_scale(self):
        scales = pilot_scales(self.groups, steps=4)
        flipped = [(xs[::-1], -7*y) for xs, y in self.groups[::-1]]
        assert_allclose(scales.reshape(4, 3), pilot_scales(flipped, steps=4).reshape(3, 4).T,
                        rtol=1.e-8, atol=1.e-9)
        joined = [([x for x in xs], task) for xs, y in self.groups for task in y.T]
        assert_allclose(scales, pilot_scales(joined, steps=4), rtol=1.e-8, atol=1.e-9)

    def test_handoff(self):
        scales = pilot_scales(self.groups)
        gates = np.maximum(scales**1.3, 1.e-10)
        ref = fit_vmstf(self.groups, (10., .1), max_iter=3, init_scale=gates)
        model = fit_sparse_start(iter(self.groups))
        assert_allclose(model.weights(), ref.weights())
        assert_allclose(model.history, ref.history)
        self.assertTrue(np.all(np.diff(model.history) <= 0))

    def test_symmetric_inverse(self):
        for groups in (self.groups, self.groups[:1], self.groups[1:]*2):
            assert_allclose(pilot_scales(groups, symmetric=True),
                            pilot_scales(groups), rtol=1.e-7, atol=1.e-9)
            a, b = [fit_sparse_start(groups, symmetric=s) for s in (False, True)]
            assert_allclose(a.history, b.history, rtol=1.e-7, atol=1.e-9)
            assert_allclose(a.weights(), b.weights(), rtol=1.e-7, atol=1.e-9)

    def test_degenerate_and_limits(self):
        groups = [([np.zeros((5, 2))]*2, np.zeros(5))]
        assert_allclose(pilot_scales(groups), 1.)
        assert_allclose(fit_sparse_start(groups).weights(), 0.)
        with self.assertRaises(ValueError):
            pilot_scales([([np.ones((6, 1))]*3, np.ones(6))])
        with self.assertRaises(MemoryError):
            pilot_scales([([np.ones((2001, 1))]*2, np.ones(2001))])
        with self.assertRaises(ValueError):
            pilot_scales(groups, noise=-1.)
