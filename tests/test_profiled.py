import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose

from mstf.model import _groups, _loss, _outer, fit_mstf, fit_vmstf
from experiments.data.nus_tasks import partitions, pca, targets
from mstf.profiled import _evaluate, _implicit


class ProfiledTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(71)
        self.groups = [([self.rng.normal(size=(n, d)) for d in (4, 3)],
                        self.rng.normal(size=(n, k))) for n, k in [(23, 2), (7, 1)]]
        self.data, _ = _groups(self.groups)
        self.shapes = [(5, 3), (4, 2)]

    def test_implicit_gradient(self):
        extra = [([*xs, self.rng.normal(size=(len(y), 5))], y) for xs, y in self.groups]
        for fun, shapes, data in ((_evaluate, self.shapes, self.data),
                                  (_implicit, self.shapes + [(6, 4)], _groups(extra)[0])):
            x = self.rng.normal(size=sum(d*(r+1) for d, r in shapes))*.55
            def evaluate(z):
                return fun(z, shapes, data, .007, .01)
            _, g, _, _ = evaluate(x)
            for _ in range(6):
                v = self.rng.normal(size=len(x))
                v /= np.linalg.norm(v)
                h = 2.e-6
                numerical = (evaluate(x+h*v)[0] - evaluate(x-h*v)[0])/(2*h)
                assert_allclose(numerical, v @ g, atol=2.e-7, rtol=1.e-6)

    def test_value_gradient_and_core(self):
        for shapes in [self.shapes, [(5, 4), (4, 4)]]:
            x = self.rng.normal(size=sum(d*(r+1) for d, r in shapes))*.4
            args = x, shapes, self.data, .004, .015
            a, ga, _, core = _evaluate(*args)
            b, gb, _, (z, coefs) = _implicit(*args)
            assert_allclose(a, b, atol=1.e-10)
            assert_allclose(ga, gb, atol=1.e-10)
            assert_allclose(core, np.hstack([_outer(u).T @ v for u, v in zip(z, coefs)]),
                            atol=1.e-10)

    def test_scales_and_objective(self):
        for method in ("profiled", "profiled_dual"):
            penalties = (.042, .003, .012)
            m = fit_mstf(self.groups, penalties, solver=method, ranks=(3, 2),
                         max_iter=15, init="supervised", tol=0.)
            self.assertTrue(np.all(np.diff(m.history) <= 1.e-12))
            if method == "profiled_dual":
                m = m.materialize()
            loss = _loss(self.data, m.factors, m.core) + penalties[2]*np.sum(m.core**2)
            for f, gate in zip(m.factors, m.scales):
                self.assertTrue((gate >= 0).all())
                loss += penalties[0]*np.sum(gate**2)+penalties[1]*np.sum((f/gate[:, None])**2)
            assert_allclose(loss, m.history[-1], atol=1.e-10)
            start = 0
            for xs, y in self.data:
                z = _outer([x @ f for x, f in zip(xs, m.factors)])
                g = m.core[:, start:start+y.shape[1]]
                assert_allclose(z.T @ (z @ g-y)/len(y) + 2*penalties[2]*g, 0., atol=1.e-10)
                start += y.shape[1]

    def test_never_materialize_core(self):
        x = [self.rng.normal(size=(15, 5)) for _ in range(10)]
        y = self.rng.normal(size=(15, 3))
        with patch("mstf.model._outer", side_effect=AssertionError("dense")):
            m = fit_mstf([(x, y)], ranks=(6,)*10, solver="profiled_dual",
                         init="supervised", max_iter=2)
            self.assertTrue(np.isfinite(m.predict(x)).all())
        with self.assertRaises(MemoryError):
            m.materialize()
        with self.assertRaises(ValueError):
            fit_mstf([(x, y)], solver='profiled')
        with self.assertRaises(ValueError):
            fit_mstf(self.groups, solver="profiled_dual", k=1)

    def test_taskwise_predict(self):
        qs = [self.rng.normal(size=(3, 17, d)) for d in (4, 3)]
        for model in (fit_mstf(self.groups, solver="profiled", max_iter=5, ranks=(2, 3)),
                      fit_vmstf(self.groups, (.001, .001), max_iter=4)):
            expected = np.stack([model.predict(views)[:, i] for i, views in enumerate(zip(*qs))])
            for size in (None, 1, 6):
                assert_allclose(model.predict_tasks(qs, batch_size=size), expected, atol=1.e-12)
            with self.assertRaises(ValueError):
                model.predict_tasks(qs, batch_size=0)
            with self.assertRaises(ValueError):
                model.predict_tasks([qs[0], qs[1][:, :3]])

    def test_splits_and_targets(self):
        shared = partitions(179, 3, 72, False, 100)
        individual = partitions(179, 3, 72, True, 100)
        y = self.rng.normal(size=(179, 3))
        for a, b in zip(shared, individual):
            np.testing.assert_array_equal(a[0], b[0])
            np.testing.assert_array_equal(targets(y, a), y[a[0]])
            np.testing.assert_array_equal(targets(y, b),
                                          np.column_stack([y[r, i] for i, r in enumerate(b)]))
        for train, valid, test in zip(*individual):
            self.assertEqual(len(set(np.r_[train, valid, test])), 100)

    def test_pca_train_only(self):
        x = self.rng.normal(size=(31, 7))
        train = np.arange(16)
        first = pca(x, train, 3)
        x[-1] *= 100
        assert_allclose(first[:-1], pca(x, train, 3)[:-1])
        assert_allclose(first[train].mean(0), 0, atol=1.e-12)
        assert_allclose(first[train].std(), .05)


if __name__ == "__main__":
    unittest.main()
