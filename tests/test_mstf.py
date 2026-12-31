"""Run with python -m unittest -v."""
import unittest
import numpy as np
from scipy.optimize import check_grad
from scipy.stats import rankdata

from experiments.evaluate import features, scores, split
from mstf.model import (_groups, _objective, _outer, _ridge, _scale,
                  fit_mstf, fit_vmstf)
from experiments.synthetic.synthetic import dense_reference, generate


class TensorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)
        self.groups = [([self.rng.normal(size=(n, d)) for d in (4, 3, 2)],
                        self.rng.normal(size=(n, t))) for n, t in ((17, 2), (13, 1))]

    def test_ridge_primal_dual(self):
        for n, d in ((5, 20), (20, 5)):
            x, y = self.rng.normal(size=(n, d)), self.rng.normal(size=(n, 3))
            expected = np.linalg.solve(x.T @ x + .3 * np.eye(d), x.T @ y)
            np.testing.assert_allclose(_ridge(x, y, .3), expected, atol=1e-12)

    def test_rebalancing(self):
        w = self.rng.normal(size=(6, 2))
        w[0] = 0
        for k in (1, 2):
            a = _scale(w, .3, 2., k)
            c = np.divide(w, a[:, None], out=np.zeros_like(w), where=a[:, None] > 0)
            np.testing.assert_allclose(a[:, None] * c, w)
            np.testing.assert_allclose(.3 * k * a ** k, 4 * (c ** 2).sum(1))

    def test_three_views_and_unequal_tasks(self):
        models = [fit_mstf(self.groups, ranks=(2, 2, 1), k=k, max_iter=12)
                  for k in (1, 2)]
        models += [fit_vmstf(self.groups, (.01, .01), k=k, max_iter=12) for k in (1, 2)]
        models.append(fit_mstf(self.groups, (.01,) * 3, ranks=(2, 2, 1),
                               solver="lbfgs", max_iter=12))
        x = self.groups[0][0]
        design = _outer([np.column_stack((np.ones(len(z)), z)) for z in x])
        for model in models:
            self.assertTrue(np.all(np.diff(model.history) <= 1e-10))
            self.assertTrue(np.isfinite(model.history).all())
            expected = design @ model.weights().reshape(design.shape[1], -1)
            np.testing.assert_allclose(model.predict(x), expected, atol=1e-11)

    def test_analytical_gradient(self):
        for views in (2, 3):
            data, dims = _groups([(xs[:views], y) for xs, y in self.groups])
            shapes = [s for d in dims for s in ((d, 1), (d, 2))]
            shapes += [(2 ** views, 3)]
            theta = self.rng.normal(scale=.4, size=sum(np.prod(s) for s in shapes))
            args = (shapes, data, (.003, .02, .5))
            err = check_grad(lambda p: _objective(p, *args)[0],
                             lambda p: _objective(p, *args)[1], theta)
            self.assertLess(err, 2e-5)

    def test_explicit_kronecker_and_full_primal(self):
        data, _ = generate()
        for method, fit in [("MSTF", fit_mstf), ("vMSTF", fit_vmstf)]:
            expected = dense_reference(data, method, 2)
            np.testing.assert_allclose(fit(data, max_iter=2).weights(), expected,
                                       atol=1e-7, rtol=1e-7)

    def test_original_synthetic_structure(self):
        data, truth = generate(seed=11)
        model = fit_mstf(data)
        active = np.linalg.norm(truth, axis=-1).ravel() > 0
        order = rankdata(np.linalg.norm(model.weights(), axis=-1).ravel())
        self.assertGreater(order[active].min(), order[~active].max())
        self.assertLess(np.linalg.norm(model.weights() - truth) / np.linalg.norm(truth), .005)

    def test_six_view_directional_derivative(self):
        data, dims = _groups([([self.rng.normal(size=(20, 3)) for _ in range(6)],
                               self.rng.normal(size=(20, 11)))])
        shapes = [s for d in dims for s in ((d, 1), (d, 2))] + [(64, 11)]
        args = shapes, data, (.03, .02, .01)
        p = self.rng.normal(scale=.5, size=sum(np.prod(s) for s in shapes))
        direction = self.rng.normal(size=p.size)
        eps = 1e-6
        value, grad = _objective(p, *args)
        self.assertTrue(np.isfinite(value))
        plus = _objective(p + eps * direction, *args)[0]
        minus = _objective(p - eps * direction, *args)[0]
        np.testing.assert_allclose((plus - minus) / (2 * eps), grad @ direction,
                                   rtol=1e-6, atol=1e-8)

    def test_guards(self):
        with self.assertRaises(ValueError):
            fit_mstf(self.groups, penalties=(0, 1, 1))
        with self.assertRaises(ValueError):
            fit_mstf(self.groups, ranks=(1, 1))
        with self.assertRaises(ValueError):
            fit_mstf([([np.ones((10, 3)), np.ones((7, 3))], np.ones(10))])
        with self.assertRaises(MemoryError):
            fit_vmstf([([np.ones((8, 2000))] * 2, np.ones(8))])
        with self.assertRaises(MemoryError):
            fit_mstf([([np.ones((8, 100))] * 6, np.ones(8))], alpha=1)

    def test_protocol(self):
        t, v, q = split(140, 73, 100)
        self.assertEqual((len(t), len(v), len(q)), (60, 20, 20))
        self.assertEqual(len(set(np.r_[t, v, q])), 100)
        x = self.rng.normal(size=(240, 72))
        t, v, q = split(len(x), 29)
        first = features("emotions", x, t, True)
        x[q] += 20
        second = features("emotions", x, t, True)
        for a, b in zip(first, second):
            np.testing.assert_allclose(a[t], b[t])
            np.testing.assert_allclose(a[v], b[v])
        y = np.array([[1, 1], [1, 0], [1, 0]])
        self.assertEqual(scores(y, y), (1., 1., 1))
        self.assertEqual(scores(y, y * 0)[1], .5)


if __name__ == "__main__":
    unittest.main()
