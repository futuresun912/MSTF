"""Full-product checks for working-set vMSTF and the Yeast experiment."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS, yeast_wide
from mstf.model import _outer, _views, fit_vmstf
from mstf.screened import fit_screened_vmstf


class ScreenedTests(unittest.TestCase):
    def setUp(self):
        self.views = [np.array(x, float)[:, None]
                      for x in ([1, 1, -1, -1], [1, -1, 1, -1])]
        self.design = _outer(_views(self.views))

    def test_orthogonal_product_and_penalized_bias(self):
        # X.T @ X / n = I, so the solution shrinks all rows independently.
        coef = np.array([[.3, .4], [0., .1], [0., 1.], [3., 4.]])
        y = self.design @ coef
        fit = fit_screened_vmstf(self.views, y, (.2, .05), tol=1.e-10)
        self.assertTrue(fit.converged)
        self.assertEqual(len(fit.history), 2)
        self.assertLess(fit.dual_gap, 1.e-10)
        expected = coef * np.array([.6, 0., .8, .96])[:, None]
        assert_allclose(fit.weights().reshape(4, 2), expected, atol=1.e-12)
        assert_allclose(fit.predict(self.views), self.design @ expected, atol=1.e-12)
        # Recover the original multiplicative penalty from the fitted gates.
        gate = fit.scales[0][:, None]
        reg = .2*np.sum(gate**2) + .05*np.sum((fit.core / gate)**2)
        assert_allclose(reg, .2*np.linalg.norm(expected, axis=1).sum())

    def test_pure_interaction_changes_the_dual_bound(self):
        y = self.design[:, -1]
        early = fit_screened_vmstf(self.views, y, (.1, .1), max_rounds=1)
        main = fit_screened_vmstf(self.views, y, (.1, .1), additive=True)
        full = fit_screened_vmstf(self.views, y, (.1, .1))
        self.assertTrue(main.converged and full.converged)
        self.assertFalse(early.converged)
        self.assertAlmostEqual(early.dual_gap, .32)
        self.assertAlmostEqual(main.dual_gap, 0.)
        self.assertEqual(early.terms.shape, (0, 2))
        assert_array_equal(main.predict(self.views), np.zeros((4, 1)))
        assert_array_equal(full.terms, [[1, 1]])
        assert_allclose(full.predict(self.views)[:, 0], .8*y)

    def test_against_explicit_gate_updates_and_full_dual(self):
        rng = np.random.default_rng(18023)
        a, b = (rng.normal(size=(90, 4)) for _ in range(2))
        y = a[:, :3] * b[:, :3] + .5*a[:, :3] + .4 + .1*rng.normal(size=(90, 3))
        p = (.015, .01)
        full = fit_vmstf([([a, b], y)], p, k=2, tol=1.e-13, max_iter=4000)
        fit = fit_screened_vmstf([a, b], y, p, tol=1.e-9, max_iter=2000)
        self.assertTrue(fit.converged)
        assert_allclose(fit.predict([a, b]), full.predict([a, b]), atol=1.e-5, rtol=0.)
        self.assertAlmostEqual(fit.history[-1], full.history[-1], places=8)
        # Rebuild the dual certificate independently, including omitted columns.
        x = _outer(_views([a, b]))
        w = fit.weights().reshape(x.shape[1], -1)
        r = y - x @ w
        rho = 2*np.sqrt(np.prod(p))
        bound = np.linalg.norm(x.T @ r / len(r), axis=1).max()
        u = r * min(1., rho/bound)
        primal = .5*np.sum(r*r)/len(y) + rho*np.linalg.norm(w, axis=1).sum()
        dual = np.sum(u*y - .5*u*u)/len(y)
        self.assertAlmostEqual(primal - dual, fit.dual_gap, places=12)

    def test_zero_and_rescaled_columns(self):
        a, b = self.views
        views = [np.hstack((100*a, 0*a)), .1*b]
        y = self.design[:, 3]
        fit = fit_screened_vmstf(views, y, (.1, .1))
        self.assertTrue(fit.converged)
        assert_allclose(fit.predict(views)[:, 0], .98*y)
        zero = fit_screened_vmstf(views, 0*y, (.1, .1))
        self.assertTrue(zero.converged)
        assert_array_equal(zero.predict(views, batch_size=2), np.zeros((4, 1)))

    def test_design_above_dense_limit(self):
        xs = [np.zeros((700, 190))]*2
        y = np.ones(700)
        with self.assertRaises(MemoryError):
            fit_vmstf([(xs, y)], (.1, .1), k=2)
        fit = fit_screened_vmstf(xs, y, (.1, .1))
        self.assertTrue(fit.converged)
        assert_array_equal(fit.terms, [[0, 0]])
        assert_allclose(fit.predict(xs), .8)

    def test_bad_inputs_and_memory_guard(self):
        y = self.design[:, 1]
        for args in (dict(tol=0), dict(max_iter=0), dict(max_rounds=0), dict(tol=np.nan)):
            with self.assertRaises(ValueError):
                fit_screened_vmstf(self.views, y, (.1, .1), **args)
        for xs in (self.views[:1], self.views*2, [self.views[0], self.views[1][1:]],
                   [np.full((4, 1), np.inf), self.views[1]]):
            with self.assertRaises(ValueError):
                fit_screened_vmstf(xs, y, (.1, .1))
        with self.assertRaises(MemoryError):
            fit_screened_vmstf([np.zeros((4, 1001))]*2, y, (.1, .1))


class YeastWideTests(unittest.TestCase):
    def test_train_only_kernel_and_ridge_span(self):
        rng = np.random.default_rng(18001)
        x = rng.normal(size=(280, 103))
        tr = np.arange(260)
        before = yeast_wide.wide_views(x, tr)
        x[len(tr):] *= 10.
        after = yeast_wide.wide_views(x, tr)
        y = rng.normal(size=(260, 14))
        views = [v[tr] for v in before]
        factors = yeast_wide.ridge_start(views, y)
        for z, u, f in zip(views, after, factors):
            assert_allclose(z, u[tr], atol=1.e-12)
            w = np.linalg.solve(z.T @ z + 2*np.eye(z.shape[1]), z.T @ y)
            basis = f[1:, 1:]
            assert_allclose(basis @ (basis.T @ w), w, atol=1.e-11)
            assert_allclose(f.T @ f, np.eye(15), atol=1.e-12)

    def test_complete_archive(self):
        with (RESULTS / "yeast_wide.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        settings = {(m, k) for m in ("local", "wide") for k in yeast_wide.METHODS}
        settings.update(("wide", k) for k in yeast_wide.CONTROLS)
        expected = {(s, m, k) for s in yeast_wide.SEEDS for m, k in settings}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(int(r["seed"]), r["mapping"], r["method"]) for r in rows}, expected)
        for r in rows:
            self.assertEqual(int(r["auc_labels"]), 14)
            if r["mapping"] == "wide" and r["method"].startswith("vMSTF"):
                self.assertEqual(r["converged"], "True")
                self.assertTrue(0. <= float(r["gap"]) <= 14/8 * 1.e-6)
