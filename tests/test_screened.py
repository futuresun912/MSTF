"""Full-product checks for working-set vMSTF and the Yeast experiment."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS, yeast_wide
from mstf.model import _outer, _views, fit_vmstf
from mstf.screened import _cross_norms, _rescan, fit_screened_vmstf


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

    def test_extreme_penalty_ratio_gives_finite_positive_gates(self):
        target = self.design[:, 3]
        for p in ((1.e-200, 1.e199), (1.e199, 1.e-200)):
            fit = fit_screened_vmstf(self.views, target, p)
            self.assertTrue(fit.converged)
            gates = fit.scales[0][:, None]
            self.assertTrue(np.all(np.isfinite(gates) & (gates > 0.)))
            assert_allclose(p[0]*gates**2, p[1]*(fit.core/gates)**2)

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

    def test_bounds_remain_valid_over_multiple_rescans(self):
        rng = np.random.default_rng(19019)
        a, b = (rng.standard_normal((96, d)) for d in (48, 32))
        norms = np.sqrt((a*a).T @ (b*b))
        for tasks in (3, 33):
            old = rng.standard_normal((96, tasks))
            bounds = _cross_norms(a, b, old)
            penalty = np.quantile(bounds, .98)
            # Test both a sparse rescan and a large change requiring a full scan.
            for step in (.001, .002, 1.):
                current = old + step * rng.standard_normal(old.shape)
                bounds = _rescan(a, b, current, penalty, (old, bounds), norms)
                exact = _cross_norms(a, b, current)
                self.assertTrue((bounds >= exact - 1.e-13).all())
                assert_allclose(np.maximum(bounds, penalty), np.maximum(exact, penalty),
                                rtol=1.e-12, atol=1.e-13)
                old = current

    def test_excess_violations_are_rechecked_after_a_smaller_batch(self):
        # All 2,116 omitted products violate the first bound. A subset of
        # identical columns suffices, but all must enter the dual check.
        views = [np.broadcast_to(x, (4, 46)) for x in self.views]
        target = self.design[:, 3]
        fit = fit_screened_vmstf(views, target, (.1, .1))
        self.assertTrue(fit.converged)
        self.assertLess(len(fit.terms), 2000)
        assert_allclose(fit.predict(views)[:, 0], .8*target, atol=1.e-12)

    def test_previously_inactive_product_can_become_eligible(self):
        rng = np.random.default_rng(19021)
        a, b = rng.normal(size=(2, 128, 32))
        a[:, 2] *= 10
        b[:, 7] *= 10
        norms = np.sqrt((a*a).T @ (b*b))
        residual = (a[:, 2]*b[:, 7])[:, None]
        old = np.zeros_like(residual)
        previous = old, _cross_norms(a, b, old)
        exact = _cross_norms(a, b, residual)
        penalty = .9 * exact[2, 7]
        current = _rescan(a, b, residual, penalty, previous, norms)
        self.assertGreater(current[2, 7], penalty)
        assert_allclose(np.maximum(current, penalty), np.maximum(exact, penalty))

    def test_noncontiguous_inputs_and_full_gap(self):
        rng = np.random.default_rng(19020)
        a, b = (rng.standard_normal((128, 64)).astype(np.float32)[:, ::2] for _ in range(2))
        y = np.column_stack((a[:, 0]*b[:, 2], a[:, 2]+b[:, 1]))
        for z in (a, b, y):
            z.flags.writeable = False
        fit = fit_screened_vmstf([a, b], y, (.1, .1), max_iter=1500)
        self.assertTrue(fit.converged)
        x = _outer(_views([a, b]))
        w = fit.weights().reshape(x.shape[1], -1)
        pred = x @ w
        assert_allclose(pred, fit.predict([a, b], batch_size=7), atol=1.e-12)
        r = y - pred
        bound = np.linalg.norm(x.T @ r / len(r), axis=1).max()
        u = r * min(1., .2 / bound)
        primal = .5*np.sum(r*r)/len(y) + .2*np.linalg.norm(w, axis=1).sum()
        dual = np.sum(u*y - .5*u*u)/len(y)
        self.assertAlmostEqual(primal - dual, fit.dual_gap, places=12)

    def test_bad_inputs_and_memory_guard(self):
        y = self.design[:, 1]
        fit = fit_screened_vmstf(self.views, y, (.1, .1), max_iter=np.uint8(255))
        self.assertTrue(fit.converged)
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
    def test_timing_archive_covers_each_candidate(self):
        with (RESULTS / "screened_speed.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(sorted(int(r["seed"]) for r in rows), list(yeast_wide.SEEDS))
        expected = (484 + 483) * 14 * len(yeast_wide.GRIDS["vMSTF"])
        for r in rows:
            self.assertEqual(int(r["scores"]), expected)
            self.assertLessEqual(float(r["max_score_diff"]), 1.e-9)
            for k in ("old_s", "new_s", "old_peak", "new_peak"):
                self.assertGreater(float(r[k]), 0.)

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
