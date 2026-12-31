"""Equivalence of task-wise moment fits, projections and interaction removal."""
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy import sparse

from mstf.moments import TaskMoments, predict, predict_many
from experiments.synthetic.support import initial_gates
from mstf.model import _groups, _objective, fit_mstf, fit_vmstf
from experiments.benchmarks.speed import example
from experiments.view_scores import loo_ridge


class MomentTests(unittest.TestCase):
    def test_subproblem_equivalence(self):
        data, xs, y = example(n=90, tasks=4)
        m = TaskMoments(xs, y)
        opt = dict(tol=0., max_iter=5)
        reg = (.003,)*3
        for ref, fast in [
            (fit_mstf(data, reg, solver='lbfgs', init='supervised', ranks=[2]*6, **opt),
             m.mstf(reg, **opt)),
            *[(fit_vmstf(data, reg[:2], k=k, **opt),
               m.vmstf(reg[:2], k=k, **opt)) for k in (1, 2)]
        ]:
            assert_allclose(fast.history, ref.history, atol=1e-10)
            assert_allclose(fast.weights(), ref.weights(), atol=1e-8)
            p = predict(xs, fast.weights().reshape(64, -1))
            for i, (views, _) in enumerate(data):
                assert_allclose(p[:, i], ref.predict(views, batch_size=7)[:, i], atol=1e-8)
            with self.assertRaises(ValueError):
                ref.predict(data[0][0], batch_size=0)

    def test_factors_and_rescaling(self):
        data, xs, y = example(n=75, tasks=3)
        rng = np.random.default_rng(52)
        moments = TaskMoments(xs, y)
        scaled, _ = moments.rescale(.31)
        explicit = TaskMoments([x*.31 for x in xs], y)
        assert_allclose(scaled.gram, explicit.gram, atol=1e-12)
        assert_allclose(scaled.rhs, explicit.rhs, atol=1e-12)
        shapes = [(2, d) for rank in (1, 2, 2, 1, 2, 2) for d in (1, rank)] + [(16, 3)]
        x = rng.normal(size=sum(np.prod(s) for s in shapes))
        penalties = (.1, .03, .2)
        a, ga = _objective(x, shapes, _groups(data)[0], penalties)
        b, gb = _objective(x, shapes, [], penalties, moments)
        assert_allclose(a, b, atol=1e-10)
        assert_allclose(ga, gb, atol=1e-10)
        w = moments.ridge(.1)
        for i, (views, target) in enumerate(data):
            x = np.column_stack([np.ones(len(target)), *views])
            ref = np.linalg.solve(x.T @ x + len(target)*.1*np.eye(7), x.T @ target)
            assert_allclose(predict(xs, w)[:, i], x @ ref, atol=1e-12)

    def test_leverage(self):
        rng = np.random.default_rng(39)
        x = rng.normal(size=(31, 10))
        y = rng.normal(size=(15, 6))
        tr = rng.permutation(31)[:15]
        width = 7
        pred = loo_ridge(x, tr, y, .35, width)
        assert_allclose(pred, loo_ridge(sparse.csr_matrix(x), tr, y, .35, width))
        a = x[:, np.argsort(-x[tr].var(0))[:width]]
        for i in range(len(y)):
            idx = np.arange(len(y)) != i
            mean = a[tr[idx]].mean(0)
            z = a[tr[idx]] - mean
            w = np.linalg.solve(z.T @ z + .35*np.eye(width), z.T @ y[idx])
            assert_allclose(pred[tr[i]], (a[tr[i]]-mean) @ w + y[idx].mean(0), atol=1e-10)
        x[np.setdiff1d(np.arange(len(x)), tr)] += 100.
        assert_allclose(loo_ridge(x, tr, y, .35, width)[tr], pred[tr], atol=1e-10)

    def test_gate_start(self):
        data, _, _ = example(n=35, tasks=3)
        data = [(x[:2], y) for x, y in data]
        default = fit_vmstf(data, max_iter=4)
        start = initial_gates(default, exponent=0)
        assert_allclose(start, 1.)
        refit = fit_vmstf(data, max_iter=4, init_scale=start)
        assert_allclose(default.weights(), refit.weights())
        self.assertTrue(np.all(initial_gates(default) > 0))
        for bad in [np.zeros(4), np.ones(3), np.full(4, np.nan)]:
            with self.assertRaises(ValueError):
                fit_vmstf(data, init_scale=bad)

    def test_grid(self):
        _, xs, y = example(n=35, tasks=3)
        m = TaskMoments(xs, y)
        grid = [m.ridge(.01), m.ridge(.1), m.vmstf((.1, .1)).core]
        for w, p in zip(grid, predict_many(xs, grid)):
            assert_allclose(p, predict(xs, w), atol=1.e-12)

    def test_capacity(self):
        tiny = np.zeros((2, 2))
        with self.assertRaises(MemoryError):
            TaskMoments([tiny]*18, tiny)
        with self.assertRaises(ValueError):
            TaskMoments([tiny, tiny[:, :1]], tiny)
