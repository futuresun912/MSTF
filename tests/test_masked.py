"""Check a two-view mask against a dense reference, including its adjoint."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from mstf.aligned import AlignedViews
from mstf.model import _objective, _outer, _views
from mstf.restricted import RestrictedViews, label_terms


class MaskedTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(894)
        self.x = [self.rng.normal(size=(85, d)) for d in (4, 3)]
        self.y = self.rng.normal(size=(85, 2))
        self.terms = np.array([[0, 0], [0, 1], [1, 0], [2, 1], [2, 2], [4, 3]])
        self.cache = RestrictedViews(self.x, self.y, self.terms)

    def test_masked_dense_gradient(self):
        fs = [self.rng.normal(size=s) for s in [(5, 3), (4, 2)]]
        g = self.rng.normal(size=(6, 2))
        x = _outer(_views(self.x)).reshape(len(self.y), 5, 4)
        mask = np.zeros((5, 4))
        mask[tuple(self.terms.T)] = 1
        c = g.reshape(3, 2, -1)
        design = np.einsum('nij,ij,ia,jb->nab', x, mask, *fs).reshape(len(x), -1)
        err = design @ g - self.y
        loss, (da, db), dg = self.cache.loss_grad(fs, g)
        assert_allclose(loss, .5*np.sum(err**2)/len(x))
        dw = np.einsum('nij,ij,nt->ijt', x, mask, err)/len(x)
        assert_allclose(da, np.einsum('ijt,jb,abt->ia', dw, fs[1], c))
        assert_allclose(db, np.einsum('ijt,ia,abt->jb', dw, fs[0], c))
        assert_allclose(dg, design.T @ err/len(x))
        init = self.cache.initial_core(fs, .05)
        assert_allclose(design.T @ (design @ init - self.y)/len(x), -.1*init, atol=1e-11)

    def test_joint_directional_derivatives(self):
        shapes = [(5, 1), (5, 3), (4, 1), (4, 2), (6, 2)]
        x = self.rng.normal(size=sum(np.prod(s) for s in shapes))*.4

        def evaluate(z):
            return _objective(z, shapes, [], (.003, .007, .005), self.cache)

        _, grad = evaluate(x)
        for _ in range(6):
            v = self.rng.normal(size=len(x))
            h = 1.e-6
            numeric = (evaluate(x+h*v)[0] - evaluate(x-h*v)[0])/(2*h)
            assert_allclose(grad @ v, numeric, atol=1.e-8)

    def test_full_matches_aligned(self):
        dense = AlignedViews(self.x, self.y)
        ids = self.rng.permutation(list(np.ndindex(5, 4)))
        path = RestrictedViews(self.x, self.y, ids)
        for alpha in (.1, .6, 1.):
            opts = dict(penalties=(.008, .009, .004), alpha=alpha, max_iter=6, tol=0.)
            a, b = dense.mstf(**opts), path.mstf(**opts)
            assert_allclose(a.history, b.history, atol=1.e-10)
            assert_allclose(a.weights(), b.weights(), atol=1.e-8)

    def test_snapshot_and_zeros(self):
        opt = dict(penalties=(.01, .02, .03), alpha=.7, max_iter=25)
        a = self.cache.mstf(**opt)
        self.x[0][:] = self.y[:] = 0
        b = self.cache.mstf(**opt)
        assert_allclose(a.core, b.core)
        w = b.weights()
        w[tuple(self.terms.T)] = 0
        self.assertFalse(w.any())
        self.assertTrue(np.all(np.diff(a.history) <= 1.e-10))

    def test_additive_identity(self):
        xs = [self.x[0], self.x[0]**2]
        path = RestrictedViews(xs, self.y, label_terms(4, "additive"))
        model = path.mstf((.001,)*3, alpha=.8, max_iter=20)
        zero = np.zeros_like(xs[0])
        left = model.predict([xs[0], zero])
        right = model.predict([zero, xs[1]])
        assert_allclose(model.predict(xs, batch_size=11),
                        left + right - model.predict([zero, zero]), atol=1.e-12)

    def test_guards(self):
        with self.assertRaises(ValueError):
            self.cache.mstf((.01,)*3, alpha=0)
        with self.assertRaises(ValueError):
            RestrictedViews(self.x*2, self.y, [[0]*4]).mstf((.01,)*3)
        with self.assertRaises(ValueError):
            self.cache.mstf((.01,)*2)
        wide = [np.ones((3, 1001))]*2
        with self.assertRaises(MemoryError):
            RestrictedViews(wide, np.ones(3), [[0, 0]]).mstf((.01,)*3, alpha=1.)


class MaskedArchiveTests(unittest.TestCase):
    def test_controls(self):
        from pathlib import Path
        from experiments.masked_summary import load, summary
        records = load((RESULTS / "masked_controls.csv"), synthetic=True)
        for s in summary(records, synthetic=True):
            if s["mask"] == "diagonal":
                expected = 12 if s["name"] == "diagonal" else 0
                self.assertEqual(s["rmse_wins"], expected)

    def test_real_coverage(self):
        from pathlib import Path
        from experiments.masked_summary import load, summary
        data = load((RESULTS / "masked_study.csv"))
        self.assertEqual(len(data), 216)
        self.assertEqual(len(list(summary(data))), 18)
