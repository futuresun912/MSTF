"""Independent checks for new-row kernel scores and interaction controls."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS, kernel_study
from experiments.evaluate import project_kernel
from experiments.refine import radial
from mstf import fit_mstf
from mstf.kernel import KernelMap, KernelPredictor
from mstf.model import _outer
from mstf.restricted import RestrictedModel, RestrictedViews
from mstf.screened import fit_screened_vmstf


class KernelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19200)
        self.raw = [rng.normal(size=(152, d)) for d in (7, 4)]
        self.maps, self.train = zip(*(KernelMap.fit_transform(x[:22], k)
                                      for x, k in zip(self.raw, (6, 4))))
        self.query = [x[22:] for x in self.raw]
        self.y = rng.normal(size=(22, 3))
        self.y -= self.y.mean(0)

    def test_kernel_pca_matches_joint_transform_up_to_column_sign(self):
        x = self.raw[0]
        x[0] = 0.
        x[1] = x[2]
        tr = np.arange(22)
        k = .5*(radial(x, tr, "raw", 3.) + radial(x, tr, "unit", 3.))
        ref = project_kernel(k, tr, 9)
        p, z = KernelMap.fit_transform(x[tr], 9)
        actual = p.transform(x)
        signs = np.sign(np.sum(ref[tr]*z, axis=0))
        assert_allclose(actual, signs*ref, atol=1.e-11)
        assert_allclose(z, actual[tr], atol=1.e-12)
        assert_allclose(p.transform(x[-2:]), actual[-2:], atol=1.e-12)
        x[tr] = 10.
        assert_allclose(p.transform(x[22:]), actual[22:], atol=1.e-12)
        constant = np.ones((12, 4))
        p, z = KernelMap.fit_transform(constant, 5)
        assert_array_equal(z, 0.)
        assert_array_equal(p.transform(constant), z)

    def check_predictor(self, model):
        offset = np.array([-.15, .5, .3])
        expected = model.predict([p.transform(x) for p, x in zip(self.maps, self.query)]) + offset
        packed = KernelPredictor(self.maps, model, offset)
        for size in (1, np.int8(24), 256):
            assert_allclose(packed.predict(self.query, batch_size=size), expected,
                            atol=1.e-12, rtol=1.e-12)
        with self.assertRaises(ValueError):
            packed.predict(self.query, batch_size=0)

    def test_dense_and_sparse_scores(self):
        self.check_predictor(fit_mstf([(self.train, self.y)], ranks=(3, 2), max_iter=4))
        for p in (.001, 10.):
            self.check_predictor(fit_screened_vmstf(self.train, self.y, (p, p)))
        for terms in ([[0, 1], [1, 0]], [[0, 0]], [[1, 3], [1, 4], [2, 3], [3, 0]]):
            model = RestrictedModel((7, 5), np.array(terms), np.ones((len(terms), 3)), [], [])
            self.check_predictor(model)

    def test_initial_factors_match_full_unmasked_fit(self):
        terms = np.array(list(np.ndindex((7, 5))))
        path = RestrictedViews(self.train, self.y, terms)
        init = kernel_study.ridge_start(self.train, self.y)
        opts = dict(penalties=(.01, .01, .005), max_iter=3, init=init)
        expected = fit_mstf([(self.train, self.y)], solver="lbfgs", ranks=(4, 4), **opts)
        actual = path.mstf(**opts)
        assert_allclose(actual.weights(), expected.weights(), atol=1.e-11, rtol=0.)
        for bad in (init[:1], [init[0], init[1].T], [init[0], init[1]*np.nan]):
            with self.assertRaises(ValueError):
                path.mstf((.1,)*3, init=bad)

    def test_product_ridge_against_explicit_design(self):
        query = [p.transform(x) for p, x in zip(self.maps, self.query)]

        def design(xs, interaction):
            main = np.hstack(xs)
            if interaction:
                return np.column_stack((main, np.sqrt(2.)*_outer(xs)))
            return main

        for cross in (True, False):
            x = design(self.train, cross)
            q = design(query, cross)-x.mean(0)
            x -= x.mean(0)
            for reg, actual in kernel_study._ridge_path(self.train, query, self.y, cross):
                coef = np.linalg.solve(x.T @ x + reg*np.eye(x.shape[1]), x.T @ self.y)
                assert_allclose(actual, q @ coef, atol=1.e-12)

    def test_invalid_inputs(self):
        for x in (self.raw[0]+1j, np.full((6, 3), np.nan), []):
            with self.assertRaises(ValueError):
                KernelMap.fit_transform(x, 3)
        for k in (0, 152, 3.1):
            with self.assertRaises(ValueError):
                KernelMap.fit_transform(self.raw[0], k)
        with self.assertRaises(ValueError):
            self.maps[0].transform(self.raw[1])

    def test_held_out_archive(self):
        with (RESULTS / "kernel_study.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        expected = {(d, s, m) for d in kernel_study.DATA for s in kernel_study.SEEDS
                    for m in kernel_study.METHODS}
        self.assertEqual(len(rows), len(expected))
        self.assertEqual({(r["dataset"], int(r["seed"]), r["method"]) for r in rows}, expected)
        for row in rows:
            self.assertEqual(int(row["labels"]), kernel_study.DATA[row["dataset"]][2])
            if row["method"] in ("MSTF", "vMSTF"):
                self.assertLess(float(row["max_gap"]), 1.e-10)
                self.assertEqual(int(row["changed"]), 0)
