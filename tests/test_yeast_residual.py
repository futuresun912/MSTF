"""Conditional ridge initialization, folded offsets and held-out queries."""
import csv
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS, yeast_residual as study
from experiments.scene.scene_pool import offset
from mstf.model import _ridge
from mstf.restricted import RestrictedViews, label_terms


class ResidualTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(217)
        self.views = [self.rng.normal(size=(100, 5)) for _ in range(2)]
        self.y = self.rng.integers(0, 2, size=(100, 5)).astype(float)
        self.y[:, 0] = 0.
        self.query = [self.rng.normal(size=(17, 5)) for _ in range(2)]

    def test_moment_core_and_fallback(self):
        fs = [self.rng.normal(size=(6, k)) for k in (4, 5)]
        for mask in ("additive", "diagonal"):
            path = RestrictedViews(self.views, self.y, label_terms(5, mask))
            design = path.x @ path._basis(fs)
            direct = _ridge(design, self.y, 2*path.n*.05)
            with patch("mstf.restricted._ridge", side_effect=AssertionError):
                assert_allclose(path.initial_core(fs, .05), direct, atol=1.e-12)
            with patch("mstf.restricted._ridge", wraps=_ridge) as solve:
                path.initial_core(fs, 1.e-16)
                solve.assert_called_once()
            with patch("mstf.restricted.cho_factor", side_effect=np.linalg.LinAlgError):
                assert_allclose(path.initial_core(fs, .05), direct)

    def test_compact_prediction_matches_explicit_correction(self):
        path = study.ResidualPath(self.views, self.y)
        for kind, cache in path.paths.items():
            for method in study.GRIDS:
                reg = study.GRIDS[method][1]
                model, _ = path.fit(method, kind, reg)
                if method == "MSTF":
                    ref = cache.mstf((reg,)*3, .8, max_iter=80, tol=1.e-5).predict(self.query)
                elif method == "vMSTF":
                    ref = cache.vmstf((reg,)*2, k=2, max_iter=40, tol=1.e-5).predict(self.query)
                else:
                    def design(views):
                        a, b = views
                        return np.hstack([a, b, a*b] if kind == "diagonal" else [a, b])
                    x = design(self.views)
                    center = x.mean(0)
                    target = cache.y
                    coef = _ridge(x - center, target-target.mean(0), len(x)*reg)
                    ref = (design(self.query)-center) @ coef + target.mean(0)
                expected = path.mu + path.sd * (offset(self.query, path.anchor) + ref)
                assert_allclose(model.predict(self.query), expected, atol=1.e-12)
                a, b = self.query
                deleted = (model.predict([a, b*0]) + model.predict([a*0, b])
                           - model.predict([a*0, b*0]))
                assert_allclose(model.predict(self.query, interactions=False), deleted, atol=1.e-12)
                if kind == "additive":
                    self.assertIsNone(model.product)

    def test_query_invariance_and_snapshot(self):
        path = study.ResidualPath(self.views, self.y)
        method, kind = "vMSTF", "diagonal"
        yv = self.rng.integers(0, 2, size=(17, 5))
        fitted, info = path.select(method, kind, self.query, yv, 42)
        p = fitted.predict(self.query)
        self.views[0][:] = self.y[:] = 0
        second, other = path.select(method, kind, self.query, yv, 42)
        self.assertEqual(info, other)
        assert_array_equal(second.predict(self.query), p)
        assert_allclose(p[:4], fitted.predict([v[:4] for v in self.query]), atol=1.e-13)
        with self.assertRaises(ValueError):
            fitted.predict([self.query[0], self.query[1][:, :-1]])

    def test_selection_ignores_query_features(self):
        x = self.rng.normal(size=(80, 103))
        y = self.rng.integers(0, 2, size=(60, 4)).astype(float)
        def settings():
            return [row for row, _, _ in study.predictions(x, y[:40], y[40:], 1)]
        before = settings()
        x[60:] *= 50
        self.assertEqual(before, settings())

    def test_repeated_cohorts(self):
        with (RESULTS / "yeast_residual.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        expected = [(s, m, k) for s in study.SEEDS for m in study.GRIDS for k in study.KINDS]
        self.assertCountEqual([(int(r["seed"]), r["method"], r["kind"]) for r in rows], expected)
        for row in rows:
            self.assertEqual(int(row["auc_labels"]), 14)
            for key in ("acc", "auc", "val_acc", "val_auc"):
                self.assertTrue(0 <= float(row[key]) <= 1)
            if row["kind"] == "diagonal":
                self.assertIn(float(row["reg"]), study.GRIDS[row["method"]])
                for key in ("deleted_acc", "deleted_auc"):
                    self.assertTrue(0 <= float(row[key]) <= 1)
