"""Independent references and archive checks for two-view score pooling."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.scene.scene_calibration import GAINS
from experiments.scene.scene_pool import (CHOICES, DEVELOPMENT, FRESH, GRIDS, HISTORICAL, PREVIOUS, bounded,
                        contrast_views, development, offset, pooled_views,
                        scores, select, select_residual, slopes, split)


class PoolTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(4863)
        self.x = rng.normal(size=(70, 634))
        self.y = rng.integers(2, size=(70, 3)).astype(float)
        self.views = [rng.normal(size=self.y.shape) for _ in range(2)]
        self.train = self.y[:42]

    def test_bounded(self):
        before = self.x.copy()
        a = bounded(self.x, 42)
        z = (self.x-before[:42].mean(0))/before[:42].std(0)
        assert_allclose(a, z/np.sqrt(1.+z*z), atol=1.e-6)
        assert_array_equal(self.x, before)
        assert_array_equal(bounded(np.ones((9, 3)), 6), 0.)
        with self.assertRaises(ValueError):
            bounded(self.x, 71)

    def test_slopes_against_augmented_least_squares(self):
        beta = slopes(self.views, self.train)
        target = (self.train-self.train.mean(0))/self.train.std(0).clip(min=.1)
        n = len(target)
        for j, t in enumerate(target.T):
            x = np.column_stack([v[:n, j] for v in self.views])
            design = np.vstack((x, np.sqrt(n*.5)*np.eye(2)))
            expected = np.linalg.lstsq(design, np.r_[t, 0., 0.], rcond=None)[0]
            assert_allclose(beta[:, j], expected, atol=1.e-12)
        assert_allclose(offset(self.views, beta), offset(self.views[::-1], beta[::-1]))
        assert_array_equal(slopes(self.views, np.ones_like(self.train)), 0.)

    def test_recipe_and_held_out_isolation(self):
        original = contrast_views(self.x, self.train)
        altered = self.x.copy()
        altered[-1] *= -1000
        for mode, same in (("accuracy", 0), ("joint", 1)):
            values = pooled_views(self.x, self.train, mode)
            assert_allclose(original[same], values[same], atol=1.e-10)
            other = pooled_views(altered, self.train, mode)
            assert_allclose(slopes(values, self.train), slopes(other, self.train), atol=1.e-9)
            for u, v in zip(values, other):
                assert_allclose(u[:-1], v[:-1], atol=1.e-8)
                assert_allclose(u[:42].mean(0), 0., atol=1.e-10)
                assert_allclose(u[:42].std(0), 1., atol=1.e-10)

    def test_fixed_offset_matches_original(self):
        fixed = np.full((2, 3), .25)
        val = self.y[42:56]
        query = [v[56:] for v in self.views]
        for method in GRIDS:
            prior, row = select(method, self.views, self.train, val, 95, 1.)
            new, result = select_residual(method, self.views, fixed, self.train,
                                          val, 95, GAINS[method])
            for k in ("scale", "alpha", "reg", "iterations", "val_acc", "val_auc"):
                self.assertEqual(row[k], result[k])
            assert_allclose(new(query), prior(query), atol=1.e-10)

    def test_development_access(self):
        actual = list(development(self.x, self.y, 3))
        _, _, unseen = split(len(self.x), 3, 2000)
        self.x[unseen] = np.nan
        self.y[unseen] = np.nan
        self.assertEqual(actual, list(development(self.x, self.y, 3)))

    def test_score_convention_and_partition(self):
        for seed in FRESH:
            tr, va, q = split(16404, seed, 2000)
            self.assertEqual((len(tr), len(va), len(q)), (1200, 400, 400))
            self.assertEqual(len(np.unique(np.r_[tr, va, q])), 2000)
        y = self.y[:9]
        p = self.views[0][:9].round(1)
        p[0] = .5
        rates = []
        for yy, pp in zip(y.T, p.T):
            diffs = pp[yy == 1, None]-pp[yy == 0]
            rates.append(np.mean((diffs > 0)+.5*(diffs == 0)))
        assert_allclose(scores(y, p), (np.mean((p >= .5) == y), np.mean(rates), 3))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            slopes(self.views, self.train, 0.)
        with self.assertRaises(ValueError):
            slopes(self.views[:1], self.train)
        with self.assertRaises(ValueError):
            pooled_views(self.x, self.train, "missing")
        with self.assertRaises(ValueError):
            pooled_views(self.x[:30], self.train)


def read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(f))


class PoolRecords(unittest.TestCase):
    def test_development_selection(self):
        rows = read("scene_pool_dev.csv")
        grid = {}
        for row in rows:
            key = (row["left"], row["right"], row["offset"], float(row["reg"]),
                   float(row["gain"]))
            grid.setdefault(key, {})[int(row["seed"])] = [float(row["val_acc"]),
                                                          float(row["val_auc"])]
        self.assertEqual(len(rows), len(DEVELOPMENT)*48)
        self.assertEqual(len(grid), 48)
        means = {}
        for key, vals in grid.items():
            self.assertEqual(set(vals), set(DEVELOPMENT))
            means[key] = np.mean(list(vals.values()), axis=0)
        self.assertEqual(max(means, key=lambda k: sum(means[k])), CHOICES["joint"])
        self.assertEqual(max(means, key=lambda k: means[k][0]), CHOICES["accuracy"])

    def test_confirmation_pairs(self):
        rows = read("scene_pool.csv")
        expected = {(seed, mode, method) for seed in FRESH for mode in ("contrast", *CHOICES)
                    for method in GRIDS}
        self.assertEqual(len(rows), len(expected))
        self.assertTrue(set(FRESH).isdisjoint(DEVELOPMENT))
        for row in rows:
            method = row["method"]
            expected.remove((int(row["seed"]), row["pipeline"], method))
            self.assertEqual(int(row["auc_labels"]), 15)
            self.assertGreaterEqual(float(row["val_threshold_envelope"])+1.e-12,
                                    float(row["val_acc"]))
            if method == "ridge":
                self.assertEqual(row["acc"], row["additive_acc"])
                self.assertEqual(row["auc"], row["additive_auc"])
        self.assertFalse(expected)

    def test_historical_pairs(self):
        old = [r for r in read("scene_contrast.csv") if r["pipeline"] == "contrast"]
        new = read("scene_pool_historical.csv")
        expected = {(s, m) for s in HISTORICAL + PREVIOUS for m in GRIDS}
        for rows in (old, new):
            self.assertEqual(len(rows), 75)
            self.assertEqual({(int(r["seed"]), r["method"]) for r in rows}, expected)
        for row in new:
            self.assertEqual(row["pipeline"], "joint")
            self.assertEqual(float(row["gain"]), CHOICES["joint"][-1])
            self.assertEqual(int(row["auc_labels"]), 15)
        self.assertTrue(set(HISTORICAL + PREVIOUS).isdisjoint(FRESH))
