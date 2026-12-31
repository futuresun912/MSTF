"""NUS-Scene kernel, calibration, partition, and study accounting checks."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import minimize
from scipy.special import expit, logit

from experiments import RESULTS
from experiments.scene.scene_contrast import (FRESH, GRIDS, HISTORICAL, MIX, STRENGTH, WEIGHTS,
                            calibrate, contrast_views, development, gaussian_mean,
                            kernels, raw_scores, split, standardize)


class ContrastTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3871)
        self.x = rng.normal(size=(51, 634))
        self.y = rng.integers(2, size=(51, 4)).astype(float)
        self.train = self.y[:32]

    def test_mean_distance_matches_explicit(self):
        z = self.x[:, :12]
        d = np.sum((z[:, None, :] - z[None, :32, :])**2, axis=-1)
        expected = np.exp(-d/d[:32].mean())
        assert_allclose(gaussian_mean(z, 32), expected, atol=1.e-6)
        assert_allclose(gaussian_mean(np.zeros_like(z), 32), 1.)
        with self.assertRaises(ValueError):
            gaussian_mean(z, len(z)+1)

    def test_logistic_matches_scalar_reference(self):
        z = self.x[:, :4]
        calibrated = calibrate(z, self.train)
        for i, y in enumerate(self.train.T):
            prior = logit(y.mean())
            def loss(params):
                a, b = params
                v = a*z[:len(y), i] + b
                return np.sum(np.logaddexp(0., v) - y*v) + .5*(5*a*a+(b-prior)**2)
            a, b = minimize(loss, (0., prior), tol=1.e-10).x
            ref = standardize(expit(a*z[:, i]+b), len(y))
            assert_allclose(calibrated[:, i], ref, atol=1.e-5)
        assert_allclose(calibrate(np.zeros_like(z), np.ones_like(self.train)), 0.,
                        atol=1.e-8)

    def test_held_out_isolation(self):
        base = contrast_views(self.x, self.train)
        altered = self.x.copy()
        altered[-1] *= -1000
        for a, b in zip(base, contrast_views(altered, self.train)):
            assert_allclose(a[:-1], b[:-1], atol=1.e-6)
            assert_allclose(a[:32].mean(0), 0., atol=1.e-10)
            assert_allclose(a[:32].std(0), 1.)

    def test_development_excludes_test_rows(self):
        expected = list(development(self.x, self.y, 8))
        _, _, test = split(len(self.x), 8, 2000)
        self.x[test] = np.nan
        self.y[test] = np.nan
        self.assertEqual(expected, list(development(self.x, self.y, 8)))
        self.assertEqual(len(expected), 30)

    def test_deleted_score_and_shape_guards(self):
        a, b = next(kernels(self.x, 32))
        z = raw_scores(a, b, .25, self.train)
        self.assertTrue(np.isfinite(z).all())
        with self.assertRaises(ValueError):
            contrast_views(self.x, self.train+1.)
        with self.assertRaises(ValueError):
            contrast_views(self.x[:31], self.train)
        with self.assertRaises(ValueError):
            contrast_views(self.x[:, :-1], self.train)


def read(name):
    with (RESULTS / name).open() as file:
        return list(csv.DictReader(file))


class ArchiveTests(unittest.TestCase):
    def test_frozen_development_choice(self):
        rows = read("scene_contrast_dev.csv")
        grouped = {}
        for row in rows:
            key = (float(row["left"]), float(row["right"]),
                   row["mapping"], float(row["strength"]))
            grouped.setdefault(key, {})[int(row["seed"])] = (
                float(row["val_acc"]) + float(row["val_auc"]))
        self.assertEqual(len(grouped), 30)
        self.assertEqual(len(rows), 240)
        for group in grouped.values():
            self.assertEqual(set(group), set(range(3730, 3738)))
        choice = max(grouped, key=lambda key: sum(grouped[key].values()))
        self.assertEqual(choice, (*WEIGHTS, str(MIX), STRENGTH))

    def test_seed_pairs_and_envelope(self):
        rows = read("scene_contrast.csv")
        expected = {(seed, "contrast", method) for seed in HISTORICAL+FRESH
                    for method in GRIDS}
        expected.update((seed, "residual", method) for seed in FRESH for method in GRIDS)
        self.assertEqual(len(expected), len(rows))
        for row in rows:
            expected.remove((int(row["seed"]), row["pipeline"], row["method"]))
            self.assertGreaterEqual(float(row["val_threshold_envelope"])+1.e-12,
                                    float(row["val_acc"]))
            self.assertEqual(int(row["auc_labels"]), 15)
            if row["method"] == "ridge":
                self.assertEqual(row["acc"], row["additive_acc"])
                self.assertEqual(row["auc"], row["additive_auc"])
        self.assertFalse(expected)
