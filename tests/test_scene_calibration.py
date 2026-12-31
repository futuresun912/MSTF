"""Small synthetic checks for the Scene calibration study."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from experiments.scene.scene_calibration import COHORTS, GAINS, paired_views, prior_map, threshold_envelope
from experiments.scene.scene_fusion import scene_views


class SceneCalibrationTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(913)
        self.raw = rng.normal(size=(22, 634))
        self.y = rng.integers(2, size=(16, 3)).astype(float)

    def test_reused_reference_and_width(self):
        views = paired_views(self.raw, self.y)
        n = len(self.y)
        original = scene_views(self.raw, np.arange(n), self.y)
        assert_allclose(views["fusion"], original, atol=1.e-10)
        assert_allclose(views["width"][0], original[0], atol=1.e-10)
        self.assertFalse(np.allclose(views["width"][1], original[1]))
        for z in views["prior"]:
            assert_allclose(z[:n].mean(0), 0., atol=1.e-12)
            assert_allclose(z[:n].std(0), 1.)

    def test_held_out_feature_isolation(self):
        baseline = paired_views(self.raw, self.y)
        self.raw[-1] *= -1000.
        change = paired_views(self.raw, self.y)
        for key, before in baseline.items():
            for a, b in zip(before, change[key]):
                assert_allclose(a[:-1], b[:-1], atol=1.e-11)

    def test_constant_label_and_invalid_priors(self):
        z = np.zeros((15, 2))
        assert_allclose(prior_map(z, np.array([0., 1.]), 12), 0., atol=1.e-12)
        with self.assertRaises(ValueError):
            prior_map(z, np.array([-.1, .5]), 12)
        self.y[1, 1] = 2.
        with self.assertRaises(ValueError):
            paired_views(self.raw, self.y)

    def test_envelope_matches_all_distinct_thresholds(self):
        rng = np.random.default_rng(914)
        y = rng.integers(2, size=(20, 6))
        p = rng.integers(4, size=y.shape).astype(float)
        y[:, 0], y[:, 1], p[:, 2] = 1, 0, 1.
        expected = [max(np.mean((z >= threshold) == label)
                        for threshold in np.r_[np.unique(z), np.inf])
                    for z, label in zip(p.T, y.T)]
        assert_allclose(threshold_envelope(y, p), expected)
        assert_allclose(threshold_envelope(y, p.astype(np.uint8)), expected)
        p[1, 3] = np.nan
        with self.assertRaises(ValueError):
            threshold_envelope(y, p)


class SceneCalibrationResultsTests(unittest.TestCase):
    def test_archived_counts_match_predictions(self):
        path = RESULTS
        with (path / "scene_calibration.csv").open() as file:
            runs = list(csv.DictReader(file))
        with (path / "scene_calibration_labels.csv").open() as file:
            details = list(csv.DictReader(file))
        keys = {(group, str(seed), method) for group, seeds in COHORTS.items()
                for seed in seeds for method in GAINS}
        self.assertEqual(len(runs), len(keys)*3)
        self.assertEqual(len(details), len(keys)*15)
        for group, seed, method in keys:
            def matches(row):
                return (row["cohort"], row["seed"], row["method"]) == (group, seed, method)
            paired = {r["pipeline"]: r for r in runs if matches(r)}
            self.assertEqual(set(paired), {"fusion", "width", "prior"})
            final = paired["prior"]
            labels = [r for r in details if matches(r)]
            self.assertEqual(len({r["label"] for r in labels}), 15)
            self.assertTrue(all(int(r["positives"])+int(r["negatives"]) == 400
                                for r in labels))
            errors = sum(int(r["fp"])+int(r["fn"]) for r in labels)
            self.assertAlmostEqual(float(final["acc"]), 1. - errors/6000.)
            bound = np.mean([float(r["val_threshold_envelope"]) for r in labels])
            self.assertAlmostEqual(float(final["val_threshold_envelope"]), bound)
            self.assertLessEqual(float(final["val_adjusted_acc"]), bound + 1.e-12)


if __name__ == "__main__":
    unittest.main()
