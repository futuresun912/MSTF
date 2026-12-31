"""Checks for Emotions selection, independent refits and interaction controls."""
import csv
import unittest
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.emotions import SEEDS, additive, main_effects, predict_split
from experiments.evaluate import split, trial
from mstf.model import Model


class EmotionsTests(unittest.TestCase):
    def test_holdout_labels_and_refits(self):
        rng = np.random.default_rng(901)
        x = .1*rng.normal(size=(140, 7))
        y = rng.integers(0, 2, (len(x), 3)).astype(float)
        train, val, test = split(len(x), 14)

        def small_views(name, raw, indices, mapped):
            # Tiny projections keep both real solvers in this test.
            return np.split(raw-raw[indices].mean(0), [4], axis=1)

        unknown = y.copy()
        unknown[test] = np.nan
        with patch("experiments.emotions.features", side_effect=small_views) as mapping:
            first = list(predict_split(x, y, 14))
            second = list(predict_split(x, unknown, 14))
        self.assertEqual(len(first), 12)
        for call, size in zip(mapping.call_args_list, [84, 112]*2, strict=True):
            assert_array_equal(call.args[2], np.arange(size))
        for (row, p), (check, q) in zip(first, second, strict=True):
            self.assertEqual(row, check)
            assert_allclose(p, q, atol=1.e-11)
            if row["kind"] == "full" and row["n_fit"] == len(train):
                order = np.r_[train, val, test]
                views = small_views("emotions", x[order], np.arange(84), True)
                baseline = trial(row["method"], views, y[order], np.arange(84),
                                 np.arange(84, 112), np.arange(112, 140), 14, False)
                for k in ("reg", "alpha", "validation"):
                    self.assertEqual(row[k], baseline[k])

    def test_main_effects(self):
        rng = np.random.default_rng(902)
        x = [rng.normal(size=(19, d)) for d in (3, 4)]
        y = rng.normal(size=(19, 3))
        for method in ("MSTF", "vMSTF"):
            a = additive(method, [(x, y)], .01, .5, 7)
            assert_array_equal(a.weights()[1:, 1:], 0.)
            factors = ([rng.normal(size=(d, 2)) for d in (4, 5)]
                       if method == "MSTF" else [])
            core = rng.normal(size=(4 if factors else 20, 3))
            model = Model((4, 5), factors, core, [], [])
            w = model.weights()
            expected = w[0, 0] + x[0] @ w[1:, 0] + x[1] @ w[0, 1:]
            assert_allclose(main_effects(model, x), expected, atol=1.e-11)

    def test_archive(self):
        with (RESULTS / "emotions_refit.csv").open(newline="") as fp:
            rows = list(csv.DictReader(fp))
        table = {(int(r["seed"]), r["method"], r["kind"], int(r["n_fit"])): r
                 for r in rows}
        self.assertEqual(len(rows), len(table))
        self.assertEqual(len(rows), len(SEEDS)*12)
        for seed in SEEDS:
            for method in ("MSTF", "vMSTF"):
                for kind in ("full", "deleted", "additive"):
                    initial = table[seed, method, kind, 356]
                    refit = table[seed, method, kind, 474]
                    for key in ("reg", "alpha", "validation"):
                        self.assertEqual(initial[key], refit[key])
                    for row in (initial, refit):
                        self.assertEqual(int(row["auc_labels"]), 6)
                        for key in ("acc", "auc"):
                            self.assertTrue(0 <= float(row[key]) <= 1)
