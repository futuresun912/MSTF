"""Kernel fitting, validation tie breaking and Yeast refit controls."""
import csv
import unittest
import weakref
from unittest.mock import patch

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS, yeast
from experiments.evaluate import select_model


class YeastTests(unittest.TestCase):
    def test_training_map_excludes_query_rows(self):
        rng = np.random.default_rng(319)
        x = rng.normal(size=(100, 103))
        train = rng.permutation(len(x))[:80]
        views = yeast.local_views(x, train)
        x[np.setdiff1d(np.arange(len(x)), train)] *= 40.
        changed = yeast.local_views(x, train)
        for original, modified, width in zip(views, changed, (64, 16)):
            self.assertEqual(original.shape, (100, width))
            assert_allclose(original[train], modified[train], atol=1e-11)
            assert_allclose(original[train].mean(0), 0., atol=1e-12)
            self.assertAlmostEqual(original[train].std(), .05)

    def test_streaming_selection_keeps_first_tie(self):
        references = []

        class Constant:
            def predict(self, views):
                return np.zeros((len(views[0]), 1))

        def fit(*args):
            self.assertLessEqual(sum(ref() is not None for ref in references), 1)
            model = Constant()
            references.append(weakref.ref(model))
            return model

        x = np.arange(20.)[:, None]
        result = select_model("MSTF", [x, x], x % 2, np.arange(12),
                              np.arange(12, 20), 0, False, fit)
        self.assertEqual(len(references), 6)
        self.assertIs(result[0], references[0]())
        self.assertEqual(result[3:5], (1.e-4, .15))

    def test_refit_uses_only_training_and_validation(self):
        rng = np.random.default_rng(315)
        x = rng.normal(size=(40, 6))
        y = np.tile([[0., 1.], [1., 0.]], (16, 1))

        def tiny(raw, rows):
            return np.split(raw - raw[rows].mean(0), 2, axis=1)

        with patch.object(yeast, "local_views", side_effect=tiny) as maps:
            predictions = list(yeast.predict(x, y[:24], y[24:], 3, "local"))
        self.assertEqual(maps.call_count, 2)
        for call, n in zip(maps.call_args_list, [24, 32]):
            assert_array_equal(call.args[1], np.arange(n))
        self.assertEqual([row["n_fit"] for row, _ in predictions], [24, 32]*2)
        for _, pred in predictions:
            self.assertEqual(pred.shape, (8, 2))

    def test_complete_archive_and_frozen_choices(self):
        with (RESULTS / "yeast.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(yeast.SEEDS)*8)
        for seed in yeast.SEEDS:
            for name in yeast.MAPS:
                for model in yeast.METHODS:
                    pair = [r for r in rows if int(r["seed"]) == seed
                            and r["mapping"] == name and r["method"] == model]
                    self.assertEqual(sorted(int(r["n_fit"]) for r in pair), [1450, 1934])
                    for key in ("reg", "alpha", "validation"):
                        self.assertEqual(pair[0][key], pair[1][key])
                    for row in pair:
                        self.assertTrue(all(0 <= float(row[k]) <= 1 for k in ("acc", "auc")))

    def test_loo_pairs(self):
        with (RESULTS / "yeast_loo.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertCountEqual([(int(r["seed"]), r["method"]) for r in rows],
                              [(s, m) for s in yeast.SEEDS for m in (*yeast.METHODS, "ridge")])
        for r in rows:
            self.assertEqual(r["dataset"], "yeast")
            self.assertEqual(int(r["auc_labels"]), 14)
            for key in ("acc", "auc", "additive_acc", "additive_auc"):
                self.assertTrue(0 <= float(r[key]) <= 1)
