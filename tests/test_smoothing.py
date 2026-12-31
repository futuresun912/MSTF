"""Deletion, chunk boundaries and supervision in the optional Yeast map."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import softmax

from experiments import RESULTS, smoothing
from experiments.refine import GRIDS, run


class SmoothingTests(unittest.TestCase):
    def test_matches_explicit_deletion_and_excludes_own_label(self):
        rng = np.random.default_rng(800)
        x = rng.normal(size=(19, 7))
        x[3] = 0.
        x[7] = x[2]
        yt = rng.normal(size=(11, 3))
        unit = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.e-8)
        expected = []
        for i, query in enumerate(unit):
            keep = np.arange(len(yt)) != i
            weights = softmax(smoothing.BETA * (unit[:len(yt)][keep] @ query))
            expected.append(weights @ yt[keep])
        for block in (1, 4, 11, 100):
            actual = smoothing.smooth(x, yt, block_size=block)
            assert_allclose(actual, expected, atol=2.e-14)
        yt[9] += 100
        assert_allclose(smoothing.smooth(x, yt, block_size=4)[9], expected[9], atol=2.e-14)

    def test_training_statistics_exclude_queries(self):
        rng = np.random.default_rng(801)
        x = rng.normal(size=(16, 103))
        yt = rng.integers(0, 2, size=(9, 5))
        yt[:, 1] = 1
        train = np.arange(len(yt))
        first = smoothing.cosine_views(x, train, yt)
        x[11:] = 0.
        second = smoothing.cosine_views(x, train, yt)
        for a, b in zip(first, second):
            assert_array_equal(a[:11], b[:11])
            assert_allclose(a[train].mean(0), 0., atol=1.e-9)
            self.assertTrue(np.isfinite(a).all())

    def test_edge_cases(self):
        x = np.zeros((3, 103))
        yt = np.array([[1.], [0.]])
        assert_allclose(smoothing.smooth(x, yt, block_size=1), [[0.], [1.], [.5]])
        with self.assertRaises(ValueError):
            smoothing.cosine_views(x, [1, 0], yt)
        for bad in (dict(beta=0), dict(beta=np.nan), dict(block_size=0)):
            with self.assertRaises(ValueError):
                smoothing.smooth(x, yt, **bad)
        for y in (yt[:1], np.vstack([yt, yt]), yt * np.nan):
            with self.assertRaises(ValueError):
                smoothing.smooth(x, y)

    def test_mapper_receives_only_training_labels(self):
        rng = np.random.default_rng(802)
        x = rng.normal(size=(100, 103))
        y = rng.integers(0, 2, size=(100, 3)).astype(float)
        tr, _, te = smoothing.split(len(y), 1)
        calls = []

        def mapper(raw, train, target):
            calls.append(len(target))
            assert_array_equal(target, y[tr])
            return smoothing.cosine_views(raw, train, target)

        def settings():
            return [(r["method"], r["scale"], r["reg"], r["alpha"], r["val_acc"], r["val_auc"])
                    for r in run("yeast", x, y, 1, cached=True, mapper=mapper)]

        initial = settings()
        y[te] = 1 - y[te]
        self.assertEqual(initial, settings())
        self.assertEqual(calls, [60, 60])

    def test_paired_archive(self):
        with (RESULTS / "smoothing.csv").open(newline="") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(smoothing.SEEDS)*len(smoothing.MAPS)*len(GRIDS))
        for seed in smoothing.SEEDS:
            for name in smoothing.MAPS:
                group = [r for r in rows if int(r["seed"]) == seed and r["mapping"] == name]
                self.assertCountEqual([r["method"] for r in group], GRIDS.keys())
                self.assertEqual(len({r["total_cpu_s"] for r in group}), 1)
                for row in group:
                    self.assertTrue(0 < float(row["map_cpu_s"]) < float(row["total_cpu_s"]))
                    self.assertTrue(all(0 <= float(row[k]) <= 1 for k in
                                        ("acc", "auc", "additive_acc", "additive_auc")))
