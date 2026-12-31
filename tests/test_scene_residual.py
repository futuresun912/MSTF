"""Numerical and split-isolation checks for the Scene residual benchmark."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments import RESULTS
from experiments.refine import GRIDS, additive, scores, split
from experiments.scene.scene_calibration import GAINS, paired_views
from experiments.scene.scene_residual import anchor, candidates, development, scene_views, select


class ResidualTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(3130)
        self.raw = rng.normal(size=(39, 634))
        self.y = rng.integers(2, size=(32, 4)).astype(float)
        self.yt, self.yv = self.y[:24], self.y[24:]

    def test_kernel_reuse(self):
        quick = candidates(self.raw, self.yt)
        full = candidates(self.raw, self.yt, screen=True)
        self.assertEqual(set(quick), {"pooled"})
        self.assertEqual(len(full), 6)
        assert_allclose(full["pooled"], quick["pooled"], atol=1.e-12)
        ref = paired_views(self.raw, self.yt)
        assert_allclose(full["fusion"], ref["fusion"], atol=1.e-11)
        assert_allclose(scene_views(self.raw, self.yt)[0], ref["prior"][0], atol=1.e-11)

    def test_held_out_rows_isolated(self):
        z = scene_views(self.raw, self.yt)
        changed = self.raw.copy()
        changed[-1] *= -1000.
        for a, b in zip(z, scene_views(changed, self.yt)):
            assert_allclose(a[:-1], b[:-1], atol=1.e-11)
        with self.assertRaises(ValueError):
            scene_views(self.raw[:, :-1], self.yt)
        with self.assertRaises(ValueError):
            scene_views(self.raw, self.yt + 1.)

    def test_ridge_matches_direct_centered_penalty(self):
        z = scene_views(self.raw, self.yt)
        design = np.hstack(z)
        y = self.yt
        n, tasks = y.shape
        mu = y.mean(0)
        sd = y.std(0).clip(min=.1)
        x = design[:n]
        for strength in (0., 1.):
            pred, row = select("ridge", z, y, self.yv, 1, strength)
            penalty = n * row["reg"] / row["scale"]**2
            target = (y - mu) / sd
            # In the unscaled design, the ridge penalty is centered on
            # two diagonal blocks with entries strength/4.
            center = np.tile(np.eye(tasks), (2, 1)) * strength / 4.
            coef = np.linalg.solve(x.T @ x + penalty * np.eye(2*tasks),
                                   x.T @ target + penalty * center)
            expected = mu + GAINS["ridge"] * sd * (design @ coef)
            assert_allclose(pred(z), expected, atol=1.e-11)
            val = expected[n:len(self.y)]
            assert_allclose(scores(self.yv, val)[:2], [row["val_acc"], row["val_auc"]])
            assert_allclose(additive(pred, z), expected, atol=1.e-11)
            assert_allclose(strength * anchor(z), design @ center)

    def test_selection_ignores_test_features(self):
        base = scene_views(self.raw, self.yt)
        smaller = [a[:len(self.y)] for a in base]
        for method in GRIDS:
            full, row = select(method, base, self.yt, self.yv, 7, 1.)
            short, reduced = select(method, smaller, self.yt, self.yv, 7, 1.)
            for key in ("scale", "alpha", "reg", "val_auc", "val_acc"):
                self.assertEqual(row[key], reduced[key])
            assert_allclose(full(base), short(base), atol=1.e-11)

    def test_screen_ignores_test_features_and_labels(self):
        raw = self.raw[:len(self.y)].copy()
        y = self.y.copy()
        _, _, test = split(len(y), 13, 2000)
        expected = list(development(raw, y, 13))
        raw[test] = np.nan
        y[test] = np.nan
        self.assertEqual(expected, list(development(raw, y, 13)))


class ArchiveTests(unittest.TestCase):
    def test_seed_pairs(self):
        path = (RESULTS / "scene_residual.csv")
        with path.open() as file:
            rows = list(csv.DictReader(file))
        expected = {(seed, method, strength)
                    for seed in (*range(5), *range(60, 65), *range(100, 105))
                    for method in GRIDS for strength in (0., 1.)}
        actual = {(int(r["seed"]), r["method"], float(r["strength"])) for r in rows}
        self.assertEqual(expected, actual)
        self.assertEqual(len(rows), len(expected))
        for r in rows:
            self.assertEqual(int(r["auc_labels"]), 15)
            if r["method"] == "ridge":
                for metric in ("acc", "auc"):
                    self.assertEqual(r[metric], r["additive_" + metric])

    def test_validation_screen(self):
        path = (RESULTS / "scene_residual_dev.csv")
        with path.open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 4 * 36)
        self.assertFalse({"acc", "auc"} & rows[0].keys())
        totals = {}
        for r in rows:
            key = (r["view"], r["mapped"], float(r["strength"]))
            totals.setdefault(key, []).append(float(r["val_acc"]) + float(r["val_auc"]))
        self.assertEqual(len(totals), 36)
        self.assertTrue(all(len(v) == 4 for v in totals.values()))
        self.assertEqual(max(totals, key=lambda k: sum(totals[k])), ("pooled", "True", 1.))

    def test_fresh_cohort(self):
        path = (RESULTS / "scene_residual_fresh.csv")
        with path.open() as file:
            rows = list(csv.DictReader(file))
        keys = {(int(r["seed"]), r["pipeline"], r["method"]) for r in rows}
        expected = {(s, p, m) for s in range(200, 205)
                    for p in ("prior", "residual") for m in GRIDS}
        self.assertEqual(keys, expected)
        self.assertEqual(len(rows), len(expected))
        self.assertTrue(all(int(r["auc_labels"]) == 15 for r in rows))


if __name__ == "__main__":
    unittest.main()
