"""Check pooled color features, test isolation and score accounting."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.special import expit, logit

from experiments import RESULTS
from experiments.evaluate import split
from experiments.scene.scene_color import SceneColor, LogisticOffset
from experiments.scene.scene_color_study import DEVELOPMENT, partitions
from experiments.scene.scene_crossfit import CrossScene


class ColorTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(777)
        self.x = self.rng.normal(size=(83, 634))
        self.y = self.rng.integers(0, 2, (83, 4)).astype(float)

    def test_logistic_stationarity(self):
        z = [self.rng.normal(size=self.y.shape) for _ in range(2)]
        anchor = LogisticOffset.fit(z, self.y)
        for i, coef in enumerate(anchor.coef[:, :, 0]):
            a = np.column_stack((np.ones(len(self.y)), z[0][:, i], z[1][:, i]))
            prior = [logit(self.y[:, i].mean()), 0., 0.]
            grad = a.T @ (expit(a @ coef) - self.y[:, i])
            assert_allclose(grad + [1., 100., 100.]*(coef-prior), 0., atol=1.e-10)
        self.y[:, 1] = 1.
        assert_array_equal(LogisticOffset.fit(z, self.y)(z)[:, 1], 0.)
        with self.assertRaises(ValueError):
            LogisticOffset.fit(z, self.y, 0.)

    def test_no_validation_leak_in_prefix(self):
        x, y = self.x, self.y
        a = SceneColor(x[:48], y[:48], x[48:70], y[48:70])
        b = SceneColor(x[:48], y[:48], 10*x[48:70], 1.-y[48:70])
        for u, v in zip(a.prefix.training_views, b.prefix.training_views, strict=True):
            assert_allclose(u, v, atol=1.e-11)
        for u, v in zip(a.prefix.transform(x[70:]), b.prefix.transform(x[70:]), strict=True):
            assert_allclose(u, v, atol=1.e-11)
        for u, v in zip(a.prefix.transform(x[48:70]), a.selection_views, strict=True):
            assert_allclose(u, v[48:], atol=2.e-5)
        with self.assertRaises(ValueError):
            b.predict_pairs({"other": a.fit_pair("ridge")}, x[70:])

    def test_individual_and_shared_scoring(self):
        x, y = self.x, self.y
        path = SceneColor(x[:48], y[:48], x[48:70], y[48:70])
        pairs = {"old": path.reference.fit_pair("ridge"),
                 "logistic": path.fit_pair("MSTF"),
                 "color": path.fit_pair("vMSTF", logistic=False)}
        predictions = path.predict_pairs(pairs, x[70:], batch_size=7)
        for key, models in pairs.items():
            for stage, model in enumerate(models):
                assert_allclose(model.predict(x[70:], 4), predictions[key][stage], atol=1.e-4)
                self.assertEqual(model.selection["fitted_rows"], (48, 70)[stage])
                self.assertEqual(model.selection["reg"], models[0].selection["reg"])
        with self.assertRaises(ValueError):
            path.fit_pair("other")
        with self.assertRaises(ValueError):
            path.predict_pairs(pairs, x[70:], batch_size=0)

    def test_whole_block_deletion(self):
        x, y = self.x[:72].reshape(3, 24, -1), self.y[:72].reshape(3, 24, -1)
        changed = y.copy()
        changed[1] = 1.-changed[1]
        a = CrossScene(x, y, batch_size=10)
        b = CrossScene(x, changed, batch_size=10)
        views = a.transform(self.x[72:], batch_size=8)
        for j in range(2):
            assert_allclose(a.views[j][24:48], b.views[j][24:48], atol=1.e-12)
            self.assertGreater(np.max(np.abs(a.views[j][:24]-b.views[j][:24])), .01)
            manual = np.mean([m.transform(x[1])[j] for m in (a.maps[0], a.maps[2])], axis=0)
            assert_allclose(a.views[j][24:48], manual, atol=2.e-5)
            assert_allclose(views[j], np.mean([m.transform(self.x[72:])[j]
                                                for m in a.maps], axis=0), atol=2.e-5)
        for method in ("MSTF", "vMSTF", "ridge"):
            out = a.fit(method).predict(views)
            self.assertEqual(out.shape, (11, 4))
            self.assertTrue(np.isfinite(out).all())
        with self.assertRaises(ValueError):
            CrossScene(x[:1], y[:1])
        with self.assertRaises(ValueError):
            a.transform(self.x, batch_size=-1)

    def test_no_overlap_in_final_evaluation(self):
        tr, va, te = partitions()
        self.assertEqual((tr.shape, va.shape, te.shape), ((8, 1200), (8, 400), (8, 400)))
        self.assertEqual(len(np.unique(np.hstack((tr, va, te)))), 16000)
        for seed in DEVELOPMENT:
            a, b, _ = split(16404, seed, 2000)
            self.assertFalse(np.isin(te, np.r_[a, b]).any())

    def test_archive_consistency(self):
        def read(name):
            with (RESULTS / name).open() as f:
                return list(csv.DictReader(f))

        results = read("scene_color.csv")
        bigger = read("scene_budgets.csv")
        self.assertEqual(len(results), 8*3*3*2)
        self.assertEqual(len(bigger), 8*3*3*4)
        keys = ("block", "method", "mode", "fitted")
        index = {tuple(row[k] for k in keys): row for row in results}
        self.assertEqual(len(index), len(results))
        self.assertEqual(len({tuple(r[k] for k in keys) for r in bigger}), len(bigger))
        for r in results + bigger:
            self.assertEqual(int(r["labels"]), 15)
            self.assertAlmostEqual(float(r["acc"]), 1-(int(r["fn"])+int(r["fp"]))/6000)
        for r in bigger:
            self.assertEqual(int(r["fitted"]), int(r["members"])*1600)
            if r["members"] == "1":
                original = index[tuple(r[k] for k in keys)]
                self.assertEqual((r["acc"], r["auc"]), (original["acc"], original["auc"]))
