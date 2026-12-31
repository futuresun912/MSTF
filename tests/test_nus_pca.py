"""Projection parity, train/query boundaries and Scene data audit."""
import csv
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments import RESULTS
from experiments.evaluate import features
from experiments.data.nus_pca import NUSPCA, Projection, _views
from experiments.scene.scene_audit import decisions, errors, membership


class TestNUSPCA(unittest.TestCase):
    def test_raw_and_mapped_match_sample_space(self):
        x = np.random.default_rng(72).normal(size=(390, 634))
        tr = np.arange(17, 381)
        for mapped in (True, False):
            old = features("nus-scene", x, tr, mapped, gram_pca=True)
            new = features("nus-scene", x, tr, mapped)
            for a, b in zip(old, new, strict=True):
                assert_allclose(b*np.sign((a[tr]*b[tr]).sum(0)), a, atol=2.e-10)
                assert_allclose(b[tr].mean(0), 0., atol=1.e-12)
                assert_allclose(b[tr].std(), .05, atol=1.e-12)

    def test_train_statistics_and_batching(self):
        x = np.random.default_rng(31).normal(size=(115, 634))
        for mode in ("raw", "robust", "trim", "spatial"):
            train = x[:90].copy()
            model = NUSPCA.fit(train, mode=mode, width=9)
            first = model.transform(x[90:100])
            train[:] = 0.
            rest = x[90:].copy()
            rest[10:] *= 1.e6
            for a, b, c in zip(first, model.transform(rest), model.transform(rest[:0]), strict=True):
                assert_allclose(a, b[:10], atol=1.e-12)
                self.assertEqual(c.shape, (0, 9))
            for projection in model.projections:
                self.assertTrue(0 < projection.variance_fraction <= 1.)

    def test_trim_only_discards_the_five_block_ends(self):
        x = np.arange(634).reshape(1, -1)
        a, b = _views(x, ("trim",))
        self.assertEqual((a.size, b.size), (278, 351))
        assert_array_equal(np.hstack([a, b]), np.delete(x, [63, 207, 280, 408, 633], axis=1))

    def test_bad_inputs(self):
        x = np.random.default_rng(1).normal(size=(50, 634))
        for z in (x[:1], x[:, :-1], x*np.inf, x*0):
            with self.assertRaises(ValueError):
                NUSPCA.fit(z)
        with self.assertRaises(ValueError):
            NUSPCA.fit(x, mode="test")
        with self.assertRaises(ValueError):
            Projection.fit(x, 50)
        with self.assertRaises(ValueError):
            Projection.fit(x[:, :10], 6).transform(x)

    def test_membership_order_and_boundary(self):
        y = np.zeros((40, 3))
        y[:2, 1] = y[4:6, 2] = y[4, 0] = 1
        rows, take, keep = membership(y, ["a", "b", "c"])
        assert_array_equal(take, [False, True, True])
        assert_array_equal(np.flatnonzero(keep), [0, 1, 4, 5])
        self.assertEqual(rows[0]["positive_in_pool"], 1)
        y[4, 0] = -1
        with self.assertRaises(ValueError):
            membership(y, ["a", "b", "c"])

    def test_ties_and_majority(self):
        y = np.tile([[0], [1], [1]], (1, 15))
        row = next(errors(0, "baseline", np.full(15, .25), y, np.full(y.shape, .5)))
        self.assertEqual((row["auc"], row["majority_errors"], row["tp"], row["fp"]),
                         (.5, 2, 2, 1))

    def test_rate_uses_only_training_inputs(self):
        p = [[.1, .5], [.3, .95]]
        assert_array_equal(decisions(p), [[0, 1], [0, 1]])
        assert_array_equal(decisions(p, [.1, .7]), [[1, 0], [1, 1]])
        for rate in ([1., .5], [.1], [np.nan, .4], [0., .1]):
            with self.assertRaises(ValueError):
                decisions(p, rate)

    def test_archived_errors_match_joint_refits(self):
        def read(name):
            with (RESULTS / name).open() as f:
                return list(csv.DictReader(f))

        labels = read("scene_errors.csv")
        self.assertEqual(len(labels), 8*2*15)
        refs = [r for r in read("scene_refit.csv") if r["fitted"] == "1600" and r["method"] != "ridge"]
        self.assertEqual(len(refs), 16)
        for ref in refs:
            part = [r for r in labels if (r["block"], r["method"]) == (ref["block"], ref["method"])]
            self.assertEqual(len({r["label"] for r in part}), 15)
            for key in ("tp", "fp", "fn", "positives"):
                self.assertEqual(sum(int(r[key]) for r in part), int(ref[key]))
            for key in ("acc", "auc"):
                self.assertAlmostEqual(np.mean([float(r[key]) for r in part]), float(ref[key]), 12)
