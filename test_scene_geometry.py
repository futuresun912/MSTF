"""Direct numerical checks and split-level audits for Scene geometry."""
import csv
from pathlib import Path
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from scene_geometry import (CHOICE, DEVELOPMENT, FRESH, GRIDS, _normalize, _view,
                            calibrate, development, geometry_kernels,
                            geometry_views, histogram_kernel, screen, split,
                            standardize, texture_components, texture_kernel)


class GeometryTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(808)
        self.x = rng.normal(size=(80, 634))
        self.y = rng.integers(0, 2, size=(80, 5), dtype=int).astype(float)
        self.train = self.y[:48]

    def test_contrasts(self):
        t = self.x[:, 281:409]
        a, b, c = texture_components(t)
        assert_allclose(a.mean(2), 0., atol=1e-15)
        assert_allclose(b.mean(1), 0., atol=1e-15)
        h = np.eye(16) - np.ones((16, 16))/16
        v = np.eye(8) - np.ones((8, 8))/8
        assert_allclose(c, h @ t.reshape(-1, 16, 8) @ v, atol=1e-14)
        assert_allclose(_normalize(c).std(1), 1.)
        assert_array_equal(_normalize(np.zeros_like(c)), 0.)

    def test_texture_against_distances(self):
        t = self.x[:, 281:409]
        n = len(self.train)

        def reference(z):
            z = z.reshape(len(t), -1)
            u = (z-z[:n].mean(0))/z[:n].std(0)
            u /= np.sqrt(1 + u*u)
            d = cdist(u, u[:n], metric="sqeuclidean")
            return np.exp(-d/d[:n].mean())

        for compact in (False, True):
            blocks = []
            for v in texture_components(t):
                flat = v.reshape(len(t), -1)
                normed = flat/flat.std(1, keepdims=True)
                if compact:
                    blocks.append(reference(np.hstack((flat, normed))))
                else:
                    blocks.extend((reference(flat), reference(normed)))
            assert_allclose(texture_kernel(t, n, compact), np.mean(blocks, axis=0), atol=1e-6)

    def test_edges_and_rings(self):
        ch, co, ed, _ = np.split(self.x, [64, 208, 281], axis=1)
        n = len(self.train)
        k = histogram_kernel((ch, co, ed), n)
        # Both the full log transform and the other pooled features
        # tolerate permutations of the four rings and opposite edge bins.
        rings = co.reshape(-1, 4, 36)[:, ::-1].reshape(co.shape)
        orient = np.hstack((ed[:, 36:72], ed[:, :36], ed[:, 72:]))
        # Reordering changes cancellation in the float32 dot products.
        assert_allclose(k, histogram_kernel((ch, rings, orient), n), atol=2e-5)

    def test_kernels_and_refitted_deleted_scores(self):
        n = 10
        yt = self.y[:n]
        for k0 in geometry_kernels(self.x[:15], n, True):
            np.testing.assert_allclose(k0[:n], k0[:n].T, atol=1e-6)
            self.assertGreater(np.linalg.eigvalsh(k0[:n]).min(), -1e-5)
            for sharp in (0, 1):
                k = np.square(k0) if sharp else k0
                reg = .85 if sharp else 1.
                expected = []
                for i in range(len(k)):
                    keep = np.flatnonzero(np.arange(n) != i)
                    gram = k[np.ix_(keep, keep)] + reg*np.eye(len(keep))
                    system = np.block([[gram, np.ones((len(keep), 1))],
                                       [np.ones((1, len(keep))), np.zeros((1, 1))]])
                    target = np.vstack((yt[keep], np.zeros((1, yt.shape[1]))))
                    expected.append(np.r_[k[i, keep], 1.] @ np.linalg.solve(system, target))
                z = standardize(np.array(expected), n)
                assert_allclose(_view(k0, yt, sharp), standardize(z + calibrate(z, yt), n),
                                atol=2e-5)

    def test_prefix_fit_ignores_queries(self):
        before = self.x.copy()
        prefix = geometry_views(self.x, self.train)
        assert_array_equal(self.x, before)
        changed = self.x.copy()
        changed[-1] *= 1e4
        for a, b in zip(prefix, geometry_views(changed, self.train), strict=True):
            assert_allclose(a[:-1], b[:-1], atol=1e-8)
            assert_allclose(a[:48].mean(0), 0., atol=1e-10)
            assert_allclose(a[:48].std(0), 1., atol=1e-10)

    def test_no_test_labels_or_features_in_screen(self):
        rows = list(development(self.x, self.y, 5140))
        _, _, q = split(len(self.x), 5140, 2000)
        self.x[q] = self.y[q] = np.nan
        self.assertEqual(rows, list(development(self.x, self.y, 5140)))

    def test_errors_and_constant_rows(self):
        for x, y in [(self.x[:, :-1], self.train), (self.x, self.train[:1]),
                     (self.x, self.train + .5), (self.x[:4], self.train)]:
            with self.assertRaises(ValueError):
                geometry_views(x, y)
        for v in geometry_views(np.ones_like(self.x), np.zeros_like(self.train)):
            assert_array_equal(v, 0.)


class GeometryRecords(unittest.TestCase):
    def test_selection(self):
        best, _ = screen(Path(__file__).with_name("scene_geometry_dev.csv"))
        self.assertEqual(best, CHOICE)
        self.assertTrue(set(DEVELOPMENT).isdisjoint(FRESH))

    def test_coverage(self):
        with Path(__file__).with_name("scene_geometry.csv").open() as f:
            rows = list(csv.DictReader(f))
        expected = {(s, m, a) for s in FRESH for m in ("joint", "geometry") for a in GRIDS}
        pos = {}
        prep = {}
        for row in rows:
            s, m, a = int(row["seed"]), row["pipeline"], row["method"]
            expected.remove((s, m, a))
            self.assertEqual(int(row["auc_labels"]), 15)
            self.assertEqual(float(row["gain"]), CHOICE[-1] if m == "geometry" else 1.05)
            self.assertAlmostEqual(float(row["acc"]),
                                   1-(int(row["fp"])+int(row["fn"]))/6000)
            self.assertGreaterEqual(float(row["val_threshold_envelope"])+1e-12,
                                    float(row["val_acc"]))
            count = int(row["tp"])+int(row["fn"])
            self.assertEqual(pos.setdefault(s, count), count)
            t = float(row["shared_prep_cpu_seconds"])
            self.assertEqual(prep.setdefault((s, m), t), t)
        self.assertFalse(expected)

    def test_replay(self):
        def load(filename):
            with Path(__file__).with_name(filename).open() as f:
                return [{key: value for key, value in row.items() if "cpu" not in key}
                        for row in csv.DictReader(f)]
        self.assertEqual(load("scene_geometry.csv"), load("scene_geometry_replay.csv"))
