"""Check kernel storage reuse against direct distances and dense regression."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.distance import cdist

from experiments.refine import kernel_scores, map_views, radial
from mstf.aligned import deleted_kernel_scores


class KernelSpeedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(170)
        self.x = rng.normal(size=(61, 103))
        self.x[11] = 0.
        self.x[24] = self.x[3]
        self.y = rng.integers(2, size=(61, 4)).astype(float)
        self.order = rng.permutation(len(self.x))

    def test_median_partition_does_not_rearrange_kernel(self):
        x = self.x[:, :5]
        for tr in (slice(2, 45, 2), np.arange(33), self.order[:37], self.order[:41].tolist()):
            dist = cdist(x, x[tr], "sqeuclidean")
            expected = np.exp(-6. * dist / np.median(dist[tr]))
            assert_allclose(radial(x, tr, "raw", 6.), expected, atol=1.e-13)

    def test_prefix_and_nonprefix_including_no_queries(self):
        for tr in (np.arange(37), np.arange(61), self.order[:41]):
            k = radial(self.x, tr, "unit", 6.)
            saved = k.copy()
            k.flags.writeable = False
            y = self.y[tr]
            scores, coef, offset = deleted_kernel_scores(k, tr, y, 2., return_fit=True)
            assert_allclose(scores, kernel_scores(k, tr, y, 2.), atol=1.e-12)
            query = np.setdiff1d(np.arange(len(k)), tr)
            assert_allclose(scores[query], k[query] @ coef + offset, atol=1.e-12)
            assert_array_equal(k, saved)
            y[2] += 10
            changed = deleted_kernel_scores(k, tr, y, 2.)
            assert_allclose(changed[tr[2]], scores[tr[2]], atol=1.e-12)

    def test_both_view_mixtures_use_float64_accumulators(self):
        for dtype in (np.float32, np.float64):
            x = np.asfortranarray(self.x, dtype=dtype)
            saved = x.copy()
            tr = self.order[:38]
            y = self.y[tr]
            views = map_views("yeast", x, tr, y, cached=True)
            for view, block in zip(views, np.split(x, [79], axis=1)):
                k = np.zeros((len(x), len(tr)))
                for transform in ("raw", "unit"):
                    k += radial(block, tr, transform, 6.)
                p = deleted_kernel_scores(k*.5, tr, y, 2.)
                expected = (p - p[tr].mean(0)) / p[tr].std(0).clip(min=1.e-6)
                assert_allclose(view, expected, atol=2.e-12)
            assert_array_equal(x, saved)

    def test_nus_reference_with_shuffled_training_rows(self):
        rng = np.random.default_rng(171)
        x = rng.standard_normal((61, 634))
        tr = self.order[:32]
        y = self.y[tr]
        for name in ("nus-object", "nus-scene"):
            original = map_views(name, x, tr, y)
            updated = map_views(name, x, tr, y, cached=True)
            assert_allclose(updated, original, atol=1.e-11)
