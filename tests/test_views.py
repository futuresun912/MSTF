"""Data pipeline checks that run without the external benchmarks."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix

from experiments.kernel_views import kernel_coordinates
from experiments.six_views import project


class ViewTests(unittest.TestCase):
    def test_gaussian_features_use_training_rows_only(self):
        rng = np.random.default_rng(17)
        x = rng.normal(size=(100, 30))
        train = np.arange(60)
        z = kernel_coordinates([x[:, :20], x[:, 20:]], train, 11)
        x[80:] += 6
        q = kernel_coordinates([x[:, :20], x[:, 20:]], train, 11)
        np.testing.assert_allclose(z[:80], q[:80], atol=1e-9)
        self.assertGreater(np.linalg.norm(z[80:]-q[80:]), 1.)

    def test_six_views_and_unseen_inputs(self):
        rng = np.random.default_rng(40)
        x = rng.normal(size=(100, 30)).astype(np.float32)
        train = np.arange(60)
        target = rng.normal(size=(60, 18))

        def loader(folder, name, i):
            return x if i % 2 else csr_matrix(x)

        with patch('experiments.six_views.load_view', loader):
            large, small = project(None, None, train, target)
            x[80:] *= -1
            check, _ = project(None, None, train, target)
        self.assertEqual(len(large), 6)
        for i, (a, b, c) in enumerate(zip(large, small, check)):
            self.assertEqual(a.shape, (100, 16))
            np.testing.assert_allclose(a[:, i:i+1], b)
            np.testing.assert_allclose(a[:80], c[:80], atol=1.e-6)


if __name__ == '__main__':
    unittest.main()
