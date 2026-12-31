"""Training-only rank search, grouped target indexing and custom initializers."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from mstf.model import Model, fit_mstf
from experiments.synthetic.rank_path import pilot_bases, rank_path, relative_residual
from experiments.synthetic.synthetic import generate


class RankTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(456)
        self.groups = [([rng.normal(size=(n, d)) for d in [4, 6]],
                        rng.normal(size=(n, t))) for n, t in ((16, 1), (24, 2))]

    def test_group_index_and_input_validation(self):
        rng = np.random.default_rng(54)
        model = Model((5, 7), [], rng.normal(size=(35, 3)), [], [])
        a, b = [xs for xs, _ in self.groups]
        groups = [(a, model.predict(a)[:, 0]), (b, model.predict(b)[:, 1:])]
        self.assertAlmostEqual(relative_residual(model, groups), 0.)
        with self.assertRaises(ValueError):
            rank_path(self.groups, widths=(3, 2))
        with self.assertRaises(ValueError):
            rank_path(self.groups, target=-1.)
        with self.assertRaises(ValueError):
            rank_path(self.groups, widths=(2, 7))

    def test_pilot_handoff_and_early_exit(self):
        fs = [u[:, :2] for u in pilot_bases(self.groups)]
        snapshots = [f.copy() for f in fs]
        reference = fit_mstf(self.groups, ranks=(2, 2), init=fs, max_iter=10)
        m, trace = rank_path(self.groups, widths=(2, 3), target=10., max_iter=10)
        self.assertEqual(len(trace), 1)
        assert_allclose(m.weights(), reference.weights(), atol=1.e-12)
        self.assertTrue(np.all(np.diff(m.history) <= 0.))
        for snapshot, f in zip(snapshots, fs):
            assert_array_equal(snapshot, f)
        for bad in ([fs[0]], [fs[0][:, :1], fs[1]], [fs[0]*np.nan, fs[1]]):
            with self.assertRaises(ValueError):
                fit_mstf(self.groups, ranks=(2, 2), init=bad)

    def test_best_residual_and_generator(self):
        m, rows = rank_path(self.groups, widths=(1, 2, 3), warm=False,
                            max_iter=5, target=0.)
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(relative_residual(m, self.groups),
                               min(r["residual"] for r in rows))
        assert_array_equal(generate(21)[1], generate(21, rank=4)[1])
        for k in [4, 5, 6]:
            w = generate(12, rank=k)[1]
            self.assertEqual(np.linalg.matrix_rank(w[:, :, 0]), k)
        with self.assertRaises(ValueError):
            generate(1, rank=0)


if __name__ == "__main__":
    unittest.main()
