"""Protect predictions and validation metrics from silent numerical errors."""
import unittest

import numpy as np
from numpy.testing import assert_allclose

from experiments.evaluate import scores
from experiments.scene.scene_color import SceneColor
from experiments.scene.scene_crossfit import CrossScene
from mstf import fit_mstf


class NumericalSafetyTests(unittest.TestCase):
    def test_narrow_integer_batch_sizes(self):
        rng = np.random.default_rng(19039)
        groups = [([rng.normal(size=(18, d)) for d in (3, 4)], rng.normal(size=(18, 2)))]
        fitted = fit_mstf(groups, ranks=(2, 2), max_iter=3)
        dual = fit_mstf(groups, ranks=(2, 2), max_iter=3, solver="dual")
        # The final partial slice ends beyond the range of the batch dtype.
        for n, size in ((130, np.int8(24)), (259, np.uint8(32))):
            xs = [rng.normal(size=(n, d)) for d in (3, 4)]
            tasks = [np.stack((x, -x)) for x in xs]
            with np.errstate(over="raise"):
                assert_allclose(fitted.predict_tasks(tasks, batch_size=size),
                                fitted.predict_tasks(tasks), atol=1.e-12)
                assert_allclose(dual.predict(xs, batch_size=size), dual.predict(xs), atol=1.e-12)

    def test_scene_final_partial_batch(self):
        rng = np.random.default_rng(19040)
        x = rng.normal(size=(48, 634))
        y = rng.integers(2, size=(48, 3)).astype(float)
        query = rng.normal(size=(130, 634))
        color = SceneColor(x[:32], y[:32], x[32:], y[32:])
        cross = CrossScene(x.reshape(2, 24, -1), y.reshape(2, 24, -1))
        short = np.int8(24)
        with np.errstate(over="raise"):
            for path in (color.reference, color):
                pair = path.fit_pair("ridge")
                expected = path.predict_pairs({"ridge": pair}, query, batch_size=24)["ridge"]
                actual = path.predict_pairs({"ridge": pair}, query, batch_size=short)["ridge"]
                assert_allclose(actual, expected)
                assert_allclose(pair[0].predict(query, short), pair[0].predict(query, 24))
            assert_allclose(cross.transform(query, batch_size=short),
                            cross.transform(query, batch_size=24))

    def test_finite_views_overflow_normal_equations(self):
        # The product design is finite. Squaring its entries overflows.
        init = [np.eye(2)]*2
        for n in (2, 8):  # sample and feature space, respectively
            views = [np.full((n, 1), 1.e80)]*2
            with np.errstate(over="ignore", invalid="ignore"):
                with self.assertRaisesRegex(ArithmeticError, "ridge system"):
                    fit_mstf([(views, np.ones(n))], ranks=(2, 2), init=init, max_iter=1)

    def test_residual_overflow_cannot_enter_history(self):
        # Zero factors leave a finite ridge system but an infinite squared loss.
        views = [np.zeros((4, 1))]*2
        init = [np.zeros((2, 1))]*2
        with np.errstate(over="ignore"):
            with self.assertRaisesRegex(ArithmeticError, "ALS objective"):
                fit_mstf([(views, np.full(4, 1.e200))], ranks=(1, 1), init=init, max_iter=1)

    def test_invalid_scores_do_not_enter_selection(self):
        y = np.array([[0, 1], [1, 0]])
        for p in (y[:, :1], y.astype(complex), [[0, 1], [np.nan, 0]],
                  [[0, 1], [np.inf, 0]], [[-np.inf, 1], [1, 0]]):
            with self.assertRaises(ValueError):
                scores(y, p)
        with self.assertRaises(ValueError):
            scores(2*y, y)
        # Rank ties retain half credit. Count positives in integer precision.
        labels = np.repeat([0., 1.], 512).astype(np.float16)
        with np.errstate(over="raise"):
            self.assertEqual(scores(labels, labels), (1., 1., 1))
            self.assertEqual(scores(labels, np.zeros_like(labels)), (.5, .5, 1))
