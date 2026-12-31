"""Small numerical tests for learned color weights. No Scene archive required."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.scene.scene_stack import SceneStack, Stack
from experiments.scene.scene_stack_study import BASELINE, best, screen


class StackTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(8223)
        self.x = rng.normal(size=(83, 634))
        self.y = rng.integers(0, 2, size=(83, 4)).astype(float)
        self.f = rng.normal(size=(4, 83, 4))

    def model(self):
        return SceneStack(self.x[:48], self.y[:48], self.x[48:70], self.y[48:70])

    def test_normal_equations(self):
        y, f = self.y, self.f
        y[:, 0] = 1.
        model = Stack.fit(f, y, .1)
        for j in range(y.shape[1]):
            a = f[[0, 2, 3, 1], :, j].T
            t = (y[:, j]-y[:, j].mean())/max(.1, y[:, j].std())
            p = np.sqrt(.1*len(y)*np.diag([1., 2., 2., .5]))
            sol = np.linalg.lstsq(np.vstack((a, p)), np.r_[t, np.zeros(4)], rcond=None)[0]
            assert_allclose(model.weights[:, j], sol[:3], atol=1.e-12)
        left, right = model(f)
        assert_array_equal(left[:, 0], 0.)
        assert_allclose(left[:, 1:].std(0), 1.)
        assert_array_equal(right, f[1])

    def test_fixed_control(self):
        model = self.model()
        fixed = model.fit_pair("ridge", recipe=BASELINE)
        prior = model.path.fit_pair("ridge", logistic=True)
        for new, old in zip(fixed, prior, strict=True):
            assert_allclose(new.predict(self.x[70:]), old.predict(self.x[70:]),
                            atol=1.e-11)
        z = Stack.fit([a[:48] for a in model.dev], self.y[:48], None)(model.dev)
        for lhs, rhs in zip(z, model.path.selection_views, strict=True):
            assert_allclose(lhs, rhs, atol=1.e-5)

    def test_separate_prefix_and_refit(self):
        first = self.model()
        self.y[48:70] = 1.-self.y[48:70]
        self.x[48:70] *= 3.
        other = self.model()
        a, b = first.fit_pair("ridge", recipe=(.1, None, 1.))
        c, d = other.fit_pair("ridge", recipe=(.1, None, 1.))
        # Validation can affect head selection and refitting, never prefix weights.
        assert_allclose(a.mapping.stack.weights, c.mapping.stack.weights, atol=1.e-13)
        self.assertGreater(np.max(abs(b.mapping.stack.weights-d.mapping.stack.weights)), .01)
        for method in ("MSTF", "vMSTF", "ridge"):
            selected, final = first.fit_pair(method)
            self.assertEqual(selected.selection["reg"], final.selection["reg"])
            self.assertEqual((selected.selection["fitted_rows"], final.selection["fitted_rows"]),
                             (48, 70))
            p = final.predict(self.x[70:], batch_size=3)
            assert_allclose(p, final.predict(self.x[70:]), atol=1.e-4)

    def test_validation_screen(self):
        m = self.model()
        rows = list(screen(0, m.dev, self.y[:48], self.y[48:70]))
        self.assertEqual(len(rows), 60)
        self.assertIsNone(best(rows, adaptive=False)[0])
        self.assertGreater(best(rows, adaptive=True)[0], 0.)

    def test_malformed_inputs(self):
        for invalid in (np.inf, np.nan, -.1, 0.):
            with self.assertRaises(ValueError):
                Stack.fit(self.f, self.y, invalid)
        with self.assertRaises(ValueError):
            Stack.fit(self.f[:3], self.y, 1.)
        self.f[0, 0, 2] = np.nan
        with self.assertRaises(ValueError):
            Stack.fit(self.f, self.y, 1.)


if __name__ == "__main__":
    unittest.main()
