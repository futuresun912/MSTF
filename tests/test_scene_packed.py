"""Check recombined kernels, deployment numerics and end-to-end scores."""
import unittest

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from experiments.scene.scene_color import SceneColor
from experiments.scene.scene_geometry_predict import _fields
from experiments.scene.scene_packed import PackedColor, _Field, pack_color, pack_stack


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(22123)
        x = rng.normal(size=(95, 634))
        x[:, :281] = .01*np.maximum(x[:, :281], 0.)
        y = rng.integers(0, 2, size=(95, 5)).astype(float)
        y[:, -1] = 1.
        cls.path = SceneColor(x[:48], y[:48], x[48:73], y[48:73])
        cls.x, cls.y, cls.query = x, y, x[73:]

    def test_log_kernels(self):
        for field, (raw, _) in zip(self.path.full.base.fields, _fields(self.query), strict=True):
            packed = _Field(field)
            self.assertIsNone(packed.stats.train)
            assert_allclose(packed.gram(raw), field.gram(raw), rtol=2.e-5, atol=2.e-6)

    def test_color_reuse(self):
        for mapping in (self.path.prefix, self.path.full):
            packed = PackedColor(mapping)
            self.assertIsNone(packed.fields[2])
            queries = np.vstack((self.query, self.x[:4], self.query))
            assert_allclose(packed.transform(queries), mapping.transform(queries),
                            rtol=1.e-4, atol=5.e-5)
            assert_array_equal(np.asarray(packed.transform(queries))[:, :, -1], 0.)

    def test_independent_fields(self):
        x, y = self.x, self.y
        model = SceneColor(x[:48], y[:48], x[48:73], y[48:73]).full
        model.extra.fields[0].center[0] += .01
        packed = PackedColor(model)
        self.assertIsNotNone(packed.fields[2])
        assert_allclose(packed.transform(self.query), model.transform(self.query), atol=5.e-5)

    def test_end_to_end(self):
        q = self.query[::-1]
        for method, logistic in (("MSTF", True), ("vMSTF", False), ("ridge", True)):
            for model in self.path.fit_pair(method, seed=37, logistic=logistic):
                baseline = model.predict(q)
                packed = pack_color(model)
                self.assertEqual(model.selection, packed.selection)
                assert_allclose(packed.predict(q, 5), baseline, atol=3.e-5)
                assert_allclose(packed.predict(q[:1]), baseline[:1], atol=3.e-5)
                assert_array_equal(model.predict(q), baseline)

    def test_constant_field(self):
        x, y = self.x.copy(), self.y
        x[:, :64] = 0.
        mapping = SceneColor(x[:48], y[:48], x[48:73], y[48:73]).full
        packed = PackedColor(mapping)
        assert_allclose(packed.transform(x[73:]), mapping.transform(x[73:]), atol=5.e-5)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            PackedColor(self.path.reference.full)
        packed = PackedColor(self.path.full)
        for bad in (self.query[:, :-1], self.query[:0], self.query*1j, self.query*np.nan):
            with self.assertRaises(ValueError):
                packed.transform(bad)

    def test_fitted_stack(self):
        from experiments.scene.scene_stack import SceneStack

        x, y = self.x, self.y
        path = SceneStack(x[:48], y[:48], x[48:73], y[48:73])
        for model in path.fit_pair("ridge", recipe=(.1, 100., 1.15)):
            packed = pack_stack(model)
            assert_allclose(packed.predict(self.query), model.predict(self.query), atol=3.e-5)
            with self.assertRaises(ValueError):
                pack_color(model)
        with self.assertRaises(ValueError):
            pack_stack(self.path.fit_pair("ridge")[0])
