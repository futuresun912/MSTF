"""Fused Gaussian projection for frozen SceneColor models."""
from copy import copy

import numpy as np

from experiments.scene.scene_color import _ColorMap, color_blocks
from experiments.scene.scene_geometry_predict import _fields, ScenePredictor


class _Field:
    """Compute negative squared distances divided by bandwidth in one GEMM."""
    def __init__(self, field, *, edges_only=False):
        self.stats = copy(field)
        self.stats.train = self.stats.norm = None
        train, norm = field.train, field.norm
        if edges_only:
            self.stats.center = field.center[208:].copy()
            self.stats.origin = field.origin[208:].copy()
            train = train[:, 208:]
            norm = np.einsum("ij,ij->i", train, train)
        n, d = train.shape
        w = 1. / float(field.width)
        self.rows = np.empty((n, d+2), np.float32)
        np.multiply(train, 2.*w, out=self.rows[:, :-2])
        self.rows[:, -2] = -w*norm
        self.rows[:, -1] = -w
        if not np.isfinite(self.rows).all():
            raise ValueError("Nonfinite transformed training descriptors")

    def log_kernel(self, raw):
        z = self.stats._transform(raw)
        a = np.empty((len(z), z.shape[1]+2), np.float32)
        a[:, :-2] = z
        a[:, -2] = 1.
        a[:, -1] = np.einsum("ij,ij->i", z, z)
        k = a @ self.rows.T
        return np.minimum(k, 0., out=k)

    def gram(self, raw):
        k = self.log_kernel(raw)
        return np.exp(k, out=k)


def _texture(grams):
    """Consume fresh matrices in the order of scene_geometry_predict._pairs."""
    texture = None
    for _ in range(3):
        a, b = next(grams), next(grams)
        a *= .5
        b *= .5
        a += b
        if texture is None:
            texture = a
        else:
            texture += a
        del a, b
    profile = next(grams)
    for _ in range(7):
        profile += next(grams)
    texture /= 3.
    profile /= 8.
    texture += profile
    texture *= .5
    return np.square(texture, out=texture)


def _common_colors(fields, extras):
    """Only reuse transformed columns when every fitted statistic agrees."""
    for attr in ("train", "center", "origin"):
        color = np.concatenate([getattr(f, attr) for f in extras], axis=-1)
        for i in (0, 2):
            if not np.array_equal(getattr(fields[i], attr)[..., :208], color):
                return False
    return True


class PackedColor:
    """Project one SceneColor batch with the original heads and calibrations.

    Log histogram coordinates occur in both pooled and separate kernels.
    Reuse their squared distances before exponentiation. Numerical ordering
    changes, so predictions arbitrarily close to a boundary may differ.
    """
    def __init__(self, mapping, *, stack=None):
        if not isinstance(mapping, _ColorMap):
            raise ValueError("Expected a fitted SceneColor mapping")
        fields, extras = mapping.base.fields, mapping.extra.fields
        reuse = _common_colors(fields, extras)
        self.fields = [None if reuse and i == 2 else _Field(f, edges_only=reuse and i == 0)
                       for i, f in enumerate(fields)]
        self.extra = [_Field(f) for f in extras]
        self.stack = stack
        self.heads = mapping.base.maps
        self.color_heads = mapping.extra.maps
        self.center, self.scale = mapping.center, mapping.scale
        self.ratios = [float(f.width / fields[2].width) for f in extras]
        self.ratio = float(fields[2].width / fields[0].width)

    def _colors(self, raw, blocks):
        scores = []
        pooled = None
        reuse = self.fields[2] is None
        for field, x, head, weight in zip(self.extra, blocks, self.color_heads,
                                          self.ratios, strict=True):
            k = field.log_kernel(x)
            if reuse:
                if pooled is None:
                    pooled = weight*k
                else:
                    pooled += weight*k
            np.exp(k, out=k)
            scores.append(head.transform(np.square(k, out=k)))
            del k
        if reuse:
            left = self.fields[0].log_kernel(raw[0][:, 208:])
            left += self.ratio*pooled
            np.exp(left, out=left)
            np.exp(pooled, out=pooled)
        else:
            left = self.fields[0].gram(raw[0])
            pooled = self.fields[2].gram(raw[2])
        left *= .5
        left += .25*self.fields[1].gram(raw[1])
        left += .125*pooled
        left += .125*self.fields[3].gram(raw[3])
        main = self.heads[0].transform(np.square(left, out=left))
        if self.stack is not None:
            return main, scores
        return (.5*main + .25*(scores[0]+scores[1]) - self.center)/self.scale

    def transform(self, x):
        """Transform one batch. Use ScenePredictor.predict to limit batch size."""
        blocks = color_blocks(x)
        raw = (v for v, _ in _fields(x))
        a = self._colors([next(raw) for _ in range(4)], blocks)
        grams = (f.gram(z) for f, z in zip(self.fields[4:], raw, strict=True))
        b = self.heads[1].transform(_texture(grams))
        if self.stack is not None:
            main, scores = a
            return self.stack([main, b, *scores])
        return [a, b]


def pack_color(model):
    """Return a deployment copy of one fitted SceneColor predictor."""
    return ScenePredictor(PackedColor(model.mapping), model._score, model.selection.copy())


def pack_stack(model):
    """Preserve a fitted SceneStack model's learned color mixture."""
    from experiments.scene.scene_stack import _Mapper

    if not isinstance(model.mapping, _Mapper):
        raise ValueError("Expected a fitted SceneStack predictor")
    mapping = PackedColor(model.mapping.source, stack=model.mapping.stack)
    return ScenePredictor(mapping, model._score, model.selection.copy())
