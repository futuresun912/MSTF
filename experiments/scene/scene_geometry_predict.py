"""Reusable raw-descriptor prediction with the frozen Scene geometry recipe."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from mstf.aligned import deleted_kernel_scores
from experiments.scene.scene_contrast import calibrate
from experiments.scene.scene_fusion import _blocks
from experiments.scene.scene_geometry import (CHOICE, GRIDS, _flatten, _normalize, histogram_blocks,
                            profile_groups, select_residual, slopes, texture_components)


def _fields(x):
    """Stream raw fields in the same order for training and prediction."""
    first, (wt, cm, *_) = _blocks(np.asarray(x, dtype=np.float32))
    color, edges, orient, contrast = histogram_blocks(first)
    yield np.hstack((color, edges)), True
    yield orient, False
    yield color, True
    yield contrast, False
    for z in texture_components(wt):
        yield _flatten(z), False
        yield _normalize(z), False
    for group in profile_groups(cm):
        for z in group:
            yield _flatten(z), False


def _pairs(blocks):
    """Retain the original summation order, including the texture pairs."""
    k = .5*next(blocks)
    k += .25*next(blocks)
    k += .125*next(blocks)
    k += .125*next(blocks)
    yield k
    texture = np.zeros_like(k)
    for _ in range(3):
        texture += .5*next(blocks) + .5*next(blocks)
    profile = np.zeros_like(k)
    for _ in range(8):
        profile += next(blocks)
    yield .5*(texture/3. + profile/8.)


class _Gaussian:
    def __init__(self, raw, logarithmic):
        raw = np.ascontiguousarray(raw)
        self.scale = None if logarithmic else raw.std(0).clip(min=1.e-5)
        self.center = raw.min(0) if logarithmic else raw.mean(0)
        self.train = self._transform(raw)
        self.width = max(2.*self.train.var(0, dtype=np.float64).sum(), 1.e-8)
        self.norm = np.einsum("ij,ij->i", self.train, self.train)

    def _transform(self, raw):
        z = np.ascontiguousarray(raw) - self.center
        if self.scale is None:
            return np.log1p(50*np.maximum(z, 0.))
        z /= self.scale
        return z/np.sqrt(1. + z*z)

    def gram(self, query=None):
        z = self.train if query is None else self._transform(query)
        k = z @ self.train.T
        k *= -2.
        k += np.einsum("ij,ij->i", z, z)[:, None]
        k += self.norm
        np.maximum(k, 0., out=k)
        if query is None:
            np.fill_diagonal(k, 0.)
        k *= -1./self.width
        return np.exp(k, out=k)


def _stats(z):
    return z.mean(0), z.std(0).clip(min=1.e-6)


def _apply(z, stats):
    return (z - stats[0])/stats[1]


class _Calibration:
    """Retain only the slopes, intercepts and training standardization constants."""
    def __init__(self, deleted, yt):
        self.raw = _stats(deleted)
        x = _apply(deleted, self.raw)
        mapped, self.a, self.b, center, scale = calibrate(x, yt, return_fit=True)
        self.link = center, scale
        self.mix = _stats(.5*(x+mapped))

    def __call__(self, raw):
        x = _apply(raw, self.raw)
        mapped = _apply(expit(self.a*x+self.b), self.link)
        return _apply(.5*(x+mapped), self.mix)


class _ScoreMap:
    def __init__(self, gram, yt):
        n = len(yt)
        gram = np.square(gram)
        deleted, self.alpha, self.bias = deleted_kernel_scores(
            gram, np.arange(n), yt, .85, return_fit=True)
        self.calibration = _Calibration(deleted, yt)
        self.training = self.calibration(deleted)

    def transform(self, kernel):
        return self.calibration(np.square(kernel) @ self.alpha + self.bias)


class GeometryMap:
    """A fitted Scene map. Use training_views for the deleted training features."""
    def __init__(self, x, y):
        if CHOICE[:3] != (0, 1, 1):
            raise ValueError("This predictor implements the separate squared kernels")
        if (y.ndim != 2 or not y.size or len(y) < 2 or len(x) != len(y)
                or not np.isin(y, (0, 1)).all()):
            raise ValueError("Need a binary label matrix aligned to the training rows")
        self.fields = [_Gaussian(raw, log) for raw, log in _fields(x)]
        kernels = _pairs(field.gram() for field in self.fields)
        self.maps = [_ScoreMap(k, y) for k in kernels]

    @property
    def training_views(self):
        return [m.training for m in self.maps]

    def transform(self, x):
        """Transform held-out images with full training coefficients."""
        if not len(x):
            raise ValueError("Need at least one query")
        blocks = (f.gram(q) for f, (q, _) in zip(self.fields, _fields(x), strict=True))
        return [m.transform(k) for m, k in zip(self.maps, _pairs(blocks), strict=True)]


@dataclass
class ScenePredictor:
    mapping: GeometryMap
    _score: object
    selection: dict

    def predict(self, x, batch_size=256):
        """Return one score per query and label. Threshold at .5 for classification."""
        if (isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer))
                or batch_size <= 0 or not len(x)):
            raise ValueError("Supply a nonempty query matrix and a positive integer batch size")
        batch_size = int(batch_size)
        return np.vstack([self._score(self.mapping.transform(x[i:i+batch_size]))
                          for i in range(0, len(x), batch_size)])


def fit_scene(x, y, x_val, y_val, method="MSTF", *, seed=0):
    """Fit the map and select penalty settings on distinct validation images."""
    if (method not in GRIDS or y.ndim != 2 or y_val.shape != (len(x_val), y.shape[1])
            or not np.isin(y_val, (0, 1)).all() or not len(y_val)):
        raise ValueError("Check method and validation labels")
    mapping = GeometryMap(x, y)
    train = mapping.training_views
    views = [np.vstack(pair) for pair in zip(train, mapping.transform(x_val), strict=True)]
    predict, details = select_residual(method, views, slopes(train, y), y, y_val,
                                       seed, CHOICE[-1])
    return ScenePredictor(mapping, predict, details)


def check(folder):
    """Compare one held-out batch to a full split computation, without test labels."""
    from time import process_time
    from scipy.io import loadmat
    from experiments.scene.scene_geometry import FRESH, geometry_views, split

    src = loadmat(folder / "nus-scene.mat")
    seed = FRESH[0]
    tr, va, te = split(len(src["data"]), seed, 2000)
    x = src["data"]
    yt, yv = src["target"].T[tr].astype(float), src["target"].T[va].astype(float)
    start = process_time()
    z = geometry_views(x[np.r_[tr, va, te]], yt)
    ref, _ = select_residual("MSTF", z, slopes(z, yt), yt, yv, seed, CHOICE[-1])
    expected = ref([v[-len(te):] for v in z])
    print("Split reference CPU seconds", process_time()-start)
    start = process_time()
    model = fit_scene(x[tr], yt, x[va], yv, seed=seed)
    print("Fit CPU seconds", process_time()-start)
    for size in (64, 256, 400):
        start = process_time()
        p = model.predict(x[te], size)
        duration = process_time()-start
        print("MSTF seed", seed, "batch", size, "CPU seconds", duration,
              "maximum score change", np.max(np.abs(p-expected)),
              "decision changes", np.count_nonzero((p >= .5) != (expected >= .5)))


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    check(parser.parse_args().data)
