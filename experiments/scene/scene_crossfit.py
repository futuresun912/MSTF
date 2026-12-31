"""Cross-fit supervised Scene views by excluding complete training blocks."""
from dataclasses import dataclass

import numpy as np

from experiments.refine import fit
from experiments.scene.scene_color import SceneColor, color_blocks
from experiments.scene.scene_pool import slopes, offset


def _stack(mapping, x, batch_size):
    _validate_batch(batch_size)
    batch_size = int(batch_size)
    parts = [mapping.transform(x[j:j+batch_size]) for j in range(0, len(x), batch_size)]
    return [np.vstack(v) for v in zip(*parts, strict=True)]


def map_block(x, y, i, batch_size=400):
    """Use labels only in block i, and transform only the other blocks."""
    n = len(x)
    pivot = 3*x.shape[1]//4
    model = SceneColor(x[i, :pivot], y[i, :pivot], x[i, pivot:], y[i, pivot:])
    mapping = model.full
    other = np.delete(np.arange(n), i)
    cross = _stack(mapping, x[other].reshape(-1, x.shape[2]), batch_size)
    return mapping, np.stack(cross).reshape(2, len(other), x.shape[1], y.shape[2])


def _scale(z):
    center = [a.mean(axis=0) for a in z]
    scale = [a.std(axis=0).clip(min=1.e-6) for a in z]
    return center, scale


def _standardize(z, center, scale):
    return [(a-b)/s for a, b, s in zip(z, center, scale, strict=True)]


@dataclass
class CrossHead:
    """One pooled predictor trained on already cross-fitted features."""
    center: list
    scale: list
    beta: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    model: object
    steps: int
    gain: float

    def predict(self, z):
        v = _standardize(z, self.center, self.scale)
        return self.mu + self.gain*self.sd*(offset(v, self.beta)+self.model(v))


def train_head(views, y, method, *, seed=11901, gain=1.2):
    """Fixed downstream parameters. No test-dependent selection or threshold."""
    if method not in ("MSTF", "vMSTF", "ridge") or not np.isfinite(gain) or gain <= 0.:
        raise ValueError("Use MSTF, vMSTF or ridge and a positive finite gain")
    center, scale = _scale(views)
    z = _standardize(views, center, scale)
    mu = y.mean(axis=0)
    sd = y.std(axis=0).clip(min=.1)
    beta = slopes(z, y)
    target = (y-mu)/sd-offset(z, beta)
    # Use the larger candidate rank on the pooled sample. All three methods
    # use an existing setting in the original grid.
    size, alpha, reg = {"MSTF": (.04, .8, .0003), "vMSTF": (.04, None, .0003),
                        "ridge": (.04, None, .0003)}[method]
    model, steps = fit(method, z, target, size, alpha, reg, seed, cache={})
    return CrossHead(center, scale, beta, mu, sd, model, steps, gain)


def _validate_batch(batch_size):
    if (not isinstance(batch_size, (int, np.integer)) or isinstance(batch_size, bool)
            or batch_size < 1):
        raise ValueError("Expected a positive batch size")


class CrossScene:
    """Equal disjoint training blocks of shape (blocks, rows per block, columns)."""
    def __init__(self, x, y, *, batch_size=400):
        _validate_batch(batch_size)
        if (x.ndim != 3 or y.ndim != 3 or x.shape[:2] != y.shape[:2]
                or len(x) < 2 or x.shape[1] < 4 or x.shape[2] != 634
                or not y.shape[2] or np.iscomplexobj(y) or not np.isin(y, (0, 1)).all()):
            raise ValueError("Expected at least two equal Scene blocks and aligned binary labels")
        color_blocks(x.reshape(-1, 634))
        self.maps = []
        n = len(x)
        out = np.zeros((2, *y.shape))
        for i in range(n):
            mapping, cross = map_block(x, y, i, batch_size)
            self.maps.append(mapping)
            out[:, :i] += cross[:, :i]
            out[:, i+1:] += cross[:, i:]
        self.views = [v.reshape(-1, y.shape[2])/(n-1) for v in out]
        self.targets = y.reshape(-1, y.shape[2]).astype(float, copy=True)

    def fit(self, method="MSTF", *, seed=11901, gain=1.2):
        return train_head(self.views, self.targets, method, seed=seed, gain=gain)

    def transform(self, x, *, batch_size=400):
        """All trained maps can score new descriptors. Cache views across methods."""
        _validate_batch(batch_size)
        color_blocks(x)
        total = np.zeros((2, len(x), self.targets.shape[1]))
        for mapping in self.maps:
            total += np.stack(_stack(mapping, x, batch_size))
        return list(total/len(self.maps))
