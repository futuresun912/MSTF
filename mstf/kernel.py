"""Training-only Gaussian kernel PCA and compact prediction on new rows."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from mstf.model import Model, _capacity
from mstf.restricted import RestrictedModel


def _matrix(x):
    x = np.asarray(x)
    if x.ndim != 2 or not x.size or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("Expected a finite real feature matrix")
    return np.asarray(x, dtype=float)


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.e-8)


def _gaussian(x, anchors, scale=None, bandwidth=None):
    norms = np.einsum("ij,ij->i", anchors, anchors)
    k = x @ anchors.T
    k *= -2
    k += norms
    k += (norms if x is anchors else np.einsum("ij,ij->i", x, x))[:, None]
    np.maximum(k, 0., out=k)
    if scale is None:
        scale = bandwidth / max(1.e-8, np.median(k))
    k *= -scale
    return np.exp(k, out=k), scale


@dataclass(frozen=True)
class KernelMap:
    """A fitted view. Prediction never needs labels or other query rows."""
    anchors: np.ndarray
    unit: np.ndarray
    scales: tuple
    basis: np.ndarray
    shift: np.ndarray

    @classmethod
    def fit_transform(cls, x, components, bandwidth=3.):
        """Return a fitted map and the training scores in descending variance."""
        x = _matrix(x)
        n = len(x)
        if (not isinstance(components, (int, np.integer)) or not 0 < components < n
                or not np.isfinite(bandwidth) or bandwidth <= 0):
            raise ValueError("Expected 1 to n-1 components and a positive bandwidth")
        _capacity(n*n, "Training kernel")
        x = x.copy(order="C")
        unit = _unit(x)
        k, raw_scale = _gaussian(x, x, bandwidth=bandwidth)
        ku, unit_scale = _gaussian(unit, unit, bandwidth=bandwidth)
        k += ku
        del ku
        k *= .5
        center = k.mean(0)
        k -= center
        k -= k.mean(1, keepdims=True)
        # The eigensystem already gives K_centered @ U = U @ diag(values).
        vals, u = eigh(k.T, subset_by_index=(n-int(components), n-1), overwrite_a=True)
        vals, u = vals[::-1], u[:, ::-1]
        root = np.sqrt(np.maximum(vals, 0.))
        root[vals <= np.finfo(float).eps*n*max(1., vals[0])] = 0.
        p = np.divide(u, root, where=root > 0, out=np.zeros_like(u))
        p -= p.mean(0)
        return cls(x, unit, (raw_scale, unit_scale), p, -center @ p), u * root

    def transform(self, x):
        x = _matrix(x)
        if x.shape[1] != self.anchors.shape[1]:
            raise ValueError("Feature width differs from the training view")
        _capacity(len(x)*len(self.anchors), "Query kernel")
        k, _ = _gaussian(x, self.anchors, self.scales[0])
        k += _gaussian(_unit(x), self.unit, self.scales[1])[0]
        k *= .5
        z = k @ self.basis + self.shift
        if not np.isfinite(z).all():
            raise ArithmeticError("Nonfinite kernel scores. Rescale the inputs.")
        return z

    def _fold(self, w):
        """Compose an affine projection on the right of the PCA basis."""
        _capacity(len(self.basis)*w.shape[1], "Folded kernel basis")
        return KernelMap(self.anchors, self.unit, self.scales, self.basis @ w[1:],
                         w[0] + self.shift @ w[1:])


def _sparse_projection(model):
    # Combine all main effects directly into task scores. Only coordinates
    # involved in a cross term must also survive as separate columns.
    ids, w = model.terms, model.core
    cross = np.all(ids > 0, axis=1)
    bias = w[np.all(ids == 0, axis=1)].sum(0)
    factors, columns = [], []
    for v, d in enumerate(model.dims):
        unique, pos = np.unique(ids[cross, v], return_inverse=True)
        _capacity(d*(len(bias)+len(unique)), "Sparse kernel projection")
        f = np.zeros((d, len(bias) + len(unique)))
        main = (ids[:, v] > 0) & ~cross
        f[ids[main, v], :len(bias)] = w[main]
        f[unique, len(bias) + np.arange(len(unique))] = 1.
        factors.append(f)
        columns.append(len(bias) + pos)
    return factors, bias, columns, w[cross]


class KernelPredictor:
    """Fold fitted two-view MSTF or sparse vMSTF into two kernel maps."""

    def __init__(self, maps, model, offset=0.):
        if len(maps) != 2 or tuple(len(m.shift)+1 for m in maps) != tuple(model.dims):
            raise ValueError("Expected two maps in the fitted coordinate order")
        self.offset = np.broadcast_to(_matrix(np.atleast_2d(offset)), (1, model.core.shape[1])).copy()
        if isinstance(model, Model) and model.factors:
            factors = model.factors
            self.core = model.core.copy()
            self.columns = None
        elif isinstance(model, RestrictedModel):
            factors, bias, self.columns, self.core = _sparse_projection(model)
            self.offset += bias
        else:
            raise ValueError("Expected MSTF, screened vMSTF or a compact product model")
        self.maps = [m._fold(w) for m, w in zip(maps, factors)]

    def predict(self, views, *, batch_size=256):
        """Score raw view pairs in bounded blocks, in original task order."""
        xs = [np.asarray(v) for v in views]
        if (len(xs) != 2 or any(x.ndim != 2 or not x.size or len(x) != len(xs[0]) for x in xs)
                or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("Expected aligned views and a positive batch size")
        n, tasks = len(xs[0]), self.offset.size
        size = min(n, int(batch_size))
        _capacity(size*len(self.core), "Prediction design")
        result = np.empty((n, tasks))
        for i in range(0, n, size):
            sl = slice(i, i+size)
            a, b = (m.transform(x[sl]) for m, x in zip(self.maps, xs))
            if self.columns is None:
                z = np.einsum("ni,nj->nij", a, b, order="C").reshape(len(a), -1)
                result[sl] = z @ self.core + self.offset
            else:
                z = a[:, self.columns[0]] * b[:, self.columns[1]]
                result[sl] = a[:, :tasks] + b[:, :tasks] + self.offset + z @ self.core
        if not np.isfinite(result).all():
            raise ArithmeticError("Nonfinite predictions. Rescale the inputs.")
        return result
