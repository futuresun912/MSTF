"""Training-only, reusable PCA for the two NUS views."""
from dataclasses import dataclass
from operator import index

import numpy as np
from scipy.linalg import eigh


def _array(x, width):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite matrix with {width} columns")
    return x


@dataclass(frozen=True)
class Projection:
    center: np.ndarray
    basis: np.ndarray
    variance_fraction: float

    @classmethod
    def fit(cls, x, width=39):
        """Use the smaller feature covariance for tall matrices, at a global SD of .05."""
        x = np.asarray(x, dtype=float)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Expected finite training descriptors")
        n, d = x.shape
        width = index(width)
        if not 0 < width <= min(d, n-1):
            raise ValueError("PCA width exceeds centered training dimensions")
        center = x.mean(axis=0)
        z = x - center
        gram = z.T @ z
        eig, vec = eigh(gram, subset_by_index=(d-width, d-1))
        if eig[0] <= max(n, d)*np.finfo(float).eps*eig[-1]:
            raise ValueError("Insufficient numerical rank for the requested width")
        basis = vec[:, ::-1] * (.05 / np.sqrt(eig.mean()/n))
        return cls(center, basis, float(eig.sum()/np.trace(gram)))

    def transform(self, x):
        return (_array(x, len(self.center)) - self.center) @ self.basis


def _texture(x, mode):
    if mode != "spatial":
        return x[:, 281:]
    wt = x[:, 281:409].reshape(-1, 16, 8)
    cm = x[:, 409:].reshape(-1, 5, 5, 9)
    fields = (wt - wt.mean(1, keepdims=True), cm.mean(1), cm.std(1),
              np.diff(cm, axis=1).std(1), np.diff(cm, axis=2).mean(1))
    return np.hstack([a.reshape(len(x), int(np.prod(a.shape[1:]))) for a in fields])


def _views(x, stats):
    a, b = x[:, :281], x[:, 281:]
    if stats is None:
        return a, b
    if stats[0] == "trim":
        # Sensitivity check for the widths in Table 2 vs Supplement §8.
        fields = [z[:, :-1] for z in np.split(x, [64, 208, 281, 409], axis=1)]
        return np.hstack(fields[:3]), np.hstack(fields[3:])
    mode, low, center, scale = stats
    b = _texture(x, mode)
    a = np.log1p(50.*np.maximum(a-low, 0.))
    z = (b-center) / scale
    return a, z / np.hypot(1., z)


@dataclass(frozen=True)
class NUSPCA:
    """Native CH/CORR/EDH and WT/CM descriptors in, two PCA views out."""
    projections: tuple
    stats: tuple | None

    @classmethod
    def fit(cls, train, *, mode="raw", width=39):
        train = _array(train, 634)
        if len(train) < 2:
            raise ValueError("Need at least two training images")
        stats = ("trim",) if mode == "trim" else None
        if mode not in ("raw", "robust", "spatial", "trim"):
            raise ValueError("Use raw, trim, robust or spatial")
        if mode in ("robust", "spatial"):
            b = _texture(train, mode)
            stats = (mode, train[:, :281].min(0), b.mean(0), b.std(0).clip(min=1.e-5))
        return cls(tuple(Projection.fit(v, width) for v in _views(train, stats)), stats)

    def transform(self, x):
        views = _views(_array(x, 634), self.stats)
        return [p.transform(v) for p, v in zip(self.projections, views, strict=True)]
