"""Exact ALS normal equations for tasks sharing rows within each group."""
from math import prod

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mstf import _derivative, _factor_step, _project


def _pairs(size):
    """The unique pairs and a map from either ordering to a packed index."""
    a, b = np.triu_indices(size)
    lookup = np.empty((size, size), np.intp)
    lookup[a, b] = np.arange(len(a))
    lookup[b, a] = lookup[a, b]
    return a, b, lookup


class _FactorGram:
    """Cache only fixed feature pairs. Recompute all derivatives each step."""

    def __init__(self, data, v, d, r, other_width, cache):
        self.v = v
        self.a, self.b, features = _pairs(d)
        self.i, self.j, ranks = _pairs(r)
        # (feature, rank) is the C order used to flatten an individual factor.
        self.lookup = (features[:, None, :, None] * len(self.i)
                       + ranks[None, :, None, :]).reshape(d*r, d*r)
        self.blocks = []
        for xs, y in data:
            # Bound temporary row products even when the old design was too big.
            chunk = max(1, 1_000_000 // max(len(self.a), r*r, r*y.shape[1], other_width))
            rows = []
            for start in range(0, len(y), chunk):
                sl = slice(start, start+chunk)
                pairs = self._products(xs[v][sl]) if cache else None
                rows.append((sl, pairs))
            self.blocks.append(rows)

    def _products(self, x):
        return x[:, self.a] * x[:, self.b]

    def _solve(self, data, fs, core, scale, reg):
        v = self.v
        packed = np.zeros((len(self.a), len(self.i)))
        rhs = np.zeros_like(fs[v])
        start = 0
        for (xs, y), blocks in zip(data, self.blocks):
            stop = start + y.shape[1]
            for sl, pairs in blocks:
                x = xs[v][sl]
                z = _project([u[sl] for u in xs], fs)
                h = _derivative(z, core[:, start:stop], v)
                hh = h @ h.swapaxes(1, 2)
                xx = self._products(x) if pairs is None else pairs
                # Sum over tasks before contracting rows. Normalize each
                # contribution by its group's size, not the chunk length.
                packed += (xx.T @ hh[:, self.i, self.j]) / len(y)
                rhs += (x.T @ np.einsum('nrt,nt->nr', h, y[sl])) / len(y)
            start = stop
        packed *= (scale[self.a]*scale[self.b])[:, None]
        rhs *= scale[:, None]
        # Transposing the symmetric gather gives LAPACK contiguous columns.
        gram = np.take(packed, self.lookup).T
        gram.flat[::len(gram)+1] += 2 * reg
        ch = cho_factor(gram, overwrite_a=True)
        w = cho_solve(ch, rhs.ravel())
        return scale[:, None] * w.reshape(rhs.shape)

    def __call__(self, data, fs, core, v, scale, reg):
        try:
            with np.errstate(over='raise', invalid='raise'):
                return self._solve(data, fs, core, scale, reg)
        except (np.linalg.LinAlgError, FloatingPointError):
            # Reuse the original row solver with its iterative ridge fallback.
            return _factor_step(data, fs, core, v, scale, reg)


def plan(data, factors):
    """Choose independently for each view and cap total cache storage."""
    rows = sum(len(y) for _, y in data)
    labels = sum(y.size for _, y in data)
    width = prod(f.shape[1] for f in factors)
    # At most 4M cached pair values and 2M lookup indices across all views.
    cache_left, index_left = 4_000_000, 2_000_000
    steps = []
    for v, f in enumerate(factors):
        d, r = f.shape
        entries = labels * f.size
        pairs = rows * d * (d+1) // 2
        # Prefer direct or dual ridge on small problems and wide factors.
        # When direct ALS would exceed its memory guard, also allow fewer
        # shared tasks, provided the packed system itself fits.
        if (f.size**2 > index_left or labels < f.size
                or (entries <= 12_000_000 and
                    (entries < 50_000 or labels < 6*rows or pairs > 2*entries))):
            steps.append(_factor_step)
            continue
        cache = pairs <= cache_left
        try:
            with np.errstate(over='raise', invalid='raise'):
                step = _FactorGram(data, v, d, r, width//r, cache)
        except FloatingPointError:
            steps.append(_factor_step)
            continue
        steps.append(step)
        index_left -= f.size**2
        if cache:
            cache_left -= pairs
    return steps
