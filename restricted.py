"""Fit vMSTF on a specified set of augmented feature products."""
from dataclasses import dataclass
from math import prod

import numpy as np

from aligned import _RidgePath
from mstf import _capacity, _groups, _views


def _select(xs, terms):
    """Gather only the requested columns of the full row-wise product."""
    x = xs[0][:, terms[:, 0]]
    with np.errstate(over="ignore", invalid="ignore"):
        for j in range(1, len(xs)):
            x *= xs[j][:, terms[:, j]]
    if not np.isfinite(x).all():
        raise ValueError("Non-finite feature products. Rescale input views.")
    return x


@dataclass
class RestrictedModel:
    dims: tuple
    terms: np.ndarray
    core: np.ndarray
    history: list
    scales: list

    def predict(self, views, *, batch_size=None):
        xs = _views(views, self.dims)
        if batch_size is None:
            batch_size = max(1, 2_000_000 // len(self.terms))
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        n = len(xs[0])
        _capacity(min(int(batch_size), n)*len(self.terms), "Restricted query design")
        out = np.empty((n, self.core.shape[1]))
        for start in range(0, n, batch_size):
            sl = slice(start, start+batch_size)
            out[sl] = _select([x[sl] for x in xs], self.terms) @ self.core
        return out

    def weights(self, max_entries=10_000_000):
        _capacity(prod(self.dims)*self.core.shape[1], "Full weights", max_entries)
        w = np.zeros((*self.dims, self.core.shape[1]))
        w[tuple(self.terms.T)] = self.core
        return w


class RestrictedViews(_RidgePath):
    """Only model terms in a supplied integer array of shape (P, V).

    Column j indexes the augmented j-th view, with zero denoting the
    constant. Excluded products are identically zero in every task.
    """
    def __init__(self, views, targets, terms):
        data, self.dims = _groups([(views, np.array(targets, dtype=float, copy=True))])
        xs, self.y = data[0]
        self.n, self.tasks = self.y.shape
        ids = np.asarray(terms)
        if (ids.ndim != 2 or ids.shape[1] != len(xs) or not ids.size
                or ids.dtype.kind not in "iu" or (ids < 0).any() or (ids >= self.dims).any()
                or len(np.unique(ids, axis=0)) != len(ids)):
            raise ValueError("Expected distinct valid augmented feature tuples")
        _capacity(len(ids)**2, "Restricted Gram", 4_000_000)
        _capacity(len(ids)*(self.n + self.tasks), "Restricted design and right-hand side")
        self.terms = ids.astype(np.intp, copy=True)
        self._set_design(_select(xs, self.terms))

    def vmstf(self, penalties, *, max_iter=1000, tol=1.e-4, k=1):
        w, hist, scale = self._coefficients(penalties, max_iter=max_iter, tol=tol, k=k)
        return RestrictedModel(self.dims, self.terms.copy(), w, hist, [scale])


def label_terms(labels, kind):
    """Use both sets of main effects with optional same-label products."""
    if not isinstance(labels, (int, np.integer)) or labels < 1:
        raise ValueError("Expected positive label count")
    j = np.arange(1, labels+1)
    zero = np.zeros(labels, int)
    ids = np.vstack(([[0, 0]], np.column_stack((j, zero)), np.column_stack((zero, j))))
    if kind == "diagonal":
        return np.vstack((ids, np.column_stack((j, j))))
    if kind == "additive":
        return ids
    raise ValueError("Expected additive or diagonal")
