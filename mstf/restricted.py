"""Fit two-view MSTF or multi-view vMSTF on selected feature products."""
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mstf.aligned import _RidgePath
from mstf.model import _capacity, _groups, _init, _lbfgs, _options, _ridge, _views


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
            batch_size = max(1, 2_000_000 // max(1, len(self.terms)))
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        n = len(xs[0])
        if not len(self.terms):
            return np.zeros((n, self.core.shape[1]))
        _capacity(min(int(batch_size), n)*len(self.terms), "Restricted query design")
        out = np.empty((n, self.core.shape[1]))
        for start in range(0, n, batch_size):
            sl = slice(start, start+batch_size)
            out[sl] = _select([x[sl] for x in xs], self.terms) @ self.core
        return out

    def feature_norms(self):
        """Sum each feature's weights over allowed terms and tasks in L2."""
        energy = np.einsum("ij,ij->i", self.core, self.core)
        return [np.sqrt(np.bincount(self.terms[:, v], energy, minlength=d))
                for v, d in enumerate(self.dims)]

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
        self._data = data
        self._set_design(_select(xs, self.terms))

    def vmstf(self, penalties, *, max_iter=1000, tol=1.e-4, k=1):
        w, hist, scale = self._coefficients(penalties, max_iter=max_iter, tol=tol, k=k)
        return RestrictedModel(self.dims, self.terms.copy(), w, hist, [scale])

    def _basis(self, fs):
        """Rows of the Kronecker basis at allowed augmented coordinates."""
        a, b = fs
        i, j = self.terms.T
        return (a[i, :, None] * b[j, None, :]).reshape(len(i), -1)

    def initial_core(self, fs, penalty):
        # Project the stored moments when the design is tall. This avoids
        # building an n-by-rank-product matrix for each candidate.
        basis = self._basis(fs)
        width = basis.shape[1]
        reg = 2*self.n*penalty
        if self.n >= 2*len(basis) and width <= min(self.n, 1024):
            # A conservative scale check uses ||X||_F² ||basis||_F²,
            # including when cancellation makes ||X basis||_F tiny.
            bound = (np.finfo(float).eps * self.n * np.trace(self.gram)
                     * np.sum(basis*basis))
            if np.isfinite(bound) and 0 <= bound < reg:
                gram = basis.T @ (self.gram @ basis)
                gram.flat[::width+1] += reg
                try:
                    factor = cho_factor(gram, overwrite_a=True)
                    return cho_solve(factor, basis.T @ self.rhs)
                except np.linalg.LinAlgError:
                    pass
        return _ridge(self.x @ basis, self.y, reg)

    def loss_grad(self, fs, core):
        """Differentiate only the allowed rows, including repeated indices."""
        a, b = fs
        i, j = self.terms.T
        basis = self._basis(fs)
        value, dw = self._loss(basis @ core)
        dbasis = (dw @ core.T).reshape(len(i), a.shape[1], b.shape[1])
        da, db = np.zeros_like(a), np.zeros_like(b)
        np.add.at(da, i, np.einsum("pij,pj->pi", dbasis, b[j]))
        np.add.at(db, j, np.einsum("pij,pi->pj", dbasis, a[i]))
        return value, [da, db], basis.T @ dw

    def mstf(self, penalties, alpha=.2, *, max_iter=1000, tol=1.e-4, seed=0):
        """Refit gated factors and all cores under a two-view product mask.

        Uses the aligned MSTF initialization and joint k=2 objective.
        Return a compact RestrictedModel with one coefficient per allowed
        term and output. Its core holds folded coefficients, not latent ones.
        """
        if len(self.dims) != 2:
            raise ValueError("Masked MSTF requires exactly two views")
        _options(penalties, 3, 2, max_iter, tol)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        ranks = [max(1, int(alpha*d)) for d in self.dims]
        width = prod(ranks)
        _capacity(width*self.tasks + sum(d*(r+1) for d, r in zip(self.dims, ranks)),
                  "L-BFGS parameters", 1_000_000)
        _capacity(width*len(self.terms), "Restricted factor basis")
        _capacity(width*self.n, "Restricted projected design")
        fs = _init(self._data, ranks, np.random.default_rng(seed))
        fit = _lbfgs([], self.dims, fs, penalties, max_iter, tol, moments=self)
        w = self._basis(fit.factors) @ fit.core
        return RestrictedModel(self.dims, self.terms.copy(), w, fit.history, fit.scales)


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
