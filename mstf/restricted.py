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


def _query_plan(terms, dims):
    """Match canonical masks exactly, otherwise skip each view's constants."""
    if len(dims) == 2 and dims[0] == dims[1]:
        width = dims[0] - 1
        for count, kind in ((2, "additive"), (3, "diagonal")):
            if len(terms) == 1 + count*width and np.array_equal(terms, label_terms(width, kind)):
                return None
    plan = []
    seen = np.zeros(len(terms), dtype=bool)
    for col in terms.T:
        active = col != 0
        first = np.flatnonzero(active & ~seen)
        more = np.flatnonzero(active & seen)
        plan.append((first, col[first]-1, more, col[more]-1))
        seen |= active
    return plan, np.flatnonzero(~seen)


def _query_products(xs, plan, count):
    """Build only this row block's requested products in float64."""
    n = len(xs[0])
    with np.errstate(over="ignore", invalid="ignore"):
        if plan is None:
            a, b = xs
            d = a.shape[1]
            x = np.empty((n, count))
            x[:, 0] = 1.
            x[:, 1:1+d] = a
            x[:, 1+d:1+2*d] = b
            if count > 1+2*d:
                np.multiply(a, b, dtype=float, out=x[:, 1+2*d:])
        else:
            # Write the first nonconstant factor directly. Only actual
            # interactions need a gather and multiply on the product buffer.
            columns, bias = plan
            x = np.empty((n, count), order="F")
            if len(bias):
                x[:, bias] = 1.
            for raw, (first, cols, more, other) in zip(xs, columns):
                if len(first):
                    x[:, first] = raw[:, cols]
                if len(more) == count:
                    x *= raw[:, other]
                elif len(more):
                    x[:, more] *= raw[:, other]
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
        """Stream aligned rows without augmenting or copying the full views."""
        xs = [np.asarray(v) for v in views]
        if (len(xs) != len(self.dims) or len(xs) < 2 or xs[0].ndim != 2
                or any(x.dtype.kind == "c" for x in xs)):
            raise ValueError("Expected aligned nonempty real views in model order")
        n, count = len(xs[0]), len(self.terms)
        if batch_size is None:
            batch_size = max(1, 2_000_000 // max(count, *self.dims))
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        size = min(n, int(batch_size))
        _capacity(size*count, "Restricted query design")
        # Skip planning for small, single-block queries where column
        # selection already fits in a small temporary buffer.
        if count and size == n and n*(count + sum(self.dims)) <= 8192:
            return _select(_views(xs, self.dims), self.terms) @ self.core
        if any(not x.size or x.shape != (n, d-1) for x, d in zip(xs, self.dims)):
            raise ValueError("Expected aligned nonempty real views in model order")
        plan = _query_plan(self.terms, self.dims)
        if size < n or not count:
            out = np.empty((n, self.core.shape[1]))
        for start in range(0, n, size):
            sl = slice(start, start+size)
            block = [x[sl] if x.dtype.kind in "biuf" and x.itemsize <= 8
                     else np.asarray(x[sl], float) for x in xs]
            if not all(np.isfinite(x).all() for x in block):
                raise ValueError("Expected finite query rows")
            if count:
                if size == n:
                    return _query_products(block, plan, count) @ self.core
                np.matmul(_query_products(block, plan, count), self.core, out=out[sl])
            else:
                out[sl] = 0.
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

    def mstf(self, penalties, alpha=.2, *, max_iter=1000, tol=1.e-4, seed=0, init=None):
        """Refit gated factors and all cores under a two-view product mask.

        Uses the aligned MSTF initialization and joint k=2 objective.
        Optional init supplies two folded augmented factors. Their column
        counts determine both ranks, overriding the rank fraction alpha.
        Return a compact RestrictedModel with one coefficient per allowed
        term and output. Its core holds folded coefficients, not latent ones.
        """
        if len(self.dims) != 2:
            raise ValueError("Masked MSTF requires exactly two views")
        _options(penalties, 3, 2, max_iter, tol)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        if init is None:
            ranks = [max(1, int(alpha*d)) for d in self.dims]
        else:
            fs = [np.asarray(f) for f in init]
            if len(fs) != 2 or any(f.ndim != 2 or f.shape[0] != d or not 1 <= f.shape[1] <= d
                                   or f.dtype.kind not in "biuf" or not np.isfinite(f).all()
                                   for f, d in zip(fs, self.dims)):
                raise ValueError("Expected two finite augmented factors with valid ranks")
            ranks = [f.shape[1] for f in fs]
        width = prod(ranks)
        _capacity(width*self.tasks + sum(d*(r+1) for d, r in zip(self.dims, ranks)),
                  "L-BFGS parameters", 1_000_000)
        _capacity(width*len(self.terms), "Restricted factor basis")
        _capacity(width*self.n, "Restricted projected design")
        if init is None:
            fs = _init(self._data, ranks, np.random.default_rng(seed))
        else:
            fs = [np.asarray(f, dtype=float) for f in fs]
        fit = _lbfgs([], self.dims, fs, penalties, max_iter, tol, moments=self)
        w = self._basis(fit.factors) @ fit.core
        return RestrictedModel(self.dims, self.terms.copy(), w, fit.history, fit.scales)


def label_terms(labels, kind):
    """Use both sets of main effects with optional same-label products."""
    if not isinstance(labels, (int, np.integer)) or labels < 1:
        raise ValueError("Expected positive label count")
    if kind not in ("additive", "diagonal"):
        raise ValueError("Expected additive or diagonal")
    labels = int(labels)
    j = np.arange(1, labels+1)
    count = 3 if kind == "diagonal" else 2
    ids = np.zeros((1+count*labels, 2), dtype=np.intp)
    ids[1:1+labels, 0] = j
    ids[1+labels:1+2*labels, 1] = j
    if count == 3:
        ids[1+2*labels:] = j[:, None]
    return ids
