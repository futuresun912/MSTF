"""Sufficient statistics for task-specific scalar view scores.

For each task, form only its own binary-indexed interaction design. Reuse
the small normalized Gram and RHS across all iterations and candidates.
"""
from copy import copy

import numpy as np

from mstf.model import (Model, _capacity, _lbfgs, _options, _outer, _penalty,
                  _scale, _stop)


def design(xs, task):
    return _outer([np.column_stack((np.ones(len(x)), x[:, task])) for x in xs])


def _kron(fs):
    products = [fs[0]]
    for f in fs[1:]:
        products.append(np.kron(products[-1], f))
    return products


def _solve(gram, rhs, reg):
    n = gram.shape[-1]
    return np.linalg.solve(gram + reg * np.eye(n), rhs[..., None])[..., 0]


class TaskMoments:
    """Small-view regime, one n-by-task feature matrix for each view."""

    def __init__(self, xs, y):
        y = np.asarray(y, float)
        if (len(xs) < 2 or y.ndim != 2 or not y.size or not np.isfinite(y).all()
                or any(x.shape != y.shape or not np.isfinite(x).all() for x in xs)):
            raise ValueError("Expected finite, aligned sample-by-task matrices")
        self.dims = (2,) * len(xs)
        n, tasks = y.shape
        p = 2 ** len(xs)
        _capacity(tasks * p * p, "Task moments", limit=6_000_000)
        _capacity(n * p, "One task design")
        self.gram = np.empty((tasks, p, p))
        self.rhs = np.empty((tasks, p))
        self.constant = .5 * np.sum(y * y) / n
        for i in range(tasks):
            a = design(xs, i)
            self.gram[i] = a.T @ a / n
            self.rhs[i] = a.T @ y[:, i] / n

    def rescale(self, scale):
        """Rescale all non-constant inputs without rebuilding designs."""
        if scale <= 0 or not np.isfinite(scale):
            raise ValueError("Expected a finite positive scale")
        change = np.array([scale ** i.bit_count() for i in range(self.rhs.shape[1])])
        out = copy(self)
        out.gram = self.gram * (change[:, None] * change)
        out.rhs = self.rhs * change
        return out, change

    def _loss(self, w):
        product = (self.gram @ w.T[..., None])[..., 0]
        value = self.constant + np.sum(w.T * (.5 * product - self.rhs))
        return value, (product - self.rhs).T

    def loss_grad(self, fs, core):
        """W = kron(F_1, ..., F_V) @ core. Reverse the Kronecker products."""
        products = _kron(fs)
        k = products[-1]
        value, dw = self._loss(k @ core)
        dk = dw @ core.T
        grads = [None] * len(fs)
        for v in range(len(fs)-1, 0, -1):
            left = products[v-1]
            block = dk.reshape(len(left), len(fs[v]), left.shape[1], fs[v].shape[1])
            grads[v] = np.einsum('abcd,ac->bd', block, left)
            dk = np.einsum('abcd,bd->ac', block, fs[v])
        grads[0] = dk
        return value, grads, k.T @ dw

    def initial_core(self, fs, reg):
        k = _kron(fs)[-1]
        return _solve(k.T @ self.gram @ k, self.rhs @ k, 2 * reg).T

    def mstf(self, penalties, *, max_iter=80, tol=1.e-6):
        """Bias plus one coordinate per view, rank two, p=k=2."""
        _options(penalties, 3, 2, max_iter, tol)
        return _lbfgs([], self.dims, [np.eye(d) for d in self.dims],
                      penalties, max_iter, tol, moments=self)

    def vmstf(self, penalties, *, max_iter=80, tol=1.e-6, k=1):
        """Batched weighted primal ridge with the shared gates in Eq. (9)."""
        _options(penalties, 2, k, max_iter, tol)
        a, b = penalties
        scale = np.ones(self.rhs.shape[1])
        hist = []
        for _ in range(max_iter):
            active = scale > 1e-12
            w = np.zeros_like(self.rhs.T)
            if active.any():
                s = scale[active]
                gram = self.gram[:, active][:, :, active] * s[:, None] * s
                coef = _solve(gram, self.rhs[:, active] * s, 2 * b)
                w[active] = (coef * s).T
            val = self._loss(w)[0] + _penalty(w, a, b, k)
            if hist and val > hist[-1]:
                break
            hist.append(float(val))
            combined = w
            scale = _scale(w, a, b, k)
            if _stop(hist, tol):
                break
        return Model(self.dims, [], combined, hist, [scale])

    @property
    def additive(self):
        """Indices for the intercept and all degree-one monomials."""
        return np.r_[0, 2**np.arange(len(self.dims))]

    def ridge(self, reg):
        if not np.isfinite(reg) or reg <= 0:
            raise ValueError("Expected a positive ridge penalty")
        idx = self.additive
        w = np.zeros_like(self.rhs.T)
        w[idx] = _solve(self.gram[:, idx][:, :, idx], self.rhs[:, idx], reg).T
        return w


def predict_many(xs, candidates):
    """Score a grid in one pass. The design is released after each task."""
    if (len(xs) < 2 or xs[0].ndim != 2 or any(x.shape != xs[0].shape for x in xs)
            or not len(candidates)
            or any(w.shape != (2**len(xs), xs[0].shape[1]) for w in candidates)):
        raise ValueError("Inconsistent views or weights")
    n, t = xs[0].shape
    _capacity(len(candidates) * n * t, "Predictions")
    result = np.empty((len(candidates), n, t))
    stack = np.stack(candidates)
    for i in range(t):
        result[:, :, i] = stack[:, :, i] @ design(xs, i).T
    return result


def predict(xs, weights):
    """Column i uses the features and weights for task i only."""
    return predict_many(xs, [weights])[0]
