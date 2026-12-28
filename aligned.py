"""Fast exact training statistics for small, aligned two-view problems."""
from math import prod

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mstf import (Model, _capacity, _cores, _groups, _init, _lbfgs, _options,
                  _outer, _penalty, _scale, _stop)


class _RidgePath:
    """Reusable least squares statistics and the common vMSTF updates."""
    def _set_design(self, x):
        self.x = x
        with np.errstate(over="ignore", invalid="ignore"):
            self.gram = self.x.T @ self.x
            self.rhs = self.x.T @ self.y
            self.yy = np.sum(self.y**2)
        if not (np.isfinite(self.gram).all() and np.isfinite(self.rhs).all()
                and np.isfinite(self.yy)):
            raise ValueError("Non-finite ridge statistics. Rescale views and targets.")

    def _loss(self, w):
        # Raw moments match the units used by the primal ridge solver.
        residual = self.gram @ w - self.rhs
        sse = self.yy + np.sum(w * (residual - self.rhs))
        # A cancellation-prone near-perfect fit needs the original rows.
        if sse <= 1.e-8 * self.yy:
            err = self.x @ w - self.y
            sse = np.sum(err**2)
            residual = self.x.T @ err
        return sse / (2 * self.n), residual / self.n

    def _coefficients(self, penalties, *, max_iter=1000, tol=1.e-4, k=1):
        """Reuse the active principal submatrix at each vMSTF iteration."""
        _options(penalties, 2, k, max_iter, tol)
        a, b = penalties
        scale = np.ones(len(self.gram))
        hist = []
        for _ in range(max_iter):
            active = np.flatnonzero(scale > 1.e-12)
            w = np.zeros_like(self.rhs)
            if active.size:
                s = scale[active]
                gram = (self.gram.copy() if len(s) == len(scale)
                        else self.gram[np.ix_(active, active)])
                gram *= s[:, None]
                gram *= s
                gram.flat[::len(s)+1] += 2*self.n*b
                rhs = self.rhs[active]*s[:, None]
                if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
                    raise ValueError("Non-finite scaled ridge system. Check data and penalties.")
                try:
                    factor = cho_factor(gram, check_finite=False)
                    coef = cho_solve(factor, rhs, check_finite=False)
                except np.linalg.LinAlgError:
                    from mstf import _ridge
                    coef = _ridge(self.x[:, active]*s, self.y, 2*self.n*b)
                w[active] = s[:, None]*coef
            value = self._loss(w)[0] + _penalty(w, a, b, k)
            if not np.isfinite(value):
                raise ValueError("Non-finite objective. Check data and penalties.")
            if hist and value > hist[-1]:
                break
            hist.append(float(value))
            combined = w
            scale = _scale(w, a, b, k)
            if _stop(hist, tol):
                break
        return combined, hist, scale


class AlignedViews(_RidgePath):
    """Reuse one training design across fits. Both views must share the rows.

    Use this when (d1+1)*(d2+1) is small compared to the number of rows.
    Keep the ordinary solvers for wide inputs and non-aligned tasks.
    """

    def __init__(self, views, targets):
        # Own a snapshot so later edits to the user's arrays cannot affect a fit.
        self.data, self.dims = _groups([(views, np.array(targets, float, copy=True))])
        if len(self.dims) != 2:
            raise ValueError("Expected exactly two aligned views")
        xs, self.y = self.data[0]
        self.n, self.tasks = self.y.shape
        p = prod(self.dims)
        _capacity(p*p, "Interaction Gram matrix", 4_000_000)
        _capacity(p*(self.n + self.tasks), "Design and right-hand side")
        self._set_design(_outer(xs))

    def initial_core(self, fs, penalty):
        return _cores(self.data, fs, penalty)

    def loss_grad(self, fs, core):
        """Compute W_t = A C_t B' and reverse both products for all tasks."""
        a, b = fs
        c = core.T.reshape(self.tasks, a.shape[1], b.shape[1])
        ac = a @ c
        w = (ac @ b.T).reshape(self.tasks, -1).T
        loss, grad = self._loss(w)
        dw = grad.T.reshape(self.tasks, *self.dims)
        h = dw @ b
        da = (h @ c.swapaxes(1, 2)).sum(0)
        db = (dw.swapaxes(1, 2) @ ac).sum(0)
        dg = (a.T @ h).reshape(self.tasks, -1).T
        return loss, [da, db], dg

    def mstf(self, penalties, alpha=.2, *, max_iter=1000, tol=1.e-4, seed=0):
        """Joint L-BFGS with supervised initialization and k=2."""
        _options(penalties, 3, 2, max_iter, tol)
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        ranks = [max(1, int(alpha*d)) for d in self.dims]
        _capacity(prod(ranks)*self.tasks + sum(d*(r+1) for d, r in zip(self.dims, ranks)),
                  "L-BFGS parameters", 1_000_000)
        fs = _init(self.data, ranks, np.random.default_rng(seed))
        return _lbfgs([], self.dims, fs, penalties, max_iter, tol, moments=self)

    def vmstf(self, penalties, *, max_iter=1000, tol=1.e-4, k=1):
        """Reuse the active principal submatrix at each vMSTF iteration."""
        w, hist, scale = self._coefficients(penalties, max_iter=max_iter, tol=tol, k=k)
        return Model(self.dims, [], w, hist, [scale])


def deleted_kernel_scores(k, train, yt, reg, *, return_fit=False):
    """Leave-one-out KRR with intercept, using only the triangular inverse.

    The diagonal of (K + reg I)^-1 comprises squared column norms of L^-1.
    Also project out the unpenalized constant by a rank-one correction.
    With return_fit=True return (scores, alpha, offset) so a new query
    kernel in train-column order can use query @ alpha + offset.
    """
    from scipy.linalg.lapack import dtrtri

    n = len(train)
    if (not np.isfinite(reg) or reg <= 0 or n < 2 or yt.ndim != 2 or n != len(yt)
            or k.ndim != 2 or k.shape[1] != n):
        raise ValueError("Invalid kernel regression dimensions or penalty")
    gram = np.array(k[train], dtype=float, order='F', copy=True)
    gram.flat[::n+1] += reg
    ch = cho_factor(gram, lower=True, overwrite_a=True)
    coef = cho_solve(ch, np.column_stack((np.ones(n), yt)))
    v = coef[:, 0]
    total = v.sum()
    offset = v @ yt / total
    alpha = coef[:, 1:] - v[:, None] * offset
    # Reuse the Cholesky storage only after the final solve.
    inv, info = dtrtri(ch[0], lower=1, overwrite_c=1)
    if info:
        raise np.linalg.LinAlgError("Singular Cholesky factor")
    for j in range(1, n):
        inv[:j, j] = 0.
    diag = np.einsum('ij,ij->j', inv, inv) - v*v/total
    if not np.all(diag > 0):
        raise np.linalg.LinAlgError("Nonpositive projected inverse diagonal")
    output = k @ alpha + offset
    output[train] = yt - alpha / diag[:, None]
    if return_fit:
        return output, alpha, offset
    return output
