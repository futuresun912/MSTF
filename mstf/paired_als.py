"""Vectorized two-view ALS for groups with matching sample and task counts."""
from math import prod

import numpy as np

from mstf.model import Model, _capacity, _penalty, _ridge, _scale, _stop


def _balance(fs, core, penalties, k):
    """Minimize the penalty over positive scalar changes of view units.

    The profiled row penalty is homogeneous of degree p = 2k/(k+2).
    With u_i the scale of view i, the optimum satisfies
    p C_i u_i^p = 2 C_core / (product u_i)^2 for both i.
    """
    a, b, c = penalties
    p = 2 * k / (k + 2)
    costs = np.array([_penalty(f, a, b, k) for f in fs])
    cc = c * np.sum(core**2)
    if cc <= 0 or np.any(costs <= 0):
        return fs, core
    logs = np.log(costs)
    log_common = (p * np.log(2 * cc / p) + 2 * logs.sum()) / (p + 2 * len(fs))
    u = np.exp((log_common - logs) / p)
    return [f * s for f, s in zip(fs, u)], core / u.prod()


def _solve_cores(projected, y, c):
    left, right = projected
    m, n, _ = y.shape
    z = (left[..., None] * right[:, :, None, :]).reshape(m, n, -1)
    g = np.stack([_ridge(zj, yj, 2 * n * c) for zj, yj in zip(z, y)])
    return g, np.sum((z @ g - y)**2) / (2 * n)


def solve(data, dims, fs, penalties, k, max_iter, tol, balance):
    """Update all groups together. Group row identities can be different."""
    if len(dims) != 2 or len({y.shape for _, y in data}) != 1:
        raise ValueError("Paired ALS requires two views and equal target shapes across groups")
    a, b, c = penalties
    m = len(data)
    n, tasks = data[0][1].shape
    r, s = (f.shape[1] for f in fs)
    _capacity(m * n * tasks * max(f.size for f in fs), "Paired ALS design", 12_000_000)
    _capacity(m * n * prod((r, s)), "Batched projected design", 12_000_000)
    xs = [np.stack([views[j] for views, _ in data]) for j in range(2)]
    y = np.stack([labels for _, labels in data])
    root = np.sqrt(n)
    labels = y.reshape(-1, 1) / root
    proj = [x @ f for x, f in zip(xs, fs)]
    g, _ = _solve_cores(proj, y, c)
    hist = []
    for _ in range(max_iter):
        old = fs.copy()
        four = g.reshape(m, r, s, tasks)
        for i in range(2):
            scale = _scale(fs[i], a, b, k)
            # Contract the opposite view, keeping tasks contiguous in y order.
            unfolded = four.swapaxes(1, 2) if i == 0 else four
            h = proj[1-i] @ unfolded.reshape(m, unfolded.shape[1], -1)
            h = h.reshape(m, n, -1, tasks).swapaxes(2, 3)
            design = ((xs[i] * scale)[:, :, None, :, None] * h[:, :, :, None, :])
            design = design.reshape(labels.size, -1)
            design /= root
            fit = _ridge(design, labels, 2 * b)
            del design
            fs[i] = scale[:, None] * fit.reshape(fs[i].shape)
            proj[i] = xs[i] @ fs[i]
        candidate, error = _solve_cores(proj, y, c)
        if balance:
            fs, candidate = _balance(fs, candidate, penalties, k)
            proj = [x @ f for x, f in zip(xs, fs)]
        value = error + c * np.sum(candidate**2) + sum(_penalty(f, a, b, k) for f in fs)
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite ALS objective")
        if hist and value > hist[-1]:
            fs = old
            break
        g = candidate
        hist.append(float(value))
        if _stop(hist, tol):
            break
    return Model(dims, fs, np.hstack(g), hist, [_scale(f, a, b, k) for f in fs])
