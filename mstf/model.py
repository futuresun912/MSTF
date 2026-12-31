"""Multiplicative sparse tensor factorization. Inputs are lists of raw views.

Each group (views, y) contains one or more tasks observed on the same rows.
Tasks in different groups may have different samples and sample counts.
"""
from dataclasses import dataclass
from math import prod
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import lsqr
from scipy.optimize import minimize


def _views(xs, dims=None):
    xs = [np.asarray(x, dtype=float) for x in xs]
    if (len(xs) < 2 or any(x.ndim != 2 or not x.size or len(x) != len(xs[0])
                           or not np.isfinite(x).all() for x in xs)):
        raise ValueError("Expected two or more finite, nonempty views with aligned rows")
    if dims is not None and tuple(x.shape[1] + 1 for x in xs) != dims:
        raise ValueError("Inconsistent view dimensions or order")
    return [np.column_stack((np.ones(len(x)), x)) for x in xs]


def _groups(groups):
    out, dims = [], None
    for xs, y in groups:
        xs = _views(xs, dims)
        dims = tuple(x.shape[1] for x in xs)
        y = np.asarray(y, dtype=float)
        if y.ndim == 1:
            y = y[:, None]
        if y.ndim != 2 or not y.size or len(y) != len(xs[0]) or not np.isfinite(y).all():
            raise ValueError("Targets must be a finite vector or matrix aligned with views")
        out.append((xs, y))
    if not out:
        raise ValueError("No tasks")
    return out, dims


def _capacity(entries, what, limit=25_000_000):
    if entries > limit:
        raise MemoryError(f"{what} requires {entries:,} entries. Reduce ranks, features or batch size")


def _outer(xs, prefixes=None):
    """Row-wise outer product in C order, last view varying fastest."""
    _capacity(len(xs[0]) * prod(x.shape[1] for x in xs), "Row product")
    z = xs[0]
    for x in xs[1:]:
        if prefixes is not None:
            prefixes.append(z)
        z = (z[:, :, None] * x[:, None, :]).reshape(len(z), -1)
    return z


def _ridge(x, y, reg):
    """Solve (X.T X + reg I) w = X.T y on the smaller side."""
    def iterative():
        # No augmented identity or quadratic Gram workspace.
        def column(t):
            ans = lsqr(x, y[:, t], damp=np.sqrt(reg), atol=1e-10, btol=1e-10)
            if ans[1] not in (0, 1, 2, 4, 5):
                raise np.linalg.LinAlgError("Iterative ridge did not converge")
            return ans[0]

        return np.column_stack([column(i) for i in range(y.shape[1])])

    if min(x.shape) > 4096:
        return iterative()
    dual = x.shape[0] < x.shape[1]
    gram = x @ x.T if dual else x.T @ x
    gram.flat[::len(gram) + 1] += reg
    rhs = y if dual else x.T @ y
    # Large finite products can overflow in the normal equations. LAPACK
    # may otherwise accept an infinite diagonal and return a zero solution.
    if not np.isfinite(gram).all() or not np.isfinite(rhs).all():
        raise ArithmeticError("Nonfinite ridge system. Rescale views and targets.")
    try:
        ch = cho_factor(gram, overwrite_a=True, check_finite=False)
        w = cho_solve(ch, rhs, check_finite=False)
        return x.T @ w if dual else w
    except np.linalg.LinAlgError:
        # Loss of positive definiteness due to extreme scale separation.
        return iterative()


def _scale(w, lam1, lam2, k):
    # Minimize lam1*a**k + lam2*||w||^2/a**2 at fixed row product w.
    return (2 * lam2 / (k * lam1) * np.sum(w * w, axis=1)) ** (1 / (k + 2))


def _penalty(w, lam1, lam2, k):
    return (1 + k / 2) * lam1 * np.sum(_scale(w, lam1, lam2, k) ** k)


def _project(xs, factors):
    return [x @ f for x, f in zip(xs, factors)] if factors else xs


def _derivative(xs, factors, core, v):
    """(samples, rank_v, tasks) derivative of scores wrt projected view v."""
    ranks = [f.shape[1] for f in factors]
    other = _outer([x @ f for j, (x, f) in enumerate(zip(xs, factors)) if j != v])
    unfolded = np.moveaxis(core.reshape(*ranks, -1), v, -2)
    return (other @ unfolded.reshape(other.shape[1], -1)).reshape(len(other), ranks[v], -1)


def _query_split(ranks, tasks):
    """Minimize the total row width of two products and a partial score."""
    full = prod(ranks)
    best, split, prefix = full, None, 1
    for i, size in enumerate(ranks[:-1], 1):
        prefix *= size
        cost = prefix + (tasks + 1)*(full // prefix)
        if cost < best:
            best, split = cost, i
    # Small designs usually benefit more from a single matrix product.
    return (split, best) if full >= 128 and 2*best <= full else (None, full)


def _query_scores(block, factors, core, split):
    projected = []
    for i, raw in enumerate(block):
        x = np.asarray(raw, dtype=float)
        if not np.isfinite(x).all():
            raise ValueError("Expected finite query rows")
        if factors:
            z = x @ factors[i][1:]
            z += factors[i][0]
        else:
            z = np.empty((len(x), x.shape[1]+1))
            z[:, 0] = 1.
            z[:, 1:] = x
        projected.append(z)
    if split is None:
        return _outer(projected) @ core

    # Contiguous view groups preserve the core's C-order indexing.
    left = _outer(projected[:split])
    right = _outer(projected[split:])
    partial = left @ core.reshape(left.shape[1], -1)
    return np.einsum("nj,njt->nt", right,
                     partial.reshape(len(left), right.shape[1], -1))


@dataclass
class Model:
    dims: tuple
    factors: list
    core: np.ndarray
    history: list
    scales: list

    def predict(self, views, *, batch_size=None):
        """Score shared queries in chunks, including conversion and projection.

        A split contraction avoids building wide per-row interaction products.
        Changed summation order can affect roundoff near decision boundaries.
        """
        xs = [np.asarray(x) for x in views]
        if (len(xs) != len(self.dims) or len(xs) < 2
                or any(x.ndim != 2 or not x.size or len(x) != len(xs[0])
                       or x.shape[1]+1 != d or np.iscomplexobj(x)
                       for x, d in zip(xs, self.dims))):
            raise ValueError("Expected aligned nonempty real views in model order")
        n = len(xs[0])
        ranks = [f.shape[1] for f in self.factors] or self.dims
        split, width = _query_split(ranks, self.core.shape[1])
        if batch_size is None:
            batch_size = max(1, 4_000_000 // max(width, sum(self.dims)))
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        batch_size = min(n, int(batch_size))
        _capacity(batch_size * width, "Query contraction")
        if n == batch_size:
            return _query_scores(xs, self.factors, self.core, split)
        out = np.empty((n, self.core.shape[1]))
        for i in range(0, n, batch_size):
            block = [x[i:i+batch_size] for x in xs]
            out[i:i+batch_size] = _query_scores(block, self.factors, self.core, split)
        return out

    def compact(self):
        """Export a vMSTF predictor using just the nonzero product rows.

        Keep a row if any output coefficient differs from zero. This
        snapshots the fitted coefficients and never uses a gate threshold.
        """
        if self.factors:
            raise ValueError("compact() requires a vMSTF model without latent factors")
        from mstf.restricted import RestrictedModel
        active = np.flatnonzero(np.any(self.core != 0., axis=1))
        terms = np.column_stack(np.unravel_index(active, self.dims))
        return RestrictedModel(self.dims, terms, self.core[active], list(self.history),
                               [s[active] for s in self.scales])

    def predict_tasks(self, views, *, batch_size=None):
        """Score different rows for each task with two unaugmented views.

        Each array has shape (tasks, rows, features). Return (tasks, rows)
        in model order without forming cross-task prediction matrices.
        """
        if len(views) != 2 or len(self.dims) != 2:
            raise ValueError("Task-specific scoring requires two views")
        tasks = self.core.shape[1]
        xs = [np.asarray(x) for x in views]
        if (any(x.ndim != 3 or not x.size or x.shape[0] != tasks
                or x.shape[2]+1 != d or x.dtype.kind not in "iufb"
                or not np.isfinite(x).all() for x, d in zip(xs, self.dims))
                or xs[0].shape[1] != xs[1].shape[1]):
            raise ValueError("Expected aligned task by row by feature arrays")
        n = xs[0].shape[1]
        ranks = [f.shape[1] for f in self.factors] or self.dims
        scale = tasks * max(*ranks, *self.dims)
        if batch_size is None:
            batch_size = max(1, 2_000_000 // scale)
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("Use a positive integer batch size")
        # Keep slice arithmetic in Python integers even for int8/uint8 input.
        batch_size = min(n, int(batch_size))
        _capacity(batch_size*scale, "Task-specific predictions")
        g = self.core.T.reshape(tasks, *ranks)
        # Contract the larger rank first to leave a narrow row buffer.
        left, right = (0, 1) if ranks[0] >= ranks[1] else (1, 0)
        if left:
            g = g.swapaxes(1, 2)
        # Keep task blocks small even when an explicit batch covers many
        # rows. A task may need more than the target on its own.
        # Fold F_left into G only when that costs no more than applying
        # G to all projected rows and the folded matrix fits a row block.
        fold = bool(self.factors) and self.dims[left] <= batch_size
        width = max(batch_size*(ranks[right] if fold else max(ranks)), len(self.core))
        chunk = max(1, 64_000 // width)
        out = np.empty((tasks, n))
        for t in range(0, tasks, chunk):
            ids = slice(t, t+chunk)
            # Stored cores interleave tasks. Pack once for all row blocks.
            core = np.ascontiguousarray(g[ids])
            if fold:
                core = self.factors[left] @ core
            for start in range(0, n, batch_size):
                rows = slice(start, start+batch_size)
                a = xs[left][ids, rows].astype(float, copy=False)
                b = xs[right][ids, rows].astype(float, copy=False)
                target = out[ids, rows]
                if self.factors and not fold:
                    f = self.factors[left]
                    u = a @ f[1:]
                    u += f[0]
                    u = u @ core
                else:
                    # Keep the intercept separate from the feature matrix.
                    u = a @ core[:, 1:]
                    u += core[:, :1]
                if self.factors:
                    h = self.factors[right]
                    v = b @ h[1:]
                    v += h[0]
                    np.einsum("tni,tni->tn", u, v, out=target)
                    del v
                else:
                    np.einsum("tni,tni->tn", u[:, :, 1:], b, out=target)
                    target += u[:, :, 0]
                del u
        return out

    def feature_norms(self):
        """Frobenius norm of each feature slice across other views and tasks.

        Each result vector starts with the constant. Factorized MSTF uses
        only latent-sized contractions even when weights() would be too big.
        """
        if not self.factors:
            squares = np.square(self.core.reshape(*self.dims, -1))
            return [np.sqrt(squares.sum(axis=tuple(j for j in range(squares.ndim)
                                                    if j != v)))
                    for v in range(len(self.dims))]
        ranks = [f.shape[1] for f in self.factors]
        core = self.core.reshape(*ranks, -1)
        # Left multiplication by the thin Q preserves the Frobenius norm
        # along each other mode. No inverse is needed for deficient factors.
        reduced = [np.linalg.qr(f, mode="r") for f in self.factors]
        norms = []
        for v, f in enumerate(self.factors):
            h = core
            for j, r in enumerate(reduced):
                if j != v:
                    h = np.moveaxis(np.tensordot(r, h, axes=(1, j)), 0, j)
            unfold = np.moveaxis(h, v, 0).reshape(ranks[v], -1)
            # Compress the remaining columns too, retaining exact zero rows.
            small = np.linalg.qr(unfold.T, mode="r")
            norms.append(np.linalg.norm(f @ small.T, axis=1))
        return norms

    def weights(self, max_entries=10_000_000):
        """Materialize weights for diagnostics only. Last axis is task."""
        if prod(self.dims) * self.core.shape[1] > max_entries:
            raise MemoryError("Explicit tensor too large. Use predict() instead")
        if not self.factors:
            return self.core.reshape(*self.dims, -1)
        w = self.core.reshape(*(f.shape[1] for f in self.factors), -1)
        for v, f in enumerate(self.factors):
            w = np.moveaxis(np.tensordot(f, w, axes=(1, v)), 0, v)
        return w


def _init(data, ranks, rng):
    """Training-only initialization. Use per-view regression directions first."""
    factors = []
    for v, r in enumerate(ranks):
        d = data[0][0][v].shape[1]
        signal = np.hstack([xs[v].T @ y / len(y) for xs, y in data])
        if r == 1:
            # Retain a bias plus the leading supervised direction. A pure
            # constant would initially switch off the entire view.
            direction = np.linalg.svd(signal[1:], full_matrices=False)[0][:, :1]
            factors.append(np.vstack([np.ones((1, 1)), direction]) / np.sqrt(2))
            continue
        if signal.shape[1] > r:
            signal = np.linalg.svd(signal, full_matrices=False)[0][:, :r]
        # Complete the basis with random directions. Include a constant for bias.
        basis = np.column_stack((np.eye(d, 1), signal, rng.normal(size=(d, r))))
        factors.append(np.linalg.qr(basis[:, :r])[0])
    return factors


def _solve_cores(data, factors, reg, *, with_loss):
    """Use each group's projected design for the solve and optional residual."""
    blocks, loss = [], 0.
    for xs, y in data:
        design = _outer(_project(xs, factors))
        block = _ridge(design, y, 2 * len(y) * reg)
        if with_loss:
            loss += np.sum((design @ block - y)**2) / (2 * len(y))
        blocks.append(block)
        del design
    return (blocks[0] if len(blocks) == 1 else np.hstack(blocks)), loss


def _cores(data, factors, reg):
    return _solve_cores(data, factors, reg, with_loss=False)[0]


def _loss(data, factors, core):
    loss = 0.
    start = 0
    for xs, y in data:
        stop = start + y.shape[1]
        err = _outer(_project(xs, factors)) @ core[:, start:stop] - y
        loss += np.sum(err ** 2) / (2 * len(y))
        start = stop
    return loss


def _factor_step(data, factors, core, v, scale, reg):
    rows = sum(y.size for _, y in data)
    if rows * factors[v].size > 12_000_000:
        raise MemoryError("Large ALS design. Use solver='lbfgs' with k=2 or reduce ranks")
    design = np.empty((rows, factors[v].size))
    labels = np.empty((rows, 1))
    start = offset = 0
    for xs, y in data:
        stop = start + y.shape[1]
        h = _derivative(xs, factors, core[:, start:stop], v)
        x = xs[v] * scale
        # Fill the final contiguous design directly, in sample/task order.
        sl = slice(offset, offset+y.size)
        block = design[sl].reshape(*y.shape, *factors[v].shape)
        np.multiply(x[:, None, :, None], h.transpose(0, 2, 1)[:, :, None, :], out=block)
        root = np.sqrt(len(y))
        block /= root
        np.divide(y, root, out=labels[sl].reshape(y.shape))
        offset += y.size
        start = stop
    c = _ridge(design, labels, 2 * reg)
    return scale[:, None] * c.reshape(factors[v].shape)


def _options(penalties, count, k, max_iter, tol):
    if len(penalties) != count or not all(np.isfinite(x) and x > 0 for x in penalties):
        raise ValueError(f"Expected {count} finite positive penalties")
    if k not in (1, 2) or max_iter < 1 or not np.isfinite(tol) or tol < 0:
        raise ValueError("Require k=1 or 2, max_iter >= 1 and tol >= 0")


def _stop(hist, tol):
    return len(hist) >= 3 and hist[-2] - hist[-1] <= tol * hist[-2]


def fit_mstf(groups, penalties=(.1, .1, .1), alpha=.2, *, ranks=None, k=2,
             seed=0, max_iter=1000, tol=1e-4, solver="als", init="random"):
    """Fit Eq. (12), p=2. ALS supports k=1,2. L-BFGS supports k=2.

    The default 'als' contracts task derivatives before assembling the
    ridge system when many tasks share rows. 'als_direct' always uses
    the original explicit factor design, useful for numerical checks.

    For two views with the same sample and task counts per group,
    'paired' batches ALS and 'balanced' also normalizes the factor units
    after each sweep by minimizing the regularizer at fixed predictions.

    'profiled' uses two-view L-BFGS with k=2 and solves the cores
    analytically at every evaluation. It supports unequal group sizes.
    'profiled_dual' uses the same objective in sample coordinates for
    two or more views and returns a DualModel without forming any core.

    'dual' uses sample-space ALS, returning a DualModel with predict(),
    feature_norms() and an optional size-checked materialize() method.
    This mode is intended for large rank products and modest sample counts.

    init is 'random', 'supervised', or a list of finite initial factors.
    Each initial factor has one row per augmented coordinate and one
    column per latent dimension, with gates already folded into it.
    """
    _options(penalties, 3, k, max_iter, tol)
    data, dims = _groups(groups)
    if ranks is None:
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        ranks = [max(1, int(alpha * d)) for d in dims]
    if len(ranks) != len(dims) or any(int(r) != r or r < 1 or r > d
                                      for d, r in zip(dims, ranks)):
        raise ValueError("Each rank must be in [1, view dimension + 1]")
    ranks = list(map(int, ranks))
    ncols = sum(y.shape[1] for _, y in data)
    if solver not in ("dual", "profiled_dual"):
        _capacity(prod(ranks) * ncols, "Core")
        _capacity(max(len(y) for _, y in data) * prod(ranks), "Projected design")
    _capacity(sum(d * r for d, r in zip(dims, ranks)), "Factors")
    if solver == "lbfgs":
        _capacity(prod(ranks) * ncols + sum(d * (r + 1) for d, r in zip(dims, ranks)),
                  "L-BFGS parameters", limit=1_000_000)
        if len(ranks) == 2:
            _capacity(max(y.size for _, y in data) * max(ranks), "Gradient contraction")
    a, b, c = penalties
    rng = np.random.default_rng(seed)
    if isinstance(init, (tuple, list)):
        fs = [np.array(f, dtype=float, copy=True) for f in init]
        if len(fs) != len(dims) or any(
                f.shape != (d, r) or not np.isfinite(f).all()
                for f, d, r in zip(fs, dims, ranks)):
            raise ValueError("Expected one finite augmented factor per view with the selected ranks")
    elif init == "random":
        fs = [rng.normal(scale=np.sqrt(2), size=(d, r)) for d, r in zip(dims, ranks)]
    elif init == "supervised":
        fs = _init(data, ranks, rng)
    else:
        raise ValueError("Unknown initialization")
    if solver in ("profiled", "profiled_dual") and k == 2:
        from mstf.profiled import solve
        return solve(data, dims, fs, penalties, max_iter, tol, implicit=solver == "profiled_dual")
    if solver == "dual":
        from mstf.dual_core import solve
        return solve(data, dims, fs, penalties, k, max_iter, tol)
    if solver == "lbfgs" and k == 2:
        return _lbfgs(data, dims, fs, penalties, max_iter, tol)
    if solver in ("paired", "balanced"):
        from mstf.paired_als import solve
        return solve(data, dims, fs, penalties, k, max_iter, tol, solver == "balanced")
    if solver == "als":
        from mstf.factor_gram import plan
        steps = plan(data, fs)
    elif solver == "als_direct":
        steps = [_factor_step] * len(fs)
    else:
        raise ValueError("Use 'als', 'als_direct', 'dual', 'paired', 'balanced', or use 'profiled', 'profiled_dual' or 'lbfgs' with k=2")
    g = _cores(data, fs, c)
    hist = []
    for _ in range(max_iter):
        old = fs.copy()
        for v, f in enumerate(fs):
            scale = _scale(f, a, b, k)
            fs[v] = steps[v](data, fs, g, v, scale, b)
        new, loss = _solve_cores(data, fs, c, with_loss=True)
        value = (loss + c * np.sum(new ** 2)
                 + sum(_penalty(f, a, b, k) for f in fs))
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite ALS objective. Rescale views and targets.")
        if hist and value > hist[-1]:
            fs = old
            break
        g = new
        hist.append(float(value))
        if _stop(hist, tol):
            break
    return Model(dims, fs, g, hist, [_scale(f, a, b, k) for f in fs])


class _ProductRows:
    """Scaled row solves for small, wide or uncached groups."""

    def __init__(self, x, y):
        self.x, self.y = x, y
        self.n, self.tasks = y.shape

    def _step(self, active, s, b, w):
        if active.size:
            if len(s) == self.x.shape[1]:
                xa = self.x * s
            else:
                # Integer indexing returns an independent copy.
                xa = self.x[:, active]
                xa *= s
            coef = _ridge(xa, self.y, 2 * self.n * b)
            w[active] = s[:, None] * coef
            err = xa @ coef - self.y
        else:
            err = self.y
        return np.sum(err ** 2) / (2 * self.n)


def _product_paths(data, max_iter, budget=4_000_000):
    """Budget the Gram and right-hand side independently for each group."""
    from mstf.aligned import _RidgePath

    paths = []
    for xs, y in data:
        x = _outer(xs)
        n, p = x.shape
        cost = p * (p + y.shape[1])
        if max_iter > 1 and n >= 2*p and x.size >= 4096 and cost <= budget:
            try:
                paths.append(_RidgePath(x, y))
                budget -= cost
                continue
            except ValueError:
                # Unscaled moments may overflow even if the gated rows fit.
                pass
        paths.append(_ProductRows(x, y))
    return paths


def _fit_products(paths, scale, penalties, k, max_iter, tol):
    """All groups share the gates and update them after a complete sweep."""
    a, b = penalties
    tasks = sum(path.tasks for path in paths)
    hist = []
    for _ in range(max_iter):
        active = np.flatnonzero(scale > 1e-12)
        s = scale[active]
        new = np.zeros((len(scale), tasks))
        value, start = 0., 0
        for path in paths:
            stop = start + path.tasks
            value += path._step(active, s, b, new[:, start:stop])
            start = stop
        value += _penalty(new, a, b, k)
        if not np.isfinite(value):
            raise ValueError("Non-finite objective. Check data and penalties.")
        if hist and value > hist[-1]:
            break
        combined = new
        scale = _scale(combined, a, b, k)
        hist.append(float(value))
        if _stop(hist, tol):
            break
    return combined, hist, scale


def fit_vmstf(groups, penalties=(1e3, 1.), *, k=1, max_iter=1000, tol=1e-4,
              init_scale=None):
    """Fit Eq. (9), p=2. Share a Cholesky factor across aligned tasks.

    An optional flat, strictly positive gate vector follows the same
    row-major interaction order as the design. The default is all ones.
    For tall groups, reuse the unscaled Gram and right-hand side across
    iterations. Short or wide groups retain the direct row solver.
    """
    _options(penalties, 2, k, max_iter, tol)
    data, dims = _groups(groups)
    if prod(dims) * sum(len(y) + y.shape[1] for _, y in data) > 25_000_000:
        raise MemoryError("Full interactions too large for vMSTF. Use fit_mstf")
    scale = np.ones(prod(dims)) if init_scale is None else np.asarray(init_scale, float)
    if (scale.shape != (prod(dims),) or not np.isfinite(scale).all()
            or np.any(scale <= 1e-12)):
        raise ValueError("One positive initial gate above 1e-12 per interaction required")
    paths = _product_paths(data, max_iter)
    del data
    core, hist, scale = _fit_products(paths, scale, penalties, k, max_iter, tol)
    return Model(dims, [], core, hist, [scale])


def _parts(params, shapes):
    """Views into the optimizer vector, in gate/factor order and then core."""
    offset = 0
    parts = []
    for shape in shapes:
        end = offset + prod(shape)
        parts.append(params[offset:end].reshape(shape))
        offset = end
    return parts


def _objective(params, shapes, data, penalties, moments=None):
    """Joint value and analytical gradients without a factor-sized Gram matrix."""
    a, b, c = penalties
    parts = _parts(params, shapes)
    scales, cs, g = parts[:-1:2], parts[1:-1:2], parts[-1]
    factors = [s * f for s, f in zip(scales, cs)]
    grads = [np.zeros(f.shape, dtype=f.dtype) for f in factors]
    dg = 2 * c * g
    val = c * (g ** 2).sum()
    start = 0
    if moments is not None:
        value, grads, core_grad = moments.loss_grad(factors, g)
        val += value
        dg += core_grad
    for xs, y in data:
        end = start + y.shape[1]
        core = g[:, start:end]
        zs = _project(xs, factors)
        # Differentiate each prefix once. Ranks of one can make the sum
        # of prefix lengths unusually large, so cap that extra storage.
        ranks = [u.shape[1] for u in zs]
        if len(zs) == 2:
            _capacity(len(y) * prod(ranks), "Row product")
            # No reduction. Keep the same C-order design and matrix products
            # as the explicit row-wise outer product, even for narrow ranks.
            z = np.einsum("ni,nj->nij", *zs, order="C").reshape(len(y), -1)
        else:
            keep = len(y)*sum(np.cumprod(ranks[:-1])) <= 12_000_000
            prefixes = [] if keep else None
            z = _outer(zs, prefixes)
        err = z @ core
        err -= y
        val += (err ** 2).sum() / (2 * len(y))
        err /= len(y)
        dg[:, start:end] += z.T @ err
        del z
        if len(zs) == 2:
            tensor = core.reshape(*ranks, -1)
            for v, x in enumerate(xs):
                other = zs[1-v]
                unfold = tensor if v else tensor.swapaxes(0, 1)
                h = (other @ unfold.reshape(other.shape[1], -1)).reshape(len(y), ranks[v], -1)
                grads[v] += x.T @ np.einsum("nrt,nt->nr", h, err)
                del h  # free before allocating the next view's derivative
        else:
            dz = err @ core.T
            for v in range(len(zs)-1, 0, -1):
                prev = prefixes.pop() if keep else _outer(zs[:v])
                block = dz.reshape(len(y), -1, ranks[v])
                grads[v] += xs[v].T @ np.einsum("np,npr->nr", prev, block)
                dz = np.einsum("npr,nr->np", block, zs[v])
            grads[0] += xs[0].T @ dz
        start = end
    out = []
    for s, f, df in zip(scales, cs, grads):
        val += a * (s ** 2).sum() + b * (f ** 2).sum()
        out.extend([(2 * a * s + (df * f).sum(axis=1, keepdims=True)).ravel(),
                    (2 * b * f + s * df).ravel()])
    return val, np.concatenate(out + [dg.ravel()])


def _lbfgs(data, dims, fs, penalties, max_iter, tol, moments=None):
    a, b, c = penalties
    params = []
    for f in fs:
        s = np.maximum(_scale(f, a, b, 2), 1e-6)[:, None]
        params.extend((s, f / s))
    params.append(_cores(data, fs, c) if moments is None else moments.initial_core(fs, c))
    shapes = [p.shape for p in params]
    x = np.concatenate([p.ravel() for p in params])
    hist = []

    def record(intermediate_result):
        hist.append(float(intermediate_result.fun))
        if _stop(hist, tol):
            raise StopIteration

    result = minimize(_objective, x, args=(shapes, data, penalties, moments), method="L-BFGS-B",
                      jac=True, callback=record,
                      options={"ftol": 0., "gtol": 1e-8, "maxiter": max_iter})
    if result.status not in (0, 1, 99):
        raise RuntimeError(result.message)
    parts = _parts(result.x, shapes)
    # The sign of an unconstrained gate is absorbed into its row of C.
    fs = [s * f for s, f in zip(parts[:-1:2], parts[1:-1:2])]
    return Model(dims, fs, parts[-1], hist or [float(result.fun)],
                 [np.abs(s.ravel()) for s in parts[:-1:2]])
