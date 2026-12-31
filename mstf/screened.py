"""Working-set solver for aligned two-view vMSTF with quadratic gates."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from mstf.model import _capacity, _options
from mstf.restricted import RestrictedModel

_BLOCK_ENTRIES = 262_144


@dataclass
class ScreenedModel(RestrictedModel):
    """Sparse predictor. Each history entry follows one working-set solve."""
    dual_gap: float
    converged: bool
    iterations: int


def _norms(x):
    return np.sqrt(np.einsum("ij,ij->i", x, x))


def _prox(x, threshold):
    # Use a zero multiplier for rows at or below the group threshold.
    return x * (1. - threshold / np.maximum(_norms(x), threshold))[:, None]


def _solve(x, y, w, penalty, tol, max_iter):
    """Accelerated proximal steps, minimizing the penalized bias exactly."""
    n = len(y)
    gram = x.T @ x / n
    rhs = x.T @ y / n
    mx, my = x.mean(0), y.mean(0)
    # Change coordinates, including the penalty, so that main effects
    # and rarer products have comparable curvature. Zero columns stay zero.
    rms = np.sqrt(gram.diagonal())
    rms[rms == 0.] = 1.
    gram /= rms[:, None]
    gram /= rms
    rhs /= rms[:, None]
    mx /= rms
    w = w * rms[:, None]
    last = len(gram)-1
    lipschitz = eigh(gram, subset_by_index=(last, last), eigvals_only=True)[0]
    if lipschitz <= 0:
        return _prox(my[None], penalty), np.zeros_like(w), 0
    step = 1. / lipschitz
    threshold = step * penalty / rms
    z, age = w, 0
    # NumPy's narrow integer scalars can wrap at the inclusive endpoint.
    for i in range(1, int(max_iter)+1):
        bias = _prox((my - mx @ z)[None], penalty)
        grad = gram @ z - rhs + mx[:, None] * bias
        new = _prox(z - step * grad, threshold)
        delta = new - w
        w = new
        if np.linalg.norm(delta) <= tol * max(1., np.linalg.norm(w)):
            break
        if np.sum((z - w)*delta) > 0:
            age = 0
        z = w + (age / (age + 3.)) * delta
        age += 1
    return _prox((my - mx @ w)[None], penalty), w / rms[:, None], i


def _cross_norms(a, b, residual):
    """Per-product norm of the correlations over outputs, without a row design."""
    squared = np.zeros((a.shape[1], b.shape[1]))
    for row in residual.T:
        corr = a.T @ (b * row[:, None])
        squared += corr * corr
    return np.sqrt(squared) / len(a)


def _rescan(a, b, residual, penalty, previous, norms):
    """Recheck only products that can cross the penalty since the last scan."""
    old_residual, old_bounds = previous
    n, tasks = residual.shape
    delta = residual - old_residual
    change = np.linalg.norm(delta, 2 if tasks <= 32 else "fro")
    # For product x, ||x'R|| <= ||x'R_old|| + ||x|| ||R-R_old||_2.
    # Inflate the change for roundoff, then evaluate uncertain entries exactly.
    magnitude = np.linalg.norm(residual) + np.linalg.norm(old_residual)
    pad = 32*np.finfo(float).eps*(n+tasks)*magnitude
    bounds = old_bounds + norms * ((change + pad) / n)
    possible = bounds >= penalty
    if possible.sum() > possible.size // 5:
        return _cross_norms(a, b, residual)
    # Combine nearby workloads into small rectangular matrix products.
    # Include all task columns at once, limiting temporary storage.
    counts = possible.sum(axis=0)
    cols = np.flatnonzero(counts)
    cols = cols[np.argsort(-counts[cols])]
    block = min(8, _BLOCK_ENTRIES // (max(n, a.shape[1])*tasks))
    for start in range(0, len(cols), block):
        j = cols[start:start+block]
        i = np.flatnonzero(possible[:, j].any(axis=1))
        weighted = (b[:, j, None] * residual[:, None, :]).reshape(n, -1)
        corr = (a[:, i].T @ weighted).reshape(len(i), len(j), tasks)
        bounds[np.ix_(i, j)] = np.sqrt(np.einsum("ijk,ijk->ij", corr, corr)) / n
    return bounds


def _design(a, b, pairs):
    """Write main effects once and gather only the working products."""
    n, d = a.shape
    width = d + b.shape[1]
    x = np.empty((n, width + len(pairs)), order="F")
    x[:, :d], x[:, d:width] = a, b
    if len(pairs):
        i, j = pairs.T - 1
        x[:, width:] = a[:, i]
        x[:, width:] *= b[:, j]
        if not np.isfinite(x[:, width:]).all():
            raise ValueError("Non-finite products. Rescale input views.")
    return x


def fit_screened_vmstf(views, targets, penalties, *, tol=1.e-6,
                       max_iter=400, max_rounds=8, additive=False):
    """Solve the k=2 vMSTF objective on two aligned, unaugmented views.

    Begin with the bias and main effects. Add violating products after each
    restricted solve, prioritizing the largest violations if the full batch
    would exceed the memory guards. The absolute gap covers *all* products,
    or only the additive model when additive=True. Inspect converged before
    treating the result as within tol times the zero-model objective.
    """
    if (not isinstance(max_iter, (int, np.integer))
            or not isinstance(max_rounds, (int, np.integer)) or max_rounds < 1
            or tol <= 0 or len(views) != 2):
        raise ValueError("Expected two views, positive tolerance and iteration limits")
    if np.iscomplexobj(targets) or any(np.iscomplexobj(x) for x in views):
        raise ValueError("Expected real views and targets")
    _options(penalties, 2, 2, max_iter, tol)
    # The bias has its own update. Avoid allocating two augmented views.
    a, b = [np.asarray(u, dtype=float) for u in views]
    y = np.asarray(targets, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in (a, b, y)):
        raise ValueError("Expected nonempty finite views and targets")
    if len(a) != len(b) or len(a) != len(y):
        raise ValueError("Views and targets must have aligned rows")
    n, tasks = y.shape
    d, e = a.shape[1], b.shape[1]
    dims = d+1, e+1
    limit = min(2000, 25_000_000 // (n+tasks))
    _capacity(d+e, "Working width", limit)
    lam1, lam2 = map(float, penalties)
    penalty = 2. * np.sqrt(lam1) * np.sqrt(lam2)
    reference = .5 * np.sum(y*y) / n
    if not np.isfinite(reference) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Rescale targets or penalties")
    terms = np.array([(i, 0) for i in range(1, d+1)] + [(0, j) for j in range(1, e+1)])
    w = np.zeros((d+e, tasks))
    history, iterations = [], 0
    previous = norms = None
    rescan = d*e >= 1024 and max(n, d)*tasks <= _BLOCK_ENTRIES
    for k in range(max_rounds):
        x = _design(a, b, terms[d+e:])
        bias, w, steps = _solve(x, y, w, penalty, .01 * tol, max_iter)
        iterations += steps
        residual = y - x @ w - bias
        largest = max(_norms(x.T @ residual / n).max(), np.linalg.norm(residual.mean(0)))
        del x
        if not additive:
            if previous is not None and rescan and norms is None:
                with np.errstate(over="ignore", invalid="ignore"):
                    norms = np.sqrt((a*a).T @ (b*b))
                # Extreme scales can overflow or underflow squared products.
                rescan = np.isfinite(norms).all() and norms.min() > np.sqrt(np.finfo(float).tiny)
            if previous is not None and rescan:
                cross = _rescan(a, b, residual, penalty, previous, norms)
            else:
                cross = _cross_norms(a, b, residual)
            if not np.isfinite(cross).all():
                raise ArithmeticError("Nonfinite product correlations. Rescale the inputs.")
            largest = max(largest, cross.max())
        value = .5 * np.sum(residual**2)/n + penalty * (_norms(w).sum() + np.linalg.norm(bias))
        # The scaled residual is feasible for every group in this objective.
        scale = penalty / max(largest, penalty)
        dual = scale * np.sum(residual * (y - .5*scale*residual)) / n
        if not np.isfinite(value + dual + largest):
            raise ArithmeticError("Nonfinite working-set statistics. Rescale the inputs.")
        gap = max(0., value - dual)
        history.append(float(value))
        if gap <= tol * reference or additive or k+1 == max_rounds:
            break
        ids = terms[d+e:] - 1
        if rescan:
            previous = residual, cross
        violations = cross > penalty
        violations[ids[:, 0], ids[:, 1]] = False
        new = np.flatnonzero(violations)
        if not new.size:
            break
        room = limit - len(terms)
        if room == 0:
            raise MemoryError("Working set full. Increase penalties or reduce features.")
        if len(new) > room:
            take = min(room, max(64, len(terms)))
            new = new[np.argsort(-cross.ravel()[new], kind="stable")[:take]]
        new = np.column_stack(np.unravel_index(new, cross.shape)) + 1
        terms = np.vstack((terms, new))
        w = np.vstack((w, np.zeros((len(new), tasks))))
    terms = np.vstack(([[0, 0]], terms))
    weights = np.vstack((bias, w))
    keep = np.any(weights != 0, axis=1)
    core = weights[keep]
    # Take fourth roots before division. The ratio lam2 / lam1 can
    # overflow even when the group penalty and optimal gates are finite.
    gates = np.sqrt(np.hypot.reduce(core, axis=1)) * (lam2**.25 / lam1**.25)
    if not np.isfinite(gates).all() or np.any(gates <= 0.):
        raise ArithmeticError("Unrepresentable gates. Rescale inputs or penalties.")
    return ScreenedModel(dims, terms[keep], core, history, [gates],
                         float(gap), bool(gap <= tol * reference), iterations)
