"""Working-set solver for aligned two-view vMSTF with quadratic gates."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from mstf.model import _capacity, _groups, _options, _scale
from mstf.restricted import RestrictedModel, _select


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
    for i in range(1, max_iter+1):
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


def fit_screened_vmstf(views, targets, penalties, *, tol=1.e-6,
                       max_iter=400, max_rounds=8, additive=False):
    """Solve the k=2 vMSTF objective on two aligned, unaugmented views.

    Begin with the bias and main effects. Add violating products after each
    restricted solve. The absolute primal-dual gap covers *all* products,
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
    data, dims = _groups([(views, targets)])
    xs, y = data[0]
    a, b = [u[:, 1:] for u in xs]
    n, tasks = y.shape
    d, e = a.shape[1], b.shape[1]
    _capacity((d+e)**2, "Working Gram", 4_000_000)
    _capacity((n+tasks)*(d+e), "Working design")
    penalty = 2. * np.sqrt(penalties[0]) * np.sqrt(penalties[1])
    reference = .5 * np.sum(y*y) / n
    if not np.isfinite(reference) or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Rescale targets or penalties")
    terms = np.array([(i, 0) for i in range(1, d+1)] + [(0, j) for j in range(1, e+1)])
    w = np.zeros((d+e, tasks))
    history, iterations = [], 0
    for k in range(max_rounds):
        x = _select(xs, terms)
        bias, w, steps = _solve(x, y, w, penalty, .01 * tol, max_iter)
        iterations += steps
        residual = y - x @ w - bias
        largest = max(_norms(x.T @ residual / n).max(), np.linalg.norm(residual.mean(0)))
        del x
        if not additive:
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
        cross[ids[:, 0], ids[:, 1]] = 0.
        new = np.argwhere(cross > penalty) + 1
        if not len(new):
            break
        size = len(terms) + len(new)
        _capacity(size**2, "Working Gram", 4_000_000)
        _capacity((n+tasks)*size, "Working design")
        terms = np.vstack((terms, new))
        w = np.vstack((w, np.zeros((len(new), tasks))))
    terms = np.vstack(([[0, 0]], terms))
    weights = np.vstack((bias, w))
    keep = np.any(weights != 0, axis=1)
    core = weights[keep]
    gates = _scale(core, *penalties, 2)
    return ScreenedModel(dims, terms[keep], core, history, [gates],
                         float(gap), bool(gap <= tol * reference), iterations)
