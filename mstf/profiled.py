"""MSTF with exact ridge elimination of every task core."""
import numpy as np
from scipy.optimize import minimize

from mstf.model import Model, _capacity, _ridge, _stop
from mstf.dual_core import DualModel, _cross, _dual_fit, _suffixes


def _pieces(x, shapes):
    offset = 0
    for d, r in shapes:
        block = x[offset:offset+d*(r+1)].reshape(d, r+1)
        yield block[:, :1], block[:, 1:]
        offset += block.size


def _evaluate(x, shapes, data, rho, c):
    """Return value, derivative, folded factors and minimizing cores.

    rho = sqrt(lambda1 * lambda2). Optimizer variables use equal penalty
    weights on the gate and direction, an invertible rescaling for k=2.
    """
    parts = list(_pieces(x, shapes))
    factors = [s*f for s, f in parts]
    grads = [np.zeros_like(f) for f in factors]
    value = rho * (x @ x)
    cores = []
    for (left, right), y in data:
        n = len(y)
        a, b = left @ factors[0], right @ factors[1]
        design = (a[:, :, None]*b[:, None, :]).reshape(n, -1)
        core = _ridge(design, y, 2*n*c)
        cores.append(core)
        residual = design @ core - y
        value += np.sum(residual**2)/(2*n) + c*np.sum(core**2)
        # At a ridge optimum the partial derivative w.r.t. the core is
        # zero. Differentiate the design at fixed core only.
        d = (residual @ core.T).reshape(n, a.shape[1], b.shape[1])
        grads[0] += left.T @ np.einsum('nij,nj->ni', d, b) / n
        grads[1] += right.T @ np.einsum('nij,ni->nj', d, a) / n
    flat = _derivative(x, shapes, parts, grads, rho)
    if not np.isfinite(value):
        raise ArithmeticError("Non-finite profiled objective. Check input scales.")
    return float(value), flat, factors, np.hstack(cores)


def _derivative(x, shapes, parts, grads, rho):
    flat = np.empty_like(x)
    for (ds, df), (s, f), g in zip(_pieces(flat, shapes), parts, grads):
        ds[:, 0] = np.einsum('ij,ij->i', g, f)
        df[:] = s*g
    flat += (2*rho)*x
    if not np.isfinite(flat).all():
        raise ArithmeticError("Non-finite profiled gradient. Check input scales.")
    return flat


def _implicit(x, shapes, data, rho, c):
    """Exact derivative of c tr[Y.T (K + 2nc I)^(-1) Y]."""
    parts = list(_pieces(x, shapes))
    factors = [s*f for s, f in parts]
    grads = [np.zeros_like(f) for f in factors]
    refs, coef, value = _dual_fit(data, factors, c)
    value += rho * (x @ x)
    for (xs, _), z, alpha in zip(data, refs, coef):
        # Each projection appears on both sides of a symmetric Gram.
        # Avoid dividing by an individual kernel, which may contain zeros.
        cache = len(alpha)**2 * len(z) <= 6_000_000
        suffix = _suffixes(z) if cache else None
        common = (-2*c)*(alpha @ alpha.T)
        for j, h in enumerate(z):
            if cache:
                partial = common if suffix[j] is None else common*suffix[j]
            else:
                partial = common*_cross(z, z, skip=j)
            grads[j] += xs[j].T @ (partial @ h)
            if cache and j+1 < len(z):
                common *= h @ h.T
    if not np.isfinite(value):
        raise ArithmeticError("Non-finite profiled objective. Check input scales.")
    return float(value), _derivative(x, shapes, parts, grads, rho), factors, (refs, coef)


def solve(data, dims, fs, penalties, max_iter, tol, *, implicit=False):
    """Use the MSTF objective with p=k=2 and positive penalties."""
    if not implicit and len(dims) != 2:
        raise ValueError("Profiled fitting requires exactly two views")
    a, b, c = penalties
    shapes = [f.shape for f in fs]
    _capacity(sum(d*(r+1) for d, r in shapes), "Profiled parameter vector", 1_000_000)
    width = fs[0].shape[1]*fs[1].shape[1]
    if implicit:
        _capacity(max(len(y)**2 for _, y in data), "Dual core Gram", 4_000_000)
        _capacity(sum(len(y) for _, y in data)*sum(r for _, r in shapes),
                  "Stored projections", 12_000_000)
    elif min(width, max(len(y) for _, y in data)) > 4096:
        raise MemoryError("Profiled fitting requires a direct ridge solve")
    initial = []
    for f in fs:
        s = np.sqrt(np.linalg.norm(f, axis=1, keepdims=True)).clip(min=1.e-6)
        initial.append(np.column_stack((s, f/s)).ravel())
    x0 = np.concatenate(initial)
    rho = np.sqrt(a)*np.sqrt(b)
    history = []

    evaluate = _implicit if implicit else _evaluate

    def objective(x):
        return evaluate(x, shapes, data, rho, c)[:2]

    def record(intermediate_result):
        history.append(float(intermediate_result.fun))
        if _stop(history, tol):
            raise StopIteration

    result = minimize(objective, x0, method="L-BFGS-B", jac=True, callback=record,
                      options=dict(ftol=0., gtol=1.e-8, maxiter=max_iter))
    if result.status not in (0, 1, 99):
        raise RuntimeError(result.message)
    value, _, factors, core = evaluate(result.x, shapes, data, rho, c)
    # Convert the two regularization weights back to the original units.
    scales = [np.abs(s[:, 0])*(np.sqrt(b)/np.sqrt(a))**.5
              for s, _ in _pieces(result.x, shapes)]
    if implicit:
        refs, coef = core
        return DualModel(dims, factors, refs, coef, history or [value], scales)
    return Model(dims, factors, core, history or [value], scales)
