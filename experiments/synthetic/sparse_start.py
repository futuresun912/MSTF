"""Separable variance initialization for vMSTF on small two-view problems.

The pilot pools feature evidence across tasks without estimating any
low-rank factors. Final fitting is always the existing Eq. (9) solver.
"""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.linalg.lapack import dpotri

from mstf.model import _capacity, _groups, fit_vmstf
from experiments.synthetic.support import initial_gates
from experiments.synthetic.synthetic import generate, load, recovery


def _evidence(data, a, b, noise, *, symmetric=False, triangle=None):
    """Response and leverage terms for each feature, summed across tasks."""
    mag = np.zeros((len(a), len(b)))
    left = np.zeros_like(a)
    right = np.zeros_like(b)
    for (x, z), y in data:
        gx, gz = (x*a) @ x.T, (z*b) @ z.T
        kernel = gx * gz
        n, tasks = y.shape
        kernel.flat[::n+1] += noise * np.trace(kernel)/n
        factor = cho_factor(kernel, overwrite_a=True, check_finite=True)
        if symmetric:
            # POTRI overwrites the upper Cholesky factor with one triangle
            # of the symmetric inverse. The leverage terms need both halves.
            inv, info = dpotri(factor[0], lower=0, overwrite_c=True)
            if info:
                raise np.linalg.LinAlgError(f"Cholesky inversion failed (info={info})")
            idx = triangle if triangle is not None else np.tril_indices(n, -1)
            inv[idx] = inv.T[idx]
        else:
            inv = cho_solve(factor, np.eye(n), check_finite=False)
        # Diagonal of the log determinant derivative, one entry per feature.
        left += np.einsum('ni,ni->i', x, (inv*gz) @ x) * tasks
        right += np.einsum('ni,ni->i', z, (inv*gx) @ z) * tasks
        for coeff in (inv @ y).T:
            mag += ((x.T*coeff) @ z)**2
    return (mag @ b, left), (mag.T @ a, right)


def _update(old, stats, power):
    signal, leverage = stats
    ratio = np.divide(signal, leverage, out=np.zeros_like(old), where=leverage > 0.)
    updated = old * ratio**power
    if not np.isfinite(updated).all():
        raise ArithmeticError("Nonfinite pilot update")
    if not updated.any():
        return np.ones_like(old)
    return np.maximum(updated/updated.mean(), 1.e-10)


def pilot_scales(groups, *, steps=14, power=1.4, noise=1.e-4, symmetric=False):
    """Positive separable standard deviations, flattened in C order.

    With symmetric=True, compute only one triangle of the inverse with
    LAPACK POTRI and mirror it, avoiding solves against a dense identity.
    The pilot requires square sample matrices per group. Use the default
    vMSTF initializer for groups with large row counts.
    """
    if (not isinstance(steps, (int, np.integer)) or steps < 1
            or not np.isfinite(power) or power <= 0
            or not np.isfinite(noise) or noise <= 0):
        raise ValueError("Expected positive steps, power and noise")
    data, dims = _groups(groups)
    if len(dims) != 2:
        raise ValueError("The separable pilot requires two views")
    _capacity(dims[0]*dims[1], "Pilot feature pairs", limit=4_000_000)
    _capacity(max(len(y)**2 for _, y in data), "Pilot Gram", limit=4_000_000)
    a, b = [np.ones(d) for d in dims]
    triangle = None
    if symmetric and len({len(y) for _, y in data}) == 1:
        triangle = np.tril_indices(len(data[0][1]), -1)
    for _ in range(steps):
        u, v = _evidence(data, a, b, noise, symmetric=symmetric, triangle=triangle)
        a, b = _update(a, u, power), _update(b, v, power)
    return np.maximum(np.sqrt(np.outer(a, b).ravel()), 1.e-9)


def _gates(scales, exponent):
    return np.maximum(scales**exponent, 1.e-10)


def fit_sparse_start(groups, penalties=(10., .1), *, max_iter=3, tol=1.e-4, symmetric=False):
    """Short Eq. (9) fit after the pilot. Tuned for the synthetic scale."""
    groups = list(groups)
    gates = _gates(pilot_scales(groups, symmetric=symmetric), 1.3)
    return fit_vmstf(groups, penalties, init_scale=gates, max_iter=max_iter, tol=tol)


def development():
    """Replay the last pilot grid. Model selection uses responses only."""
    for seed in range(1200, 1208):
        data, _ = generate(seed)
        train = [([x[:80] for x in xs], y[:80]) for xs, y in data]
        scales = pilot_scales(train)
        for exponent in (.7, 1., 1.3):
            for lam in (.01, 1., 10., 100.):
                for sweeps in (1, 2, 3, 6):
                    model = fit_vmstf(train, (lam, lam*.01), max_iter=sweeps,
                                      init_scale=_gates(scales, exponent))
                    losses = []
                    for t, (xs, y) in enumerate(data):
                        pred = model.predict([x[80:] for x in xs])[:, t]
                        losses.append(np.sum((pred-y[80:])**2) / np.sum(y[80:]**2))
                    yield [seed, exponent, lam, sweeps, np.mean(losses)]


def _v2(data):
    return fit_vmstf(data, (100., 1.), init_scale=initial_gates(fit_vmstf(data)))


METHODS = {
    'default': fit_vmstf,
    'v2': _v2,
    'flat3': lambda data: fit_vmstf(data, (10., .1), max_iter=3),
    'pilot1': lambda data: fit_sparse_start(data, max_iter=1),
    'pilot3': fit_sparse_start,
    'pilot_full': lambda data: fit_sparse_start(data, max_iter=1000),
}


def study(data, truth, seed, repeats=3):
    timings = {name: [] for name in METHODS}
    models = {}
    order = list(METHODS)
    for r in range(repeats):
        for name in (order if r % 2 == 0 else order[::-1]):
            tic = process_time()
            model = METHODS[name](data)
            timings[name].append(process_time()-tic)
            models[name] = model
    for name in order:
        model = models[name]
        active, f1, auc, error = recovery(model, truth)
        yield [seed, name, len(model.history), active, f1, auc, error,
               model.history[0], model.history[-1], repeats, np.median(timings[name])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat", type=Path, nargs="?")
    parser.add_argument("--development", action="store_true")
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if args.development:
        with open(args.o or "sparse_start_dev.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["seed", "exponent", "lambda1", "sweeps", "validation_nmse"])
            writer.writerows(development())
    else:
        if not args.mat:
            parser.error("Pass the authors' synthetic.mat for the recovery study")
        with open(args.o or "sparse_start.csv", "w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["seed", "method", "final_sweeps", "active", "support_f1",
                             "support_auc", "weight_error", "first_objective",
                             "last_objective", "repeats", "median_cpu_s"])
            # One unmeasured synthetic run warms each implementation.
            list(study(*generate(1440), 1440, repeats=1))
            writer.writerows(study(*load(args.mat), "authors"))
            for seed in range(70, 80):
                writer.writerows(study(*generate(seed), seed))
                f.flush()
                print(seed, flush=True)


if __name__ == "__main__":
    main()
