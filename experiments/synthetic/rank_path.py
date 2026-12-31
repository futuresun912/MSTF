"""Two-view MSTF initialization and residual-based search for high-SNR data."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from mstf.model import fit_mstf
from experiments.synthetic.sparse_start import fit_sparse_start
from experiments.synthetic.synthetic import generate, load, recovery


def pilot_bases(groups):
    """Left singular directions of both unfoldings of a vMSTF pilot."""
    w = fit_sparse_start(groups).weights()
    out = []
    for axis in (0, 1):
        unfolded = np.moveaxis(w, axis, 0).reshape(w.shape[axis], -1)
        u, _, _ = np.linalg.svd(unfolded, full_matrices=False)
        out.append(4. * u)
    return out


def relative_residual(model, groups):
    """Pooled relative training error across possibly disjoint task rows."""
    error = energy = 0.
    start = 0
    for views, y in groups:
        y = np.asarray(y, float).reshape(len(y), -1)
        end = start + y.shape[1]
        p = model.predict(views)[:, start:end]
        error += np.sum((p-y)**2)
        energy += np.sum(y**2)
        start = end
    if energy == 0:
        raise ValueError("The relative residual requires nonzero target energy")
    return np.sqrt(error / energy)


def rank_path(groups, *, warm=True, widths=range(2, 8), target=.001,
              penalties=(.1, .1, .1), max_iter=140, solver="als"):
    """Stop at the first acceptable training residual, else return the closest.

    This targets nearly noiseless reconstruction. Choose a meaningful
    tolerance for your noise level or use held-out validation instead.
    Never use this rule to select classification models.
    """
    groups = [(list(xs), y) for xs, y in groups]
    widths = tuple(widths)
    if not groups or any(len(xs) != 2 for xs, _ in groups):
        raise ValueError("Expected two views per group")
    if not widths or any(not isinstance(k, (int, np.integer)) or k < 1 for k in widths):
        raise ValueError("Expected positive integer ranks")
    if any(a >= b for a, b in zip(widths, widths[1:])) or not np.isfinite(target) or target < 0:
        raise ValueError("Use increasing ranks and a finite nonnegative target")
    t0 = process_time()
    bases = pilot_bases(groups) if warm else None
    setup = process_time() - t0
    if warm and any(u.shape[1] < widths[-1] for u in bases):
        raise ValueError("Requested rank exceeds available pilot directions")
    best_error, best = np.inf, None
    trace = []
    for k in widths:
        init = [u[:, :k] for u in bases] if warm else "random"
        model = fit_mstf(groups, penalties, ranks=(k, k), init=init, max_iter=max_iter, solver=solver)
        error = relative_residual(model, groups)
        if not np.isfinite(error):
            raise ArithmeticError("Nonfinite relative residual")
        if error < best_error:
            best_error, best = error, model
        trace.append(dict(rank=k, sweeps=len(model.history), residual=error,
                          objective=model.history[-1], setup_cpu_s=setup,
                          cumulative_cpu_s=process_time()-t0))
        if error <= target:
            break
    return best, trace


def measure(data, truth, seed, width, reverse):
    # No known weights, support or latent dimensions in either solver.
    for warm in ((True, False) if reverse else (False, True)):
        model, trace = rank_path(data, warm=warm)
        selected = model.factors[0].shape[1]
        active, f1, auc, rel = recovery(model, truth)
        scale = np.r_[1., np.full(19, np.sqrt(5))]
        sd = np.outer(scale, scale)[..., None]
        rmse = np.linalg.norm(sd * (model.weights()-truth))/np.linalg.norm(sd*truth)
        for row in trace:
            record = dict(seed=seed, teacher=width, init="pilot" if warm else "random",
                          **row, selected=selected, path_cpu_s=trace[-1]["cumulative_cpu_s"],
                          active=active, support_f1=f1, support_auc=auc, weight_error=rel,
                          population_relative_rmse=rmse)
            yield record


def study(path):
    list(measure(*generate(6500), 6500, 4, False))
    yield from measure(*load(path), "authors", 4, True)
    for i in range(5):
        for width in (4, 5, 6):
            seed = 140 + 10*(width-4) + i
            yield from measure(*generate(seed, rank=width), seed, width, (i+width) % 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat", type=Path)
    parser.add_argument("-o", type=Path, default=Path("rank_path.csv"))
    args = parser.parse_args()
    with args.o.open("w", newline="") as out:
        for row in study(args.mat):
            if not out.tell():
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            if row["rank"] == row["selected"]:
                print(*(row[k] for k in ("seed", "init", "selected", "population_relative_rmse",
                                         "support_f1", "path_cpu_s")), flush=True)
