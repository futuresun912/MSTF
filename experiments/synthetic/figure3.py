"""Two controlled checks of rank dependence and view scaling from Figure 3."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from mstf.model import fit_mstf, fit_vmstf, _outer
from experiments.synthetic.rank_path import pilot_bases, relative_residual
from experiments.synthetic.synthetic import generate


def width_curve():
    """Test the full alpha grid without stopping at the first adequate fit."""
    sd = np.r_[1., np.full(19, np.sqrt(5))]
    scale = np.outer(sd, sd)[..., None]
    for i in range(5):
        for teacher in (4, 5, 6):
            seed = 8100 + 10 * teacher + i
            groups, truth = generate(seed, rank=teacher)
            bases = pilot_bases(groups)
            for r in range(1, 11):
                model = fit_mstf(groups, ranks=(r, r), solver="balanced", max_iter=140,
                                 init=[u[:, :r] for u in bases])
                err = np.linalg.norm(scale * (model.weights() - truth))
                yield dict(seed=seed, teacher=teacher, rank=r, alpha=r/20,
                           sweeps=len(model.history), residual=relative_residual(model, groups),
                           population_rmse=err/np.sqrt(truth.shape[-1]),
                           population_relative_rmse=err/np.linalg.norm(scale*truth))


def multi_view(seed, views):
    """A smaller per-view dimension keeps both models feasible up to V=6."""
    rng = np.random.default_rng(seed)
    factors = [rng.normal(size=(5, 2)) / np.sqrt(5) for _ in range(views)]
    groups = []
    for _ in range(5):
        xs = [rng.normal(size=(100, 4)) for _ in range(views)]
        core = rng.normal(size=2**views) / np.sqrt(2**views)
        projections = [f[0] + x @ f[1:] for x, f in zip(xs, factors)]
        signal = _outer(projections) @ core
        y = signal / np.sqrt(np.mean(signal**2)) + rng.normal(scale=.1, size=100)
        groups.append((xs, y))
    return groups


def time_views():
    """Always use the general solvers, with identical data and sweep budgets."""
    for v in range(2, 7):
        for i in range(6):
            seed = 8200 + 10 * v + i
            data = multi_view(seed, v)
            for method in (("MSTF", "vMSTF") if i % 2 else ("vMSTF", "MSTF")):
                start = process_time()
                if method == "MSTF":
                    fit = fit_mstf(data, (.001, .001, .001), ranks=(2,)*v,
                                   max_iter=3, tol=0)
                else:
                    fit = fit_vmstf(data, (.001, .001), max_iter=3, tol=0)
                elapsed = process_time() - start
                if len(fit.history) != 3:
                    raise ArithmeticError("Unequal sweep counts")
                if i:  # first draw per width only warms up the code paths
                    yield dict(seed=seed, views=v, method=method, sweeps=len(fit.history),
                               cpu_s=elapsed, final_objective=fit.history[-1],
                               full_width=5**v, projected_width=2**v)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("width", "views"))
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    run = width_curve if args.study == "width" else time_views
    with args.o.open("w", newline="") as out:
        for i, row in enumerate(run()):
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
