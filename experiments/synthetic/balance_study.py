"""Paired CPU, regularization, support and prediction audit for rank search."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.synthetic.rank_path import rank_path
from experiments.synthetic.synthetic import generate, load, recovery


def compare(data, truth, seed, width, order):
    """One record per complete search, including the common pilot cost."""
    methods = ("als", "paired", "balanced")
    methods = methods[order % 3:] + methods[:order % 3]
    for solver in methods:
        model, trace = rank_path(data, solver=solver)
        selected = model.factors[0].shape[1]
        chosen = next(step for step in trace if step["rank"] == selected)
        active, f1, auc, rel = recovery(model, truth)
        # Expected squared error of a fresh noiseless signal, using the
        # known view second moments. The teacher only enters evaluation.
        sd = np.r_[1., np.full(19, np.sqrt(5))]
        scale = np.outer(sd, sd)[..., None]
        rmse = np.linalg.norm(scale*(model.weights()-truth)) / np.linalg.norm(scale*truth)
        yield dict(seed=seed, teacher=width, solver=solver, selected=selected,
                   attempted=len(trace), sweeps=sum(t["sweeps"] for t in trace),
                   pilot_cpu_s=chosen["setup_cpu_s"], cpu_s=trace[-1]["cumulative_cpu_s"],
                   objective=chosen["objective"], residual=chosen["residual"],
                   active=active, support_f1=f1, support_auc=auc, weight_error=rel,
                   population_relative_rmse=rmse)


def study(path):
    list(compare(*generate(7500), 7500, 4, 0))  # warm up every code path
    yield from compare(*load(path), "authors", 4, 0)
    for i in range(8):
        for width in (4, 5, 6):
            seed = 7600 + 10 * width + i
            yield from compare(*generate(seed, rank=width), seed, width, i + width)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="authors' synthetic.mat")
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("w", newline="") as out:
        for i, row in enumerate(study(args.path)):
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
