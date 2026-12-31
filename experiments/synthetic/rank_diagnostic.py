"""Longer fixed-width check on the five highest-rank problems in rank_path."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from mstf.model import fit_mstf
from experiments.synthetic.rank_path import pilot_bases, relative_residual
from experiments.synthetic.synthetic import generate, recovery


def study():
    # Known width here is diagnostic. It is never passed to the path search.
    sd = np.r_[1., np.full(19, np.sqrt(5))]
    sd = np.outer(sd, sd)[..., None]
    for seed in range(160, 165):
        groups, truth = generate(seed, rank=6)
        for warm in ((True, False) if seed % 2 else (False, True)):
            start = process_time()
            init = [u[:, :6] for u in pilot_bases(groups)] if warm else "random"
            model = fit_mstf(groups, ranks=(6, 6), init=init)
            elapsed = process_time() - start
            active, f1, auc, error = recovery(model, truth)
            rmse = np.linalg.norm(sd*(model.weights()-truth)) / np.linalg.norm(sd*truth)
            yield dict(seed=seed, init="pilot" if warm else "random",
                       sweeps=len(model.history), residual=relative_residual(model, groups),
                       objective=model.history[-1], cpu_s=elapsed,
                       active=active, support_f1=f1, support_auc=auc,
                       weight_error=error, population_relative_rmse=rmse)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, default=Path("rank_diagnostic.csv"))
    args = parser.parse_args()
    with args.o.open("w", newline="") as out:
        for row in study():
            if not out.tell():
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()
            print(row["seed"], row["init"], row["sweeps"], row["population_relative_rmse"],
                  flush=True)
