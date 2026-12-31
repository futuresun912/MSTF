"""Paired comparison of the two Cholesky inverse paths including vMSTF."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.synthetic.sparse_start import fit_sparse_start
from experiments.synthetic.synthetic import generate, load, recovery


def compare(seed, data, truth, reverse=False):
    result = {}
    for sym in (reverse, not reverse):
        start = process_time()
        model = fit_sparse_start(data, symmetric=sym)
        result[sym] = (process_time()-start, model)
    old, a = result[False]
    new, b = result[True]
    _, f1, auc, err = recovery(b, truth)
    return dict(seed=seed, solve_cpu_s=old, symmetric_cpu_s=new,
                relative_change=np.linalg.norm(b.weights()-a.weights())/np.linalg.norm(a.weights()),
                support_f1=f1, support_auc=auc, weight_error=err)


def study(path):
    compare(7899, *generate(7899))
    yield compare("authors", *load(path))
    for seed in range(7900, 7920):
        yield compare(seed, *generate(seed), reverse=bool(seed % 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("-o", required=True, type=Path)
    args = parser.parse_args()
    with args.o.open("w", newline="") as out:
        for i, row in enumerate(study(args.path)):
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
