"""Matched budgets for implicit MSTF and scoring of per-task query sets."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from mstf.model import _outer, fit_mstf


def synthetic(seed, views, features, n=100, tasks=5):
    """Shared training rows and a known multilinear teacher of width two."""
    rng = np.random.default_rng(seed)
    x = [rng.normal(size=(n+500, features)) for _ in range(views)]
    f = [rng.normal(size=(features+1, 2))/np.sqrt(features+1) for _ in x]
    z = [a @ b[1:]+b[0] for a, b in zip(x, f)]
    signal = _outer(z) @ rng.normal(size=(2**views, tasks)) / np.sqrt(2**views)
    signal /= np.sqrt((signal[:n]**2).mean(0))
    train = [a[:n] for a in x], signal[:n]+.1*rng.normal(size=(n, tasks))
    return [train], [a[n:] for a in x], signal[n:]


def compare(seed, views, features, rank):
    groups, test, truth = synthetic(seed, views, features)
    for method in ("dual", "profiled_dual")[::1 if seed % 2 else -1]:
        tic = process_time()
        m = fit_mstf(groups, (.001,)*3, init="supervised", solver=method,
                     ranks=(rank,)*views, max_iter=12, tol=0.)
        cost = process_time()-tic
        prediction = m.predict(test)
        err = np.linalg.norm(prediction-truth)/np.linalg.norm(truth)
        yield dict(seed=seed, views=views, features=features, rank=rank, method=method,
                   steps=len(m.history), objective=m.history[-1], rel_rmse=err, cpu_s=cost)


def study():
    list(compare(8799, 3, 7, 3))
    for v, d, r in [(3, 9, 3), (4, 19, 4), (6, 39, 5), (8, 63, 6)]:
        for seed in range(8800+10*v, 8806+10*v):
            yield from compare(seed, v, d, r)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    with args.o.open("w", newline="") as f:
        for i, row in enumerate(study()):
            if not i:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            f.flush()
