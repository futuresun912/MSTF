"""Paired fixed-work checks for ALS on aligned NUS-Scene tasks."""
import argparse
import csv
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np
from scipy.io import loadmat

from experiments.evaluate import scores, split
from mstf.model import fit_mstf
from experiments.data.nus_tasks import pca


def problem(x, y, seed):
    train, _, test = split(len(y), seed, 2000)
    keep = np.r_[train, test]
    views = [pca(block, np.arange(len(train))) for block in np.split(x[keep], [281], axis=1)]
    offset = y[train].mean(0)
    groups = [([z[:len(train)] for z in views], y[train]-offset)]
    return groups, [z[len(train):] for z in views], offset, y[test]


def fit(groups, seed, mode, sweeps=4):
    return fit_mstf(groups, (1.e-4,)*3, ranks=(8, 8), init="supervised",
                    solver=mode, seed=seed, tol=0., max_iter=sweeps)


def run(x, y, seed):
    groups, query, center, target = problem(x, y, seed)
    modes = ("als_direct", "als")[::1 if seed % 2 else -1]
    models, cpu = {}, {}
    for mode in modes:
        start = process_time()
        models[mode] = fit(groups, seed, mode)
        cpu[mode] = process_time() - start
    a, b = [models[m] for m in ("als_direct", "als")]
    assert len(a.history) == len(b.history) == 4
    pa, pb = [m.predict(query) + center for m in (a, b)]
    np.testing.assert_allclose(a.history, b.history, atol=1.e-11, rtol=1.e-10)
    np.testing.assert_allclose(pa, pb, atol=1.e-10, rtol=1.e-9)
    np.testing.assert_array_equal(pa >= .5, pb >= .5)
    acc, auc, valid = scores(target, pb)
    np.testing.assert_array_equal(scores(target, pa), (acc, auc, valid))
    return dict(seed=seed, first=modes[0], sweeps=len(a.history),
                direct_s=cpu["als_direct"], als_s=cpu["als"],
                ratio=cpu["als_direct"]/cpu["als"],
                max_objective_gap=np.max(np.abs(np.subtract(a.history, b.history))),
                max_prediction_gap=np.max(np.abs(pa-pb)),
                max_weight_gap=np.max(np.abs(a.weights()-b.weights())),
                acc=acc, auc=auc, auc_labels=valid)


def peak(groups, seed, mode):
    """Separately measure traced peak allocations, excluding data preparation."""
    tracemalloc.start()
    try:
        fit(groups, seed, mode)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("-o", type=Path, default=Path("factor_gram.csv"))
    args = parser.parse_args()
    raw = loadmat(args.folder / "nus-scene.mat")
    x, y = raw["data"], raw["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (len(x), 15) or not np.isin(y, (0, 1)).all():
        raise ValueError("Expected the 16,404-row NUS-Scene reconstruction")
    warm, _, _, _ = problem(x, y, 619)
    for name in ("als", "als_direct"):
        fit(warm, 619, name, sweeps=1)
    with args.o.open("w", newline="") as out:
        for seed in range(620, 628):
            result = run(x, y, seed)
            if seed == 620:
                writer = csv.DictWriter(out, fieldnames=result, lineterminator="\n")
                writer.writeheader()
            writer.writerow(result)
            out.flush()
            print(result, flush=True)
    for name in ("als_direct", "als"):
        print("Seed 619, traced peak bytes", name, peak(warm, 619, name), flush=True)
