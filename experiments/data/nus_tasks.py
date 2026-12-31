"""Compare shared vs task-specific NUS sampling using training-only 39-D PCA."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigh

from experiments.evaluate import scores, split
from mstf.model import fit_mstf

GRID = ((.1, 1.e-4), (.1, 1.e-3), (.2, 1.e-4), (.2, 1.e-3))
SOLVERS = ("lbfgs", "profiled")


def partitions(n, tasks, seed, separate, subset=2000):
    if n < subset or tasks < 1 or subset < 5:
        raise ValueError("Need a population covering the requested task subsets")
    # First task is identical in both protocols. Spawn independent streams
    # for later tasks, keeping within-task train/validation/test disjoint.
    ids = [split(n, seed, subset)]
    if separate:
        for gen in np.random.SeedSequence(seed).spawn(tasks-1):
            ids.append(split(n, gen, subset))
    return tuple(np.stack(index) for index in zip(*ids))


def pca(x, ids, width=39):
    """Covariance PCA in a single basis across tasks, counting each image once."""
    fit = x[ids].astype(float)
    mu = fit.mean(0)
    fit -= mu
    d = x.shape[1]
    if not 0 < width <= min(d, len(fit)):
        raise ValueError("Invalid PCA width")
    e, v = eigh(fit.T @ fit, subset_by_index=(d-width, d-1), check_finite=True)
    if e[0] <= 0:
        raise ValueError("Insufficient PCA rank")
    return ((x @ v) - (mu @ v)) * (.05 / np.sqrt(e.mean()/len(ids)))


def targets(y, ids):
    return (y[ids[0]] if len(ids) == 1 else
            y[ids, np.arange(len(ids))[:, None]].T)


def predict(model, views, ids):
    if len(ids) == 1:
        return model.predict([x[ids[0]] for x in views])
    return model.predict_tasks([x[ids] for x in views]).T


def run(x, y, seed, separate):
    tr, va, te = partitions(len(x), y.shape[1], seed, separate)
    unique, used = np.unique(tr), np.unique(np.concatenate([tr, va, te], axis=1))
    # Compute overlap on the original IDs before remapping. Per-task
    # disjointness makes every such hit a different task's training image.
    overlap = np.isin(te, unique).mean()
    start = process_time()
    fit_ids = np.searchsorted(used, unique)
    views = [pca(a, fit_ids) for a in np.split(x[used], [281], axis=1)]
    yt, yv, yq = (targets(y, ids) for ids in (tr, va, te))
    tr, va, te = (np.searchsorted(used, ids) for ids in (tr, va, te))
    center = yt.mean(0)
    if separate:
        groups = [([z[idx] for z in views], labels) for idx, labels in zip(tr, (yt-center).T)]
    else:
        groups = [([z[tr[0]] for z in views], yt-center)]
    prep = process_time()-start
    for solver in SOLVERS[::1 if seed % 2 else -1]:
        start = process_time()
        results = []
        for alpha, reg in GRID:
            model = fit_mstf(groups, (reg,)*3, alpha, solver=solver, init='supervised',
                             seed=seed, tol=.0001, max_iter=1000)
            acc, auc, _ = scores(yv, predict(model, views, va)+center)
            results.append((acc+auc, model, alpha, reg, acc, auc))
        _, chosen, alpha, reg, acc, auc = max(results, key=lambda r: r[0])
        search = process_time()-start
        a, b, k = scores(yq, predict(chosen, views, te)+center)
        yield dict(seed=seed, split='task' if separate else 'shared', solver=solver,
                   union_train=len(unique), overlap=overlap, alpha=alpha, reg=reg,
                   val_acc=acc, val_auc=auc, acc=a, auc=b, labels=k, steps=len(chosen.history),
                   prep_cpu_s=prep, search_cpu_s=search,
                   **{f'objective_{i}': r[1].history[-1] for i, r in enumerate(results)})


def study(folder):
    for name in ("nus-scene", "nus-object"):
        raw = loadmat(folder/(name+".mat"))
        x, y = raw["data"], raw["target"].T.astype(float)
        if len(x) != len(y) or x.shape[1] != 634 or not np.isin(y, (0., 1.)).all():
            raise ValueError("Check label and feature files")
        for seed in range(420, 425):
            for separate in (False, True):
                for row in run(x, y, seed, separate):
                    yield dict(dataset=name, **row)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    with args.o.open("w", newline="") as f:
        for i, row in enumerate(study(args.folder)):
            if i == 0:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            f.flush()
