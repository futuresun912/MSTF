"""NUS-Scene only. Compare fusion before vs after training the descriptor kernels."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat

from experiments.refine import GRIDS, choose, fit, kernel_scores, map_views, radial, scores, split


def descriptor_views(x, train, yt):
    """Fit five independent prediction maps, then average within each view."""
    projected = []
    for block in np.split(x, [64, 208, 281, 409], axis=1):
        k = .5 * radial(block, train, "unit", 1.7)
        k += .5 * radial(block, train, "robust", 1.)
        projected.append(kernel_scores(k, train, yt, 1.))
    views = []
    for group in (projected[:3], projected[3:]):
        p = np.mean(group, axis=0)
        views.append((p - p[train].mean(0)) / p[train].std(0).clip(min=1e-6))
    return views


def by_auc(method, train, yt, val, yv, seed):
    offset = yt.mean(0)
    std = yt.std(0).clip(min=.1)
    choices = []
    start = perf_counter()
    for scale, alpha, reg in GRIDS[method]:
        tic = perf_counter()
        predictor, iterations = fit(method, train, (yt-offset)/std, scale, alpha, reg, seed)
        elapsed = perf_counter() - tic
        acc, auc, _ = scores(yv, predictor(val)*std + offset)
        row = dict(scale=scale, alpha=alpha, reg=reg, val_acc=acc, val_auc=auc,
                   iterations=iterations, fit_seconds=elapsed)
        choices.append((auc, predictor, row))
    _, best, row = max(choices, key=lambda item: item[0])
    row["search_seconds"] = perf_counter() - start
    return lambda views: best(views) * std + offset, row


def run(raw, targets, seed, mode):
    idx = np.concatenate(split(len(targets), seed, 2000))
    x, y = raw[idx], targets[idx]
    train, val, test = np.split(np.arange(len(y)), [1200, 1600])
    tic = perf_counter()
    if mode == "refine":
        views = map_views("nus-scene", x, train, y[train])
        search = choose
    else:
        views = descriptor_views(x, train, y[train])
        search = by_auc
    prep = perf_counter() - tic
    zt, zv, zq = ([v[subset] for v in views] for subset in (train, val, test))
    for method in GRIDS:
        predict, row = search(method, zt, y[train], zv, y[val], seed)
        acc, auc, eligible = scores(y[test], predict(zq))
        yield dict(dataset="nus-scene", seed=seed, mode=mode, method=method,
                   acc=acc, auc=auc, auc_labels=eligible, prep_seconds=prep, **row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--mode", choices=["refine", "descriptor"])
    cli.add_argument("-o", type=Path, default=Path("scene.csv"))
    args = cli.parse_args()
    source = loadmat(args.data / "nus-scene.mat")
    x, y = source["data"], source["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, [0, 1]).all():
        raise ValueError("Incorrect NUS-Scene reconstruction")
    with args.o.open("w", newline="") as out:
        for mode in ([args.mode] if args.mode else ["refine", "descriptor"]):
            for seed in range(40, 45):
                for row in run(x, y, seed, mode):
                    if not out.tell():
                        writer = csv.DictWriter(out, row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    out.flush()
                    print(mode, seed, row["method"], flush=True)
