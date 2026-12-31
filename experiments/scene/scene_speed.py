"""Paired CPU costs and downstream checks for the fixed Scene descriptors."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments.scene.scene_fusion import GRIDS, additive, choose, scene_views, scores, split


def evaluate(x, y, seed, fast):
    idx = np.concatenate(split(len(y), seed, 2000))
    train, val, test = np.split(np.arange(len(idx)), [1200, 1600])
    raw, target = x[idx], y[idx]
    start = process_time()
    views = scene_views(raw, train, target[train], fast=fast)
    prep = process_time() - start
    zt, zv, zq = ([z[ids] for z in views] for ids in (train, val, test))
    rows = {}
    for method in GRIDS:
        predict, row = choose(method, zt, target[train], zv, target[val], seed, cached=True)
        p = predict(zq)
        q = additive(predict, zq) if method != "ridge" else p
        acc, auc, _ = scores(target[test], p)
        acc0, auc0, _ = scores(target[test], q)
        rows[method] = dict(acc=acc, auc=auc, additive_acc=acc0, additive_auc=auc0,
                            **{k:row[k] for k in ("scale", "alpha", "reg", "iterations")})
    return views, rows, prep, process_time() - start


def study(x, y, seeds):
    for i, seed in enumerate(seeds):
        order = (True, False) if i % 2 else (False, True)
        runs = {flag:evaluate(x, y, seed, flag) for flag in order}
        gap = max(np.abs(a-b).max() for a, b in zip(runs[False][0], runs[True][0]))
        if not np.isfinite(gap) or gap > 1.e-10:
            raise ArithmeticError("Feature mismatch")
        for flag in order:
            _, rows, prep, whole = runs[flag]
            for method, row in rows.items():
                yield dict(seed=seed, mode="fast" if flag else "reference",
                           prep_cpu_s=prep, pipeline_cpu_s=whole, max_feature_gap=gap,
                           method=method, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("-o", type=Path, default=Path("scene_speed.csv"))
    args = parser.parse_args()
    data = loadmat(args.directory / "nus-scene.mat")
    x, y = data["data"].astype(float, copy=False), data["target"].T.astype(float)
    with args.o.open("w", newline="") as f:
        for row in study(x, y, [*range(5), *range(60, 65)]):
            if not f.tell():
                writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            if row["method"] == "ridge":
                print(row["seed"], row["mode"], row["prep_cpu_s"], row["pipeline_cpu_s"],
                      row["max_feature_gap"], flush=True)
