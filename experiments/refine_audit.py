"""Check MSTF optimization budgets and report NUS statistics without rescoring tests."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import split, scores
from mstf.model import fit_mstf
from experiments.data.prepare import SCENE
from experiments.refine import DATASETS, map_views


def profile(x, y):
    print("Scene rows, labels, positive fraction, mean labels per row",
          len(y), y.shape[1], y.mean(), y.sum(1).mean(), flush=True)
    print("Positive counts", dict(zip(SCENE, y.sum(0).astype(int).tolist())), flush=True)
    parts = np.split(x, [64, 208, 281, 409], axis=1)
    print("Widths", [p.shape[1] for p in parts])
    print("Constant columns", [int((np.ptp(p, axis=0) == 0).sum()) for p in parts])
    print("Unique values in last columns", [len(np.unique(p[:, -1])) for p in parts])
    print("All-zero rows", [int(np.sum(~p.any(axis=1))) for p in parts])
    print("Global majority accuracy", np.maximum(y.mean(0), 1 - y.mean(0)).mean(),
          flush=True)


def audit(name, x, y, row, trim=False):
    seed = int(row["seed"])
    t, v, _ = split(len(y), seed, None if name == "yeast" else 2000)
    train = np.arange(len(t))
    inputs = x[np.r_[t, v]]
    if trim:
        # Zeroing the last coordinate of each block removes its contribution
        # to distances and row norms while preserving the descriptor offsets.
        inputs[:, [63, 207, 280, 408, 633]] = 0.
    views = map_views(name, inputs, train, y[t])
    offset = y[t].mean(0)
    std = y[t].std(0).clip(min=.1)
    scale, alpha, reg = (float(row[k]) for k in ("scale", "alpha", "reg"))
    groups = [([scale * z[train] for z in views], (y[t] - offset) / std)]
    for cap in ([80] if trim else [80, 1000]):
        model = fit_mstf(groups, (reg,) * 3, alpha, init="supervised",
                         solver="lbfgs", max_iter=cap, tol=1e-5, seed=seed)
        h = np.asarray(model.history)
        if (np.diff(h) > 1e-9).any():
            raise ArithmeticError("The accepted objective increased")
        p = model.predict([scale * z[len(t):] for z in views]) * std + offset
        acc, auc, _ = scores(y[v], p)
        yield dict(dataset=name, seed=seed, cap=cap, iterations=len(h),
                   objective=h[-1], last_relative_drop=(h[-2] - h[-1])/h[-2],
                   val_acc=acc, val_auc=auc)


def study(directory, results, trim=False):
    with results.open() as file:
        rows = list(csv.DictReader(file))
    for name in (("nus-scene",) if trim else DATASETS):
        data = loadmat(directory / (name + ".mat"))
        x = data["data"].astype(float, copy=False)
        y = data["target"].T.astype(float)
        if name == "nus-scene":
            profile(x, y)
        for row in rows:
            if (row["dataset"] == name and row["method"] == "MSTF"
                    and int(row["seed"]) in (0, 1, 2)):
                yield from audit(name, x, y, row, trim)
        del data, x, y


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("--results", type=Path, default=RESULTS / "refine.csv")
    cli.add_argument("-o", type=Path, default=Path("refine_audit.csv"))
    cli.add_argument("--trim", action="store_true", help="Scene 629-column sensitivity check")
    args = cli.parse_args()
    if args.trim and args.o == Path("refine_audit.csv"):
        args.o = Path("refine_trim.csv")
    with args.o.open("w", newline="") as file:
        for i, row in enumerate(study(args.directory, args.results, args.trim)):
            if i == 0:
                writer = csv.DictWriter(file, row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row, flush=True)
