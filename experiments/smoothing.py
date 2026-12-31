"""Compare two supervised feature maps on identical Yeast splits."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import split
from experiments.refine import GRIDS, choose, map_views, run

SEEDS = range(16100, 16110)
MAPS = ("kernel_ridge", "cosine")
BETA = 10.


def smooth(x, yt, *, beta=BETA, block_size=256):
    """Cosine kernel averages. The first len(yt) rows are leave-one-out queries."""
    x, yt = np.asarray(x, float), np.asarray(yt, float)
    if (x.ndim != 2 or yt.ndim != 2 or not 2 <= len(yt) <= len(x)
            or not x.shape[1] or not yt.shape[1] or not np.isfinite(x).all()
            or not np.isfinite(yt).all() or not np.isfinite(beta) or beta <= 0
            or not isinstance(block_size, (int, np.integer)) or block_size <= 0):
        raise ValueError("Expected finite matrices, at least two training rows and positive settings")
    n = len(yt)
    unit = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1.e-8)
    out = np.empty((len(x), yt.shape[1]))
    for start in range(0, len(x), block_size):
        stop = min(start + block_size, len(x))
        weights = unit[start:stop] @ unit[:n].T
        if start < n:
            np.fill_diagonal(weights[:, start:], -np.inf)
        weights -= weights.max(axis=1, keepdims=True)
        weights *= beta
        np.exp(weights, out=weights)
        out[start:stop] = (weights @ yt) / weights.sum(axis=1, keepdims=True)
        del weights
    return out


def cosine_views(x, train, yt, *, beta=BETA):
    if x.ndim != 2 or x.shape[1] != 103 or not np.array_equal(train, np.arange(len(yt))):
        raise ValueError("Expected 103 features with training rows first")
    views = []
    for part in np.split(x, [79], axis=1):
        pred = smooth(part, yt, beta=beta)
        fit = pred[:len(yt)]
        views.append((pred - fit.mean(0)) / fit.std(0).clip(min=1.e-6))
    return views


def screen(x, y):
    """Repeat the cosine bandwidth screen with ridge on development splits."""
    for beta in (6, 10, 14, 20, 32, 48):
        values = []
        for seed in range(16000, 16003):
            tr, va, _ = split(len(y), seed)
            n = len(tr)
            z = cosine_views(x[np.r_[tr, va]], np.arange(n), y[tr], beta=beta)
            _, row = choose("ridge", [v[:n] for v in z], y[tr],
                            [v[n:] for v in z], y[va], seed, cached=True)
            values.append([row["val_acc"], row["val_auc"]])
        print(beta, "ACC, AUC", np.mean(values, axis=0).round(6), "mean", round(np.mean(values), 6))


def paired(x, y):
    for seed in SEEDS:
        for name in (MAPS if seed % 2 == 0 else MAPS[::-1]):
            def timed_map(raw, train, yt):
                start = process_time()
                if name == "kernel_ridge":
                    views = map_views("yeast", raw, train, yt, cached=True)
                else:
                    views = cosine_views(raw, train, yt)
                timing["map_cpu_s"] = process_time() - start
                return views

            timing = {}
            start = process_time()
            rows = list(run("yeast", x, y, seed, cached=True, mapper=timed_map))
            timing["total_cpu_s"] = process_time() - start
            for row in rows:
                yield dict(mapping=name, **timing, **row)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["mapping"], int(r["seed"]), r["method"]) for r in rows]
    if sorted(keys) != sorted((m, s, k) for m in MAPS for s in SEEDS for k in GRIDS):
        raise ValueError("Incomplete or duplicated experiment")
    times = []
    for name in MAPS:
        for method in GRIDS:
            subset = [r for r in rows if r["mapping"] == name and r["method"] == method]
            subset.sort(key=lambda r: int(r["seed"]))
            metrics = np.array([[r[k] for k in ("acc", "auc", "additive_acc", "additive_auc")]
                                for r in subset], float)
            print(name, method, "full and additive", metrics.mean(0).round(6),
                  "sd", metrics[:, :2].std(0, ddof=1).round(6),
                  "wins", (metrics[:, :2] > metrics[:, 2:]).sum(0))
            if method == "MSTF":
                times.append(np.array([[r["map_cpu_s"], r["total_cpu_s"]] for r in subset], float))
                print("median CPU seconds (mapping, total)", np.median(times[-1], axis=0).round(4))
    print("median paired speedup", np.median(times[0] / times[1], axis=0).round(3))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    group = p.add_mutually_exclusive_group()
    group.add_argument("-o", type=Path)
    group.add_argument("--screen", action="store_true")
    args = p.parse_args()
    if bool(args.data) != bool(args.o or args.screen):
        p.error("Supply yeast.mat with -o or --screen, or omit all arguments to review results")
    if args.data:
        mat = loadmat(args.data)
        x, y = mat["data"].astype(float), mat["target"].T.astype(float)
        if (x.shape != (2417, 103) or y.shape != (2417, 14)
                or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
            raise ValueError("Unexpected Yeast layout or values")
        if args.screen:
            screen(x, y)
            raise SystemExit
        with args.o.open("x", newline="") as f:
            for i, row in enumerate(paired(x, y)):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "smoothing.csv")
