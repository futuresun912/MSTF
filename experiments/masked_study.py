"""Matched two-view MSTF and vMSTF refits on frozen representations."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from mstf.aligned import AlignedViews
from experiments.refine import GRIDS, map_views, scores, split
from mstf.restricted import RestrictedViews, label_terms
from experiments.scene.scene_pool import CHOICES, offset, pooled_views, slopes

KINDS = ("additive", "diagonal", "full")
DATA = {"nus-object": (10370, 634, 7), "nus-scene": (16404, 634, 15),
        "yeast": (2417, 103, 14)}
SEEDS = range(550, 562)


def select(kind, method, z, target, yv, seed, decode):
    """Train on a fixed target and choose one model using validation only."""
    n = len(target)
    val = slice(n, n + len(yv))
    cache, best = {}, None
    start = process_time()
    for size, alpha, reg in GRIDS[method]:
        if size not in cache:
            xs = [v[:n]*size for v in z]
            cache[size] = (AlignedViews(xs, target) if kind == "full" else
                           RestrictedViews(xs, target, label_terms(target.shape[1], kind)))
        path = cache[size]
        if method == "MSTF":
            model = path.mstf((reg,)*3, alpha, max_iter=80, tol=1e-5, seed=seed)
        else:
            model = path.vmstf((reg,)*2, max_iter=40, tol=1e-5)

        def predict(sl, model=model, size=size):
            return decode(sl, model.predict([v[sl]*size for v in z]))

        acc, auc, _ = scores(yv, predict(val))
        if best is None or acc + auc > best[0]:
            row = dict(terms=len(path.gram), scale=size, alpha=alpha, reg=reg,
                       iterations=len(model.history), objective=model.history[-1],
                       val_acc=acc, val_auc=auc)
            best = acc + auc, predict, row
    _, predict, row = best
    row["search_cpu_s"] = process_time() - start
    return predict, row


def run(name, raw, labels, seed):
    it, iv, iq = split(len(labels), seed, None if name == "yeast" else 2000)
    xt = raw[np.r_[it, iv, iq]]
    yt = labels[it]
    mu, sd = yt.mean(0), yt.std(0).clip(min=.1)
    start = process_time()
    if name == "nus-scene":
        z = pooled_views(xt, yt, "joint")
        base = offset(z, slopes(z, yt))
        gain = CHOICES["joint"][-1]
    else:
        z = map_views(name, xt, np.arange(len(it)), yt, cached=True)
        base, gain = np.zeros_like(z[0]), 1.
    target = (yt-mu)/sd - base[:len(it)]
    prep = process_time() - start

    def decode(sl, pred):
        return mu + gain*sd*(pred + base[sl])

    order = seed % len(KINDS)
    methods = ("MSTF", "vMSTF")
    for kind in KINDS[order:] + KINDS[:order]:
        for method in methods[::1 if seed % 2 else -1]:
            predict, row = select(kind, method, z, target, labels[iv], seed, decode)
            acc, auc, count = scores(labels[iq], predict(slice(len(it)+len(iv), None)))
            yield dict(dataset=name, seed=seed, method=method, mask=kind,
                       shared_prep_cpu_s=prep, **row, acc=acc, auc=auc, auc_labels=count,
                       majority_acc=np.mean((mu >= .5) == labels[iq]))


def study(folder, datasets):
    for name in datasets:
        d = loadmat(folder / (name + ".mat"))
        x, y = d["data"].astype(float, copy=False), d["target"].T.astype(float)
        n, width, tasks = DATA[name]
        if (x.shape != (n, width) or y.shape != (n, tasks) or not np.isfinite(x).all()
                or not np.isin(y, [0, 1]).all()):
            raise ValueError("Unexpected input for " + name)
        for seed in SEEDS:
            yield from run(name, x, y, seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--datasets", nargs="+", choices=DATA, default=list(DATA))
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    with args.o.open("x", newline="") as stream:
        for i, row in enumerate(study(args.data, args.datasets)):
            if i == 0:
                out = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            if i % 6 == 5:
                stream.flush()
                print(row["dataset"], row["seed"], flush=True)
