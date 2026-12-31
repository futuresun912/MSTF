"""Matched refitting of additive, diagonal and unrestricted vMSTF models."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from mstf.aligned import AlignedViews
from experiments.refine import GRIDS, map_views, scores, split
from mstf.restricted import RestrictedViews, label_terms


def select(kind, train, labels, valid, val_labels):
    mu = labels.mean(0)
    sd = labels.std(0).clip(min=.1)
    y = (labels - mu) / sd
    cache = {}
    best = None
    start = process_time()
    for size, _, penalty in GRIDS["vMSTF"]:
        if size not in cache:
            inputs = [size * x for x in train]
            cache[size] = (AlignedViews(inputs, y) if kind == "full" else
                           RestrictedViews(inputs, y, label_terms(y.shape[1], kind)))
        model = cache[size].vmstf((penalty,)*2, max_iter=40, tol=1.e-5)
        p = mu + sd * model.predict([size * x for x in valid])
        acc, auc, _ = scores(val_labels, p)
        if best is None or acc + auc > best[0]:
            best = acc + auc, model, size, penalty, acc, auc
    _, model, size, penalty, acc, auc = best
    info = dict(search_cpu_s=process_time()-start, terms=len(model.core), scale=size,
                penalty=penalty, steps=len(model.history), val_acc=acc, val_auc=auc)
    return lambda xs: mu + sd * model.predict([size * x for x in xs]), info


def run(name, raw, labels, seed):
    it, iv, iq = split(len(labels), seed, 2000 if name == "nus-object" else None)
    start = process_time()
    z = map_views(name, raw[np.r_[it, iv, iq]], np.arange(len(it)), labels[it], cached=True)
    prep = process_time()-start
    train, valid, query = ([view[idx] for view in z] for idx in
                           (slice(len(it)), slice(len(it), len(it)+len(iv)), slice(-len(iq), None)))
    methods = ("additive", "diagonal", "full")
    i = seed % len(methods)
    for kind in methods[i:] + methods[:i]:
        predict, row = select(kind, train, labels[it], valid, labels[iv])
        acc, auc, count = scores(labels[iq], predict(query))
        yield dict(dataset=name, seed=seed, method=kind, shared_prep_cpu_s=prep,
                   **row, acc=acc, auc=auc, auc_labels=count)


def study(folder):
    for name in ("nus-object", "yeast"):
        src = loadmat(folder / (name + ".mat"))
        x, y = src["data"].astype(float), src["target"].T.astype(float)
        if not np.isin(y, [0, 1]).all() or len(x) != len(y):
            raise ValueError("Binary targets aligned with raw features required")
        for seed in range(330, 342):
            yield from run(name, x, y, seed)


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
