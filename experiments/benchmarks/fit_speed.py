"""Paired L-BFGS training comparisons for mapped Emotions and Yeast."""
import argparse
import csv
from math import prod
from pathlib import Path
from time import process_time
import tracemalloc
from unittest.mock import patch

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import features, split
from mstf import model
from mstf.model import _outer, _project


SEEDS = range(16000, 16008)
DATA = ("emotions", "yeast")
WIDTHS = (.15, .25)


def reference(params, shapes, data, penalties, moments=None):
    """Previous two-view objective, preserving the order of reductions."""
    if moments is not None or len(shapes) != 5:
        raise ValueError("Reference requires two explicit views")
    a, b, c = penalties
    blocks = np.split(params, np.cumsum([prod(s) for s in shapes[:-1]]))
    parts = [part.reshape(shape) for part, shape in zip(blocks, shapes)]
    scales, cs, g = parts[:-1:2], parts[1:-1:2], parts[-1]
    factors = [s * f for s, f in zip(scales, cs)]
    grads = [np.zeros_like(f) for f in factors]
    dg = 2 * c * g
    val = c * np.sum(g ** 2)
    start = 0
    for xs, y in data:
        end = start + y.shape[1]
        core = g[:, start:end]
        zs = _project(xs, factors)
        ranks = [u.shape[1] for u in zs]
        z = _outer(zs)
        err = z @ core - y
        val += np.sum(err ** 2) / (2 * len(y))
        err /= len(y)
        dg[:, start:end] += z.T @ err
        del z
        for v, x in enumerate(xs):
            other = zs[1-v]
            unfold = np.moveaxis(core.reshape(*ranks, -1), v, -2)
            h = (other @ unfold.reshape(other.shape[1], -1)).reshape(len(y), ranks[v], -1)
            grads[v] += x.T @ np.einsum("nrt,nt->nr", h, err)
        start = end
    out = []
    for s, f, df in zip(scales, cs, grads):
        val += a * np.sum(s ** 2) + b * np.sum(f ** 2)
        out.extend([(2 * a * s + np.sum(df * f, axis=1, keepdims=True)).ravel(),
                    (2 * b * f + s * df).ravel()])
    return val, np.concatenate(out + [dg.ravel()])


def trial(groups, query, mean, seed, alpha):
    methods = (reference, model._objective)
    times = np.empty((2, 5))
    peak = np.empty(2, dtype=int)
    fitted = [None, None]
    for j in range(-1, times.shape[1]):
        for i in ((0, 1) if (j+seed) % 2 else (1, 0)):
            with patch.object(model, "_objective", methods[i]):
                if j < 0:
                    tracemalloc.start()
                tic = process_time()
                result = model.fit_mstf(groups, (.0001,)*3, alpha, seed=seed,
                                        init="supervised", solver="lbfgs")
                elapsed = process_time() - tic
                if j < 0:
                    peak[i] = tracemalloc.get_traced_memory()[1]
                    tracemalloc.stop()
                else:
                    times[i, j] = elapsed * 1000.
                fitted[i] = result
    a, b = [m.predict(query) + mean for m in fitted]
    h, k = [m.history for m in fitted]
    old, new = np.median(times, axis=1)
    return dict(seed=seed, alpha=alpha, old_ms=old, new_ms=new,
                old_peak=peak[0], new_peak=peak[1], old_steps=len(h), new_steps=len(k),
                history_equal=np.array_equal(h, k), objective_gap=abs(h[-1]-k[-1]),
                predictions=a.size, score_gap=np.max(np.abs(a-b)),
                changes=np.count_nonzero((a >= .5) != (b >= .5)))


def run(path):
    for name in DATA:
        raw = loadmat(path / (name + ".mat"))
        x = raw["data"].astype(float)
        y = raw["target"].T.astype(float)
        for seed in SEEDS:
            tr, _, te = split(len(x), seed)
            views = features(name, x, tr, True)
            mean = y[tr].mean(0)
            groups = [([z[tr] for z in views], y[tr] - mean)]
            query = [z[te] for z in views]
            for alpha in WIDTHS:
                yield dict(dataset=name, **trial(groups, query, mean, seed, alpha))


def report(path):
    with path.open(newline="") as fp:
        rows = list(csv.DictReader(fp))
    for name in DATA:
        for alpha in WIDTHS:
            subset = [r for r in rows if r["dataset"] == name and float(r["alpha"]) == alpha]
            if sorted(int(r["seed"]) for r in subset) != list(SEEDS):
                raise ValueError("Incomplete or duplicate comparisons")
            old, new, p, q = np.array([[r[k] for k in ("old_ms", "new_ms", "old_peak", "new_peak")]
                                        for r in subset], float).T
            print(name, alpha, f"{np.median(old):.2f} to {np.median(new):.2f} ms,",
                  f"{np.median(old/new):.2f}x, {sum(old>new)}/{len(old)} faster,",
                  f"peak {np.median(p)/2**20:.2f} to {np.median(q)/2**20:.2f} MiB")
    print("Identical histories", sum(r["history_equal"] == "True" for r in rows), "/", len(rows))
    print("Changed decisions", sum(int(r["changes"]) for r in rows), "/",
          sum(int(r["predictions"]) for r in rows))
    print("Largest absolute score gap", max(float(r["score_gap"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if (args.o is None) != (args.data is None):
        parser.error("Supply a data directory and a new output path together")
    if args.o:
        with args.o.open("x", newline="") as f:
            for j, row in enumerate(run(args.data)):
                if j == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "fit_speed.csv")
