"""NUS-Scene with empirical-rank and shifted histogram kernels."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat

from mstf.aligned import deleted_kernel_scores
from experiments.refine import GRIDS, additive, choose, fit, map_views, radial, scores, split


def midcdf(x, train):
    """Training empirical CDF with half credit for ties, column by column."""
    ordered = np.sort(x[train], axis=0)
    out = np.empty(x.shape, dtype=float)
    for i in range(x.shape[1]):
        col = ordered[:, i]
        lo = np.searchsorted(col, x[:, i], side="left")
        hi = np.searchsorted(col, x[:, i], side="right")
        out[:, i] = (lo + hi) / (2. * len(train))
    return out


def shifted_root(x, train):
    """Map signed descriptors into nonnegative, root-normalized coordinates."""
    shifted = (x - x[train].min(axis=0)).clip(min=0.)
    return np.sqrt(shifted / shifted.sum(1, keepdims=True).clip(min=1.e-6))


# WT, CM, texture contrast, symmetric color moments, pooled color moments.
FROZEN = (1, 0, 2, 2, 1)
CANDIDATES = ((1, 2, 1, 0, 1), (1, 2, 1, 1, 0), (1, 1, 1, 1, 1),
              (1, 1, 1, 0, 0), (1, 1, 2, 1, 1), (1, 1, 2, 2, 0),
              (1, 1, 1, 2, 0), (1, 1, 2, 1, 0), (1, 1, 2, 0, 0),
              (0, 1, 2, 1, 1), (1, 1, 3, 2, 1), FROZEN)


def _blocks(x):
    if x.ndim != 2 or x.shape[1] != 634 or not np.isfinite(x).all():
        raise ValueError("Expected 634 finite Scene descriptor columns")
    ch, corr, edh, wt, cm = np.split(x, [64, 208, 281, 409], axis=1)
    texture = wt.reshape(-1, 16, 8)
    contrast = (texture - texture.mean(axis=2, keepdims=True)).reshape(wt.shape)
    grid = cm.reshape(-1, 5, 5, 9)
    pooled = grid.mean(axis=1).reshape(len(cm), -1)
    symmetric = (.5*(grid + grid[:, ::-1])).reshape(cm.shape)
    return (ch, corr, edh), (wt, cm, contrast, symmetric, pooled)


def _kernels(block, train):
    for transform in (midcdf, shifted_root):
        yield radial(transform(block, train), train, "raw", 1.)


def _scores(kernels, weights, train, labels):
    if (min(weights) < 0 or not np.isfinite(sum(weights)) or sum(weights) <= 0):
        raise ValueError("Use finite nonnegative weights with positive sum")
    k = None
    for pair, w in zip(kernels, weights, strict=True):
        if w:
            for kernel in pair:
                if k is None:
                    k = np.zeros_like(kernel)
                k += w * kernel
    k /= 2 * sum(weights)
    p = deleted_kernel_scores(k, train, labels, 1.)
    return (p - p[train].mean(0)) / p[train].std(0).clip(min=1.e-6)


def scene_views(x, train, labels, weights=FROZEN, *, fast=False):
    """Stream the selected kernels, skipping unused descriptor transforms."""
    a, b = _blocks(x)
    if fast:
        from experiments.scene.scene_fast import fast_views
        return fast_views((a, b), train, labels, weights, shifted_root)
    return [_scores((_kernels(z, train) for z in blocks), w, train, labels)
            for blocks, w in [(a, (1, 1, 1)), (b, weights)]]


def development(x, y):
    """Reuse kernels within each development split, excluding test rows."""
    results = {w: [] for w in CANDIDATES}
    for seed in range(800, 803):
        train, val, _ = split(len(y), seed, 2000)
        yt = y[train]
        mu = yt.mean(0)
        std = yt.std(0).clip(min=.1)
        a, b = _blocks(x[np.r_[train, val]])
        t = np.arange(len(train))
        left = _scores((_kernels(z, t) for z in a), (1, 1, 1), t, yt)
        right = [list(_kernels(z, t)) for z in b]
        for weights in CANDIDATES:
            views = [left, _scores(right, weights, t, yt)]
            zt, zv = [v[:len(t)] for v in views], [v[len(t):] for v in views]
            for reg in (.0003, .001):
                predictor, _ = fit("ridge", zt, (yt-mu)/std, .04, None, reg, seed)
                results[weights].append(scores(y[val], predictor(zv)*std + mu)[:2])
        del right
    for weights, values in results.items():
        yield weights, np.mean(values, axis=0)


def run(x, y, seed, fusion, *, fast=False):
    idx = np.concatenate(split(len(y), seed, 2000))
    train, val, test = np.split(np.arange(len(idx)), [1200, 1600])
    raw, target = x[idx], y[idx]
    tic = perf_counter()
    if fusion:
        views = scene_views(raw, train, target[train], fast=fast)
    else:
        views = map_views("nus-scene", raw, train, target[train], cached=True)
    prep = perf_counter() - tic
    zt, zv, zq = ([z[ids] for z in views] for ids in (train, val, test))
    for method in GRIDS:
        predict, row = choose(method, zt, target[train], zv, target[val], seed, cached=True)
        p = predict(zq)
        q = additive(predict, zq) if method != "ridge" else p
        acc, auc, eligible = scores(target[test], p)
        acc0, auc0, _ = scores(target[test], q)
        yield dict(seed=seed, pipeline="fusion" if fusion else "reference",
                   method=method, acc=acc, auc=auc, auc_labels=eligible,
                   additive_acc=acc0, additive_auc=auc0, prep_seconds=prep, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("-o", type=Path, default=Path("scene_fusion.csv"))
    parser.add_argument("--fast", action="store_true", help="Use the fast fusion transform")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cohort", choices=("paired", "fresh"))
    group.add_argument("--development", action="store_true")
    args = parser.parse_args()
    data = loadmat(args.data / "nus-scene.mat")
    x = data["data"].astype(float, copy=False)
    y = data["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, [0, 1]).all():
        raise ValueError("Unexpected NUS-Scene reconstruction")
    if args.development:
        for weights, metrics in development(x, y):
            print(weights, *metrics, metrics.mean(), flush=True)
        raise SystemExit(0)
    with args.o.open("w", newline="") as f:
        for cohort, seeds in [("paired", range(5)), ("fresh", range(60, 65))]:
            if args.cohort and args.cohort != cohort:
                continue
            for seed in seeds:
                for mode in (False, True):
                    for row in run(x, y, seed, mode, fast=args.fast):
                        row = {"cohort": cohort, **row}
                        if not f.tell():
                            out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                            out.writeheader()
                        out.writerow(row)
                        f.flush()
                        print(cohort, seed, row["pipeline"], row["method"], flush=True)
