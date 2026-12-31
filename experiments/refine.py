"""Paired two-view benchmarks with leave-one-out kernel features."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve

from mstf.aligned import AlignedViews, deleted_kernel_scores
from experiments.evaluate import scores, split
from mstf.model import fit_mstf, fit_vmstf


# The grid and kernel recipes are fixed before evaluating the cohorts.
DATASETS = ("yeast", "nus-object", "nus-scene")
COHORTS = {"paired": range(5), "additional": range(20, 25),
           "comparison": range(15000, 15010)}
GRIDS = {
    "MSTF": [(.04, a, r) for a in (.5, .8) for r in (.0003, .0015)],
    "vMSTF": [(.04, None, r) for r in (.0001, .0003, .001, .003)]
             + [(.2, None, .003)],
    "ridge": [(.04, None, r) for r in (.00001, .0001, .0003, .001, .003)],
}


def radial(x, train, transform, bandwidth):
    """Compute an all-by-train Gaussian kernel using training distances only."""
    if transform == "unit":
        x = x / np.linalg.norm(x, axis=1, keepdims=True).clip(min=1e-8)
    elif transform == "robust":
        center = x[train].mean(0)
        scale = x[train].std(0).clip(min=1e-6)
        x = np.arcsinh((x - center) / scale)
    elif transform != "raw":
        raise ValueError(transform)
    norm = np.einsum("ij,ij->i", x, x)
    dist = x @ x[train].T
    dist *= -2
    dist += norm[:, None]
    dist += norm[train]
    np.maximum(dist, 0., out=dist)
    # One-dimensional integer indexing already returns a private copy.
    private = isinstance(train, np.ndarray) and train.ndim == 1 and train.dtype.kind in "iu"
    median = np.median(dist[train], overwrite_input=private)
    dist *= -bandwidth / max(median, 1e-8)
    return np.exp(dist, out=dist)


def kernel_scores(k, train, yt, reg):
    """LOO training predictions at a fixed kernel, ordinary held-out predictions.

    Includes an unpenalized intercept. Only the training labels are accepted.
    For K + reg*I, P is its inverse after projecting out the constant.
    The i-th deleted prediction is y_i - (P @ y)_i / P_ii.
    """
    n = len(train)
    if reg <= 0 or yt.ndim != 2 or k.shape[1] != n or n != len(yt) or n < 2:
        raise ValueError("Invalid kernel regression dimensions or penalty")
    gram = k[train]
    gram.flat[::n+1] += reg
    ch = cho_factor(gram, overwrite_a=True, check_finite=True)
    inverse = cho_solve(ch, np.eye(n), check_finite=False)
    v = inverse.sum(1)
    offset = v @ yt / v.sum()
    coef = inverse @ yt - v[:, None] * offset
    diagonal = inverse.diagonal() - v**2 / v.sum()
    if (diagonal <= 0).any():
        raise np.linalg.LinAlgError("Nonpositive projected inverse diagonal")
    output = k @ coef + offset
    output[train] = yt - coef / diagonal[:, None]
    return output


def map_views(name, x, train, yt, *, cached=False):
    """Separate kernel regressions for each view with shared multiple RHS."""
    if name == "yeast":
        parts = [[x[:, :79]], [x[:, 79:]]]
        recipe = [("raw", 6.), ("unit", 6.)]
        regularizer = 2.
    elif name in ("nus-object", "nus-scene"):
        blocks = np.split(x, [64, 208, 281, 409], axis=1)
        parts = [blocks[:3], blocks[3:]]
        recipe = [("unit", 1.7), ("robust", 1.)]
        regularizer = 1.
    else:
        raise ValueError(name)
    views = []
    for group in parts:
        # Reuse the first component as the float64 accumulator. Keep the
        # original summation order for the training median and kernel mixture.
        k = None
        for block in group:
            for transform, bandwidth in recipe:
                component = radial(block, train, transform, bandwidth)
                if k is None:
                    k = component.astype(float, copy=False)
                else:
                    k += component
                del component
        k /= len(group) * len(recipe)
        solve = deleted_kernel_scores if cached else kernel_scores
        pred = solve(k, train, yt, regularizer)
        del k
        z = (pred - pred[train].mean(0)) / pred[train].std(0).clip(min=1e-6)
        views.append(z)
    return views


def fit(method, z, yt, scale, alpha, reg, seed, *, cache=None):
    """Return a predictor on unscaled features in standardized target units."""
    if cache is not None and method in ("MSTF", "vMSTF"):
        if scale not in cache:
            cache[scale] = AlignedViews([scale*x for x in z], yt)
        if method == "MSTF":
            model = cache[scale].mstf((reg,)*3, alpha, max_iter=80, tol=1e-5, seed=seed)
        else:
            model = cache[scale].vmstf((reg,)*2, max_iter=40, tol=1e-5)
        return lambda views: model.predict([scale*x for x in views]), len(model.history)
    train = [scale * x for x in z]
    if method == "ridge":
        design = np.hstack(train)
        gram = design.T @ design
        gram.flat[::len(gram)+1] += reg * len(design)
        coef = np.linalg.solve(gram, design.T @ yt)
        return lambda views: (np.hstack(views) * scale) @ coef, 1
    if method == "MSTF":
        model = fit_mstf([(train, yt)], (reg,)*3, alpha, init="supervised",
                         solver="lbfgs", max_iter=80, tol=1e-5, seed=seed)
    elif method == "vMSTF":
        model = fit_vmstf([(train, yt)], (reg,)*2, max_iter=40, tol=1e-5)
    else:
        raise ValueError(method)
    return lambda views: model.predict([scale * x for x in views]), len(model.history)


def choose(method, train, yt, val, yv, seed, *, cached=False):
    cache = {} if cached else None
    offset = yt.mean(0)
    std = yt.std(0).clip(min=.1)
    best = None
    normalized = (yt - offset) / std
    tic = perf_counter()
    for scale, alpha, reg in GRIDS[method]:
        start = perf_counter()
        predict, iterations = fit(method, train, normalized, scale, alpha, reg, seed, cache=cache)
        elapsed = perf_counter() - start
        val_acc, val_auc, _ = scores(yv, predict(val) * std + offset)
        merit = (val_acc + val_auc) / 2
        row = dict(scale=scale, alpha=alpha, reg=reg, val_acc=val_acc,
                   val_auc=val_auc, iterations=iterations, fit_seconds=elapsed)
        if best is None or merit > best[0]:
            best = merit, predict, row
        del predict
    _, selected, row = best
    row["search_seconds"] = perf_counter() - tic
    return lambda views: selected(views) * std + offset, row


def additive(predict, views):
    """Zero cross terms of the selected model without retraining it."""
    a, b = views
    left, right = np.zeros_like(a), np.zeros_like(b)
    return predict([a, right]) + predict([left, b]) - predict([left, right])


def run(name, raw, targets, seed, *, cached=False, mapper=None):
    """Evaluate a shared split. Optional mapper receives only the training targets."""
    order = split(len(targets), seed, None if name == "yeast" else 2000)
    idx = np.concatenate(order)
    nt, nv = len(order[0]), len(order[1])
    train, val, test = np.split(np.arange(len(idx)), [nt, nt + nv])
    y = targets[idx]
    start = perf_counter()
    if mapper is None:
        views = map_views(name, raw[idx], train, y[train], cached=cached)
    else:
        views = mapper(raw[idx], train, y[train])
    prep = perf_counter() - start
    zt, zv, zq = ([x[i] for x in views] for i in (train, val, test))
    for method in GRIDS:
        predict, row = choose(method, zt, y[train], zv, y[val], seed, cached=cached)
        p = predict(zq)
        acc, auc, eligible = scores(y[test], p)
        q = additive(predict, zq) if method != "ridge" else p
        reduced_acc, reduced_auc, _ = scores(y[test], q)
        yield dict(dataset=name, seed=seed, method=method, acc=acc, auc=auc,
                   auc_labels=eligible, additive_acc=reduced_acc, additive_auc=reduced_auc,
                   interaction_rms=np.sqrt(np.mean((p - q)**2)), prep_seconds=prep, **row)


def benchmark(directory, names, cohorts, *, cached=False):
    for name in names:
        data = loadmat(directory / (name + ".mat"))
        raw = data["data"].astype(float, copy=False)
        y = data["target"].T.astype(float)
        if (len(raw) != len(y) or not np.isin(y, [0, 1]).all()
                or raw.shape[1] != (103 if name == "yeast" else 634)
                or not np.isfinite(raw).all()):
            raise ValueError(f"Unexpected {name} layout")
        for cohort in cohorts:
            for seed in COHORTS[cohort]:
                for row in run(name, raw, y, seed, cached=cached):
                    yield {"cohort": cohort, **row}
        del raw, y, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--cohorts", nargs="+", choices=list(COHORTS), default=["paired", "additional"])
    parser.add_argument("--cached", action="store_true", help="Use aligned two-view statistics")
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    output = args.o or Path("refine_cached.csv" if args.cached else "refine.csv")
    with output.open("w", newline="") as file:
        for i, row in enumerate(benchmark(args.directory, args.datasets, args.cohorts, cached=args.cached)):
            if i == 0:
                writer = csv.DictWriter(file, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            file.flush()
            print(row["dataset"], row["seed"], row["method"],
                  round(row["search_seconds"], 2), flush=True)
