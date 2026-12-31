"""Five independently seeded 60/20/20 splits. Only validation selects models."""
import argparse
from pathlib import Path
from time import perf_counter
import csv

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigh
from scipy.spatial.distance import cdist
from scipy.stats import rankdata

from mstf.model import fit_mstf, fit_vmstf
from experiments.data.nus_pca import Projection


# Table 3. Each pair is (binary task accuracy, macro ROC AUC).
TARGETS = {
    "emotions": {"MSTF": (.785, .820), "vMSTF": (.799, .842)},
    "yeast": {"MSTF": (.807, .708), "vMSTF": (.805, .707)},
    "fox": {"MSTF": (.979, .997), "vMSTF": (.976, .996)},
    "nus-object": {"MSTF": (.892, .891), "vMSTF": (.885, .884)},
    "nus-scene": {"MSTF": (.905, .817), "vMSTF": (.903, .809)},
    "mirflickr": {"MSTF": (.663, .663), "vMSTF": (.617, .594)},
    "corel5k": {"MSTF": (.829, .677), "vMSTF": (.818, .577)},
}


def split(n, seed, subset=None):
    order = np.random.default_rng(seed).permutation(n)[:subset]
    n = len(order)
    return tuple(np.split(order, [round(.6 * n), round(.8 * n)]))


def scores(y, pred, exclusive=False):
    """Binary accuracy and macro AUC over aligned, finite scores."""
    y, pred = np.asarray(y), np.asarray(pred)
    if (y.shape != pred.shape or y.ndim not in (1, 2) or not y.size
            or y.dtype.kind not in "biuf" or np.any((y != 0) & (y != 1))
            or pred.dtype.kind not in "biuf" or not np.isfinite(pred).all()):
        raise ValueError("Expected aligned binary targets and finite real predictions")
    if y.ndim == 1:
        y, pred = y[:, None], pred[:, None]
    positive = np.count_nonzero(y, axis=0)
    valid = (positive > 0) & (positive < len(y))
    if not valid.any():
        raise ValueError("No label with both classes in evaluation set")
    numerator = (rankdata(pred, axis=0) * y).sum(0) - positive * (positive + 1) / 2
    auc = numerator[valid] / (positive[valid] * (len(y) - positive[valid]))
    if exclusive:
        binary = np.arange(y.shape[1])[None, :] == pred.argmax(1)[:, None]
    else:
        binary = pred >= .5
    return float((binary == y).mean()), float(auc.mean()), int(valid.sum())


def project(x, train, components, rbf=False):
    """Fit a centered kernel on training rows, transform all splits."""
    if rbf:
        kernel = np.exp(-cdist(x, x[train], "sqeuclidean") / x.shape[1])
    else:
        kernel = x @ x[train].T
    z = project_kernel(kernel, train, components)
    return z / max(1e-8, z[train].std())


def project_kernel(kernel, train, components):
    """Center a private all-by-train kernel in place and return PCA scores."""
    kernel -= kernel[train].mean(0)
    kernel -= kernel.mean(1, keepdims=True)
    n = len(train)
    s, u = eigh(kernel[train], subset_by_index=(n - components, n - 1))
    return kernel @ (u[:, ::-1] / np.sqrt(np.maximum(s[::-1], 1e-10)))


def features(name, x, train, mapped, *, gram_pca=False):
    if name == "fox":
        dims = [128, 8] if mapped else [19, 69]
        views = np.split(x, [2711], axis=1)
        if mapped:
            for i, z in enumerate(views):
                z = np.sign(z) * np.sqrt(np.abs(z))
                views[i] = z / np.maximum(1e-8, np.linalg.norm(z, axis=1, keepdims=True))
        return [project(z, train, d) * .05 for z, d in zip(views, dims)]
    if name.startswith("nus"):
        views = np.split(x, [281], axis=1)
        if mapped:
            for i, z in enumerate(views):
                z = np.sign(z) * np.sqrt(np.abs(z))
                views[i] = z / np.maximum(1e-8, np.linalg.norm(z, axis=1, keepdims=True))
        if not gram_pca and len(train) > max(z.shape[1] for z in views):
            return [Projection.fit(z[train]).transform(z) for z in views]
        return [project(z, train, 39, rbf=False) * .05 for z in views]
    x = (x - x[train].mean(0)) / np.maximum(x[train].std(0), 1e-6)
    views = np.split(np.clip(x, -3, 3), [64 if name == "emotions" else 79], axis=1)
    if mapped:
        views = [project(z, train, d, rbf=True) for z, d in zip(views, (64, 16))]
    return [z * .05 for z in views]


def fit_candidate(method, groups, reg, alpha, seed):
    if method == "MSTF":
        return fit_mstf(groups, (reg,) * 3, alpha, seed=seed,
                        solver="lbfgs", init="supervised")
    return fit_vmstf(groups, (reg,) * 2)


def select_model(method, views, y, train, val, seed, exclusive, fit=fit_candidate):
    """Fit the original grid and retain the first validation maximizer."""
    offset = y[train].mean(0)
    groups = [([z[train] for z in views], y[train] - offset)]
    best = None
    start = perf_counter()
    validation = [z[val] for z in views]
    labels = y[val]
    if method == "MSTF":
        grid = [(reg, alpha) for reg in (1e-4, 3e-4, 1e-3) for alpha in (.15, .25)]
    else:
        grid = [(reg, None) for reg in (1e-4, 3e-4, 1e-3)]
    for reg, alpha in grid:
        tic = perf_counter()
        model = fit(method, groups, reg, alpha, seed)
        elapsed = perf_counter() - tic
        p = model.predict(validation) + offset
        acc, auc, _ = scores(labels, p, exclusive)
        merit = (acc + auc) / 2
        if best is None or merit > best[0]:
            best = merit, model, reg, alpha, elapsed
        del model, p
    merit, model, reg, alpha, elapsed = best
    search = perf_counter() - start
    return model, offset, merit, reg, alpha, elapsed, search


def trial(method, views, y, train, val, test, seed, exclusive):
    model, offset, merit, reg, alpha, elapsed, search = select_model(
        method, views, y, train, val, seed, exclusive)
    p = model.predict([z[test] for z in views]) + offset
    acc, auc, valid = scores(y[test], p, exclusive)
    return dict(reg=reg, alpha=alpha, validation=merit, acc=acc, auc=auc,
                acc_threshold=float(((p >= .5) == y[test]).mean()),
                auc_labels=valid, iterations=len(model.history),
                fit_seconds=elapsed, search_seconds=search)


def evaluate(directory, name, seeds=range(5), modes=(False, True), *, gram_pca=False):
    mat = loadmat(directory / (name + ".mat"))
    x = mat["data"].astype(float)
    y = mat["target"].T.astype(float)
    if x.shape[0] != y.shape[0] or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary labels in shape (tasks, samples)")
    if name == "fox" and not np.all(y.sum(1) == 1):
        raise ValueError("FOX decoding requires exactly one class per sample")
    for seed in seeds:
        train, val, test = split(len(y), seed, 2000 if name.startswith("nus") else None)
        # Drop unused rows before computing NUS kernels.
        idx = np.r_[train, val, test]
        order = np.arange(len(idx))
        train, val, test = np.split(order, [len(train), len(train) + len(val)])
        for mapped in modes:
            tic = perf_counter()
            views = features(name, x[idx], train, mapped, gram_pca=gram_pca)
            prep = perf_counter() - tic
            for method in ("MSTF", "vMSTF"):
                result = trial(method, views, y[idx], train, val, test, seed, name == "fox")
                yield dict(dataset=name, preprocessing="mapped" if mapped else "base",
                           seed=seed, method=method, prep_seconds=prep, **result)


def summarize(rows):
    groups = sorted({(r["dataset"], r["preprocessing"], r["method"]) for r in rows})
    for name, mode, method in groups:
        subset = [r for r in rows if (r["dataset"], r["preprocessing"], r["method"])
                  == (name, mode, method)]
        metrics = np.array([[r["acc"], r["auc"]] for r in subset], dtype=float)
        print(name, mode, method, len(subset), metrics.mean(0).round(5), "+/-",
              metrics.std(0, ddof=1).round(5), "target", TARGETS[name][method])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("names", nargs="+", choices=list(TARGETS)[:5])
    parser.add_argument("-o", "--output", type=Path, default=Path("results.csv"))
    parser.add_argument("--gram-pca", action="store_true",
                        help="Reproduce the older sample-space PCA on NUS inputs")
    args = parser.parse_args()
    rows = []
    with args.output.open("w", newline="") as fp:
        for dataset in args.names:
            for row in evaluate(args.data, dataset, gram_pca=args.gram_pca):
                if not rows:
                    writer = csv.DictWriter(fp, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                fp.flush()
                rows.append(row)
                print(dataset, row["seed"], row["preprocessing"], row["method"],
                      round(row["search_seconds"], 2), "s", flush=True)
    summarize(rows)
