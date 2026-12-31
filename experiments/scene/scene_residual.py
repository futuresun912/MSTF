"""NUS-Scene with a per-task offset and two-view residual predictors."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from mstf.aligned import deleted_kernel_scores
from experiments.refine import GRIDS, additive, choose, fit, scores, split
from experiments.scene.scene_calibration import GAINS, paired_views, prior_map, standardize
from experiments.scene.scene_fast import gaussian, ranked_cdf
from experiments.scene.scene_fusion import _blocks, shifted_root


def candidates(x, yt, *, screen=False):
    """Construct the frozen design, optionally replaying the validation screen."""
    n = len(yt)
    if yt.ndim != 2 or not 1 < n <= len(x) or not np.isin(yt, [0, 1]).all():
        raise ValueError("Expected binary training labels aligned to the input prefix")
    left, (wt, cm, contrast, symmetric, pooled) = _blocks(x)
    grid = cm.reshape(-1, 5, 5, 9)
    right = (wt, contrast, symmetric, pooled, grid.std(axis=1).reshape(len(x), -1),
             np.sort(grid, axis=1).reshape(cm.shape), wt.reshape(-1, 16, 8).std(axis=2))

    def solve(k):
        raw = deleted_kernel_scores(k, np.arange(n), yt, 1.)
        return standardize(raw, n)

    k = np.zeros((len(x), n))
    for block in left:
        k += gaussian(ranked_cdf(block, n), n)
        k += gaussian(shifted_root(block, slice(n)), n)
    first = solve(k / 6.)
    k.fill(0.)
    if screen:
        base = np.zeros_like(k)
        roots = np.zeros_like(k)
    designs = {}
    # The last three blocks share one quarter of the kernel weight.
    # For each single-block control that one block receives the entire quarter.
    for i, (block, weight) in enumerate(zip(right, (3, 6, 6, 3, 2, 2, 2), strict=True)):
        component = gaussian(ranked_cdf(block, n), n)
        k += weight * component
        if screen:
            if i < 4:
                base += weight * component
                roots += weight * gaussian(shifted_root(block, slice(n)), n)
            else:
                name = ("spread", "sorted", "texture")[i - 4]
                designs[name] = solve((base + 6. * component) / 24.)
    designs["pooled"] = solve(k / 24.)
    if screen:
        designs["rank"] = solve(base / 18.)
        designs["fusion"] = solve((base + roots) / 36.)
    return {key: [first, second] for key, second in designs.items()}


def scene_views(x, yt):
    """Apply the prior map to the frozen pair of deleted kernel scores."""
    return [prior_map(z, yt.mean(0), len(yt)) for z in candidates(x, yt)["pooled"]]


def development(x, y, seed):
    """Screen 36 settings using only the training and validation examples."""
    train, val, _ = split(len(y), seed, 2000)
    yt, yv = y[train], y[val]
    mu = yt.mean(0)
    scale = yt.std(0).clip(min=.1)
    n = len(yt)
    for key, z in candidates(x[np.r_[train, val]], yt, screen=True).items():
        for mapped in (False, True):
            views = [prior_map(a, mu, n) for a in z] if mapped else z
            zt, zv = ([a[s] for a in views] for s in (slice(n), slice(n, None)))
            for strength in (0., .5, 1.):
                residual = (yt - mu) / scale - strength * anchor(zt)
                model, _ = fit("ridge", zt, residual, .04, None, .0003, seed)
                p = mu + 1.05 * scale * (model(zv) + strength * anchor(zv))
                acc, auc, _ = scores(yv, p)
                yield dict(seed=seed, view=key, mapped=mapped, strength=strength,
                           val_acc=acc, val_auc=auc)


def anchor(views):
    """Independent per-label offset in standardized units."""
    left, right = views
    return .25 * (left + right)


def select(method, views, yt, yv, seed, strength):
    """Fit the standard method to residuals, restore the offset before scoring."""
    n = len(yt)
    train, val = ([z[s] for z in views] for s in (slice(n), slice(n, n + len(yv))))
    mu = yt.mean(0)
    scale = yt.std(0).clip(min=.1)
    gain = GAINS[method]
    targets = (yt - mu) / scale - strength * anchor(train)
    cache = {}
    trials = []
    tic = process_time()
    for size, alpha, reg in GRIDS[method]:
        start = process_time()
        model, steps = fit(method, train, targets, size, alpha, reg, seed, cache=cache)
        elapsed = process_time() - start

        def predict(z, model=model):
            return mu + gain * scale * (model(z) + strength * anchor(z))

        acc, auc, _ = scores(yv, predict(val))
        row = dict(scale=size, alpha=alpha, reg=reg, val_acc=acc, val_auc=auc,
                   iterations=steps, fit_cpu_seconds=elapsed)
        trials.append(((acc + auc) / 2, predict, row))
    _, selected, row = max(trials, key=lambda item: item[0])
    row["search_cpu_seconds"] = process_time() - tic
    return selected, row


def run(x, y, seed):
    train, val, test = split(len(y), seed, 2000)
    yt, yv = y[train], y[val]
    ids = np.r_[train, val, test]
    start = process_time()
    z = scene_views(x[ids], yt)
    prep = process_time() - start
    zq = [a[len(yt) + len(yv):] for a in z]
    for strength in (0., 1.):
        for method in GRIDS:
            predict, row = select(method, z, yt, yv, seed, strength)
            p = predict(zq)
            q = p if method == "ridge" else additive(predict, zq)
            acc, auc, n = scores(y[test], p)
            acc0, auc0, _ = scores(y[test], q)
            yield dict(seed=seed, view="pooled", strength=strength, method=method,
                       shared_prep_cpu_seconds=prep, **row, acc=acc, auc=auc, auc_labels=n,
                       additive_acc=acc0, additive_auc=auc0,
                       interaction_rms=np.sqrt(np.mean((p - q)**2)))


def fresh(x, y, seed):
    """Evaluate the two frozen pipelines on paired, previously unused seeds."""
    train, val, test = split(len(y), seed, 2000)
    yt, yv = y[train], y[val]
    inputs = x[np.r_[train, val, test]]
    mu = yt.mean(0)
    n = len(yt)
    end = n + len(yv)
    for pipeline in ("prior", "residual"):
        start = process_time()
        if pipeline == "prior":
            z = paired_views(inputs, yt)["prior"]
        else:
            z = scene_views(inputs, yt)
        prep = process_time() - start
        zt, zv, zq = ([a[s] for a in z] for s in (slice(n), slice(n, end), slice(end, None)))
        for method in GRIDS:
            start = process_time()
            if pipeline == "prior":
                raw, row = choose(method, zt, yt, zv, yv, seed, cached=True)

                def predict(views, raw=raw, gain=GAINS[method]):
                    return mu + gain * (raw(views) - mu)
            else:
                predict, row = select(method, z, yt, yv, seed, 1.)
            search = process_time() - start
            p = predict(zq)
            q = p if method == "ridge" else additive(predict, zq)
            acc, auc, labels = scores(y[test], p)
            acc0, auc0, _ = scores(y[test], q)
            yield dict(seed=seed, pipeline=pipeline, method=method, scale=row["scale"],
                       alpha=row["alpha"], reg=row["reg"], iterations=row["iterations"],
                       acc=acc, auc=auc, auc_labels=labels, additive_acc=acc0, additive_auc=auc0,
                       interaction_rms=np.sqrt(np.mean((p - q)**2)),
                       shared_prep_cpu_seconds=prep, search_cpu_seconds=search)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--development", action="store_true")
    modes.add_argument("--fresh", action="store_true")
    parser.add_argument("-o", required=True, type=Path)
    args = parser.parse_args()
    source = loadmat(args.data / "nus-scene.mat")
    x = source["data"].astype(float, copy=False)
    y = source["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected reconstructed NUS-Scene input")
    if args.development:
        seeds, evaluate = range(3120, 3124), development
    elif args.fresh:
        seeds, evaluate = range(200, 205), fresh
    else:
        seeds, evaluate = (*range(5), *range(60, 65), *range(100, 105)), run
    with args.o.open("w", newline="") as f:
        for seed in seeds:
            for row in evaluate(x, y, seed):
                if not f.tell():
                    out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    out.writeheader()
                out.writerow(row)
            f.flush()
            print(seed, flush=True)
