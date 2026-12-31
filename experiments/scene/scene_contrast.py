"""Train-only contrast kernels and task calibration on reconstructed NUS-Scene."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat
from scipy.special import expit, logit

from experiments import RESULTS
from mstf.aligned import deleted_kernel_scores
from experiments.refine import GRIDS, additive, fit, scores, split
from experiments.scene.scene_calibration import prior_map, standardize, threshold_envelope
from experiments.scene.scene_fast import ranked_cdf
from experiments.scene.scene_fusion import _blocks, shifted_root
from experiments.scene.scene_residual import anchor, scene_views as residual_views, select


def gaussian_mean(features, n):
    """Use the mean of all squared training pair distances, diagonal included."""
    if features.ndim != 2 or not 1 < n <= len(features):
        raise ValueError("Expected a matrix with at least two training rows")
    z = np.ascontiguousarray(features, dtype=np.float32)
    width = max(2. * np.sum(np.var(z[:n], axis=0, dtype=np.float64)), 1.e-8)
    norm = np.einsum("ij,ij->i", z, z)
    k = z @ z[:n].T
    k *= -2.
    k += norm[:, None]
    k += norm[:n]
    np.maximum(k, 0., out=k)
    np.fill_diagonal(k[:n], 0.)
    k *= -1./width
    return np.exp(k, out=k)


def kernels(x, n):
    """Yield a base and a contrast kernel for each descriptor family."""
    left, (wt, cm, contrast, symmetric, pooled) = _blocks(x)

    def ranked(block):
        return gaussian_mean(ranked_cdf(block, n), n)

    # The four 36-column blocks of the correlogram have similar levels.
    # Center corresponding columns across blocks, then normalize per image.
    corr = left[1].reshape(-1, 4, 36)
    c = corr - corr.mean(axis=1, keepdims=True)
    c /= c.std(axis=(1, 2), keepdims=True).clip(min=1.e-6)
    k = np.zeros((len(x), n), np.float32)
    for block in left:
        k += ranked(block)
        k += gaussian_mean(shifted_root(block, slice(n)), n)
    k /= 6
    yield k, ranked(c.reshape(len(x), -1))

    grid = cm.reshape(-1, 5, 5, 9)
    texture = wt.reshape(-1, 16, 8)
    right = (wt, contrast, symmetric, pooled, grid.std(axis=1).reshape(len(x), -1),
             np.sort(grid, axis=1).reshape(cm.shape), texture.std(axis=2))
    k = np.zeros((len(x), n), np.float32)
    for block, weight in zip(right, (3, 6, 6, 3, 2, 2, 2), strict=True):
        k += weight * ranked(block)
    k /= 24
    local = texture - texture.mean(axis=1, keepdims=True)
    yield k, ranked(local.reshape(wt.shape))


def calibrate(z, yt, *, return_fit=False):
    """Ridge-logistic map per task. Newton systems have two unknowns each.

    With return_fit=True also return the slope, intercept, training
    mean and scale for applying the same map to new standardized scores.
    """
    n = len(yt)
    x = z[:n]
    prior = logit(yt.mean(axis=0).clip(1.e-5, 1.-1.e-5))
    b = prior.copy()
    a = np.zeros_like(prior)
    for _ in range(12):
        p = expit(a*x + b)
        w = p*(1-p)
        aa = (w*x*x).sum(0) + 5.
        ab = (w*x).sum(0)
        bb = w.sum(0) + 1.
        ga = (x*(p-yt)).sum(0) + 5.*a
        gb = (p-yt).sum(0) + b - prior
        da = (ga*bb-gb*ab)/(aa*bb-ab*ab)
        db = (gb-da*ab)/bb
        a -= da
        b -= db
    response = expit(a*z+b)
    mapped = standardize(response, n)
    if return_fit:
        return mapped, a, b, response[:n].mean(0), response[:n].std(0).clip(min=1.e-6)
    return mapped


def raw_scores(base, contrast, weight, yt):
    n = len(yt)
    k = (1.-weight)*base + weight*contrast
    pred = deleted_kernel_scores(k, np.arange(n), yt, 1.)
    return standardize(pred, n)


def development(x, y, seed):
    """Only the training and validation partitions are used."""
    train, val, _ = split(len(y), seed, 2000)
    yt, yv = y[train], y[val]
    n = len(yt)
    mu = yt.mean(0)
    scale = yt.std(0).clip(min=.1)
    designs = []
    for base, extra in kernels(x[np.r_[train, val]], n):
        choices = {}
        for weight in (0., .25, .5):
            z = raw_scores(base, extra, weight, yt)
            calibrated = calibrate(z, yt)
            choices[weight, "prior"] = prior_map(z, mu, n)
            for mixture in (.5, 1.):
                choices[weight, str(mixture)] = standardize(
                    (1.-mixture)*z + mixture*calibrated, n)
        designs.append(choices)
    for wl, wr in ((0., 0.), (0., .25), (.25, .25), (.25, .5), (0., .5)):
        for mapping in ("prior", "0.5", "1.0"):
            views = [designs[0][wl, mapping], designs[1][wr, mapping]]
            zt, zv = ([z[s] for z in views] for s in (slice(n), slice(n, None)))
            for strength in (0., 1.):
                residual = (yt-mu)/scale - strength*anchor(zt)
                model, _ = fit("ridge", zt, residual, .04, None, .0003, seed)
                p = mu + 1.05*scale*(model(zv) + strength*anchor(zv))
                acc, auc, _ = scores(yv, p)
                yield dict(seed=seed, left=wl, right=wr, mapping=mapping,
                           strength=strength, val_acc=acc, val_auc=auc)


# Selected once on development seeds 3730--3737 by mean validation ACC + AUC.
WEIGHTS = (.25, .25)
MIX = .5
STRENGTH = 1.


HISTORICAL = (*range(5), *range(60, 65), *range(100, 105), *range(200, 205))
FRESH = tuple(range(300, 305))


def contrast_views(x, yt):
    """Inputs must start with the rows of the training labels, in order."""
    n = len(yt)
    if (yt.ndim != 2 or not yt.size or not 1 < n <= len(x)
            or not np.isin(yt, [0, 1]).all()):
        raise ValueError("Expected binary training targets with matching leading rows")
    out = []
    for weight, (base, extra) in zip(WEIGHTS, kernels(x, n), strict=True):
        z = raw_scores(base, extra, weight, yt)
        mapped = standardize((1.-MIX)*z + MIX*calibrate(z, yt), n)
        out.append(mapped)
    return out


def evaluate(x, y, seed):
    """Run the frozen design, including v5 on new draws for comparable timing."""
    train, val, test = split(len(y), seed, 2000)
    yt, yv = y[train], y[val]
    n = len(yt)
    inputs = x[np.r_[train, val, test]]
    modes = ("contrast",)
    if seed in FRESH:
        modes = ("contrast", "residual") if seed % 2 else ("residual", "contrast")
    for mode in modes:
        transform = contrast_views if mode == "contrast" else residual_views
        strength = STRENGTH if mode == "contrast" else 1.
        tic = process_time()
        z = transform(inputs, yt)
        prep = process_time() - tic
        zv = [v[n:n+len(yv)] for v in z]
        zq = [v[n+len(yv):] for v in z]
        for method in GRIDS:
            pred, row = select(method, z, yt, yv, seed, strength)
            envelope = threshold_envelope(yv, pred(zv)).mean()
            p = pred(zq)
            q = p if method == "ridge" else additive(pred, zq)
            acc, auc, labels = scores(y[test], p)
            acc0, auc0, _ = scores(y[test], q)
            yield dict(seed=seed, pipeline=mode, method=method, **row,
                       shared_prep_cpu_seconds=prep, val_threshold_envelope=envelope,
                       acc=acc, auc=auc, auc_labels=labels, additive_acc=acc0,
                       additive_auc=auc0, interaction_rms=np.sqrt(np.mean((p-q)**2)))


def summarize(folder):
    """Join the three committed ledgers by method and seed, checking coverage."""
    def load(name):
        with (folder / name).open() as f:
            return list(csv.DictReader(f))

    def index(rows):
        out = {(r["method"], int(r["seed"])): r for r in rows}
        if len(out) != len(rows):
            raise ValueError("Duplicate method and seed")
        return out

    records = load("scene_contrast.csv")
    old = index([r for r in load("scene_residual.csv") if float(r["strength"]) == 1.]
                + [r for r in load("scene_residual_fresh.csv") + records
                   if r["pipeline"] == "residual"])
    new = index([r for r in records if r["pipeline"] == "contrast"])
    expected = {(m, s) for m in GRIDS for s in HISTORICAL + FRESH}
    if set(new) != expected or set(old) != expected:
        raise ValueError("Incomplete paired comparison")
    for label, seeds in (("historical", HISTORICAL), ("fresh", FRESH),
                         ("pooled", HISTORICAL + FRESH)):
        for method in GRIDS:
            def metric(data, prefix=""):
                return np.array([[float(data[method, s][prefix+k]) for k in ("acc", "auc")]
                                 for s in seeds])

            a, b = metric(old), metric(new)
            print(label, method, "old ACC/AUC", a.mean(0), "new", b.mean(0),
                  "wins", (b > a).sum(0))
            if label == "pooled":
                # Reuse one common set of whole-split resamples for all methods.
                idx = np.random.default_rng(3730).integers(len(seeds), size=(20000, len(seeds)))
                deltas = (b - a)[idx].mean(1)
                print("  paired change interval rows, ACC/AUC columns",
                      np.quantile(deltas, [.025, .975], axis=0))
                env = [float(new[method, s]["val_threshold_envelope"]) for s in seeds]
                print("  full minus additive", (b-metric(new, "additive_")).mean(0),
                      "mean validation threshold envelope", np.mean(env))

    for name, data in (("residual", old), ("contrast", new)):
        prep = [float(data["MSTF", s]["shared_prep_cpu_seconds"]) for s in FRESH]
        search = [sum(float(data[m, s]["search_cpu_seconds"]) for m in GRIDS)
                  for s in FRESH]
        print(name, "fresh medians, prep and all searches including prep",
              np.median(prep), np.median(np.add(prep, search)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--summary", action="store_true", help="Use archived study CSV files")
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if args.summary:
        summarize(RESULTS)
        raise SystemExit
    if args.data is None or args.o is None:
        parser.error("Provide a data folder and -o output.csv")
    raw = loadmat(args.data / "nus-scene.mat")
    x = raw["data"].astype(float, copy=False)
    y = raw["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected the reconstructed NUS-Scene data")
    seeds = range(3730, 3738) if args.development else HISTORICAL + FRESH
    study = development if args.development else evaluate
    with args.o.open("w", newline="") as stream:
        for seed in seeds:
            for row in study(x, y, seed):
                if not stream.tell():
                    out = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    out.writeheader()
                out.writerow(row)
            stream.flush()
            print(seed, flush=True)
