"""Paired NUS-Scene study with view-specific kernels and prior-aware scores."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.special import expit, logit

from mstf.aligned import deleted_kernel_scores
from experiments.data.prepare import SCENE
from experiments.refine import GRIDS, additive, choose, fit, scores, split
from experiments.scene.scene_fast import gaussian, ranked_cdf
from experiments.scene.scene_fusion import FROZEN, _blocks, shifted_root


COHORTS = {"paired": range(5), "previous": range(60, 65), "fresh": range(100, 105)}
GAINS = {"MSTF": 1.05, "vMSTF": 1.05, "ridge": 1.1}


def standardize(x, n):
    return (x - x[:n].mean(0)) / x[:n].std(0).clip(min=1e-6)


def prior_map(x, mu, n):
    """Mix each view score with a standardized logistic response."""
    if (x.ndim != 2 or mu.shape != (x.shape[1],) or not 0 < n <= len(x)
            or not np.all((mu >= 0) & (mu <= 1))):
        raise ValueError("Invalid training prevalence or scores")
    link = expit(2*x + logit(mu.clip(1e-6, 1.-1e-6)))
    return standardize(x + .4 * standardize(link, n), n)


def paired_views(raw, yt):
    """Training prefix only. Reuse descriptor kernels for the paired reference."""
    n = len(yt)
    if yt.ndim != 2 or not 1 < n <= len(raw) or not np.isin(yt, [0, 1]).all():
        raise ValueError("Expected aligned binary labels for the training prefix")
    train = np.arange(n)
    left, right = _blocks(raw)
    base = []
    for group, weights in ((left, (1, 1, 1)), (right, FROZEN)):
        fused = np.zeros((len(raw), n))
        if group is right:
            smooth = np.zeros_like(fused)
        for block, w in zip(group, weights, strict=True):
            if not w:
                continue
            for transform, ids in ((ranked_cdf, n), (shifted_root, slice(n))):
                k = gaussian(transform(block, ids), n)
                fused += w*k
                if group is right:
                    # Halve the Gaussian exponent before pooling the blocks.
                    smooth += w*np.sqrt(k, out=k)
                del k
        fused /= 2*sum(weights)
        base.append(standardize(deleted_kernel_scores(fused, train, yt, 1.), n))
    smooth /= 2*sum(FROZEN)
    changed = [base[0], standardize(deleted_kernel_scores(smooth, train, yt, .3), n)]
    mapped = [prior_map(x, yt.mean(0), n) for x in changed]
    return {"fusion": base, "width": changed, "prior": mapped}


def threshold_envelope(y, p):
    """Best attainable validation accuracy over one scalar threshold per label.

    No thresholds are returned or transferred to a test prediction. Equal
    scores move together and either constant prediction is allowed.
    """
    if (y.shape != p.shape or y.ndim != 2 or not y.size or not np.isfinite(p).all()
            or not np.isin(y, [0, 1]).all()):
        raise ValueError("Expected finite scores and binary validation labels")
    order = np.argsort(p, axis=0)[::-1]
    values = np.take_along_axis(p, order, axis=0)
    labels = np.take_along_axis(y, order, axis=0).astype(float)
    delta = np.cumsum(2*labels - 1., axis=0)
    delta[:-1][values[:-1] == values[1:]] = -np.inf
    return (len(y) - labels.sum(0) + np.maximum(0., delta.max(0))) / len(y)


def development(x, y):
    """Replay the two validation comparisons for the frozen settings only."""
    records = {}
    for seed in range(900, 912):
        train, val, _ = split(len(y), seed, 2000)
        yt, yv = y[train], y[val]
        n = len(train)
        mu = yt.mean(0)
        pipelines = paired_views(x[np.r_[train, val]], yt)
        if seed < 907:
            # Score mapping was screened first on the original kernel widths.
            pipelines["map"] = [prior_map(v, mu, n) for v in pipelines["fusion"]]
            for kind in ("fusion", "map"):
                zt, zv = ([v[rows] for v in pipelines[kind]]
                          for rows in (slice(n), slice(n, None)))
                for method in GRIDS:
                    predict, _ = choose(method, zt, yt, zv, yv, seed, cached=True)
                    gain = 1. if kind == "fusion" else GAINS[method]
                    p = mu + gain * (predict(zv) - mu)
                    key = ("900-906", kind, method)
                    records.setdefault(key, []).append(scores(yv, p)[:2])
        else:
            # Kernel comparison used a single ridge setting on raw view scores.
            for kind in ("fusion", "width"):
                zt, zv = ([v[rows] for v in pipelines[kind]]
                          for rows in (slice(n), slice(n, None)))
                std = yt.std(0).clip(min=.1)
                predict, _ = fit("ridge", zt, (yt-mu)/std, .04, None, .0003, seed)
                key = ("907-911", kind, "ridge")
                records.setdefault(key, []).append(scores(yv, predict(zv)*std + mu)[:2])
    for key, values in records.items():
        yield (*key, *np.mean(values, axis=0))


def run(x, y, seed):
    ids = np.concatenate(split(len(y), seed, 2000))
    train, val, test = np.split(np.arange(len(ids)), [1200, 1600])
    targets = y[ids]
    yt, yv, yq = targets[train], targets[val], targets[test]
    mu = yt.mean(0)
    start = perf_counter()
    pipelines = paired_views(x[ids], yt)
    prep = perf_counter() - start
    for name, views in pipelines.items():
        zt, zv, zq = ([v[s] for v in views] for s in (train, val, test))
        for method in GRIDS:
            predict, row = choose(method, zt, yt, zv, yv, seed, cached=True)
            gain = GAINS[method] if name == "prior" else 1.
            val_raw = predict(zv)
            envelope = threshold_envelope(yv, val_raw)
            val_adjusted = mu + gain*(val_raw - mu)
            raw = predict(zq)
            main = additive(predict, zq) if method != "ridge" else raw
            p = mu + gain*(raw - mu)
            q = mu + gain*(main - mu)
            acc, auc, eligible = scores(yq, p)
            acc0, auc0, _ = scores(yq, q)
            entry = dict(seed=seed, pipeline=name, method=method,
                         acc=acc, auc=auc, auc_labels=eligible,
                         unadjusted_acc=np.mean((raw >= .5) == yq),
                         additive_acc=acc0, additive_auc=auc0,
                         majority_acc=np.mean((mu >= .5) == yq),
                         val_adjusted_acc=np.mean((val_adjusted >= .5) == yv),
                         val_threshold_envelope=envelope.mean(), gain=gain,
                         shared_prep_seconds=prep, **row)
            detail = []
            if name == "prior":
                for i, label in enumerate(SCENE):
                    pos = yq[:, i] == 1
                    pred = p[:, i] >= .5
                    detail.append(dict(seed=seed, method=method, label=label,
                                       training_prior=mu[i], positives=int(pos.sum()),
                                       negatives=int((~pos).sum()),
                                       fp=int((pred & ~pos).sum()), fn=int((~pred & pos).sum()),
                                       val_threshold_envelope=envelope[i]))
            yield entry, detail


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cohort", choices=list(COHORTS))
    group.add_argument("--development", action="store_true")
    parser.add_argument("-o", type=Path, default=Path("scene_calibration.csv"))
    args = parser.parse_args()
    source = loadmat(args.data / "nus-scene.mat")
    x = source["data"].astype(float, copy=False)
    y = source["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, [0, 1]).all():
        raise ValueError("Unexpected NUS-Scene reconstruction")
    if args.development:
        print("seeds pipeline method val_acc val_auc")
        for result in development(x, y):
            print(*result, flush=True)
        raise SystemExit(0)
    details = args.o.with_name(args.o.stem + "_labels.csv")
    with args.o.open("w", newline="") as f, details.open("w", newline="") as g:
        for cohort, seeds in COHORTS.items():
            if args.cohort and args.cohort != cohort:
                continue
            for seed in seeds:
                for row, labels in run(x, y, seed):
                    rec = {"cohort": cohort, **row}
                    if not f.tell():
                        out = csv.DictWriter(f, fieldnames=rec, lineterminator="\n")
                        out.writeheader()
                    out.writerow(rec)
                    for label in labels:
                        rec = {"cohort": cohort, **label}
                        if not g.tell():
                            by_label = csv.DictWriter(g, fieldnames=rec, lineterminator="\n")
                            by_label.writeheader()
                        by_label.writerow(rec)
                f.flush()
                g.flush()
                print(cohort, seed, flush=True)
