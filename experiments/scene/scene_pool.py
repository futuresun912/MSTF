"""NUS-Scene experiments with task-specific, two-view score pooling."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from mstf.aligned import deleted_kernel_scores
from experiments.scene.scene_contrast import (FRESH as PREVIOUS, HISTORICAL, calibrate, contrast_views,
                            gaussian_mean, kernels, standardize)
from experiments.scene.scene_fusion import _blocks
from experiments.scene.scene_residual import anchor, select
from experiments.refine import GRIDS, additive, fit, scores, split

DEVELOPMENT = tuple(range(4740, 4748))
FRESH = tuple(range(410, 420))
# Maximize mean validation (ACC + AUC)/2 or ACC in the ridge screen.
# The recorded proxy penalty is not imposed on the downstream fits.
CHOICES = {
    "joint": ("blend", "old", "fitted", .001, 1.05),
    "accuracy": ("old", "bounded", "fitted", .001, 1.15),
}


def bounded(x, n):
    """Soft saturation in training-standardized coordinates."""
    if not 1 < n <= len(x):
        raise ValueError("Expected at least two training rows")
    z = np.array(x, dtype=np.float32, order="C", copy=True)
    z -= z[:n].mean(axis=0)
    z /= z[:n].std(axis=0).clip(min=1.e-5)
    return z / np.sqrt(1. + z*z)


def color_edge(x, n):
    """Log histogram kernel and folded edge direction kernel."""
    left, _ = _blocks(x)
    color = x[:, :281]
    shifted = np.maximum(color - color[:n].min(axis=0), 0.)
    log = gaussian_mean(np.log1p(50.*shifted), n)
    folded = left[-1][:, :72].reshape(len(x), 2, 36).mean(axis=1)
    edge = gaussian_mean(bounded(folded, n), n)
    return log, edge


def saturated_texture(x, n):
    """Use bounded coordinates for the texture and color moment kernels."""
    _, (wt, cm, contrast, symmetric, pooled) = _blocks(x)
    grid = cm.reshape(-1, 5, 5, 9)
    texture = wt.reshape(-1, 16, 8)
    local = texture - texture.mean(axis=1, keepdims=True)
    blocks = (wt, contrast, symmetric, pooled, grid.std(axis=1).reshape(len(x), -1),
              np.sort(grid, axis=1).reshape(cm.shape), texture.std(axis=2),
              local.reshape(wt.shape))
    k = np.zeros((len(x), n), np.float32)
    for b, w in zip(blocks, (3, 6, 6, 3, 2, 2, 2, 8), strict=True):
        k += w*gaussian_mean(bounded(b, n), n)
    return k/32.


def deleted(k, yt):
    n = len(yt)
    z = standardize(deleted_kernel_scores(k, np.arange(n), yt, 1.), n)
    return standardize(.5*(z + calibrate(z, yt)), n)


def slopes(views, yt, penalty=.5):
    """Fit two ridge slopes per label using standardized training scores."""
    if len(views) != 2 or not np.isfinite(penalty) or penalty <= 0:
        raise ValueError("Expected two views and a positive penalty")
    n = len(yt)
    if (yt.ndim != 2 or not yt.size or not np.isin(yt, (0, 1)).all() or
            any(v.ndim != 2 or v[:n].shape != yt.shape for v in views)):
        raise ValueError("Expected binary targets and matching score columns")
    z = np.stack([a[:n].T for a in views], axis=-1)
    labels = (yt-yt.mean(0))/yt.std(0).clip(min=.1)
    zt = z.swapaxes(1, 2)
    beta = np.linalg.solve(zt @ z + n*penalty*np.eye(2), zt @ labels.T[:, :, None])
    return beta[:, :, 0].T


def offset(views, beta):
    return views[0]*beta[0] + views[1]*beta[1]


def development(x, y, seed):
    """Compare offset and kernel variants on training/validation rows only."""
    tr, va, _ = split(len(y), seed, 2000)
    yt, yv = y[tr], y[va]
    mu, sd = yt.mean(0), yt.std(0).clip(min=.1)
    n = len(yt)
    inputs = x[np.r_[tr, va]]
    a, b = [.75*old + .25*extra for old, extra in kernels(inputs, n)]
    log, edge = color_edge(inputs, n)
    left = dict(old=deleted(a, yt), blend=deleted(.25*a+.5*log+.25*edge, yt),
                compact=deleted(.6*log+.4*edge, yt))
    right = dict(old=deleted(b, yt), bounded=deleted(saturated_texture(inputs, n), yt))
    for i, first in left.items():
        for j, second in right.items():
            z = [first, second]
            train = [v[:n] for v in z]
            val = [v[n:] for v in z]
            for rule in ("fixed", "fitted"):
                base = anchor(z) if rule == "fixed" else offset(z, slopes(z, yt))
                targets = (yt-mu)/sd - base[:n]
                for reg in (.0003, .001):
                    model, _ = fit("ridge", train, targets, .04, None, reg, seed)
                    raw = base[n:] + model(val)
                    for gain in (1.05, 1.15):
                        acc, auc, _ = scores(yv, mu + gain*sd*raw)
                        yield dict(seed=seed, left=i, right=j, offset=rule,
                                   reg=reg, gain=gain, val_acc=acc, val_auc=auc)


def write(folder, output, seeds, study):
    src = loadmat(folder / "nus-scene.mat")
    x = src["data"].astype(float, copy=False)
    y = src["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected reconstructed NUS-Scene input")
    with output.open("w", newline="") as stream:
        for seed in seeds:
            for row in study(x, y, seed):
                if not stream.tell():
                    out = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    out.writeheader()
                out.writerow(row)
            stream.flush()
            print(seed, flush=True)


def pooled_views(x, yt, mode="joint"):
    """Fit only on the labeled prefix. Subsequent rows have zero fitting weight."""
    n = len(yt)
    if (mode not in CHOICES or yt.ndim != 2 or not yt.size
            or not 1 < n <= len(x) or not np.isin(yt, (0, 1)).all()):
        raise ValueError("Check the pooling mode and binary labels for the training prefix")
    stream = kernels(x, n)
    old, extra = next(stream)
    first = .75*old + .25*extra
    if mode == "joint":
        log, edge = color_edge(x, n)
        first = .25*first + .5*log + .25*edge
        del log, edge
    left = deleted(first, yt)
    del first, old, extra
    if mode == "joint":
        old, extra = next(stream)
        second = .75*old + .25*extra
    else:
        stream.close()
        second = saturated_texture(x, n)
    return [left, deleted(second, yt)]


def select_residual(method, views, beta, yt, yv, seed, gain):
    """Use the same model grid and validation scores as scene_residual.select."""
    n = len(yt)
    train = [v[:n] for v in views]
    val = [v[n:n+len(yv)] for v in views]
    mu = yt.mean(0)
    sd = yt.std(0).clip(min=.1)
    target = (yt-mu)/sd - offset(train, beta)
    cache = {}
    best = None
    start = process_time()
    for size, alpha, reg in GRIDS[method]:
        tic = process_time()
        model, iterations = fit(method, train, target, size, alpha, reg, seed, cache=cache)
        elapsed = process_time() - tic

        def predict(z, model=model):
            return mu + gain * sd * (model(z) + offset(z, beta))

        acc, auc, _ = scores(yv, predict(val))
        if best is None or acc+auc > best[0]:
            row = dict(scale=size, alpha=alpha, reg=reg, val_acc=acc, val_auc=auc,
                       iterations=iterations, fit_cpu_seconds=elapsed)
            best = acc+auc, predict, row
    _, predict, row = best
    row["search_cpu_seconds"] = process_time()-start
    return predict, row


def evaluate(x, y, seed, *, replay=False):
    """Refit all versions in rotating order or replay Joint on earlier draws."""
    from experiments.scene.scene_calibration import GAINS, threshold_envelope

    train, val, test = split(len(y), seed, 2000)
    yt, yv = y[train], y[val]
    inputs = x[np.r_[train, val, test]]
    mu = yt.mean(0)
    sd = yt.std(0).clip(min=.1)
    end = len(yt)+len(yv)
    order = ("joint",) if replay else ("contrast", "joint", "accuracy")
    i = seed % len(order)
    order = order[i:] + order[:i]
    for mode in order:
        tic = process_time()
        if mode == "contrast":
            z = contrast_views(inputs, yt)
            beta = np.full((2, yt.shape[1]), .25)
        else:
            z = pooled_views(inputs, yt, mode)
            beta = slopes(z, yt)
        prep = process_time()-tic
        zv = [v[len(yt):end] for v in z]
        zq = [v[end:] for v in z]
        for method in GRIDS:
            if mode == "contrast":
                gain = GAINS[method]
                pred, row = select(method, z, yt, yv, seed, 1.)
            else:
                gain = CHOICES[mode][-1]
                pred, row = select_residual(method, z, beta, yt, yv, seed, gain)
            envelope = threshold_envelope(yv, pred(zv)).mean()
            p = pred(zq)
            q = p if method == "ridge" else additive(pred, zq)
            prior = mu+gain*sd*offset(zq, beta)
            acc, auc, labels = scores(y[test], p)
            acc0, auc0, _ = scores(y[test], q)
            acc1, auc1, _ = scores(y[test], prior)
            yield dict(seed=seed, pipeline=mode, method=method, gain=gain, **row,
                       shared_prep_cpu_seconds=prep, val_threshold_envelope=envelope,
                       acc=acc, auc=auc, auc_labels=labels, additive_acc=acc0,
                       additive_auc=auc0, offset_acc=acc1, offset_auc=auc1,
                       interaction_rms=np.sqrt(np.mean((p-q)**2)),
                       residual_rms=np.sqrt(np.mean((p-prior)**2)))


def summarize(path):
    """Aggregate complete matched draws, counting shared preparation only once."""
    with path.open() as f:
        raw = list(csv.DictReader(f))
    data = {(row["pipeline"], row["method"], int(row["seed"])): row for row in raw}
    modes = ("contrast", *CHOICES)
    expected = {(m, a, s) for m in modes for a in GRIDS for s in FRESH}
    if len(data) != len(raw) or set(data) != expected:
        raise ValueError("Missing or duplicate paired rows")

    def column(mode, method, key):
        return np.array([float(data[mode, method, seed][key]) for seed in FRESH])

    for method in GRIDS:
        def metrics(mode, prefix=""):
            return np.column_stack([column(mode, method, prefix+k) for k in ("acc", "auc")])

        baseline = metrics("contrast")
        for mode in modes:
            values = metrics(mode)
            print(method, mode, "mean ACC/AUC", values.mean(0), "sample SD",
                  values.std(0, ddof=1), "wins compared to contrast", (values > baseline).sum(0))
            print("  offset alone", metrics(mode, "offset_").mean(0),
                  "full minus additive", (values - metrics(mode, "additive_")).mean(0),
                  "validation threshold envelope", column(mode, method, "val_threshold_envelope").mean())
    for mode in modes:
        prep = column(mode, "MSTF", "shared_prep_cpu_seconds")
        total = prep + sum(column(mode, method, "search_cpu_seconds") for method in GRIDS)
        if mode == "contrast":
            base = total
        print(mode, "median prep and total CPU seconds", np.median(prep), np.median(total),
              "faster than contrast", (total < base).sum())


def historical_summary(folder):
    """Join each Joint prediction with exactly one corresponding Contrast run."""
    def index(name, mode, seeds):
        with (folder / name).open() as file:
            rows = [row for row in csv.DictReader(file) if row["pipeline"] == mode]
        lookup = {(int(row["seed"]), row["method"]): row for row in rows}
        expected = {(s, m) for s in seeds for m in GRIDS}
        if set(lookup) != expected or len(lookup) != len(rows):
            raise ValueError(f"Invalid {mode} coverage in {name}")
        return lookup

    historical = HISTORICAL + PREVIOUS
    old = index("scene_contrast.csv", "contrast", historical)
    new = index("scene_pool_historical.csv", "joint", historical)
    old.update(index("scene_pool.csv", "contrast", FRESH))
    new.update(index("scene_pool.csv", "joint", FRESH))
    for seeds in (historical, historical + FRESH):
        for method in GRIDS:
            a, b = [np.array([[float(rows[s, method][k]) for k in ("acc", "auc")]
                              for s in seeds]) for rows in (old, new)]
            print(len(seeds), method, "Contrast ACC/AUC", a.mean(0),
                  "Joint", b.mean(0), "wins", (b > a).sum(0))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--summary", action="store_true")
    mode.add_argument("--historical", action="store_true")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if args.summary:
        summarize((RESULTS / "scene_pool.csv"))
        historical_summary(RESULTS)
        raise SystemExit
    if args.data is None or args.o is None:
        p.error("Supply a data folder and -o output.csv")
    if args.development:
        write(args.data, args.o, DEVELOPMENT, development)
    elif args.historical:
        from functools import partial
        write(args.data, args.o, HISTORICAL + PREVIOUS, partial(evaluate, replay=True))
    else:
        write(args.data, args.o, FRESH, evaluate)
