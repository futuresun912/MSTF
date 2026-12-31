"""Scene views using complementary texture contrasts and color profiles."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from mstf.aligned import deleted_kernel_scores
from experiments.refine import GRIDS, fit, scores, split
from experiments.scene.scene_calibration import threshold_envelope
from experiments.scene.scene_contrast import calibrate, gaussian_mean, standardize
from experiments.scene.scene_fusion import _blocks
from experiments.scene.scene_pool import bounded, offset, pooled_views, select_residual, slopes, write

DEVELOPMENT = tuple(range(5140, 5148))
FRESH = tuple(range(520, 530))
# Validation winner in the order (compact, sharp_left, sharp_right, gain).
CHOICE = (0, 1, 1, 1.2)


def _flatten(z):
    return z.reshape(len(z), -1)


def _normalize(z):
    """Scale by one within-image standard deviation, preserving zero blocks."""
    z = _flatten(z)
    return z / z.std(axis=1, keepdims=True).clip(min=.001)


def histogram_blocks(blocks):
    """Return the raw color, edge and contrast fields without training statistics."""
    ch, co, edges = blocks
    orient = edges[:, :72].reshape(-1, 2, 36).mean(1)
    rings = co.reshape(-1, 4, 36)
    contrast = _normalize(rings - rings.mean(1, keepdims=True))
    return np.hstack((ch, co)), edges, orient, contrast


def histogram_kernel(blocks, n):
    """Pool shifted log color descriptors, folded orientations and distance contrasts."""
    color, edges, orient, contrast = histogram_blocks(blocks)
    logs = np.log1p(50*np.maximum(color - color[:n].min(0), 0))
    edge_logs = np.log1p(50*np.maximum(edges - edges[:n].min(0), 0))
    k = .5*gaussian_mean(np.hstack((logs, edge_logs)), n)
    k += .25*gaussian_mean(bounded(orient, n), n)
    k += .125*gaussian_mean(logs, n)
    k += .125*gaussian_mean(bounded(contrast, n), n)
    return k


def texture_components(wt):
    """Contrasts across each axis and residual after removing both means."""
    texture = wt.reshape(-1, 16, 8)
    a = texture - texture.mean(axis=2, keepdims=True)
    b = texture - texture.mean(axis=1, keepdims=True)
    return a, b, a - a.mean(axis=1, keepdims=True)


def texture_kernel(wt, n, compact):
    """Average kernels before or after combining the two feature scales."""
    def kernel(z):
        return gaussian_mean(bounded(_flatten(z), n), n)

    k = np.zeros((len(wt), n), np.float32)
    for z in texture_components(wt):
        if compact:
            k += kernel(np.hstack((_flatten(z), _normalize(z))))
        else:
            k += .5*kernel(z) + .5*kernel(_normalize(z))
    return k/3.


def profile_groups(cm):
    """Color profiles preserving variation along the second grid axis."""
    grid = cm.reshape(-1, 5, 5, 9)
    mean = grid.mean(1)
    anchors = (mean[:, :, [0, 1, 3, 4, 6, 7]], mean[:, [0, 1, 4]])
    shape = (mean, grid.std(1))
    gradients = (grid[:, :, 0] - grid[:, :, -1], np.diff(mean, axis=1),
                 np.diff(grid, axis=1).std(1))
    reflection = (grid + grid[:, ::-1],)
    return anchors, shape, gradients, reflection


def profile_kernel(cm, n, compact):
    """Average kernels across the color profile blocks."""
    k = np.zeros((len(cm), n), np.float32)
    for group in profile_groups(cm):
        if compact:
            z = np.hstack([_flatten(g) for g in group])
            k += len(group)*gaussian_mean(bounded(z, n), n)
        else:
            for g in group:
                k += gaussian_mean(bounded(_flatten(g), n), n)
    return k/8.


def geometry_kernels(x, n, compact):
    """Yield all-by-train matrices in the fixed order of the views."""
    if not 1 < n <= len(x):
        raise ValueError("Need at least two training rows")
    first, (wt, cm, *_) = _blocks(np.asarray(x, dtype=np.float32))
    yield histogram_kernel(first, n)
    yield .5*(texture_kernel(wt, n, compact) + profile_kernel(cm, n, compact))


def _view(kernel, yt, sharp):
    """Compute one deleted-score map and calibrate on its training prefix."""
    n = len(yt)
    power, penalty = (2, .85) if sharp else (1, 1.)
    k = np.square(kernel) if power == 2 else kernel
    z = standardize(deleted_kernel_scores(k, np.arange(n), yt, penalty), n)
    return standardize(.5*(z + calibrate(z, yt)), n)


def development(x, y, seed):
    """Compare geometry and width choices using only training and validation."""
    tr, va, _ = split(len(y), seed, 2000)
    yt, yv = y[tr], y[va]
    n = len(yt)
    mu = yt.mean(0)
    sd = yt.std(0).clip(min=.1)
    first, (wt, cm, *_) = _blocks(x[np.r_[tr, va]].astype(np.float32))
    left = histogram_kernel(first, n)
    left_map = [_view(left, yt, sharp) for sharp in (0, 1)]
    for compact in (0, 1):
        right = .5*(texture_kernel(wt, n, compact) + profile_kernel(cm, n, compact))
        for sharp in (0, 1):
            b = _view(right, yt, sharp)
            for sharp_left, a in enumerate(left_map):
                z = [a, b]
                base = offset(z, slopes(z, yt))
                target = (yt-mu)/sd - base[:n]
                model, _ = fit("ridge", [v[:n] for v in z], target, .04, None, .001, seed)
                pred = base[n:] + model([v[n:] for v in z])
                for gain in (1., 1.05, 1.1, 1.2):
                    acc, auc, _ = scores(yv, mu + gain*sd*pred)
                    yield dict(seed=seed, compact=compact, sharp_left=sharp_left,
                               sharp_right=sharp, gain=gain, val_acc=acc, val_auc=auc)


def screen(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    groups = {}
    for row in rows:
        key = (int(row["compact"]), int(row["sharp_left"]),
               int(row["sharp_right"]), float(row["gain"]))
        groups.setdefault(key, {})[int(row["seed"])] = [float(row["val_acc"]),
                                                        float(row["val_auc"])]
    if (len(rows) != 32*len(DEVELOPMENT) or len(groups) != 32
            or any(set(d) != set(DEVELOPMENT) for d in groups.values())):
        raise ValueError("Incomplete development grid")
    means = {k: np.mean(list(g.values()), axis=0) for k, g in groups.items()}
    best = max(means, key=lambda k: 4*means[k][0]+means[k][1])
    return best, means


def geometry_views(x, yt):
    """Fit the fixed Scene representation on training rows and score the suffix."""
    if (yt.ndim != 2 or not yt.size or not np.isin(yt, (0, 1)).all()
            or not 1 < len(yt) <= len(x)):
        raise ValueError("Expected binary labels aligned with the training prefix")
    compact, left, right, _ = CHOICE
    return [_view(k, yt, sharp) for k, sharp in
            zip(geometry_kernels(x, len(yt), compact), (left, right), strict=True)]


def compare(x, y, seed):
    """Run the old and new pipelines on the same training, validation and test IDs."""
    tr, va, te = split(len(y), seed, 2000)
    yt, yv = y[tr], y[va]
    end = len(yt) + len(yv)
    raw = x[np.r_[tr, va, te]]
    modes = ("joint", "geometry") if seed % 2 == 0 else ("geometry", "joint")
    for mode in modes:
        gain = CHOICE[-1] if mode == "geometry" else 1.05
        tic = process_time()
        z = geometry_views(raw, yt) if mode == "geometry" else pooled_views(raw, yt)
        beta = slopes(z, yt)
        prep = process_time() - tic
        for method in GRIDS:
            pred, row = select_residual(method, z, beta, yt, yv, seed, gain)
            validation = pred([v[len(yt):end] for v in z])
            envelope = threshold_envelope(yv, validation).mean()
            q = pred([v[end:] for v in z])
            acc, auc, count = scores(y[te], q)
            tp = np.count_nonzero((q >= .5) & (y[te] == 1))
            fp = np.count_nonzero((q >= .5) & (y[te] == 0))
            fn = int(y[te].sum()) - tp
            yield dict(seed=seed, pipeline=mode, method=method, gain=gain, **row,
                       shared_prep_cpu_seconds=prep, val_threshold_envelope=envelope,
                       acc=acc, auc=auc, auc_labels=count, tp=tp, fp=fp, fn=fn)


def summarize(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    paired = {(int(r["seed"]), r["pipeline"], r["method"]): r for r in rows}
    expected = {(s, m, a) for s in FRESH for m in ("joint", "geometry") for a in GRIDS}
    if len(paired) != len(rows) or set(paired) != expected:
        raise ValueError("Incomplete paired evaluation")

    def values(method, mode, fields):
        return np.array([[float(paired[s, mode, method][k]) for k in fields.split()]
                         for s in FRESH])

    for method in GRIDS:
        both = []
        for mode in ("joint", "geometry"):
            metrics = values(method, mode, "acc auc val_acc val_threshold_envelope")
            counts = values(method, mode, "tp fp fn")
            print(method, mode, "ACC AUC val ACC envelope", metrics.mean(0),
                  "SD", metrics.std(0, ddof=1), "TP FP FN", counts.sum(0))
            both.append(metrics)
        diff = both[1] - both[0]
        print("Average change", diff.mean(0), "wins", (diff > 0).sum(0),
              "ties", (diff == 0).sum(0))
    times = []
    for mode in ("joint", "geometry"):
        prep = values("MSTF", mode, "shared_prep_cpu_seconds")
        total = prep + sum(values(a, mode, "search_cpu_seconds") for a in GRIDS)
        times.append(np.hstack((prep, total)))
        print(mode, "median shared preparation and total CPU seconds", np.median(times[-1], 0))
    print("Faster than joint", (times[1] < times[0]).sum(0))
    print("Median fraction saved per pair", np.median(1.-times[1]/times[0], axis=0))
    print("Total over all draws", times[0].sum(0), times[1].sum(0))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("-o", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--development", action="store_true")
    group.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        print("Development choice", screen((RESULTS / "scene_geometry_dev.csv"))[0])
        summarize((RESULTS / "scene_geometry.csv"))
    elif args.data is None or args.o is None:
        parser.error("Supply a data folder and -o output.csv")
    elif args.development:
        write(args.data, args.o, DEVELOPMENT, development)
        print("Development choice", screen(args.o)[0])
    else:
        write(args.data, args.o, FRESH, compare)
        summarize(args.o)
