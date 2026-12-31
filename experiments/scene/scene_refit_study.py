"""Compare validation-only selection and post-selection refit on disjoint blocks."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from mstf.aligned import deleted_kernel_scores
from experiments.evaluate import scores
from experiments.refine import GRIDS
from experiments.scene.scene_geometry_predict import _fields, _pairs
from experiments.scene.scene_refit import SceneRefit, _CenteredGaussian, _freeze, _Head, _Map


def blocks():
    order = np.random.default_rng(6901).permutation(16404)
    for ids in order[:16000].reshape(8, 2000):
        yield np.split(ids, (1200, 1600))


def separate(x, y, xv, yv):
    """Two independent builds. Use identical frozen descriptor statistics."""
    n = len(y)
    base = [_CenteredGaussian(raw, log) for raw, log in _fields(x)]

    def build(fields, labels):
        maps = []
        for k in _pairs(f.gram() for f in fields):
            z = deleted_kernel_scores(k*k, np.arange(len(labels)), labels, .85, return_fit=True)
            maps.append(_Head(z, labels))
        return _Map(fields, maps)

    a = build(base, y)
    train = a.training_views
    val = a.transform(xv)
    first = np.hstack([np.vstack((u, v)) for u, v in zip(train, val, strict=True)])
    fields = _freeze(np.vstack((x, xv)), n)
    both = np.vstack((y, yv))
    return first, np.hstack(build(fields, both).training_views)


def study(x, y, index, ids):
    train, val, test = ids
    args = x[train], y[train], x[val], y[val]
    for nested in ((False, True) if index % 2 == 0 else (True, False)):
        start = process_time()
        if nested:
            pair = SceneRefit(*args)
            fast = process_time() - start
        else:
            a, b = separate(*args)
            slow = process_time() - start
    changes = [np.max(np.abs(a - np.hstack(pair.selection_views))),
               np.max(np.abs(b - np.hstack(pair.full.training_views)))]
    if not np.isfinite(changes).all() or max(changes) > 1.e-4:
        raise ArithmeticError(f"Features disagree with separate solves by {changes}")
    fits, times = {}, {}
    for method in GRIDS:
        t0 = process_time()
        fits[method] = pair.fit_pair(method, seed=6901 + index)
        times[method] = process_time() - t0
    for shared in ((True, False) if index % 2 == 0 else (False, True)):
        t0 = process_time()
        if shared:
            query = pair.predict_pairs(fits, x[test], batch_size=400)
            shared_s = process_time() - t0
        else:
            direct = {m: [a.predict(x[test], batch_size=400) for a in models]
                      for m, models in fits.items()}
            direct_s = process_time() - t0
    for method in GRIDS:
        for model, p, q in zip(fits[method], query[method], direct[method], strict=True):
            np.testing.assert_allclose(p, q, atol=2.e-5)
            acc, auc, count = scores(y[test], p)
            tp = np.sum((p >= .5) & (y[test] == 1))
            fp = np.sum((p >= .5) & (y[test] == 0))
            rec = model.selection
            yield dict(block=index, method=method, fitted=rec['fitted_rows'],
                       scale=rec['scale'], alpha=rec['alpha'], reg=rec['reg'],
                       val_acc=rec['val_acc'], val_auc=rec['val_auc'],
                       acc=acc, auc=auc, auc_labels=count, tp=tp, fp=fp,
                       fn=int(y[test].sum())-tp, positives=int(y[test].sum()),
                       separate_map_s=slow, nested_map_s=fast, pair_fit_s=times[method],
                       separate_score_s=direct_s, shared_score_s=shared_s,
                       score_diff=np.max(np.abs(p-q)), prefix_diff=changes[0], full_diff=changes[1])


def summary(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    by_key = {(int(r['block']), r['method'], int(r['fitted'])): r for r in rows}
    expected = {(i, m, n) for i in range(8) for m in GRIDS for n in (1200, 1600)}
    if len(rows) != len(expected) or set(by_key) != expected:
        raise ValueError("Incomplete or duplicated pairs")
    for i in range(8):
        reference = by_key[i, "MSTF", 1200]
        for m in GRIDS:
            prefix = by_key[i, m, 1200]
            full = by_key[i, m, 1600]
            for key in ("scale", "alpha", "reg", "val_acc", "val_auc", "pair_fit_s"):
                if prefix[key] != full[key]:
                    raise ValueError("Mismatched selection or fit time")
            for r in (prefix, full):
                for key in ("positives", "separate_map_s", "nested_map_s",
                            "separate_score_s", "shared_score_s"):
                    if r[key] != reference[key]:
                        raise ValueError("Inconsistent test population or shared time")
                if (int(r["tp"]) + int(r["fn"]) != int(r["positives"])
                        or int(r["auc_labels"]) != 15 or int(r["fp"]) < 0
                        or not all(0 <= float(r[k]) <= 1 for k in
                                   ("acc", "auc", "val_acc", "val_auc"))):
                    raise ValueError("Invalid metrics or counts")
    for m in GRIDS:
        metrics = []
        for size in (1200, 1600):
            x = np.array([[float(by_key[i, m, size][k]) for k in
                           ('acc', 'auc', 'tp', 'fp', 'fn')] for i in range(8)])
            if not np.all(np.isfinite(x)) or not np.allclose(1-x[:, 0], x[:, 3:].sum(1)/6000):
                raise ValueError("Invalid accuracy or counts")
            print(m, size, "ACC/AUC", x[:, :2].mean(0), "SD", x[:, :2].std(0, ddof=1),
                  "TP FP FN", x[:, 2:].sum(0))
            metrics.append(x[:, :2])
        print("Wins", (metrics[1] > metrics[0]).sum(0))
    times = np.array([[float(by_key[i, 'MSTF', 1200][key]) for key in
                       ('separate_map_s', 'nested_map_s')] for i in range(8)])
    print("Preparation median seconds", np.median(times, 0), "total", times.sum(0))
    inference = np.array([[float(by_key[i, 'MSTF', 1200][k]) for k in
                           ('separate_score_s', 'shared_score_s')] for i in range(8)])
    print("Inference median seconds", np.median(inference, 0), "total", inference.sum(0))
    print("Max score difference", max(float(r["score_diff"]) for r in rows))
    print("Max feature difference", max(float(r[k]) for r in rows
                                        for k in ('prefix_diff', 'full_diff')))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if args.data is None:
        summary((RESULTS / "scene_refit.csv"))
    else:
        if not args.o:
            parser.error("Supply -o with a new output path")
        d = loadmat(args.data / "nus-scene.mat")
        x, y = d["data"], d["target"].T.astype(float)
        if x.shape != (16404, 634) or y.shape != (16404, 15):
            raise ValueError("Expected reconstructed NUS-Scene data")
        with args.o.open("x", newline="") as stream:
            for i, ids in enumerate(blocks()):
                for row in study(x, y, i, ids):
                    if not stream.tell():
                        writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(row)
                    stream.flush()
                print(i, flush=True)
        summary(args.o)
