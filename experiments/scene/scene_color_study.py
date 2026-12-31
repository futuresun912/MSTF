"""Held-out paired comparison of color features and disjoint training budgets."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments.evaluate import scores, split
from experiments.refine import GRIDS
from experiments.scene.scene_color import SceneColor

DEVELOPMENT = range(11800, 11806)
MODES = ("reference", "color", "logistic")


def partitions():
    """Reserve 3,200 images outside every pilot training and validation set."""
    used = np.unique(np.concatenate([np.concatenate(split(16404, j, 2000)[:2])
                                     for j in DEVELOPMENT]))
    rand = np.random.default_rng(11901)
    te = rand.permutation(np.setdiff1d(np.arange(16404), used))[:3200]
    tr = rand.permutation(np.setdiff1d(np.arange(16404), te))[:12800].reshape(8, 1600)
    return tr[:, :1200], tr[:, 1200:], te.reshape(8, 400)


def one(x, y, i):
    trs, vas, tests = partitions()
    tr, va = trs[i], vas[i]
    # Compute predictions for every held-out image before scoring.
    start = process_time()
    path = SceneColor(x[tr], y[tr], x[va], y[va])
    prep = process_time()-start
    fits, timing = {}, {}
    for method in GRIDS:
        for mode in MODES:
            t = process_time()
            if mode == "reference":
                pair = path.reference.fit_pair(method, seed=11901+i)
            else:
                pair = path.fit_pair(method, logistic=(mode == "logistic"), seed=11901+i)
            fits[method, mode] = pair
            timing[method, mode] = process_time()-t
    t = process_time()
    outputs = path.predict_pairs(fits, x[tests.ravel()], batch_size=400)
    scoring = process_time()-t
    rows, preds = [], {}
    for (method, mode), (a, b) in outputs.items():
        preds[method+"_"+mode] = b
        for p, model in zip((a, b), fits[method, mode], strict=True):
            rec = model.selection
            rows.append(dict(block=i, method=method, mode=mode, fitted=rec["fitted_rows"],
                             scale=rec["scale"], alpha=rec["alpha"], reg=rec["reg"],
                             val_acc=rec["val_acc"], val_auc=rec["val_auc"],
                             prep_s=prep, pair_s=timing[method, mode], score_all_s=scoring,
                             **metrics(y[tests[i]], p[400*i:400*(i+1)])))
    return rows, preds


def metrics(y, p):
    acc, auc, valid = scores(y, p)
    fp, fn = (p >= .5) & (y == 0), (p < .5) & (y == 1)
    err = fp | fn
    return dict(acc=acc, auc=auc, labels=valid, fp=int(fp.sum()), fn=int(fn.sum()),
                clouds=int(err[:, 2].sum()), lake=int(err[:, 4].sum()),
                sky=int(err[:, 10].sum()), water=int(err[:, 13].sum()))


def scale_study(y, predictions):
    """Each test block starts with its matched model, then adds cyclic neighbors."""
    _, _, tests = partitions()
    if len(predictions) != len(tests):
        raise ValueError("Expected one prediction dictionary per training block")
    for method in GRIDS:
        for mode in MODES:
            key = method+"_"+mode
            for i, rows in enumerate(tests):
                subset = slice(400*i, 400*(i+1))
                for count in (1, 2, 4, 8):
                    p = np.mean([predictions[(i+j) % 8][key][subset]
                                 for j in range(count)], axis=0)
                    yield dict(block=i, method=method, mode=mode, members=count,
                               fitted=1600*count, **metrics(y[rows], p))


def write(path, rows):
    with path.open("w", newline="") as f:
        for i, row in enumerate(rows):
            if i == 0:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)


def load(folder):
    d = loadmat(folder/"nus-scene.mat")
    x, y = d["data"], d["target"].T.astype(float)
    if (x.shape != (16404, 634) or y.shape != (16404, 15)
            or not np.isin(y, (0., 1.)).all() or not np.isfinite(x).all()):
        raise ValueError("Expected reconstructed Scene data")
    return x, y


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    X, Y = load(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    all_rows, outputs = [], []
    for j in range(8):
        rs, ps = one(X, Y, j)
        all_rows.extend(rs)
        outputs.append(ps)
        print("Finished", j, flush=True)
    write(args.output/"scene_color.csv", all_rows)
    write(args.output/"scene_budgets.csv", scale_study(Y, outputs))
