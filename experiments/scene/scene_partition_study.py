"""NUS-Scene joint and singleton models with one shared preprocessor."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import scores
from experiments.refine import GRIDS, fit
from experiments.scene.scene_geometry import CHOICE
from experiments.scene.scene_pool import offset, slopes
from experiments.scene.scene_refit import SceneRefit
from experiments.scene.scene_refit_study import blocks


def dataset(folder):
    d = loadmat(folder / "nus-scene.mat")
    x, y = d["data"], d["target"].T.astype(float)
    if (x.shape != (16404, 634) or y.shape != (16404, 15)
            or not np.isin(y, [0, 1]).all() or not np.isfinite(x).all()):
        raise ValueError("Expected reconstructed NUS-Scene data")
    return x, y


def pooled(x, y, i, ids):
    train, val, test = ids
    n = y.shape[1]
    single = [(j,) for j in range(n)]
    tic = process_time()
    panel = SceneRefit(x[train], y[train], x[val], y[val])
    prep = process_time() - tic
    times, fits = {}, {}
    for method in GRIDS:
        for mode in (("joint", "single") if i % 2 == 0 else ("single", "joint")):
            tic = process_time()
            if mode == "single":
                pair = panel.fit_partition(single, method, seed=6901+i)
            else:
                pair = panel.fit_pair(method, seed=6901+i)
            times[method, mode] = process_time()-tic
            fits[method, mode] = pair
    tic = process_time()
    query = panel.predict_pairs(fits, x[test], batch_size=400)
    score_time = process_time()-tic
    rows = []
    for (method, mode), pair in query.items():
        for fitted, p in zip((1200, 1600), pair, strict=True):
            acc, auc, count = scores(y[test], p)
            rows.append(dict(block=i, method=method, mode=mode, fitted=fitted,
                             acc=acc, auc=auc, labels=count, prep_s=prep,
                             fit_s=times[method, mode], score_s=score_time))
    return rows


def _timed(x, y, ids, groups, shared, seed):
    tr, va, te = ids
    prep = fitting = score = 0.
    preds = {m: np.empty((2, len(te), y.shape[1])) for m in GRIDS}
    params = {}
    # Separate builds receive only their own label columns. Match the
    # validation grid, group order and seed in the shared path.
    for j, cols in enumerate([list(range(y.shape[1]))] if shared else groups):
        tic = process_time()
        panel = SceneRefit(x[tr], y[np.ix_(tr, cols)], x[va], y[np.ix_(va, cols)])
        prep += process_time()-tic
        tic = process_time()
        fits = {m: (panel.fit_partition(groups, m, seed=seed) if shared
                    else panel.fit_pair(m, seed=seed)) for m in GRIDS}
        fitting += process_time()-tic
        tic = process_time()
        values = panel.predict_pairs(fits, x[te], batch_size=400)
        score += process_time()-tic
        for m, pair in values.items():
            preds[m][:, :, cols] = np.stack(pair)
            meta = fits[m][0].selection
            for k, row in enumerate(meta["groups"] if shared else [meta]):
                params[m, j+k] = (row["scale"], row["alpha"], row["reg"])
    return np.stack(list(preds.values())), params, (prep, fitting, score)


def benchmark(x, y, i, ids):
    groups = [list(range(j, 15, 3)) for j in range(3)]
    runs = {}
    for shared in ((False, True) if i % 2 == 0 else (True, False)):
        runs[shared] = _timed(x, y, ids, groups, shared, 6901+i)
    p, settings, old = runs[False]
    q, selected, new = runs[True]
    if not np.isfinite(p).all() or not np.isfinite(q).all():
        raise ValueError("Nonfinite model scores")
    return [dict(block=i, separate_prep_s=old[0], shared_prep_s=new[0],
                 separate_fit_s=old[1], shared_fit_s=new[1],
                 separate_score_s=old[2], shared_score_s=new[2],
                 changed_settings=sum(settings[k] != selected[k] for k in settings),
                 max_delta=np.max(np.abs(p-q)),
                 changed_decisions=np.count_nonzero((p >= .5) != (q >= .5)))]


def write(folder, output, mode):
    x, y = dataset(folder)
    with output.open("x", newline="") as f:
        for i, ids in enumerate(blocks()):
            if mode == "timing":
                rows = benchmark(x, y, i, ids)
            elif mode == "heads":
                rows = controlled(x, y, i, ids)
            else:
                rows = pooled(x, y, i, ids)
            if not i:
                w = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
                w.writeheader()
            w.writerows(rows)
            f.flush()
            print("block", i, flush=True)


def independent_heads(views, y, method, seed):
    """Fit distinct one-output heads on ALL label features, at each grid point."""
    beta = slopes(views, y)
    mu, sd = y.mean(0), y.std(0).clip(min=.1)
    target = (y-mu)/sd - offset(views, beta)
    caches = [{} for _ in range(y.shape[1])]

    def train(grid):
        scale, alpha, reg = grid
        models = [fit(method, views, target[:, j:j+1], scale, alpha, reg, seed,
                      cache=cache)[0] for j, cache in enumerate(caches)]

        def predict(z):
            return mu + CHOICE[-1]*sd*(np.hstack([m(z) for m in models])+offset(z, beta))

        return predict
    return train


def controlled(x, y, i, ids):
    """Select a common setting per method by aggregate validation score."""
    tr, va, te = ids
    panel = SceneRefit(x[tr], y[tr], x[va], y[va])
    train = panel.prefix.training_views
    val = [v[len(tr):] for v in panel.selection_views]
    rows, final = [], {}
    for m, grid in GRIDS.items():
        build = independent_heads(train, panel.y, m, 6901+i)
        metrics = [scores(panel.y_val, build(g)(val))[:2] for g in grid]
        del build  # Release independent validation design caches before refitting.
        index = int(np.argmax([a+b for a, b in metrics]))
        g = grid[index]
        refit = independent_heads(panel.full.training_views, panel.labels, m, 6901+i)
        final[m] = refit(g)
        del refit
        rows.append(dict(block=i, method=m, scale=g[0], alpha=g[1], reg=g[2],
                         val_acc=metrics[index][0], val_auc=metrics[index][1]))
    test = panel.full.transform(x[te])
    for row in rows:
        acc, auc, count = scores(y[te], final[row["method"]](test))
        row.update(acc=acc, auc=auc, labels=count)
    return rows


def _read(path, columns, expected):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    lookup = {tuple(row[k] for k in columns): row for row in rows}
    if set(lookup) != set(expected) or len(lookup) != len(rows):
        raise ValueError(f"Incomplete or duplicate rows in {path.name}")
    return lookup


def summary(folder):
    indices = [str(i) for i in range(8)]
    pool = _read(folder / "scene_partition.csv", ("block", "method", "mode", "fitted"),
                 ((i, m, mode, n) for i in indices for m in GRIDS
                  for mode in ("joint", "single") for n in ("1200", "1600")))
    heads = _read(folder / "scene_partition_heads.csv", ("block", "method"),
                  ((i, m) for i in indices for m in GRIDS))
    speed = _read(folder / "scene_partition_speed.csv", ("block",), ((i,) for i in indices))

    def metrics(rows):
        z = np.array([[float(r[k]) for k in ("acc", "auc")] for r in rows])
        if any(r["labels"] != "15" for r in rows) or not ((z >= 0) & (z <= 1)).all():
            raise ValueError("Invalid classification metrics")
        return z

    for m in GRIDS:
        for n in ("1200", "1600"):
            joint = metrics([pool[i, m, "joint", n] for i in indices])
            single = metrics([pool[i, m, "single", n] for i in indices])
            print(m, n, "joint ACC/AUC", joint.mean(0), "single", single.mean(0),
                  "joint wins", (joint > single).sum(0))
            if n == "1600":
                other = metrics([heads[i, m] for i in indices])
                print("  independent heads with all features", other.mean(0),
                      "joint wins", (joint > other).sum(0),
                      "mean paired change", (joint-other).mean(0))
                if m == "ridge":
                    np.testing.assert_allclose(joint, other, atol=1.e-12, rtol=0)
    times = np.array([[[float(speed[i,][f"{name}_{s}_s"])
                        for s in ("prep", "fit", "score")]
                       for name in ("separate", "shared")] for i in indices])
    delta = np.array([float(r["max_delta"]) for r in speed.values()])
    if (not np.isfinite(times).all() or np.any(times <= 0) or not np.isfinite(delta).all()
            or np.any(delta < 0) or np.any(delta > 1.e-5)
            or any(int(r[k]) != 0 for r in speed.values()
                   for k in ("changed_decisions", "changed_settings"))):
        raise ValueError("Review timing or equivalence checks")
    total = times.sum(2)
    print("Maximum score difference", delta.max())
    print("CPU seconds, separate then shared")
    print("Median preparation, fit, prediction", np.median(times, 0))
    print("Median combined", np.median(total, 0), "sum", total.sum(0),
          "ratio of sums", total[:, 0].sum()/total[:, 1].sum(),
          "shared wins", (total[:, 1] < total[:, 0]).sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    p.add_argument("-o", type=Path)
    p.add_argument("--mode", choices=("pooled", "heads", "timing"), default="pooled")
    p.add_argument("--summary-dir", type=Path, default=RESULTS)
    args = p.parse_args()
    if args.data is None:
        summary(args.summary_dir)
    elif args.o is None:
        p.error("Supply a new output file with -o")
    else:
        write(args.data, args.o, args.mode)
