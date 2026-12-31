"""Matched validation screen and evaluation on the existing Scene blocks."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments import RESULTS
from experiments.evaluate import scores
from experiments.refine import GRIDS, fit
from experiments.scene.scene_color_study import load, metrics, partitions, write
from experiments.scene.scene_stack import SceneStack, Stack, residual, train_pair, transform_fields

BASELINE = (None, 100., 1.15)


def screen(i, dev, y, y_val):
    """Use only deleted training scores and validation predictions."""
    n = len(y)
    for reg in (None, .02, .1, .3, 1.):
        stack = Stack.fit([z[:n] for z in dev], y, reg)
        views = stack(dev)
        tr, va = [v[:n] for v in views], [v[n:] for v in views]
        for penalty in (None, 30., 100.):
            mu, sd, anchor, t = residual(tr, y, penalty)
            model, _ = fit("ridge", tr, t, .04, None, .001, 11901+i)
            direction = sd*(model(va)+anchor(va))
            _, auc, labels = scores(y_val, direction)
            for gain in (1., 1.1, 1.15, 1.2):
                acc = float(((mu+gain*direction >= .5) == y_val).mean())
                yield dict(block=i, penalty=reg, logistic=penalty, gain=gain,
                           val_acc=acc, val_auc=auc, labels=labels,
                           merit=(3.*acc+auc)/4.)


def best(rows, *, adaptive):
    totals = {}
    for row in rows:
        key = row["penalty"], row["logistic"], row["gain"]
        if (key[0] is not None) == adaptive:
            totals.setdefault(key, []).append(row["merit"])
    return max(totals, key=lambda k: np.mean(totals[k]))


def evaluate(i, data, recipes, y_test):
    dev, final, y, yv, queries = data
    for name, recipe in recipes.items():
        for method in GRIDS:
            start = process_time()
            pair = train_pair(method, dev, final, y, yv, 11901+i, recipe)
            seconds = process_time()-start
            for query, (stack, head, info) in zip(queries, pair, strict=True):
                p = head(stack(query))
                yield dict(block=i, recipe=name, method=method,
                           fitted=info["fitted_rows"], penalty=recipe[0],
                           logistic=recipe[1], gain=recipe[2],
                           scale=info["scale"], alpha=info["alpha"], reg=info["reg"],
                           val_acc=info["val_acc"], val_auc=info["val_auc"],
                           pair_s=seconds, **metrics(y_test, p))


def prepare(x, y, tr, va, te):
    model = SceneStack(x[tr], y[tr], x[va], y[va])
    kernels = model.path.full.kernels(x[te])
    queries = [transform_fields(m, kernels) for m in (model.path.prefix, model.path.full)]
    return model.dev, model.final, y[tr], y[va], queries


def run(folder, out):
    x, y = load(folder)
    tr, va, te = partitions()
    data = [prepare(x, y, a, b, c) for a, b, c in zip(tr, va, te, strict=True)]
    rows = [r for i, (dev, _, t, v, _) in enumerate(data[:4])
            for r in screen(i, dev, t, v)]
    out.mkdir(parents=True, exist_ok=True)
    write(out/"scene_stack_dev.csv", rows)
    recipes = dict(learned=best(rows, adaptive=True), fixed=best(rows, adaptive=False))
    print(recipes)
    write(out/"scene_stack.csv", (r for i, fields in enumerate(data)
                                  for r in evaluate(i, fields, recipes, y[te[i]])))


def _read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def _records(rows, keys, field):
    index = {}
    for r in rows:
        name = r[field]
        if name not in keys:
            continue
        key = name, r["method"], int(r["fitted"]), int(r["block"])
        correct = float(r["acc"])*6000
        if (key in index or int(r["labels"]) != 15
                or abs(correct+int(r["fp"])+int(r["fn"])-6000) > 1.e-8
                or not 0. <= float(r["auc"]) <= 1.):
            raise ValueError(f"Inconsistent Scene measurement {key}")
        index[key] = r
    expected = {(k, m, n, i) for k in keys for m in GRIDS
                for n in (1200, 1600) for i in range(8)}
    if index.keys() != expected:
        raise ValueError("Unexpected or missing Scene measurements")
    return index


def summary():
    rows = _read((RESULTS / "scene_stack.csv"))
    earlier = _read((RESULTS / "scene_color.csv"))
    data = _records(rows, ("fixed", "learned"), "recipe")
    data.update(_records(earlier, ("logistic",), "mode"))
    rng = np.random.default_rng(12018)
    ix = rng.integers(0, 8, size=(20000, 8))
    for n in (1200, 1600):
        for method in GRIDS:
            for metric in ("acc", "auc"):
                values = {k: np.array([float(data[k, method, n, i][metric])
                                       for i in range(8)])
                          for k in ("logistic", "fixed", "learned")}
                for key in ("logistic", "fixed"):
                    v = values["learned"]
                    delta = v-values[key]
                    lo, hi = np.percentile(delta[ix].mean(1), (2.5, 97.5))
                    yield dict(n=n, method=method, metric=metric,
                               learned=v.mean(), control=key, reference=values[key].mean(),
                               gain=delta.mean(), low=lo, high=hi, wins=int((delta > 0).sum()),
                               gain_last_four=delta[4:].mean())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="?")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--summary", action="store_true")
    args = parser.parse_args()
    if args.summary:
        for record in summary():
            print(" ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in record.items()))
    elif args.data and args.output:
        run(args.data, args.output)
    else:
        parser.error("Supply data and --output, or --summary")
