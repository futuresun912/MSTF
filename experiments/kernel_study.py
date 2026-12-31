"""Matched interaction controls and prediction on new Yeast and Emotions rows."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat
from scipy.linalg import cho_factor, cho_solve

from experiments import RESULTS
from experiments.evaluate import scores, split
from experiments.refine import additive
from experiments.yeast_wide import ridge_start
from mstf import fit_mstf
from mstf.kernel import KernelMap, KernelPredictor
from mstf.restricted import RestrictedViews
from mstf.screened import fit_screened_vmstf

SEEDS = range(19100, 19120)
# Expected rows, raw view widths, labels, retained components and kernel multiplier.
DATA = {"yeast": (2417, (79, 24), 14, (256, 128), 3.),
        "emotions": (593, (64, 8), 6, (128, 64), 1.5)}
METHODS = ("MSTF", "MSTF_additive", "MSTF_previous", "vMSTF", "vMSTF_additive",
           "ridge", "ridge_product")


def prepare(name, x, n):
    """Fit normalization and PCA only on the first n rows."""
    _, widths, _, ranks, bandwidth = DATA[name]
    if name == "emotions":
        x = (x-x[:n].mean(0))/x[:n].std(0).clip(min=1.e-6)
        x = x.clip(-3, 3)
    views = np.split(x, [widths[0]], axis=1)
    fitted = [KernelMap.fit_transform(a[:n], r, bandwidth) for a, r in zip(views, ranks)]
    maps, train = zip(*fitted)
    return views, maps, train


def _ridge_path(train, query, y, interactions):
    # Dual ridge on both main effects and optionally all pairwise products.
    # The train-only intercept is unpenalized.
    gram, test = [], []
    for a, b in zip(train, query):
        gram.append(a @ a.T)
        test.append(b @ a.T)
    k, q = sum(gram), sum(test)
    if interactions:
        k += 2*gram[0]*gram[1]
        q += 2*test[0]*test[1]
    center = k.mean(0)
    k -= center
    q -= center
    k -= k.mean(1, keepdims=True)
    q -= q.mean(1, keepdims=True)
    for reg in (.5, 2., 5.):
        g = k.copy()
        g.flat[::len(g)+1] += reg
        yield reg, q @ cho_solve(cho_factor(g, overwrite_a=True), y)


def _candidates(name, method, train, target):
    restricted = method.endswith("_additive")
    if method.startswith("vMSTF"):
        grid = (.00075, .001, .0015) if name == "yeast" else (.001, .002, .004)
        for reg in grid:
            fit = fit_screened_vmstf(train, target, (reg/2,)*2, additive=restricted,
                                     max_iter=2000, max_rounds=12)
            if not fit.converged:
                raise ArithmeticError(f"{method} penalty {reg} has gap {fit.dual_gap}")
            yield reg, fit
        return

    init = ridge_start(train, target)
    previous = method == "MSTF_previous"
    gain = 1. if previous else .5
    for f in init:
        f[1:] *= gain
    opts = dict(init=init, max_iter=12 if previous else 8, tol=1.e-5)
    if restricted:
        terms = [(0, 0)] + [(j+1, 0) for j in range(train[0].shape[1])]
        terms.extend((0, j+1) for j in range(train[1].shape[1]))
        path = RestrictedViews(train, target, terms)
    for reg in (.0005, .002):
        penalties = (reg, reg, reg*gain**2)
        if restricted:
            fit = path.mstf(penalties, **opts)
        else:
            ranks = tuple(f.shape[1] for f in init)
            fit = fit_mstf([(train, target)], penalties, ranks=ranks, solver="lbfgs", **opts)
        yield reg, fit


def _time_query(raw, maps, model, mean, seed):
    packed = KernelPredictor(maps, model, mean)

    def ordinary():
        return model.predict([m.transform(a) for m, a in zip(maps, raw)]) + mean

    def folded():
        return packed.predict(raw, batch_size=len(raw[0]))

    ref, actual = ordinary(), folded()
    np.testing.assert_allclose(actual, ref, atol=1.e-10, rtol=0.)
    times = np.zeros((2, 5))
    for i in range(times.shape[1]):
        for j in ((0, 1) if (i+seed) % 2 else (1, 0)):
            start = process_time()
            (ordinary, folded)[j]()
            times[j, i] = process_time()-start
    old, new = np.median(times, axis=1)
    return actual, dict(query_s=old, folded_s=new, max_gap=np.max(np.abs(ref-actual)),
                        changed=np.count_nonzero((ref >= .5) != (actual >= .5)))


def predictions(name, x, yt, yv, seed):
    """Rows in training, validation and query order. No query labels accepted."""
    n, m = len(yt), len(yv)
    mean = yt.mean(0)
    target = yt-mean
    start = process_time()
    raw, maps, train = prepare(name, x, n)
    query = [p.transform(a[n:]) for p, a in zip(maps, raw)]
    prep = process_time()-start
    valid, test = ([a[sl] for a in query] for sl in (slice(m), slice(m, None)))
    raw_test = [a[n+m:] for a in raw]
    for method in (METHODS if seed % 2 else METHODS[::-1]):
        start = process_time()
        best = None
        ridge = method.startswith("ridge")
        if ridge:
            grid = _ridge_path(train, query, target, method == "ridge_product")
        else:
            grid = _candidates(name, method, train, target)
        for reg, candidate in grid:
            val = candidate[:m] if ridge else candidate.predict(valid)
            acc, auc, _ = scores(yv, val + mean)
            merit = .5*(acc + auc)
            if best is None or merit > best[0]:
                best = merit, reg, candidate
        merit, reg, model = best
        info = dict(dataset=name, seed=seed, method=method, reg=reg, validation=merit,
                    prep_s=prep, search_s=process_time()-start)
        deleted = None
        if ridge:
            pred = model[m:] + mean
        else:
            if method.startswith("vMSTF"):
                info.update(gap=model.dual_gap, products=int(np.all(model.terms > 0, axis=1).sum()))
            if method in ("MSTF", "vMSTF"):
                pred, details = _time_query(raw_test, maps, model, mean, seed)
                info.update(details)
                deleted = additive(model.predict, test) + mean
            else:
                pred = model.predict(test) + mean
        yield info, pred, deleted


def study(directory):
    for name, (n, widths, tasks, _, _) in DATA.items():
        data = loadmat(directory / (name+".mat"))
        x, y = data["data"].astype(float), data["target"].T.astype(float)
        if (x.shape != (n, sum(widths)) or y.shape != (n, tasks)
                or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
            raise ValueError(f"Expected the complete {name} data")
        for seed in SEEDS:
            tr, va, te = split(n, seed)
            fits = list(predictions(name, x[np.r_[tr, va, te]], y[tr], y[va], seed))
            for info, pred, deleted in fits:
                acc, auc, count = scores(y[te], pred)
                if deleted is not None:
                    a, b, _ = scores(y[te], deleted)
                    info.update(deleted_acc=a, deleted_auc=b)
                yield dict(info, acc=acc, auc=auc, labels=count)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    index = {(r["dataset"], int(r["seed"]), r["method"]): r for r in rows}
    if len(index) != len(rows) or set(index) != {
            (d, s, m) for d in DATA for s in SEEDS for m in METHODS}:
        raise ValueError("Missing or duplicate measurements")
    for name in DATA:
        for seeds in (SEEDS[:10], SEEDS[10:], SEEDS):
            print(name, seeds)
            _summarize({m: [index[name, s, m] for s in seeds] for m in METHODS})


def _summarize(groups):
    earlier, current = (np.array([float(r["search_s"]) for r in groups[k]])
                        for k in ("MSTF_previous", "MSTF"))
    print("MSTF search ratio", np.median(earlier/current), "wins", sum(earlier > current))
    values = {m: np.array([[r["acc"], r["auc"]] for r in g], float) for m, g in groups.items()}
    for m, v in values.items():
        print(m, v.mean(0).round(6), "sd", v.std(0, ddof=1).round(6))
    for m in ("MSTF", "vMSTF"):
        g = groups[m]
        deleted = np.array([[r["deleted_acc"], r["deleted_auc"]] for r in g], float)
        controls = [m+"_additive", "ridge", "ridge_product"]
        if m == "MSTF":
            controls.append("MSTF_previous")
        for c in controls+["deleted"]:
            diff = values[m] - (deleted if c == "deleted" else values[c])
            print(m, "vs", c, diff.mean(0).round(6), "wins", (diff > 0).sum(0))
        a, b = np.array([[r["query_s"], r["folded_s"]] for r in g], float).T
        print("Query ms", np.median(a)*1000, np.median(b)*1000, "ratio", np.median(a/b),
              "wins", sum(a > b), "max gap", max(float(r["max_gap"]) for r in g),
              "changed", sum(int(r["changed"]) for r in g))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", nargs="?", type=Path)
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if bool(args.o) != bool(args.directory):
        p.error("Provide the data directory and a fresh output path together")
    if args.o:
        fields = ("dataset seed method reg validation prep_s search_s query_s folded_s max_gap "
                  "changed gap products acc auc labels deleted_acc deleted_auc").split()
        with args.o.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in study(args.directory):
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "kernel_study.csv")
