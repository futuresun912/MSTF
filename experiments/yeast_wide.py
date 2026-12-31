"""Test wider unsupervised kernel PCA with the original two-view objectives."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import project_kernel, scores, select_model, split
from experiments.refine import additive, radial
from experiments.yeast import local_views
from mstf.model import fit_mstf
from mstf.screened import fit_screened_vmstf

SEEDS = range(18100, 18110)
WIDTHS = (256, 128)
GRIDS = {"MSTF": (.0005, .002), "vMSTF": (.0005, .00075, .001), "ridge": (.5, 2., 5.)}
CONTROLS = ("MSTF_default", "vMSTF_additive", "ridge")
METHODS = ("MSTF", "vMSTF")


def wide_views(x, train):
    """Retain 256 and 128 unsupervised components, with no target input."""
    views = []
    for view, width in zip(np.split(x, [79], axis=1), WIDTHS):
        k = radial(view, train, "raw", 3.)
        k += radial(view, train, "unit", 3.)
        k *= .5
        views.append(project_kernel(k, train, width))
        del k
    return views


def ridge_start(train, y):
    """Ridge directions for orthogonal training scores, plus the constant."""
    factors = []
    for view in train:
        norms = np.einsum("ij,ij->j", view, view)
        coef = (view.T @ y) / (norms + 2.)[:, None]
        u = np.linalg.svd(coef, full_matrices=False)[0]
        f = np.zeros((1+len(u), 1+u.shape[1]))
        f[0, 0] = 1.
        f[1:, 1:] = u
        factors.append(f)
    return factors


def _select(method, train, y, val, yv, seed):
    mu = y.mean(0)
    target = y - mu
    best = None
    family = method.split("_")[0]
    if family == "MSTF":
        init = ridge_start(train, target) if method == "MSTF" else "supervised"
    if family == "ridge":
        z = np.hstack(train)
        gram, rhs = z.T @ z, z.T @ target
    for reg in GRIDS[family]:
        extra = {}
        if family == "MSTF":
            model = fit_mstf([(train, target)], (reg,)*3, ranks=(15, 15), init=init,
                             solver="lbfgs", seed=seed, max_iter=12, tol=1.e-5)
            predict, steps = model.predict, len(model.history)
        elif family == "vMSTF":
            model = fit_screened_vmstf(train, target, (reg/2,)*2,
                                       additive=method == "vMSTF_additive")
            if not model.converged:
                raise ArithmeticError(f"Unresolved {method} gap at seed {seed}, penalty {reg}")
            predict, steps = model.predict, model.iterations
            extra = dict(gap=model.dual_gap, converged=model.converged,
                         products=int(np.all(model.terms > 0, axis=1).sum()))
        else:
            coef = np.linalg.solve(gram + reg*np.eye(len(gram)), rhs)
            def predict(views, coef=coef):
                return np.hstack(views) @ coef
            steps = 1
        acc, auc, _ = scores(yv, predict(val) + mu)
        merit = (acc + auc)/2
        if best is None or merit > best[0]:
            best = merit, predict, dict(reg=reg, validation=merit, steps=steps, **extra)
    return best[1], mu, best[2]


def predictions(x, yt, yv, seed, mapping):
    """Order rows by split. Only training and validation labels are accepted."""
    if mapping not in ("local", "wide"):
        raise ValueError("Unknown mapping")
    n, end = len(yt), len(yt)+len(yv)
    tr, va = np.arange(n), np.arange(n, end)
    start = process_time()
    views = (local_views if mapping == "local" else wide_views)(x, tr)
    train, valid, test = ([z[s] for z in views] for s in
                          (slice(n), slice(n, end), slice(end, None)))
    prep = process_time()-start
    methods = METHODS if mapping == "local" else METHODS + CONTROLS
    for method in methods:
        start = process_time()
        if mapping == "local":
            model, mu, merit, reg, alpha, _, _ = select_model(
                method, views, np.vstack((yt, yv)), tr, va, seed, False)
            info = dict(reg=reg, alpha=alpha, validation=merit, steps=len(model.history))
            predict = model.predict
        else:
            predict, mu, info = _select(method, train, yt, valid, yv, seed)
        pred = predict(test) + mu
        elapsed = process_time()-start
        deleted = additive(predict, test) + mu if method in METHODS else None
        yield dict(seed=seed, mapping=mapping, method=method, prep_cpu_s=prep,
                   fit_cpu_s=elapsed, **info), pred, deleted


def study(path):
    data = loadmat(path)
    x, y = data["data"].astype(float), data["target"].T.astype(float)
    if (x.shape != (2417, 103) or y.shape != (2417, 14)
            or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected the complete Yeast data")
    for seed in SEEDS:
        tr, va, te = split(len(y), seed)
        raw = x[np.r_[tr, va, te]]
        order = ("local", "wide") if seed % 2 == 0 else ("wide", "local")
        fits = [r for kind in order for r in predictions(raw, y[tr], y[va], seed, kind)]
        for info, pred, deleted in fits:
            acc, auc, labels = scores(y[te], pred)
            da, du = scores(y[te], deleted)[:2] if deleted is not None else (None, None)
            yield dict(**info, acc=acc, auc=auc, auc_labels=labels, deleted_acc=da, deleted_auc=du)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(SEEDS)*(2*len(METHODS) + len(CONTROLS)):
        raise ValueError("Unexpected number of results")
    values, times = {}, {}
    for mapping in ("local", "wide"):
        for method in (METHODS if mapping == "local" else METHODS+CONTROLS):
            group = [r for r in rows if r["mapping"] == mapping and r["method"] == method]
            group.sort(key=lambda r: int(r["seed"]))
            if [int(r["seed"]) for r in group] != list(SEEDS):
                raise ValueError("Incomplete or duplicate results")
            v = np.array([[r["acc"], r["auc"]] for r in group], float)
            values[mapping, method] = v
            print(mapping, method, v.mean(0).round(6), "sd", v.std(0, ddof=1).round(6))
            if method in METHODS:
                t = np.array([float(r["fit_cpu_s"]) for r in group])
                if method == "MSTF":
                    times[mapping] = t + np.array([float(r["prep_cpu_s"]) for r in group])
                else:
                    times[mapping] += t
                reduced = np.array([[r["deleted_acc"], r["deleted_auc"]] for r in group], float)
                print("vs deletion", (v-reduced).mean(0).round(6), "wins", (v > reduced).sum(0))
    for method, control in zip(METHODS, CONTROLS[:2]):
        for ref in (("local", method), ("wide", control), ("wide", "ridge")):
            diff = values["wide", method] - values[ref]
            print(method, "vs", *ref, diff.mean(0).round(6), "wins", (diff > 0).sum(0))
    print("CPU seconds", {k: np.median(v) for k, v in times.items()},
          "paired speedup", np.median(times["local"]/times["wide"]))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if bool(args.o) != bool(args.data):
        p.error("Supply yeast.mat and a fresh output path together")
    if args.o:
        fields = ("seed mapping method prep_cpu_s fit_cpu_s reg alpha validation steps "
                  "gap converged products acc auc auc_labels deleted_acc deleted_auc").split()
        with args.o.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row in study(args.data):
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "yeast_wide.csv")
