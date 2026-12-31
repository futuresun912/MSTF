"""Emotions mapped-view refit and interaction controls on prespecified seeds."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import TARGETS, features, fit_candidate, scores, select_model, split
from mstf.restricted import RestrictedViews

SEEDS = range(14000, 14010)


def additive(method, groups, reg, alpha, seed):
    """Fit the intercept and both main effects without cross-view products."""
    (views, target), = groups
    a, b = (x.shape[1] for x in views)
    terms = np.array([(i, 0) for i in range(a+1)] + [(0, i+1) for i in range(b)])
    path = RestrictedViews(views, target, terms)
    if method == "MSTF":
        return path.mstf((reg,)*3, alpha, seed=seed)
    return path.vmstf((reg,)*2)


def main_effects(model, query):
    """Delete interactions from a fitted model, preserving the intercept."""
    a, b = query
    z, w = np.zeros_like(a), np.zeros_like(b)
    return (model.predict([a, w]) + model.predict([z, b])
            - model.predict([z[:1], w[:1]]))


def predict_split(x, y, seed):
    """Return selections and test predictions, with test labels excluded."""
    it, iv, iq = split(len(x), seed)
    raw = x[np.r_[it, iv, iq]]
    labels = y[np.r_[it, iv]]
    train = np.arange(len(it))
    val = np.arange(len(it), len(labels))
    prefix = features("emotions", raw, train, True)
    # Freeze all four selections before fitting the train+validation maps.
    choices = {}
    for method in ("MSTF", "vMSTF"):
        for kind, fit in (("full", fit_candidate), ("additive", additive)):
            choices[method, kind] = select_model(
                method, prefix, labels, train, val, seed, False, fit)

    combined = np.arange(len(labels))
    refit = features("emotions", raw, combined, True)
    new_mu = labels.mean(0)
    data = [([v[combined] for v in refit], labels - new_mu)]
    for (method, kind), choice in choices.items():
        model, mu, merit, reg, alpha, _, _ = choice
        fit = fit_candidate if kind == "full" else additive
        updated = fit(method, data, reg, alpha, seed)
        for views, n, fitted, offset in ((prefix, len(train), model, mu),
                                         (refit, len(combined), updated, new_mu)):
            info = dict(seed=seed, method=method, n_fit=n, reg=reg, alpha=alpha,
                        validation=merit, iterations=len(fitted.history))
            query = [v[len(labels):] for v in views]
            yield dict(info, kind=kind), fitted.predict(query) + offset
            if kind == "full":
                yield dict(info, kind="deleted"), main_effects(fitted, query) + offset


def study(path):
    mat = loadmat(path / "emotions.mat")
    x, y = mat["data"].astype(float), mat["target"].T.astype(float)
    if (x.shape != (593, 72) or y.shape != (593, 6)
            or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected Emotions inputs with 593 rows, 72 features, 6 labels")
    for seed in SEEDS:
        _, _, test = split(len(x), seed)
        predictions = list(predict_split(x, y, seed))
        for info, pred in predictions:
            acc, auc, valid = scores(y[test], pred)
            yield dict(info, acc=acc, auc=auc, auc_labels=valid)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for method, target in TARGETS["emotions"].items():
        print(method, "reference", target)
        for n in (356, 474):
            for kind in ("full", "deleted", "additive"):
                selected = [r for r in rows if r["method"] == method
                            and int(r["n_fit"]) == n and r["kind"] == kind]
                if sorted(int(r["seed"]) for r in selected) != list(SEEDS):
                    raise ValueError("Missing or duplicate Emotions measurements")
                m = np.array([[r["acc"], r["auc"]] for r in selected], dtype=float)
                print(n, kind, m.mean(0).round(6), "sd", m.std(0, ddof=1).round(6))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, nargs="?")
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if (args.data is None) != (args.o is None):
        p.error("Supply both data directory and -o for a fresh run")
    if args.o:
        with args.o.open("x", newline="") as f:
            for j, row in enumerate(study(args.data)):
                if j == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "emotions_refit.csv")
