"""Compare two unsupervised view mappings on fixed Yeast splits."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import (features, fit_candidate, project_kernel, scores,
                                  select_model, split)
from experiments.refine import radial

SEEDS = range(15000, 15010)
METHODS = ("MSTF", "vMSTF")
MAPS = ("standard", "local")


def local_views(x, train):
    """Kernel PCA of the raw/unit mixture, without a label-dependent stage."""
    mapped = []
    for view, width in zip(np.split(x, [79], axis=1), (64, 16)):
        k = radial(view, train, "raw", 6.)
        k += radial(view, train, "unit", 6.)
        k *= .5
        z = project_kernel(k, train, width)
        mapped.append(z * (.05 / max(z[train].std(), 1.e-8)))
    return mapped


def predict(x, train_y, val_y, seed, mapping):
    """Input rows ordered train, validation, test. No test targets accepted."""
    train = np.arange(len(train_y))
    labels = np.concatenate([train_y, val_y])
    val = np.arange(len(train), len(labels))
    test = slice(len(labels), None)
    if mapping == "standard":
        def transform(rows):
            return features("yeast", x, rows, True)
    elif mapping == "local":
        def transform(rows):
            return local_views(x, rows)
    else:
        raise ValueError("Unknown mapping")
    views = transform(train)
    chosen = {method: select_model(method, views, labels, train, val, seed, False)
              for method in METHODS}
    combined = np.arange(len(labels))
    final = transform(combined)
    mean = labels.mean(0)
    groups = [([v[:len(labels)] for v in final], labels - mean)]
    for method in METHODS:
        model, offset, merit, reg, alpha, _, _ = chosen[method]
        refit = fit_candidate(method, groups, reg, alpha, seed)
        for size, fit, data, mu in ((len(train), model, views, offset),
                                    (len(labels), refit, final, mean)):
            info = dict(seed=seed, mapping=mapping, method=method, n_fit=size,
                        reg=reg, alpha=alpha, validation=merit, iterations=len(fit.history))
            yield info, fit.predict([v[test] for v in data]) + mu


def study(path):
    data = loadmat(path)
    x, y = data["data"].astype(float), data["target"].T.astype(float)
    if (x.shape != (2417, 103) or y.shape != (2417, 14)
            or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected Yeast with 2417 rows, 103 features and 14 labels")
    for seed in SEEDS:
        tr, va, te = split(len(y), seed)
        raw = x[np.r_[tr, va, te]]
        predictions = [pair for mapping in MAPS
                       for pair in predict(raw, y[tr], y[va], seed, mapping)]
        for info, pred in predictions:
            acc, auc, valid = scores(y[te], pred)
            yield dict(info, acc=acc, auc=auc, auc_labels=valid)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for mapping in MAPS:
        for method in METHODS:
            for size in (1450, 1934):
                group = [r for r in rows if r["mapping"] == mapping
                         and r["method"] == method and int(r["n_fit"]) == size]
                if sorted(int(r["seed"]) for r in group) != list(SEEDS):
                    raise ValueError("Missing or duplicate measurements")
                values = np.array([[r["acc"], r["auc"]] for r in group], dtype=float)
                print(mapping, method, size, values.mean(0).round(6),
                      "sd", values.std(0, ddof=1).round(6))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", nargs="?", type=Path)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if (args.data is None) != (args.o is None):
        parser.error("Supply both the MAT file and a new output path")
    if args.o:
        with args.o.open("x", newline="") as f:
            for i, row in enumerate(study(args.data)):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "yeast.csv")
