"""Fit additive and diagonal corrections to paired label scores on Yeast."""
import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.refine import choose, map_views, scores, split
from experiments.scene.scene_pool import offset, slopes
from mstf.restricted import RestrictedViews, label_terms

COHORTS = {"initial": range(17100, 17110), "repeat": range(17200, 17220)}
SEEDS = tuple(seed for seeds in COHORTS.values() for seed in seeds)
GRIDS = {"MSTF": (.004, .008, .012, .016, .020),
         "vMSTF": (.010, .015, .025, .040, .060),
         "ridge": (.1, .3, 1., 2., 4.)}
KINDS = ("standard", "additive", "diagonal")


@dataclass
class ScoreModel:
    """Folded prediction weights on the two fixed, standardized score views."""
    bias: np.ndarray
    left: np.ndarray
    right: np.ndarray
    product: np.ndarray | None

    def predict(self, views, *, interactions=True):
        a, b = (np.asarray(x, float) for x in views)
        if (a.ndim != 2 or a.shape != b.shape or a.shape[1] != len(self.bias)
                or not np.isfinite(a).all() or not np.isfinite(b).all()):
            raise ValueError("Expected two aligned finite score matrices")
        y = self.bias + a @ self.left + b @ self.right
        if interactions and self.product is not None:
            y += (a*b) @ self.product
        return y


class ResidualPath:
    """One training-only anchor and reusable statistics for both masks."""
    def __init__(self, views, y):
        y = np.asarray(y, float)
        if (y.ndim != 2 or len(y) < 2 or not y.shape[1] or len(views) != 2
                or not np.isin(y, (0, 1)).all()
                or any(x.shape != y.shape or not np.isfinite(x).all() for x in views)):
            raise ValueError("Expected two finite score views aligned with binary labels")
        self.mu = y.mean(0)
        self.sd = y.std(0).clip(min=.1)
        self.anchor = slopes(views, y, penalty=.01)
        residual = (y - self.mu) / self.sd - offset(views, self.anchor)
        self.paths = {k: RestrictedViews(views, residual, label_terms(y.shape[1], k))
                      for k in ("additive", "diagonal")}

    def fit(self, method, kind, reg, seed=0):
        """Return a compact score model and the number of solver iterations."""
        if kind not in self.paths or method not in GRIDS or not np.isfinite(reg) or reg <= 0:
            raise ValueError("Expected a supported method, mask and positive penalty")
        path = self.paths[kind]
        if method == "ridge":
            gram = path.gram.copy()
            gram.flat[::len(gram)+1] += path.n * reg
            gram[0, 0] = path.gram[0, 0]  # unpenalized intercept
            core, steps = np.linalg.solve(gram, path.rhs), 1
        else:
            if method == "MSTF":
                fit = path.mstf((reg,)*3, .8, max_iter=80, tol=1.e-5, seed=seed)
            else:
                fit = path.vmstf((reg,)*2, k=2, max_iter=40, tol=1.e-5)
            core, steps = fit.core, len(fit.history)
        # label_terms orders the intercept, left, right and optional products.
        t = len(self.mu)
        weights = core * self.sd
        left, right = weights[1:t+1], weights[t+1:2*t+1]
        for block, coef in zip((left, right), self.anchor):
            block.flat[::t+1] += coef*self.sd
        product = weights[2*t+1:] if kind == "diagonal" else None
        return ScoreModel(self.mu + weights[0], left, right, product), steps

    def select(self, method, kind, valid, yv, seed):
        best = None
        for reg in GRIDS[method]:
            model, steps = self.fit(method, kind, reg, seed)
            acc, auc, _ = scores(yv, model.predict(valid))
            if best is None or acc + auc > best[0]:
                best = acc + auc, model, dict(reg=reg, iterations=steps, val_acc=acc, val_auc=auc)
        return best[1:]


def predictions(x, yt, yv, seed):
    """Rows in train/validation/query order. No query labels enter selection."""
    n, end = len(yt), len(yt) + len(yv)
    views = map_views("yeast", x, np.arange(n), yt, cached=True)
    train, valid, query = ([a[s] for a in views] for s in
                           (slice(n), slice(n, end), slice(end, None)))
    path = ResidualPath(train, yt)
    for method in GRIDS:
        for kind in KINDS:
            if kind == "standard":
                predict, row = choose(method, train, yt, valid, yv, seed, cached=True)
                pred = predict(query)
                deleted = None
            else:
                model, row = path.select(method, kind, valid, yv, seed)
                pred = model.predict(query)
                deleted = model.predict(query, interactions=False) if kind == "diagonal" else None
            info = {k: row[k] for k in ("reg", "iterations", "val_acc", "val_auc")}
            info.update(seed=seed, method=method, kind=kind, scale=row.get("scale", 1.),
                        alpha=row.get("alpha", .8 if method == "MSTF" else None))
            yield info, pred, deleted


def study(path):
    mat = loadmat(path)
    x, y = mat["data"].astype(float), mat["target"].T.astype(float)
    if (x.shape != (2417, 103) or y.shape != (2417, 14)
            or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected the complete Yeast dataset")
    for seed in SEEDS:
        tr, va, te = split(len(y), seed)
        fitted = list(predictions(x[np.r_[tr, va, te]], y[tr], y[va], seed))
        for info, pred, deleted in fitted:
            acc, auc, count = scores(y[te], pred)
            reduced = (None, None) if deleted is None else scores(y[te], deleted)[:2]
            yield dict(**info, acc=acc, auc=auc, auc_labels=count,
                       deleted_acc=reduced[0], deleted_auc=reduced[1])


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(SEEDS)*len(GRIDS)*len(KINDS):
        raise ValueError("Unexpected row count")
    index = {(int(r["seed"]), r["method"], r["kind"]): r for r in rows}
    if set(index) != {(s, m, k) for s in SEEDS for m in GRIDS for k in KINDS}:
        raise ValueError("Incomplete or duplicate splits")
    for cohort, seeds in COHORTS.items():
        print(cohort, len(seeds), "splits")
        results = {}
        for method in GRIDS:
            for kind in KINDS:
                group = [index[s, method, kind] for s in seeds]
                values = np.array([[r["acc"], r["auc"]] for r in group], float)
                results[method, kind] = values
                print(method, kind, values.mean(0).round(6), "sd", values.std(0, ddof=1).round(6))
                if kind == "diagonal":
                    results[method, "deleted"] = np.array(
                        [[r["deleted_acc"], r["deleted_auc"]] for r in group], float)
        for method in ("MSTF", "vMSTF"):
            for key in ((method, "standard"), (method, "additive"), (method, "deleted"),
                        ("ridge", "additive"), ("ridge", "diagonal")):
                diff = results[method, "diagonal"] - results[key]
                print(method, "vs", *key, diff.mean(0).round(6), "wins", (diff > 0).sum(0))


def benchmark():
    """Isolate the restricted initial core solve on synthetic score matrices."""
    from time import process_time
    import tracemalloc

    from mstf.model import _init, _ridge

    rng = np.random.default_rng(170)
    views = [rng.normal(size=(1450, 14)) for _ in range(2)]
    target = rng.normal(size=(1450, 14))
    for kind in ("additive", "diagonal"):
        path = RestrictedViews(views, target, label_terms(14, kind))
        fs = _init(path._data, [12, 12], rng)

        def direct():
            return _ridge(path.x @ path._basis(fs), path.y, 2*path.n*.008)

        def projected():
            return path.initial_core(fs, .008)

        old, new = direct(), projected()
        np.testing.assert_allclose(old, new, atol=1.e-11, rtol=0.)
        peaks, times = [], np.empty((2, 21))
        for fn in (direct, projected):
            tracemalloc.start()
            fn()
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()
        for j in range(times.shape[1]):
            for i in ((0, 1) if j % 2 == 0 else (1, 0)):
                fn = (direct, projected)[i]
                start = process_time()
                for _ in range(5):
                    fn()
                times[i, j] = 1000 * (process_time() - start) / 5
        print(kind, "median CPU ms", np.median(times, axis=1), "peak bytes", peaks,
              "paired speedup", np.median(times[0]/times[1]), "gap", np.max(abs(old-new)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", nargs="?", type=Path)
    p.add_argument("-o", type=Path)
    p.add_argument("--benchmark", action="store_true", help="Time synthetic core initialization")
    args = p.parse_args()
    if args.benchmark:
        if args.o or args.data:
            p.error("Use --benchmark alone")
        benchmark()
        raise SystemExit
    if (args.o is None) != (args.data is None):
        p.error("Supply yeast.mat and a new output path together")
    if args.o:
        with args.o.open("x", newline="") as f:
            for i, row in enumerate(study(args.data)):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "yeast_residual.csv")
