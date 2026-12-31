"""Compare screened vMSTF fits on identical wide Yeast features."""
import argparse
import csv
import importlib.util
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from experiments.evaluate import split
from experiments.yeast_wide import GRIDS, SEEDS, wide_views
from mstf import screened


def _fit(module, views, y, reg):
    model = module.fit_screened_vmstf(views, y, (reg/2,)*2)
    if not model.converged:
        raise ArithmeticError(f"Unresolved dual gap for penalty {reg}")
    return model


def trial(seed, raw, target, earlier):
    train, valid, test = split(len(raw), seed)
    y = target[train]
    y -= y.mean(0)
    z = wide_views(raw[np.r_[train, valid, test]], np.arange(len(y)))
    views = [v[:len(y)] for v in z]
    query = [v[len(y):] for v in z]
    modules = (earlier, screened)
    elapsed, peaks, fits = np.zeros(2), [0, 0], [None, None]
    order = (0, 1) if seed % 2 == 0 else (1, 0)
    for i in order:
        start = process_time()
        fits[i] = [_fit(modules[i], views, y, r) for r in GRIDS["vMSTF"]]
        elapsed[i] = process_time() - start
    for i in order:
        tracemalloc.start()
        try:
            _fit(modules[i], views, y, min(GRIDS["vMSTF"]))
            peaks[i] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    scores = step_diff = 0
    gap_diff = score_diff = 0.
    for old, new in zip(*fits, strict=True):
        p, q = old.predict(query), new.predict(query)
        np.testing.assert_allclose(p, q, atol=1.e-9, rtol=0., equal_nan=False)
        scores += p.size
        gap_diff = max(gap_diff, abs(old.dual_gap-new.dual_gap))
        step_diff = max(step_diff, abs(old.iterations-new.iterations))
        score_diff = max(score_diff, np.abs(p-q).max())
    return dict(seed=seed, old_s=elapsed[0], new_s=elapsed[1], old_peak=peaks[0],
                new_peak=peaks[1], scores=scores, max_score_diff=score_diff,
                max_gap_diff=gap_diff, max_step_diff=step_diff)


def benchmark(data, baseline):
    source = baseline / "mstf/screened.py"
    if source.resolve() == Path(screened.__file__).resolve():
        raise ValueError("Provide a separate baseline checkout")
    spec = importlib.util.spec_from_file_location("earlier", source)
    earlier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(earlier)
    mat = loadmat(data)
    x, y = mat["data"].astype(float), mat["target"].T.astype(float)
    if (x.shape != (2417, 103) or y.shape != (2417, 14)
            or not np.isfinite(x).all() or not np.isin(y, (0, 1)).all()):
        raise ValueError("Expected the complete Yeast dataset")
    for seed in SEEDS:
        yield trial(seed, x, y, earlier)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(int(r["seed"]) for r in rows) != list(SEEDS):
        raise ValueError("Missing or duplicate measurements")
    for metric in ("s", "peak"):
        a, b = (np.array([float(r[k+"_"+metric]) for r in rows]) for k in ("old", "new"))
        print(metric, np.median(a), "to", np.median(b), "paired median", np.median(a/b),
              "wins", sum(a > b))
    print("Scores", sum(int(r["scores"]) for r in rows))
    for key in ("max_score_diff", "max_gap_diff", "max_step_diff"):
        print(key, max(float(r[key]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path)
    p.add_argument("--baseline", type=Path)
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if len({bool(args.data), bool(args.baseline), bool(args.o)}) > 1:
        p.error("Supply --data, --baseline and -o together")
    if args.o:
        with args.o.open("x", newline="") as f:
            for i, row in enumerate(benchmark(args.data, args.baseline)):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "screened_speed.csv")
