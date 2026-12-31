"""Compare restricted prediction with the preceding checkout on synthetic queries."""
import argparse
import csv
import importlib.util
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np

from experiments import RESULTS
from mstf import restricted

SEEDS = range(18000, 18008)
# rows, features per view, views, permitted terms, batch size, calls per trial
CASES = {
    "tiny": (16, 14, 2, 43, None, 64),
    "diagonal": (483, 14, 2, 43, None, 16),
    "diagonal_large": (8192, 14, 2, 43, 512, 3),
    "sparse": (400, 39, 2, 114, None, 8),
    "wide": (4096, 128, 4, 72, 512, 1),
}


def example(case, seed):
    n, d, views, count, size, calls = CASES[case]
    rng = np.random.default_rng(seed)
    if case == "wide":
        xs = [rng.standard_normal((n, 2*d), dtype=np.float32)[:, ::2] for _ in range(views)]
        terms = np.unique(rng.integers(0, d+1, size=(count*2, views)), axis=0)
        terms = terms[rng.permutation(len(terms))[:count]]
        terms[::2, 0] = 0
    else:
        xs = [rng.normal(size=(n, d)) for _ in range(views)]
        if case == "sparse":
            base = restricted.label_terms(d, "additive")
            ids = rng.choice(d*d, count-len(base), replace=False)
            products = np.column_stack(np.unravel_index(ids, (d, d))) + 1
            terms = rng.permutation(np.vstack((base, products)))
        else:
            terms = restricted.label_terms(d, "diagonal")
    assert len(np.unique(terms, axis=0)) == count
    params = ((d+1,)*views, terms, rng.normal(size=(count, 14)), [], [])
    return params, xs, size, calls


def trial(case, seed, previous):
    params, xs, batch, calls = example(case, seed)
    pair = previous.RestrictedModel(*params), restricted.RestrictedModel(*params)
    peaks, scores = [], []
    for model in pair:
        tracemalloc.start()
        scores.append(model.predict(xs, batch_size=batch))
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    np.testing.assert_allclose(*scores, atol=1.e-11, rtol=1.e-12)
    times = np.empty((2, 7))
    for j in range(times.shape[1]):
        for i in ((0, 1) if (seed+j) % 2 else (1, 0)):
            model = pair[i]
            start = process_time()
            for _ in range(calls):
                model.predict(xs, batch_size=batch)
            times[i, j] = (process_time()-start)*1.e3/calls
    old, new = np.median(times, axis=1)
    return dict(case=case, seed=seed, old_ms=old, new_ms=new, old_peak=peaks[0],
                new_peak=peaks[1], scores=scores[0].size, gap=np.max(abs(scores[0]-scores[1])),
                changes=np.count_nonzero((scores[0] >= .5) != (scores[1] >= .5)))


def benchmark(baseline):
    source = baseline / "mstf/restricted.py"
    if source.resolve() == Path(restricted.__file__).resolve():
        raise ValueError("Provide a separate baseline checkout")
    spec = importlib.util.spec_from_file_location("prior_restricted", source)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    for case in CASES:
        for seed in SEEDS:
            yield trial(case, seed, previous)


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    keys = [(r["case"], int(r["seed"])) for r in rows]
    if sorted(keys) != sorted((k, s) for k in CASES for s in SEEDS):
        raise ValueError("Missing or duplicated measurements")
    for name in CASES:
        subset = [r for r in rows if r["case"] == name]
        old, new, p, q = np.array([[r[k] for k in ("old_ms", "new_ms", "old_peak", "new_peak")]
                                   for r in subset], float).T
        print(name, "ms", np.round([np.median(old), np.median(new)], 4),
              "speedup", round(np.median(old/new), 3), "wins", sum(old > new),
              "peak KiB", np.round([np.median(p)/1024, np.median(q)/1024], 1))
    print("scores", sum(int(r["scores"]) for r in rows),
          "largest gap", max(float(r["gap"]) for r in rows),
          "decision changes", sum(int(r["changes"]) for r in rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--baseline", type=Path)
    p.add_argument("-o", type=Path)
    args = p.parse_args()
    if bool(args.baseline) != bool(args.o):
        p.error("Supply --baseline and -o together")
    if args.o:
        with args.o.open("x", newline="") as f:
            for i, row in enumerate(benchmark(args.baseline)):
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "restricted_predict.csv")
