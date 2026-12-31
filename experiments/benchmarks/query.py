"""Paired CPU and traced allocation measurements for shared query rows."""
import argparse
import csv
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np

from experiments import RESULTS
from mstf.model import Model, _outer, _project, _views


def reference(model, views):
    """Previous shared-row prediction, including the original default batching."""
    xs = _views(views, model.dims)
    n = len(xs[0])
    size = max(1, 4_000_000 // len(model.core))
    if n <= size:
        return _outer(_project(xs, model.factors)) @ model.core
    out = np.empty((n, model.core.shape[1]))
    for i in range(0, n, size):
        block = [x[i:i+size] for x in xs]
        out[i:i+size] = _outer(_project(block, model.factors)) @ model.core
    return out


def trial(seed, dims, ranks, tasks=8, rows=1200):
    rng = np.random.default_rng(seed)
    x = [rng.normal(size=(rows, d-1)) for d in dims]
    factors = [rng.normal(size=(d, r))/np.sqrt(d) for d, r in zip(dims, ranks)]
    width = np.prod(ranks or dims)
    core = rng.normal(size=(width, tasks))/np.sqrt(width)
    model = Model(dims, factors, core, [], [])
    functions = (lambda: reference(model, x), lambda: model.predict(x))
    values, peak = [], []
    for fn in functions:
        tracemalloc.start()
        try:
            values.append(fn())
            peak.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    a, b = values
    np.testing.assert_allclose(a, b, rtol=1.e-11, atol=1.e-11)
    times = np.empty((2, 7))
    for j in range(times.shape[1]):
        for k in ((0, 1) if (j + seed) % 2 else (1, 0)):
            start = process_time()
            functions[k]()
            times[k, j] = 1000*(process_time() - start)
    old, new = np.median(times, axis=1)
    return seed, old, new, *peak, abs(a-b).max(), np.count_nonzero((a >= .5) != (b >= .5))


CASES = {
    "MSTF-small": ((17,)*3, (3,)*3),
    "MSTF-wide": ((257,)*2, (4,)*2),
    "MSTF-six": ((17,)*6, (4,)*6),
    "vMSTF-two": ((33,)*2, ()),
    "vMSTF-six": ((4,)*6, ()),
}


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.reader(f))[1:]
    for name in CASES:
        seed, old, new, before, after, gap, flips = np.asarray(
            [r[1:] for r in rows if r[0] == name], dtype=float).T
        print(name, f"speedup {np.median(old/new):.2f}x, {sum(old > new)}/{len(seed)} faster,",
              f"peak MiB {np.median(before)/2**20:.2f} -> {np.median(after)/2**20:.2f},",
              f"max gap {max(gap):.3g}, changed decisions {int(sum(flips))}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, help="Run timings into a fresh CSV")
    args = parser.parse_args()
    if args.o:
        with args.o.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("case", "seed", "old_ms", "new_ms", "old_bytes",
                             "new_bytes", "max_gap", "changed"))
            for case, layout in CASES.items():
                for key in range(14000, 14008):
                    writer.writerow((case, *trial(key, *layout)))
    report(args.o or RESULTS / "query.csv")
