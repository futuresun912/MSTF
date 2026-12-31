"""Measure vMSTF fits with fixed data, initial gates and iteration caps."""
import argparse
import csv
from math import prod
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np

from experiments import RESULTS
from mstf.model import (Model, _groups, _options, _outer, _penalty, _ridge,
                        _scale, _stop, fit_vmstf)


def reference(groups, penalties=(1e3, 1.), *, k=1, max_iter=1000, tol=1e-4,
               init_scale=None):
    """Previous full-design solver with each group scaled every iteration."""
    _options(penalties, 2, k, max_iter, tol)
    data, dims = _groups(groups)
    if prod(dims) * sum(len(y) + y.shape[1] for _, y in data) > 25_000_000:
        raise MemoryError("Full interactions too large for vMSTF. Use fit_mstf")
    data = [(_outer(xs), y) for xs, y in data]
    a, b = penalties
    scale = np.ones(prod(dims)) if init_scale is None else np.asarray(init_scale, float)
    if (scale.shape != (prod(dims),) or not np.isfinite(scale).all()
            or np.any(scale <= 1e-12)):
        raise ValueError("One positive initial gate above 1e-12 per interaction required")
    hist = []
    for _ in range(max_iter):
        blocks = []
        value = 0.
        active = scale > 1e-12
        for x, y in data:
            xa = x[:, active] * scale[active] if not active.all() else x * scale
            w = np.zeros((len(scale), y.shape[1]))
            if xa.shape[1]:
                coef = _ridge(xa, y, 2 * len(y) * b)
                w[active] = scale[active, None] * coef
                err = xa @ coef - y
            else:
                err = y
            value += np.sum(err ** 2) / (2 * len(y))
            blocks.append(w)
        new = np.hstack(blocks)
        value += _penalty(new, a, b, k)
        if hist and value > hist[-1]:
            break
        combined = new
        scale = _scale(combined, a, b, k)
        hist.append(float(value))
        if _stop(hist, tol):
            break
    return Model(dims, [], combined, hist, [scale])


# Raw feature dimensions, then (rows, tasks) for each group.
CASES = {
    "tall": ((9, 9), ((2400, 8),)),
    "mixed": ((5, 5, 2), ((1360, 4), (900, 3), (80, 1))),
    "wide": ((32, 32), ((180, 6),)),
}


def sample(seed, dims, sizes):
    rng = np.random.default_rng(seed)
    groups = []
    for n, tasks in sizes:
        xs = [rng.normal(size=(n, d)) for d in dims]
        signal = xs[0][:, :2] * xs[1][:, :2]
        y = signal @ rng.normal(size=(2, tasks)) + .2*rng.normal(size=(n, tasks))
        groups.append((xs, y))
    return groups, [rng.normal(size=(100, d)) for d in dims]


def trial(seed, dims, sizes):
    groups, query = sample(seed, dims, sizes)
    methods = reference, fit_vmstf
    options = dict(penalties=(.002, .005), k=1, max_iter=12, tol=0.)
    models, peak = [], []
    for fit in methods:
        tracemalloc.start()
        try:
            models.append(fit(groups, **options))
            peak.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    a, b = models
    gap = abs(a.predict(query) - b.predict(query)).max()
    delta = abs(np.array(a.history) - b.history).max()
    np.testing.assert_allclose(a.history, b.history, rtol=1.e-10, atol=1.e-10)
    np.testing.assert_allclose(a.core, b.core, rtol=1.e-9, atol=1.e-10)
    np.testing.assert_array_equal(a.scales[0] > 1.e-12, b.scales[0] > 1.e-12)
    times = np.empty((2, 5))
    for j in range(times.shape[1]):
        for i in ((0, 1) if (j + seed) % 2 else (1, 0)):
            start = process_time()
            methods[i](groups, **options)
            times[i, j] = (process_time()-start)*1000
    return (seed, *np.median(times, axis=1), *peak, gap, delta, len(b.history),
            np.count_nonzero(b.scales[0] > 1.e-12))


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.reader(f))[1:]
    for case in CASES:
        seed, old, new, before, after, gap, delta, steps, active = np.array(
            [r[1:] for r in rows if r[0] == case], float).T
        print(case, f"CPU {np.median(old):.2f} -> {np.median(new):.2f} ms,",
              f"{np.median(old/new):.2f}x, {sum(old > new)}/{len(seed)} faster,",
              f"peak MiB {np.median(before)/2**20:.2f} -> {np.median(after)/2**20:.2f},",
              f"max score gap {max(gap):.3g}, max objective gap {max(delta):.3g},",
              f"steps {min(steps):g}-{max(steps):g}, gates {min(active):g}-{max(active):g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", type=Path, help="Run timings into a fresh CSV")
    args = parser.parse_args()
    if args.o:
        with args.o.open("x", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(("case", "seed", "old_ms", "new_ms", "old_bytes",
                             "new_bytes", "score_gap", "objective_gap", "steps", "active"))
            for name, layout in CASES.items():
                for key in range(15000, 15008):
                    writer.writerow((name, *trial(key, *layout)))
    report(args.o or RESULTS / "product_fit.csv")
