"""Check cached sufficient statistics against the original sample-space solvers."""
import csv
from time import process_time

import numpy as np

from mstf.moments import TaskMoments
from mstf.model import fit_mstf, fit_vmstf


def example(n=1200, tasks=12):
    rng = np.random.default_rng(32)
    xs = [.1 * rng.normal(size=(n, tasks)) for _ in range(6)]
    y = xs[0] + 3*xs[1]*xs[2] + rng.normal(size=(n, tasks))*.05
    y -= y.mean(0)
    groups = [([x[:, i:i+1] for x in xs], y[:, i]) for i in range(tasks)]
    return groups, xs, y


def compare(method, repeats=7):
    groups, xs, y = example()
    options = dict(tol=0., max_iter=8)
    reg = .001

    def train(cached):
        start = process_time()
        if cached:
            moments = TaskMoments(xs, y)
            model = (moments.mstf((reg,)*3, **options) if method == 'MSTF'
                     else moments.vmstf((reg,)*2, **options))
        else:
            model = (fit_mstf(groups, (reg,)*3, solver='lbfgs', init='supervised',
                              ranks=[2]*6, **options) if method == 'MSTF'
                     else fit_vmstf(groups, (reg,)*2, **options))
        return model, process_time() - start

    times = {True: [], False: []}
    result = {}
    for r in range(repeats+1):
        for cached in ([False, True] if r % 2 else [True, False]):
            result[cached], elapsed = train(cached)
            if r:
                times[cached].append(elapsed)
    ref, fast = result[False], result[True]
    np.testing.assert_allclose(fast.history, ref.history, atol=1e-9, rtol=1e-8)
    diff = np.max(abs(fast.weights() - ref.weights()))
    if diff > 1e-7:
        raise ArithmeticError(diff)
    a, b = [1000*np.median(times[c]) for c in (False, True)]
    return [method, repeats, len(fast.history), a, b, a/b, diff]


if __name__ == "__main__":
    with open("speed.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["model", "repeats", "iterations", "sample_ms", "moment_ms",
                         "speedup", "max_weight_gap"])
        for method in ("MSTF", "vMSTF"):
            row = compare(method)
            print(row, flush=True)
            writer.writerow(row)
