"""Positive and negative controls for masked fitting, independent of paper data."""
import argparse
import csv
from pathlib import Path

import numpy as np

from mstf.aligned import AlignedViews
from mstf.restricted import RestrictedViews, label_terms


def controls(seed):
    """Same inputs and noise for both teachers and both algorithms."""
    rng = np.random.default_rng(seed)
    n, count, d = 240, 1240, 4
    left, right, noise = rng.standard_normal((3, count, d))
    xs = [left[:n], right[:n]]
    test = [left[n:], right[n:]]
    for truth in ("additive", "diagonal"):
        signal = (left + right)/np.sqrt(2) if truth == "additive" else left*right
        y = signal[:n] + .25*noise[:n]
        for kind in ("additive", "diagonal", "full"):
            data = (AlignedViews(xs, y) if kind == "full" else
                    RestrictedViews(xs, y, label_terms(d, kind)))
            for name in ("MSTF", "vMSTF"):
                model = (data.mstf((.001,)*3, alpha=1., max_iter=80, tol=1.e-6, seed=seed)
                         if name == "MSTF" else
                         data.vmstf((.001,)*2, max_iter=40, tol=1.e-6))
                error = model.predict(test) - signal[n:]
                w = model.weights()
                cross = w[1:, 1:]
                diag = cross[np.arange(d), np.arange(d)]
                other = cross[~np.eye(d, dtype=bool)]
                yield dict(seed=seed, truth=truth, mask=kind, method=name,
                           rmse=np.sqrt(np.mean(error**2)),
                           diag_norm=np.linalg.norm(diag), off_diag_norm=np.linalg.norm(other),
                           objective=model.history[-1], iterations=len(model.history))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", required=True, type=Path)
    args = parser.parse_args()
    with args.o.open("x", newline="") as stream:
        for seed in range(640, 652):
            for row in controls(seed):
                if not stream.tell():
                    writer = csv.DictWriter(stream, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
            stream.flush()
