"""Compute paired summaries from the archived Scene studies without raw data."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments import RESULTS


def read(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    index = {}
    for r in rows:
        key = r['method'], r.get('mode', 'pooled'), int(r['fitted']), int(r['block'])
        if (key in index or not 0 <= key[-1] < 8 or int(r['labels']) != 15
                or not 0 <= float(r['auc']) <= 1 or not 0 <= float(r['acc']) <= 1
                or abs(float(r['acc'])*6000+int(r['fp'])+int(r['fn'])-6000) > 1.e-8):
            raise ValueError(f"Duplicate or inconsistent row {key} in {path}")
        index[key] = r
    return index


def group(index, method, mode, n):
    return [index[method, mode, n, i] for i in range(8)]


def summary(folder):
    paired, budgets, pooled = [read(folder/f"scene_{name}.csv")
                               for name in ("color", "budgets", "crossfit")]
    if (len(paired), len(budgets), len(pooled)) != (144, 288, 24):
        raise ValueError("Unexpected row counts")
    ids = np.random.default_rng(11902).integers(0, 8, (20000, 8))
    for n in (1200, 1600, 3200, 6400, 12800):
        source = paired if n <= 1600 else budgets
        for method in ("MSTF", "vMSTF", "ridge"):
            baseline = group(source, method, "reference", n)
            for mode in (("reference", "color", "logistic", "pooled") if n == 12800
                         else ("reference", "color", "logistic")):
                rows = group(pooled if mode == "pooled" else source, method, mode, n)
                if n == 1600:
                    other = group(budgets, method, mode, n)
                    if any(a[k] != b[k] for k in ("acc", "auc", "fp", "fn")
                           for a, b in zip(rows, other, strict=True)):
                        raise ValueError("Single-member reference disagrees")
                out = dict(fitted=n, method=method, mode=mode)
                for name in ("acc", "auc"):
                    values = np.array([float(r[name]) for r in rows])
                    diff = values - np.array([float(r[name]) for r in baseline])
                    out[name] = values.mean()
                    out[name+"_wins"] = int((diff > 0.).sum())
                    out[name+"_delta"] = diff.mean()
                    # The training data overlap at larger budgets. Keep
                    # the resampled-block description to disjoint fits.
                    ci = (np.percentile(diff[ids].mean(1), (2.5, 97.5))
                          if n <= 1600 and mode != "reference" else (None, None))
                    out[name+"_lo"], out[name+"_hi"] = ci
                for k in ("fp", "fn", "clouds", "lake", "sky", "water"):
                    out[k] = sum(int(r[k]) for r in rows)
                yield out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=RESULTS)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    rows = list(summary(args.folder))
    if args.o:
        with args.o.open("w", newline="") as stream:
            w = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for row in rows:
        print(row["fitted"], row["method"], row["mode"], f"{row['acc']:.6f} {row['auc']:.6f}")
