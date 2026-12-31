"""Validate the two refit archives and summarize differences within each draw."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean, median
from math import isfinite

from experiments import RESULTS

METHODS = ("MSTF", "vMSTF")
KINDS = ("additive", "diagonal", "full")
TASKS = {"nus-object": 7, "nus-scene": 15, "yeast": 14}


def load(path, *, synthetic=False):
    label = "truth" if synthetic else "dataset"
    seeds = range(640, 652) if synthetic else range(550, 562)
    tasks = ("additive", "diagonal") if synthetic else TASKS
    expected = set(product(tasks, METHODS, KINDS, seeds))
    data = {}
    with Path(path).open(newline="") as f:
        for r in csv.DictReader(f):
            name, model, mask = r[label], r["method"], r["mask"]
            key = name, model, mask, int(r["seed"])
            if key not in expected or key in data:
                raise ValueError(f"Duplicate or unexpected arm {key}")
            row = {k: float(v) for k, v in r.items()
                   if k not in (label, "method", "mask") and not (k == "alpha" and v == "")}
            if not all(map(isfinite, row.values())):
                raise ValueError(f"Nonfinite observation {key}")
            if synthetic:
                if (row["rmse"] < 0 or (mask != "full" and row["off_diag_norm"] != 0)
                        or (mask == "additive" and row["diag_norm"] != 0)):
                    raise ValueError(f"Inconsistent control {key}")
            else:
                t = TASKS[name]
                widths = dict(additive=2*t+1, diagonal=3*t+1, full=(t+1)**2)
                if (row["terms"] != widths[mask] or not 1 <= row["auc_labels"] <= t
                        or not all(0 <= row[k] <= 1 for k in
                                   ("val_acc", "val_auc", "acc", "auc", "majority_acc"))
                        or min(row["search_cpu_s"], row["shared_prep_cpu_s"]) <= 0):
                    raise ValueError(f"Inconsistent measurement {key}")
            data[key] = row
    if data.keys() != expected:
        raise ValueError(f"Missing {len(expected - data.keys())} arms")
    if not synthetic:
        for name, s in product(tasks, seeds):
            matched = [data[name, model, mask, s] for model, mask in product(METHODS, KINDS)]
            for k in ("majority_acc", "shared_prep_cpu_s", "auc_labels"):
                if len({row[k] for row in matched}) != 1:
                    raise ValueError(f"Unmatched {k} for {name} seed {s}")
    return data


def summary(data, *, synthetic=False):
    tasks = ("additive", "diagonal") if synthetic else TASKS
    start = 640 if synthetic else 550
    metrics = ("rmse",) if synthetic else ("acc", "auc")
    for name, method in product(tasks, METHODS):
        def vals(kind, k):
            return [data[name, method, kind, s][k] for s in range(start, start+12)]

        for kind in KINDS:
            info = dict(name=name, method=method, mask=kind)
            for k in metrics:
                a, b = vals("additive", k), vals(kind, k)
                info[k] = mean(b)
                sign = -1 if synthetic else 1
                delta = [sign*(y-x) for x, y in zip(a, b)]
                info[k+"_gain"] = mean(delta)
                info[k+"_wins"] = sum(v > 0 for v in delta)
                info[k+"_ties"] = delta.count(0)
            if not synthetic:
                cpu = vals(kind, "search_cpu_s")
                prep = vals(kind, "shared_prep_cpu_s")
                info["majority"] = mean(vals(kind, "majority_acc"))
                info["search_ms"] = median(cpu)*1000
                info["total_s"] = median(x+y for x, y in zip(prep, cpu))
            yield info


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, nargs="?", default=RESULTS)
    args = p.parse_args()
    for synthetic, name in [(False, "masked_study.csv"), (True, "masked_controls.csv")]:
        rows = load(args.folder/name, synthetic=synthetic)
        for obs in summary(rows, synthetic=synthetic):
            print(" ".join(f"{k}={v:.6f}" if isinstance(v, float) else f"{k}={v}"
                           for k, v in obs.items()))
