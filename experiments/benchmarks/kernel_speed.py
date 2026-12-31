"""Compare cached Yeast feature preparation with a separate checkout."""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

from experiments import RESULTS

SEEDS = range(17000, 17010)
ROOT = Path(__file__).resolve().parents[2]

# Run identical inputs in two independent interpreters. Keep loading, splitting,
# imports and array comparison outside of the timed region.
WORKER = """
import json, sys, tracemalloc
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import refine
from experiments.evaluate import split
import mstf.aligned

for module in (refine, mstf.aligned):
    assert Path(module.__file__).resolve().is_relative_to(Path.cwd())
path, name, seed = sys.argv[1:]
data = loadmat(path)
tr, va, te = split(len(data['data']), int(seed))
x = data['data'][np.r_[tr, va, te]].astype(float, copy=False)
yt = data['target'].T[tr].astype(float)
train = np.arange(len(tr))
def prepare():
    return refine.map_views("yeast", x, train, yt, cached=True)

tracemalloc.start()
views = prepare()
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()
np.save(name, np.stack(views))
del views
times = []
for _ in range(3):
    start = process_time()
    prepare()
    times.append(process_time() - start)
print(json.dumps([np.median(times), peak]))
"""


def trial(data, baseline, seed):
    pair = [None, None]
    with TemporaryDirectory() as temp:
        for i in ((0, 1) if seed % 2 == 0 else (1, 0)):
            name = Path(temp) / "views.npy"
            result = subprocess.check_output(
                [sys.executable, "-c", WORKER, str(data.resolve()), str(name), str(seed)],
                cwd=(baseline, ROOT)[i], text=True)
            pair[i] = (*json.loads(result), np.load(name))
    (old_s, old_peak, a), (new_s, new_peak, b) = pair
    np.testing.assert_allclose(a, b, atol=1.e-10, rtol=0., equal_nan=False)
    return dict(seed=seed, old_s=old_s, new_s=new_s, old_peak=old_peak,
                new_peak=new_peak, features=a.size, max_gap=np.max(np.abs(a-b)),
                changes=np.count_nonzero(a != b))


def report(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if sorted(int(r["seed"]) for r in rows) != list(SEEDS):
        raise ValueError("Incomplete or duplicate benchmark splits")
    old, new, p, q = np.array([[r[k] for k in ("old_s", "new_s", "old_peak", "new_peak")]
                               for r in rows], float).T
    print("CPU seconds", np.median(old), np.median(new))
    print("Paired speedup", np.median(old/new), "wins", sum(old > new))
    print("Traced peak MiB", np.median(p)/2**20, np.median(q)/2**20)
    print("Changed values", sum(int(r["changes"]) for r in rows),
          "/", sum(int(r["features"]) for r in rows))
    print("Maximum absolute gap", max(float(r["max_gap"]) for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--yeast", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("-o", type=Path)
    args = parser.parse_args()
    if len({bool(args.baseline), bool(args.yeast), bool(args.o)}) > 1:
        parser.error("Supply --baseline, --yeast and -o together for a fresh run")
    if args.baseline and args.baseline.resolve() == ROOT:
        parser.error("Use a separate checkout for --baseline")
    if args.o:
        with args.o.open("x", newline="") as f:
            for i, seed in enumerate(SEEDS):
                row = trial(args.yeast, args.baseline, seed)
                if i == 0:
                    writer = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    report(args.o or RESULTS / "kernel_speed.csv")
