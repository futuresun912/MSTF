"""Paired CPU times for the two-view workflow, including preprocessing."""
import argparse
import csv
from pathlib import Path
from time import process_time

from scipy.io import loadmat

from experiments.refine import DATASETS, run


def study(directory, seeds):
    for name in DATASETS:
        data = loadmat(directory / (name + ".mat"))
        x, y = data["data"].astype(float, copy=False), data["target"].T.astype(float)
        for i in range(seeds):
            for cached in ((True, False) if i % 2 else (False, True)):
                start = process_time()
                rows = list(run(name, x, y, i, cached=cached))
                cpu = process_time() - start
                for row in rows:
                    yield dict(mode="cached" if cached else "original",
                               pipeline_cpu_s=cpu, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("-o", type=Path, default=Path("aligned_benchmark.csv"))
    args = parser.parse_args()
    with args.o.open("w", newline="") as output:
        for i, row in enumerate(study(args.directory, args.seeds)):
            if not i:
                writer = csv.DictWriter(output, row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            output.flush()
            if row["method"] == "ridge":
                print(row["dataset"], row["seed"], row["mode"], row["pipeline_cpu_s"], flush=True)
