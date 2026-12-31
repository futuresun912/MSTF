"""Compare SceneColor and its packed predictor on identical held-out rows."""
import argparse
import csv
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np

from experiments import RESULTS
from experiments.scene.scene_color import SceneColor
from experiments.scene.scene_color_study import load, partitions, write
from experiments.scene.scene_packed import pack_color


def _peak(model, q):
    tracemalloc.start()
    try:
        model.predict(q, batch_size=len(q))
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def compare(path, batch, i, repeats):
    """Time a fitted predictor with and without one-time deployment packing."""
    model = path.fit_pair("MSTF", seed=11901+i)[1]
    start = process_time()
    packed = pack_color(model)
    packing = process_time()-start
    modes = {"plain": model, "packed": packed}
    reference_fields = model.mapping.base.fields + model.mapping.extra.fields
    packed_fields = packed.mapping.fields + packed.mapping.extra
    common = dict(block=i, images=len(batch), packing_s=packing,
                  shared=int(packed.mapping.fields[2] is None),
                  plain_width=sum(f.train.shape[1] for f in reference_fields),
                  packed_width=sum(f.rows.shape[1] for f in packed_fields if f is not None))
    # Memory measurement doubles as the discarded warm-up, outside timing.
    for name, predictor in modes.items():
        common[name+"_peak_bytes"] = _peak(predictor, batch)
    for j in range(repeats):
        order = tuple(modes)[::1 if (j+i) % 2 == 0 else -1]
        pred = {}
        row = dict(common, repeat=j, first=order[0])
        for name in order:
            t = process_time()
            pred[name] = modes[name].predict(batch, batch_size=len(batch))
            row[name+"_s"] = process_time()-t
        a, b = pred["plain"], pred["packed"]
        if not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ArithmeticError("Nonfinite deployment score")
        row.update(delta=float(np.max(np.abs(a-b))),
                   decisions=a.size, changes=np.count_nonzero((a >= .5) != (b >= .5)))
        yield row


def run(folder, blocks, repeats):
    x, y = load(folder)
    tr, va, te = partitions()
    for i in range(blocks):
        path = SceneColor(x[tr[i]], y[tr[i]], x[va[i]], y[va[i]])
        yield from compare(path, x[te[i]], i, repeats)


def summary(file):
    """Collapse repeats before computing ratios or counting decisions."""
    with file.open(newline="") as stream:
        blocks = {}
        for row in csv.DictReader(stream):
            block = blocks.setdefault(int(row["block"]), {})
            key = int(row["repeat"])
            if key in block:
                raise ValueError("Duplicate block and repeat")
            block[key] = row
    if not blocks:
        raise ValueError("No timings")
    n = len(next(iter(blocks.values())))
    for block in blocks.values():
        if set(block) != set(range(n)):
            raise ValueError("Incomplete set of repeats")
        if any(row["decisions"] != block[0]["decisions"] for row in block.values()):
            raise ValueError("Query counts differ between repeats")

    def by_block(key, reduce=np.mean):
        return np.array([reduce([float(row[key]) for row in block.values()])
                         for block in blocks.values()])

    plain, packed = by_block("plain_s"), by_block("packed_s")
    setup = by_block("packing_s")
    return dict(blocks=len(blocks), repeats=n,
                plain_s=np.median(plain), packed_s=np.median(packed),
                setup_s=np.median(setup), speedup=np.median(plain / packed),
                speedup_with_setup=np.median(plain / (packed+setup)),
                faster=np.count_nonzero(plain > packed),
                peak_plain_MiB=np.median(by_block("plain_peak_bytes")) / 2**20,
                peak_packed_MiB=np.median(by_block("packed_peak_bytes")) / 2**20,
                max_delta=max(by_block("delta", max)),
                decisions=int(sum(by_block("decisions"))),
                worst_changes=int(sum(by_block("changes", max))))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("data", type=Path, nargs="?", help="folder containing nus-scene.mat")
    cli.add_argument("--blocks", type=int, choices=range(1, 9), default=8)
    cli.add_argument("--repeats", type=int, default=2)
    cli.add_argument("-o", type=Path, help="fresh timing CSV path")
    args = cli.parse_args()
    if args.data is None and args.o is None:
        output = (RESULTS / "scene_packed.csv")
    else:
        if args.data is None or args.o is None or args.o.exists() or args.repeats < 1:
            cli.error("Provide data, a new output path and a positive repeat count")
        output = args.o
        write(output, run(args.data, args.blocks, args.repeats))
    for label, value in summary(output).items():
        print(label, value)
