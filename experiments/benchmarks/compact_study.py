"""Time vMSTF inference with only the product rows active after fitting."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from experiments import RESULTS
from mstf.aligned import AlignedViews
from experiments.evaluate import scores
from experiments.data.nus_pca import NUSPCA
from experiments.scene.scene_refit_study import blocks


def measure(model, query, offset, test_y, block, repeats=9):
    t = process_time()
    compact = model.compact()
    export_s = process_time()-t
    a, b = model.predict(query), compact.predict(query)
    np.testing.assert_allclose(a, b, atol=1.e-12, rtol=1.e-12)
    np.testing.assert_array_equal(a+offset >= .5, b+offset >= .5)
    np.testing.assert_array_equal(model.weights(), compact.weights())
    acc, auc, valid = scores(test_y, b+offset)
    times = [[], []]
    for j in range(repeats):
        for k in ((0, 1) if (j+block) % 2 else (1, 0)):
            m = (model, compact)[k]
            start = process_time()
            m.predict(query)
            times[k].append(process_time()-start)
    dense_s, compact_s = map(np.median, times)
    return dict(products=len(model.core), active=len(compact.terms),
                interactions=int(np.all(compact.terms != 0, axis=1).sum()),
                dense_bytes=model.core.nbytes+model.scales[0].nbytes,
                compact_bytes=compact.core.nbytes+compact.scales[0].nbytes+compact.terms.nbytes,
                export_s=export_s, dense_s=dense_s, compact_s=compact_s, ratio=dense_s/compact_s,
                max_gap=np.max(np.abs(a-b)), acc=acc, auc=auc, labels=valid)


def experiment(folder, reference):
    d = loadmat(folder/"nus-scene.mat")
    x, y = d["data"].astype(float), d["target"].T.astype(float)
    if x.shape != (16404, 634) or y.shape != (16404, 15) or not np.isin(y, (0., 1.)).all():
        raise ValueError("Expected the reconstructed NUS-Scene data")
    with reference.open() as f:
        rows = [r for r in csv.DictReader(f) if r["method"] == "vMSTF"]
    grid = {(int(r["block"]), r["mode"]): r for r in rows}
    if len(rows) != 16 or set(grid) != {(i, m) for i in range(8) for m in ("raw", "spatial")}:
        raise ValueError("Need the 16 validation-selected vMSTF settings in scene_pca.csv")
    for i, (tr, _, te) in enumerate(blocks()):
        center = y[tr].mean(0)
        for mode in ("raw", "spatial"):
            row = grid[i, mode]
            reg = float(row["reg"])
            recipe = NUSPCA.fit(x[tr], mode=mode)
            stats = AlignedViews(recipe.transform(x[tr]), y[tr]-center)
            model = stats.vmstf((reg, reg))
            result = measure(model, recipe.transform(x[te]), center, y[te], i)
            for key in ("acc", "auc"):
                np.testing.assert_allclose(result[key], float(row[key]), atol=1.e-12, rtol=0.)
            yield dict(block=i, mode=mode, reg=reg, **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--reference", type=Path, default=RESULTS / "scene_pca.csv")
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    with args.o.open("w", newline="") as f:
        for j, entry in enumerate(experiment(args.folder, args.reference)):
            if not j:
                writer = csv.DictWriter(f, fieldnames=entry, lineterminator="\n")
                writer.writeheader()
            writer.writerow(entry)
            f.flush()
