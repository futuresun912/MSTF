"""Fixed-sweep equivalence and scaling study for sample-space cores."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np

from experiments.synthetic.figure3 import multi_view
from mstf.model import fit_mstf


def trial(v, r, seed):
    groups = multi_view(seed, v)
    rng = np.random.default_rng(seed+100000)
    query = [rng.normal(size=(128, 4)) for _ in range(v)]
    opts = dict(penalties=(.001,)*3, ranks=(r,)*v, init="supervised",
                max_iter=4, tol=0)
    methods = ["dual", "als"] if seed % 2 else ["als", "dual"]
    if 100*r**v > 25_000_000:
        methods = ["dual"]
    out = {}
    for solver in methods:
        before = process_time()
        model = fit_mstf(groups, solver=solver, **opts)
        train = process_time()-before
        if len(model.history) != 4:
            raise ArithmeticError("Unexpected sweep count")
        before = process_time()
        scores = model.predict(query, batch_size=64)
        prediction = process_time()-before
        if not np.isfinite(scores).all():
            raise ArithmeticError("Nonfinite predictions")
        if solver == "dual":
            entries = sum(sum(x.size for x in ref) for ref in model.references)
            entries += sum(a.size for a in model.coefficients)
        else:
            entries = model.core.size
        out[solver] = (model.history, scores, train, prediction, entries)
    obj_delta = score_delta = ""
    if "als" in out:
        obj_delta, score_delta = [np.max(np.abs(np.subtract(out["als"][j], out["dual"][j])))
                                  for j in (0, 1)]
    for solver, (history, scores, train, pred, entries) in out.items():
        yield dict(seed=seed, views=v, rank=r, solver=solver, width=r**v,
                   core_entries=entries, dense_core_entries=5*r**v,
                   train_cpu_s=train, predict_cpu_s=pred, sweeps=len(history),
                   objective=history[-1], max_objective_diff=obj_delta,
                   max_score_diff=score_delta, max_abs_prediction=np.max(abs(scores)))


def study():
    list(trial(4, 3, 8599))
    for v, r in [(3, 2), (4, 3), (5, 3), (6, 3), (6, 4), (7, 4), (8, 5), (10, 5)]:
        for i in range(6):
            yield from trial(v, r, 8600+10*v+i)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", required=True, type=Path)
    args = parser.parse_args()
    with args.o.open("w", newline="") as f:
        for i, row in enumerate(study()):
            if i == 0:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)
            f.flush()
