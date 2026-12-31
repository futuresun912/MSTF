"""Compare spectral and repeated Cholesky LOO searches on shared Scene kernels."""
import argparse
import csv
from pathlib import Path
from time import process_time
import tracemalloc

import numpy as np

from experiments import RESULTS
from experiments.evaluate import scores
from experiments.refine import GRIDS
from experiments.scene.scene_partition_study import dataset
from experiments.scene.scene_refit import NestedRidge
from experiments.scene.scene_refit_study import blocks
from experiments.scene.scene_ridge_path import GRID, SceneRidgePath, _choose


def _reference(gram, prefix, labels, grid):
    """One Cholesky per prefix penalty and per distinct selected full penalty."""
    n = len(prefix)
    loss = np.empty((len(grid), prefix.shape[1]))
    first = (np.empty_like(prefix), np.empty_like(prefix), np.empty(prefix.shape[1]))
    best = np.full(prefix.shape[1], np.inf)
    for i, reg in enumerate(grid):
        result = NestedRidge(gram[:n, :n], reg).solve(prefix)
        loss[i] = np.mean((prefix-result[0])**2, axis=0)
        loss[i, np.all(prefix == prefix[0], axis=0)] = 0.
        take = loss[i] < best
        for dest, source in zip(first, result, strict=True):
            dest[..., take] = source[..., take]
        best[take] = loss[i, take]
    choice = _choose(prefix, loss, grid)
    final = (np.empty_like(labels), np.empty_like(labels), np.empty(labels.shape[1]))
    for reg in np.unique(choice.penalties):
        take = choice.penalties == reg
        result = NestedRidge(gram, reg).solve(labels[:, take])
        for dest, source in zip(final, result, strict=True):
            dest[..., take] = source
    return choice, first, final


class _Timed(SceneRidgePath):
    direct = False

    def __init__(self, *args):
        self.solve_s = 0.
        self.peak_bytes = 0
        t = process_time()
        super().__init__(*args)
        self.total_s = process_time()-t

    def _solves(self, gram):
        tracemalloc.start()
        t = process_time()
        try:
            if self.direct:
                choice, first, final = _reference(gram, self.y, self.labels, self.grid)
                self.choices.append(choice)
            else:
                first, final = super()._solves(gram)
            self.solve_s += process_time()-t
            self.peak_bytes = max(self.peak_bytes, tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        return first, final


class _Cholesky(_Timed):
    direct = True


def _fits(path, query, seed):
    fits = {m: path.fit_pair(m, seed=seed) for m in GRIDS}
    settings = {m: tuple(f[0].selection[k] for k in ("scale", "alpha", "reg"))
                for m, f in fits.items()}
    return settings, path.predict_pairs(fits, query, batch_size=len(query))


def run(x, y, block, ids):
    tr, va, te = ids
    inputs = x[tr], y[tr], x[va], y[va]
    order = (_Cholesky, _Timed) if block % 2 == 0 else (_Timed, _Cholesky)
    paths = {cls: cls(*inputs) for cls in order}
    slow, fast = paths[_Cholesky], paths[_Timed]
    choices = []
    loss_gap = 0.
    for v, (original, spectral) in enumerate(zip(slow.choices, fast.choices, strict=True)):
        np.testing.assert_array_equal(original.penalties, spectral.penalties)
        loss_gap = max(loss_gap, np.max(abs(original.loss-spectral.loss)))
        for j, reg in enumerate(spectral.penalties):
            choices.append(dict(block=block, view=v, task=j, penalty=reg,
                                fixed_loss=spectral.loss[GRID.index(.85), j],
                                selected_loss=spectral.loss[:, j].min()))
    feature_gap = max(np.max(abs(a-b)) for a, b in zip(
        slow.selection_views + slow.full.training_views,
        fast.selection_views + fast.full.training_views, strict=True))
    if not loss_gap < 1.e-10 or not feature_gap < 1.e-8:
        raise ArithmeticError("Check selected ridge fits")
    timing = dict(block=block, first=order[0].__name__, direct_s=slow.solve_s,
                  spectral_s=fast.solve_s, direct_build_s=slow.total_s,
                  spectral_build_s=fast.total_s, direct_bytes=slow.peak_bytes,
                  spectral_bytes=fast.peak_bytes, loss_gap=loss_gap, feature_gap=feature_gap,
                  full_penalties=sum(len(np.unique(c.penalties)) for c in fast.choices))
    old, direct = _fits(slow, x[te], 6901+block)
    new, spectral = _fits(fast, x[te], 6901+block)
    results = []
    for m in GRIDS:
        for n, a, b in zip((1200, 1600), direct[m], spectral[m], strict=True):
            acc, auc, valid = scores(y[te], b)
            results.append(dict(block=block, method=m, fitted=n,
                                scale=new[m][0], alpha=new[m][1], reg=new[m][2],
                                acc=acc, auc=auc, labels=valid,
                                changed_setting=int(old[m] != new[m]),
                                score_gap=np.max(abs(a-b)),
                                changed_decisions=int(np.sum((a >= .5) != (b >= .5)))))
    return [timing], choices, results


def dump(f, rows):
    writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
    if f.tell() == 0:
        writer.writeheader()
    writer.writerows(rows)
    f.flush()


def study(folder, output):
    x, y = dataset(folder)
    output.mkdir(exist_ok=True, parents=True)
    with ((output/"scene_ridge_speed.csv").open("x", newline="") as speed,
          (output/"scene_ridge_choices.csv").open("x", newline="") as choices,
          (output/"scene_ridge_scores.csv").open("x", newline="") as scores_file):
        for i, ids in enumerate(blocks()):
            rows = run(x, y, i, ids)
            for f, part in zip((speed, choices, scores_file), rows, strict=True):
                dump(f, part)
            print(i, flush=True)


def _read(path, keys, expected):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    mapping = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != len(expected) or set(mapping) != expected:
        raise ValueError(f"Missing, unexpected or duplicate rows in {path}")
    return mapping


def summary(folder):
    blocks = [str(i) for i in range(8)]
    times = _read(folder/"scene_ridge_speed.csv", ("block",), {(i,) for i in blocks})
    choices = _read(folder/"scene_ridge_choices.csv", ("block", "view", "task"),
                    {(i, str(v), str(j)) for i in blocks for v in range(2) for j in range(15)})
    keys = ("block", "method", "fitted")
    expected = {(i, m, n) for i in blocks for m in GRIDS for n in ("1200", "1600")}
    actual = _read(folder/"scene_ridge_scores.csv", keys, expected)
    reference = _read((RESULTS / "scene_refit.csv"), keys, expected)
    for row in choices.values():
        if (float(row["penalty"]) not in GRID or
                not 0 <= float(row["selected_loss"]) <= float(row["fixed_loss"]) < np.inf):
            raise ValueError("Invalid training-only selection")
    for i in blocks:
        unique = {(v, row["penalty"]) for (b, v, j), row in choices.items() if i == b}
        if int(times[i,]["full_penalties"]) != len(unique):
            raise ValueError("Inconsistent refit counts")
    for m in GRIDS:
        for i in blocks:
            pair = [actual[i, m, n] for n in ("1200", "1600")]
            for field in ("scale", "alpha", "reg", "changed_setting"):
                if pair[0][field] != pair[1][field]:
                    raise ValueError("Changed selected settings after refit")
            for row in pair:
                if (int(row["changed_setting"]) not in (0, 1)
                        or not 0 <= int(row["changed_decisions"]) <= 6000
                        or not 0 <= float(row["score_gap"]) < np.inf):
                    raise ValueError("Invalid numerical comparison")
        for size in ("1200", "1600"):
            ids = [(i, m, size) for i in blocks]
            if any(int(actual[k]["labels"]) != 15 for k in ids):
                raise ValueError("Missing test tasks")
            a, b = [np.array([[r[key][j] for j in ("acc", "auc")] for key in ids], float)
                    for r in (reference, actual)]
            if not ((b >= 0.) & (b <= 1.)).all():
                raise ValueError("Invalid scores")
            print(m, size, "fixed", a.mean(0), "selected", b.mean(0), "wins", (b>a).sum(0))
    for suffix in ("_s", "_build_s", "_bytes"):
        a, b = [np.array([float(r[k+suffix]) for r in times.values()])
                for k in ("direct", "spectral")]
        if not ((a > 0) & (b > 0) & np.isfinite(a+b)).all():
            raise ValueError("Invalid benchmark measurements")
        print(suffix, "median", np.median(a), np.median(b),
              "median ratio", np.median(a/b), "lower", (b<a).sum())
        if suffix != "_bytes":
            print("Total CPU seconds", a.sum(), b.sum())
    for key in ("loss_gap", "feature_gap"):
        print(key, max(float(r[key]) for r in times.values()))
    print("score_gap", max(float(r["score_gap"]) for r in actual.values()))
    print("Changed choices and decisions",
          sum(int(r["changed_setting"]) for r in actual.values())//2,
          sum(int(r["changed_decisions"]) for r in actual.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    if args.folder is not None:
        if not args.output:
            cli.error("Supply --output for new results")
        study(args.folder, args.output)
    summary(args.output or RESULTS)
