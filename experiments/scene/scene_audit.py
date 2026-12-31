"""Audit NUS-Scene population and the errors of the fixed 1,600-row supervised fits."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.io import loadmat

from experiments.evaluate import scores
from experiments.data.prepare import SCENE, nus
from experiments.scene.scene_refit import SceneRefit
from experiments.scene.scene_refit_study import blocks


def membership(labels, names):
    """Apply the prevalence rule before excluding rows without a retained label."""
    if (labels.ndim != 2 or len(labels) == 0 or len(names) != labels.shape[1]
            or len(set(names)) != len(names) or not np.isin(labels, (0, 1)).all()):
        raise ValueError("Need distinct task names and one binary column per name")
    positives = labels.sum(0)
    take = 20*positives >= len(labels)
    keep = labels[:, take].any(1)
    rows = [dict(label=name, positive=int(count), total=len(labels),
                 rate=count/len(labels), selected=int(use),
                 positive_in_pool=int(labels[keep, j].sum()), pool=int(keep.sum()))
            for j, (name, count, use) in enumerate(zip(names, positives, take, strict=True))]
    return rows, take, keep


def audit(root, x, y):
    files = sorted((root/"ground truth").glob("Train_Labels_*.txt"))
    names = [f.stem.removeprefix("Train_Labels_") for f in files]
    if len(names) != 33:
        raise ValueError("Expected all 33 Scene Train label files")
    all_y = np.column_stack([np.loadtxt(f) for f in files])
    rows, take, keep = membership(all_y, names)
    if (len(all_y) != 17463 or keep.sum() != 16404
            or np.array(names)[take].tolist() != SCENE):
        raise ValueError("Different label vocabulary or training population")
    np.testing.assert_array_equal(all_y[keep][:, take], y)
    a, b, _ = nus(root, True)
    np.testing.assert_array_equal(a, x[:, :281])
    np.testing.assert_array_equal(b, x[:, 281:])
    # Fixed-size opaque records avoid a Python loop over the feature columns.
    z = np.ascontiguousarray(x+0., dtype=np.float64)
    keys = z.view(np.dtype((np.void, z.shape[1]*z.itemsize))).ravel()
    if len(np.unique(keys)) != len(x):
        raise ValueError("Duplicate full descriptor rows in the filtered data")
    return rows


def decisions(scores, training_rate=None):
    """Default threshold .5, or optional training prevalence for each label.

    This alternative is for exploring the sensitivity/specificity trade-off.
    The inputs need not be calibrated probabilities. No test labels are used.
    """
    p = np.asarray(scores, float)
    if p.ndim != 2 or not np.isfinite(p).all():
        raise ValueError("Expected a finite score matrix")
    if training_rate is None:
        return p >= .5
    rate = np.asarray(training_rate, float)
    if rate.shape != (p.shape[1],) or not ((rate > 0.) & (rate < 1.)).all():
        raise ValueError("Training prevalence must be in (0, 1) for each label")
    return p >= rate


def errors(block, method, base, y, p):
    if (y.shape != p.shape or y.ndim != 2 or y.shape[1] != len(SCENE)
            or not np.isfinite(p).all() or not np.isin(y, (0, 1)).all()
            or base.shape != (len(SCENE),)):
        raise ValueError("Check scores, targets and training prevalences")
    fixed, relative = decisions(p), decisions(p, base)
    for j, name in enumerate(SCENE):
        obs, score = y[:, j:j+1], p[:, j:j+1]
        acc, auc, _ = scores(obs, score)
        call, alt = fixed[:, j:j+1], relative[:, j:j+1]
        yield dict(block=block, method=method, label=name, rows=len(y),
                   train_rate=base[j], positives=int(obs.sum()),
                   majority_errors=int((obs != (base[j] >= .5)).sum()),
                   tp=int((call & (obs == 1)).sum()), fp=int((call & (obs == 0)).sum()),
                   fn=int((~call & (obs == 1)).sum()), acc=acc, auc=auc,
                   rate_tp=int((alt & (obs == 1)).sum()), rate_fp=int((alt & (obs == 0)).sum()),
                   rate_fn=int((~alt & (obs == 1)).sum()))


def joint_scores(x, y, i, tr, va, te):
    path = SceneRefit(x[tr], y[tr], x[va], y[va])
    models = {m: path.fit_pair(m, seed=6901+i) for m in ("MSTF", "vMSTF")}
    for method, (_, pred) in path.predict_pairs(models, x[te], batch_size=400).items():
        yield method, pred


def breakdown(x, y, predict=joint_scores):
    for i, (tr, va, te) in enumerate(blocks()):
        base = y[np.r_[tr, va]].mean(0)
        for method, p in predict(x, y, i, tr, va, te):
            yield from errors(i, method, base, y[te], p)


def write(path, rows):
    with path.open("w", newline="") as f:
        for i, row in enumerate(rows):
            if i == 0:
                out = csv.DictWriter(f, fieldnames=row, lineterminator="\n")
                out.writeheader()
            out.writerow(row)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, help="Extracted NUS-WIDE-SCENE directory")
    cli.add_argument("data", type=Path, help="Folder containing nus-scene.mat")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    mat = loadmat(args.data/"nus-scene.mat")
    X, Y = mat["data"], mat["target"].T.astype(float)
    verified = audit(args.root, X, Y)
    args.output.mkdir(parents=True, exist_ok=True)
    write(args.output/"scene_population.csv", verified)
    write(args.output/"scene_errors.csv", breakdown(X, Y))
