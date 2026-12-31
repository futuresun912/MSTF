"""Memory-bounded six-view experiments with explicit projection controls."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.linalg import svd

from experiments.evaluate import split, scores, summarize
from mstf.model import fit_mstf, fit_vmstf
from experiments.data.pack_views import load_view, SOURCES


def project(folder, name, train, targets, d=16):
    """Compute top training cross-covariance directions, one view at a time.

    Return all d coordinates for MSTF and a different single coordinate
    per view for vMSTF to avoid allocating the full interaction design.
    """
    xs, small = [], []
    centered = (targets - targets.mean(axis=0)).astype(np.float32)
    for i in range(6):
        x = load_view(folder, name, i)
        cov = x[train].T @ centered
        axes, _, _ = svd(cov, full_matrices=False, check_finite=False)
        features = x @ axes[:, :d]
        features -= features[train].mean(0)
        features /= features[train].std(0).clip(min=1.e-6)
        xs.append(.1 * features.clip(-5., 5.))
        small.append(xs[-1][:, i:i+1])
        del x
    return xs, small


def run(folder, name, seed):
    y = np.load(folder / f'{name}_y.npy').astype(float)
    if y.shape != SOURCES[name][:2] or not np.isin(y, [0, 1]).all():
        raise ValueError('Unexpected labels')
    train, val, test = split(len(y), seed)
    offset = y[train].mean(0)
    scale = np.sqrt(offset * (1.-offset)).clip(min=.05)
    target = (y[train] - offset) / scale
    tic = perf_counter()
    large, small = project(folder, name, train, target)
    prep = perf_counter() - tic
    for method, views in [('MSTF', large), ('vMSTF', small)]:
        start = perf_counter()
        candidates = []
        groups = [([x[train] for x in views], target)]
        for reg in (1.e-4, 1.e-3):
            clock = perf_counter()
            if method == 'MSTF':
                model = fit_mstf(groups, (reg,)*3, ranks=[2]*6, solver='lbfgs',
                                 init='supervised', max_iter=40, seed=seed)
            else:
                model = fit_vmstf(groups, (reg,)*2, max_iter=40)
            elapsed = perf_counter()-clock
            s = model.predict([x[val] for x in views])*scale + offset
            _, auc, _ = scores(y[val], s)
            candidates.append((auc, reg, model, elapsed))
        best, reg, model, elapsed = max(candidates, key=lambda item: item[0])
        search_time = perf_counter() - start
        p = model.predict([x[test] for x in views])*scale + offset
        acc, auc, eligible = scores(y[test], p)
        majority = np.mean((offset >= .5) == y[test])
        pos = y[test].sum(0)
        active = (pos > 0) & (pos < len(test))
        hit = ((p >= .5) * y[test]).sum(0)
        tn = ((p < .5) * (1 - y[test])).sum(0)
        bal = .5 * (hit[active]/pos[active] + tn[active]/(len(test)-pos[active]))
        # Secondary operating point for rare labels. No test thresholds fitted.
        above_prior = p >= offset
        tp = (above_prior * y[test]).sum(0)
        neg = ((~above_prior) * (1 - y[test])).sum(0)
        prior_bal = .5*(tp[active]/pos[active] + neg[active]/(len(test)-pos[active]))
        # Linear, no-interaction control with exactly the same view features.
        linear = np.hstack(views).astype(float)
        a = linear[train]
        coefs = np.linalg.solve(a.T @ a + np.eye(a.shape[1]) * (.001 * len(train)),
                                a.T @ target)
        control = (linear[test] @ coefs) * scale + offset
        ridge_acc, ridge_auc, _ = scores(y[test], control)
        yield dict(dataset=name, preprocessing='cross-covariance', seed=seed, method=method,
                   width=views[0].shape[1], reg=reg, val_auc=best, acc=acc, auc=auc,
                   auc_labels=eligible, majority_acc=majority, balanced_acc=bal.mean(),
                   prior_balanced_acc=prior_bal.mean(), prior_acc=np.mean(above_prior == y[test]),
                   ridge_acc=ridge_acc, ridge_auc=ridge_auc,
                   iterations=len(model.history), fit_seconds=elapsed,
                   prep_seconds=prep, search_seconds=search_time)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('name', choices=tuple(SOURCES))
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('-o', type=Path)
    args = parser.parse_args()
    rows = []
    with open(args.o or f'{args.name}.csv', 'w', newline='') as f:
        for i in range(args.seeds):
            for row in run(args.folder, args.name, i):
                print(row, flush=True)
                if not rows:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                rows.append(row)
    summarize(rows)
