"""Aligned multi-view controls for feature-slice recovery and generalization."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from mstf.model import _ridge, fit_mstf


def controls(seed):
    """Matched support, rows and noise, with additive or multiplicative signal."""
    rng = np.random.default_rng(seed)
    n, nq, tasks = 192, 1000, 18
    views, active, scores = [], [], []
    for d in (10, 11, 12):
        x = rng.normal(size=(n+nq, d))
        mask = np.zeros(d, bool)
        mask[rng.choice(d, 4, replace=False)] = True
        directions = np.zeros((d, 2))
        directions[mask] = np.linalg.qr(rng.normal(size=(4, 2)))[0]
        views.append(x)
        active.append(mask)
        scores.append(x @ directions)
    a, b, c = scores
    main = np.column_stack(scores)
    product = np.einsum('ni,nj,nk->nijk', a, b, c).reshape(len(a), -1)
    noise = .05*rng.normal(size=(n, tasks))
    for kind, design in (('additive', main), ('product', product)):
        weights = rng.normal(size=(design.shape[1], tasks))
        truth = design @ (weights / np.linalg.norm(weights, axis=0))
        groups = [([x[:n] for x in views], truth[:n]+noise)]
        yield kind, groups, [x[n:] for x in views], truth[n:], active


def statistics(model, active):
    """Support AUC within each view. Omit the prepended constants."""
    norms = model.feature_norms()
    w = model.weights()
    aucs = []
    gap = 0.
    for v, (u, mask) in enumerate(zip(norms, active)):
        ref = np.linalg.norm(np.moveaxis(w, v, 0).reshape(len(u), -1), axis=1)
        gap = max(gap, float(np.max(np.abs(u-ref))))
        np.testing.assert_allclose(u, ref, rtol=1.e-10, atol=1.e-11)
        p = mask.sum()
        aucs.append((rankdata(u[1:])[mask].sum() - p*(p+1)/2) / (p*(~mask).sum()))
    return np.mean(aucs), gap


def responses(views):
    return np.column_stack([np.ones(len(views[0])), *views])


def run(seed):
    for kind, groups, query, truth, active in controls(seed):
        xs, y = groups[0]
        reg = .001
        ridge = _ridge(responses(xs), y, 2*len(y)*reg)
        baseline = responses(query) @ ridge
        for rank, start in ((2, 'supervised'), (2, 'random'), (3, 'supervised'), (3, 'random')):
            model = fit_mstf(groups, (reg,)*3, ranks=(rank,)*3, init=start, seed=seed,
                             max_iter=35, tol=1.e-5)
            auc, gap = statistics(model, active)
            yield dict(seed=seed, signal=kind, rank=rank, init=start, sweeps=len(model.history),
                       feature_auc=auc, max_norm_gap=gap,
                       rmse=np.sqrt(np.mean((model.predict(query)-truth)**2)),
                       additive_rmse=np.sqrt(np.mean((baseline-truth)**2)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-o', type=Path, default=Path('feature_support.csv'))
    args = parser.parse_args()
    with args.o.open('w', newline='') as out:
        writer = None
        for seed in range(6410, 6422):
            for row in run(seed):
                if writer is None:
                    writer = csv.DictWriter(out, fieldnames=row, lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
            out.flush()
