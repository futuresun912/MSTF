"""Six scalar views per task with leave-one-out ridge and cached moments."""
import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from experiments.evaluate import scores, split
from mstf.moments import TaskMoments, predict_many
from experiments.data.pack_views import SOURCES
from experiments.view_scores import representations


def balanced(y, decision):
    pos = y.sum(0)
    idx = (pos > 0) & (pos < len(y))
    tp = (decision * y).sum(0)
    tn = ((~decision) * (1-y)).sum(0)
    return .5 * np.mean(tp[idx]/pos[idx] + tn[idx]/(len(y)-pos[idx]))


def run(name, xs, y, seed):
    tr, va, te = split(len(y), seed)
    mu = y[tr].mean(0)
    std = y[tr].std(0).clip(min=.05)
    features = [np.clip(x, -2., 4.) for x in xs]
    valid = [x[va] for x in features]
    start = perf_counter()
    # A coordinate rescaling changes a monomial by scale ** its degree.
    # Reuse the same unscaled statistics at both scales.
    moments = TaskMoments([x[tr] for x in features], (y[tr]-mu)/std)
    prep = perf_counter() - start
    for method in ['MSTF', 'vMSTF', 'ridge']:
        clock = perf_counter()
        candidates = []
        for scale in (.015, .055):
            scaled, change = moments.rescale(scale)
            for reg in (.0003, .003, .01):
                tic = perf_counter()
                if method == 'ridge':
                    w, it = scaled.ridge(reg), 1
                else:
                    model = (scaled.mstf((reg,)*3, max_iter=12, tol=1.e-5)
                             if method == 'MSTF' else
                             scaled.vmstf((reg,)*2, max_iter=12, tol=1.e-5))
                    w = model.weights().reshape(-1, len(mu))
                    it = len(model.history)
                fit_time = perf_counter()-tic
                w = change[:, None] * w
                candidates.append((w, scale, reg, it, fit_time))
        predictions = predict_many(valid, [c[0] for c in candidates])
        quality = [scores(y[va], s*std + mu)[:2] for s in predictions]
        best = max(range(len(quality)), key=lambda j: sum(quality[j]))
        val_acc, val_auc = quality[best]
        w, scale, reg, it, fit_time = candidates[best]
        search = perf_counter()-clock
        test = [x[te] for x in features]
        reduced = np.zeros_like(w)
        reduced[moments.additive] = w[moments.additive]
        p, q = predict_many(test, [w, reduced])*std + mu
        acc, auc, eligible = scores(y[te], p)
        acc0, auc0, _ = scores(y[te], q)
        yield dict(dataset=name, seed=seed, method=method, acc=acc, auc=auc,
                   auc_labels=eligible, additive_acc=acc0, additive_auc=auc0,
                   majority_acc=np.mean((mu >= .5) == y[te]),
                   balanced_acc=balanced(y[te], p >= .5),
                   prior_balanced_acc=balanced(y[te], p >= mu),
                   prior_acc=np.mean((p >= mu) == y[te]),
                   scale=scale, reg=reg, val_acc=val_acc, val_auc=val_auc,
                   iterations=it, moments_seconds=prep,
                   fit_seconds=fit_time, search_seconds=search)


def experiment(folder, names, seeds):
    for name in names:
        y = np.load(folder / f'{name}_y.npy').astype(float)
        if y.shape != SOURCES[name][:2] or not np.isin(y, [0, 1]).all():
            raise ValueError("Unexpected label shape or values")
        start = perf_counter()
        views = representations(folder, name, seeds)
        print(name, 'total view preparation time', perf_counter()-start, flush=True)
        for seed, xs in views.items():
            yield from run(name, xs, y, seed)
        del views


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('--datasets', nargs='+', choices=list(SOURCES), default=list(SOURCES))
    parser.add_argument('--seeds', type=int, default=5)
    parser.add_argument('-o', type=Path, default=Path('six_refine.csv'))
    args = parser.parse_args()
    with args.o.open('w', newline='') as f:
        for i, row in enumerate(experiment(args.folder, args.datasets, range(args.seeds))):
            if not i:
                writer = csv.DictWriter(f, fieldnames=row, lineterminator='\n')
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            print(row['dataset'], row['seed'], row['method'], row['acc'], row['auc'], flush=True)
