"""Additional, separately scored nonlinear preprocessing for NUS and Yeast.

Run on five new permutations. Retain the original 60/20/20 split sizes.
"""
from argparse import ArgumentParser
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.linalg import eigh

from experiments.evaluate import split, scores, summarize
from mstf.model import fit_mstf, fit_vmstf


def kernel_coordinates(parts, train, width):
    # Average normalized kernels. All medians and centers use training rows.
    k = np.zeros((len(parts[0]), len(train)))
    for a in parts:
        z = (a - a[train].mean(0)) / a[train].std(0).clip(min=1.e-6)
        z = np.arcsinh(z)
        norms = np.sum(z*z, axis=1)
        d = (norms[:, None] + norms[train] - 2*z @ z[train].T).clip(min=0.)
        d /= max(np.median(d[train]), 1e-8)
        k += .5*np.exp(-d) + .5*np.exp(-3*d)
    k -= k[train].mean(axis=0)
    k -= k.mean(axis=1, keepdims=True)
    w, u = eigh(k[train], subset_by_index=[len(train)-width, len(train)-1])
    x = k @ (u[:, ::-1] / np.sqrt(w[::-1].clip(min=1.e-10)))
    return x / max(x[train].std(), 1.e-8)


def trial(name, raw, y, seed):
    start = perf_counter()
    yeast = name == 'yeast'
    idx = np.concatenate(split(len(y), seed, None if yeast else 2000))
    x, y = raw[idx], y[idx]
    train, val, test = np.split(np.arange(len(y)), [round(.6*len(y)), round(.8*len(y))])
    if yeast:
        views = [kernel_coordinates([x[:, :79]], train, 80),
                 kernel_coordinates([x[:, 79:]], train, 24)]
    else:
        parts = np.split(x, [64, 208, 281, 409], axis=1)
        views = [kernel_coordinates(p, train, 39) for p in (parts[:3], parts[3:])]
    prep = perf_counter()-start
    offset = y[train].mean(0)
    for method in ('MSTF', 'vMSTF'):
        tic = perf_counter()
        options = []
        for scale, reg in ((.05, 1e-4), (.03, 1e-5), (.1, 3e-4)):
            group = [([x[train]*scale for x in views], y[train] - offset)]
            t = perf_counter()
            if method == 'MSTF':
                model = fit_mstf(group, (reg,)*3, .3, solver='lbfgs',
                                 max_iter=300, init='supervised', seed=seed)
            else:
                model = fit_vmstf(group, (reg,)*2, max_iter=100)
            elapsed = perf_counter()-t
            pred = model.predict([x[val]*scale for x in views]) + offset
            acc, auc, _ = scores(y[val], pred)
            options.append((auc+acc, model, reg, scale, elapsed))
        merit, model, reg, scale, elapsed = max(options, key=lambda a: a[0])
        search = perf_counter()-tic
        p = model.predict([x[test]*scale for x in views]) + offset
        acc, auc, valid = scores(y[test], p)
        yield dict(dataset=name, preprocessing='multi-bandwidth', seed=seed, method=method,
                   scale=scale, reg=reg, validation=merit/2, acc=acc, auc=auc,
                   auc_labels=valid, iterations=len(model.history), fit_seconds=elapsed,
                   prep_seconds=prep, search_seconds=search)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('names', nargs='+', choices=['nus-object', 'nus-scene', 'yeast'])
    parser.add_argument('-o', type=Path, default=Path('kernel.csv'))
    args = parser.parse_args()
    rows = []
    with args.o.open('w', newline='') as f:
        for name in args.names:
            mat = loadmat(args.folder / f'{name}.mat')
            for seed in range(10, 15):
                for row in trial(name, mat['data'], mat['target'].T.astype(float), seed):
                    print(name, seed, row['method'], row['search_seconds'], flush=True)
                    if not rows:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
                    rows.append(row)
    summarize(rows)
