"""Paired raw and spatial input experiments with training-only PCA."""
import argparse
import csv
from pathlib import Path
from time import process_time

import numpy as np
from scipy.io import loadmat

from mstf.aligned import AlignedViews
from experiments.evaluate import project, scores
from mstf.model import fit_mstf
from experiments.data.nus_pca import NUSPCA
from experiments.scene.scene_refit_study import blocks


def development(x, y):
    """Compare nine input recipes by validation-only additive ridge."""
    for i, (tr, va, _) in enumerate(blocks()):
        center = y[tr].mean(0)
        for mode in ("raw", "robust", "spatial"):
            recipe = NUSPCA.fit(x[tr], mode=mode)
            train = np.hstack(recipe.transform(x[tr]))
            val = np.hstack(recipe.transform(x[va]))
            for power in (0., .5, 1.):
                divisor = (train.std(0)/.05)**power
                u, v = train/divisor, val/divisor
                w = np.linalg.solve(u.T@u + .6*np.eye(u.shape[1]), u.T@(y[tr]-center))
                acc, auc, valid = scores(y[va], v@w+center)
                yield dict(block=i, mode=mode, power=power, val_acc=acc, val_auc=auc,
                           labels=valid, merit=(acc+auc)/2)


def compare_pca(x, n, reverse):
    """Pair a dual PCA with the smaller feature-space fit. Allow PC sign flips."""
    train = np.arange(n)
    for simple in ((True, False) if reverse else (False, True)):
        start = process_time()
        if simple:
            recipe = NUSPCA.fit(x[:n])
            raw = recipe.transform(x)
            new_s = process_time()-start
        else:
            ref = [project(z, train, 39)*.05 for z in np.split(x, [281], axis=1)]
            old_s = process_time()-start
    error = 0.
    for a, b in zip(raw, ref, strict=True):
        sign = np.sign(np.sum(a[:n]*b[:n], axis=0))
        error = max(error, float(np.max(np.abs(a - b*sign))))
        np.testing.assert_allclose(a, b*sign, atol=1.e-8, rtol=0.)
    return recipe, raw, new_s, old_s, error


def fit_grid(views, train_y, val_y, seed):
    n = len(train_y)
    center = train_y.mean(0)
    train = [z[:n] for z in views]
    val = [z[n:n+len(val_y)] for z in views]
    target = train_y-center
    for method in ("MSTF", "vMSTF", "ridge"):
        start = process_time()
        if method == "vMSTF":
            stats = AlignedViews(train, target)
        choices = []
        for reg in (.0003, .001):
            if method == "MSTF":
                model = fit_mstf([(train, target)], (reg,)*3, .2,
                                 init="supervised", solver="profiled", seed=seed)
            elif method == "vMSTF":
                model = stats.vmstf((reg,)*2)
            else:
                a = np.hstack(train)
                model = np.linalg.solve(a.T@a + (2*n*reg)*np.eye(a.shape[1]), a.T@target)
            pred = (np.hstack(val)@model if method == "ridge" else model.predict(val))
            acc, auc, _ = scores(val_y, pred+center)
            choices.append(((acc+auc)/2, reg, model, acc, auc))
        _, reg, chosen, acc, auc = max(choices, key=lambda c: c[0])
        elapsed = process_time()-start
        yield dict(method=method, reg=reg, val_acc=acc, val_auc=auc,
                   search_s=elapsed), chosen, center


def experiment(x, y, *, trim=False):
    for i, (tr, va, te) in enumerate(blocks()):
        subset = x[np.r_[tr, va, te]]
        if trim:
            dual = err = None
        else:
            base, raw, sec, dual, err = compare_pca(subset, len(tr), i % 2)
        for mode in (("trim",) if trim else ("raw", "spatial")):
            if mode == "raw":
                recipe, views, prep = base, raw, sec
            else:
                start = process_time()
                recipe = NUSPCA.fit(subset[:len(tr)], mode=mode)
                views = recipe.transform(subset)
                prep = process_time()-start
            frac = [p.variance_fraction for p in recipe.projections]
            test = [z[-len(te):] for z in views]
            for row, model, center in fit_grid([z[:-len(te)] for z in views],
                                               y[tr], y[va], 6901+i):
                q = np.hstack(test)@model if row["method"] == "ridge" else model.predict(test)
                pred = q+center
                acc, auc, valid = scores(y[te], pred)
                vote = pred >= .5
                yield dict(block=i, mode=mode, **row, acc=acc, auc=auc, labels=valid,
                           tp=int((vote & (y[te] == 1)).sum()), fp=int((vote & (y[te] == 0)).sum()),
                           fn=int((~vote & (y[te] == 1)).sum()), view1=frac[0], view2=frac[1],
                           prep_s=prep, raw_dual_s=dual, raw_max_gap=err)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    choices = p.add_mutually_exclusive_group()
    choices.add_argument("--development", action="store_true")
    choices.add_argument("--trim", action="store_true")
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    mat = loadmat(args.folder/"nus-scene.mat")
    X, Y = mat["data"].astype(float), mat["target"].T.astype(float)
    if X.shape != (16404, 634) or Y.shape != (16404, 15) or not np.isin(Y, (0., 1.)).all():
        raise ValueError("Expected the reconstructed NUS-Scene Train population")
    rows = development(X, Y) if args.development else experiment(X, Y, trim=args.trim)
    with args.o.open("w", newline="") as f:
        for j, entry in enumerate(rows):
            if not j:
                writer = csv.DictWriter(f, fieldnames=entry, lineterminator="\n")
                writer.writeheader()
            writer.writerow(entry)
            f.flush()
