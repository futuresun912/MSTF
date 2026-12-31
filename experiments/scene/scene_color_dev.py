"""Reproduce the final first-view comparison on development partitions."""
import argparse
from pathlib import Path

import numpy as np

from experiments.evaluate import scores, split
from experiments.refine import fit
from experiments.scene.scene_color import LogisticOffset, color_blocks
from experiments.scene.scene_color_study import DEVELOPMENT, load, write
from experiments.scene.scene_geometry_predict import _fields, _pairs
from experiments.scene.scene_pool import offset, slopes
from experiments.scene.scene_refit import NestedRidge, _CenteredGaussian, _Head


def _scores(k, t):
    k = k**2
    np.fill_diagonal(k, 1.)
    n = len(t)
    head = _Head(NestedRidge(k[:n]).solve(t), t)
    return np.vstack((head.training, head.transform(k[n:])))


def candidates(x, t):
    n = len(t)

    def gram(z, log):
        return _CenteredGaussian(z[:n], log).gram(z)

    hist, edge, color, contrast, *other = [gram(z, log) for z, log in _fields(x)]
    left, right = _pairs(iter((hist, edge, color, contrast, *other)))
    ch, corr = (gram(z, True) for z in color_blocks(x))
    pool = .5*(ch+corr)
    base = _scores(left, t)
    yield "right", _scores(right, t)
    yield "reference", base
    yield "separate", .5*base+.25*(_scores(ch, t)+_scores(corr, t))
    yield "fused", _scores(.5*(left+pool), t)
    yield "color_only", _scores(pool, t)
    yield "concat", _scores(color, t)
    yield "with_corr", _scores(.5*(left+corr), t)
    yield "with_ch", _scores(.5*(left+ch), t)
    yield "with_edges", _scores(.75*pool+.25*edge, t)
    yield "sum_squares", _scores(np.sqrt(.5*left**2+.25*ch**2+.25*corr**2), t)
    yield "light", _scores(.5*color+.25*pool+.25*edge, t)


def compare(views, t, v, seed):
    mu, sd = t.mean(0), t.std(0).clip(min=.1)
    n = len(t)
    for name, left in views.items():
        if name == "right":
            continue
        pair = [left/left[:n].std(0).clip(min=1.e-6), views["right"]]
        train = [z[:n] for z in pair]
        for rule, gain in (("linear", 1.2), ("logistic", 1.15)):
            if rule == "linear":
                init = offset(pair, slopes(pair, t))
            else:
                init = LogisticOffset.fit(train, t)(pair)
            target = (t-mu)/sd-init[:n]
            model, _ = fit("ridge", train, target, .04, None, .001, seed)
            p = mu+gain*sd*(model([z[n:] for z in pair])+init[n:])
            acc, auc, valid = scores(v, p)
            yield dict(seed=seed, recipe=name, offset=rule, gain=gain, val_acc=acc,
                       val_auc=auc, valid=valid, merit=.5*(acc+auc))


def development(x, y):
    for seed in DEVELOPMENT:
        tr, va, _ = split(len(x), seed, 2000)
        views = dict(candidates(x[np.r_[tr, va]].astype(np.float32), y[tr]))
        yield from compare(views, y[tr], y[va], seed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("-o", type=Path, required=True)
    args = p.parse_args()
    write(args.o, development(*load(args.data)))
