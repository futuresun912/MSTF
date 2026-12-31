"""One pooled head on 12,800 cross-fitted images. See SCENE_COLOR.md."""
import argparse
from pathlib import Path
from time import process_time

import numpy as np

from experiments.refine import GRIDS
from experiments.scene.scene_color_study import partitions, load, metrics, write
from experiments.scene.scene_crossfit import CrossScene, train_head


def summarize(views, target, query, labels, train_s, transform_s):
    for method in GRIDS:
        start = process_time()
        head = train_head(views, target, method)
        fit_s = process_time()-start
        start = process_time()
        pred = head.predict(query).reshape(labels.shape)
        pred_s = process_time()-start
        for i, (y, p) in enumerate(zip(labels, pred, strict=True)):
            yield dict(block=i, method=method, fitted=len(target), steps=head.steps,
                       train_maps_s=train_s, transform_s=transform_s, fit_s=fit_s,
                       score_s=pred_s, **metrics(y, p))


def run(x, y):
    tr, va, te = partitions()
    ids = np.column_stack((tr, va))
    start = process_time()
    data = CrossScene(x[ids], y[ids])
    train_s = process_time()-start
    start = process_time()
    query = data.transform(x[te.ravel()])
    transform_s = process_time()-start
    yield from summarize(data.views, data.targets, query, y[te], train_s, transform_s)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    write(args.o, run(*load(args.data)))
