"""Replicate the support diagnostic across ten draws, no tuning on truth."""
import csv
from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from mstf.model import fit_mstf, fit_vmstf
from experiments.synthetic.synthetic import generate, recovery


def study(seed):
    data, truth = generate(seed)
    # Only known dimensions and the predefined rank grid enter the solver.
    scale = np.r_[1., np.full(19, np.sqrt(5.))]
    weights = np.outer(scale, scale)[:, :, None]
    for r in (0, 2, 3, 4, 5, 6):
        model = fit_mstf(data, ranks=(r, r)) if r else fit_vmstf(data)
        n, f1, auc, rel = recovery(model, truth)
        rmse = np.linalg.norm(weights*(model.weights()-truth))/np.linalg.norm(weights*truth)
        yield [seed, 'MSTF' if r else 'vMSTF', r or '', len(model.history), n, f1, auc, rel, rmse]


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('recovery.csv'))
    args = parser.parse_args()
    with open(args.out, 'w', newline='') as file:
        out = csv.writer(file)
        out.writerow(['seed', 'method', 'rank', 'iterations', 'active', 'support_f1',
                      'support_auc', 'weight_error', 'relative_rmse'])
        for seed in range(10):
            out.writerows(study(seed))
            file.flush()
