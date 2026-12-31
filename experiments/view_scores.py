"""Train-only per-task view scores for six-view tensor experiments."""
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve, solve_triangular

from experiments.evaluate import split
from experiments.data.pack_views import load_view


def loo_ridge(x, train, targets, penalty, width):
    """Fit all labels together with an intercept and leverage correction.

    Keep at most 'width' high-variance training columns. This unsupervised
    feature subset and the penalty stay fixed in the deleted-row formula.
    """
    if penalty <= 0 or width < 1 or len(train) != len(targets) or len(train) < 2:
        raise ValueError("Invalid feature width, training data or penalty")
    if x.shape[1] > width:
        u = x[train]
        sq = u.multiply(u) if sparse.issparse(u) else u**2
        var = np.asarray(sq.mean(0) - np.square(u.mean(0))).ravel()
        x = x[:, np.argsort(-var, kind="stable")[:width]]
    if sparse.issparse(x):
        x = x.toarray()
    # Build the training system in double precision. All labels share X.
    t = x[train].astype(float)
    center = t.mean(0)
    t -= center
    gram = t.T @ t
    gram.flat[::1+len(gram)] += penalty
    factor = cho_factor(gram, lower=True, check_finite=False)
    mean = targets.mean(0)
    w = cho_solve(factor, t.T @ (targets - mean), check_finite=False)
    hat = solve_triangular(factor[0], t.T, lower=True, check_finite=False)
    denom = 1 - 1 / len(train) - np.einsum('ij,ij->j', hat, hat)
    if np.any(denom <= 0):
        raise ArithmeticError("Invalid leverage")
    pred = x @ w + (mean - center @ w)
    pred[train] = targets + (pred[train] - targets) / denom[:, None]
    return pred


def representations(folder, name, seeds, width=512, penalty=2.):
    """Load one raw view at a time across splits."""
    y = np.load(Path(folder) / f'{name}_y.npy').astype(float)
    result = {seed: [] for seed in seeds}
    for v in range(6):
        x = load_view(folder, name, v)
        for seed, xs in result.items():
            tr, _, _ = split(len(y), seed)
            z = loo_ridge(x, tr, y[tr], penalty, width)
            z -= z[tr].mean(0)
            z /= z[tr].std(0).clip(min=1e-6)
            xs.append(z.clip(-5., 5.).astype(np.float32))
        del x
    return result
