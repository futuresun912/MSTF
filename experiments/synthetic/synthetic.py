"""Synthetic support recovery and like-for-like numerical benchmarks."""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.io import loadmat
from scipy.stats import rankdata

from mstf.model import (_groups, _outer, _ridge, _scale, fit_mstf, fit_vmstf)


def generate(seed=0, *, rank=4):
    """Section 7.1.1 with adjustable common latent rank for Figure 3(a)."""
    if not isinstance(rank, (int, np.integer)) or not 1 <= rank <= 20:
        raise ValueError("Expected an integer latent width in [1, 20]")
    rng = np.random.default_rng(seed)
    f = []
    for missing in [[0, 1, 2, 6, 7, 8, 12, 13, 14, 18, 19], [0, 1, 2, 17, 18, 19]]:
        a = rng.uniform(size=20)
        a[missing] = 0
        f.append(a[:, None] * rng.normal(scale=np.sqrt(6), size=(20, rank)))
    w = np.stack([f[0] @ rng.normal(scale=np.sqrt(6), size=(rank, rank)) @ f[1].T
                  for _ in range(5)], axis=-1)
    data = []
    for t in range(5):
        views = [rng.normal(scale=np.sqrt(5), size=(100, 19)) for _ in range(2)]
        design = _outer([np.column_stack((np.ones(100), z)) for z in views])
        y = design @ w[..., t].ravel() + rng.normal(scale=.1, size=100)
        data.append((views, y))
    return data, w


def load(path):
    """Extract the two original vectors from the augmented rank-one tensors."""
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)
    data = []
    for cells, y in zip(raw["X_cell"], raw["y_cell"]):
        x = np.stack(cells)
        np.testing.assert_allclose(x, x[:, :, :1] * x[:, :1, :])
        data.append(([x[:, 1:, 0], x[:, 0, 1:]], y))
    return data, raw["W"].data


def recovery(model, truth):
    w = model.weights()
    true = (np.linalg.norm(truth, axis=-1) > 0).ravel()
    score = np.linalg.norm(w, axis=-1).ravel()
    n = true.sum()
    auc = (rankdata(score)[true].sum() - n * (n + 1) / 2) / (n * (~true).sum())
    # A relative display threshold, separate from the threshold-free rank AUC.
    active = score > score.max() * 1e-4
    tp = (active & true).sum()
    f1 = 2 * tp / (n + active.sum())
    rel = np.linalg.norm(w - truth) / np.linalg.norm(truth)
    return int(active.sum()), f1, auc, rel


def dense_reference(groups, method, steps):
    """Same initialization, loss and scale updates using explicit dense products.

    This independent baseline only handles the two-view synthetic problem.
    Each task has its own rows. It is not a timing of the MATLAB program.
    """
    data, dims = _groups(groups)
    x = [_outer(xs) for xs, _ in data]
    y = [t for _, t in data]
    if method == "vMSTF":
        a = np.ones(np.prod(dims))
        for _ in range(steps):
            coef = []
            for design, target in zip(x, y):
                z = design * a
                lhs = z.T @ z + 2 * len(z) * np.eye(len(a))
                coef.append(np.linalg.solve(lhs, z.T @ target))
            w = a[:, None] * np.hstack(coef)
            a = _scale(w, 1000., 1., 1)
        return w.reshape(*dims, -1)

    rng = np.random.default_rng(0)
    fs = [rng.normal(scale=np.sqrt(2), size=(d, 4)) for d in dims]

    def cores():
        basis = np.kron(*fs)
        return [_ridge(z @ basis, target, .2 * len(z)).reshape(4, 4)
                for z, target in zip(x, y)]

    g = cores()
    for _ in range(steps):
        for v in range(2):
            scale = _scale(fs[v], .1, .1, 2)
            blocks, targets = [], []
            for z, core, target in zip(x, g, y):
                if v == 0:
                    design = z @ np.kron(np.diag(scale), fs[1] @ core.T)
                else:
                    design = z @ np.kron(fs[0] @ core, np.diag(scale))
                    design = design.reshape(len(z), 4, -1).transpose(0, 2, 1)
                blocks.append(design.reshape(len(z), -1) / np.sqrt(len(z)))
                targets.append(target / np.sqrt(len(z)))
            coef = _ridge(np.vstack(blocks), np.vstack(targets), .2)
            fs[v] = scale[:, None] * coef.reshape(dims[v], 4)
        g = cores()
    return np.stack([fs[0] @ h @ fs[1].T for h in g], axis=-1)


def benchmark(data, method, steps=5, repeats=5):
    fit = fit_vmstf if method == "vMSTF" else fit_mstf

    def optimized():
        return fit(data, max_iter=steps, tol=0).weights()

    def dense():
        return dense_reference(data, method, steps)

    a, b = optimized(), dense()
    np.testing.assert_allclose(a, b, atol=1e-6, rtol=1e-7)
    timings = {optimized: [], dense: []}
    for i in range(repeats):
        for func in ((dense, optimized) if i % 2 else (optimized, dense)):
            start = perf_counter()
            func()
            timings[func].append(perf_counter() - start)
    fast, slow = (np.median(timings[f]) for f in (optimized, dense))
    print(f"{method} fixed {steps} steps, max abs diff {np.abs(a-b).max():.3g}, "
          f"optimized {fast:.5f} s, dense {slow:.5f} s, speedup {slow / fast:.2f}x")


def run(data, truth):
    print("True nonzero fibers", np.count_nonzero(np.linalg.norm(truth, axis=-1)))
    for method, fit in [("vMSTF", fit_vmstf), ("MSTF", fit_mstf)]:
        model = fit(data)
        n, f1, auc, rel = recovery(model, truth)
        print(f"{method} iterations {len(model.history)}, objective {model.history[-1]:.6g}, "
              f"detected {n}, support F1 {f1:.5f}, support AUC {auc:.5f}, "
              f"relative error {rel:.6g}")
        benchmark(data, method)
    # Population relative RMSE on independent Gaussian covariates, no target noise.
    # E[xx^T] = diag(1,5,...,5) for each augmented view.
    scale = np.r_[1., np.full(19, np.sqrt(5))]
    weights = np.outer(scale, scale)[:, :, None]
    for r in (2, 3, 4, 5, 6):
        model = fit_mstf(data, ranks=(r, r))
        rmse = np.linalg.norm(weights * (model.weights() - truth))
        print(f"rank {r}, relative population RMSE {rmse / np.linalg.norm(weights * truth):.6g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mat", nargs="?", type=Path, help="Authors' synthetic.mat")
    args = parser.parse_args()
    run(*(load(args.mat) if args.mat else generate()))
