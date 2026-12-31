"""Independent checks for analytic deletion, indexing and interaction removal."""
import unittest

import numpy as np

from experiments.refine import additive, fit, kernel_scores, map_views, radial


class RefinementTests(unittest.TestCase):
    def test_deleted_predictions_match_explicit_refits(self):
        rng = np.random.default_rng(9)
        x = rng.normal(size=(17, 8))
        train = np.array([8, 4, 1, 10, 11, 16, 15, 2])
        target = rng.normal(size=(len(train), 3))
        k = radial(x, train, "robust", 1.7)
        penalty = .4
        pred = kernel_scores(k, train, target, penalty)
        for row in range(len(x)):
            keep = train != row
            retained = train[keep]
            n = len(retained)
            # Fit a separate intercept-constrained system for every row.
            a = np.ones((n+1, n+1))
            a[:n, :n] = k[retained][:, keep] + penalty * np.eye(n)
            a[-1, -1] = 0
            b = np.vstack([target[keep], np.zeros((1, target.shape[1]))])
            w = np.linalg.solve(a, b)
            expected = k[row, keep] @ w[:-1] + w[-1]
            np.testing.assert_allclose(pred[row], expected, atol=1e-11)
        # A training point's deleted prediction cannot depend on its label.
        target[2] += 10
        changed = kernel_scores(k, train, target, penalty)
        np.testing.assert_allclose(changed[train[2]], pred[train[2]], atol=1e-11)

    def test_train_only_statistics(self):
        rng = np.random.default_rng(83)
        for name, width in [("yeast", 103), ("nus-scene", 634)]:
            x = rng.normal(size=(50, width))
            yt = rng.integers(0, 2, size=(30, 4)).astype(float)
            train = np.arange(30)
            initial = map_views(name, x, train, yt)
            x[40:] = x[40:] * 15 + 50
            changed = map_views(name, x, train, yt)
            for a, b in zip(initial, changed):
                np.testing.assert_allclose(a[:40], b[:40], atol=1e-11)
                self.assertEqual(a.shape, (50, 4))

    def test_interaction_ablation(self):
        rng = np.random.default_rng(41)
        views = [rng.normal(size=(20, 3)), rng.normal(size=(20, 3))]
        a, b = views
        expected = 2. + 3. * a - b
        reduced = additive(lambda x: 2. + 3. * x[0] - x[1] + x[0] * x[1], views)
        np.testing.assert_allclose(reduced, expected, atol=1e-12)
        predict, _ = fit("ridge", views, expected, .04, None, .001, 0)
        np.testing.assert_allclose(additive(predict, views), predict(views), atol=1e-12)



def benchmark(n=256, repeats=5):
    """Time equivalent LOO kernel predictions, excluding kernel construction."""
    from time import process_time
    from scipy.linalg import cho_factor, cho_solve

    rng = np.random.default_rng(2102)
    train = np.arange(n)
    k = radial(rng.normal(size=(n, 24)), train, "raw", 6.)
    y = rng.integers(0, 2, size=(n, 14)).astype(float)
    reg = 2.

    def explicit():
        out = np.empty_like(y)
        rhs = np.column_stack((y, np.ones(n)))
        for i in train:
            keep = train != i
            gram = k[np.ix_(keep, keep)]
            gram.flat[::n] += reg  # (n-1) columns
            c = cho_factor(gram, check_finite=False)
            solution = cho_solve(c, rhs[keep], check_finite=False)
            beta, v = solution[:, :-1], solution[:, -1]
            b = beta.sum(0) / v.sum()
            out[i] = k[i, keep] @ (beta - v[:, None] * b) + b
        return out

    def analytic():
        return kernel_scores(k, train, y, reg)

    a, b = explicit(), analytic()
    np.testing.assert_allclose(a, b, atol=1e-11, rtol=1e-11)
    timings = {analytic: [], explicit: []}
    for rep in range(repeats):
        for fn in ((analytic, explicit) if rep % 2 else (explicit, analytic)):
            tic = process_time()
            fn()
            timings[fn].append(process_time() - tic)
    fast, slow = (np.median(timings[fn]) for fn in (analytic, explicit))
    print(f"{n} training rows, max difference {np.max(np.abs(a-b)):.3g}, "
          f"analytic {fast:.6f}s, explicit {slow:.6f}s, ratio {slow/fast:.2f}x")


if __name__ == "__main__":
    unittest.main()
