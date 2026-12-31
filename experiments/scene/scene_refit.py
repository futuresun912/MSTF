"""Select on a training prefix, then optionally refit with the validation rows.

All feature statistics remain fixed at the prefix. Two nested kernel
systems per view use a single triangular inverse. See SCENE_REFIT.md.
"""
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky
from scipy.linalg.blas import dtrmm
from scipy.linalg.lapack import dtrtri

from experiments.refine import GRIDS, fit
from experiments.scene.scene_geometry import CHOICE
from experiments.scene.scene_geometry_predict import (_Calibration, _Gaussian, _fields, _pairs,
                                    ScenePredictor)
from experiments.scene.scene_pool import offset, select_residual, slopes


class _CenteredGaussian(_Gaussian):
    """Translate log fields to prevent cancellation in float32 distances."""
    def __init__(self, raw, logarithmic):
        self.origin = None
        super().__init__(raw, logarithmic)
        if logarithmic:
            self.origin = self.train.mean(0)
            self.train -= self.origin
            self.norm = np.einsum("ij,ij->i", self.train, self.train)

    def _transform(self, raw):
        z = super()._transform(raw)
        return z if self.origin is None else z - self.origin


def _freeze(x, n):
    """Fit transformations on training descriptors and append validation rows."""
    fields = []
    for raw, log in _fields(x):
        f = _CenteredGaussian(raw[:n], log)
        tail = f._transform(raw[n:])
        f.train = np.vstack((f.train, tail))
        f.norm = np.einsum('ij,ij->i', f.train, f.train)
        fields.append(f)
    return fields


def _tile(f, start, stop):
    z = f.train[start:stop]
    k = z @ f.train[:stop].T
    k *= -2.
    k += f.norm[start:stop, None]
    k += f.norm[:stop]
    np.maximum(k, 0., out=k)
    k *= -1. / f.width
    return np.exp(k, out=k)


def _grams(fields, n, block=256):
    """Visit the lower block triangle. Keep the two squared Gram matrices."""
    total = len(fields[0].train)
    grams = [np.empty((total, total), dtype=np.float32) for _ in range(2)]
    # Stop exactly at n so no training tile depends on a validation row.
    for first, end in ((0, n), (n, total)):
        for start in range(first, end, block):
            stop = min(start + block, end)
            parts = _pairs(_tile(f, start, stop) for f in fields)
            for gram, k in zip(grams, parts, strict=True):
                np.square(k, out=gram[start:stop, :stop])
                gram[:start, start:stop] = gram[start:stop, :start].T
    for gram in grams:
        np.fill_diagonal(gram, 1.)
    return grams


class NestedRidge:
    """Unpenalized intercept and deleted scores for leading principal systems."""
    def __init__(self, gram, reg=.85):
        if (gram.ndim != 2 or gram.shape[0] != gram.shape[1] or len(gram) < 2
                or not np.isfinite(reg) or reg <= 0 or np.iscomplexobj(gram)):
            raise ValueError("Expected a real square Gram matrix and positive penalty")
        a = np.array(gram, dtype=float, order="F", copy=True)
        a.flat[::len(a)+1] += reg
        factor = cholesky(a, lower=True, overwrite_a=True)
        self.inverse, info = dtrtri(factor, lower=1, overwrite_c=1)
        if info:
            raise np.linalg.LinAlgError("Singular triangular factor")

    def solve(self, y):
        """Only the first len(y) rows enter this fit, including the intercept."""
        n = len(y)
        if (y.ndim != 2 or not y.size or not 2 <= n <= len(self.inverse)
                or np.iscomplexobj(y) or not np.isfinite(y).all()):
            raise ValueError("Invalid prefix targets")
        b = self.inverse[:n, :n]
        rhs = np.column_stack((np.ones(n), y))
        # B = L^-1 is lower triangular, so B.T B is the precision.
        coef = dtrmm(1., b, rhs, lower=1)
        coef = dtrmm(1., b, coef, lower=1, trans_a=1)
        v = coef[:, 0]
        total = v.sum()
        bias = v @ y / total
        alpha = coef[:, 1:] - v[:, None]*bias
        diag = np.einsum("ij,ij->j", b, b) - v*v/total
        if not np.all(diag > 0):
            raise np.linalg.LinAlgError("Nonpositive projected diagonal")
        return y - alpha / diag[:, None], alpha, bias


class _Head:
    def __init__(self, solved, y):
        deleted, self.alpha, self.bias = solved
        # An unpenalized intercept fits a constant target exactly. Suppress
        # roundoff before two standardizations amplify a tiny residue.
        constant = np.all(y == y[0], axis=0)
        if np.any(constant):
            deleted[:, constant] = y[0, constant]
            self.alpha[:, constant] = 0.
            self.bias[constant] = y[0, constant]
        self.calibration = _Calibration(deleted, y)
        self.training = self.calibration(deleted)

    def transform(self, squared):
        return self.calibration(squared @ self.alpha + self.bias)


@dataclass
class _Map:
    fields: list
    maps: list

    @property
    def training_views(self):
        return [h.training for h in self.maps]

    def kernels(self, x):
        if np.iscomplexobj(x) or not len(x):
            raise ValueError("Expected real query descriptors")
        blocks = (f.gram(z) for f, (z, _) in zip(self.fields, _fields(x), strict=True))
        return [np.square(k) for k in _pairs(blocks)]

    def from_kernels(self, kernels):
        return [h.transform(k[:, :len(h.alpha)])
                for h, k in zip(self.maps, kernels, strict=True)]

    def transform(self, x):
        return self.from_kernels(self.kernels(x))


def _refit(method, views, y, seed, row):
    """Rebuild offsets, residual targets and selected model without reselection."""
    mu = y.mean(0)
    sd = y.std(0).clip(min=.1)
    beta = slopes(views, y)
    target = (y-mu)/sd - offset(views, beta)
    model, steps = fit(method, views, target, row["scale"], row["alpha"],
                       row["reg"], seed, cache={})

    def predict(z):
        return mu + CHOICE[-1]*sd*(model(z) + offset(z, beta))

    return predict, steps


def _partition(groups, count):
    """Validate the original task order before converting indices to integers."""
    try:
        groups = tuple(tuple(group) for group in groups)
    except TypeError as e:
        raise ValueError("Supply a sequence of nonempty task groups") from e
    flat = [i for group in groups for i in group]
    if (not all(groups) or len(flat) != count or
            any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in flat)
            or sorted(flat) != list(range(count))):
        raise ValueError("Each task index must appear exactly once in nonempty groups")
    return tuple(tuple(map(int, group)) for group in groups)


def _group_score(parts):
    def predict(views):
        out = np.empty_like(views[0])
        for cols, score in parts:
            out[:, cols] = score([np.take(v, cols, axis=1) for v in views])
        return out
    return predict


class SceneRefit:
    """Share both maps across the downstream models. No test inputs required."""
    def __init__(self, x, y, x_val, y_val):
        if (CHOICE[:3] != (0, 1, 1) or y.ndim != 2 or not y.size or len(y) < 2
                or len(x) != len(y) or not len(x_val) or x.ndim != 2 or x_val.ndim != 2
                or np.iscomplexobj(x) or np.iscomplexobj(x_val)
                or y_val.shape != (len(x_val), y.shape[1])
                or not np.isin(y, (0, 1)).all() or not np.isin(y_val, (0, 1)).all()
                or np.iscomplexobj(y) or np.iscomplexobj(y_val)):
            raise ValueError("Expected aligned Scene descriptors and binary labels")
        n = len(y)
        self.y = np.array(y, float, copy=True)
        self.y_val = np.array(y_val, float, copy=True)
        self.labels = np.vstack((self.y, self.y_val))
        fields = _freeze(np.vstack((x, x_val)), n)
        short = [copy(f) for f in fields]
        for f in short:
            f.train, f.norm = f.train[:n], f.norm[:n]
        self.prefix = _Map(short, [])
        self.full = _Map(fields, [])
        self.selection_views = []
        for gram in _grams(fields, n):
            first, refit = self._solves(gram)
            head = _Head(first, self.y)
            self.prefix.maps.append(head)
            self.selection_views.append(np.vstack((head.training, head.transform(gram[n:, :n]))))
            self.full.maps.append(_Head(refit, self.labels))
        self.beta = slopes(self.selection_views, self.y)

    def _solves(self, gram):
        solver = NestedRidge(gram)
        return solver.solve(self.y), solver.solve(self.labels)

    def _fit_heads(self, method, seed, cols):
        if method not in GRIDS:
            raise ValueError("Expected MSTF, vMSTF or ridge")

        def take(a):
            return a if cols is None else np.take(a, cols, axis=1)

        predict, row = select_residual(method, [take(v) for v in self.selection_views],
                                       take(self.beta), take(self.y), take(self.y_val),
                                       seed, CHOICE[-1])
        final, steps = _refit(method, [take(v) for v in self.full.training_views],
                              take(self.labels), seed, row)
        return ((predict, dict(row, fitted_rows=len(self.y))),
                (final, dict(row, refit_iterations=steps, fitted_rows=len(self.labels))))

    def fit_pair(self, method="MSTF", *, seed=0):
        """Return the selected prefix model and a refit with the same settings."""
        heads = self._fit_heads(method, seed, None)
        return tuple(ScenePredictor(mapping, score, row)
                     for mapping, (score, row) in zip((self.prefix, self.full), heads))

    def fit_partition(self, groups, method="MSTF", *, seed=0):
        """Select and refit independent groups using the same descriptor pass.

        Partition the zero-based task indices exactly once. Each group must
        contain a label with both classes in validation. Only matching label
        features enter a group's residual model. Predictions retain the input
        task order and support predict_pairs alongside the joint model.
        """
        groups = _partition(groups, self.y.shape[1])
        variable = np.any(self.y_val != self.y_val[0], axis=0)
        if any(not variable[list(g)].any() for g in groups):
            raise ValueError("Each group needs a nonconstant validation task for AUC")
        heads = [self._fit_heads(method, seed, g) for g in groups]
        models = []
        for stage, mapping in enumerate((self.prefix, self.full)):
            parts = [(g, pair[stage][0]) for g, pair in zip(groups, heads)]
            rows = [dict(pair[stage][1], tasks=g) for g, pair in zip(groups, heads)]
            models.append(ScenePredictor(mapping, _group_score(parts),
                                         dict(groups=rows, fitted_rows=rows[0]["fitted_rows"])))
        return tuple(models)

    def predict_pairs(self, models, x, *, batch_size=256):
        """Score pairs from fit_pair or fit_partition in one descriptor pass.

        Pass a mapping from names to (selected, refitted) models. Return a
        mapping with the same keys and two score arrays per key.
        """
        if (not models or not len(x) or isinstance(batch_size, bool)
                or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("Expected pairs, queries and a positive integral batch size")
        if any(a.mapping is not self.prefix or b.mapping is not self.full
               for a, b in models.values()):
            raise ValueError("All pairs must come from the same SceneRefit")
        out = {name: ([], []) for name in models}
        batch_size = int(batch_size)
        for i in range(0, len(x), batch_size):
            kernels = self.full.kernels(x[i:i+batch_size])
            z = self.prefix.from_kernels(kernels)
            w = self.full.from_kernels(kernels)
            for name, (a, b) in models.items():
                out[name][0].append(a._score(z))
                out[name][1].append(b._score(w))
        return {k: (np.vstack(a), np.vstack(b)) for k, (a, b) in out.items()}
