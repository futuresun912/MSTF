"""Color-specific deleted scores and optional logistic offsets on NUS-Scene."""
from copy import copy
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logit

from experiments.evaluate import scores
from experiments.refine import GRIDS, fit
from experiments.scene.scene_geometry_predict import ScenePredictor
from experiments.scene.scene_pool import slopes
from experiments.scene.scene_refit import SceneRefit, _CenteredGaussian, _Head, _Map, _tile


def color_blocks(x):
    if (x.ndim != 2 or x.shape[1] != 634 or not len(x)
            or np.iscomplexobj(x) or not np.isfinite(x).all()):
        raise ValueError("Expected a nonempty finite NUS-Scene descriptor matrix")
    return np.asarray(x[:, :64], np.float32), np.asarray(x[:, 64:208], np.float32)


def _extra(raw, n):
    field = _CenteredGaussian(raw[:n], True)
    first = copy(field)
    field.train = np.vstack((field.train, field._transform(raw[n:])))
    field.norm = np.einsum("ij,ij->i", field.train, field.train)
    k = np.empty((len(raw), len(raw)), np.float32)
    for start, end in ((0, n), (n, len(raw))):
        for i in range(start, end, 256):
            j = min(end, i+256)
            np.square(_tile(field, i, j), out=k[i:j, :j])
            k[:i, i:j] = k[i:j, :i].T
    np.fill_diagonal(k, 1.)
    return first, field, k


class _ColorMap:
    def __init__(self, base, extra):
        self.base = base
        self.extra = extra
        a = self._mix(base.training_views, extra.training_views)
        self.center = a.mean(0)
        self.scale = a.std(0).clip(min=1.e-6)

    @staticmethod
    def _mix(base, extra):
        return .5*base[0] + .25*(extra[0] + extra[1])

    def combine(self, base, extra):
        return [(self._mix(base, extra)-self.center)/self.scale, base[1]]

    @property
    def training_views(self):
        return self.combine(self.base.training_views, self.extra.training_views)

    def kernels(self, x):
        blocks = color_blocks(x)
        return self.base.kernels(x), [f.gram(z)**2 for f, z in
                                      zip(self.extra.fields, blocks, strict=True)]

    def from_kernels(self, kernels):
        base = self.base.from_kernels(kernels[0])
        return self.combine(base, self.extra.from_kernels(kernels[1]))

    def transform(self, x):
        return self.from_kernels(self.kernels(x))


@dataclass
class LogisticOffset:
    """Fit one intercept and two slopes per task on training scores only."""
    coef: np.ndarray
    mu: np.ndarray
    sd: np.ndarray

    @staticmethod
    def design(z):
        a, b = z
        return np.stack((np.ones_like(a), a, b), axis=2).transpose(1, 0, 2)

    @classmethod
    def fit(cls, z, y, penalty=100.):
        a = cls.design(z)
        if (y.ndim != 2 or not y.size or a.shape[:2] != y.T.shape
                or not np.isin(y, (0., 1.)).all() or not np.isfinite(a).all()
                or not np.isfinite(penalty) or penalty <= 0):
            raise ValueError("Expected two aligned views, binary labels and a positive penalty")
        mu = y.mean(0)
        coef = np.zeros((len(mu), 3, 1))
        coef[:, 0, 0] = logit(mu.clip(1.e-5, 1.-1.e-5))
        diag = np.diag([1., penalty, penalty])
        rhs = diag @ coef
        b = a.transpose(0, 2, 1)
        for _ in range(12):
            q = expit(a@coef)
            h = b @ (a*(q*(1.-q))) + diag
            grad = b @ (q-y.T[..., None]) + diag@coef - rhs
            step = np.linalg.solve(h, grad)
            coef -= step
            if np.max(np.abs(step)) < 1.e-11:
                break
        return cls(coef, mu, y.std(0).clip(min=.1))

    def __call__(self, z):
        out = expit(self.design(z) @ self.coef)[:, :, 0].T
        return np.where((self.mu == 0.) | (self.mu == 1.), 0., (out-self.mu)/self.sd)


def _train(method, z, y, seed, logistic, validation=None, settings=None):
    mu, sd = y.mean(0), y.std(0).clip(min=.1)
    if logistic:
        anchor = LogisticOffset.fit(z, y)
        gain = 1.15
    else:
        beta = slopes(z, y)

        def anchor(views):
            return views[0]*beta[0] + views[1]*beta[1]
        gain = 1.2
    target = (y-mu)/sd-anchor(z)
    cache = {}
    grid = GRIDS[method] if settings is None else [settings]
    best = None
    for size, alpha, reg in grid:
        model, steps = fit(method, z, target, size, alpha, reg, seed, cache=cache)

        def predict(views, model=model):
            return mu + gain*sd*(anchor(views) + model(views))

        if validation is None:
            return predict, steps
        val, yv = validation
        acc, auc, _ = scores(yv, predict(val))
        if best is None or acc+auc > best[0]:
            best = (acc+auc, predict, dict(scale=size, alpha=alpha, reg=reg,
                                          iterations=steps, val_acc=acc, val_auc=auc))
    return best[1:]


class SceneColor:
    """Train without query rows. Reuse one base map for all settings and controls."""
    def __init__(self, x, y, x_val, y_val):
        blocks = color_blocks(np.vstack((x, x_val)))
        base = self.reference = SceneRefit(x, y, x_val, y_val)
        n = len(y)
        early, final = _Map([], []), _Map([], [])
        sels = []
        for raw in blocks:
            first, field, k = _extra(raw, n)
            a, b = base._solves(k)
            head = _Head(a, base.y)
            early.fields.append(first)
            early.maps.append(head)
            final.fields.append(field)
            final.maps.append(_Head(b, base.labels))
            sels.append(np.vstack((head.training, head.transform(k[n:, :n]))))
        self.prefix = _ColorMap(base.prefix, early)
        self.full = _ColorMap(base.full, final)
        self.selection_views = self.prefix.combine(base.selection_views, sels)
        self.training_views = self.full.training_views

    def fit_pair(self, method="MSTF", *, seed=0, logistic=True):
        """Return the selected prefix predictor and its post-selection refit."""
        base = self.reference
        n = len(base.y)
        train = [v[:n] for v in self.selection_views]
        val = [v[n:] for v in self.selection_views]
        if method not in GRIDS:
            raise ValueError("Use MSTF, vMSTF or ridge")
        pred, row = _train(method, train, base.y, seed, logistic, (val, base.y_val))
        settings = row["scale"], row["alpha"], row["reg"]
        refit, steps = _train(method, self.training_views, base.labels, seed, logistic,
                              settings=settings)
        return (ScenePredictor(self.prefix, pred, dict(row, fitted_rows=n)),
                ScenePredictor(self.full, refit, dict(row, fitted_rows=len(base.labels),
                                                      refit_iterations=steps)))

    def predict_pairs(self, pairs, x, *, batch_size=256):
        """Share descriptor passes across original and color model pairs."""
        if (not pairs or not len(x) or isinstance(batch_size, bool)
                or not isinstance(batch_size, (int, np.integer)) or batch_size < 1):
            raise ValueError("Need model pairs, query rows and positive batch size")
        base = self.reference
        output = {name: ([], []) for name in pairs}
        for a, b in pairs.values():
            if not ((a.mapping is self.prefix and b.mapping is self.full) or
                    (a.mapping is base.prefix and b.mapping is base.full)):
                raise ValueError("Mismatched predictor maps")
        batch_size = int(batch_size)
        for i in range(0, len(x), batch_size):
            k, extra = self.full.kernels(x[i:i+batch_size])
            for j, mapping in enumerate((self.prefix, self.full)):
                z = mapping.base.from_kernels(k)
                c = mapping.combine(z, mapping.extra.from_kernels(extra))
                for name, pair in pairs.items():
                    source = c if pair[j].mapping is mapping else z
                    output[name][j].append(pair[j]._score(source))
        return {name: (np.vstack(p), np.vstack(q)) for name, (p, q) in output.items()}
