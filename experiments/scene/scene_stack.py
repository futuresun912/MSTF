"""Learn a label-specific color mixture from deleted descriptor scores."""
from dataclasses import dataclass

import numpy as np

from experiments.evaluate import scores
from experiments.refine import GRIDS, fit
from experiments.scene.scene_color import LogisticOffset, SceneColor, color_blocks
from experiments.scene.scene_geometry_predict import ScenePredictor
from experiments.scene.scene_pool import offset, slopes


def _mix(fields, weights):
    a, b, c, d = fields
    return a*weights[0] + c*weights[1] + d*weights[2]


@dataclass(frozen=True)
class Stack:
    """Ridge projection of four score fields into two fixed-width views."""
    weights: np.ndarray
    center: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls, fields, y, penalty):
        """None reproduces the earlier fixed color blend as a control."""
        f = np.asarray(fields)
        if (y.ndim != 2 or not y.size or np.iscomplexobj(y)
                or not np.isin(y, (0, 1)).all() or f.shape != (4, *y.shape)
                or np.iscomplexobj(f) or not np.isfinite(f).all()):
            raise ValueError("Expected four finite score fields matching binary labels")
        if penalty is None:
            w = np.array([.5, .25, .25])[:, None]*np.ones(y.shape[1])
        else:
            if not np.isfinite(penalty) or penalty <= 0:
                raise ValueError("Expected a positive finite penalty or None")
            # Last column is a nuisance predictor for the second view.
            design = f[[0, 2, 3, 1]].transpose(2, 1, 0)
            xt = design.transpose(0, 2, 1)
            target = (y-y.mean(0))/y.std(0).clip(min=.1)
            shift = len(y)*penalty*np.diag([1., 2., 2., .5])
            w = np.linalg.solve(xt@design + shift, xt@target.T[..., None])
            w = w[:, :3, 0].T
        left = _mix(f, w)
        return cls(w, left.mean(0), left.std(0).clip(min=1.e-6))

    def __call__(self, fields):
        return [(_mix(fields, self.weights)-self.center)/self.scale, fields[1]]


def selection_fields(path, x_val):
    """Return four matrices containing deleted training and held-out scores."""
    if len(x_val) != len(path.reference.y_val):
        raise ValueError("Unexpected number of validation rows")
    extra = path.prefix.extra
    held = extra.from_kernels([f.gram(z)**2 for f, z in
                               zip(path.full.extra.fields, color_blocks(x_val), strict=True)])
    return path.reference.selection_views + [np.vstack(pair) for pair in
                                             zip(extra.training_views, held, strict=True)]


def transform_fields(mapping, kernels):
    base, extra = kernels
    return mapping.base.from_kernels(base) + mapping.extra.from_kernels(extra)


@dataclass
class _Mapper:
    source: object
    stack: Stack

    def transform(self, x):
        return self.stack(transform_fields(self.source, self.source.kernels(x)))


def residual(views, y, penalty):
    if penalty is None:
        beta = slopes(views, y)

        def anchor(z):
            return offset(z, beta)
    else:
        anchor = LogisticOffset.fit(views, y, penalty)
    mu, sd = y.mean(0), y.std(0).clip(min=.1)
    return mu, sd, anchor, (y-mu)/sd-anchor(views)


def _train(method, z, y, seed, penalty, gain, validation=None, settings=None):
    mu, sd, anchor, target = residual(z, y, penalty)
    cache, best = {}, None
    for scale, alpha, reg in (GRIDS[method] if settings is None else [settings]):
        head, steps = fit(method, z, target, scale, alpha, reg, seed, cache=cache)

        def predict(views, head=head):
            return mu+gain*sd*(anchor(views)+head(views))

        if validation is None:
            return predict, steps
        val, target_val = validation
        acc, auc, _ = scores(target_val, predict(val))
        if best is None or acc+auc > best[0]:
            best = (acc+auc, predict, dict(scale=scale, alpha=alpha, reg=reg,
                                          iterations=steps, val_acc=acc, val_auc=auc))
    return best[1:]


def train_pair(method, dev, final, y, y_val, seed, recipe):
    """Use the validation prefix to select the head, then refit on the union."""
    penalty, logistic, gain = recipe
    if method not in GRIDS or not np.isfinite(gain) or gain <= 0:
        raise ValueError("Expected MSTF, vMSTF or ridge and a positive finite gain")
    n = len(y)
    first = Stack.fit([v[:n] for v in dev], y, penalty)
    z = first(dev)
    pred, row = _train(method, [v[:n] for v in z], y, seed, logistic, gain,
                       validation=([v[n:] for v in z], y_val))
    labels = np.vstack((y, y_val))
    later = Stack.fit(final, labels, penalty)
    settings = row["scale"], row["alpha"], row["reg"]
    refit, steps = _train(method, later(final), labels, seed, logistic, gain,
                          settings=settings)
    return ((first, pred, dict(row, fitted_rows=n)),
            (later, refit, dict(row, fitted_rows=len(labels), refit_iterations=steps)))


SELECTED = (1., None, 1.1)


class SceneStack:
    """Share fitted descriptor maps across the MSTF, vMSTF and ridge heads."""
    def __init__(self, x, y, x_val, y_val):
        self.path = SceneColor(x, y, x_val, y_val)
        self.dev = selection_fields(self.path, x_val)
        full = self.path.full
        self.final = full.base.training_views + full.extra.training_views

    def fit_pair(self, method="MSTF", *, seed=0, recipe=SELECTED):
        ref = self.path.reference
        pair = train_pair(method, self.dev, self.final, ref.y, ref.y_val, seed, recipe)
        return tuple(ScenePredictor(_Mapper(mapping, stack), pred, row)
                     for mapping, (stack, pred, row) in
                     zip((self.path.prefix, self.path.full), pair, strict=True))
