"""Per-task kernel ridge regularization paths with exact label deletion."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh

from experiments.scene.scene_refit import NestedRidge, SceneRefit


# 25 penalties, three intervals per octave around the original .85.
GRID = tuple(.85 * 2.**(np.arange(-12, 13)/3.))


def _grid(values):
    p = np.asarray(values)
    if (p.ndim != 1 or not p.size or p.dtype.kind not in "iuf"
            or not np.all(np.isfinite(p) & (p > 0)) or np.unique(p).size != len(p)):
        raise ValueError("Use a vector of distinct positive finite penalties")
    return p.astype(float, copy=True)


@dataclass(frozen=True)
class Choice:
    loss: np.ndarray
    penalties: np.ndarray


def _choose(y, loss, grid):
    # All penalties give the same exact constant predictor in this case.
    loss[:, np.all(y == y[0], axis=0)] = 0.
    if not np.isfinite(loss).all():
        raise np.linalg.LinAlgError("Non-finite leave-one-out error")
    return Choice(loss, grid[loss.argmin(axis=0)])


class _Spectrum:
    """Single-view symmetric solver. The lower triangle defines the kernel."""
    def __init__(self, gram, y):
        k = np.array(gram, dtype=float, order="F", copy=True)
        self.e, self.u = eigh(k, lower=True, driver="evd", overwrite_a=True)
        self.a = self.u.sum(axis=0)
        self.b = self.u.T @ y
        self.y = y

    def _weights(self, penalties):
        shifted = self.e[:, None]+penalties
        if not np.all(shifted > 0):
            raise np.linalg.LinAlgError("Nonpositive shifted eigenvalue")
        w = 1./shifted
        total = (self.a**2) @ w
        v = self.u @ (self.a[:, None]*w)
        diag = (self.u**2) @ w - v*v/total
        if not np.all(diag > 0):
            raise np.linalg.LinAlgError("Nonpositive projected diagonal")
        return w, total, diag

    def choose(self, grid):
        """Compare mean squared deleted errors. No validation targets enter."""
        n, labels = self.y.shape
        loss = np.empty((len(grid), labels))
        # Bound temporaries for a long grid with many output columns.
        step = max(1, 1_000_000//(n*labels))
        for j in range(0, len(grid), step):
            sl = slice(j, j+step)
            w, total, diag = self._weights(grid[sl])
            bias = ((self.a[:, None]*w).T @ self.b)/total[:, None]
            rhs = self.b[:, None, :] - self.a[:, None, None]*bias
            rhs *= w[:, :, None]
            err = (self.u @ rhs.reshape(n, -1)).reshape(n, -1, labels)
            err /= diag[:, :, None]
            loss[sl] = np.einsum("ijk,ijk->jk", err, err)/n
        return _choose(self.y, loss, grid)

    def solve(self, penalties):
        """Single eigenspace with one regularization strength per output."""
        w, total, diag = self._weights(penalties)
        bias = np.einsum("i,ij,ij->j", self.a, w, self.b)/total
        alpha = self.u @ (w*(self.b - self.a[:, None]*bias))
        return self.y - alpha/diag, alpha, bias


def _path(gram, prefix, labels, grid):
    """Spectral search, then refit without changing the chosen penalties."""
    n = len(prefix)
    training = _Spectrum(gram[:n, :n], prefix)
    choice = training.choose(grid)
    first = training.solve(choice.penalties)
    del training
    final = _Spectrum(gram, labels).solve(choice.penalties)
    return choice, first, final


class SceneRidgePath(SceneRefit):
    """SceneRefit with a training-only, label-wise kernel ridge grid.

    Inspect choices[v].loss[penalty_index, task_index] and
    choices[v].penalties[task_index] for each view v. The tensor or ridge
    head still selects its own hyperparameters on the validation set.
    """
    def __init__(self, x, y, x_val, y_val, *, penalties=GRID):
        self.grid = _grid(penalties)
        self.choices = []
        super().__init__(x, y, x_val, y_val)

    def _solves(self, gram):
        choice, first, final = _path(gram, self.y, self.labels, self.grid)
        self.choices.append(choice)
        return first, final
