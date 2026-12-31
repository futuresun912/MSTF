"""Sample-space MSTF updates for large products of latent widths."""
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from mstf.model import (Model, _capacity, _outer, _penalty, _project, _ridge,
                  _scale, _stop, _views)


def _cross(left, right, skip=None):
    """Row-product kernel, optionally omitting a single view."""
    out = None
    for j, (x, y) in enumerate(zip(left, right)):
        if j == skip:
            continue
        if out is None:
            out = x @ y.T
        else:
            out *= x @ y.T
    return out


@dataclass
class DualModel:
    """A core represented by projected training rows and dual coefficients.

    Each reference group is a list of n_g by r_v projections. Its
    coefficients have one column per task in that group. No training
    labels or raw design matrices are required during prediction.
    """
    dims: tuple
    factors: list
    references: list
    coefficients: list
    history: list
    scales: list

    def predict(self, views, *, batch_size=None):
        xs = _views(views, self.dims)
        n = len(xs[0])
        longest = max(map(len, self.coefficients))
        if batch_size is None:
            batch_size = max(1, 2_000_000 // max(longest, sum(f.shape[1] for f in self.factors)))
        if not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        batch_size = min(n, int(batch_size))
        _capacity(batch_size * longest, "Query kernel")
        out = np.empty((n, sum(a.shape[1] for a in self.coefficients)))
        for start in range(0, n, batch_size):
            sl = slice(start, start + batch_size)
            z = _project([x[sl] for x in xs], self.factors)
            offset = 0
            for ref, a in zip(self.references, self.coefficients):
                end = offset + a.shape[1]
                out[sl, offset:end] = _cross(z, ref) @ a
                offset = end
        return out

    def feature_norms(self):
        """Exact Frobenius norm of each augmented feature's weight slice.

        Includes the constant at index zero of every view. Sums over all
        other features and tasks, without constructing a weight tensor.
        """
        result = [np.zeros(d) for d in self.dims]
        for ref, a in zip(self.references, self.coefficients):
            features = [z @ f.T for z, f in zip(ref, self.factors)]
            tasks = a @ a.T
            for j, x in enumerate(features):
                kernel = _cross(features, features, skip=j)
                kernel *= tasks
                result[j] += np.einsum("ij,ij->j", x, kernel @ x)
        return [np.sqrt(np.maximum(v, 0.)) for v in result]

    def materialize(self, max_entries=10_000_000):
        """Build an ordinary Model only when a dense core fits the limit."""
        p = prod(f.shape[1] for f in self.factors)
        _capacity(p * sum(a.shape[1] for a in self.coefficients), "Core", max_entries)
        blocks = []
        for ref, a in zip(self.references, self.coefficients):
            step = max(1, 2_000_000 // p)
            block = np.zeros((p, a.shape[1]))
            for i in range(0, len(a), step):
                z = _outer([x[i:i+step] for x in ref])
                block += z.T @ a[i:i+step]
            blocks.append(block)
        return Model(self.dims, self.factors, np.hstack(blocks), self.history, self.scales)

    def weights(self, max_entries=10_000_000):
        _capacity(prod(self.dims) * sum(a.shape[1] for a in self.coefficients),
                  "Explicit weights", max_entries)
        return self.materialize(max_entries).weights(max_entries)


def _dual_fit(data, fs, c):
    refs, coeffs = [], []
    value = 0.
    for xs, y in data:
        ref = _project(xs, fs)
        kernel = _cross(ref, ref)
        kernel.flat[::len(y)+1] += 2 * len(y) * c
        try:
            ch = cho_factor(kernel, overwrite_a=True)
            alpha = cho_solve(ch, y, check_finite=False)
        except np.linalg.LinAlgError as exc:
            raise np.linalg.LinAlgError(
                "Ill-conditioned core kernel. Rescale the views or increase the core penalty"
            ) from exc
        # Squared loss plus core ridge penalty at the conditional optimum.
        value += c * np.sum(alpha * y)
        refs.append(ref)
        coeffs.append(alpha)
    return refs, coeffs, value


def _suffixes(ref):
    """suffix[j] contains the product for views strictly after j."""
    suffix = [None] * len(ref)
    for j in range(len(ref)-1, 0, -1):
        k = ref[j] @ ref[j].T
        if suffix[j] is not None:
            k *= suffix[j]
        suffix[j-1] = k
    return suffix


def _sweep(data, fs, refs, coeffs, a, b, k, labels, cache):
    # Hold the old core fixed. Earlier modes already have new factors,
    # while later modes retain their old ones. Never divide by a Gram entry.
    updated = fs.copy()
    prefix = [None] * len(data)
    suffix = [_suffixes(ref) for ref in refs] if cache else None
    for j, f in enumerate(fs):
        scale = _scale(f, a, b, k)
        design = np.empty((len(labels), f.size))
        offset = 0
        for i, ((xs, y), ref, coef) in enumerate(zip(data, refs, coeffs)):
            if cache:
                kernel = suffix[i][j]
                if j:
                    kernel = prefix[i] if kernel is None else prefix[i] * kernel
            else:
                current = [xs[l] @ updated[l] if l < j else ref[l] for l in range(len(fs))]
                kernel = _cross(current, ref, skip=j)
            n, t = y.shape
            weighted = (ref[j][:, :, None] * coef[:, None, :]).reshape(n, -1)
            h = (kernel @ weighted).reshape(n, f.shape[1], t).swapaxes(1, 2)
            block = design[offset:offset+y.size].reshape(n, t, *f.shape)
            np.multiply((xs[j]*scale)[:, None, :, None], h[:, :, None, :], out=block)
            block /= np.sqrt(n)
            offset += y.size
        w = _ridge(design, labels, 2*b)
        del block, design
        updated[j] = scale[:, None] * w.reshape(f.shape)
        if cache and j+1 < len(fs):
            for i, ((xs, _), ref) in enumerate(zip(data, refs)):
                cross = (xs[j] @ updated[j]) @ ref[j].T
                if j:
                    cross *= prefix[i]
                prefix[i] = cross
                suffix[i][j] = None
    return updated


def solve(data, dims, fs, penalties, k, max_iter, tol):
    a, b, c = penalties
    _capacity(max(len(y)**2 for _, y in data), "Dual core Gram", 4_000_000)
    _capacity(sum(len(y) for _, y in data) * sum(f.shape[1] for f in fs),
              "Stored projections", 12_000_000)
    _capacity(sum(y.size for _, y in data) * max(f.size for f in fs),
              "ALS design", 12_000_000)
    cache = sum(len(y)**2 for _, y in data) * len(fs) <= 6_000_000
    labels = np.vstack([y.reshape(-1, 1)/np.sqrt(len(y)) for _, y in data])
    refs, coeffs, _ = _dual_fit(data, fs, c)
    history = []
    for _ in range(max_iter):
        new = _sweep(data, fs, refs, coeffs, a, b, k, labels, cache)
        projections, alpha, value = _dual_fit(data, new, c)
        value += sum(_penalty(f, a, b, k) for f in new)
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite dual objective")
        if history and value > history[-1]:
            break
        fs, refs, coeffs = new, projections, alpha
        history.append(float(value))
        if _stop(history, tol):
            break
    return DualModel(dims, fs, refs, coeffs, history, [_scale(f, a, b, k) for f in fs])
