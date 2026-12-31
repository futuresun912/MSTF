"""Training-only rank features and symmetric distances for Scene fusion."""
import numpy as np

from mstf.aligned import deleted_kernel_scores


def ranked_cdf(x, n):
    """Evaluate the midpoint CDF of the first n rows, including ties.

    Sort each column once. Count only training entries at each run of
    equal values, then scatter the same midrank to the entire run.
    """
    if x.ndim != 2 or not 0 < n <= len(x):
        raise ValueError("Expected a matrix with a nonempty training prefix")
    out = np.empty(x.T.shape, dtype=float)
    # Limit temporary arrays to small blocks, one sorted row per feature.
    for start in range(0, len(out), 32):
        block = np.ascontiguousarray(x.T[start:start+32])
        order = block.argsort(axis=1)
        vals = np.take_along_axis(block, order, axis=1)
        # Delimit columns as well as ties. Held-out rows have zero mass.
        first = np.ones(vals.shape, dtype=bool)
        first[:, 1:] = vals[:, 1:] != vals[:, :-1]
        offsets = np.flatnonzero(first)
        weight = np.add.reduceat((order < n).ravel(), offsets)
        # Each completed feature contributes exactly n prior observations.
        below = np.cumsum(weight) - weight - n * (offsets // len(x))
        mid = (2 * below + weight) / (2. * n)
        ranked = mid[first.ravel().cumsum() - 1].reshape(vals.shape)
        np.put_along_axis(out[start:start+32], order, ranked, axis=1)
    return out.T


def symmetric_median(gram):
    """Median of all n² distances from the upper triangle and n zeros."""
    n = len(gram)
    if n <= 1:
        return 0.
    # Streaming row copies avoid a second n x n array and index arrays.
    packed = np.empty(n*(n-1)//2, dtype=gram.dtype)
    offset = 0
    for i in range(n-1):
        width = n-1-i
        packed[offset:offset+width] = gram[i, i+1:]
        offset += width
    # Each off-diagonal distance occurs twice after the n diagonal zeros.
    lo = (max(0, (n*n-1)//2 - n)) // 2
    hi = (n*n//2 - n) // 2
    packed.partition(hi if lo == hi else (lo, hi))
    if n == 2:
        return .5 * packed[0]
    return .5 * (packed[lo] + packed[hi])


def gaussian(z, n):
    """Use only training distances to set the Gaussian bandwidth."""
    z = np.ascontiguousarray(z)
    norm = np.einsum("ij,ij->i", z, z)
    distances = z @ z[:n].T
    distances *= -2.
    distances += norm[:, None]
    distances += norm[:n]
    np.maximum(distances, 0., out=distances)
    train = distances[:n]
    np.fill_diagonal(train, 0.)
    distances *= -1. / max(symmetric_median(train), 1.e-8)
    return np.exp(distances, out=distances)


def fast_views(blocks, train, labels, weights, root_transform):
    """Put train rows first for contiguous blocks, restore input order."""
    n = len(train)
    total = len(blocks[0][0])
    train = np.asarray(train)
    if (train.ndim != 1 or train.dtype.kind not in 'iu' or n < 2
            or np.any(train < 0) or np.any(train >= total)
            or len(np.unique(train)) != n or len(labels) != n):
        raise ValueError("Expected distinct training indices and aligned labels")
    mask = np.ones(total, bool)
    mask[train] = False
    order = np.concatenate([train.astype(np.intp), np.flatnonzero(mask)])
    prefix = np.arange(n)
    outputs = []
    for group, coeffs in zip(blocks, ((1, 1, 1), weights), strict=True):
        if min(coeffs) < 0 or not np.isfinite(sum(coeffs)) or sum(coeffs) <= 0:
            raise ValueError("Use finite nonnegative weights with positive sum")
        mixed = np.zeros((total, n))
        for block, w in zip(group, coeffs, strict=True):
            if w:
                x = block[order]
                for transform, rows in ((ranked_cdf, n), (root_transform, slice(n))):
                    k = gaussian(transform(x, rows), n)
                    if w != 1:
                        k *= w
                    mixed += k
                    del k
        mixed /= 2 * sum(coeffs)
        pred = deleted_kernel_scores(mixed, prefix, labels, 1.)
        result = np.empty_like(pred)
        result[order] = (pred - pred[:n].mean(0)) / pred[:n].std(0).clip(min=1.e-6)
        outputs.append(result)
        del mixed
    return outputs
