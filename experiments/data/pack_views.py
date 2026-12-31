"""Build row-normalized six-view caches for Corel5k and MIRFlickr.

Use the original, unmasked *_six_view.mat files from MVMLC-DATA
https://drive.google.com/drive/folders/1ey17GpSJEYpYchY6Du_AOj5Yzi2Ml7JU
linked from https://github.com/justsmart/V2L .

    python -m experiments.data.pack_views /path/to/downloads corel5k mirflickr

The output defaults to the input directory. Each view is transformed
independently by square root and row L2 normalization. All-zero rows stay
zero. This requires no fitted statistics, labels or cross-row information.
The files store 0-based views in DenseHue, DenseSift, Gist, HSV, RGB, Lab
order, plus a separate samples-by-labels array with the original 0/1 values.
"""
import argparse
import hashlib
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy import sparse
from scipy.io import loadmat


SOURCES = {
    "corel5k": (4999, 260, "21db00c49606193a6ab5c37896761fa8630aa7e2d58a7d55eb4bcde009851eb9"),
    "mirflickr": (25000, 38, "561670f87842b7318e6bb6b4110b839ad222eb526a6e6754aac76397f56a8b73"),
}
WIDTHS = (100, 1000, 512, 4096, 4096, 4096)
DTYPES = {4: "<u2", 6: "<u4", 7: "<f4"}


def load_view(folder, name, i):
    """Read one float32, samples-by-features view as dense or CSR."""
    path = Path(folder) / f"{name}_{i}.npz"
    with np.load(path, allow_pickle=False) as cache:
        if "dense" in cache:
            return cache["dense"]
    return sparse.load_npz(path).tocsr()


def _check(path, digest):
    sha = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            sha.update(chunk)
    if sha.hexdigest() != digest:
        raise ValueError(f"{path} is not the pinned, unmasked six-view file")


class _CellReader:
    """Bounded zlib stream for the pinned MAT-v5 X cell, never arbitrary MAT.

    scipy.io.loadmat materializes every cell at once. For these two verified
    little-endian files X exceeds 1 GB on MIRFlickr. Decode its columns in
    blocks and use loadmat only for the separate label matrix.
    """

    def __init__(self, src):
        self.src = src
        src.seek(128)
        _, size = struct.unpack("<II", src.read(8))
        src.seek(size, 1)  # features, the preceding compressed variable
        tag, self.remaining = struct.unpack("<II", src.read(8))
        if tag != 15:
            raise ValueError("Expected compressed X")
        self.z = zlib.decompressobj()
        self.buffer = b""
        if self.read(48)[44:] != b"X\x00\x00\x00":
            raise ValueError("Unexpected variable order")

    def read(self, size):
        out = bytearray()
        while len(out) < size:
            if not self.buffer:
                self.buffer = self.src.read(min(self.remaining, 65536))
                self.remaining -= len(self.buffer)
                if not self.buffer:
                    raise EOFError("Truncated X")
            out.extend(self.z.decompress(self.buffer, size - len(out)))
            self.buffer = self.z.unconsumed_tail
        return out

    def blocks(self, rows, cols):
        header = struct.unpack("<14I", self.read(56))
        dtype = np.dtype(DTYPES[header[12]])
        size = rows * cols * dtype.itemsize
        if header[0] != 14 or header[8:10] != (rows, cols) or header[13] != size:
            raise ValueError("Unexpected view dimensions")
        for start in range(0, cols, 64):
            width = min(64, cols - start)
            buf = self.read(rows * width * dtype.itemsize)
            yield np.frombuffer(buf, dtype).reshape((rows, width), order="F")
        self.read((-size) % 8)


def _pack_view(stream, rows, i, path):
    width = WIDTHS[i]
    totals = np.zeros(rows, dtype=np.float64)
    blocks = []
    for raw in stream.blocks(rows, width):
        if not np.isfinite(raw).all() or np.min(raw) < 0:
            raise ValueError("Expected finite nonnegative descriptors")
        totals += raw.sum(axis=1, dtype=np.float64)
        if i == 2:  # Gist is dense
            block = np.sqrt(raw, dtype=np.float32)
        else:
            block = sparse.csc_matrix(raw, dtype=np.float32)
            np.sqrt(block.data, out=block.data)
        blocks.append(block)
    totals[totals == 0] = 1
    scale = (1 / np.sqrt(totals)).astype(np.float32)
    for block in blocks:
        if i == 2:
            block *= scale[:, None]
        else:
            block.data *= scale[block.indices]
    if i == 2:
        np.savez(path, dense=np.hstack(blocks))
    else:
        x = sparse.hstack(blocks, format="csc")
        blocks.clear()
        sparse.save_npz(path, x, compressed=True)


def _verify(folder, name, i, rows):
    x = load_view(folder, name, i)
    if x.shape != (rows, WIDTHS[i]) or x.dtype != np.float32:
        raise ValueError("Incorrect cache shape or type")
    for start in range(0, rows, 1024):
        b = x[start:start + 1024]
        sq = b.multiply(b) if sparse.issparse(b) else b * b
        norm2 = np.asarray(sq.sum(axis=1)).ravel()
        if not np.all((norm2 == 0) | np.isclose(norm2, 1, atol=2e-6)):
            raise ValueError("Incorrect row normalization")
    print(name, i, x.shape, x.dtype, type(x).__name__, flush=True)


def pack(source, name, output=None):
    source = Path(source)
    output = source if output is None else Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rows, tasks, digest = SOURCES[name]
    path = source / f"{name}_six_view.mat"
    _check(path, digest)
    y = loadmat(path, variable_names=["label"])["label"]
    if y.shape != (rows, tasks) or not np.isin(y, [0, 1]).all():
        raise ValueError("Expected binary sample-by-task targets")
    np.save(output / f"{name}_y.npy", y)
    with path.open("rb") as src:
        stream = _CellReader(src)
        for i in range(len(WIDTHS)):
            _pack_view(stream, rows, i, output / f"{name}_{i}.npz")
            _verify(output, name, i, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path)
    parser.add_argument("names", nargs="+", choices=list(SOURCES))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    for dataset in args.names:
        pack(args.source, dataset, args.output)
