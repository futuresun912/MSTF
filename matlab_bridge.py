"""MAT v7 exchange for mstf_fit.m. No task data appears on a command line."""
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat, savemat

from mstf import fit_mstf, fit_vmstf


def cells(values):
    result = np.empty((1, len(values)), dtype=object)
    for i, value in enumerate(values):
        result[0, i] = value
    return result


def run(directory):
    raw = loadmat(directory / "input.mat")
    groups = [(list(row), y) for row, y in zip(raw["views"], raw["targets"].ravel())]
    params = raw["hyp"].ravel()
    if len(params) == 2:
        model = fit_vmstf(groups, params)
    elif len(params) == 4:
        model = fit_mstf(groups, params[:3], params[3])
    else:
        raise ValueError("Expected 2 or 4 hyperparameters")
    shape = [x.shape[1] for x in model.factors] or list(model.dims)
    query = list(raw["query"].ravel())
    out = dict(core=model.core.reshape(*shape, -1), factors=cells(model.factors),
               scales=cells(model.scales), history=model.history,
               predictions=model.predict(query) if query else np.empty((0, 0)))
    savemat(directory / "output.mat", out, oned_as="column")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
