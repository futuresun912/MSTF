"""MAT v7 exchange for mstf_fit.m. No task data appears on a command line."""
from pathlib import Path
import sys
import numpy as np
from scipy.io import loadmat, savemat

from mstf.model import fit_mstf, fit_vmstf


def cells(values):
    result = np.empty((1, len(values)), dtype=object)
    for i, value in enumerate(values):
        result[0, i] = value
    return result


def run(directory):
    raw = loadmat(directory / "input.mat")
    groups = [(list(row), y) for row, y in zip(raw["views"], raw["targets"].ravel())]
    params = raw["hyp"].ravel()
    mode = str(raw["mode"].item()) if "mode" in raw else "default"
    if mode == "restricted":
        from mstf.restricted import RestrictedViews
        if len(groups) != 1 or len(params) not in (2, 4):
            raise ValueError("Use one group and either two or four parameters")
        terms = raw["terms"]
        if (terms.ndim != 2 or terms.shape[1] != len(groups[0][0])
                or terms.dtype.kind not in "iuf" or not np.isfinite(terms).all()
                or (terms < 1).any() or (terms != np.floor(terms)).any()
                or (terms > [x.shape[1]+1 for x in groups[0][0]]).any()):
            raise ValueError("Expected one-based indices of augmented features")
        path = RestrictedViews(*groups[0], terms.astype(np.intp) - 1)
        model = (path.vmstf(params) if len(params) == 2
                 else path.mstf(params[:3], params[3]))
    elif mode == "aligned":
        from mstf.aligned import AlignedViews
        if len(groups) != 1 or len(params) not in (2, 4):
            raise ValueError("Use one group of two aligned views with 2 or 4 parameters")
        cache = AlignedViews(*groups[0])
        model = (cache.vmstf(params) if len(params) == 2
                 else cache.mstf(params[:3], params[3]))
    elif mode == "sparse_start":
        from experiments.synthetic.sparse_start import fit_sparse_start
        if len(params) != 2:
            raise ValueError("sparse_start requires two vMSTF penalties")
        model = fit_sparse_start(groups, params)
    elif mode in ("paired", "balanced", "dual", "profiled", "profiled_dual"):
        if len(params) != 4:
            raise ValueError("This MSTF mode requires three penalties and alpha")
        model = fit_mstf(groups, params[:3], params[3], solver=mode)
    elif mode != "default":
        raise ValueError("Unknown solver mode")
    elif len(params) == 2:
        model = fit_vmstf(groups, params)
    elif len(params) == 4:
        model = fit_mstf(groups, params[:3], params[3])
    else:
        raise ValueError("Expected 2 or 4 hyperparameters")
    # MATLAB linear indexing visits a cell array column by column.
    query = list(raw["query"].ravel(order="F"))
    out = dict(scales=cells(model.scales),
               history=model.history,
               predictions=model.predict(query) if query else np.empty((0, 0)))
    if "want_norms" in raw and raw["want_norms"].item():
        out["feature_norms"] = cells([v[:, None] for v in model.feature_norms()])
    if mode == "restricted":
        out.update(terms=model.terms+1, coefficients=model.core, dims=model.dims)
    else:
        out["factors"] = cells(model.factors)
    if mode in ("dual", "profiled_dual"):
        refs = np.empty((len(model.references), len(model.dims)), dtype=object)
        for i, group in enumerate(model.references):
            for j, projection in enumerate(group):
                refs[i, j] = projection
        out.update(references=refs, coefficients=cells(model.coefficients))
    elif mode != "restricted":
        shape = [x.shape[1] for x in model.factors] or list(model.dims)
        out["core"] = model.core.reshape(*shape, -1)
    savemat(directory / "output.mat", out, oned_as="column")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
