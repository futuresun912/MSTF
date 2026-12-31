# MSTF

[Multiplicative Sparse Tensor Factorization for Multi-View Multi-Task Learning](https://doi.org/10.3233/FAIA230561) · ECAI 2023

Learn interactions across feature views for several prediction tasks.
This independent NumPy/SciPy implementation includes MSTF and vMSTF.

## Quick start

From the repository root, use Python 3.10 or later and run
`python -m pip install -r requirements.txt`.

```python
import numpy as np
from mstf import fit_mstf, fit_vmstf

rng = np.random.default_rng(4)
views = [rng.normal(size=(100, d)) for d in (10, 8)]
targets = views[0][:, :2] * views[1][:, :2]
groups = [(views, targets)]
model = fit_mstf(groups, penalties=(.001,) * 3, ranks=(3, 3), max_iter=20)
query = [rng.normal(size=(12, d)) for d in (10, 8)]
print(model.predict(query).shape)  # (12, 2)
```

Use `fit_vmstf(groups, penalties=(.001, .001))` for vMSTF. Each group can have
its own sample count. Keep view order and column counts consistent.

## Reproduce the experiments

- Faster training for [MSTF](docs/FIT_SPEED.md) and [vMSTF](docs/OPTIMIZATION.md)
- [Wider Yeast features and vMSTF product screening](docs/YEAST_WIDE.md)
- [Yeast interactions and linear controls](docs/YEAST_RESIDUAL.md) and [feature maps](docs/YEAST.md)
- [Kernel memory and timing](docs/KERNEL_SPEED.md) and [lower-cost supervised features](docs/SMOOTHING.md)
- [Emotions selection and refitting](docs/EMOTIONS.md)
- [Scoring shared rows](docs/PERFORMANCE.md) and [streaming sparse predictions](docs/RESTRICTED_PREDICT.md)
- [Synthetic recovery](docs/guide.md#synthetic-evidence) runs with `python -m experiments.synthetic.synthetic`.
- [NUS data preparation](docs/NUS.md) and [PCA evaluation](docs/SCENE_PCA.md) describe the reconstructed benchmark.
- [Learned color features](docs/SCENE_STACK.md) and [faster prediction](docs/SCENE_PACKED.md) are optional extensions. They use supervised inputs, which differ from the paper's PCA setup.
- [Implementation guide](docs/guide.md) and [experiment index](docs/README.md) cover the remaining datasets, solvers and limitations.

## Repository layout

| Location | Contents |
| --- | --- |
| [mstf/](mstf/) | Model API and numerical solvers |
| [experiments/](experiments/) | Dataset preparation, comparisons and benchmarks |
| [results/](results/) | Archived measurements in CSV format |
| [docs/](docs/README.md) | Methods, results and reproduction instructions |
| [matlab/](matlab/) | MATLAB and GNU Octave interface |
| [tests/](tests/) | Numerical and regression tests |

Run `python -m unittest discover -s tests` from the repository root.
For MATLAB or Octave run `addpath(fullfile(pwd, 'matlab')); demo_mstf`.
To use the core package outside the checkout, run `python -m pip install .`.

## Citation

```bibtex
@inproceedings{WangSunNguyenMamitsuka2023,
  author    = {Xinyi Wang and Lu Sun and Canh Hao Nguyen and Hiroshi Mamitsuka},
  title     = {Multiplicative Sparse Tensor Factorization for Multi-View Multi-Task Learning},
  booktitle = {ECAI 2023},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {372},
  pages     = {2560--2567},
  year      = {2023},
  publisher = {IOS Press},
  doi       = {10.3233/FAIA230561}
}
```
