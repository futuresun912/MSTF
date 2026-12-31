# Task-wise kernel ridge regularization for NUS-Scene

[SceneRidgePath](../experiments/scene/scene_ridge_path.py) · [Study](../experiments/scene/scene_ridge_study.py) ·
[Tests](../tests/test_scene_ridge_path.py)

The default [SceneRefit](SCENE_REFIT.md) uses one fixed kernel ridge
penalty of .85. It remains the cheaper choice for a single setting.
The optional path searches 25 penalties independently for each view and
task. Reusing eigendecompositions reduced the median paired cost of
building both supervised feature maps by **1.93×** relative to the same
search using repeated Cholesky solves. The extra tuning had little
effect on test accuracy.

## Usage

```python
from experiments.scene.scene_ridge_path import SceneRidgePath

path = SceneRidgePath(x_train, y_train, x_val, y_val)
for view in path.choices:
    print(view.penalties)  # one chosen kernel penalty per task
    print(view.loss.shape)  # (number of candidates, tasks)

fits = {m: path.fit_pair(m, seed=6901) for m in ("MSTF", "vMSTF", "ridge")}
query = path.predict_pairs(fits, x_new)
selected_scores, refit_scores = query["vMSTF"]
```

Use 634 native descriptors per image with the [NUS-Scene block
order](NUS.md). Each target matrix has one binary column per task.
Pass `penalties=[...]` to supply distinct positive values. Both
`fit_partition` and individual predictors' `predict` are supported.

## What is selected?

The regularization grid is .85 × 2^(j/3) for j = −12 to 12, inclusive.
For each of the two squared kernels, minimize the mean squared deleted
prediction error on the 1,200 training rows separately per label. Exact
ties keep the first grid point. For a constant label, an unpenalized
intercept gives zero residuals at every penalty. Validation descriptors
and labels have no role in this choice. As with [the previous feature
maps](SCENE_REFIT.md), descriptor statistics are frozen on training
rows. The label deletion is exact for the ridge fit at each **fixed**
penalty. Penalty selection and logistic calibration use the entire
training set. Training losses after selection are optimistic.

The downstream MSTF, vMSTF and additive ridge models each select their
own settings using the same validation criterion as before. Refit uses
all 1,600 labeled rows with both sets of penalties frozen. The 400 test
images stay out of both steps. The [selected values](../results/scene_ridge_choices.csv)
include 27 of 240 choices at the original .85. Mean training losses
fell from .10413 to .10319 in the first view and from .09898 to .09857
in the second. In three blocks the first-view road label reached the
upper end of the grid.

## One spectrum per view and fitting size

Write the lower-triangle symmetric kernel as K = U diag(d) Uᵀ. Let
a = Uᵀ1 and B = UᵀY. For penalty λ define w = 1/(d + λ), v = U(w ⊙ a)
and s = aᵀ(w ⊙ a). The fitted intercept, dual coefficients and projected
inverse diagonal follow from

```math
b^\top = (w\odot a)^\top B / s,\qquad
A = U\,\mathrm{diag}(w)(B-a b^\top),\qquad
h = (U\odot U)w - (v\odot v)/s .
```

Each deleted residual is A[i,j] / h[i]. The code batches the
matrix products across grid points and tasks and avoids forming each
full inverse. For the selected fit each output column can use a
different w. The full refit computes a new eigensystem after adding
validation rows. Prefix eigenvectors are released before that step.

## Cost and agreement

[Timing records](../results/scene_ridge_speed.csv) · [Test metrics](../results/scene_ridge_scores.csv)

Both implementations form the descriptor transforms and kernel matrices
once per block and reuse them across penalties. The Cholesky reference
solves all labels together at each training penalty and groups labels
with the same selected penalty for the refit. Across eight blocks this
took 400 prefix and 125 full Cholesky factorizations. The spectral path
used 32 eigendecompositions. Timing alternated order by block on a
shared host with single-thread BLAS. The table reports process CPU
seconds. The combined build includes both views, all descriptor and
kernel work, penalty search, calibration and feature construction.
File loading, downstream models and test prediction are excluded.

| Work | Cholesky median | Spectral median | Median paired speedup | Faster blocks |
|---|---:|---:|---:|---:|
| Kernel ridge search and refit | 6.696 | 3.115 | 2.06× | 8/8 |
| Complete feature build | 7.359 | 3.670 | 1.93× | 8/8 |

Summed build times were 65.380 and 30.444 s, respectively. The
spectral implementation trades memory for time. During each timed
solver call we used Python tracemalloc, taking the maximum peak across
views per block. Median traced allocation rose from 22.90 to 58.99
MiB. This excludes the already-built kernels and untraced native
workspaces. Small grids can favor direct Cholesky solves.

All 240 selected kernel penalties and all 24 downstream settings
agreed. The largest absolute discrepancy was below 2.11e−15 for
candidate losses and 5.55e−13 for the calibrated inputs. Iterative
tensor optimization can amplify rounding differences. The maximum
test score discrepancy was 2.43e−6 or less. All 288,000 binary
decisions agreed across three methods and two training sizes, with
3,200 unique test images.

## Does label-wise tuning improve prediction?

We reused [eight disjoint Scene blocks](../experiments/scene/scene_refit_study.py) from the
[fixed-penalty comparison](../results/scene_refit.csv). These paired estimates
cover a reconstructed pool of 16,404 images with supervised features.
The paper lists 16,406 and uses PCA. This comparison does not replicate
the original splits. Each entry below gives mean ACC / macro AUC at
the original .5 decision threshold, counting ties as half for AUC.

| Method | Fitted rows | Fixed .85 | Selected | Wins ACC / AUC out of 8 |
|---|---:|---|---|---|
| MSTF | 1,200 | .871688 / .823093 | .871646 / .822835 | 3 / 3 |
| vMSTF | 1,200 | .871896 / .823726 | .871833 / .823804 | 4 / 6 |
| Ridge | 1,200 | .871813 / .824611 | .871771 / .824757 | 2 / 4 |
| MSTF | 1,600 | .874125 / .828900 | .874042 / .829411 | 4 / 5 |
| vMSTF | 1,600 | .873854 / .830232 | .873938 / .830858 | 4 / 6 |
| Ridge | 1,600 | .873438 / .830429 | .873563 / .830801 | 4 / 5 |

After refitting, vMSTF makes four more correct decisions and MSTF four
fewer out of 48,000 each. All three AUC means rise slightly. vMSTF
leads the tuned ridge control by only .000057 in AUC. Neither tensor
model reaches the [Table 3](https://doi.org/10.3233/FAIA230561)
accuracy targets. These small changes and the higher cost relative to
a fixed penalty favor retaining the existing default.

## Reproduction

Prepare [NUS-Scene](NUS.md) and run from the repository root.
The first study command checks the archived results. The second
creates new CSV files in a fresh output directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=131072
python -m unittest -v tests.test_scene_ridge_path tests.test_scene_refit tests.test_scene_partition
python -m experiments.scene.scene_ridge_study
python -m experiments.scene.scene_ridge_study data --output rerun_path
```
