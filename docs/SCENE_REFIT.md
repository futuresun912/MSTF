# NUS-Scene after validation

[SceneRefit](../experiments/scene/scene_refit.py) returns two models per method. The first
fits 1,200 images, using another 400 for selecting penalties. The
second keeps those penalties and refits on all 1,600 images. They
share an untouched test set of 400 images. The second model has a
larger training budget. In particular, its improvement cannot be
attributed to a change in the MSTF objective.

## Prediction from raw descriptors

```python
from experiments.scene.scene_refit import SceneRefit

# Train, validation and query IDs must be disjoint.
path = SceneRefit(x_train, y_train, x_val, y_val)
selected, refitted = path.fit_pair("MSTF", seed=6901)
scores = refitted.predict(x_new, batch_size=256)
labels = scores >= .5

# To compare several fits, reuse the same feature calculation per query.
models = {"MSTF": (selected, refitted),
          "vMSTF": path.fit_pair("vMSTF", seed=6901),
          "ridge": path.fit_pair("ridge", seed=6901)}
pairs = path.predict_pairs(models, x_new, batch_size=256)
before, after = pairs["vMSTF"]
```

Use the [634 descriptors](NUS.md) in the order CH, CORR, EDH, WT,
CM, with one row per image. Each target matrix has one column per
binary label. `selection["val_acc"]` and `selection["val_auc"]`
always refer to the **first** model. The refitted model has seen the
validation labels. Neither its validation scores nor its full-fit
predictions on the original training set are held-out estimates.
For new images keep only the predictor you need. Its map retains
transformed descriptors and label-derived arrays.

## Numerical method

[Geometry](SCENE_GEOMETRY.md) defines the representation, output gain,
logistic calibration and regularization grid. This path translates
each log field by its training mean before computing squared distances.
The translation leaves the mathematical kernel unchanged and reduces
cancellation in single-precision products. The log shifts, scaling
constants and kernel widths use the training prefix only. They stay
fixed during the refit. The underlying Gaussian kernels are combined
in their original order and the resulting two matrices are squared
entrywise, once each. The implementation visits the lower block
triangle, with a boundary at the end of the training rows.

For either view, write the regularized kernel of all labeled images as
$K + 0.85 I = LL^T$. The first $n$ rows of the ordering correspond to
the original training images. If $B=L^{-1}$, the leading $n$-by-$n$
block $B_n$ inverts the Cholesky factor for that prefix. This holds
for the larger system as well, so both solutions need just one
factorization and one triangular inversion per view.

The projected precision for an unpenalized intercept is

```math
P_n = B_n^T B_n - vv^T / (\mathbf{1}^T v),\qquad
v = B_n^T B_n \mathbf{1}.
```

Multiply by the target matrix with two triangular products, and
take the squared column norms of $B_n$ for the unprojected diagonal.
This avoids materializing the full precision. For each labeled row
$i$, its deleted kernel ridge score is $Y_i-(P_nY)_i/(P_n)_{ii}$.
Only the kernel ridge step deletes each row's own label. Calibration,
the task-wise offset and the residual tensor fit use the entire
corresponding training set. The validation representation used for
selection is produced exclusively by the prefix solution. The
refitted parameters never enter the selection rule.

## Paired study

[Reproduction script](../experiments/scene/scene_refit_study.py) · [All measurements](../results/scene_refit.csv)
· [Tests](../tests/test_scene_refit.py)

We permute the 16,404 reconstructed rows once with NumPy seed 6901,
take eight consecutive blocks of 2,000 and leave 404 rows unused.
No image appears in two blocks. Earlier experiments on the same
dataset can share images with these blocks. A preliminary compression
screen on seeds 5910–5914 using training and validation only did not
improve mean validation AUC, so we retained the Geometry features.
The paper gives 16,406 rows and uses 39 PCA features per view. Exact
task and split IDs were unavailable. As in Geometry, these supervised
feature experiments differ from that protocol.

We choose hyperparameters separately for each method by the average
of validation ACC and macro AUC. We retain the 0.5 decision threshold
and give tied scores half credit for ROC AUC. Every test label has both
classes. Each method makes 48,000 decisions over 3,200 test images.

| Method | Paper ACC / AUC | Selected, 1,200 | Refit, 1,600 | Refit wins, ACC / AUC |
|---|---|---|---|---|
| MSTF | .905 / .817 | .871688 / .823093 | .874125 / .828900 | 8 / 8 |
| vMSTF | .903 / .809 | .871896 / .823726 | .873854 / .830232 | 6 / 8 |
| Ridge | — | .871813 / .824611 | .873438 / .830429 | 6 / 8 |

MSTF recovered 117 more positives with the same total false positives.
vMSTF recovered 112 more positives with 18 extra false positives.
Both tensor methods exceed the paper AUC means under either training
budget. After refitting, the ACC deficits are 3.09 and 2.91 percentage
points. Ridge benefits too and has the highest mean AUC. This is
evidence for refitting after selection, with little evidence of a
distinct tensor advantage on Scene.

The geometry-only comparison holds both sample sizes fixed and times
building both sets of representations. The scoring comparison evaluates
all three methods at both sizes on batches of 400. Neither includes
file loading, hyperparameter search or model fitting downstream of the
representations. Timing order alternates by block. The table reports
single-thread CPU seconds. Absolute times varied substantially on the
shared host. Both optimizations were faster in all eight comparisons.

| Work | Separate median | Shared median | Separate total | Shared total |
|---|---:|---:|---:|---:|
| Two representations per view | 2.832 | 1.453 | 42.900 | 21.807 |
| Six sets of predictions | 1.470 | .405 | 21.954 | 4.608 |

Maximum absolute feature difference against two separate Cholesky
solves was below 1.37e−13. Separate calls and shared scoring produced
identical scores in this run. Smaller batches can differ slightly due to
single-precision dot products. The solver handles constant training
labels through the unpenalized intercept to prevent calibration from
amplifying roundoff. All labels varied within the NUS training sets.

## How to reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=131072
python -m unittest -v tests.test_scene_refit
python -m experiments.scene.scene_refit_study data -o rerun_scene_refit.csv
python -m experiments.scene.scene_refit_study
```

Prepare the data using [NUS.md](NUS.md). The last command checks
and summarizes the archived CSV. The fit times for a model pair occur
in both rows, and the two representation and scoring times per block
are repeated across methods. Count each shared timing only once.
