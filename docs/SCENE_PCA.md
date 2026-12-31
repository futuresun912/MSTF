# NUS-Scene population, PCA and accuracy

[Population audit](../experiments/scene/scene_audit.py) · [Projection](../experiments/data/nus_pca.py) ·
[Paired experiment](../experiments/scene/scene_pca_study.py) · [Tests](../tests/test_nus_pca.py)

## Which images and tasks enter?

Start with all 17,463 official Train records and [33 binary columns](../results/scene_population.csv).
Retain labels positive on at least 5% of those rows, before excluding any
image. Road (1,039 positives) is the least frequent included label and
valley (817) the most frequent excluded one. The resulting 15 columns
exactly match the existing [task list](../experiments/data/prepare.py). The rule comes from
[SPLIT](https://github.com/futuresun912/SPLIT/blob/master/utils/load_nus_scene.m).
The authors' [MATLAB release](https://github.com/xywang27/MSTF/tree/fbe8359e5d50ac975b83cf25c6bd0770b61521ea)
provides synthetic data and a supplement. We could not verify the original
Scene task list or split IDs.

Keep images with at least one retained label. This leaves 16,404 unique
full descriptor rows. The audit compares **every** entry of the prepared
target and both views with the extracted data in the same order. The
population positive rate across retained tasks is 20.919%. All estimates
are conditional on the eligibility rule, with no official Test rows.

[Table 2](https://doi.org/10.3233/FAIA230561) lists 16,406 rows. If two
images were simply appended and all existing decisions held fixed, the
largest possible change to **full-pool** ACC would be 2/16,406, about
0.0122 percentage points. This bound does not apply to resampling, changing
labels or refitting a model. The two counts alone do not establish that
the populations differ by only two observations.

## What do descriptor widths change?

Use all eight [disjoint blocks](../experiments/scene/scene_refit_study.py) from the previous
study. Each has 1,200 training, 400 validation and 400 test images shared
across tasks. We reuse this benchmark for paired comparisons. Earlier
models have been evaluated on these rows. We have no external confirmation
set. The paper sampled 2,000 examples per task. We separately examined
[task-specific sampling](../experiments/data/nus_tasks.py) in an earlier experiment.

- **Raw** follows Supplement §8. Concatenate CH, CORR and EDH in one view,
  WT and CM in the other, with widths 281 and 353.
- **Trim** follows one possible interpretation of the range 63–224
  in Table 2. Remove the last coordinate of each descriptor in the
  [SPLIT convention](https://github.com/futuresun912/SPLIT/blob/master/utils/load_nus_scene.m)
  to obtain widths 278 and 351. This is a sensitivity check.
- **Spatial** transforms the first view with log(1 + 50 max(x − min, 0)),
  using each column's training minimum. Reshape WT to 16 × 8 and remove
  the mean across the 16 rows per column. Reshape CM to 5 × 5 × 9,
  collecting means and standard deviations over the first grid axis,
  standard deviations of differences along the first axis and means
  of differences along the second axis. Concatenate those fields with
  the WT residuals, standardize on training rows (SD floor 1e−5) and
  apply z / √(1 + z²). This assumes the same column order as the
  [geometry experiment](SCENE_GEOMETRY.md).

Each view uses 39 centered training PCs with one global scale per view
setting the training standard deviation to .05. This preserves relative
PC variances. The [development screen](../results/scene_pca_dev.csv) used additive
ridge with a .6 diagonal shift. It compared raw, robust (log transform
and bounded native second view) and spatial, with partial whitening
exponents 0, ½ or 1. Spatial with no whitening had the highest mean
validation merit (.82881 vs .82385 raw) across all eight blocks. Only
training and validation data entered this screen. Trim was added separately
to check the dimension discrepancy.

For the [raw and spatial](../results/scene_pca.csv) and [trim](../results/scene_pca_trim.csv)
comparisons, each method independently selects a common penalty .0003
or .001 by mean validation ACC and macro AUC. Ties keep .0003.
MSTF uses supervised factor initialization, rank 8 and the profiled
solver. vMSTF uses aligned statistics. Additive ridge uses a 2nλ
diagonal shift on the concatenation. Center the labels by training
prevalence and add it back before the .5 decision. No refitting on
validation rows or supervised feature maps in this table.

| Method | Raw ACC / AUC | Trim ACC / AUC | Spatial ACC / AUC |
|---|---|---|---|
| MSTF | .863688 / .790156 | .863208 / .789312 | .862667 / .794557 |
| vMSTF | .862417 / .790955 | .862583 / .791026 | .862188 / .794534 |
| Ridge | .862375 / .794014 | .862583 / .794161 | .861375 / .797206 |

Trimming changes either tensor model's mean accuracy by less than .0005.
Spatial improves AUC in 6/8 blocks for both tensor fits, while mean ACC
decreases. It remains optional. Neither version reproduces both paper
targets. Additive ridge has the best mean AUC with each representation.
Raw PCA captures 81.99% and 82.54% of the training variance on average.

## Faster PCA and new batches

```python
from experiments.data.nus_pca import NUSPCA

pca = NUSPCA.fit(train_descriptors, mode="raw")
train_views = pca.transform(train_descriptors)
query_views = pca.transform(query_descriptors)
```

The [evaluation script](../experiments/evaluate.py) now uses feature covariance for
both base and mapped NUS inputs when the training row count exceeds
both widths. Use `--gram-pca` for the original sample-space calculation.
The new path solves two 281- and 353-dimensional eigenproblems in place
of two 1,200-dimensional ones. It requires at least 39 numerically
independent centered directions and stores no training images in the map.
Signs of principal axes are arbitrary. The largest absolute raw-coordinate
difference after training-only sign alignment was 1.24e−14 or less.
Degenerate eigenvalues may also allow rotations on other datasets.

Single-thread process CPU includes fitting both raw projections and
transforming 2,000 rows. Timing order alternates between blocks. Median
times were .840 s in sample space and .0815 s in feature space, with
a **10.56× median paired ratio**. Spatial took .258 s. These are
preprocessing times. Count each mode's prep and each raw comparison
once per block. Model search and prediction are separate. The
[compact predictor](COMPACT.md) measures inference costs after projection.

## Where are errors concentrated?

The [error ledger](../results/scene_errors.csv) concerns the earlier **supervised**
[1,600-image refits](SCENE_REFIT.md), evaluated again with joint training
in the [partition study](SCENE_PARTITION.md). Each model made 48,000
decisions for 3,200 test images with 10,236 positive entries. All
block-level confusion and ranking results agree with that archive.
The training-majority rule achieved .83304 ACC.

| Joint model | ACC / macro AUC | False positives | Missed positives | Net errors to remove for Table 3 mean |
|---|---|---:|---:|---:|
| MSTF | .874125 / .828900 | 1,810 | 4,232 | 1,482 |
| vMSTF | .873854 / .830232 | 1,720 | 4,335 | 1,399 |

Water, clouds, lake and sky account for 45.48% and 45.25% of errors.
Neither model detects any of the 197 positive road examples at .5.
As a diagnostic, `scene_audit.decisions(scores, training_rate)` applies
the fitted population prevalence of each task as its threshold. Macro
balanced accuracy (mean over 8 × 15 label-block pairs) rises from
.6380 to .7525 and .6303 to .7523, respectively. Road recall rises to
141/197 and 139/197 but at the cost of 1,315 and 1,286 false positives.
Overall ACC drops to .71600 and .71652. The scores need not be calibrated
probabilities. The default threshold remains .5.

## Reproduction

Follow [NUS.md](NUS.md) for the Train archive and prepared MAT file.
The audit expects the extracted directory and re-runs the supervised
models. The other commands only require the MAT file.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_nus_pca
python -m experiments.scene.scene_audit NUS-WIDE-SCENE data --output rerun
python -m experiments.scene.scene_pca_study data --development -o rerun/dev.csv
python -m experiments.scene.scene_pca_study data -o rerun/pca.csv
python -m experiments.scene.scene_pca_study data --trim -o rerun/trim.csv
```
