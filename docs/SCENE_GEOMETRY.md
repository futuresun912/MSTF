# NUS-Scene with texture contrasts and color profiles

The [implementation](../experiments/scene/scene_geometry.py) changes the supervised features
feeding the two tensor models and the linear ridge control. It retains
the [Joint pipeline](SCENE_POOL.md) for the offset, residual fit and
regularization search. Both experiments use all 634 inputs from the
[reconstructed Scene pool](NUS.md). They differ from the paper's
39-coordinate PCA inputs. Gains shared with ridge do not establish a
benefit from tensor interactions.

## Protocol

Draw 2,000 of the 16,404 reconstructed images without replacement for
each seed. The paper lists two more images and does not provide the
original split IDs. Keep all 15 labels for each image in the same
partition of 1,200 training, 400 validation and 400 test images. Each
pipeline uses training labels and descriptors to build features and
validation scores to select downstream penalties. At test time, compute
ACC over 6,000 binary decisions at .5, and average per-label ROC AUC
with half credit for ties. Different seeds may reuse images, including
across development and evaluation. Treat paired changes as descriptive.

## Representation

Use a Gaussian kernel for each transformed block, dividing squared
distances by twice the sum of population variances of the training
columns. This equals the mean squared distance over ordered training
pairs, including self pairs. Follow [the earlier implementation](../experiments/scene/scene_contrast.py)
for bandwidth floors and floating-point precision. To bound a block,
standardize each column on the training prefix with a 1e−5 scale floor
and map each resulting coordinate z to z / sqrt(1 + z²). For a
log block, subtract the per-column training minimum, clip at zero,
multiply by 50, add one and take the natural logarithm.

* **First view.** Give weight .5 to the log block over all 281 columns
  and .125 to its first 208 log columns alone. Average the first 72
  edge coordinates in pairs separated by 36 and give the resulting
  bounded block weight .25. Reshape the 144 color correlogram entries
  to 4 × 36, subtract the average of the four rows, divide by the
  within-image standard deviation of the resulting 144 entries with
  a .001 floor, then bound the block. It gets the remaining .125.
* **Second view.** Average a wavelet texture kernel and a color moment
  kernel. Treat the 128 texture entries as a 16 × 8 array T. Remove
  row means, column means or both, yielding TH₈, H₁₆T and H₁₆TH₈,
  where H denotes a centering matrix. For each of the three contrasts,
  form a second version by dividing by its within-image standard
  deviation with a .001 floor. Give the three pairs equal weight.
* **Color profiles.** Reshape the 225 moments to a 5 × 5 × 9 grid G.
  Across the first spatial dimension form the mean A and standard
  deviation B. Group the eight blocks below as indicated. Each has
  weight 1/8 within the color kernel. All indices start at zero.

| Group | Blocks |
|---|---|
| Selected channels and positions | A with channels 0, 1, 3, 4, 6, 7 and A with positions 0, 1, 4 |
| Shape | A and B |
| Differences | First minus last position along the second spatial axis of G, consecutive position differences of A, standard deviation over the first axis of consecutive first-axis differences of G |
| Reflection | G plus its first-axis reversal |

The layouts are assumptions about these descriptors. We examined channel
relationships on the training partition of development seed 5100.
No query label or external model enters the transformation.

In **separate** mode each texture or color block is bounded and receives
its own Gaussian kernel. In **compact** mode concatenate the two members
of each texture pair, and concatenate the members of each color group.
Bound each resulting block and compute one Gaussian per block, preserving
the total group weight. This reduces the number of second-view Gaussian
matrices from 14 to 7 and changes the similarity. Neither mode requires
an empirical CDF or descriptor sorting.

For each view compare the original kernel with ridge penalty 1 against
its entrywise square with penalty .85. Squaring after summation includes
products between different kernels **within the same view**. With
training statistics fixed, [deleted kernel ridge scores](../mstf/aligned.py)
omit each training target from its own prediction. Validation and test
features use all training rows. Follow the existing procedure for
training-only standardization, logistic calibration, two offset slopes
per task and the [validation search](../experiments/refine.py). As in Joint, all
training rows contribute to calibration.

## Selection

Exploratory comparisons used only training and validation partitions.
Seeds 5100–5106 compared log color and edge variants, texture
normalization and color profiles. Seeds 5110–5116 explored kernel
powers, regularization and logistic offsets on a smaller block set.
The [final screen](../results/scene_geometry_dev.csv) compares 32 configurations
on seeds 5140–5147. Cross separate and compact modes, the two kernel
choices for each view and output gains 1, 1.05, 1.1 and 1.2. Fit one
ridge proxy with input scale .04 and penalty .001. Give ACC four times
the weight of AUC in the mean validation score to prioritize the
remaining accuracy gap. Freeze one common setting before evaluating
the three methods. For each method, retain the original selection by
equal weights on validation ACC and AUC within each evaluation draw.

The highest score was obtained with separate kernels, both views
squared and gain 1.2. Mean validation ACC / AUC was .87423 / .82744.
The same settings in compact mode gave .87413 / .82682. This small
difference does not demonstrate superiority of separate kernels.

## Ten paired comparisons

The [60 measurements](../results/scene_geometry.csv) use seeds 520–529, with the
order of the two pipelines reversed on odd seeds. Each test set has both
positive and negative examples for all 15 labels. The paper's Table 3
reports .905 ACC / .817 AUC for MSTF and .903 / .809 for vMSTF.

| Method | Joint ACC / AUC | Geometry ACC / AUC | Geometry ACC wins / ties | Geometry AUC wins |
|---|---|---|---|---|
| MSTF | .87053 / .81540 | .87188 / .81475 | 9 / 0 | 4 |
| vMSTF | .87080 / .81596 | .87177 / .81507 | 7 / 1 | 4 |
| Ridge | .87025 / .81631 | .87125 / .81632 | 6 / 0 | 5 |

The new configuration increased mean ACC at some cost to ranking for
both tensor models. On these draws, vMSTF cleared its paper AUC, MSTF
fell short of its paper AUC and both missed ACC by over three percentage
points. The absolute changes are small compared with the split-to-split
variation. For instance, the sample SD for Geometry MSTF was .00421
ACC and .00714 AUC. The ridge AUC stayed highest. We keep Joint
available and offer Geometry as an accuracy-oriented option.

Across 60,000 decisions including repeats, MSTF caught 239 additional
positives but produced 158 additional false alarms. The net gain was 81
correct decisions. vMSTF caught 209 more positives with 151 more false
alarms, gaining 58 correct decisions. Choosing the best threshold per
label **on validation data** would have raised mean Geometry validation
ACC from .87125 to .88012 for MSTF and .87123 to .87975 for vMSTF.
This optimistic ceiling applies to the observed validation rankings
only. No such thresholds were used on test data.

The timing includes shared preparation once and all three model
searches. Do not add the selected fit again. It excludes file loading,
sampling, final test scoring and the validation threshold analysis.
Total single-thread CPU time over all draws went from 55.930 to 41.275
seconds (26.2% less). In nine of ten pairs Geometry was faster. The
median of the ten within-pair percentage reductions was 27.0%. The
shared host had substantial timing variation. On seed 526, for example,
total time increased from 1.830 to 6.093 seconds. The separate median
total times across draws were 2.518 seconds for Joint and 3.052 seconds
for Geometry. These measurements do not establish a uniform speedup.

We [repeated all ten pairs](../results/scene_geometry_replay.csv) after factoring
out the reusable prediction parameters. All 60 records matched in
every field except timing. Total time went from 43.374 to 27.151 s
(37.4% less), with medians 3.991 and 2.747 s. Nine pairs were faster.
This is a timing repeat on identical samples and counts only once
in the accuracy results.

## Reproduction

Prepare the Train descriptors and labels as in [NUS.md](NUS.md).
Run from the repository root with one BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=131072
python -m experiments.scene.scene_geometry data --development -o rerun_geometry_dev.csv
python -m experiments.scene.scene_geometry data -o rerun_geometry.csv
python -m experiments.scene.scene_geometry --summary
python -m unittest -v tests.test_scene_geometry
```

The first two commands print the development winner and the paired
summary, respectively. The summary flag checks the archived results.
For an individual split, put training samples first and concatenate
the remaining images in validation, test order.

```python
from experiments.scene.scene_geometry import CHOICE, geometry_views, select_residual, slopes
z = geometry_views(x, y_train)
beta = slopes(z, y_train)
predict, details = select_residual("MSTF", z, beta, y_train, y_val, seed, CHOICE[-1])
scores = predict([view[len(y_train) + len(y_val):] for view in z])
```

The fitted predictor takes pairs of transformed score matrices. The
example computes the input representation for all rows in one call.
It does not retain the kernel map for scoring a later batch of raw
images. Only the training prefix contributes to fitted statistics.


## Reusing a trained model

The [fitted predictor](../experiments/scene/scene_geometry_predict.py) accepts raw descriptors
for later batches. Each input matrix has 634 columns with the same order
as the training files. Training and validation targets are binary
matrices with one column per task. Validation images must be distinct
from training images and final queries.

```python
from experiments.scene.scene_geometry_predict import fit_scene

model = fit_scene(x_train, y_train, x_val, y_val, method="MSTF", seed=520)
scores = model.predict(x_new, batch_size=256)
labels = scores >= .5
```

The method can also be `"vMSTF"` or `"ridge"`. Each view uses one
Cholesky factorization during training. The optional `return_fit=True`
arguments of [deleted_kernel_scores](../mstf/aligned.py) and
[calibrate](../experiments/scene/scene_contrast.py) expose the fitted parameters while
preserving the existing default outputs. Repeated calls to `predict`
reuse feature statistics, bandwidths, kernel coefficients, calibration
parameters and the fitted downstream model. Intermediate query kernel
matrices have at most batch_size × training_count entries. The fitted
map stores transformed training descriptors and label-derived quantities,
so handle it with the same care as the training data. To inspect the
training representation use `model.mapping.training_views`. Transforming
the training rows again applies the full fit to those images.

```sh
python -m unittest -v tests.test_scene_geometry_predict
python -m experiments.scene.scene_geometry_predict data
```

The second command compares the reusable MSTF model to the split-based
reference on seed 520 without reading test labels for scoring or
selection. For all 400 test images, batches of 64, 256 and 400 reproduced
all 6,000 binary decisions at each size. The largest score difference
was below 6.93e−7. CPU times for scoring all 400 images after fitting
were .360, .161 and .168 seconds respectively. These are single runs
on a shared host. Different batch shapes can change float32 rounding.
