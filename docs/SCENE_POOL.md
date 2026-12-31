# NUS-Scene with fitted view weights

This study compares two alternatives to the [contrast pipeline](SCENE_CONTRAST.md).
Both estimate two coefficients per label from training data. The name of
each alternative refers to its development criterion. We report every
method and both criteria on the same ten draws.

## Data and comparison

[Supplement §8](https://github.com/xywang27/MSTF/tree/fbe8359e5d50ac975b83cf25c6bd0770b61521ea) gives two descriptor
families and 2,000 examples per task. The [conference paper](https://doi.org/10.3233/FAIA230561) specifies five
60/20/20 splits and reports MSTF .905 ACC / .817 AUC, vMSTF .903 / .809.
The [reconstructed Scene pool](NUS.md) has 16,404 rows, two fewer than the
paper. We draw 2,000 rows without replacement for each seed and keep all
15 labels on an image in the same partition. Train, validation and test
have 1,200, 400 and 400 rows. The authors' row IDs are unavailable.

The supervised view maps replace the paper's 39-dimensional PCA inputs.
The downstream tensor fits still use the same squared loss as the
previous repository pipeline. All methods select regularization on
validation rows. ACC is the fraction of correct binary decisions over
all 6,000 test entries at a .5 cutoff. AUC is the mean of the 15
per-label ROC AUCs with half credit for ties. Each row can occur in
more than one draw or in development, so interpret the differences
as descriptive. These are additional experiments on the same image pool.

## Pooling

Both pipelines retain the previous Gaussian bandwidth rule, deleted
training kernel predictions, standardized logistic mixture and unit
kernel ridge penalty. Each view produces one score per label. For
label j, collect its two standardized score columns in Z. Fit the
two unconstrained slopes from the n training rows only.

```math
b_j = (Z^\top Z + 0.5nI)^{-1} Z^\top
      \frac{y_j - \mu_j}{\max(0.1, s_j)}.
```

Here μ and s are training means and population standard deviations.
The original offset uses fixed slopes .25 and .25. We instead use
Z b for each label, subtract it from the standardized training target
and add it back to predictions. Reuse the slopes on validation and
test rows with their own two view scores. This adds a small supervised
linear model outside the tensor objective. The final output is the
training mean plus the sum of the offset and fitted residual multiplied
by the floored standard deviation and the stated gain.

- **Joint** keeps the texture and color moment view unchanged. The
  first view retains .25 of the old kernel, gives .50 to a Gaussian
  on shifted log histograms, and .25 to a Gaussian on folded edge
  bins. For each of the first 281 coordinates, subtract the training
  minimum, clip below at zero, then apply log(1 + 50x). For the edge
  block, average bins j and j+36 for j = 1 to 36. This pairing is
  an assumption about orientation bins. The 73rd edge coordinate
  still enters the other components. Feed the 36 averages through
  the bounded transform below. Gain is 1.05.
- **Accuracy** keeps the original first view. For each second-view
  block replace its empirical CDF with a bounded transform, preserving
  block weights. Standardize each coordinate on the training prefix,
  with standard deviations floored at 1e−5, and map each value t to
  t / √(1+t²). This removes second-view column sorting for the CDF.
  Gain is 1.15.

## Selection before test evaluation

Exploration used only training and validation rows on seeds 4700–4705,
4710–4715, 4720–4727 and 4730–4735. We explored logistic and quadratic
offsets, descriptor transformations, slope regularization and final
gains. The separate [48-setting screen](../results/scene_pool_dev.csv) uses eight
new draws 4740–4747. For a common ridge proxy at input scale .04,
it crosses three first-view options (old, Joint blend and a .6/.4
log/edge kernel), two second-view options (old or bounded), two offsets
(fixed or fitted), two proxy penalties (.0003 or .001) and two gains
(1.05 or 1.15).

| Criterion | First / second view | Offset | Penalty | Gain | Validation ACC / AUC |
|---|---|---|---:|---:|---|
| Earlier proxy | Old / old | Fixed | .0003 | 1.05 | .87225 / .81882 |
| Highest mean of ACC and AUC | Blend / old | Fitted | .001 | 1.05 | .87156 / .82274 |
| Highest ACC | Old / bounded | Fitted | .001 | 1.15 | .87256 / .82019 |

Both selected settings are frozen in [scene_pool.py](../experiments/scene/scene_pool.py).
On the paired draws, each method selects from its own [existing
grid](../experiments/refine.py) using mean validation ACC and AUC. This includes
ridge, whose final penalty may differ from the proxy. The earlier
pipeline retains its gain of 1.05 for both tensor methods and 1.10
for ridge. The alternatives use a single gain for all three methods.

## Fresh paired draws

The [90 records](../results/scene_pool.csv) cover seeds 410–419. Wins count strict
improvements over the earlier Contrast implementation for the same
seed. Results are means and sample standard deviations across the ten
draws. All 15 labels contributed to AUC.

| Method | Pipeline | ACC / AUC | Sample SD | ACC / AUC wins over Contrast |
|---|---|---|---|---|
| MSTF | Contrast | 0.87068 / 0.81822 | 0.00505 / 0.00807 | — |
| MSTF | Joint | 0.87162 / 0.82304 | 0.00515 / 0.00827 | 6 / 9 |
| MSTF | Accuracy | 0.87102 / 0.82198 | 0.00521 / 0.00841 | 5 / 9 |
| vMSTF | Contrast | 0.87022 / 0.82131 | 0.00504 / 0.00974 | — |
| vMSTF | Joint | 0.87113 / 0.82407 | 0.00544 / 0.00913 | 7 / 8 |
| vMSTF | Accuracy | 0.87115 / 0.82147 | 0.00506 / 0.00918 | 8 / 5 |
| ridge | Contrast | 0.87110 / 0.82199 | 0.00471 / 0.00914 | — |
| ridge | Joint | 0.87085 / 0.82466 | 0.00492 / 0.00925 | 4 / 9 |
| ridge | Accuracy | 0.87068 / 0.82180 | 0.00563 / 0.00901 | 5 / 5 |

Joint improves mean ACC and AUC for both tensor methods. It clears
the MSTF AUC reference by .00604 and the vMSTF AUC reference by
.01507. The earlier pipeline also clears both AUC references in this
cohort. Joint still misses ACC by 3.34 percentage points for MSTF
and 3.19 for vMSTF. Even the [optimistic per-label threshold
diagnostic](SCENE_CONTRAST.md) on fixed Joint validation rankings
averages only .88077 and .88065. These validation bounds do not
apply to unseen rows or to new representations.

### Contribution of the second stage

Offset alone retains only the two fitted slopes per task and uses
the same gain. Additive removes the interaction terms after fitting
with the model and offsets fixed. The latter control differs from
[retraining under a restricted support](INTERACTIONS.md).

| Method | Pipeline | Offset alone ACC / AUC | Full minus offset | Full minus additive |
|---|---|---|---|---|
| MSTF | Joint | 0.86750 / 0.82135 | +0.004117 / +0.001692 | -0.000083 / -0.000026 |
| MSTF | Accuracy | 0.86797 / 0.81941 | +0.003050 / +0.002571 | +0.000033 / +0.000090 |
| vMSTF | Joint | 0.86750 / 0.82135 | +0.003633 / +0.002724 | -0.000283 / -0.000137 |
| vMSTF | Accuracy | 0.86797 / 0.81941 | +0.003183 / +0.002053 | +0.000167 / -0.000003 |
| ridge | Joint | 0.86750 / 0.82135 | +0.003350 / +0.003308 | +0.000000 / +0.000000 |
| ridge | Accuracy | 0.86797 / 0.81941 | +0.002717 / +0.002389 | +0.000000 / +0.000000 |

The fitted residuals improve over the offset alone. Ridge has the
highest Joint AUC, and removing fitted product terms marginally
improves both tensor models on Joint. Thus this experiment gives
little evidence of predictive gains from cross terms on Scene.

### CPU time

Times are median single-thread process CPU seconds. Each split
rotates pipeline order. Count preparation once, then sum the searches
for MSTF, vMSTF and ridge. Search includes fitting and validation.
All times exclude loading, splitting, the threshold diagnostic and
test scoring. Host load varied over the run.

| Pipeline | View preparation | Preparation plus searches | Faster than Contrast |
|---|---:|---:|---:|
| Contrast | 1.317 | 1.822 | — |
| Joint | 1.389 | 1.816 | 3 |
| Accuracy | 1.079 | 1.506 | 10 |

The Accuracy variant cuts the median total by 17.3% and runs faster
on all ten pairs. Joint adds two first-view kernels. Its median
total is close to Contrast and it runs faster on only three pairs.

## Replay on earlier splits and pooled comparison

After the ten fresh comparisons, we ran Joint without changes on
the 25 permutations from [the previous study](../results/scene_contrast.csv).
The [75 replay records](../results/scene_pool_historical.csv) use seeds 0–4,
60–64, 100–104, 200–204 and 300–304. The baseline is the archived
Contrast row for the same method and seed. The second group below
adds the ten fresh paired draws. Both groups include previously
studied examples. They measure sensitivity to the split and do not
constitute new independent test sets. Timing comparisons use only
the ten same-session pairs above.

| Draws | Model | Contrast ACC / AUC | Joint ACC / AUC | ACC / AUC wins |
|---|---|---|---|---|
| 25 | MSTF | 0.87239 / 0.81619 | 0.87279 / 0.82012 | 14 / 22 |
| 25 | vMSTF | 0.87234 / 0.81880 | 0.87197 / 0.82089 | 7 / 19 |
| 25 | ridge | 0.87223 / 0.81942 | 0.87229 / 0.82141 | 12 / 18 |
| 35 | MSTF | 0.87190 / 0.81677 | 0.87246 / 0.82095 | 20 / 31 |
| 35 | vMSTF | 0.87173 / 0.81952 | 0.87173 / 0.82180 | 14 / 27 |
| 35 | ridge | 0.87191 / 0.82015 | 0.87188 / 0.82234 | 16 / 27 |

MSTF improves AUC on 31 of 35 paired splits and now clears .817
in both cohorts. vMSTF improves AUC on 27. Its lower ACC on the 25
earlier draws offsets the increase on the ten fresh draws, leaving
its pooled mean essentially unchanged. Ridge has the highest pooled
AUC. The pooled ACCs are still below the paper references.

## Reproduce

Use [the NUS preparation instructions](NUS.md) to create
`data/nus-scene.mat`. From the repository root, use separate output
paths. The summary reads the committed fresh and historical records. Unit tests
and the summary do not require the raw data.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v tests.test_scene_pool
python -m experiments.scene.scene_pool --summary
python -m experiments.scene.scene_pool data --development -o rerun_pool_dev.csv
python -m experiments.scene.scene_pool data -o rerun_pool.csv
python -m experiments.scene.scene_pool data --historical -o rerun_pool_historical.csv
```
