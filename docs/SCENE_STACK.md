# Task-specific color mixtures on NUS-Scene

[Estimator](../experiments/scene/scene_stack.py) · [Study](../experiments/scene/scene_stack_study.py) · [Tests](../tests/test_scene_stack.py)

On eight paired blocks the refitted vMSTF mean AUC rises from .826694
to .828118. It makes 13 more errors in 48,000 decisions. This optional
feature map leaves the earlier classification pipeline unchanged.

## Use a fitted predictor

```python
from experiments.scene.scene_stack import SceneStack

# Raw CH, CORR, EDH, WT and CM columns in the order used by prepare.py.
# Keep all 15 labels for an image in the same partition.
stack = SceneStack(x_train, y_train, x_valid, y_valid)
selected, refitted = stack.fit_pair("MSTF", seed=11901)
scores = refitted.predict(x_new, batch_size=400)
predictions = scores >= .5
```

Choose `"vMSTF"` or `"ridge"` to reuse the same descriptor maps.
The first predictor uses training rows and the second also fits the
validation rows. Neither should be scored on the data used to select it.
The internal maps retain transformed training descriptors and label
information. Scores are real-valued and may lie outside [0, 1].

## Which features change?

The [previous model](SCENE_COLOR.md) gives the same weight to each
color descriptor across all tasks. Here the three first-view coefficients
can differ by task. The inputs are the same four supervised kernel ridge
scores. Training rows use label deletion for each kernel fit, followed
by the existing training-set calibration. The mixing step uses all
training labels. This uses the same images and kernel solves as the earlier estimator.

For each task, collect four calibrated score columns into a matrix Z.
The columns are the joint histogram and edge score, the histogram score,
the correlogram score and the texture and color moment score, in that order.
Standardize the training label vector t, flooring its scale at .1. Solve

```math
w = (Z^\top Z + n\rho\,\mathrm{diag}(1,2,2,0.5))^{-1} Z^\top t .
```

The last column adjusts the first three coefficients for information
already represented in the second view. The first view uses only the
first three columns and their weights. Its training mean and standard
deviation define the final standardization, with a scale floor of 1e−6.
The second view stays unchanged. The implementation batches the 15
four-dimensional linear systems. Each tensor model still uses two
15-column inputs, the [same residual fitting procedure](SCENE_POOL.md)
and the [same downstream validation grids](../experiments/refine.py).

## Selection and test isolation

Use the [existing eight blocks](../experiments/scene/scene_color_study.py). Each contains
1,200 training, 400 validation and 400 test images. Across these
blocks all 16,000 IDs are distinct. The 3,200 test images have already
appeared in earlier results. This paired comparison on the reconstructed
16,404-image pool provides internal evidence only. The paper used PCA
and lists 16,406 images. Its exact split IDs remain unavailable.

The [development screen](../results/scene_stack_dev.csv) uses training and
validation rows from blocks 0–3. All test labels are excluded.
A preliminary look at the first three validation blocks compared
proxy penalties .001 and .003. The final proxy uses ridge with scale
.04 and penalty .001. The screen crosses five mixtures (fixed or
ρ ∈ {.02, .1, .3, 1}), three offsets (linear or logistic with penalty
30 or 100) and four gains (1, 1.1, 1.15, 1.2). Rank settings by the
mean of (3 ACC + AUC)/4 to prioritize accuracy. Freeze each winner
before scoring the tensor models on any test labels.

| Mixture | Offset | Gain | Proxy validation ACC / AUC |
|---|---|---:|---:|
| Earlier recipe, fixed | Logistic, 100 | 1.15 | .875500 / .826085 |
| Fixed winner | Linear | 1.2 | .876042 / .826791 |
| Learned winner, ρ = 1 | Linear | 1.1 | .876583 / .826827 |

For each block and model, select the downstream settings by mean
validation ACC and macro AUC. Refit on all 1,600 rows without
reselecting. The descriptor transformations stay fixed at the training
prefix. Kernel ridge coefficients, calibration, mixture weights,
offsets and downstream parameters are refit. Blocks 4–7 participate
only in their own downstream selection. The fixed and learned recipes
differ in both gain and mixing, and have different search sizes.

## Test results

Mean ACC at .5 and macro ROC AUC over the eight matched blocks.
The earlier logistic results come from the [original archive](../results/scene_color.csv).
Both linear variants were [fitted again](../results/scene_stack.csv).

| Fitted images | Head | Earlier logistic | Fixed linear | Learned linear |
|---:|---|---:|---:|---:|
| 1,200 | MSTF | 0.873667 / 0.820342 | 0.873333 / 0.820477 | 0.873375 / 0.819308 |
| 1,200 | vMSTF | 0.873792 / 0.819778 | 0.873688 / 0.819910 | 0.874104 / 0.821089 |
| 1,200 | ridge | 0.873125 / 0.822034 | 0.873292 / 0.821520 | 0.873646 / 0.822305 |
| 1,600 | MSTF | 0.875750 / 0.826630 | 0.875500 / 0.828042 | 0.875208 / 0.826828 |
| 1,600 | vMSTF | 0.875563 / 0.826694 | 0.875646 / 0.827560 | 0.875292 / 0.828118 |
| 1,600 | ridge | 0.875667 / 0.828420 | 0.875667 / 0.828526 | 0.875479 / 0.829166 |

Refit changes below are learned minus control. Intervals are descriptive
95% percentiles from 20,000 paired resamples of eight blocks, using seed
12018. They omit uncertainty from shared development and repeated use
of this population. There is no multiplicity correction.

| Head | Control | Net correct out of 48,000 | Δ ACC [95% interval] | Δ AUC [95% interval] |
|---|---|---:|---:|---:|
| MSTF | logistic | -26 | -0.000542 [-0.001083, +0.000063] | +0.000198 [-0.001980, +0.002103] |
| MSTF | fixed | -14 | -0.000292 [-0.000771, +0.000125] | -0.001214 [-0.003294, +0.000517] |
| vMSTF | logistic | -13 | -0.000271 [-0.001021, +0.000354] | +0.001423 [+0.000649, +0.002280] |
| vMSTF | fixed | -17 | -0.000354 [-0.001021, +0.000312] | +0.000558 [+0.000215, +0.000979] |
| ridge | logistic | -9 | -0.000187 [-0.000833, +0.000313] | +0.000746 [+0.000084, +0.001508] |
| ridge | fixed | -9 | -0.000187 [-0.000875, +0.000500] | +0.000640 [+0.000330, +0.000955] |

At 1,200 training images, learned vMSTF makes 15 fewer mistakes than
its earlier logistic version. The ACC change of +.000312 has a paired
interval of [−.000854, +.001312]. Mean AUC rises by .001312
[+.000254, +.002257]. MSTF declines on both measures.

At 1,600 images, learned vMSTF improves AUC on 7/8 blocks compared
with logistic and all eight compared with fixed linear. Even on blocks
4–7 alone the corresponding mean gains are .001458 and .000284.
However, the accuracy improvements seen in validation do not carry
over to the refits. All six refit accuracy intervals include zero.
The refitted ridge control has the highest AUC and shows a similar
benefit from learned weights. These results support a ranking option
for vMSTF, with little evidence for a tensor-specific gain. Keep the
original color options available for classification. Both tensor models
still miss the [paper](https://doi.org/10.3233/FAIA230561) ACC targets
of .905 and .903.

## Reproduce

Use the [NUS-Scene preparation steps](NUS.md). The first two commands
after the thread limits require no image data. The full run rebuilds
all four score fields from the MAT file. Test descriptors can be
transformed ahead of model selection because the score maps need no
test labels or fitted test statistics.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_stack
python -m experiments.scene.scene_stack_study --summary
python -m experiments.scene.scene_stack_study data --output rerun
```

The archived run reused freshly fitted descriptor maps shared with the
prediction benchmark. Only aggregate measurements are included. In the
CSV, a blank mixing penalty denotes the fixed mixture, and a blank
logistic penalty denotes the linear offset. The repeated `pair_s` is
process CPU time for fitting, validating and refitting the downstream
pair once, including both mixtures for the training and refit stages.
It excludes the shared kernel calculations and final query scoring.
The host was under load. No overall speed comparison follows from these
times.
