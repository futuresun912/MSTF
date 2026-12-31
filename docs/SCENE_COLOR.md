# NUS-Scene with separate color regressions and cross-fitted views

[Color models](../experiments/scene/scene_color.py) · [Cross-fitted features](../experiments/scene/scene_crossfit.py) ·
[Paired summary](../results/scene_color_summary.csv) · [Tests](../tests/test_scene_color.py)

Separate color fits improved mean ACC on this evaluation, with small
changes in AUC. Training on more examples helped more. At 12,800
labeled images, the pooled MSTF fit reached **.88294 ACC / .85418
macro AUC**. This required eight times as many labeled rows as a
single refit. The [paper](https://doi.org/10.3233/FAIA230561) used
PCA and reported .905 / .817 for MSTF and .903 / .809 for vMSTF.
We still fall short of both accuracy targets. The supervised input
maps and the high-budget experiment extend the original protocol.

## Train one model

```python
from experiments.scene.scene_color import SceneColor

# Raw descriptors in CH, CORR, EDH, WT, CM order.
# Train and validation sets contain different images.
path = SceneColor(x_train, y_train, x_val, y_val)
models = {
    "reference": path.reference.fit_pair("MSTF", seed=11901),
    "color": path.fit_pair("MSTF", seed=11901, logistic=False),
    "logistic": path.fit_pair("MSTF", seed=11901),
}
scores = path.predict_pairs(models, x_new, batch_size=400)
before, after = scores["logistic"]
labels = after >= .5
# Keep one fitted model if the controls are no longer needed.
refitted = models["logistic"][1]
single_batch = refitted.predict(x_new)
```

Each pair contains a model selected on validation and a second model
refitted on training plus validation rows, with settings held fixed.
The refitted model cannot be evaluated on validation rows. The mapping
retains training-derived arrays. Only aggregate measurements are archived.

### What changed?

1. **Reference** is the [previous supervised fit](SCENE_REFIT.md).
   It produces two 15-column views with training-only descriptor statistics,
   kernel ridge deletion for training scores and training-set calibration.
2. **Color** fits two additional kernel ridge regressions with an intercept,
   one for the 64 histogram coordinates and one for the 144 correlogram
   coordinates. Both use the same shifted log transform, squared Gaussian
   kernel, penalty .85 and calibration as the original histogram view.
   The first view becomes a standardized sum of half the original view
   and one quarter of each extra score matrix, in matching task order.
   The second view, two fitted linear slopes per label, residual objective
   and output gain 1.2 are unchanged. Independent fits cost two extra
   kernel systems, even when the final feature widths are unchanged.
3. **Logistic** adds a task-wise offset learned on those same two score
   columns. Fit one intercept and two slopes with summed logistic loss,
   a quadratic penalty of strength 100 on the slopes and strength 1 on
   departure from the training log odds for the intercept. Each penalty
   includes a factor 1/2. Newton systems are 3 × 3 and batched over
   labels. Subtract the fitted probabilities in standardized target
   units, train the same residual model, then restore the offset. Use
   gain 1.15 about the training prevalence. This comparison changes both
   the link and gain. Final scores can extend beyond [0, 1].

All three methods select downstream settings from the same
[grid](../experiments/refine.py) by mean validation ACC and macro AUC. ACC uses .5,
AUC gives half credit for ties. The logistic recipe is the development
winner and the linear color recipe is a separate ablation.

## Selection and test isolation

[Development script](../experiments/scene/scene_color_dev.py) · [120 validation rows](../results/scene_color_dev.csv)

Exploration on seeds 11800–11805 considered row and patch summaries of
WT and CM and alternative color and edge regressions. Among these, adding
histogram or correlogram scores was promising. A further ridge screen
varied the logistic penalty (5, 20, 50, 100), gain (.95 through 1.25)
and downstream ridge penalty (.0001, .0003, .001). The archived final
comparison evaluated ten color recipes and two offset/gain pairs at
ridge scale .04 and penalty .001. Separate fits with the logistic
offset gave the highest mean validation merit (.84804), followed by
the same fits with the linear offset (.84795). This archive covers the
final screen. Earlier exploratory settings are not confirmation results.

The [partition code](../experiments/scene/scene_color_study.py) excludes the union of all
pilot training and validation IDs from the final test draw. With seed
11901, sample 3,200 eligible test images and split them into eight
400-image blocks. Randomly partition 12,800 of the remaining images into
eight training blocks. Each has a 1,200-row training prefix and 400
validation rows. All 15 labels stay with the same image. The single-model
study pairs each training block with exactly one test block. All 16,000
IDs are distinct. Earlier studies have used the same [16,404-image
pool](SCENE_PCA.md), so this is a new internal comparison. The original
16,406-image list and split IDs are still unavailable.

## Single-model results

[All 144 measurements](../results/scene_color.csv) · [Paired differences](../results/scene_color_summary.csv)

| Fitted images | Method | Reference ACC / AUC | Color ACC / AUC | Logistic ACC / AUC |
|---:|---|---|---|---|
| 1,200 | MSTF | .872604 / .820252 | .873333 / .820477 | .873667 / .820342 |
| 1,200 | vMSTF | .873292 / .820368 | .873688 / .819910 | .873792 / .819778 |
| 1,200 | Ridge | .873500 / .821119 | .873292 / .821520 | .873125 / .822034 |
| 1,600 | MSTF | .875083 / .827542 | .875500 / .828042 | .875750 / .826630 |
| 1,600 | vMSTF | .874896 / .827238 | .875646 / .827560 | .875563 / .826694 |
| 1,600 | Ridge | .875438 / .828395 | .875667 / .828526 | .875667 / .828420 |

At 1,600 images the logistic recipe saved 32 errors out of 48,000 for
each tensor model, but reduced mean AUC. The linear color variant
saved 20 and 36 errors with slightly better AUC. Each of the four
paired 95% intervals for the ACC changes spans zero. These are
descriptive percentile intervals from 20,000 resamples of the eight
paired blocks with seed 11902. They do not adjust for multiple
comparisons. Small effects and the limited block count warrant caution.

## Additional training data

[All budgets](../results/scene_budgets.csv) · [Cross-fitting script](../experiments/scene/scene_crossfit_study.py) ·
[One joint model per method](../results/scene_crossfit.csv)

For each test block start with its matched training block and add
consecutive blocks cyclically. Average the raw refitted scores before
applying any threshold. Each member uses only its own labels and
validation decisions. At eight members every test block uses the same
training set. Report the mean over eight test blocks, so macro AUC
is a mean of within-block AUCs. Larger-budget fits share training
blocks and cannot be treated as independent repetitions.

| Fitted images | Strategy | MSTF ACC / AUC | vMSTF ACC / AUC | Ridge ACC / AUC |
|---:|---|---|---|---|
| 1,600 | One color model | .875500 / .828042 | .875646 / .827560 | .875667 / .828526 |
| 3,200 | Two color models | .879938 / .839709 | .879583 / .840260 | .878875 / .839983 |
| 6,400 | Four color models | .881396 / .848734 | .881104 / .848737 | .880333 / .848213 |
| 12,800 | Eight reference models | .881604 / .851481 | .880875 / .851524 | .880687 / .851707 |
| 12,800 | Eight color models | .882167 / .852078 | .881688 / .852616 | .880354 / .851535 |
| 12,800 | Cross-fitted color views | .882938 / .854180 | .882917 / .854187 | .882875 / .854312 |

### Fit one downstream model using the eight maps

```python
from experiments.scene.scene_crossfit import CrossScene

# Each image belongs to exactly one block. Keep test rows separate.
# x_blocks is (8, 1600, 634), y_blocks is (8, 1600, 15).
data = CrossScene(x_blocks, y_blocks, batch_size=400)
views = data.transform(x_new)
predicted = {m: data.fit(m).predict(views) for m in ("MSTF", "vMSTF", "ridge")}
```

This is an exploratory follow-up on the same test blocks. During
training, each row receives the average of the view scores from the
seven maps that **never saw its block**. Each map learns descriptor
statistics using the first 75% of its own block, then fits its kernel
regressions on that entire block. At inference all eight maps can
transform the query. This avoids building any 12,800 × 12,800 kernel.
Standardize the pooled views on training rows and fit linear offsets
and one residual model per method. The common scale is .04, the penalty
.0003, MSTF uses α = .8 and the gain is 1.2. Parameters are fixed for
this experiment. Pooling changes both the training representation and
the downstream fitting protocol.

MSTF and vMSTF made only three and two fewer errors than ridge out of
48,000 respectively. Ridge led on AUC. The evidence supports using
additional labeled data and pooled features. It provides little support
for a tensor-specific gain here. The four labels water, clouds, lake
and sky accounted for 2,607 of 5,619 remaining MSTF errors.

This computation still uses eight upstream maps. Training and scoring
all cross-block views consumed about 74.2 process CPU seconds, and
transforming 3,200 test rows took 17.5 seconds. Fitting the pooled
MSTF head took .177 seconds. The shared fields in the three CSVs
repeat per method or per test block. Count each upstream timing
once for the work it measures. Times are from single-thread BLAS on
a shared machine, summed over map jobs for the cross-fit experiment.
They do not show an overall speedup from pooling. For an independent
25-penalty search benchmark see [spectral ridge selection](SCENE_RIDGE_PATH.md).

## Reproduction

Use [NUS.md](NUS.md) to prepare the MAT file. The summary works on
the checked-in CSVs without the data. The other study scripts recreate
the measurements. The single-model study also scores other blocks so
that the budget study needs no additional fitting.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_color
python -m experiments.scene.scene_color_summary
mkdir -p rerun
python -m experiments.scene.scene_color_dev data -o rerun/scene_color_dev.csv
python -m experiments.scene.scene_color_study data --output rerun
python -m experiments.scene.scene_crossfit_study data -o rerun/scene_crossfit.csv
python -m experiments.scene.scene_color_summary rerun -o rerun/scene_color_summary.csv
```
