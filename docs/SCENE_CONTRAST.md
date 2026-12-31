# NUS-Scene with descriptor contrasts and task-specific calibration

## Protocol

The [reconstructed population](NUS.md) contains 16,404 images, two
fewer than Table 2. The original split IDs are unavailable. Each seed
draws 2,000 images without replacement for a common training, validation
and test split of 1,200 / 400 / 400 rows across all 15 labels. Different
seeds can share images, so the paired changes below are descriptive.
Accuracy averages binary decisions at .5, and ROC AUC averages the 15
label AUCs. The paper reports .905 / .817 for MSTF and .903 / .809
for vMSTF.

## Representation

[scene_contrast.py](../experiments/scene/scene_contrast.py) keeps the [residual study's two
views](SCENE_RESIDUAL.md), task offsets and final fitting procedure.
All 634 inputs are the same. Three operations change the features.

1. **Within-image differences.** For the first view, reshape the
   correlogram to four blocks of 36. Subtract the average block, then
   divide by the within-image standard deviation of these 144 differences
   with a 1e−6 floor. For the second view, group texture features as
   16 blocks of eight and subtract the average block. This complements
   the earlier subtraction of a scalar mean within each block. These
   layouts are assumptions about the descriptors. Each new block uses
   a training empirical CDF and a Gaussian kernel. Give it one quarter
   of the view kernel and reserve three quarters for the previous blocks.
2. **Mean kernel width.** Use the mean squared training distance,
   including the diagonal, for each Gaussian denominator. It equals twice
   the sum of training population variances. This avoids finding the
   median of the distance matrix. Compute kernel products and mixtures
   in float32, variance sums and the subsequent ridge solves in float64.
   Both train-to-train and held-out-to-train kernels use the same
   training statistics. Apply the [deleted kernel ridge formula](../mstf/aligned.py)
   with penalty 1 separately in each view. This gives leave-one-out
   scores for training rows at fixed kernel statistics and full training
   fits for held-out rows.
3. **Calibration.** For each view and label, standardize the scores
   on training rows to obtain z. Fit the logistic map sigmoid(az+b)
   to deleted training scores and training labels. The loss is summed
   logistic loss plus 2.5a² + .5(b − logit(μ))². The empirical training
   prevalence μ is clipped to [1e−5, 1−1e−5]. Perform 12 Newton updates
   from (0, logit(μ)), solving all independent two-parameter systems
   in parallel. Average z and the standardized logistic response with
   equal weights, then standardize again. This supervised mapping uses
   training data only. The calibrated training rows share the fitted
   logistic parameters.

The task offset is one quarter of the sum of the two mapped view
scores in standardized target units. Fit MSTF, vMSTF and ridge to the
remaining training residuals. Restore the offset and apply the same
method-specific gains and [validation grid](../experiments/refine.py) as in the
previous study. These scores can extend beyond [0, 1]. For the
interaction control, remove fitted cross terms at prediction time,
keeping the same maps and additive offset. The ridge control uses
exactly the same two feature matrices and offset.

## Development and frozen choices

Exploratory training and validation comparisons on seeds 3700–3703
considered changing kernel penalties and powers. Seeds 3710–3714
compared additional descriptor blocks, and 3720–3725 explored score
calibration. The final [development sweep](../results/scene_contrast_dev.csv)
uses seeds 3730–3737. Only training and validation rows participate.

For each seed the sweep compares five left/right contrast weights
(0/0, 0/.25, .25/.25, .25/.5, 0/.5), three score mappings (the
[prior map](SCENE_CALIBRATION.md), an equal logistic mixture or
fully logistic), and presence or absence of the offset. It uses a
common ridge proxy with input scale .04, penalty .0003 and gain 1.05.
Maximizing mean validation ACC plus AUC selected .25/.25 with the
equal logistic mixture and the offset. This yielded .87306 / .82156,
compared with .87213 / .82003 using zero contrast, the prior map and
the offset with the same mean-width kernels. The runner freezes these
choices before fitting the tensor models. The method-specific final
regularization settings are still selected by each split's validation
scores.

## Paired results

The [new measurements](../results/scene_contrast.csv) use 20 historical splits
(0–4, 60–64, 100–104, 200–204) and five additional splits (300–304).
The historical baseline combines the [15 earlier residual runs](../results/scene_residual.csv)
with strength 1 and the [five follow-up runs](../results/scene_residual_fresh.csv)
marked residual. The additional five splits rerun both pipelines on the
same host. Each row below gives mean test ACC and AUC. The final column
counts strict paired improvements.

| Draws | Method | Previous ACC / AUC | Contrast ACC / AUC | ACC / AUC wins |
|---|---|---|---|---|
| Historical 20 | MSTF | 0.87040 / 0.81448 | 0.87205 / 0.81656 | 12 / 13 |
| Historical 20 | vMSTF | 0.87055 / 0.81622 | 0.87218 / 0.81872 | 16 / 15 |
| Historical 20 | ridge | 0.87039 / 0.81755 | 0.87188 / 0.81929 | 16 / 14 |
| Additional 5 | MSTF | 0.87277 / 0.81325 | 0.87373 / 0.81469 | 4 / 3 |
| Additional 5 | vMSTF | 0.87237 / 0.81601 | 0.87297 / 0.81911 | 4 / 4 |
| Additional 5 | ridge | 0.87223 / 0.81708 | 0.87363 / 0.81992 | 4 / 4 |
| All 25 | MSTF | 0.87087 / 0.81423 | 0.87239 / 0.81619 | 16 / 16 |
| All 25 | vMSTF | 0.87091 / 0.81618 | 0.87234 / 0.81880 | 20 / 19 |
| All 25 | ridge | 0.87076 / 0.81746 | 0.87223 / 0.81942 | 20 / 18 |

### Interaction and validation controls over all 25 splits

For each label, the threshold envelope is the highest accuracy obtainable
by any threshold on the fixed **validation** ranking. Tied scores move
together. Either constant decision is allowed. This optimistic diagnostic
uses validation labels, supplies no test threshold, and bounds only
threshold changes to those rankings. The additive control below is
evaluated on the same test rows as the full model.

| Method | Test additive ACC / AUC | Full minus additive ACC / AUC | Validation ACC | Mean validation envelope |
|---|---|---|---:|---:|
| MSTF | 0.87244 / 0.81618 | -0.0000533 / +0.0000092 | 0.87095 | 0.87887 |
| vMSTF | 0.87215 / 0.81866 | +0.0001867 / +0.0001431 | 0.87116 | 0.87899 |
| ridge | 0.87223 / 0.81942 | +0.0000000 / +0.0000000 | 0.87121 | 0.87897 |

Both tensor methods improve mean accuracy and mean AUC over the
residual baseline in each cohort. Across 25 draws, MSTF falls short
of the paper ACC by .03261 and AUC by .00081. vMSTF exceeds the
AUC target by .00980 but misses ACC by .03066. The highest individual
validation threshold envelope across both tensor models is .88567.
Reaching the published ACC on these validation rows would require
better rankings or decisions beyond label-specific thresholds.

Ridge has the highest mean AUC. Removing fitted interactions has
little effect on the mean metrics. The evidence favors changes to
the supervised representation and provides limited support for a
gain attributable to multiplicative interactions.

### Cost on the additional five paired splits

Median process CPU seconds for feature preparation drop from 4.056
to 2.835. Including preparation once plus validation searches for
all three methods, the median drops from 5.261 to 4.146 seconds,
a reduction of 21.2%. The new pipeline runs faster on three of these
five splits. Order alternates across draws and BLAS uses one thread.
The timings exclude data loading, partitioning, the diagnostic
threshold search and final scoring. Host load affects absolute times.

### Uncertainty in the pooled comparison

Resampling the 25 whole paired splits 20,000 times with RNG seed 3730
gives the following descriptive 95% percentile intervals for the
new results minus the previous results. The overlap in image IDs
across splits and development work on this population limits their
interpretation. There is no adjustment for multiple comparisons.

| Method | Change in ACC | Change in AUC |
|---|---|---|
| MSTF | [.00063, .00237] | [.00075, .00315] |
| vMSTF | [.00068, .00215] | [.00133, .00387] |
| Ridge | [.00061, .00231] | [.00098, .00289] |

## Reproduce

Use the [NUS-Scene preparation instructions](NUS.md) and run the
commands below from the repository root. Only the summary and tests
can run without the data. The summary joins the committed files,
including the previous baseline, by method and seed. It checks
coverage and reports means, paired wins, interaction ablations,
validation envelopes, and fresh timing medians.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v tests.test_scene_contrast
python -m experiments.scene.scene_contrast --summary
python -m experiments.scene.scene_contrast data --development -o rerun_contrast_dev.csv
python -m experiments.scene.scene_contrast data -o rerun_contrast.csv
```
