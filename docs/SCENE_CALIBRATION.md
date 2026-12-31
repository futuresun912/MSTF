# NUS-Scene accuracy and error analysis

A training-prior score map and a wider second-view kernel raised mean
test accuracy by **0.104 percentage points for MSTF** and **0.091 points
for vMSTF** across 15 paired splits. Each model improved on 11 splits.
Both lost about 0.001 macro AUC. Keep the original
[fusion](SCENE_FUSION.md) available when ranking matters.

## Reproduction

Prepare the data as in [NUS.md](NUS.md). Run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_calibration
python -m experiments.scene.scene_calibration data --development
python -m experiments.scene.scene_calibration data -o rerun_scene_calibration.csv
```

The development command replays the reference and frozen validation
settings for each stage. The benchmark writes [135 measurements](../results/scene_calibration.csv)
and a [per-label error breakdown](../results/scene_calibration_labels.csv) for the
final pipeline. To run only one cohort, use `--cohort paired` (0–4),
`--cohort previous` (60–64) or `--cohort fresh` (100–104).

## Experiment design

Every method and pipeline uses the same 2,000 images per seed and the
same 15 labels. Training, validation and test have 1,200, 400 and 400
images respectively. The pool has 16,404 rows, two fewer than Table 2.
The paper's original IDs are unavailable. Seeds 100–104 are new
permutations of the pool. Examples may recur across seeds, including
development seeds. Treat paired differences as descriptive.

1. **Fusion** reproduces [the previous representation](SCENE_FUSION.md).
   Each training score uses a deleted kernel ridge prediction at fixed
   training feature statistics. Held-out scores use the full training fit.
   The paired run shares descriptor kernels. Test ACC and macro AUC for
   all 30 earlier fusion runs, including their interaction controls,
   match [the earlier CSV](../results/scene_fusion.csv) exactly on this machine.
2. **Width** halves the Gaussian exponent for each second-view kernel
   before averaging and lowers its kernel ridge penalty from 1 to .3.
   The first view is unchanged.
3. **Prior** adds a nonlinear feature transform and a final decision
   adjustment to Width. Let `S` standardize each column on training rows
   and `mu` denote each label's training prevalence. For standardized
   view scores `z`, use
   `S(z + .4 S(sigmoid(2 z + logit(mu))))`.
   Clip prevalences to [1e-6, 1−1e-6] for the logit. For output scores
   `p` use `mu + gain * (p - mu)` with gain 1.05 for both tensor models
   and 1.10 for ridge. This adjusts the .5 decision boundary while
   preserving within-label ranking. Scores can fall outside [0, 1].

All three pipelines use the [same model grids](../experiments/refine.py), split-specific
target scaling and validation selection by mean ACC and macro AUC before
the final decision adjustment. Each ridge fit has access to both views
and selects its own regularization. The additive control removes fitted
cross-view terms while preserving the intercept, main effects and gain.

### Development choices

Development excluded test rows within each split. Settings were frozen
before the 15-seed evaluation.

- Seeds 900–906 screened score transforms on Fusion, including logistic
  responses, residual mixtures and label-dependent slopes. After an
  initial ridge screen we compared five maps with all three models and
  gains .80 to 1.70 in steps of .05. The selected residual mixture
  balanced ACC and AUC across models. Gains maximized mean validation
  ACC per method for that mixture. MSTF moved from .87152 / .81522 to
  .87248 / .81549 and vMSTF from .87195 / .81486 to .87264 / .81467.
- Seeds 907–911 compared kernel settings on unmapped scores using ridge
  with scale .04 and penalty .0003. The 144 pairs used exponent
  multipliers .5, 1, 2 and penalties .3, 1, 3, 10 independently per view.
  The highest mean of validation ACC and AUC was .84581, just .00012
  above the runner-up. Width scored .87353 / .81809 versus
  .87247 / .81655 for Fusion.

## Test results

Entries give mean test ACC / macro AUC. Each split contributes 6,000
binary decisions. All 15 labels contributed to each final AUC.

| Seeds | Model | Fusion | Width | Prior |
|---|---|---|---|---|
| 0–4 | MSTF | .86880 / .81945 | .86943 / .81787 | .87037 / .81800 |
| 0–4 | vMSTF | .87033 / .81762 | .87060 / .81603 | .87103 / .81600 |
| 0–4 | Ridge | .86857 / .81940 | .86857 / .81883 | .87050 / .81917 |
| 60–64 | MSTF | .86940 / .81065 | .86933 / .80872 | .86960 / .80972 |
| 60–64 | vMSTF | .86900 / .81061 | .86867 / .80975 | .86943 / .80974 |
| 60–64 | Ridge | .86760 / .81231 | .86733 / .81189 | .86853 / .81221 |
| 100–104 | MSTF | .86937 / .81043 | .86993 / .80964 | .87073 / .80976 |
| 100–104 | vMSTF | .87003 / .80882 | .87027 / .80867 | .87163 / .80843 |
| 100–104 | Ridge | .86853 / .81161 | .86810 / .81217 | .87047 / .81237 |
| All 15 | MSTF | .86919 / .81351 | .86957 / .81208 | .87023 / .81249 |
| All 15 | vMSTF | .86979 / .81235 | .86984 / .81149 | .87070 / .81139 |
| All 15 | Ridge | .86823 / .81444 | .86800 / .81429 | .86983 / .81458 |

Against Table 3 (.905 / .817 for MSTF, .903 / .809 for vMSTF), both
mean accuracies and MSTF mean AUC fall short. vMSTF mean AUC exceeds its
reference overall and falls short on the five fresh splits.

### Controls across all 15 splits

| Model | Prior ACC before final gain | Prior without interactions ACC / AUC | Prior with interactions ACC / AUC |
|---|---|---|---|
| MSTF | .86996 | .87013 / .81232 | .87023 / .81249 |
| vMSTF | .87043 | .86937 / .81148 | .87070 / .81139 |
| Ridge | .86857 | .86983 / .81458 | — |

MSTF interactions improve AUC in 13 splits and accuracy in eight.
vMSTF interactions improve accuracy in four and tie in eleven. Ridge
achieves the highest mean AUC and the largest accuracy gain from the
decision adjustment. The small ACC gains over ridge (.00040 and .00087)
offer limited evidence of a tensor-specific advantage.

Median shared preparation took 1.81 seconds on the shared host. The CSV
repeats that time for all nine rows of a split. Count it once. Each
search time includes the selected fit. Timing varies with host load.

## What limits accuracy?

Predicting the training majority per label yields .83306 test ACC.
Among the 90,000 decisions including repeats, MSTF misses 8,476 positives
and makes 3,203 false positive predictions. vMSTF misses 8,460 positives
and makes 3,177 false positive predictions. Water, clouds, sky and lake
account for about 48% of either model's errors. Both models miss all 378
positive road cases. Overall accuracy masks low recall on rare labels.

For each fixed **validation** ranking we also compute the highest
possible accuracy over a separate threshold per label. We allow either
constant prediction and keep tied scores together. This optimistic
diagnostic uses validation outcomes only. No threshold is transferred to
test data. Mean validation ACC rises from .86813 to at most .87662 for
MSTF and from .86836 to .87677 for vMSTF. Even the largest split mean
is .88400. These bounds apply only to the observed validation rankings.
Closing the paper gap on those splits would require changing the rankings
or using information beyond a per-label threshold.
