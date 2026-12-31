# NUS-Scene descriptor fusion

The revised representation increases MSTF test macro AUC on **all ten**
paired permutations. The average improvement is .00454. The corresponding
accuracy improvement is .00045. Accuracy remains below Table 3. A ridge
control reaches a similar AUC, so the representation is important.

## How to reproduce

Use the [NUS-Scene preparation instructions](NUS.md). Run these commands
from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_fusion
python -m experiments.scene.scene_fusion data --development
python -m experiments.scene.scene_fusion data -o rerun_scene_fusion.csv
```

The development command replays the final descriptor-weight comparison.
The regular command uses the frozen weights. For a single cohort, add
`--cohort paired` or `--cohort fresh`. The [60 measurements](../results/scene_fusion.csv)
record the seed, input recipe, model, test metrics, controls, selected
settings and timings.

## Controlled comparison

Each seed draws 2,000 rows without replacement from the reconstructed
16,404-row pool. All 15 tasks share the same 1,200 / 400 / 400
training, validation and test rows. The paper reports 16,406 eligible
rows. Exact original sample IDs are unavailable. Seeds 0–4 reproduce the
previous five permutations. Seeds 60–64 are new permutations of the same
pool, so the cohorts can share examples.

Both pipelines use the [same model grids](../experiments/refine.py), target scaling,
iteration caps and validation selection based on mean ACC and macro AUC.
Both use [aligned training statistics](../mstf/aligned.py). On seeds 0–4, the
cached reference exactly reproduces the older [uncached](../results/refine.csv)
test ACC values. The maximum absolute change in test AUC is 0.00000642
or less for MSTF and zero for vMSTF and ridge. Floating-point differences
can propagate through L-BFGS. All 10 selected fusion MSTF fits reached the
80-iteration budget. Selected fusion vMSTF fits stopped after 6–32 sweeps.

The reference uses [the previous per-view kernels](REFINE.md). The
extension changes the feature map in these steps.

1. Keep the CH, CORR and EDH descriptor blocks in the first view, with
   equal weights. In the second view retain wavelet texture (WT) and
   derive a contrast block by reshaping WT into 16 groups of eight and
   subtracting each group's mean per image. Reshape color moments (CM)
   into a 5 × 5 × 9 array. Average the grid with its reflection on the
   first grid axis to form one block, and average over that axis to form
   a second block. These are fixed transformations of the supplied
   columns. They assume a spatial layout for the CM block.
2. For each block, transform columns using their training empirical CDF
   with half weight for ties. Separately, subtract each column's training
   minimum, clip at zero, normalize each row to unit sum and take the
   square root. An all-zero row remains zero. This lets the second
   transform handle the signed input features.
3. Form a Gaussian kernel for each transform using the training median
   squared distance as the denominator. Average the two kernels within
   each block, then take a normalized weighted sum within each view.
   The second-view weights for WT, raw CM, texture contrast, symmetric CM
   and pooled CM are **1, 0, 2, 2, 1**. Raw CM is skipped in the frozen run.
4. Apply the same per-view ridge fit with an unpenalized intercept and
   penalty 1 as in the reference. Each training score uses analytic
   leave-one-out prediction at a fixed feature map. Validation and test
   rows use the full training fit. Standardize scores on training rows.
   Each view supplies 15 scores to MSTF, vMSTF and refitted ridge.

Feature development used training and validation rows of seeds 800–802.
We screened input transforms, kernel widths, penalties, block pooling
and task-specific versus joint scores. The final comparison averaged
ACC and macro AUC over three validation splits and ridge penalties .0003
and .001 with input scale .04. Of the 12 second-view weight vectors
listed in [scene_fusion.py](../experiments/scene/scene_fusion.py), the selected vector scored
.84604 and the runner-up .84593. This small margin does not establish
a uniquely optimal set of weights. All choices were fixed before running
the paired and fresh cohorts.

## Test results

Entries are mean ACC / macro AUC. Wins count strict improvements in
each metric over the reference in the same five runs. Table 3 reports
.905 / .817 for MSTF and .903 / .809 for vMSTF.

| Seeds | Model | Reference | Fusion | Fusion ACC / AUC wins |
|---|---|---|---|---|
| 0–4 | MSTF | .86953 / .81454 | .86880 / .81945 | 2 / 5 |
| 0–4 | vMSTF | .86847 / .81398 | .87033 / .81762 | 4 / 4 |
| 0–4 | Ridge | .86783 / .81575 | .86857 / .81940 | 3 / 4 |
| 60–64 | MSTF | .86777 / .80648 | .86940 / .81065 | 4 / 5 |
| 60–64 | vMSTF | .86783 / .80688 | .86900 / .81061 | 3 / 4 |
| 60–64 | Ridge | .86570 / .81018 | .86760 / .81231 | 4 / 4 |

Both AUC means clear the paper references on seeds 0–4. Only vMSTF
clears its AUC reference on seeds 60–64. The two accuracy gaps persist.
The MSTF mean ACC on the earlier permutations decreases by .00073.

## What do the interactions contribute?

The following means cover all ten permutations. We set the fitted
bilinear term to zero by evaluating the model at each view separately
and subtracting its intercept once. This preserves the fitted main
effects. Ridge receives the same inputs and selects its own penalty.

| Model | Fusion ACC / AUC | Without interactions | Same-input ridge |
|---|---|---|---|
| MSTF | .86910 / .81505 | .86910 / .81481 | .86808 / .81585 |
| vMSTF | .86967 / .81412 | .86795 / .81379 | .86808 / .81585 |

MSTF gains .000235 AUC on average from the fitted interactions and wins
on this metric in 9 of 10 comparisons. Mean ACC is unchanged. For vMSTF,
interactions improve ACC in four splits and leave it unchanged in six.
Its AUC rises twice, falls twice and is unchanged six times. vMSTF beats
ridge ACC on nine splits. Ridge leads mean AUC, so these data do not
establish general superiority over a linear model.

The richer representation costs extra preprocessing. Median per-split
feature preparation on the shared host took 4.92 seconds for fusion and
2.81 seconds for the cached reference. Each preparation time is shared
by all three methods and repeated on their CSV rows. The two cohorts ran
concurrently with one BLAS thread per process. Search time includes
validation and the selected fit. These wall-clock measurements depend on
machine load.
