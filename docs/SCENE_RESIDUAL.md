# NUS-Scene with spatial pooling and per-task offsets

## Reproduction

Use the [reconstructed data](NUS.md) and run from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_residual
python -m experiments.scene.scene_residual data --development -o rerun_residual_dev.csv
python -m experiments.scene.scene_residual data -o rerun_residual.csv
python -m experiments.scene.scene_residual data --fresh -o rerun_residual_fresh.csv
```

The data pool has 16,404 images, two fewer than in Table 2. We lack
the paper's original sample IDs. Each permutation draws 2,000 images
without replacement and assigns 1,200 to training, 400 to validation
and 400 to testing. All 15 labels use the same rows. Different seeds
can share examples, so the comparisons are descriptive. ACC is the
fraction of correct binary decisions at .5. ROC AUC is averaged across
labels. All test splits have both classes for all labels.

## Representation and model

- Retain the [fusion](SCENE_FUSION.md) first view. For the second view,
  keep the wavelet texture (WT), texture contrast, symmetric color
  moments (CM) and mean CM blocks. Derive two additional blocks from
  the same 5 × 5 × 9 CM layout by computing standard deviations and
  sorting values along the first grid axis. Add a third block with
  standard deviations within each of the 16 groups of eight WT entries.
  These layout assumptions follow the earlier experiment. All inputs
  come from the original 634 descriptors.
- Use one training-CDF Gaussian kernel per second-view block with
  respective weights 3, 6, 6, 3, 2, 2, 2 normalized by 24. Use each
  block's median training squared distance for the bandwidth. Both
  views use kernel ridge with intercept and penalty 1. Compute deleted
  predictions on training rows at fixed kernel statistics and use the
  full training fit on held-out rows. Standardize and apply the
  [prior map](SCENE_CALIBRATION.md) using training rows only.
- For the two resulting score matrices A and B, set an additive
  offset H = (A + B) / 4. For each task this uses only its own view
  scores. Fit MSTF, vMSTF or ridge to the standardized training targets
  minus H. Restore H at inference, convert back to target units, then
  multiply deviations from the training prevalence by 1.05 for tensor
  models and 1.10 for ridge. The adjustment can produce scores outside
  [0, 1]. In ridge this is equivalent to centering the coefficient
  penalty at two diagonal blocks with entries .25 on the unscaled
  design. The tensor models learn cross-task and interaction corrections.
- Each model selects from the [existing grid](../experiments/refine.py) by the mean
  of validation ACC and AUC. The residual benchmark includes the gain
  during selection. The earlier Prior baseline selects before the gain,
  as in its original evaluation. The zero-offset control uses the same
  pooled features and selection rule as the residual run. The additive
  control removes only the fitted interaction, retaining the offset.

## Development

An exploratory pass on seeds 3110–3115 considered class-weighted
kernel regression and normalized similarity averages. The weighted
approach required additional per-task solves. We prioritized pooled
descriptors with one shared kernel solve per view.

The [validation screen](../results/scene_residual_dev.csv) uses only training and
validation rows of seeds 3120–3123. It crosses six second-view recipes
with two score maps (standardization alone or the prior map) and three
multipliers of H (0, .5, 1). The six recipes comprise Fusion, rank-only
Fusion, each new block added separately to the rank-only version, and
all three added together. All 36 use ridge, input scale .04, penalty
.0003 and a common gain 1.05. We fixed the pooled version with the
prior map and multiplier 1 before test evaluation. It averaged .87058
ACC and .82200 AUC, compared with .86833 and .81820 for the Fusion
screen without mapping or offset. Adding just CM spread with the same
map and offset was close at .87033 and .82171.

## Paired test results

Each entry is mean ACC / macro AUC. The [90 measurements](../results/scene_residual.csv)
use seeds 0–4, 60–64 and 100–104. The Fusion and Prior columns come from
the [archived study](../results/scene_calibration.csv) with these same 15 seeds.
The pooled columns differ only in whether H is used.

| Method | Fusion | Prior | Pooled, no offset | Pooled, residual |
|---|---|---|---|---|
| MSTF | .86919 / .81351 | .87023 / .81249 | .87066 / .81366 | .87104 / .81235 |
| vMSTF | .86979 / .81235 | .87070 / .81139 | .87128 / .81356 | .87101 / .81439 |
| Ridge | .86823 / .81444 | .86983 / .81458 | .86999 / .81609 | .87116 / .81567 |

Against Prior, residual vMSTF improved AUC on 14 of 15 splits and ACC
on nine. Residual MSTF gained .00081 ACC and lost .00014 AUC. The
zero-offset control improved both metrics for both tensor models over
Prior and Fusion on average. These outcomes show that the extra offset
has a different effect from the descriptor changes. Its validation
advantage on ridge did not transfer uniformly.

Relative to removing fitted interactions, residual MSTF changed mean
ACC / AUC by −.00003 / +.00004 and vMSTF by +.00099 / −.00008. Ridge
slightly exceeded both residual tensor models on both mean metrics.
The experiment gives limited evidence of a benefit specific to
multiplicative interactions. Both tensor models remain below the paper's
ACC (.905 and .903). Only vMSTF reaches its AUC target (.809 versus
.817 for MSTF) on these 15 splits.

The pooled representation uses 13 Gaussian kernels versus Fusion's 14.
Single-thread median CPU time was 1.479 s for shared preparation,
.285 s for residual MSTF selection, .179 s for residual vMSTF selection,
and .010 s for residual ridge selection. Median preparation plus the
three residual searches was 1.984 s. Count the shared preparation once
per seed. Test scoring and the zero-offset searches are excluded.

## Fresh paired evaluation

The [30 additional measurements](../results/scene_residual_fresh.csv) use seeds
200–204. The two pipelines keep their respective validation rules
and settings. Neither was changed for this cohort.

| Method | Prior ACC / AUC | Residual ACC / AUC | Change in ACC / AUC |
|---|---|---|---|
| MSTF | .86863 / .81951 | .86847 / .82085 | −.00017 / +.00134 |
| vMSTF | .87023 / .82024 | .86917 / .82170 | −.00107 / +.00146 |
| Ridge | .86903 / .82234 | .86810 / .82320 | −.00093 / +.00085 |

For each method the residual version gained AUC on three of five
splits and gained ACC on one. Both Prior and Residual exceeded the two
tensor models' AUC targets on average while missing their ACC targets.
The earlier ACC improvements did not persist on this cohort. Ridge again
achieved the highest mean AUC. Evidence for a consistent joint improvement
remains inconclusive.

In this separate run Prior's preparation time includes construction of
the intermediate Fusion and Width designs by the earlier paired runner.
Residual preparation builds only its selected representation. These
timings cannot establish a direct speedup over a standalone Prior run.
