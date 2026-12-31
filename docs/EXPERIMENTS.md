# Earlier experiments

[Current results and usage](guide.md)

## Sample-space cores and refitted controls

- [Sample-space cores](DUAL_CORE.md) avoid the product of all latent
  widths in ALS training and prediction. Across 36 fixed-budget pairs
  the largest score difference is below 2.2e−12. Training at rank four
  is 11.90× faster at six views and 37.68× at seven views. Small rank
  products still favor explicit ALS. The [Octave scorer](../matlab/mstf_dual_predict.m)
  can reuse a fitted dual model.
- [Refitted interaction controls](INTERACTIONS.md) isolate the effect of
  vMSTF products. On 12 fresh NUS-Object splits, allowing same-label
  products improves AUC in all 12 and ACC in 10 over an independently
  tuned additive fit. More products have little consistent benefit.
  The interaction gain is much smaller on Yeast.
- [NUS-Scene contrast kernels](SCENE_CONTRAST.md) improve both mean
  metrics on 25 paired splits. MSTF reaches .87239 ACC / .81619 AUC
  and vMSTF .87234 / .81880. Both ACCs and MSTF AUC remain below
  the paper means. Ridge gives the highest mean AUC on these inputs.

## Two-view and scaling studies

- [Batched and balanced ALS](BALANCE.md) reduces mean population
  relative RMSE from .00024675 to .00015498 and improves support F1
  from .98532 to .99562 on 24 paired synthetic searches. Median search
  CPU drops from .388 to .280 s. Batching alone takes .259 s with
  unchanged scores. A separate symmetric vMSTF pilot is 1.32× faster.
- [Full width and view sweeps](FIGURE3.md) distinguish recovery of
  planted rank from the rank with the lowest prediction error.
  At a fixed three-sweep budget vMSTF is faster at two and three
  views. MSTF leads from four views and is 12.31× faster at six.
- [NUS-Scene residuals](SCENE_RESIDUAL.md) combine pooled descriptors
  with per-label offsets. Across 15 paired splits, MSTF and vMSTF
  reach .87104 / .81235 and .87101 / .81439 ACC / AUC. On five new
  splits both clear the paper AUC means, as does the previous pipeline.
  ACC remains below both paper targets. Same-input ridge leads mean AUC.

## Rank selection and calibration

- [Rank selection](RANK_PATH.md) initializes MSTF from the singular
  directions of an initial vMSTF fit. On 15 high-signal synthetic
  problems it identifies the simulated width 15 times compared with 11
  for random starts. Median search CPU time drops from .473 to .288 s.
  The gain is concentrated at width six.
- [NUS-Scene calibration](SCENE_CALIBRATION.md) improves accuracy on 11
  of 15 paired splits for each method. MSTF and vMSTF reach .87023 and
  .87070. Both still miss the published accuracy targets and trade about
  .001 macro AUC for this gain. Same-input ridge leads mean AUC.
- [Faster fusion](SCENE_SPEED.md) uses training-only empirical ranks and
  symmetry of the training distances. With the earlier fusion descriptors,
  the median CPU time for the full pipeline drops from 2.890 to 2.012 s.
  The 30 model pairs give identical test ACC and AUC.

## Fusion and sparse initialization

- [NUS-Scene fusion](SCENE_FUSION.md) improves MSTF macro AUC on all ten
  paired splits. On the original five, MSTF reaches .86880 ACC / .81945
  AUC and vMSTF .87033 / .81762. Both AUCs clear the Table 3 means
  there. Across all ten splits only vMSTF clears its AUC reference.
  Both accuracies remain below the paper, and same-input ridge leads
  mean AUC. Fusion adds preprocessing time.
- [Separable variance initialization](SPARSE_START.md) raises vMSTF
  support F1 from .73367 to .89706 on ten new synthetic problems.
  This optional short run takes 74.88 ms median CPU time including the
  pilot, compared with 138.73 ms for the previous warm start.
- [Aligned two-view fits](guide.md#aligned-two-view-fits) reduce median CPU
  time by factors of 1.45 to 2.12 on the earlier two-view workflow.

## Initial two-view and six-view studies

- [Two views](REFINE.md) use per-view kernel scores. They exceed both
  Table 3 means for Yeast and NUS-Object on five paired splits and five
  additional splits. On NUS-Scene the primary MSTF accuracy / AUC is
  .86953 / .81454 versus .905 / .817. vMSTF reaches .86847 / .81398
  versus .903 / .809. The label pool differs by two rows.
  On [five more Scene permutations](SCENE.md) neither method
  consistently clears the published reference means.
- [Six views](SIX_REFINE.md) use one training-only score per task and
  view, with cached Gram matrices, batched validation and exact
  interaction ablations. The [earlier projections](SIX_VIEWS.md)
  remain available for paired comparisons.
- The two extensions use supervised preprocessing. Each training score
  excludes its row's own label for the fixed feature map. Same-input
  ridge is a strong baseline. On NUS-Object, vMSTF improves accuracy
  on nine of ten splits and AUC on nine of ten against this control.
  Interaction gains vary across datasets.
