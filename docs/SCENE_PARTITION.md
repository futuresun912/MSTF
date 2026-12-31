# Sharing Scene preprocessing across task groups

[Implementation](../experiments/scene/scene_refit.py) · [Study](../experiments/scene/scene_partition_study.py) ·
[Tests](../tests/test_scene_partition.py)

A single `SceneRefit` can now fit models for disjoint task groups,
including one model per label. Each group selects hyperparameters
independently, uses only its own score columns, and refits with the
validation labels after selection. The output columns follow the original
task order even for interleaved groups.

```python
from experiments.scene.scene_refit import SceneRefit

panel = SceneRefit(x_train, y_train, x_val, y_val)
groups = [list(range(j, 15, 3)) for j in range(3)]
fits = {
    "joint": panel.fit_pair("MSTF", seed=6901),
    "grouped": panel.fit_partition(groups, "MSTF", seed=6901),
    "single": panel.fit_partition([[j] for j in range(15)], "MSTF", seed=6901),
}
scores = panel.predict_pairs(fits, x_test)
prefix_scores, refit_scores = scores["grouped"]
chosen = fits["grouped"][0].selection["groups"]
```

All labels must share image rows and the validation split. Each group
needs at least one validation label with both classes for AUC. The
kernel ridge map applies the same projected inverse to every label
column. The subsequent calibration and two-view slope estimates operate
on each task separately. These steps therefore commute with selecting
a subset of columns. Each view needs one triangular inverse for any
number of groups. The residual tensor fits remain separate. The
[refit protocol](SCENE_REFIT.md) describes the training-only descriptor
statistics and the distinction between deleted and held-out scores.

## Does sharing labels help?

We reuse eight disjoint blocks from the refit study, each with 1,200
training, 400 validation and 400 test images. We use the [same grids](../experiments/refine.py)
and maximize validation ACC plus macro AUC. The reported means use
1,600 fitting rows after selection, all 15 test labels and a fixed
threshold of 0.5. These are supervised features on 16,404 reconstructed
images. The paper lists 16,406 images and uses PCA. These blocks
overlap earlier experiments and provide paired descriptive comparisons.

- **Single** uses one feature per view with independent model selection
  and fitting for each label.
- **Separate heads** uses all 15 features in each view and fits 15
  independent single-output models. It selects one common grid point
  per method on aggregate validation scores.
- **Joint** uses the same full views and aggregate selection rule as
  separate heads. MSTF shares its factors across outputs and vMSTF
  shares the multiplicative gates. Each approach selects its own
  hyperparameters. All 48 joint ACC/AUC pairs, including the prefix
  runs, reproduced the [earlier measurements](../results/scene_refit.csv).

[Joint and single results](../results/scene_partition.csv) ·
[Separate heads](../results/scene_partition_heads.csv)

| Method | Single ACC / AUC | Separate heads ACC / AUC | Joint ACC / AUC | Joint wins vs separate heads, ACC / AUC |
|---|---:|---:|---:|---:|
| MSTF | .873063 / .825297 | .873667 / .827848 | .874125 / .828900 | 5 / 6 |
| vMSTF | .872708 / .825178 | .873229 / .828688 | .873854 / .830232 | 4 / 6 |
| Ridge | .872500 / .825224 | .873438 / .830429 | .873438 / .830429 | 0 / 0 |

Each win count is out of eight. Joint MSTF and vMSTF average 22 and 30
more correct decisions than the corresponding separate heads across
48,000 decisions. The mean AUC gains are .00105 and .00154. These
small gains are consistent with some benefit from sharing factors or
gates, with mixed evidence across blocks. Optimization trajectories
and effective regularization can change with the number of jointly
fitted outputs. The comparison against singletons also changes the
feature dimension, ranks and selection procedure.

Ridge with fixed features and a common penalty is separable in its
targets. Its separate and joint metrics agreed in every block. It
achieved the highest mean AUC. Neither tensor model reached the
paper's Scene ACC. The joint approach remains an option for predictive
accuracy and the partitioned approach makes ablations cheaper.

## Matched runtime

[All timings and differences](../results/scene_partition_speed.csv)

To measure the effect of reuse alone we held grouping fixed. The three
groups contain indices 0, 1 and 2 modulo 3 respectively, five labels
each. Both paths use the same three methods, model grids, seeds, two
fit sizes and test batches of 400. Each baseline group already shares
preprocessing across its methods and both fit sizes. We alternate
which path runs first across blocks. The table gives single-thread
process CPU seconds. Loading data and comparing outputs are excluded.

| Work | Separate builds | Shared build |
|---|---:|---:|
| Median preparation | 2.884 | 1.043 |
| Median selection and refitting | .283 | .265 |
| Median prediction | .563 | .221 |
| Median combined | 3.766 | 1.550 |
| Sum of all eight combined times | 32.322 | 14.196 |

The ratio of summed times was **2.28×**. The shared build took less
combined CPU time in all eight blocks, with variation on the shared
host. All 72 grid selections and 288,000 raw test scores agreed
exactly on this run. Floating-point rounding can differ across
libraries. This benchmark measures three independent groups, so the
speedup does not apply to a single joint fit or quantify 15 singleton
fits.

## Reproduction

Prepare [NUS-Scene](NUS.md) first. Run these commands from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_partition tests.test_scene_refit
python -m experiments.scene.scene_partition_study
mkdir -p rerun
python -m experiments.scene.scene_partition_study data --mode pooled -o rerun/scene_partition.csv
python -m experiments.scene.scene_partition_study data --mode heads -o rerun/scene_partition_heads.csv
python -m experiments.scene.scene_partition_study data --mode timing -o rerun/scene_partition_speed.csv
python -m experiments.scene.scene_partition_study --summary-dir rerun
```

The first summary checks the archived measurements. The pooled CSV
repeats shared preparation and prediction times once per row and fit
time once per size. The runtime comparison uses the separate timing CSV.
