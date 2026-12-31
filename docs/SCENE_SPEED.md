# Faster NUS-Scene feature preparation

The optional fast path accelerates the [fixed fusion pipeline](SCENE_FUSION.md).
The input descriptors, block weights and validation grids are unchanged.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_fast
python -m experiments.scene.scene_fusion data --fast -o rerun_fusion.csv
python -m experiments.scene.scene_speed data -o rerun_speed.csv
```

To use this path directly pass `fast=True` to `scene_views` from
[scene_fusion.py](../experiments/scene/scene_fusion.py). Supply only the labels of the
training rows, in the order of the specified indices.

## Implementation

[scene_fast.py](../experiments/scene/scene_fast.py) gathers the training rows at the front
and restores the original ordering before returning the two views.

- Sort each descriptor column once in chunks of 32 columns. Within each
  tie, count training rows only. The midpoint CDF is the count below the
  tie plus half its training mass, divided by the training size. The
  positions or values of other held-out rows cannot change that count.
- For the Gaussian bandwidth, the n by n training distances consist of
  n diagonal zeros and two copies of each strict upper-triangular distance.
  Find the corresponding order statistics in a packed triangle. Include
  the diagonal in the median calculation even for n = 2.
- Use the same deleted kernel ridge predictions and training-only
  standardization. Reuse the weighted block buffer when possible.

## Verification

The [60 measurements](../results/scene_speed.csv) cover seeds 0–4 and 60–64,
both paths and three methods. Each split alternates which implementation
runs first. Count the shared preparation and pipeline times once per
mode and seed. The latter includes representation, validation, fitting,
prediction, interaction ablation and scoring. Both exclude data loading.

| Median CPU seconds over 10 splits | Reference | Fast | Ratio |
|---|---:|---:|---:|
| Preparation | 2.219 | 1.375 | 1.61× |
| Whole pipeline | 2.890 | 2.012 | 1.44× |

The maximum difference across standardized feature entries was below
2.17e−13. All 30 matched model pairs agreed in selected settings, iteration
count, ACC, AUC, and scores after removing interactions. This measures
the fixed fusion recipe. The separate [calibration experiment](SCENE_CALIBRATION.md)
compares three representations and has different timing boundaries.
