# Two-view refinement with leave-one-out kernel predictions

This experiment changes the input representation for Yeast, NUS-Object and NUS-Scene while retaining the paper's two tensor objectives. Each view produces a prediction for each label through kernel ridge regression. MSTF and vMSTF combine the two sets of predictions. This is a supervised preprocessing extension. Gains over the original features cannot be attributed solely to the tensor solver.

## Reproduction

Follow [README](guide.md) for Yeast and [the NUS preparation instructions](NUS.md) for the two NUS pools. Run from the repository root with the same Python dependencies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_refine
python -m experiments.refine data -o rerun_refine.csv
```

The [90 measurements](../results/refine.csv) contain three methods, three datasets and ten permutations. For a single dataset append `--datasets yeast`. The optional `--cohorts paired` runs seeds 0–4 and `--cohorts additional` runs seeds 20–24. Each NUS split samples 2,000 rows without replacement, using the same rows for all tasks. The reconstructed Scene pool has 16,404 eligible rows, two fewer than Table 2. The seed and row order fully specify the split via [evaluate.py](../experiments/evaluate.py).

## Protocol

1. Use 60% training, 20% validation and 20% test rows. Pilot comparisons of kernels and penalties used only seed 0 training and validation. The recipes and grids were frozen for both cohorts. The additional permutations reuse the same underlying population, so they are a robustness check on splits.
2. Construct one kernel per view using only training rows to fit statistics. All Gaussian exponents are negative squared Euclidean distance times a bandwidth coefficient divided by the median training squared distance. For Yeast, average the raw and unit-length kernels with coefficient 6. For NUS, average the unit-length kernel with coefficient 1.7 and the standardized, inverse-hyperbolic-sine kernel with coefficient 1 over descriptor blocks within each view. The blocks are CH/CORR/EDH and WT/CM.
3. Fit each view's kernel ridge model to all training labels, with unpenalized intercept and regularization 2 for Yeast or 1 for NUS. A training row uses the prediction obtained by deleting its own label vector. Validation and test rows use a fit to all training labels. Center and standardize these new features on the training prediction rows. This yields 14 + 14, 7 + 7 or 15 + 15 inputs for Yeast, Object or Scene.
4. Train each second-stage model using targets centered and divided by training label standard deviations floored at 0.1. Select the highest mean of validation binary accuracy and macro ROC AUC. Undo target normalization for scoring and threshold at 0.5. Labels missing either class in a split are excluded from that split's AUC. No validation or test labels enter training, and no refit is made after selection.

| Model | Input scale | Tied regularization | Other settings |
|---|---|---|---|
| MSTF | .04 | .0003, .0015 | α in {.5, .8}, supervised initialization, at most 80 L-BFGS iterations |
| vMSTF | .04 | .0001, .0003, .001, .003 | at most 40 alternating sweeps |
| vMSTF extra candidate | .20 | .003 | included in the same validation search |
| Linear ridge | .04 | .00001, .0001, .0003, .001, .003 | concatenated view scores and one multi-output solve |

The stopping tolerance for both tensor methods is 1e-5. An iteration count equal to the cap does not establish convergence. Scores are reported for the selected fit at its actual stopping point.

## Mean test ACC / macro AUC

“Previous mapped” is the earlier mapped pipeline on the same sample IDs as the paired run. Both metrics in each cell come from the same selected model on each split. Values from Table 3 are reference points because the original sample IDs and fitted preprocessing are unavailable.

| Dataset | Method | Table 3 | Previous mapped | Paired | Additional |
|---|---|---|---|---|---|
| Yeast | MSTF | .807 / .708 | 0.80657 / 0.70235 | 0.81846 / 0.74350 | 0.81636 / 0.72656 |
| Yeast | vMSTF | .805 / .707 | 0.80881 / 0.70515 | 0.81952 / 0.73848 | 0.81730 / 0.72824 |
| NUS-Object | MSTF | .892 / .891 | 0.89093 / 0.87805 | 0.89593 / 0.89895 | 0.89800 / 0.90273 |
| NUS-Object | vMSTF | .885 / .884 | 0.89364 / 0.88734 | 0.90157 / 0.91238 | 0.90221 / 0.91084 |
| NUS-Scene | MSTF | .905 / .817 | 0.86097 / 0.78938 | 0.86953 / 0.81454 | 0.87010 / 0.81605 |
| NUS-Scene | vMSTF | .903 / .809 | 0.86203 / 0.79440 | 0.86847 / 0.81398 | 0.86860 / 0.81372 |

Both tensor methods exceed the published accuracy and AUC means simultaneously for Yeast and NUS-Object in both cohorts. On NUS-Scene the vMSTF AUC is above the paper reference, while MSTF AUC falls short in both cohorts. Scene accuracy remains roughly 3.4–3.5 percentage points below the paper for both models.

## What do the interactions add?

The following means use all ten permutations. The ridge control has its own validation search over identical feature columns. The zero-interaction diagnostic takes a fitted function f and evaluates f(x,0) + f(0,y) − f(0,0) in the two preprocessed views. This removes the bilinear component while preserving the fitted bias and both main effects. It differs from refitting the linear control. Win counts use strict per-split improvement out of ten.

| Dataset | Method | ACC / AUC | Same-input ridge | Zero interactions | ACC / AUC wins over ridge |
|---|---|---|---|---|---|
| Yeast | MSTF | 0.81741 / 0.73503 | 0.81668 / 0.73374 | 0.81757 / 0.73473 | 6 / 8 |
| Yeast | vMSTF | 0.81841 / 0.73336 | 0.81668 / 0.73374 | 0.81816 / 0.73270 | 8 / 5 |
| NUS-Object | MSTF | 0.89696 / 0.90084 | 0.89907 / 0.90876 | 0.89607 / 0.90042 | 1 / 0 |
| NUS-Object | vMSTF | 0.90189 / 0.91161 | 0.89907 / 0.90876 | 0.89171 / 0.90817 | 9 / 9 |
| NUS-Scene | MSTF | 0.86982 / 0.81529 | 0.86852 / 0.81651 | 0.86967 / 0.81514 | 8 / 5 |
| NUS-Scene | vMSTF | 0.86853 / 0.81385 | 0.86852 / 0.81651 | 0.86865 / 0.81455 | 6 / 0 |

NUS-Object vMSTF shows the clearest contribution from the bilinear terms. It improves accuracy by 0.01018 and AUC by 0.00344 over its zero-interaction version, winning on each metric in nine of ten splits. The effect is smaller on Yeast. The same-feature ridge control also beats both paper targets on Yeast and NUS-Object, pointing to the importance of supervised preprocessing. On Scene, ridge has the highest average AUC and removing vMSTF interactions slightly raises both metrics. These are descriptive comparisons on overlapping permutations.

## Efficiency and numerical checks

One Cholesky factorization per view serves every task and all training deletions. Let R be the inverse regularized training Gram matrix and let v = R 1. After removing the intercept, P = R − vvᵀ / (1ᵀv). For a fixed kernel, the deleted prediction for training row i is Yᵢ − (P Y)ᵢ / Pᵢᵢ. [The tests](../tests/test_refine.py) compare this calculation against explicit refits with an intercept, perturb individual labels and held-out feature rows, and verify interaction removal.

The extra kernel stage requires quadratic memory in training size and a cubic dense factorization per view. The CSV records `prep_seconds` once per split, repeated across its rows, plus `search_seconds` including the selected fit and `fit_seconds` for the selected candidate alone. Runs used single-threaded BLAS on a shared CPU. Raw times from different cohorts or previous runs do not establish a speedup.


A microbenchmark on a fixed 256-row kernel with 14 targets gave median CPU times of 8.136 ms for analytic deletion and 513.570 ms for explicit per-row Cholesky refits, a 63.12× ratio. The maximum prediction discrepancy was 1.39e-15. This measures the deletion stage alone, using five alternating repetitions after warm-up and excluding kernel construction. The following command reproduces the check.

```sh
python -c 'from tests.test_refine import benchmark; benchmark()'
```

## Validation-only checks

All 30 selected MSTF fits reached their 80-iteration cap. To examine the effect, [refine_audit.py](../experiments/refine_audit.py) repeats the fixed selected parameters on seeds 0, 1 and 2 with an extended budget of 1,000. It uses training and validation rows for these fits. Neither the original selections nor their test scores are changed. The [per-run audit](../results/refine_audit.csv) includes the stopping iteration and relative objective change.

| Dataset | Mean objective at 80 → extended | Validation ACC / AUC at 80 | Validation ACC / AUC extended | Extended stopping range |
|---|---|---|---|---|
| Yeast | 5.92094 → 5.77474 | .82158 / .74655 | .81892 / .74066 | 82–508 |
| NUS-Object | 2.32129 → 2.06953 | .89726 / .89835 | .90131 / .90410 | 238–309 |
| NUS-Scene | 6.26574 → 6.13117 | .86767 / .79845 | .86633 / .79531 | 179–220 |

The longer runs reached the relative stopping tolerance and lowered the training objective in all nine cases. Only Object improved both mean validation metrics. This check does not imply that 80 iterations is generally optimal.

### Scene reconstruction

The paper gives 16,406 rows and descriptor widths ranging from 63 to 224. [Supplement §8](https://github.com/xywang27/MSTF/blob/fbe8359e5d50ac975b83cf25c6bd0770b61521ea/Supplement.pdf) lists widths 64, 144, 73, 128 and 225. It mentions beach, building and road but omits the complete class list. The reconstructed pool matches the counts from the [SPLIT loader](https://github.com/futuresun912/SPLIT/blob/master/utils/load_nus_scene.m), which selects labels present in at least 5% of 17,463 official training rows before discarding rows with no retained label. The resulting 16,404 rows have 3.138 positive labels per image on average. The per-label majority accuracy computed on this entire pool is .83249, a descriptive statistic.

| Class | Positive rows | Class | Positive rows | Class | Positive rows |
|---|---:|---|---:|---|---:|
| beach | 1,438 | mountain | 1,307 | sky | 11,995 |
| buildings | 1,991 | ocean | 2,583 | snow | 1,189 |
| clouds | 9,537 | plants | 1,398 | sunset | 2,692 |
| grass | 2,155 | reflection | 2,081 | water | 7,408 |
| lake | 3,448 | road | 1,039 | window | 1,212 |

None of the 634 descriptors is constant. The final columns of the five blocks have 6,659, 192, 14,222, 11,779 and 15,560 distinct values. A [629-column sensitivity check](../results/refine_trim.csv) removes these five contributions at the fixed 80-iteration settings on the same three validation splits. Mean ACC / AUC changed from .86767 / .79845 to .86833 / .79593. This small change does not explain the Scene accuracy gap. The exact paper inputs, class definitions and sample IDs remain unverified. The diagnostic uses the new kernel representation, while the paper used PCA.

```sh
python -m experiments.refine_audit data --results rerun_refine.csv -o rerun_audit.csv
python -m experiments.refine_audit data --results rerun_refine.csv --trim -o rerun_trim.csv
```
