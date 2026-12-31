# Solving each MSTF core inside L-BFGS

Both options use squared loss and k = p = 2. They optimize the
original factor and core penalties. The core is the conditional ridge
solution at **every** function evaluation, including line searches.
The only numerical optimization variables are the gates and factor
directions. Initial factors, including zeros, matter in this nonconvex
problem. These solvers are optional and the default remains ALS.

| Solver | Supported views | Main workspace per group | Result |
|---|---|---|---|
| profiled | 2 | n × R design and min(n, R)² normal matrix | Model |
| profiled_dual | ≥ 2 | n × n kernel products | DualModel |

Here n is the group sample count and R the product of latent widths.
Use the explicit version for low ranks on many samples, and the
implicit version for a large product of ranks and small n. Both allow
multiple outputs and unequal group sizes. The implicit solver limits
each group to 2,000 rows. The explicit path limits the smaller ridge
dimension to 4,096. [Tests](../tests/test_profiled.py) check analytical derivatives,
the normal equations, primal and dual agreement, gate penalties, and a
ten-view model that cannot safely materialize its core.

```python
from mstf import fit_mstf

model = fit_mstf(groups, penalties=(.001,)*3, ranks=(4, 4),
                 solver="profiled", init="supervised")
all_scores = model.predict(query)
# If each of T tasks has different query rows, use two T × n × d arrays.
per_task = model.predict_tasks(task_queries, batch_size=128)
```

The last method also accepts standard two-view vMSTF models with dense
cores. It returns a T × n array, computing only each task's own scores.
Implicit-core models use the [DualModel interface](DUAL_CORE.md).
Saved dual models contain training-derived projections and coefficients.

```matlab
% Two views
m = mstf_fit(X, Y, [.001 .001 .001 .2], Q, 'profiled');
% Two or more views
u = mstf_fit(X, Y, [.001 .001 .001 .2], Q, 'profiled_dual');
more_scores = mstf_dual_predict(u, Q);
```

## Variable projection

For each group, form the projections Zᵥ = XᵥFᵥ on the augmented inputs.
P contains the row-wise tensor products of Zᵥ. With a positive core
penalty c the following minimum is unique.

```math
\min_G \frac{1}{2n}\lVert PG-Y\rVert_F^2+c\lVert G\rVert_F^2,
\qquad G=(P^\top P+2ncI)^{-1}P^\top Y .
```

The derivative through the conditional optimum G vanishes by the ridge
normal equations. The [explicit solver](../mstf/profiled.py) differentiates
the squared residual with G fixed. For the implicit version use
K = PPᵀ, the elementwise product of the view Gram matrices. Write
A = (K + 2ncI)⁻¹Y. The minimized value is c tr(YᵀA) and its derivative
with respect to K is −c AAᵀ. The gradient in view v is

```math
-2c X_v^\top
\left[(AA^\top)\odot\prod_{j\ne v}^{\odot}(Z_jZ_j^\top)\right]Z_v.
```

Prefix and suffix products avoid dividing by individual kernel entries.
When the cached product count would exceed six million entries, the
gradient recomputes the other products per view. This trades speed for
bounded workspace.

Write each folded factor as diag(s)D. With penalties a and b, use
equally weighted optimization variables with coefficient √(ab).
The actual gate magnitude is |s|(b/a)^(1/4) and the direction rescales
inversely, absorbing the sign. The folded factor and total regularizer
are unchanged. The conditional core optimum gives no guarantee of
globally optimal factors or better generalization.

## Two-view NUS experiments

[Five repetitions](../results/nus_tasks.csv) (seeds 420–424) compare ordinary
joint L-BFGS to variable projection at identical starts, objectives
and stopping settings. The [study](../experiments/data/nus_tasks.py) uses the dimensions
from [Supplement §8](https://github.com/xywang27/MSTF/blob/fbe8359e5d50ac975b83cf25c6bd0770b61521ea/Supplement.pdf).
Each task draws 2,000 images, split into 1,200 training, 400 validation
and 400 test images. In the shared run the task IDs are identical.
In the separate run each task has its own random sample and split.
The paper describes sampling per task without specifying exact IDs.
The [Scene population](NUS.md) has two fewer rows than the paper.

PCA on the union of distinct training rows uses 39 coordinates per
view, normalized to training RMS .05. Fit centered labels and restore
the training prevalence before scoring at .5. Tune by mean validation
ACC and macro AUC using α in {.1, .2} and tied penalties in {1e−4, 1e−3}.
The four entries in the CSV follow (.1, 1e−4), (.1, 1e−3), (.2, 1e−4),
(.2, 1e−3). This is a subset of the paper grid. The pilot used only
training and validation data of seed 8125. Both methods use at most
1,000 iterations and a relative stopping tolerance of 1e−4.

| Dataset | IDs | Joint ACC / AUC | Profiled ACC / AUC | Median CPU s, joint → profiled | Ratio |
|---|---|---|---|---|---:|
| NUS-Scene | Shared | .86340 / .77429 | .86437 / .77864 | 1.652 → .465 | 3.55× |
| NUS-Scene | Separate | .86160 / .77998 | .86310 / .78656 | 7.967 → 5.299 | 1.50× |
| NUS-Object | Shared | .88979 / .87987 | .88907 / .87725 | 1.068 → .260 | 4.10× |
| NUS-Object | Separate | .88993 / .87794 | .88971 / .87711 | 3.711 → 1.896 | 1.96× |

The profiled method lowers the final training objective on all 80
matched configurations. Test AUC improves on Scene and declines on
Object in both protocols. All PCA means fall short of the published
MSTF means (Scene .905 / .817 and Object .892 / .891). Stronger
[supervised representations](SCENE_POOL.md) use different inputs.

Test rows never occur in the same task's training set. With separate
IDs, an average of 65.44% of Scene and 51.75% of Object task-test
entries refer to images used in training for other labels. Even PCA
can then see those rows in training. The shared run has zero overlap
and is the more direct check of unseen-image prediction. Interpret
these as two different evaluation settings. The data can recur across
repetitions. Timings include four fits and validation per run, excluding
PCA, loading and final evaluation. Solver order alternates by seed.

## Implicit-core stress test

The [scaling experiment](../experiments/benchmarks/profiled_study.py) uses a shared set of 100
Gaussian training examples with five responses, a rank-two multilinear
teacher, per-task training signal RMS one and additive Gaussian noise
of standard deviation .1. Independent evaluation uses 500 noiseless
queries per draw. Both implicit methods use supervised initialization
and all three penalties .001. Each runs 12 outer steps with zero
relative tolerance. A sweep and an L-BFGS step involve different work.
This deliberately overparameterized stress test goes beyond the paper
configuration.

| Views × features | Rank | Median train ms, ALS → profiled | Ratio | Mean objective, ALS → profiled | Relative RMSE, ALS → profiled |
|---|---:|---|---:|---|---|
| 3 × 9 | 3 | 31.16 → 18.28 | 1.70× | .13145 → .13447 | .5192 → .4385 |
| 4 × 19 | 4 | 75.91 → 24.31 | 3.12× | .06284 → .03666 | 1.1739 → 1.2416 |
| 6 × 39 | 5 | 269.81 → 41.89 | 6.44× | .09897 → .03477 | 1.0026 → 1.1135 |
| 8 × 63 | 6 | 1135.00 → 48.68 | 23.31× | .15317 → .03813 | 1.0012 → 1.0528 |

The [48 records](../results/profiled_study.csv) use six draws per shape and alternate
solver order after one warm-up. Relative RMSE divides the Frobenius norm
of the prediction error by that of the noiseless test signal. At four
or more views the profiled solver is faster and reduces the objective
more, yet has higher test error. Both means exceed the relative error
of a zero predictor in these three cases. Use validation to check the
rank, penalties and stopping budget before deploying these settings.
Hardware and CPU contention affect absolute times.

## Run

Use the [NUS data instructions](NUS.md). The stress test and unit tests
do not require a dataset.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v tests.test_profiled
python -m experiments.data.nus_tasks data -o rerun_tasks.csv
python -m experiments.benchmarks.profiled_study -o rerun_profiled.csv
```
