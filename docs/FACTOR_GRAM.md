# Faster ALS for tasks with shared inputs

The default `fit_mstf(..., solver="als")` can now avoid constructing one
factor-design row for every scalar response. The update solves the same
ridge subproblem in the same order. The gate update, the loss normalization,
the alternating core solve and the stopping condition are unchanged.
`solver="als_direct"` keeps the previous explicit implementation available
for comparison. Other solvers, including the supervised Scene pipeline,
do not use this change.

## Computation

Consider a group of $n$ rows and $T$ tasks, a view with $d$ augmented
coordinates and rank $r$. Let $x_i$ be the augmented row, $s$ the current
gate vector and $H_i$ the $r$ by $T$ derivative of task scores with respect
to the projected row. It is recomputed from the current core and all
other view factors at every update. The direct design has $nT$ rows and
$dr$ columns. For row $i$ and task $t$, its $(a,u)$ column contains
$x_{ia}s_a H_{iut}/\sqrt{n}$. Thus each group contributes

```math
G_{(a,u),(b,v)} = \frac{s_a s_b}{n}\sum_i x_{ia}x_{ib}(H_i H_i^\top)_{uv},
\qquad
q_{(a,u)} = \frac{s_a}{n}\sum_i x_{ia}(H_i y_i)_u .
```

[The implementation](../mstf/factor_gram.py) first contracts the tasks, then
multiplies two thin tables of distinct symmetric pairs. Only $a\le b$
and $u\le v$ need to be computed. The feature products stay fixed
throughout training. A lookup recovers both orderings of each pair.
The solver sums the contributions across groups, preserving the
individual $1/n$ weights, then adds $2\lambda_2 I$ to the Gram matrix
and solves by Cholesky. Training supports unequal groups, more than two
views, zero gates and either value of $k$.

The direct Gram calculation scales as $O(nTd^2r^2)$. The new Gram
calculation takes $O(nTr^2+nd^2r^2)$ before the common solve. Rows
are processed in chunks. Across the views, the planner caches at most
four million feature products and two million lookup indices. Additional
work arrays include the current factor system and projected data.
The planner keeps direct ridge for small, wide or lightly shared
problems. It can also handle some factor designs exceeding the previous
12-million-entry limit when the packed system fits. A failed Cholesky
factorization falls back to the explicit solver subject to that limit.
Small floating-point differences can accumulate across nonconvex
iterations, particularly with poorly scaled data.

## Matched timing on NUS-Scene

[Eight paired runs](../results/factor_gram.csv) used the [reconstructed data](NUS.md),
seeds 620–627, 1,200 training rows, 400 unused validation rows and
400 test rows per split. Both methods used 39 training PCA coordinates
per view, all 15 tasks on shared images, supervised initialization,
rank 8 in both views, three penalties of 0.0001, $k=2$ and exactly four
ALS sweeps. Fit time includes input validation, initialization and cache
construction. It excludes PCA, data loading and scoring. After a warm-up,
the order alternated by seed using one BLAS thread and process CPU time.

| Measurement | Explicit ALS | Default ALS |
|---|---:|---:|
| Median fit time across splits | 5.50461 s | 0.51286 s |
| Peak traced allocations, separate run on seed 619 | 140,565,316 B | 33,945,904 B |
| Mean ACC / macro AUC | .86158 / .77715 | .86158 / .77715 |

All eight fits were faster. The median of the eight paired time ratios
was **10.23×**, ranging from 8.59× to 19.63× on this shared CPU.
The separate peak measurement used Python tracemalloc and excludes
untraced native buffers and other process memory.
The largest absolute gaps across all runs were 2.23e−16 in objective
history, 2.11e−14 in prediction and 2.17e−13 in expanded weights
(rounded up). All 48,000 binary decisions agreed. The fixed four-sweep
test measures computational equivalence. Both mean metrics remain below
the paper's .905 / .817.

## Measuring feature sparsity

`model.feature_norms()` returns a vector per view. Each element measures the
Frobenius norm of the corresponding weight slice over all other features
and tasks. Index zero denotes the constant prepended to each
augmented array. For example,

```python
import numpy as np
from mstf import fit_mstf

model = fit_mstf(groups, ranks=(8, 8), init="supervised")
order = [np.argsort(-v[1:]) for v in model.feature_norms()]
```

For factorized models, thin QR decompositions shrink the other modes
before contraction, since their orthonormal factors preserve slice
norms. A second thin QR on the transposed unfolding lets the target
factor act on a small matrix. This also works with rank-deficient
factors. The algorithm uses latent-sized tensors, even for products
of input dimensions much too large for `weights()`. vMSTF reduces
its existing coefficients directly. [Restricted models](../mstf/restricted.py)
sum squared coefficients only on allowed tuples. These are diagnostics
of the learned coefficients, independent of gate parameterization.
A small norm alone is not evidence that a feature can be removed without
changing predictions on a particular dataset.

### Positive and negative controls

[The feature experiment](../experiments/synthetic/feature_support.py) adds a simulation distinct
from the paper's synthetic setup. Twelve seeds (6410–6421) each generate
192 training rows and 1,000 independent test rows for 18 tasks.
Three independent Gaussian views contain 10, 11 and 12 features.
In each view, four uniformly sampled coordinates carry two orthonormal
directions. A linear combination of the six projected coordinates gives
the additive control. A linear combination of the eight three-view products
gives the interaction control. Each task has unit population signal variance.
Within a seed, both controls use the same rows, active features and Gaussian
training noise (standard deviation .05). RMSE is evaluated on noiseless
test responses.

MSTF uses at most 35 sweeps with $k=2$, relative tolerance 1e−5 and all
penalties .001. We compare to linear ridge on the original coordinates
with a penalized constant and penalty .001. Rank 2 represents the two
directions of a pure product. We added rank 3 as a capacity check after
the initial rank-2 run, because fitting all additive terms also requires
a constant direction in each view. [All 96 fits](../results/feature_support.csv)
are included. No candidate is selected from these test results.

| Signal | Rank | Initialization | Feature AUC | MSTF RMSE | Ridge RMSE | Lower MSTF RMSE / 12 |
|---|---:|---|---:|---:|---:|---:|
| Product | 2 | Random | 1.00000 | .01235 | 1.10132 | 12 |
| Product | 2 | Supervised | .99405 | .04169 | 1.10132 | 12 |
| Product | 3 | Random | 1.00000 | .02529 | 1.10132 | 12 |
| Product | 3 | Supervised | 1.00000 | .02307 | 1.10132 | 12 |
| Additive | 2 | Random | .95003 | .71603 | .023245 | 0 |
| Additive | 2 | Supervised | .97941 | .63826 | .023245 | 0 |
| Additive | 3 | Random | .91162 | .36298 | .023245 | 4 |
| Additive | 3 | Supervised | 1.00000 | .02462 | .023245 | 3 |

Feature AUC ranks the planted active coordinates by slice norm, excluding
the constant and averaging over the three views. It measures ranking,
not exact zero recovery. Across the 96 fits the maximum discrepancy
against explicit weight norms was below 2.23e−15. All four configurations
had lower RMSE than ridge when the signal was a product.
Linear ridge had the lowest mean error on the additive controls. The
large sensitivity to rank and initialization in that setting limits
what can be inferred about other datasets.

## Reproduction

Prepare [NUS-Scene](NUS.md) in `data` for the timing study.
The support controls and unit tests are self-contained.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_factor_gram
python -m experiments.benchmarks.factor_gram_study data -o rerun_factor_gram.csv
python -m experiments.synthetic.feature_support -o rerun_feature_support.csv
```
