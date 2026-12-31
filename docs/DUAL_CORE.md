# Sample-space ALS for many latent products

Use `solver="dual"` when the product of ranks is large relative to the
number of training examples in each group. The solver keeps the same
factor updates and ridge penalties as the general alternating solver.
For small rank products the usual `solver="als"` often trains and
predicts faster.

```python
from mstf import fit_mstf

model = fit_mstf(groups, ranks=(4,)*6, solver="dual", init="supervised")
scores = model.predict(query, batch_size=128)
importance = model.feature_norms()
```

Each entry of `importance` contains the Frobenius norms of weight slices
for that view, summing over all other features and all tasks. Index zero
is the constant. To inspect a small dense model, use `model.materialize()`
or `model.weights()`. Both have size checks. The dual model stores the
projected training rows and dual coefficients. Treat saved models as
training-derived data. They are required to score new samples.

The [MATLAB/Octave bridge](../matlab/mstf_fit.m) returns cell arrays of references
and coefficients in dual mode. Scoring additional rows needs no Python
process.

```matlab
m = mstf_fit(views, targets, [.001 .001 .001 .4], query, 'dual');
p = mstf_dual_predict(m, query, 64);
assert(norm(p - m.predictions, 'fro') < 1e-8);
```

## Computation

For group g with n rows, let Zᵥ be its augmented v-th view times the
current factor. Write P for the row-wise tensor products of all Zᵥ.
In the ridge core solve, the n × n matrix K = PPᵀ equals the elementwise
product of ZᵥZᵥᵀ over views. The following equations use the repository's
per-task mean squared loss and core penalty c.

```math
A=(K+2ncI)^{-1}Y,\qquad G=P^\top A,\qquad
\min_G\;\frac{\|PG-Y\|_F^2}{2n}+c\|G\|_F^2
=c\,\mathrm{tr}(Y^\top A).
```

The [implementation](../mstf/dual_core.py) solves by Cholesky and stores the
Zᵥ and A for each group. It does not form P or G during fitting.
During one sweep, hold those references fixed. Let Uⱼ be the view
projections at the current point of the sweep. For mode v the score
derivative contracts the product of UⱼZⱼᵀ for j ≠ v with the per-row
outer products of Zᵥ and A. Earlier views use updated factors and
later views use the old ones, preserving the sequential ALS order.
Prefix and suffix products avoid division by kernel entries, including
zero. When caching would exceed six million entries, recompute these
products. Queries use the same kernel identity with all views included.

The tradeoff is quadratic sample storage per group and cubic
factorization time. The largest group may have at most 2,000 rows.
The ALS update still uses a design with one row per scalar response
and one column per entry of the current factor. Separate size checks
apply to this design and to stored projections. Normalize poorly scaled
features before training. Products of many kernels can underflow or
overflow even when the model fits comfortably in memory.

## Paired measurements

The [84 records](../results/dual_study.csv) use [five-task data](../experiments/synthetic/figure3.py)
with 100 independent rows per task, four raw features per view and
six draws per row in the table. The fitted rank is varied for a
computational stress test. In particular, ratios above .5 go beyond
the original tuning grid. Each fit uses the same supervised initialization,
penalties .001 and four sweeps with zero relative tolerance. Time is
median single-thread process CPU after a warm-up. Order alternates.
Scoring uses 128 independent query rows in batches of 64. Neither
solver sees query rows during training.

| Views | Rank | Product | Dense train ms | Dual train ms | Dense / dual | Dense / dual score ms |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 2 | 8 | 13.17 | 17.63 | 0.75× | 0.21 / 0.50 |
| 4 | 3 | 81 | 31.95 | 35.19 | 0.91× | 0.33 / 0.71 |
| 5 | 3 | 243 | 67.15 | 41.00 | 1.64× | 0.60 / 1.01 |
| 6 | 3 | 729 | 158.73 | 51.08 | 3.11× | 1.59 / 1.02 |
| 6 | 4 | 4,096 | 498.21 | 41.88 | 11.90× | 6.87 / 1.19 |
| 7 | 4 | 16,384 | 1,920.84 | 50.98 | 37.68× | 25.47 / 1.25 |
| 8 | 5 | 390,625 | — | 64.32 | — | — / 1.24 |
| 10 | 5 | 9,765,625 | — | 73.37 | — | — / 3.06 |

All 36 feasible pairs had maximum absolute objective-history and query
score differences below 1.90e−13 and 2.20e−12 respectively. Dense times
are omitted when an individual n × product-of-ranks design exceeds
the existing 25-million-entry limit. For ten views the dual model
stores 25,500 numbers for projected rows and coefficients, compared
with 48,828,125 numbers for the hypothetical explicit core. These
are representation sizes, excluding factors and working memory. Small
models can require more storage in dual form. This experiment tests
computational equivalence at fixed work, with no inference about
statistical accuracy at large ranks.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_dual_core
python -m experiments.synthetic.dual_study -o rerun_dual.csv
```
