# Two-view MSTF training with L-BFGS

[Solver](../mstf/model.py) · [Checks](../tests/test_fit_speed.py) ·
[Benchmark](../experiments/benchmarks/fit_speed.py) ·
[Measurements](../results/fit_speed.csv)

The `solver="lbfgs"` option jointly optimizes gates, factors and the task
cores for $k=2$. The two-view objective now reads the parameter vector
through reshaped slices. For projected views $A$ and $B$, it forms the
row products $Z_{i,jr_2+q}=A_{ij}B_{iq}$ directly in C order, with
zero-based indices and $r_2$ the width of $B$. This operation has no
summation. The objective
preserves the order of the score, core gradient and view gradient
contractions. Roundoff in a different reduction order can change
long nonconvex optimizer trajectories.

The score buffer becomes the residual in place. The first view's
sample-by-rank-by-task derivative is released before allocating the
second one. Either derivative can still be large, and the original
size limits remain in force. The objective, regularization, stopping
rules and initialization are unchanged.

## Full fits

Each pair uses the same training rows and the same supervised
initialization. We swap only the [objective evaluation](../experiments/benchmarks/fit_speed.py)
between the earlier implementation and the new one. Timing includes
input checks, initialization, all L-BFGS iterations and model assembly.
It excludes data loading, kernel PCA and prediction. The current
optimizer output unpacking is shared by both paths.

We use seeds 16000–16007 and the [mapped feature protocol](guide.md)
with 60% training rows. Both data sets have two projected input views
of widths 64 and 16. We center targets on the training rows, set all
three penalties to .0001, and report both rank fractions separately.
No target from a held-out row selects an option. The test inputs
provide queries for numerical comparison only.

After a warm-up with allocation tracking, we alternate the order for
five pairs per split and keep the median process CPU time for each
method. The table reports medians across eight splits. We compute
speedup as the median of the eight paired time ratios. Peak allocations
come from Python's `tracemalloc` on the warm-up and may exclude native
allocations. The run used a single BLAS thread on an AMD EPYC 9V74,
Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

| Dataset | Rank fraction | CPU ms before → after | Speedup | Faster splits | Peak MiB before → after |
|---|---:|---:|---:|---:|---:|
| Emotions | .15 | 57.15 → 46.18 | 1.20× | 8/8 | 0.72 → 0.72 |
| Emotions | .25 | 281.51 → 259.49 | 1.05× | 4/8 | 1.14 → 1.12 |
| Yeast | .15 | 95.25 → 63.87 | 1.34× | 8/8 | 3.20 → 3.00 |
| Yeast | .25 | 536.40 → 573.01 | 1.15× | 7/8 | 5.04 → 4.61 |

The .15 runs had consistent speedups. Gains at .25 varied. In particular,
Yeast at .25 had a higher median time across splits even though seven
individual splits were faster. Seed 16007 rose from 485 to 690 ms.
The median of paired ratios and the ratio of medians can differ when
iteration counts and runtimes vary across splits.

The complete objective histories matched exactly in all 32 pairs.
All 119,616 query scores matched exactly, with zero changes to decisions
at the 0.5 threshold. This measures numerical agreement and fitting
cost. It provides no new evidence about predictive accuracy.

## Reproduce

The first two commands use the checkout only. For the last command,
place `emotions.mat` and `yeast.mat` in `data/` as described in
[the data guide](guide.md). Use a new output path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_fit_speed
python -m experiments.benchmarks.fit_speed
python -m experiments.benchmarks.fit_speed data -o repeat_fit_speed.csv
```
