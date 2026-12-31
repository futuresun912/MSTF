# Faster working-set fits for vMSTF

[Solver](../mstf/screened.py) · [Tests](../tests/test_screened.py) · [Benchmark](../experiments/benchmarks/screened_speed.py) · [Paired measurements](../results/screened_speed.csv)

The [two-view solver](YEAST_WIDE.md#working-set-solver) still optimizes
the full quadratic-gate objective. It now checks whether each omitted
product can violate the optimality condition before recomputing all
of its correlations. The calling convention and tolerance are unchanged.

## Why the dual gap still covers every product

Let x be a cross-view product, R the current residual matrix and S
the previous one. Given an upper bound B on the previous correlation
norm, the triangle inequality gives

```math
\frac{\|x^\top R\|_2}{n}
\le B + \frac{\|x\|_2 \|R-S\|_2}{n},
\qquad B \ge \frac{\|x^\top S\|_2}{n}.
```

The first round measures every correlation. Subsequent rounds use
the spectral norm of the residual change for up to 32 tasks and the
Frobenius upper bound for more tasks. We add a margin for rounding.
A bound below the group penalty cannot change the dual scaling or
trigger a new term. We keep that bound for the next round. We recompute
all uncertain correlations in small blocks, so a previously inactive
product can still enter later.

The solver uses a full scan for small product sets, large temporary
buffers, extreme product norms or when over 20% of the products
remain uncertain. It computes the matrix of squared product norms
from the two squared views without forming the full design.
The working design copies main effects directly and gathers only
current products. The bias is handled separately.

If a batch of violations would exceed the working memory limits, the
solver first adds a subset with the largest violations. It checks all
products again after solving the reduced problem. A dense solution can
still exhaust the available width and raise a memory error. Always check
`model.converged` before relying on the tolerance.

## Paired Yeast measurements

Each seed from 18100 to 18109 uses the same training rows and features
as the [wide Yeast study](YEAST_WIDE.md). Both solvers receive the
same two training matrices and centered targets. We time three separate
full fits at group penalties .0005, .00075 and .001, excluding feature
preparation, validation and prediction. The order alternates by seed.
A separate call at .0005 measures peak traced allocation, excluding
preallocated inputs. Python's tracemalloc can miss native allocations.

| Metric | Earlier median | Updated median | Median paired ratio | Lower on |
|---|---:|---:|---:|---:|
| CPU time for three fits | .964 s | .657 s | 1.32× | 9/10 |
| Peak allocation for one fit | 15.49 MB | 9.52 MB | 1.62× | 10/10 |

All 30 paired fits converged. The iteration counts, absolute dual gaps
and all 406,140 validation and test scores agreed exactly on this
machine. Peak traced allocation fell by 38.3% at the paired median.
Ratios use earlier divided by updated within each split. Timing varies
with hardware and load. Two development passes on these splits yielded
1.62× (9/10 faster) and 1.50× (10/10 faster) with the same numerical
agreement. The CSV records the final pass after additional safeguards
for narrow integer iteration limits and extreme gate penalty ratios.
The run used Python 3.12.16, NumPy 2.3.5,
SciPy 1.17.0 and one BLAS thread.

## Reproduce

The first command summarizes the archive. For new timings, place
[yeast.mat](YEAST.md#reproduce) in `data/` and supply a fresh output
path. The benchmark imports the earlier working-set solver from the
specified checkout and uses the current package for shared helpers.

```sh
python -m experiments.benchmarks.screened_speed
git worktree add --detach ../mstf-v18 91711b31334bb74c243e8ccff84b3acd515dcfc0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.screened_speed --data data/yeast.mat --baseline ../mstf-v18 -o repeat_screened.csv
python -m unittest tests.test_screened
```
