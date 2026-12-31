# Memory use of supervised Yeast features

[Feature construction](../experiments/refine.py) · [Kernel ridge solver](../mstf/aligned.py) · [Checks](../tests/test_kernel_speed.py) · [Benchmark](../experiments/benchmarks/kernel_speed.py) · [Measurements](../results/kernel_speed.csv)

## Method

This optimization keeps the [original supervised feature map](REFINE.md).
Each view averages Gaussian kernels on raw and normalized rows. Bandwidths
use the median of the entire training distance matrix, including its
diagonal. The kernel ridge fit has a free intercept and a penalty of 2.
It returns leave-one-out scores for the training rows and full-fit scores
for the other rows. Training scores determine column means and scales.
The [cosine smoother](SMOOTHING.md) is a separate experiment.

Three changes reduce allocation and computation.

- Training rows selected by a one-dimensional integer array already
  form a private distance copy. Partition it in place to find the median.
  Slices still use a copy so that kernel entries retain their order.
- Accumulate the mixture in the first component's buffer, converting
  to float64 if needed. Release the kernel before constructing the next
  view. The same operations apply to the NUS mixtures.
- When the first rows are the training rows in order, copy the Gram block
  directly into the Cholesky input and multiply coefficients only against
  the remaining query rows. Training predictions use the diagonal deletion
  formula. Other training row orders still use indexed extraction.

The dense kernel and the cubic Cholesky solve remain. A single-threaded
run gives the following measurements on the full Yeast dataset.

| Median per split | Earlier | Updated |
|---|---:|---:|
| CPU time | 515.9 ms | 478.4 ms |
| Traced peak | 87.04 MiB | 71.00 MiB |

Peak allocation fell by 18.4%. The median of the paired time ratios
was 1.07×. Eight of ten splits were faster. Two slowed down, so the
timing improvement is modest and variable. All 676,760 standardized
feature values matched exactly on this machine. This comparison
measures preparation cost and numerical agreement only.

The ten splits use seeds 17000–17009. Each pair runs the current and prior
implementations in separate Python interpreters, alternating order by split.
Each run uses 1,450 training rows, 484 validation rows and 483 test rows,
with targets supplied only for the training rows. We trace peak allocations
with Python's `tracemalloc` in a warm-up, then time three calls without
tracing and record their median process CPU time. Tracing may miss native
allocations. Timings include both standardized views and exclude imports,
file reads, splitting, model fitting on the prepared views and scoring.
The run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0 on a shared CPU.

## Reproduce

The first command summarizes the archived run. To repeat, put
[yeast.mat](YEAST.md#reproduce) in `data/` and use a new output path.
The benchmark checks both views on every row and fails if any absolute
difference exceeds 1e-10.

```sh
python -m experiments.benchmarks.kernel_speed
git worktree add --detach ../mstf-v16 f5dc37be2d2435b6035c28e150eebae3341b97c7
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.kernel_speed --yeast data/yeast.mat --baseline ../mstf-v16 -o repeat_kernel_speed.csv
```
