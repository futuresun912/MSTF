# Prediction with selected products

[Implementation](../mstf/restricted.py) · [Tests](../tests/test_restricted_predict.py) ·
[Benchmark](../experiments/benchmarks/restricted_predict.py) · [Paired timings](../results/restricted_predict.csv)

The same predictor serves [masked fits](MASKED.md) and [compact vMSTF](COMPACT.md).
Use `model.predict(query_views, batch_size=512)` to score 512 rows at a time.
Each view must have the training column order and the same row count as
the others. Input rows and fitted coefficients remain unchanged.

Previously each view was converted to float64 and augmented with an
intercept for **all** queries before batching. Now each block checks
every input value, including unused columns. Only selected products
enter the float64 design. The canonical additive and diagonal label
masks copy the two sets of main effects and compute any paired products
directly into the design. Arbitrary masks write the first active column
of each term and multiply subsequent columns in view order. A small
single-block query with at most 8,192 combined augmented and product
entries uses the original gather to avoid planning overhead.

By default the block size targets at most two million entries in the
design or the widest individual view, with a minimum of one row. The
returned score array still contains all rows. Gathering arbitrary
products can require temporary index and column arrays. This optimization
leaves the fitting code and the product set unchanged.

## Synthetic comparisons

All cases use 14 outputs and eight seeds (18000–18007). The first three
use 14 columns in each of two views and 43 terms. The sparse case uses
two 39-column views, the constant, 78 main effects and 35 randomly
chosen products in shuffled order. The wide case uses four noncontiguous
float32 views of width 128 and 72 selected products. Other cases use
float64 inputs. These are prediction workloads with random coefficients.
They measure computation and numerical agreement only.

| Rows and mask | Batch | CPU ms before → after | Paired speedup | Peak KiB before → after |
|---|---:|---:|---:|---:|
| 16 diagonal | Default | .0302 → .0364 | .83× | 21.2 → 18.9 |
| 483 diagonal | Default | .1293 → .0847 | 1.54× | 495.5 → 217.1 |
| 8,192 diagonal | 512 | 2.5005 → .9997 | 2.50× | 3,165.0 → 1,126.2 |
| 400 sparse | Default | .2189 → .2200 | .96× | 1,011.1 → 595.9 |
| 4,096 wide | 512 | 23.2512 → 5.7892 | 4.04× | 32,929.5 → 1,235.8 |

All 1,476,944 scores were identical on this machine. Traced allocation
fell on all five workloads. The larger diagonal and wide cases were
faster on all eight seeds each. Small workloads did not consistently
benefit. The 16-row case cost an additional 6.2 microseconds at the
median and the 400-row sparse case cost an additional 1.1 microseconds.
Timings vary with machine load and numerical libraries.

The benchmark loads the baseline predictor from a separate checkout and
uses the current package for shared imports. The input augmentation
helper used by the baseline is unchanged. After a warm-up with Python
tracemalloc, seven paired trials alternate order for each seed. Times
are process CPU medians across trials and then seeds. Ratios are
medians of within-seed ratios. Peaks include the result but exclude
the preallocated input matrices and model. Native allocations can be
missed. The run used Python 3.12.16, NumPy 2.3.5 and one BLAS thread.

## Reproduce

Run the first command to summarize the stored measurements. To rerun,
use a new worktree and a new CSV path.

```sh
python -m experiments.benchmarks.restricted_predict
git worktree add --detach ../mstf-v17 32d7386e95714eaf64c8d4947e2c998ae50a5d84
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.benchmarks.restricted_predict --baseline ../mstf-v17 -o repeat_predict.csv
python -m unittest tests.test_restricted_predict
```
