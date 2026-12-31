# Scoring shared query rows

[Implementation](../mstf/model.py) · [Checks](../tests/test_query.py) ·
[Benchmark](../experiments/benchmarks/query.py) · [Measurements](../results/query.csv)

For an explicit-core MSTF or vMSTF model, `model.predict(views)` returns a
row-by-task matrix. Each input view contains the same rows in the same
order. Use `batch_size=128`, for example, to limit how many rows are
converted to double precision and projected at once. Input arrays and the
returned score matrix still need storage. For task-specific rows in two
views, use `model.predict_tasks(views)`.

## How the calculation changes

For each MSTF view the first factor row provides the intercept, so the
projection can use the original input without adding a column of ones.
For vMSTF each batch includes the constant features.

The earlier predictor built a row product with K columns. For T tasks
and a split into contiguous groups of widths A and B, where K = AB,
we can instead multiply the first group by the core reshaped to
A × (BT). Each row of the other group then contracts with its own
B × T partial scores. This preserves the ordering of interaction terms.
The solver minimizes A + B + BT across possible cuts and uses the
split if this estimate is at most K/2 and K ≥ 128. For six views of
width four and eight tasks it selects A = 256 and B = 16, reducing
the estimated row width from 4,096 to 400. This is a storage heuristic.
Actual speed depends on dimensions, batch size and the BLAS library.
Changed summation order may affect scores near a threshold.

## Synthetic benchmark

Each layout uses eight independent random models and query sets (seeds
14000–14007), each with 1,200 rows and eight tasks. The baseline runs
the previous augmented full-product predictor. Both use their own default
batch sizes. For each pair we discard one warm-up, alternate the order
over seven timed repetitions, then compare median process CPU times.
The table reports medians of the eight paired ratios. Peak temporary
allocations are median Python-traced peaks during warm-up and may
exclude native library allocations.

| Model | Views × raw features | Width per view | Speedup | Faster pairs | Peak MiB before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| MSTF | 3 × 16 | 3 | 1.25× | 7/8 | 1.01 → 0.54 |
| MSTF | 2 × 256 | 4 | 1.44× | 8/8 | 5.05 → 0.35 |
| MSTF | 6 × 16 | 4 | 9.66× | 8/8 | 39.44 → 3.96 |
| vMSTF | 2 × 32 | 33 | 3.78× | 8/8 | 10.69 → 3.10 |
| vMSTF | 6 × 3 | 4 | 10.54× | 8/8 | 38.55 → 3.96 |

Across 384,000 scores the largest absolute difference was 2.49 × 10⁻¹⁴.
All decisions at 0.5 agreed. The benchmark isolates prediction and uses
no training or labels. It does not measure prediction accuracy or training
speed on the paper's datasets.

## Reproduce

The command without arguments summarizes the archive. Use a new output
path to repeat the benchmark on your own hardware.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_query
python -m experiments.benchmarks.query
python -m experiments.benchmarks.query -o rerun_query.csv
```
