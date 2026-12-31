# Training vMSTF with shared gates and unequal groups

[Solver](../mstf/model.py) · [Ridge statistics](../mstf/aligned.py) ·
[Tests](../tests/test_product_fit.py) · [Benchmark](../experiments/benchmarks/product_fit.py) ·
[Results by seed](../results/product_fit.csv)

The default `fit_vmstf` reuses fixed feature products across gate updates.
Different groups can have different numbers of rows and tasks. Each group
chooses its own ridge calculation. All groups contribute to one shared
gate update after a complete sweep. This applies to either value of
`k` and to custom initial gates. MSTF's latent-factor training is unchanged.

## Computation

For an interaction design $X$ with $n$ rows and $p$ columns, targets $Y$
and diagonal gates $S$, the active columns solve

```math
(S X^\top X S + 2n\lambda_2 I) C = S X^\top Y, \qquad W = S C.
```

When $n \geq 2p$, the design has at least 4,096 entries and multiple
iterations are allowed, the solver can reuse the Gram matrix, right-hand
side and squared target norm from the aligned solver. Across all groups
the Gram matrices and right-hand sides have a combined budget of four
million entries. Each step extracts and scales only the active system.
A near-perfect fit recomputes residuals on the original rows to avoid
cancellation. Cholesky failure triggers the row solve.

Other groups use the original row solver, including its sample-space
and iterative options. A subset of active columns is gathered once and
scaled in place. Each group writes into its own slice of the coefficient
matrix. Scaled designs are released between groups. The original full
design is still stored, so the existing interaction size limit remains.

## Paired measurements

Synthetic data use the product of two features in each of the first two
views with random task weights and additive Gaussian noise. Each case
uses seeds 15000–15007, unit initial gates, penalties (.002, .005), $k=1$
and twelve sweeps with zero relative tolerance. Every run completed all
twelve sweeps. The reference repeats the earlier row solver. Both include
validation of inputs, design construction and training.

| Raw features by view | Rows × tasks by group | CPU ms before → after | Paired speedup | Faster seeds | Peak MiB before → after |
| --- | --- | ---: | ---: | ---: | ---: |
| 9, 9 | 2400 × 8 | 29.11 → 5.27 | 5.94× | 8/8 | 7.48 → 2.43 |
| 5, 5, 2 | 1360 × 4, 900 × 3, 80 × 1 | 36.93 → 17.75 | 2.57× | 8/8 | 3.91 → 2.60 |
| 32, 32 | 180 × 6 | 37.83 → 33.97 | 1.07× | 6/8 | 6.21 → 3.68 |

Each seed uses one warm-up with Python allocation tracing followed by
five paired CPU timings in alternating order. Times are medians across
seeds of within-seed medians. Speedup is the median of paired ratios.
Traced peaks may exclude native allocations. For the wide case, the main
benefit was reduced peak memory.

Across 17,600 held-out scores the largest absolute gap was 3.38 × 10⁻¹⁴.
Objective histories differed by at most 1.12 × 10⁻¹⁴. All final active
sets agreed at the existing 10⁻¹² cutoff. Different floating-point
reductions may affect marginal gates or stopping on other data. This
benchmark measures computation only.

## Reproduce

From the repository root, print the archive summary or specify a new
output file to run the paired timings.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_product_fit
python -m experiments.benchmarks.product_fit
python -m experiments.benchmarks.product_fit -o repeat_product_fit.csv
```
