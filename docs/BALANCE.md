# Batched alternating updates and exact scale optimization

Use `solver="paired"` for the same two-view alternating updates as
`solver="als"` when every group has the same sample count and number
of target columns. The rows themselves can differ. The implementation
batches group contractions, reuses projections and computes training
loss from the same designs as the core solves. One core is still fitted
per task. The [implementation](../mstf/paired_als.py) checks design sizes before
allocation. Use the general solver for ragged groups or more views.

The optional `solver="balanced"` adds an exact scale minimization after
each sweep. For both modes, the MATLAB/Octave wrapper accepts the same
name as its fifth argument. The [rank search](../experiments/synthetic/rank_path.py) accepts
the same solver names and retains its original default.

```python
from mstf import fit_mstf
from experiments.synthetic.rank_path import rank_path

model = fit_mstf(groups, ranks=(4, 4), solver="balanced")
selected, history = rank_path(groups, solver="balanced")  # high signal only
```

## Why scale optimization works

At fixed predictions there are many equivalent units for the two
factors and core. For positive u and v, replacing A, B, G by uA, vB,
G/(uv) preserves every A Gₜ Bᵀ. Profiling the multiplicative gates gives
a row penalty homogeneous of degree q = 2k/(k+2), where k is 1 or 2.
Write C₁ and C₂ for the current profiled view penalties and C₀ for the
penalty on the core. Minimize the following function of u and v.

```math
C_1 u^q + C_2 v^q + C_0 (uv)^{-2}
```

For positive costs this function is strictly convex in log u and log v.
The minimum satisfies q C₁ u^q = q C₂ v^q = 2 C₀ / (uv)².
Compute log h = [q log(2 C₀/q) + 2(log C₁ + log C₂)] / (q + 4)
and log u = (log h − log C₁)/q, with the corresponding formula for v.
Zero costs skip the rescaling. This step cannot increase the objective
in exact arithmetic. The next sweep starts in different units, so later
predictions can change. Tests check scale optimality, full objective
reconstruction, zero signals, unequal factor widths, multi-column
targets, and agreement with the original ALS updates.

## Independent rank searches

We repeated the [existing protocol](RANK_PATH.md) on 24 new problems,
eight per width (7640–7647, 7650–7657, 7660–7667). All three methods use
the same vMSTF pilot, starts, penalties, tolerance, 140-sweep cap per rank,
and relative training error threshold .001. Solver order rotates by draw.
All identified the planted width on 24/24. Every method achieved support
AUC 1. The table reports mean support F1 and mean population relative
RMSE, followed by median single-thread process CPU time for the complete
search including the pilot. F1 uses the fixed relative cutoff 1e−4.
Teacher information enters only evaluation.

| Width | ALS F1 | Balanced F1 | ALS RMSE | Balanced RMSE | ALS s | Paired s | Balanced s |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4 | .99950 | .99950 | .00013335 | .00009035 | .194 | .180 | .164 |
| 5 | .98894 | .99757 | .00022599 | .00015387 | .388 | .251 | .262 |
| 6 | .96752 | .98979 | .00038092 | .00022071 | .775 | .443 | .473 |
| All | .98532 | .99562 | .00024675 | .00015498 | .388 | .259 | .280 |

In the [paired results](../results/balance.csv), batching alone preserved all sweep
counts, F1 and RMSE. The maximum absolute change in the final objective
was 1.14e−13. Balancing reduced RMSE in all 24 draws, with F1 higher
in 11, tied in 12 and lower in one. Both modes were faster than the
original on 22 of 24 draws. The 37.2% reduction in mean relative RMSE
applies to the specified high-signal synthetic distribution.

On the authors' file (excluded above), all three identified width four,
with 126 active fibers and perfect F1 and AUC. Relative RMSE decreased
from .00020239 to .00017967 with balancing. This comparison uses the
rank-search initializer in all arms. The fixed-rank random initialization
in [synthetic.py](../experiments/synthetic/synthetic.py) has a different baseline.

## Faster vMSTF pilot

`fit_sparse_start(groups, symmetric=True)` uses the Cholesky factor
to compute one triangle of the inverse with LAPACK POTRI and mirrors it.
This avoids solving against a full identity matrix. Equal row counts
allow the triangular indices to be shared. The [pilot](SPARSE_START.md)
and three-sweep Eq. (9) fit otherwise use the same settings.
The [20 fresh draws](../results/pilot_timing.csv) at width four (7900–7919) gave
median CPU times .08089 s and .06141 s, a 1.32× ratio including the final
fit. The new path was faster in 17 draws. The largest relative Frobenius
difference in fitted weights was below 1.90e−14. Mean F1 was .92201.
The trials alternate order after warm-up. This optional improvement was
timed separately and is excluded from the rank-search speedups above.

## Reproduction

Obtain [the original synthetic file](guide.md#synthetic-evidence).
Run from the repository root with a single BLAS thread.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest tests.test_paired_als tests.test_sparse_start
python -m experiments.synthetic.balance_study data/synthetic.mat -o rerun_balance.csv
python -m experiments.synthetic.pilot_timing data/synthetic.mat -o rerun_pilot_timing.csv
```
