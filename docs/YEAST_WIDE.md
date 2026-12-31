# Wider unsupervised Yeast features

[Experiment](../experiments/yeast_wide.py) · [70 results](../results/yeast_wide.csv) · [Solver](../mstf/screened.py) · [Tests](../tests/test_screened.py)

Both tensor methods exceeded the [Table 3 reference means](../experiments/evaluate.py)
on ten new splits using kernel PCA features computed without labels.
The preprocessing, model selection and splits differ from the paper.
This experiment compares two pipelines and includes controls for
initialization and interaction terms.

## Held-out results

| Model | Earlier local map, ACC / AUC | Wide map, ACC / AUC | Wide split SD, ACC / AUC | Paper ACC / AUC |
|---|---:|---:|---:|---:|
| MSTF | .804540 / .701755 | .812467 / .720887 | .005515 / .009269 | .807 / .708 |
| vMSTF | .805176 / .711659 | .813531 / .729462 | .004126 / .009920 | .805 / .707 |
| MSTF, standard supervised start | — | .808932 / .708533 | .005774 / .010650 | — |
| vMSTF, refitted with main effects only | — | .813428 / .728390 | .004522 / .008535 | — |
| Ridge on concatenated components | — | .812600 / .729616 | .004576 / .008381 | — |

- Wide MSTF improved ACC on 10/10 splits and AUC on 9/10 over local MSTF.
  Wide vMSTF improved these metrics on 10/10 and 8/10.
- With the same wide inputs and optimization budget, the ridge start
  improved MSTF mean ACC by .003534 and AUC by .012354 over the standard
  supervised start. AUC increased on all ten splits.
- Zeroing cross-view terms after fitting decreased mean AUC by .000167
  for wide MSTF and .002572 for wide vMSTF. Each won on 9/10 splits.
  Reoptimizing the additive vMSTF control narrowed the AUC gain to
  .001072 (8/10) and the ACC gain to .000104 (4/10).
- Ridge had the highest mean AUC. The evidence for an interaction
  advantage is limited. The [supervised residual study](YEAST_RESIDUAL.md)
  reported higher AUC on other splits using label-derived features.
  Its scores are separate from this comparison.

## Protocol

Each seed from 18100 to 18109 permutes the same 2,417 rows and allocates
1,450 to training, 484 to validation and 483 to testing. Splits overlap.
ACC counts correct binary predictions at threshold .5 over all entries.
AUC averages ROC AUC over all 14 labels. Each model retains the first
maximum of the mean of validation ACC and AUC. We center targets by
their training means and restore these means before scoring. There is
no refit. All seven predictions are prepared before test scoring.

The [earlier local map](YEAST.md) uses 64 and 16 components, bandwidth
multiplier 6, per-view scale .05 and the existing six MSTF and three
vMSTF candidates. The latter use the default gate exponent 1. For
development we used training and validation data of seeds 18000–18002.
Ridge pilots covered bandwidth multipliers 3, 6 and 10 and widths from
64/16 to the full training size. We chose 256/128 with multiplier 3
to limit computation while retaining more components. We also tried
different input scales, ranks, starts and penalties on development data.

The wide map splits the 103 columns into 79 and 24. Each view averages
two Gaussian kernels, one on raw inputs and one on unit-length rows.
The exponent is −3 times the squared distance divided by the respective
median training squared distance. Kernel centering and eigendecomposition
use training rows only. We keep the kernel PCA scores without further
standardization. The models use the following validation grids.

| Model | Penalties | Settings |
|---|---|---|
| MSTF and its initialization control | .0005, .002 | All three equal, ranks 15/15, up to 12 L-BFGS steps |
| vMSTF and its additive control | .0005, .00075, .001 | Group penalty, each gate and coefficient penalty half this value, exponent 2 |
| Ridge | .5, 2, 5 | Added directly to the concatenated Gram diagonal |

For MSTF, each factor starts from the constant and the 14 left singular
vectors of a per-view ridge coefficient matrix. Training kernel PCA
columns are orthogonal, so each row is the corresponding feature-target
inner product divided by the squared column norm plus 2. The standard
start uses the unadjusted inner products. Both starts use training labels.

## Working-set solver

For two aligned views with one group of tasks, use the following after
defining the training arrays, targets and query views.

```python
from mstf.screened import fit_screened_vmstf

fit = fit_screened_vmstf([a, b], y, penalties=(.0005, .0005))
if not fit.converged:
    raise RuntimeError(f"Unresolved gap {fit.dual_gap}")
pred = fit.predict([query_a, query_b], batch_size=512)
```

At gate exponent 2, minimizing the gate and coefficient penalty at
fixed product weight gives a group penalty. Let X contain the bias,
main effects and every product. For n rows, residual R = Y − XW and
positive penalties a and b, the objective is

```math
P(W) = \frac{\|R\|_F^2}{2n} + \rho\sum_j\|W_j\|_2,
\qquad \rho = 2\sqrt{ab}.
```

The solver first fits the bias and main effects. It uses accelerated
proximal steps with an exact update for the penalized bias and adjusts
the penalty when scaling columns. For each task, a residual-weighted
matrix product gives the correlations of every pair of columns.
A new round adds omitted products whose correlation norm exceeds the
group penalty. The scaled residual U gives a feasible dual point.

```math
m = \max_j \|X_j^\top R/n\|_2,\quad U=\frac{\rho R}{\max(m,\rho)},\quad
D(U)=\frac{\langle U,Y\rangle-\|U\|_F^2/2}{n}.
```

The stopping criterion is P − D at most `tol` times the objective at
zero. It covers all columns including omitted products. With
`additive=True` it covers only the bias and main effects. The solver
reports the absolute gap, total inner iterations and one objective
value per round. Check `converged` if the inner or outer limits bind.
The working Gram is capped at four million entries and the working
design plus coefficient count at 25 million. A dense active set can
still exceed these limits.

The full Yeast design has 33,153 columns and would require 366.8 MiB
for 1,450 float64 rows alone. The new solver avoids this allocation.
All 60 wide vMSTF candidate fits, including additive controls, met the
gap tolerance of 1e-6 relative to the zero objective on replay. The ten
chosen full fits retained 9–21 nonzero cross-products each. Their
largest absolute gap was 2.76e-7.

## Timing and reproduction

The archive records CPU seconds for feature preparation, repeated
on each row of a mapping, and for each validation search including
test prediction. Counting preparation once plus the MSTF and vMSTF
searches gives median times of 4.604 s for local and 2.677 s for wide,
a median paired ratio of 1.75× (9/10 faster). A second run gave 3.657 s
and 2.371 s, ratio 1.55× (10/10). All 70 rows agreed in every field
except timing. These measurements exclude the three controls, deletion
checks and test scoring. The grids, stopping rules and preprocessing
also changed, so the ratios measure the combined pipeline.

Use [the Yeast data and checksum](YEAST.md#reproduce). Run the first
command to read the archive. For a new run supply a fresh output path.

```sh
python -m experiments.yeast_wide
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.yeast_wide data/yeast.mat -o repeat_wide.csv
python -m unittest tests.test_screened
```
