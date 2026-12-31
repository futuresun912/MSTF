# Faster initialization for two-view vMSTF

On ten new synthetic draws, an optional separable variance pilot improved
support F1 from .73367 to .89706 over the [previous marginal warm
start](../experiments/synthetic/support.py). Median training CPU time fell from 138.73 to 74.88 ms
including initialization. The result concerns a small, planted two-view
problem. The standard solver defaults and the real-data pipelines are
unchanged.

## Method

The pilot estimates how strongly each coordinate of each view contributes
across tasks. It does not use a Tucker decomposition, a known support
size, ground-truth coefficients or task group labels. The final solver
uses the original vMSTF objective and independently updates each fiber
gate. The separable prior applies only at initialization.

Let X and Z be the two views of one group with the usual constants
prepended. Let Y contain all training responses for the group. Start
the two feature variance vectors a and b at ones. The pilot forms

```text
G = X diag(a) Xᵀ
H = Z diag(b) Zᵀ
K = G ⊙ H + ε I
Q = K⁻¹
```

Here ⊙ denotes elementwise multiplication. The noise term is 0.0001
times the mean diagonal of the unregularized kernel. The product is
the Gram matrix of all interactions with separable coefficient variances
aᵢ bⱼ. It avoids building a row-product design during the pilot.
A Cholesky factorization is shared across a group's responses.

For each response column y, accumulate the elementwise square of
Xᵀ diag(Qy) Z into a matrix S. For each group of t responses add
t diag(Xᵀ (Q ⊙ H) X) to a vector u, and t diag(Zᵀ (Q ⊙ G) Z) to v.
At a fixed noise level these quantities correspond to the response
and log-determinant terms of a Gaussian covariance fit. Update both
vectors simultaneously, using the previous a and b.

```text
a ← normalize(a ⊙ ((S b) / u)^1.4)
b ← normalize(b ⊙ ((Sᵀ a) / v)^1.4)
```

All powers and ratios are elementwise. Normalization divides by the
mean and floors each component at 1e−10. Coordinates with zero leverage
get a zero ratio and an all-zero update falls back to ones. The pilot
uses 14 steps. This is a heuristic with no monotonicity guarantee.
After the pilot, raise the outer-product standard deviations
sqrt(aᵢ bⱼ) to power 1.3 with the numerical floors in
[sparse_start.py](../experiments/synthetic/sparse_start.py). Pass these positive gates to
`fit_vmstf` in C order. The main run uses k = 1, penalties (10, .1),
and a three-sweep cap. It is an early-stopped estimator.

Each pilot step needs square sample matrices and a dense factorization
per group. Use this variant only for modest sample counts. The code
limits individual pilot Gram and feature-pair arrays to 4 million entries.
The subsequent vMSTF fit still has the full interaction dimension.

## Development and evaluation

Exploration used generated seeds 1200–1207. Within each task only the
first 80 responses trained a candidate. The remaining 20 measured its
squared error divided by their summed squares, averaged over tasks and
then over seeds. We explored direct marginal updates, leverage correction,
pilot length and powers. The [last development grid](../results/sparse_start_dev.csv)
uses the fixed 14-step pilot. Among multi-step fits with at least three
sweeps, the above setting gave the lowest mean validation error (.05874).
The unrestricted best one- and two-sweep scores were lower (.05058
and .05429). We chose three sweeps before evaluating the recovery data
to allow two updates after the first reweighted ridge fit. A one-sweep
control with the main penalties is included below.

The frozen study uses all 100 samples per task on the authors' file
and separately on seeds 70–79. The teacher is used only for scoring.
These are coefficient recovery diagnostics, distinct from held-out
classification metrics. A predicted fiber is counted as active when its
task-vector norm exceeds 0.0001 times the largest such norm. Support
AUC ranks all fibers without a cutoff. Error is the relative Frobenius
distance to the planted weights. All methods share the same draws.

| Method | Initialization | Penalties | Final sweep cap |
|---|---|---|---:|
| default | All ones | 1000, 1 | 1000 |
| v2 | Full default fit, then marginal energies | 100, 1 | 1000 |
| flat3 | All ones | 10, .1 | 3 |
| pilot1 | Separable variance | 10, .1 | 1 |
| pilot3 | Separable variance | 10, .1 | 3 |
| pilot_full | Separable variance | 10, .1 | 1000 |

### Authors' synthetic example

| Method | Active | Support F1 | Support AUC | Error | CPU ms |
|---|---:|---:|---:|---:|---:|
| default | 68 | .60825 | .73390 | .39263 | 94.89 |
| v2 | 89 | .80000 | .83808 | .22615 | 158.37 |
| flat3 | 400 | .47909 | .73537 | .54548 | 10.86 |
| pilot1 | 131 | .89494 | .98326 | .16443 | 65.46 |
| pilot3 | 121 | .90688 | .98149 | .16689 | 73.22 |
| pilot_full | 105 | .86580 | .90844 | .18832 | 117.08 |

### Ten new draws

| Method | Mean active | F1 ± sample SD | AUC ± sample SD | Mean error | Median CPU ms |
|---|---:|---|---|---:|---:|
| default | 68.3 | .59733 ± .04371 | .72300 ± .02490 | .27612 | 95.47 |
| v2 | 77.0 | .73367 ± .06422 | .80170 ± .04517 | .15067 | 138.73 |
| flat3 | 397.9 | .48063 ± .00126 | .73168 ± .02762 | .46966 | 11.54 |
| pilot1 | 114.7 | .89801 ± .03133 | .96879 ± .02303 | .09075 | 72.00 |
| pilot3 | 109.1 | .89706 ± .02663 | .96844 ± .02310 | .07331 | 74.88 |
| pilot_full | 100.3 | .87894 ± .02176 | .91797 ± .01957 | .08361 | 99.39 |

[Per-run results](../results/sparse_start.csv) include the first and last objective
values, comparable only at matching penalties. The three-sweep fit
improves F1, support AUC and relative error over v2 on every new draw.
It also lowers the objective after the first sweep on all draws and
the authors' example. Most support identification already occurs in the
pilot and first fit. Two further sweeps reduce mean weight error, while
F1 and AUC are slightly lower on average. Longer optimization lowers
the objective further but reduces recovery quality. The one-sweep
control includes a ridge fit with the initial gates.

Each fit was measured three times with Python process CPU time after
one warm-up data set, reversing method order on alternate repetitions.
Each record gives the median including all pilot work and excluding
data generation, loading and evaluation. The last column above is the
median of the ten per-draw medians. The pilot3 median is 1.85× faster
than v2 and 1.28× faster than default. This comparison includes changes
in penalties and sweep counts. The same-budget flat3 is substantially
faster with poor recovery. Timing depends on the host and BLAS.

## Reproduce

Download the authors' file as described in [README](guide.md).
Run in the repository root with the standard dependencies.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_sparse_start
python -m experiments.synthetic.sparse_start --development -o rerun_pilot_grid.csv
python -m experiments.synthetic.sparse_start data/synthetic.mat -o rerun_sparse_start.csv
```

```python
from experiments.synthetic.sparse_start import fit_sparse_start
from experiments.synthetic.synthetic import generate

groups, _ = generate(seed=70)
model = fit_sparse_start(groups)
```

[Tests](../tests/test_sparse_start.py) compare both response and leverage terms
to an explicit interaction design, check view and group permutations,
verify the handoff to Eq. (9) and cover degenerate inputs and size checks.
