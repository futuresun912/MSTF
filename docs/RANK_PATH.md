# Choosing a small common width in high-signal synthetic regression

An inexpensive [vMSTF pilot](SPARSE_START.md) can initialize both view
factors of MSTF. With a fixed training-error tolerance, this recovered
the planted width on 15 of 15 fresh problems, compared with 11 of 15
using the same search from random starts. The benefit concentrates on
the most difficult width. At widths four and five, the random starts
gave slightly smaller mean prediction errors.

## Procedure

1. Fit the existing two-view pilot and three vMSTF sweeps once. Unfold
   the estimated weight tensor along each view. The first k left singular
   vectors of each unfolding, multiplied by four, initialize that
   view's k columns. The scale is fixed for this synthetic setting.
   All remaining factor and core updates use the standard MSTF alternating
   solver. The new factor-list interface accepts arbitrary training-derived
   starts with the correct augmented dimensions.
2. Try common widths 2 through 7 in increasing order. Use penalties
   (.1, .1, .1), relative objective tolerance 1e−4 and at most 140
   sweeps per width in both arms. Each width starts independently from
   the pilot directions or the existing seed-0 random initialization.
3. Stop when the pooled training residual norm divided by the target
   norm first reaches .001 or less. Otherwise return the fit with
   smallest relative training residual among the attempted widths.
   This rule assumes very low noise. It does not select by test data,
   known rank, support or population error. For ordinary data with
   unknown noise, use held-out validation to select the width.

The rank range, scaling, stopping rule and cap were fixed after
exploring pilot spectra on seeds 5711–5714 and training residuals and
costs on 6100–6103. Section 7.1.1 supplies the generator, with a variable
latent width as in Figure 3(a). There are 100 observations per task,
five tasks and 19 original features per view. Seeds 140–144, 150–154
and 160–164 give five independent draws each at widths 4, 5 and 6.
The two arms use identical data and alternate order. The pilot uses
the same training observations as the final fit.

## Outcomes

The [search trace](../results/rank_path.csv) records one row per attempted width.
Select rows where rank equals selected to count each search once. The
final model's recovery and total CPU time repeat across its rows.
Times include the pilot, fits and residual checks, excluding generation
and evaluation. They are medians of the individual single-thread runs.
F1 and population relative RMSE are means. F1 uses the same threshold as
[the original synthetic benchmark](guide.md#synthetic-evidence).
The RMSE is the ratio of the root expected squared prediction error
to the root expected squared signal, using the known Gaussian distribution
of two independent views and the noiseless teacher. Each augmented view
has second moment diag(1,5,...,5). True weights only enter evaluation.

| Width | Start | Width identified | F1 | Population relative RMSE | Median CPU seconds |
|---|---|---:|---:|---:|---:|
| 4 | Random | 5/5 | 1.00000 | .000100 | .182 |
| 4 | Pilot | 5/5 | 1.00000 | .000135 | .221 |
| 5 | Random | 5/5 | .99843 | .000158 | .473 |
| 5 | Pilot | 5/5 | .99765 | .000228 | .288 |
| 6 | Random | 1/5 | .58170 | 1.163914 | 2.639 |
| 6 | Pilot | 5/5 | .95397 | .000410 | .563 |
| All 15 | Random | 11/15 | .86004 | .388057 | .473 |
| All 15 | Pilot | 15/15 | .98387 | .000258 | .288 |

Four random-start searches chose width seven after failing the tolerance
at width six. They dominate the aggregate error. The authors' separate
MAT file yields width four and F1 of 1.0 with both starts. Its relative
RMSE is .000190 for random and .000202 for the pilot. The new search
supports compact recovery under these assumptions. It cannot establish
that the planted rank always minimizes prediction error across all
ranks. See [the earlier full sweep](../results/recovery.csv) for counterexamples.

### Does a larger budget resolve failures?

The [diagnostic](../results/rank_diagnostic.csv) explicitly fixes the width at the
known value six on seeds 160–164, then raises the cap to 1,000 sweeps.
The same relative stopping criterion applies. The random solver now
gets below .001 population relative RMSE on two of five problems.
The pilot does so on all five in 32–41 sweeps. On the two successful
random fits the random start gives smaller error. This is a post hoc
check using the same problems and one random initialization. It
does not test random restarts or alternative regularization.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_rank_path
python -m experiments.synthetic.rank_path data/synthetic.mat -o rerun_path.csv
python -m experiments.synthetic.rank_diagnostic -o rerun_diagnostic.csv
```

```python
from experiments.synthetic.synthetic import generate
from experiments.synthetic.rank_path import rank_path

groups, _ = generate(150, rank=5)
model, trace = rank_path(groups)
print(model.factors[0].shape[1], min(row["residual"] for row in trace))
```
