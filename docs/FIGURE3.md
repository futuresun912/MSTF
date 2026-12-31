# Full width grid and two-to-six view timings

These are controlled tests of the trends discussed in Section 7.2.2.
They use fresh draws, a fixed budget and this repository's solvers.
The original draws and exact Figure 3 timing setup are unavailable.

## Does the planted width predict best?

Use the [Section 7.1.1 generator](../experiments/synthetic/synthetic.py) with five tasks, 100
samples per task and 19 features per view. For each planted width k
in {4, 5, 6} use five seeds 8100 + 10k through 8104 + 10k. Try all ten
common fitted widths r from 1 to 10, corresponding to α = r/20.
The pilot bases are computed once per draw. Each fit starts from the
same leading directions of the pilot and uses [balanced ALS](BALANCE.md)
with the standard penalties .1, tolerance 1e−4 and at most 140 sweeps.
We run the entire grid for diagnostics without selecting by test error.

The [150 measurements](../results/figure3_width.csv) include the training residual
and both absolute and relative population RMSE. If D has diagonal
(1, √5, …, √5), absolute RMSE is the square root of the mean over tasks
of the squared Frobenius norm of D(Wₜ − Wₜ*)D. This integrates over
independent test features and excludes observation noise. The means
below are averages of absolute RMSE across five problems per column.

| Fitted width | Teacher 4 | Teacher 5 | Teacher 6 |
|---:|---:|---:|---:|
| 1 | 907.778 | 1222.647 | 1464.086 |
| 2 | 604.885 | 986.613 | 1146.668 |
| 3 | 364.912 | 659.563 | 864.459 |
| 4 | **.10888** | 403.201 | 559.041 |
| 5 | .11558 | **.18121** | 326.323 |
| 6 | .14499 | .18632 | **.36606** |
| 7 | .17280 | .53881 | .47913 |
| 8 | .17831 | 49.216 | 17.663 |
| 9 | 36.483 | 144.477 | 82.379 |
| 10 | 161.522 | 571.523 | 312.371 |

The planted width minimized mean RMSE for all three teachers. Individually,
it minimized error on 4/5, 3/5 and 4/5 draws respectively. Seeds 8140,
8150, 8153 and 8162 had minima at widths 5, 7, 6 and 7. All 15 draws
first reached a relative training residual of .001 or less at the planted
width. The stopping rule therefore identified the intended width even on
four draws where a larger fit had smaller prediction error.

Error rises at the widest settings despite the small training residuals.
At widths 8–10, 36 of 45 fits reached the iteration cap. The experiment
cannot distinguish overfitting from incomplete optimization there.
It supports a sharp error drop near the planted width and a minimum in
the mean curve. It does not support a universal minimum on every draw or
a flat tail at all larger widths.

## Does factorization save time as views increase?

For a separate timing experiment we set four features plus a constant
per view, two latent dimensions per view and five tasks with 100 samples
each. Smaller feature counts keep the explicit vMSTF design feasible
through six views. Each task uses independent standard Gaussian features,
shared Gaussian factors with variance 1/5 and a task core with variance
1/2^V. Each task's training signal is normalized to unit RMS before adding
Gaussian noise of standard deviation .1. These timings use the general
solvers and exclude pilot fitting, generation, scoring and disk I/O.

Each method uses penalties .001, its usual initialization and exactly
three sweeps with zero tolerance. This is a fixed-work comparison,
with no inference about time to convergence or accuracy. Process CPU
seconds are medians over five paired draws per view count after one
warm-up draw. Order alternates. See [all timings](../results/figure3_views.csv).

| Views | Full width | Projected width | vMSTF s | MSTF s | vMSTF / MSTF |
|---:|---:|---:|---:|---:|---:|
| 2 | 25 | 4 | .00160 | .00343 | .47× |
| 3 | 125 | 8 | .00325 | .00520 | .63× |
| 4 | 625 | 16 | .01105 | .00686 | 1.61× |
| 5 | 3125 | 32 | .05128 | .01038 | 4.94× |
| 6 | 15625 | 64 | .24831 | .02017 | 12.31× |

The general factor solver has higher overhead at two and three views.
Its CPU time grows more slowly in this range, with a crossover at four
views on this machine. The projected width also grows exponentially,
so the result does not imply unconstrained scalability.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.synthetic.figure3 width -o rerun_width.csv
python -m experiments.synthetic.figure3 views -o rerun_views.csv
python -m unittest tests.test_figure3
```
