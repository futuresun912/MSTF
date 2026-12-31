# Six-view task-specific scores

The [earlier experiment](SIX_VIEWS.md) projected each view onto directions
shared by all tasks. This extension gives each task its own scalar per view
and fits all tasks together using the same MSTF or vMSTF objective.
The six input columns are supervised. They change the comparison with
Table 3 and with the earlier projection pipeline.

## Reproduction

Build the two caches as described in [SIX_VIEWS.md](SIX_VIEWS.md). Use the
same Python environment and the following commands from the project root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_moments
python -m experiments.six_refine data -o rerun_six.csv
python -m experiments.benchmarks.speed
```

## Protocol

1. The five paired permutations (seeds 0–4) preserve the earlier 60/20/20
   split across all targets. Exploratory feature scales were checked
   on training and validation data from seed 90. Different permutations
   may reuse images.
2. For each raw, row-normalized view retain at most the 512 columns of
   largest training variance. Fit ridge with an intercept and unnormalized
   penalty 2. Training features are leave-one-out scores from an analytic
   leverage adjustment at a fixed unsupervised column selection. New rows
   use the full training fit. Standardize each score with training
   statistics, clip to [−2, 4] and use a common scale of .015 or .055.
3. Each task gets its own six scores, augmented by one constant per mode.
   All 64 interaction coefficients refer to the same combinations of
   views across tasks. MSTF shares six 2 × 2 factors initialized to the
   identity, with a separate core slice for each task. This is full
   rank within the compressed coordinates. It does not test compression
   by a low Tucker rank. vMSTF shares 64 gates. The ridge control uses
   only the intercept and six main effects and refits them independently.
4. Center training labels and divide by their standard deviations floored
   at .05. For each method validate both input scales and three tied
   penalties (.0003, .003, .01) on the mean of ACC and macro AUC.
   MSTF uses L-BFGS and vMSTF uses reweighted ridge, each capped at 12
   iterations with tolerance 1e−5. All ten selected MSTF fits and three
   vMSTF fits reached the cap. Undo label scaling and threshold at .5.
   Only labels containing both classes in a split enter its AUC and
   balanced accuracy.

## Results

Mean ± sample SD across the [five paired splits](../results/six_refine.csv).
Previous AUC uses the original projection, not the new ridge control.

| Dataset | Method | Previous AUC | ACC | AUC | AUC after zeroing interactions |
|---|---|---:|---|---|---:|
| Corel5k | MSTF | .76853 | .98842 ± .00038 | .85140 ± .00437 | .84994 |
| Corel5k | vMSTF | .74577 | .98768 ± .00011 | .84579 ± .00700 | .84579 |
| Corel5k | Ridge | — | .98716 ± .00007 | .84596 ± .00651 | .84596 |
| MIRFlickr | MSTF | .75451 | .90210 ± .00067 | .84917 ± .00203 | .84915 |
| MIRFlickr | vMSTF | .69833 | .90265 ± .00074 | .84954 ± .00199 | .84954 |
| MIRFlickr | Ridge | — | .90196 ± .00079 | .84975 ± .00206 | .84975 |

Both tensor methods exceed the Table 3 means in these pipelines. Zeroing
all terms of degree two or higher after fitting reduces Corel5k MSTF
ACC and AUC on five of five splits. The mean reductions are .00094 and
.00147. On MIRFlickr the AUC change is tiny, and the ridge control has
the highest mean AUC. In the earlier experiment, ridge on the wider
16-coordinate projection reached .87037 AUC on Corel5k, higher than any
of the three current methods. The wider ridge used different inputs.

| Data | Method | Majority ACC | Balanced ACC | Balanced ACC at prior | ACC at prior |
|---|---|---:|---:|---:|---:|
| Corel5k | MSTF | .98692 | .52966 | .73335 | .59670 |
| Corel5k | vMSTF | .98692 | .50620 | .72233 | .57078 |
| MIRFlickr | MSTF | .87608 | .56502 | .74301 | .63989 |
| MIRFlickr | vMSTF | .87608 | .56639 | .74158 | .63184 |

High binary ACC on Corel5k largely reflects rare positive labels.
The secondary threshold uses training prevalence for each task.
Balanced accuracy averages sensitivity and specificity, then averages
over eligible tasks. Thresholds are fixed before viewing test outcomes.

## Efficiency and checks

[TaskMoments](../mstf/moments.py) builds one 64 × 64 Gram matrix and one right-hand
side per task, discarding each design after use. The search reuses these
statistics across scales by multiplying a degree-d monomial by scale to
the power d. Validation scores for all candidates of a method use one
pass through the per-task designs. The moment calculation needs storage
quadratic in the number of interaction coordinates, so it is intended for
small compressed views. The general [sample-space solvers](../mstf/model.py)
remain available for raw inputs and unequal sample counts.

The [paired CPU benchmark](../results/speed.csv) measures eight iterations on 12
tasks with 1,200 observations and six scalar views, with one BLAS thread.
It includes building the sufficient statistics. A warm-up precedes seven
alternating repetitions. The reference is the corresponding general
Python solver. Both versions start at equivalent weights. The script
checks the full objective trace and final weights.

| Method | Sample-space median | Cached median | Ratio | Largest weight difference |
|---|---:|---:|---:|---:|
| MSTF | 936.34 ms | 53.83 ms | 17.39× | 3.10e−13 |
| vMSTF | 112.93 ms | 37.40 ms | 3.02× | 1.56e−15 |

These ratios cover fitting only. They exclude raw view processing, kernel
or ridge features, validation and scoring. They do not estimate speedups
over MATLAB or over a pipeline with a different representation. The
experiment reports total preprocessing time per dataset on stdout.
The CSV repeats the shared moment time on each method row. Search time
includes fit and validation, with the selected fit also recorded separately.
