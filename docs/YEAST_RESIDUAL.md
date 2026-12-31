# Which interactions help after per-label calibration?

[Experiment and prediction code](../experiments/yeast_residual.py) · [All 270 measurements](../results/yeast_residual.csv) · [Checks](../tests/test_yeast_residual.py)

The new vMSTF pipeline improved mean AUC over the previous supervised
pipeline by .00370 in the first ten splits and .00349 in twenty additional
splits. Its small advantage over a calibrated linear model in the first
batch did not recur in the second. We report both batches separately.

## Fitting the two score views

Start from the two [kernel ridge views](REFINE.md). Their 14 columns
predict the same labels in the same order. Each training row gets raw
scores computed with its label vector left out. Center and scale each
column using the training predictions. Standardize targets using their
training means and standard deviations, floored at .1.

For each task, regress its standardized training targets on its two
corresponding scores with ridge penalty .01 times the training size.
Keep the resulting prediction as a fixed offset. Fit the remaining
errors jointly across tasks. The [additive mask](MASKED.md) allows a
constant and 28 main effects. The diagonal mask adds 14 products of
corresponding columns across views. Every product may contribute to
every task. Fold the offset and target scaling into the final prediction
weights. No kernel refit is required to compare masks.

```python
from experiments.yeast_residual import ResidualPath

# Each list holds two standardized score arrays of shape (rows, tasks).
path = ResidualPath(train_scores, y_train)
model, selected = path.select("vMSTF", "diagonal", val_scores, y_val, seed=0)
pred = model.predict(query_scores)
deleted = model.predict(query_scores, interactions=False)
```

The deleted prediction keeps the fitted bias and main effects. The
separately selected additive fit is the stronger control because it can
readjust those effects.

## Protocol

Development used only training and validation rows of splits 17000–17005.
We considered direct scores, whitening, column rescaling and per-label
offsets. A ridge screen of offset penalties .01, .15, .5 and 1 favored
.01 with main effects and diagonal products. We explored input scales
.1, .3, .7 and 1 and both vMSTF gate penalties. We fixed the input scale
at 1 for both masks, chose k = 2 for vMSTF and used the grids below.

| Residual fit | Penalties | Settings |
|---|---|---|
| MSTF | .004, .008, .012, .016, .020 | Tied penalties, rank fraction .8, up to 80 L-BFGS steps |
| vMSTF | .010, .015, .025, .040, .060 | Tied penalties, up to 40 sweeps |
| Ridge | .1, .3, 1, 2, 4 | Multiply by training size, free intercept |

For each method and mask independently, maximize the average of validation
ACC and AUC and keep the first tie. Standard uses the previous [supervised
pipeline and its own grids](REFINE.md) on the same rows. The standard
comparison changes the offset, product mask and regularization together.
Only comparisons between residual masks hold the other settings fixed.

Each split has 1,450 training, 484 validation and 483 test rows with no
refit. We evaluated seeds 17100–17109 first, then repeated the unchanged
protocol on 17200–17219. All splits reuse the same 2,417 rows and can
overlap. ACC uses threshold .5 and AUC averages all 14 tasks. These
supervised extensions differ from the paper's preprocessing.

## Held-out ACC / macro AUC

| Splits | Method | Standard | Residual additive | Residual diagonal |
|---|---|---:|---:|---:|
| First 10 | MSTF | .818264 / .746537 | .817436 / .746191 | .818589 / .746556 |
| First 10 | vMSTF | .819196 / .746099 | .818027 / .749072 | .819373 / .749795 |
| First 10 | Ridge | .817805 / .745853 | .818042 / .749089 | .818944 / .749389 |
| Next 20 | MSTF | .816423 / .738168 | .815668 / .739850 | .815920 / .740750 |
| Next 20 | vMSTF | .815839 / .739353 | .816245 / .742852 | .816371 / .742844 |
| Next 20 | Ridge | .815661 / .740989 | .816593 / .743548 | .816445 / .742980 |

On the additional splits, diagonal vMSTF beat standard vMSTF in 12/20
splits on ACC and 15/20 on AUC. Against its additive refit the mean
changes were +.000126 and −.000008. Its AUC exceeded the deleted
prediction by .000554 on average. Both effects are small. Additive
ridge had the highest mean AUC on the additional splits. Ridge with
products is a nonlinear control in the two input views.

## Faster initial core solve

For a restricted design X and a masked factor basis H, initialize the
core from the cached moments using the system

```math
(H^\top (X^\top X) H + 2n\lambda I)G = H^\top (X^\top Y).
```

The [solver](../mstf/restricted.py) uses this path when X has at least
twice as many rows as columns and the latent width is at most 1,024
and at most the sample size. It falls back to the direct ridge solve
for weak regularization relative to the matrix scale or a failed
Cholesky factorization.

A single-thread synthetic check used 1,450 rows, 14 tasks, two 14-column
views and ranks 12 and 12. With the design statistics already available,
median CPU time per initialization fell from 2.77 to .47 ms for the
additive mask and 2.48 to .33 ms for the diagonal mask. Peak traced
allocations fell from 2.04 MB to .40 and .42 MB respectively. The
largest absolute coefficient difference was below 1.3e-15. This
measures initialization only. Nonconvex fits can amplify roundoff.
The benchmark alternates order over 21 pairs of five calls and measures
allocations separately with Python's tracemalloc.

## Reproduce

The first two commands require no dataset. For the last command, use
[yeast.mat](YEAST.md#reproduce) and a new output path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.yeast_residual
python -m experiments.yeast_residual --benchmark
python -m experiments.yeast_residual data/yeast.mat -o repeat_residual.csv
```
