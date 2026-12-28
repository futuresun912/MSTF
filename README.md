# Multiplicative Sparse Tensor Factorization

This repository implements **MSTF** and **vMSTF** from [Wang, Sun, Nguyen and Mamitsuka, ECAI 2023](https://doi.org/10.3233/FAIA230561). It is an independent NumPy/SciPy implementation of the squared-loss models with a MATLAB/Octave interface. The [original MATLAB release](https://github.com/xywang27/MSTF/tree/fbe8359e5d50ac975b83cf25c6bd0770b61521ea) contains the supplement and the authors' synthetic data.

## New results

- [Sample-space cores](DUAL_CORE.md) avoid the product of all latent
  widths in ALS training and prediction. Across 36 fixed-budget pairs
  the largest score difference is below 2.2e−12. Training at rank four
  is 11.90× faster at six views and 37.68× at seven views. Small rank
  products still favor explicit ALS. The [Octave scorer](mstf_dual_predict.m)
  can reuse a fitted dual model.
- [Refitted interaction controls](INTERACTIONS.md) isolate the effect of
  vMSTF products. On 12 fresh NUS-Object splits, allowing same-label
  products improves AUC in all 12 and ACC in 10 over an independently
  tuned additive fit. More products have little consistent benefit.
  The interaction gain is much smaller on Yeast.
- [NUS-Scene contrast kernels](SCENE_CONTRAST.md) improve both mean
  metrics on 25 paired splits. MSTF reaches .87239 ACC / .81619 AUC
  and vMSTF .87234 / .81880. Both ACCs and MSTF AUC remain below
  the paper means. Ridge gives the highest mean AUC on these inputs.

## Two-view and scaling studies

- [Batched and balanced ALS](BALANCE.md) reduces mean population
  relative RMSE from .00024675 to .00015498 and improves support F1
  from .98532 to .99562 on 24 paired synthetic searches. Median search
  CPU drops from .388 to .280 s. Batching alone takes .259 s with
  unchanged scores. A separate symmetric vMSTF pilot is 1.32× faster.
- [Full width and view sweeps](FIGURE3.md) distinguish recovery of
  planted rank from the rank with the lowest prediction error.
  At a fixed three-sweep budget vMSTF is faster at two and three
  views. MSTF leads from four views and is 12.31× faster at six.
- [NUS-Scene residuals](SCENE_RESIDUAL.md) combine pooled descriptors
  with per-label offsets. Across 15 paired splits, MSTF and vMSTF
  reach .87104 / .81235 and .87101 / .81439 ACC / AUC. On five new
  splits both clear the paper AUC means, as does the previous pipeline.
  ACC remains below both paper targets. Same-input ridge leads mean AUC.

## Earlier experiments

- [Rank selection](RANK_PATH.md) initializes MSTF from the singular
  directions of an initial vMSTF fit. On 15 high-signal synthetic
  problems it identifies the simulated width 15 times compared with 11
  for random starts. Median search CPU time drops from .473 to .288 s.
  The gain is concentrated at width six.
- [NUS-Scene calibration](SCENE_CALIBRATION.md) improves accuracy on 11
  of 15 paired splits for each method. MSTF and vMSTF reach .87023 and
  .87070. Both still miss the published accuracy targets and trade about
  .001 macro AUC for this gain. Same-input ridge leads mean AUC.
- [Faster fusion](SCENE_SPEED.md) uses training-only empirical ranks and
  symmetry of the training distances. With the earlier fusion descriptors,
  the median CPU time for the full pipeline drops from 2.890 to 2.012 s.
  The 30 model pairs give identical test ACC and AUC.

## Fusion and sparse initialization

- [NUS-Scene fusion](SCENE_FUSION.md) improves MSTF macro AUC on all ten
  paired splits. On the original five, MSTF reaches .86880 ACC / .81945
  AUC and vMSTF .87033 / .81762. Both AUCs clear the Table 3 means
  there. Across all ten splits only vMSTF clears its AUC reference.
  Both accuracies remain below the paper, and same-input ridge leads
  mean AUC. Fusion adds preprocessing time.
- [Separable variance initialization](SPARSE_START.md) raises vMSTF
  support F1 from .73367 to .89706 on ten new synthetic problems.
  This optional short run takes 74.88 ms median CPU time including the
  pilot, compared with 138.73 ms for the previous warm start.
- [Aligned two-view fits](#aligned-two-view-fits) reduce median CPU
  time by factors of 1.45 to 2.12 on the earlier two-view workflow.

## Earlier experiments

- [Two views](REFINE.md) use per-view kernel scores. They exceed both
  Table 3 means for Yeast and NUS-Object on five paired splits and five
  additional splits. On NUS-Scene the primary MSTF accuracy / AUC is
  .86953 / .81454 versus .905 / .817. vMSTF reaches .86847 / .81398
  versus .903 / .809. The label pool differs by two rows.
  On [five more Scene permutations](SCENE.md) neither method
  consistently clears the published reference means.
- [Six views](SIX_REFINE.md) use one training-only score per task and
  view, with cached Gram matrices, batched validation and exact
  interaction ablations. The [earlier projections](SIX_VIEWS.md)
  remain available for paired comparisons.
- The two extensions use supervised preprocessing. Each training score
  excludes its row's own label for the fixed feature map. Same-input
  ridge is a strong baseline. On NUS-Object, vMSTF improves accuracy
  on nine of ten splits and AUC on nine of ten against this control.
  Interaction gains vary across datasets.

## Quick start

Use Python 3.10 or later. The commands below run a self-contained example and numerical tests. Set the thread limits before starting Python for reproducible CPU benchmarks.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python synthetic.py
```

Each group contains a list of raw view matrices and the task targets for those rows. Pass a second group to fit additional tasks with different sample counts. The number and order of columns in each view must agree across groups.

```python
import numpy as np
from mstf import fit_mstf, fit_vmstf

rng = np.random.default_rng(4)
x = [rng.normal(size=(100, d)) for d in (10, 8)]
y = x[0][:, :2] * x[1][:, :2]
groups = [(x, y)]
low_rank = fit_mstf(groups, penalties=(.001, .001, .001), ranks=(3, 3))
full = fit_vmstf(groups, penalties=(.001, .001))
new = [rng.normal(size=(20, d)) for d in (10, 8)]
scores = low_rank.predict(new)  # 20 by 2
```

The solver prepends a constant to each view. Predictions are continuous and ordered by group, then by task. Large models can be used without constructing the weights. For small examples, `model.weights()` returns an array with one axis per augmented view and a final task axis. The optional `model.predict(new, batch_size=256)` bounds the temporary interaction design. `model.history` records the objective after accepted sweeps or optimizer iterations.

### MATLAB and Octave

Run `demo_mstf` in this directory with Python and the dependencies on PATH. The bridge uses `python3` on Unix and `python` on Windows. It transfers MAT v7 arrays in a temporary directory. The demo verifies both Python predictions against direct matrix products in MATLAB syntax. Tested with GNU Octave 9.4.0 on Linux. MATLAB and Windows were not run.

```matlab
% X is a groups-by-views cell array, Y contains one matrix per group.
% Q is a single row of query views.
X = {randn(200, 8), randn(200, 5)};
Y = {X{1}(:, 1:2) .* X{2}(:, 1:2)};
Q = {randn(10, 8), randn(10, 5)};
a = mstf_fit(X, Y, [.001 .001 .001 .4], Q);
b = mstf_fit(X, Y, [.001 .001], Q);
disp(a.predictions)
% Optional solvers, checked by demo_mstf
c = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'aligned');
d = mstf_fit(X, Y, [.001 .001], Q, 'aligned');
e = mstf_fit(X, Y, [10 .1], Q, 'sparse_start');
f = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'paired');
g = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'balanced');
h = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'dual');
more_scores = mstf_dual_predict(h, Q);
```

The aligned option requires one group with two small views. It uses
supervised L-BFGS for MSTF and cached ridge systems for vMSTF.
The sparse_start option runs the two-view variance pilot and up to
three vMSTF sweeps. Its penalties above illustrate the synthetic scale.
Omitting the last argument keeps the original defaults.

## Numerical changes

- The two models implement Eqs. (9) and (12) with p = 2. The default k values are 1 for vMSTF and 2 for MSTF, as in the main experiments. The p = 1 variants are outside the scope of this implementation.
- MSTF projects the views before forming row products. The alternating solver contracts each view against the other projected views, avoiding explicit Kronecker matrices. A joint L-BFGS solver with analytical gradients is available for k = 2. It absorbs gate signs into the corresponding factor rows, preserving the nonnegative-gate representation. For more than two views, the backward pass contracts the residuals once, then differentiates row-product prefixes in reverse order. It recomputes the prefixes when caching them would exceed the memory budget.
- vMSTF chooses a primal or dual ridge system, shares a factorization across tasks with the same rows, and skips gates at or below 1e-12. Very large ridge systems use iterative least squares. The full interaction dimension still grows as the product of augmented view sizes.
- The squared error is divided by twice the task sample count, matching the loss convention of the MATLAB demo. For a fixed row product w, minimizing the scale penalty gives `a = (2 λ₂ ||w||² / (k λ₁))^(1/(k+2))`. The solver preserves w when rebalancing the gate and coefficient row. At k = 1 this includes a factor of 2 from differentiating the squared coefficient penalty. The optimization path therefore differs from the released demo. Both objectives are nonconvex.
- Array-size checks reject oversized interaction matrices, factor updates, explicit weights and L-BFGS state. The memory needed for a projected core still grows with the product of its ranks.

## Aligned two-view fits

For a single group with two small views and common rows,
[AlignedViews](aligned.py) caches the augmented row products, their Gram
matrix and the product with the targets. Construct a separate cache for
each training split and input scale. For p = (d1 + 1)(d2 + 1), the cache
uses O(np + p² + pT) space for n examples and T tasks. The Gram matrix
is limited to four million entries. Use the standard solvers for wide
views, multiple groups or mismatched rows.

```python
from aligned import AlignedViews

cache = AlignedViews(x, y)  # training arrays from Quick start
a = cache.mstf((.001, .001, .001), alpha=.5, seed=0)
b = cache.vmstf((.001, .001))
scores = a.predict(new)
```

Prepare the three [two-view datasets](REFINE.md), set the single-thread
limits above, then run

```sh
python refine.py data --cached -o rerun_cached.csv
python aligned_benchmark.py data -o rerun_timing.csv
```

[Paired benchmark](aligned_benchmark.csv) on seeds 0–4, median CPU seconds per split

| Dataset | Earlier code | Cached | Speedup |
|---|---:|---:|---:|
| Yeast | 2.777 | 1.312 | 2.12× |
| NUS-Object | 2.054 | 1.413 | 1.45× |
| NUS-Scene | 4.112 | 1.948 | 2.11× |

The benchmark alternates execution order and includes feature mapping,
validation, fitting and scoring for MSTF, vMSTF and ridge. It excludes
file loading and uses the earlier descriptors throughout. The cached
workflow also uses a triangular solve for the kernel leave-one-out
diagonal. Each split's CPU time is repeated across its three model
rows. Count it once. All 15 splits ran faster on this host. The 45 fits
matched in selected settings, iteration counts and test accuracy. One
NUS-Scene MSTF AUC changed by less than 0.00000642. The remaining AUCs
were identical. Floating-point operation order can change L-BFGS steps.

## Synthetic evidence

Download [synthetic.mat](https://github.com/xywang27/MSTF/blob/fbe8359e5d50ac975b83cf25c6bd0770b61521ea/synthetic.mat) to a local data directory. Run `python synthetic.py data/synthetic.mat` for the reported numbers. Omitting the file generates an independent draw following Section 7.1.1. The script reconstructs raw views from the authors' rank-one observations. The planted weights enter evaluation only.

Using all 100 samples of each of five tasks for the Figure 2 recovery diagnostic gives the following results. A fiber is active when its task-vector norm exceeds 0.0001 times the largest learned fiber norm. The support AUC ranks all fibers without this threshold. These are recovery metrics for known synthetic weights, distinct from classification on new samples.

| Method | Active of 400 | Support F1 | Support AUC | Relative weight error | Sweeps |
|---|---:|---:|---:|---:|---:|
| Planted | 126 | — | — | — | — |
| vMSTF | 68 | 0.60825 | 0.73390 | 0.392627 | 40 |
| MSTF | 126 | 1.00000 | 1.00000 | 0.000198 | 26 |

The default penalties are (1000, 1) and (0.1, 0.1, 0.1), respectively. MSTF uses rank 4 in both views. On the authors' file, the relative population RMSE at ranks 2 through 6 was 0.72875, 0.38441, 0.000190, 0.000196 and 0.000231. This is an analytic prediction error against the noiseless teacher under the specified Gaussian feature distribution. The true rank minimized this error in that example. On the independent default draw, rank 5 slightly outperformed rank 4. Both examples show a sharp improvement approaching rank 4. The stronger claim of an invariably optimal true rank needs more evidence.

Run `python recovery.py` for a [ten-draw check](recovery.csv) on seeds 0–9. With both ranks set to four, mean support F1 was 0.99758 and support AUC was 1.00000. Eight runs had perfect F1 at the fixed relative threshold. The mean vMSTF F1 and AUC were 0.59766 and 0.72513. Rank four minimized relative population RMSE on 4 of 10 draws, rank five on 5 and rank six on 1. The rank sweep is a diagnostic on known teachers and is excluded from real-data tuning.

### Optional vMSTF initialization

The original vMSTF fit often misses weak fibers. A second fit initialized
with marginal energies of the first recovers more of the support in
these experiments. [support.py](support.py) uses no true weights or
known count of active fibers in either fit. First run the default
vMSTF on the training data. For each of the two modes, take the norm
of each corresponding slice of the pilot weight tensor. Normalize the
outer product of the two norm vectors to unit RMS, clip to [1e−5, 1e5]
and square to initialize the positive gates. Use penalties (100, 1).
The solver accepts a custom flat gate vector via `init_scale`.
The original all-ones initialization remains the default.

Development on seeds 1300–1302 used 80 training and 20 validation
responses per task. We compared powers 0, .5, 1 and 2 and first penalties
100 and 1000 by mean validation squared error normalized by each task's
response energy. The pilot and validation fits use only the first 80
rows. The frozen schedule then uses all 100 examples for the [recovery
diagnostic](support.csv) on the authors' example and ten additional
independent draws (10–19), with the same relative threshold as above.

| vMSTF | Authors' F1 / AUC | Ten draws, mean F1 / AUC | Mean relative error | Mean CPU per draw |
|---|---|---|---:|---:|
| Original | .60825 / .73390 | .60888 / .73121 | .33033 | .132 s |
| Penalty change alone | .62069 / .75119 | .64675 / .76254 | .31033 | .142 s |
| Marginal warm start | .80000 / .83808 | .76558 / .82598 | .19092 | .194 s |

The new final fit takes 20.4 sweeps on average. Including the pilot
increases total time. This diagnostic concerns support recovery on a
planted two-view structure. It is separate from real-data tuning and
the faster small-view solver. To repeat it, use

```sh
python support.py data/synthetic.mat --development
python support.py data/synthetic.mat -o rerun_support.csv
```

### Efficiency check

The table compares median elapsed time for five fixed sweeps over five interleaved repetitions, after warm-up, on the authors' synthetic data. Both paths include weight extraction. The reference uses the same update rules in Python with explicit Kronecker products for MSTF and dense primal solves for vMSTF. These timings compare implementation choices on a shared CPU. They do not measure the original MATLAB runtime.

| Method | Dense reference | Optimized | Speedup | Max absolute weight difference |
|---|---:|---:|---:|---:|
| MSTF | 165.00 ms | 82.07 ms | 2.01× | 1.36e-12 |
| vMSTF | 751.72 ms | 106.73 ms | 7.04× | 3.25e-13 |

A second run of the same benchmark during final checks gave 2.44× and 7.76× respectively, with the same maximum weight differences. Hardware load affects absolute times.

At these dimensions the full design has 200,000 doubles across tasks. The projected design for core updates has 8,000 and the largest stacked factor design has 40,000. These are matrix sizes, excluding temporaries and solver workspace. The model parameter counts from Section 4 are 2,400 and 280, respectively. The reference run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Timing varies with hardware and system load.

## Real data

Across seven real datasets, the strongest evidence under the mapped two-view protocols is on FOX and Emotions. Yeast and NUS-Scene still have gaps. On Corel5k the high binary accuracy is largely explained by label imbalance.

The [per-split results](results.csv) include validation scores, selected penalties, iterations, times and test metrics. See [NUS-Object and NUS-Scene](NUS.md) and [the six-view experiments](SIX_VIEWS.md) for the other datasets and limitations.

1. Put [emotions.mat](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/emotions.mat) and [yeast.mat](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/yeast.mat) in `data/`.
2. Extract the [FOX archive](https://drive.google.com/file/d/0B6PIPLNXk0o1Z18zYzQ3YjZkZnc/view) and run `python prepare.py fox /path/to/FOX --output data`. The script identifies the fixed descriptor vocabulary from unlabeled corpus counts, as documented in `prepare.py`. This filtering uses the full corpus. PCA and model fitting use training rows only.
3. Run `python evaluate.py data emotions fox yeast -o rerun.csv`. The commands use local data and leave the committed measurements intact.

Each seed from 0 to 4 draws a new 60/20/20 train/validation/test split shared by all labels. This keeps each row on the same side of the split across all tasks. The paper does not supply its original split indices. The base and mapped runs are separate experiments. Both fit preprocessing on training rows, center labels by training prevalence, restore that offset for prediction, and score the test rows only after selection. Each model maximizes the mean of validation ACC and macro AUC over tied penalties in {0.0001, 0.0003, 0.001}. MSTF also searches α in {0.15, 0.25} and uses supervised initialization and L-BFGS. Both solvers allow 1,000 iterations and use a relative tolerance of 0.0001. This compact search differs from the paper's full grid.

| Dataset | Base features | Mapped extension |
|---|---|---|
| Emotions | 64 timbre and 8 rhythm, standardized and clipped to ±3 | Per-view Gaussian kernel PCA to 64 and 16 dimensions |
| Yeast | 79 expression and 24 profile, standardized and clipped to ±3 | Per-view Gaussian kernel PCA to 64 and 16 dimensions |
| FOX | PCA to 19 text and 69 image dimensions per the supplement | Signed square root, unit row norm and PCA to 128 text and 8 image dimensions |

All views use a final multiplier of 0.05 before bias augmentation. PCA outputs use one global training standard deviation per view. The Gaussian kernel is `exp(-squared_distance / view_width)`. These changes affect the balance between additive and interaction terms.

ACC averages binary decisions across all rows and labels. AUC averages rank-based ROC AUC over labels with both classes, with average ranks for ties. FOX has exactly one class per row. Its main ACC decodes the largest score as positive and scores all four binary tasks. This differs from multiclass top-1 accuracy. The CSV also gives a uniform 0.5 threshold result for every dataset.

The cells below give mean ACC / mean AUC. The standard deviations and all five individual splits can be inspected with the evaluator and CSV.

| Dataset | Method | Table 3 | Base | Mapped |
|---|---|---|---|---|
| Emotions | MSTF | .785 / .820 | .78824 / .81492 | .81541 / .85506 |
| Emotions | vMSTF | .799 / .842 | .79132 / .82063 | .81401 / .85653 |
| FOX | MSTF | .979 / .997 | .97607 / .99534 | .99049 / .99837 |
| FOX | vMSTF | .976 / .996 | .97410 / .99486 | .98820 / .99784 |
| Yeast | MSTF | .807 / .708 | .79882 / .68453 | .80657 / .70235 |
| Yeast | vMSTF | .805 / .707 | .79793 / .67618 | .80881 / .70515 |

With the same selected models and a fixed threshold of 0.5, FOX ACC is .95279 for both base runs, .98410 for mapped MSTF and .98033 for mapped vMSTF. The mapped FOX and Emotions runs exceed both reported means under either decoder. On Yeast, mapped vMSTF exceeds the ACC target. Mapped MSTF ACC rounds to .807, falling short of the unrounded comparison by .00043. Both Yeast AUC measurements are below the published means.

These figures are independent comparisons. Different preprocessing can account for improvements. The runs do not establish the paper's overall rank against the seven competing methods.

## Citation

```bibtex
@inproceedings{WangSunNguyenMamitsuka2023,
  author    = {Xinyi Wang and Lu Sun and Canh Hao Nguyen and Hiroshi Mamitsuka},
  title     = {Multiplicative Sparse Tensor Factorization for Multi-View Multi-Task Learning},
  booktitle = {ECAI 2023},
  series    = {Frontiers in Artificial Intelligence and Applications},
  volume    = {372},
  pages     = {2560--2567},
  year      = {2023},
  publisher = {IOS Press},
  doi       = {10.3233/FAIA230561}
}
```
