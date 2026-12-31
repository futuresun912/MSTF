# Multiplicative Sparse Tensor Factorization

[Home](../README.md) · [All experiments](README.md)

Run commands from the repository root. The archived scores live under [results/](../results/).

This repository implements **MSTF** and **vMSTF** from [Wang, Sun, Nguyen and Mamitsuka, ECAI 2023](https://doi.org/10.3233/FAIA230561). It is an independent NumPy/SciPy implementation of the squared-loss models with a MATLAB/Octave interface. The [original MATLAB release](https://github.com/xywang27/MSTF/tree/fbe8359e5d50ac975b83cf25c6bd0770b61521ea) contains the supplement and the authors' synthetic data.

[Quick start](#quick-start) · [MATLAB and Octave](#matlab-and-octave) · [Citation](../README.md#citation)

## Earlier experiments

- [NUS-Scene color scores and sample size](SCENE_COLOR.md) uses
  3,200 test images excluded from the new feature screen. At 1,600
  labeled images the color recipe with a logistic offset corrected 32
  more decisions out of 48,000 per tensor model, with lower AUC. The paired
  ACC intervals include zero. A separate cross-fitted study with
  12,800 labeled images reached .88294 ACC / .85418 AUC for MSTF
  and .88292 / .85419 for vMSTF. Both still miss the paper ACC
  targets. Ridge achieved similar results.
- [Faster task-specific kernel selection](SCENE_RIDGE_PATH.md) reuses
  an eigendecomposition across 25 penalties. Median paired preprocessing
  speedup was 1.93× versus repeated Cholesky solves reusing the kernels.
  All 288,000 decisions agreed. The spectral path used more temporary
  memory, and a single fixed penalty remains cheaper.

- [Sparse vMSTF prediction](COMPACT.md) skips exactly zero product rows
  with `model.compact()`. On 16 NUS-Scene fits, 114 of 1,600 products
  survived on average. Scoring precomputed views was 4.83× faster at
  the median with all 96,000 decisions unchanged.
- [NUS-Scene audit and faster PCA](SCENE_PCA.md) checks all 33 labels
  and the native descriptor files. Feature-space PCA was 10.56×
  faster at the median. Dropping the final column per descriptor
  did little to explain the ACC gap. Spatial profiles improved
  ranking but slightly reduced accuracy.
- [Sharing across task groups](SCENE_PARTITION.md) reduced total CPU
  from 32.32 to 14.20 seconds when fitting three groups on eight blocks.
  With the same supervised features, joint MSTF and vMSTF improved
  mean AUC by .00105 and .00154 over independent heads. Ridge still
  has the highest AUC. Both tensor models remain below the paper's
  NUS-Scene ACC means.

- [Faster alternating least squares](FACTOR_GRAM.md) contracts shared
  tasks before forming the factor equations. On eight NUS-Scene PCA
  splits the median paired fit speedup was 10.23× over four equal
  sweeps. All 48,000 decisions matched. Use `solver="als_direct"`
  for the previous calculation. `model.feature_norms()` reports
  the magnitude of every feature slice, including the constant.
  [Three-view controls](FACTOR_GRAM.md#positive-and-negative-controls)
  show where the product model improves on additive ridge.

- [Selection and refitting on disjoint Scene blocks](SCENE_REFIT.md)
  uses the same untouched test images before and after adding 400
  validation rows to each 1,200-row training set. MSTF rises from
  .87169 ACC / .82309 AUC to .87413 / .82890. vMSTF rises from
  .87190 / .82373 to .87385 / .83023. These optional supervised
  features still miss the paper ACC targets. The two fits share
  one kernel factorization per view.
- [Scene texture and color profiles](SCENE_GEOMETRY.md) improve
  accuracy over Joint on 9/10 fresh MSTF splits and 7/10 vMSTF
  splits. Mean ACC rises from .87053 to .87188 for MSTF and from
  .87080 to .87177 for vMSTF. AUC falls slightly to .81475 and
  .81507. These supervised inputs remain optional. The
  [fitted predictor](../experiments/scene/scene_geometry_predict.py) can score new
  descriptor batches without refitting the kernels.
- [Refitting all three product structures](MASKED.md) on 12 more
  permutations per dataset supports same-label vMSTF interactions
  on NUS-Object. ACC / AUC increase from .89976 / .90883 to
  .90196 / .91239. The same comparison has mixed results on Scene
  and Yeast. Masked fitting now supports factorized MSTF as well.
- [NUS-Scene with fitted view weights](SCENE_POOL.md) gives MSTF
  .87246 ACC / .82095 AUC and vMSTF .87173 / .82180 over 35 earlier
  draws. Both exceed the paper's AUC means, while ACC remains about
  three percentage points below target. Ridge has the highest AUC.
  These results use supervised features.
- [Variable projection](PROFILED.md) solves the core at each L-BFGS
  evaluation. With two 39-dimensional PCA views, four-candidate NUS
  searches ran 1.50–4.10× faster. All 80 paired training objectives
  improved. Generalization varied by dataset and model size.

### Choose a solver

| Inputs | Suggested mode | Where to start |
|---|---|---|
| Wide two-view vMSTF, shared rows and k = 2 | fit_screened_vmstf | [Working sets and dual gap](SCREENED_SPEED.md) |
| Gaussian kernel PCA on new examples | KernelMap and KernelPredictor | [Scoring new rows](KERNEL_STUDY.md) |
| General MSTF problems | als (default) | [Basic usage](#quick-start) |
| Two views and k = 2 | profiled | [Explicit core and task-specific scoring](PROFILED.md) |
| Large rank product, modest row count | dual or profiled_dual | [Implicit cores](DUAL_CORE.md) and [profiled fitting](PROFILED.md) |
| Two views, equal group sizes | paired or balanced | [Batched updates](BALANCE.md) |
| Repeated fits on shared rows | AlignedViews | [Cached sufficient statistics](#aligned-two-view-fits) |
| Specified products, two-view MSTF or multi-view vMSTF | RestrictedViews | [Reduced designs and controls](MASKED.md) |

Use validation data to compare settings. Faster convergence on the
training objective can increase test error.

[Earlier experiments](EXPERIMENTS.md)

## Quick start

Use Python 3.10 or later. The commands below run a self-contained example and numerical tests. Set the thread limits before starting Python for reproducible CPU benchmarks.

```sh
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python -m experiments.synthetic.synthetic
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

Run `addpath(fullfile(pwd, 'matlab'))` from the repository root first.

Run `demo_mstf` in the repository root with Python and the dependencies on PATH. The bridge uses `python3` on Unix and `python` on Windows. It transfers MAT v7 arrays in a temporary directory. The demo verifies both Python predictions against direct matrix products in MATLAB syntax. Tested with GNU Octave 9.4.0 on Linux. MATLAB and Windows were not run.

```matlab
% X is a groups-by-views cell array, Y contains one matrix per group.
% Q is a single row of query views.
X = {randn(200, 8), randn(200, 5)};
Y = {X{1}(:, 1:2) .* X{2}(:, 1:2)};
Q = {randn(10, 8), randn(10, 5)};
[a, feature_norms] = mstf_fit(X, Y, [.001 .001 .001 .4], Q);
% Optional second output. Index 1 in each vector is the constant.
[~, order] = sort(feature_norms{1}(2:end), 'descend');
b = mstf_fit(X, Y, [.001 .001], Q);
disp(a.predictions)
% One-based indices in the augmented views, 1 denotes a constant
terms = [1 1; 2 1; 1 2; 2 2; 3 3];
mask = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'restricted', terms);
scores = mstf_restricted_predict(mask, Q);
% Optional solvers, checked by demo_mstf
c = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'aligned');
d = mstf_fit(X, Y, [.001 .001], Q, 'aligned');
e = mstf_fit(X, Y, [10 .1], Q, 'sparse_start');
f = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'paired');
g = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'balanced');
h = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'dual');
more_scores = mstf_dual_predict(h, Q);
j = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'profiled');
k = mstf_fit(X, Y, [.001 .001 .001 .4], Q, 'profiled_dual');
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
- Array-size checks reject oversized interaction matrices, factor updates, explicit weights and L-BFGS state. For explicit cores, storage grows with the product of ranks. Implicit modes instead use sample-space kernels.

## Aligned two-view fits

For a single group with two small views and common rows,
[AlignedViews](../mstf/aligned.py) caches the augmented row products, their Gram
matrix and the product with the targets. Construct a separate cache for
each training split and input scale. For p = (d1 + 1)(d2 + 1), the cache
uses O(np + p² + pT) space for n examples and T tasks. The Gram matrix
is limited to four million entries. Use the standard solvers for wide
views, multiple groups or mismatched rows.

```python
from mstf.aligned import AlignedViews

cache = AlignedViews(x, y)  # training arrays from Quick start
a = cache.mstf((.001, .001, .001), alpha=.5, seed=0)
b = cache.vmstf((.001, .001))
scores = a.predict(new)
```

Prepare the three [two-view datasets](REFINE.md), set the single-thread
limits above, then run

```sh
python -m experiments.refine data --cached -o rerun_cached.csv
python -m experiments.benchmarks.aligned_benchmark data -o rerun_timing.csv
```

[Paired benchmark](../results/aligned_benchmark.csv) on seeds 0–4, median CPU seconds per split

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

Download [synthetic.mat](https://github.com/xywang27/MSTF/blob/fbe8359e5d50ac975b83cf25c6bd0770b61521ea/synthetic.mat) to a local data directory. Run `python -m experiments.synthetic.synthetic data/synthetic.mat` for the reported numbers. Omitting the file generates an independent draw following Section 7.1.1. The script reconstructs raw views from the authors' rank-one observations. The planted weights enter evaluation only.

Using all 100 samples of each of five tasks for the Figure 2 recovery diagnostic gives the following results. A fiber is active when its task-vector norm exceeds 0.0001 times the largest learned fiber norm. The support AUC ranks all fibers without this threshold. These are recovery metrics for known synthetic weights, distinct from classification on new samples.

| Method | Active of 400 | Support F1 | Support AUC | Relative weight error | Sweeps |
|---|---:|---:|---:|---:|---:|
| Planted | 126 | — | — | — | — |
| vMSTF | 68 | 0.60825 | 0.73390 | 0.392627 | 40 |
| MSTF | 126 | 1.00000 | 1.00000 | 0.000198 | 26 |

The default penalties are (1000, 1) and (0.1, 0.1, 0.1), respectively. MSTF uses rank 4 in both views. On the authors' file, the relative population RMSE at ranks 2 through 6 was 0.72875, 0.38441, 0.000190, 0.000196 and 0.000231. This is an analytic prediction error against the noiseless teacher under the specified Gaussian feature distribution. The true rank minimized this error in that example. On the independent default draw, rank 5 slightly outperformed rank 4. Both examples show a sharp improvement approaching rank 4. The stronger claim of an invariably optimal true rank needs more evidence.

Run `python -m experiments.synthetic.recovery` for a [ten-draw check](../results/recovery.csv) on seeds 0–9. With both ranks set to four, mean support F1 was 0.99758 and support AUC was 1.00000. Eight runs had perfect F1 at the fixed relative threshold. The mean vMSTF F1 and AUC were 0.59766 and 0.72513. Rank four minimized relative population RMSE on 4 of 10 draws, rank five on 5 and rank six on 1. The rank sweep is a diagnostic on known teachers and is excluded from real-data tuning.

### Optional vMSTF initialization

The original vMSTF fit often misses weak fibers. A second fit initialized
with marginal energies of the first recovers more of the support in
these experiments. [support.py](../experiments/synthetic/support.py) uses no true weights or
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
diagnostic](../results/support.csv) on the authors' example and ten additional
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
python -m experiments.synthetic.support data/synthetic.mat --development
python -m experiments.synthetic.support data/synthetic.mat -o rerun_support.csv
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

Across seven real datasets, the strongest evidence under the mapped two-view protocols is on FOX and Emotions. The early Yeast map below missed both AUC targets. The [wider kernel maps](KERNEL_STUDY.md) exceeded both reference means for both models on new Yeast splits. NUS-Scene ACC remains below target. On Corel5k the high binary accuracy is largely explained by label imbalance.

The [per-split results](../results/results.csv) include validation scores, selected penalties, iterations, times and test metrics. See [NUS-Object and NUS-Scene](NUS.md) and [the six-view experiments](SIX_VIEWS.md) for the other datasets and limitations.

1. Put [emotions.mat](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/emotions.mat) and [yeast.mat](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/yeast.mat) in `data/`.
2. Extract the [FOX archive](https://drive.google.com/file/d/0B6PIPLNXk0o1Z18zYzQ3YjZkZnc/view) and run `python -m experiments.data.prepare fox /path/to/FOX --output data`. The script identifies the fixed descriptor vocabulary from unlabeled corpus counts, as documented in `prepare.py`. This filtering uses the full corpus. PCA and model fitting use training rows only.
3. Run `python -m experiments.evaluate data emotions fox yeast -o rerun.csv`. The commands use local data and leave the committed measurements intact.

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
