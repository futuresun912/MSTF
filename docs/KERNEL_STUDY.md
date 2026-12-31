# Scoring new rows and testing cross-view effects

[Kernel maps](../mstf/kernel.py) · [Evaluation](../experiments/kernel_study.py) · [280 measurements](../results/kernel_study.csv) · [Tests](../tests/test_kernel.py)

## Scoring new rows

Fit each view once. A fitted map stores training features, kernel scales
and a projection. It needs neither query labels nor a new eigensolve.
This example uses two raw views and predicts three tasks.

```python
import numpy as np
from mstf import fit_mstf
from mstf.kernel import KernelMap, KernelPredictor
from mstf.screened import fit_screened_vmstf

rng = np.random.default_rng(19)
train = [rng.normal(size=(160, d)) for d in (8, 6)]
query = [rng.normal(size=(30, d)) for d in (8, 6)]
y = train[0][:, :3] * train[1][:, :3]
offset = y.mean(0)
maps, z = zip(*(KernelMap.fit_transform(x, 12) for x in train))
model = fit_mstf([(z, y-offset)], (.001,)*3, ranks=(4, 4),
                 solver="lbfgs", init="supervised", max_iter=20)
sparse = fit_screened_vmstf(z, y-offset, (.002, .002), max_iter=2000)
if not sparse.converged:
    raise RuntimeError(f"Unresolved gap {sparse.dual_gap}")

for fit in (model, sparse):
    packed = KernelPredictor(maps, fit, offset)
    scores = packed.predict(query, batch_size=16)
    reference = fit.predict([m.transform(x) for m, x in zip(maps, query)]) + offset
    np.testing.assert_allclose(scores, reference, atol=1.e-10, rtol=0.)
    print(scores.shape)
```

Apply any external feature normalization with the training statistics
before calling either predictor. The packed MSTF map projects directly
to each fitted latent space. For sparse vMSTF the maps accumulate main
effects directly into task scores and keep separate columns only for
the features in selected products. Dense vMSTF models can be passed
after calling [compact()](COMPACT.md). Packing can increase storage
when there are many tasks and very few retained components.

## Held-out binary accuracy / macro ROC AUC

The table averages 20 permutations per dataset. For each method,
the same selected fit yields both metrics. The [Table 3 means](../experiments/evaluate.py)
provide a reference. The splits, preprocessing, initialization and
optimization schedules differ from the paper.

| Model | Yeast | Emotions |
|---|---:|---:|
| Paper MSTF | .807 / .708 | .785 / .820 |
| Paper vMSTF | .805 / .707 | .799 / .842 |
| MSTF | .815779 / .730804 | .813936 / .855985 |
| MSTF, additive refit | .809524 / .712803 | .811204 / .850236 |
| MSTF, previous training settings | .814796 / .722017 | .810924 / .849200 |
| vMSTF | .815890 / .728740 | .814076 / .853537 |
| vMSTF, additive refit | .815166 / .726718 | .814986 / .853505 |
| Ridge, main effects | .814404 / .730115 | .815126 / .852139 |
| Ridge, main effects and products | .815942 / .737229 | .809734 / .849502 |

**Optimization.** Compared with the [earlier MSTF schedule](YEAST_WIDE.md)
applied to the same inputs, the new schedule gained .008786 AUC on Yeast
(20/20 splits) and .006785 on Emotions (17/20). On the first and second
ten splits separately, the AUC differences were .008689 and .008884 on
Yeast, .007045 and .006524 on Emotions. The example counts overlap across
permutations. Win counts describe split sensitivity, not independent trials.

**Interactions.** Three checks answer different questions.

- With the same initialization and iteration budget, refitting MSTF
  without products reduced mean AUC by .018001 on Yeast and .005749
  on Emotions. Removing the product contribution *after* training
  changed mean AUC by less than .00006 on either dataset. Most of the
  refit difference thus involves the learned main effects under this
  limited budget. It cannot be attributed to a large interaction
  contribution at prediction time.
- On Yeast, vMSTF improved AUC over its own additive refit by .002022
  (18/20 splits) and over post-fit deletion by .003453 (20/20).
  On Emotions, the corresponding changes were +.000032 and −.000522.
  The Emotions additive refit also had higher ACC.
- Ridge with all pairwise products had the highest Yeast means. On
  Emotions, additive ridge led on ACC and MSTF led on AUC. These
  results give no general advantage over ridge.

## Protocol

Development used training and validation rows of seeds 19000–19002.
We explored Gaussian and Laplacian kernels, bandwidths, landmark and
PCA features, view scaling and ridge starts. We evaluated seeds
19100–19109 first, then repeated the unchanged protocol on 19110–19119.
On replay all 140 first-batch rows matched in every field except timing.

1. Permute each dataset using the [common splitter](../experiments/evaluate.py).
   Yeast uses 1,450/484/483 rows and Emotions 356/118/119 rows for
   training, validation and testing. Center labels by the training mean.
   Restore the mean before applying the .5 threshold. AUC includes all
   14 or 6 tasks on every split.
2. Split Yeast into 79 and 24 columns, and Emotions into 64 and 8.
   Standardize Emotions with the training mean and standard deviation
   (floor 1e-6) and clip at ±3. Within each view average Gaussian
   kernels on these inputs and their unit-length rows. The exponent is
   minus squared distance times 3 for Yeast and 1.5 for Emotions,
   divided by the corresponding median training squared distance.
   Fit centered kernel PCA on the training set. Retain 256/128 and
   128/64 components respectively. This step uses no labels.
3. Use the [per-view ridge directions](YEAST_WIDE.md#protocol) plus a
   constant as MSTF factors. Multiply nonconstant rows by .5. For each
   candidate r in {.0005, .002} use penalties (r, r, r/4) and at most
   eight L-BFGS steps. The previous schedule uses unit gain, (r, r, r)
   and twelve steps. These are finite-budget comparisons. The additive
   refit passes the same starting factors to RestrictedViews.mstf.
4. For [screened vMSTF](SCREENED_SPEED.md), the group penalties are
   {.00075, .001, .0015} on Yeast and {.001, .002, .004} on Emotions.
   Use half the group penalty for each quadratic penalty. Require the
   relative gap tolerance 1e-6 for every candidate, with up to 2,000
   inner iterations and 12 rounds. The selected models retained 6–23
   and 2–57 cross-products respectively.
5. Both ridge controls use penalties {.5, 2, 5} on the centered Gram.
   The product control adds all products scaled by √2. Compute its Gram
   as A + B + 2(A ⊙ B) from the two feature Grams. Each control tunes
   independently. For every method retain the first maximum of mean
   validation ACC and AUC, without refitting on validation rows. Make
   every prediction before reading the test labels for scoring.

## Computation

Median CPU milliseconds per held-out query set on one BLAS thread
include kernel construction and projection on preprocessed views.
For each fit take the median of five alternating runs after warm-up.
The ratios are medians of within-split ratios. Packing is a one-time
cost excluded from inference. All 299,040 binary decisions agreed.
The largest absolute score difference was below 3.2e-15.

| Data and model | Separate map and predictor | Packed | Speedup | Faster |
|---|---:|---:|---:|---:|
| Yeast MSTF | 45.51 | 28.87 | 1.62× | 19/20 |
| Yeast vMSTF | 41.56 | 25.70 | 1.60× | 20/20 |
| Emotions MSTF | 2.01 | 1.38 | 1.37× | 20/20 |
| Emotions vMSTF | 2.11 | 1.47 | 1.47× | 20/20 |

MSTF validation search was 1.34× faster on Yeast and 1.32× on Emotions
than the previous schedule. The shorter iteration cap contributes to
the difference. The CSV repeats preparation time per model. Count it
once per split. Ridge computes all query scores during its dual solve,
so search times across different model families have different scope.

## Reproduce

Download [Yeast](YEAST.md#reproduce) and [Emotions](EMOTIONS.md#protocol-and-replication)
to `data/`. The first command summarizes both cohorts and the combined
archive without requiring raw data. For a new run choose a fresh path.

```sh
python -m experiments.kernel_study
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.kernel_study data -o repeat_kernel.csv
python -m unittest tests.test_kernel
```
