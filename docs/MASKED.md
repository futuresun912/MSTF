# Which cross-view products help?

The comparison fits the allowed products from the first step onward.
This lets the remaining coefficients adjust when an interaction is
unavailable. The previous [vMSTF experiment](INTERACTIONS.md) used
this approach for two datasets. We extend it to factorized MSTF and
test both models on three datasets and two synthetic controls.

## Fit and predict

For two views, row (i, j) of the allowed list includes the product of
augmented feature i from view one and feature j from view two. In
Python zero denotes the constant. All tasks use the same list, which
must be fixed without reference to test labels.

```python
from mstf.restricted import RestrictedViews, label_terms

# Both views have T score columns in the same label order.
terms = label_terms(Y.shape[1], "diagonal")
path = RestrictedViews([A, B], Y, terms)
m = path.mstf((.001, .001, .001), alpha=.5)
v = path.vmstf((.001, .001))
scores = m.predict([A_query, B_query], batch_size=128)
```

Use `"additive"` to keep the bias and both sets of main effects.
The diagonal list also allows each label's two feature scores to
multiply. Every resulting feature can contribute to **all** outputs.
For all products use [AlignedViews](../mstf/aligned.py). It avoids storing
a separate list for the full grid.

In MATLAB and Octave the constant is column **1**, and raw column j
has augmented index j+1. The compact model stores one row per allowed
product in `coefficients`. Query views contain no constant column.

```matlab
terms = [1 1; 2 1; 1 2; 2 2];
m = mstf_fit({A, B}, {Y}, [.001 .001 .001 .5], {}, 'restricted', terms);
scores = mstf_restricted_predict(m, {A_query, B_query}, 128);
```

## Restricted objective

Define D as the design with P allowed augmented products. For MSTF,
let A and B denote the gated factors and G the matrix of latent cores.
For row p with indices (i, j), set H[p] to the flattened outer product
of A[i] and B[j]. Predict DHG. This masks the effective weight tensor
at its input coordinates. Masking the latent core would generally
mix excluded and permitted features. The masked weight tensor need
not have the same multilinear ranks as the unmasked tensor.

The [implementation](../mstf/restricted.py) obtains the initial core by ridge
regression on DH and optimizes both gates, both factors and G using
the same joint L-BFGS objective and penalties as the aligned path.
With W = HG and E = (DᵀDW − DᵀY)/n, the data gradients for G and H
are HᵀE and EGᵀ. Reshape each row of the latter to a matrix, multiply
by B[j] for the A derivative and transpose it before multiplying by
A[i] for the B derivative. Sum contributions to repeated input rows.
The entire design and Gram use nP and P² entries. The selected factor
basis uses P times the product of the two ranks. At prediction time
only the allowed input coefficients HG are needed. The returned
Python `RestrictedModel.core` contains those folded coefficients.
The vMSTF path continues to support more than two views.

[Tests](../tests/test_masked.py) compare arbitrary masks with explicit dense
derivatives, finite differences, the conditional ridge solution, the
unmasked solver with reordered terms and the additive identity.

## Protocol

The [real-data study](../experiments/masked_study.py) uses 12 fresh permutations
550–561 per dataset. It compares three structures with the same
training rows, validation rows, test rows and candidate grid on each
draw. All methods independently select the candidate maximizing
validation ACC + macro AUC. Ties retain the first candidate. One
shared feature preparation is charged once per split. Images can
recur across splits. Counts describe these draws only.

- NUS uses 2,000 images per draw with a 1,200/400/400 partition.
  Yeast uses all 2,417 rows, split 60/20/20. Labels on an image are
  kept together. A score of .5 or greater predicts the positive class.
- NUS-Object and Yeast keep the [deleted-score representation](REFINE.md).
  NUS-Scene uses the frozen [Joint pipeline](SCENE_POOL.md), including
  the two fitted view slopes and 1.05 gain for every mask. This
  isolates product removal on the previous representation. The
  [new Scene representation](SCENE_GEOMETRY.md) has separate draws.
- These are supervised transformations of the original descriptor
  blocks. Training features use deleted kernel predictions, and
  held-out rows use training coefficients. Both fitted models can
  already share information through the inputs and the fitted gates.
  The additive model is a control for the second-stage product terms.
- [Grids](../experiments/refine.py) for each mask use four MSTF candidates with an
  80-step cap and five vMSTF candidates with a 40-step cap. All runs
  use one BLAS thread. Search time includes the second-stage design,
  fitting and validation. It excludes common preparation and final
  test scoring. Order rotates across seeds. Processor load varied.

## Paired results

Each entry reports mean binary accuracy / macro AUC in the
[216 observations](../results/masked_study.csv). The last two columns count
strict improvements over additive on each metric, out of 12.

| Dataset | Method | Additive | Diagonal | Full | Diagonal wins | Full wins |
|---|---|---|---|---|---|---|
| Object | MSTF | .89676 / .90250 | .89676 / .90239 | .89693 / .90251 | 5 / 7 | 5 / 6 |
| Object | vMSTF | .89976 / .90883 | .90196 / .91239 | .90182 / .91185 | 10 / 11 | 10 / 10 |
| Scene | MSTF | .87231 / .82642 | .87239 / .82619 | .87246 / .82659 | 5 / 6 | 7 / 7 |
| Scene | vMSTF | .87169 / .82741 | .87189 / .82751 | .87168 / .82734 | 5 / 7 | 4 / 3 |
| Yeast | MSTF | .81635 / .74164 | .81591 / .74122 | .81603 / .74300 | 4 / 5 | 6 / 7 |
| Yeast | vMSTF | .81720 / .74324 | .81752 / .74369 | .81724 / .74355 | 8 / 6 | 6 / 6 |

The clearest product gain is for vMSTF on NUS-Object. Same-label
products improve mean ACC by .00220 and AUC by .00356. Including
every cross-label pair does not improve the mean further. For MSTF
on Object the mean change from additive to full is less than .0002
on each metric. On Scene and Yeast the small changes are mixed.
No mask is selected using these test outcomes.

With the frozen inputs, even additive exceeds both paper means for
Object and Yeast. For Scene all three structures exceed the AUC
reference on this batch of splits but fall short of the ACC reference.
Mean ACC for the training-majority rule is .84277 on Object, .83097 on
Scene and .76932 on Yeast. These comparisons concern the reconstructed
datasets and include the effects of the supervised representations.

### Cost of model selection

Values are median process CPU milliseconds per search, excluding the
shared kernels. Product counts include main effects and the intercept.

| Dataset | Terms, additive / diagonal / full | MSTF, additive / diagonal / full | vMSTF, additive / diagonal / full |
|---|---:|---:|---:|
| Object | 15 / 22 / 64 | 366.7 / 385.7 / 324.1 | 38.6 / 48.2 / 67.6 |
| Scene | 31 / 46 / 256 | 180.6 / 295.0 / 456.9 | 79.9 / 98.9 / 402.4 |
| Yeast | 29 / 43 / 225 | 348.9 / 532.0 / 610.1 | 58.2 / 70.3 / 347.4 |

The vMSTF diagonal search is 4.07× as fast on Scene and 4.95×
as fast on Yeast as the full search. Including feature preparation,
median CPU times change from 3.346 to 2.974 s and from 1.844 to
1.538 s, respectively. The factorized solver retains its latent cores
even with a small mask. Its full search is faster on Object.

## Positive and negative controls

In this [additional simulation](../experiments/synthetic/masked_controls.py) the two views
have four independent standard normal columns each. For target j the
additive signal is (xⱼ + zⱼ)/√2. The other signal is xⱼ zⱼ. The
same 240 training rows receive the same independent Gaussian noise
with standard deviation .25 in both cases. Each of 12 seeds 640–651
has 1,000 independent test rows scored against the noiseless signal.
Every penalty is .001. MSTF uses full ranks. This checks the expected
behavior of the masks outside the paper's simulation.

| Signal | Method | Additive RMSE | Diagonal RMSE | Full RMSE |
|---|---|---:|---:|---:|
| Additive | MSTF | .04886 | .05994 | .08510 |
| Additive | vMSTF | .04812 | .05729 | .07772 |
| Products | MSTF | 1.02717 | .05690 | .08383 |
| Products | vMSTF | 1.02739 | .05516 | .07593 |

In the [144 control fits](../results/masked_controls.csv), both algorithms
benefit from diagonal versus additive on 12/12 product draws and
0/12 additive draws. The diagonal set matches the generating mechanism
in the product case. Knowing which interactions to allow matters.

## Reproduce

Prepare the three files following [NUS.md](NUS.md) and the
[Yeast instructions](guide.md). Output files must be new. Run
`python -m experiments.masked_summary` without an argument to check the archives.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MALLOC_TRIM_THRESHOLD_=131072
mkdir -p rerun
python -m experiments.masked_study data -o rerun/masked_study.csv
python -m experiments.synthetic.masked_controls -o rerun/masked_controls.csv
python -m experiments.masked_summary rerun
python -m unittest -v tests.test_masked
```
