# Refitting vMSTF with selected interactions

The [earlier ablation](REFINE.md) removed bilinear terms after fitting.
That leaves main effects optimized in the presence of the removed terms.
Here each model refits all allowed coefficients and independently
selects its regularization. The same masked solver can avoid constructing
a large tensor design when only specific products are of interest.

## API

An integer tuple specifies one product. Use 0 for a constant and j for
the j-th raw coordinate, indexed from 1. Supply distinct tuples with
one index per view. The design contains exactly these columns in this
order. Every target uses the same candidate products. The optimizer
uses the [aligned vMSTF](../mstf/aligned.py) gate updates with the excluded
coefficients fixed at zero. Preselect the allowed set with prior
knowledge or training data only.

```python
from mstf.restricted import RestrictedViews, label_terms

# For two 7-column views in the same label order.
terms = label_terms(7, "diagonal")
cache = RestrictedViews(views, targets, terms)
model = cache.vmstf((.001, .001), max_iter=40, tol=1e-5)
scores = model.predict(query)
```

[RestrictedViews](../mstf/restricted.py) supports two or more aligned views.
The allowed width P must satisfy the same P² Gram budget as the
aligned solver. No full design or tensor is built unless explicitly
requesting dense diagnostic weights. `model.terms` gives the ordering
of the reduced coefficients and gates.

## Independent controls

We used the unchanged [training-only kernel features](REFINE.md)
and five vMSTF settings on seeds 330–341. Every split uses the same
rows for all three fits. Use 60/20/20 training, validation and test
proportions on a 2,000-row sample from NUS-Object and all rows of Yeast.
The selection criterion is the average of validation ACC and AUC.
The two views each have T columns, one deleted kernel prediction per
label. The models all include a constant and both sets of main effects.
Additive fits omit all products of two nonconstant features. Diagonal
fits include the T products of the two views' scores for the same
label. Full fits include every pair of label scores. All models still
share information across tasks through preprocessing and gate fitting.

| Data | Terms | Width | Mean ACC | Mean AUC | Median search ms |
|---|---|---:|---:|---:|---:|
| NUS-Object | Additive | 15 | .90176 | .90610 | 20.09 |
| NUS-Object | Diagonal | 22 | .90375 | .91051 | 25.44 |
| NUS-Object | Full | 64 | .90408 | .91080 | 38.82 |
| Yeast | Additive | 29 | .81508 | .74015 | 30.84 |
| Yeast | Diagonal | 43 | .81511 | .74047 | 42.57 |
| Yeast | Full | 225 | .81495 | .74028 | 136.08 |

The [72 measurements](../results/interactions.csv) show full vMSTF beating the
refitted additive control on 10/12 NUS-Object splits for ACC and 12/12
for AUC. The diagonal model does so equally often. Full beats diagonal
on 5/12 and 6/12 respectively. This supports a contribution from
same-label products on Object. The extra cross-label products have
little consistent benefit. On Yeast, the differences are small and
full vMSTF improves over additive on only 1/12 ACC and 6/12 AUC scores.

All three variants exceed the vMSTF Table 3 means on both datasets
(.885 / .884 for Object and .805 / .707 for Yeast). Supervised view
preparation is common to all three and differs from the original input
representation. These split-level comparisons are descriptive because
the sampled rows overlap across seeds.

Times measure the second-stage search with one BLAS thread. The same
view maps are prepared once per split. Their median cost was 1.282 s
on Object and .940 s on Yeast. The 3.20× ratio of full to diagonal
search times on Yeast therefore does not apply to end-to-end fitting.

## Reproduction

Use the files described in [the data instructions](REFINE.md).
Run the following commands from the repository root.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest tests.test_restricted
python -m experiments.interaction_study data -o rerun_interactions.csv
```
