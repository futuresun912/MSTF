# Sparse vMSTF prediction

[Model export](../mstf/model.py) · [Product scoring](../mstf/restricted.py) ·
[Benchmark](../experiments/benchmarks/compact_study.py) · [All results](../results/compact.csv) · [Tests](../tests/test_compact.py)

```python
from mstf import fit_vmstf

model = fit_vmstf([(train_views, train_targets)], penalties=(.0003, .0003))
predictor = model.compact()
scores = predictor.predict(query_views, batch_size=400)
print(len(predictor.terms), len(model.core))
```

The predictor is an independent snapshot. Keep any target centering
or preprocessing from training. For example, add the training means
back to the scores if you fit on centered labels. Export once after
fitting. The returned `RestrictedModel` supports aligned `predict`,
`feature_norms` and size-checked `weights`. Keep the original model
for task-specific `predict_tasks`.

The compact representation stores one coordinate tuple, coefficient
row and scale per surviving product. Index zero is the constant in
each view. Export drops a product only if its **fitted coefficients
are exactly zero for every task**, independent of gate magnitude.
For empty support the predictor still validates dimensions and returns
zeros. With dense coefficients the extra indices and column gathers
can make compact prediction more expensive. Factorized MSTF already
operates in its latent coordinates and does not use this export.

## Validation on NUS-Scene

We reran the 16 validation-selected vMSTF fits from the
[PCA comparison](SCENE_PCA.md). A fit used 1,200 training images and
15 outputs on each of eight disjoint blocks for each of two feature
pipelines. Their 39 + 39 components yield 1,600 augmented products.
The two pipelines share test rows, so there are 3,200 unique test
images and 96,000 paired binary decisions across both pipelines.

| Input | Mean active rows | Mean cross-view products | Dense ms | Compact ms | Median paired speedup |
|---|---:|---:|---:|---:|---:|
| Raw PCA | 118.5 | 42.875 | 7.179 | 1.469 | 4.73× |
| Spatial PCA | 109.5 | 30.500 | 7.040 | 1.401 | 4.83× |
| Both | 114.0 | 36.688 | 7.179 | 1.469 | 4.83× |

A cross-view product uses two nonconstant coordinates. One raw fit
used none. On average 92.875% of coefficient rows were all zero,
a property of this fitted model, scaling and regularization grid.
This does not identify ground-truth causal features. Weight tensors
matched exactly and the largest score difference was below 6.67e−16.
All threshold decisions, accuracies and macro AUCs were unchanged.
Other summation orders can produce small floating-point differences.

Single-thread process CPU timing covers `predict` on 400 images
with precomputed views, including input checks. After one warm-up
per path we alternated scoring order over nine paired calls and took
a median for each model. Compact scoring was faster for all 16 fits.
The table reports medians of the two times and their paired ratios
separately. Median one-time export was .536 ms. Model fitting,
projection and export are excluded from prediction time. Mean array
storage for the coefficients, scales and any indices fell from
204,800 to 16,416 bytes per fit, excluding Python objects, training
history, preprocessing parameters and temporary buffers.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_compact
python -m experiments.benchmarks.compact_study data -o rerun_compact.csv
```

Prepare the data as in [NUS.md](NUS.md). The benchmark reads only
the selected penalties for fitting and checks its final metrics against
the archive. Use `--reference` to supply a fresh paired PCA CSV from
`scene_pca_study.py`. The checks use the same NumPy block order and
assume a compatible eigensolver and numerical environment.
