# Packed inference for NUS-Scene color models

[Predictor](../experiments/scene/scene_packed.py) · [Tests](../tests/test_scene_packed.py) ·
[Paired study](../experiments/scene/scene_packed_study.py) · [Measurements](../results/scene_packed.csv)

Use this after fitting a [SceneColor](SCENE_COLOR.md) model. Predicting
new rows requires four kernel regressions for either the validation-selected
or refitted model. This optional inference path reuses log histogram
distances and accumulates texture and profile kernels in place.

```python
from experiments.scene.scene_color import SceneColor
from experiments.scene.scene_packed import pack_color

path = SceneColor(x_train, y_train, x_val, y_val)
prefix, refit = path.fit_pair("MSTF", seed=11901)
deployed = pack_color(refit)
scores = deployed.predict(x_new, batch_size=400)
labels = scores >= .5
```

For a learned color mixture from `SceneStack`, use `pack_stack(refit)`
from the same module. It applies the fitted mixture to the four kernel
regression outputs in the original task order.

Packing reads only the fitted mapping and keeps its calibration and
scoring functions. Each packed predictor can process many query batches.
To release the original transformed training matrices, let the original
path and both unpacked predictors go out of scope. Packing itself needs
both sets of arrays. The packed representation still contains transformed
training data. Treat it with the same care as the fitted original.

## Computation

The Gaussian with bandwidth w has log kernel

```math
-\|q-x\|^2/w =
[q, 1, \|q\|^2]\,[2x/w,-\|x\|^2/w,-1/w]^\top.
```

Store the augmented training rows on the right once. Each query matrix
product includes the row and column norms and the bandwidth. Clamp its
result at zero from above before exponentiation. This reduces the number
of passes over the batch-by-training matrix.

The shifted log transformations of CH and CORR also appear in the pooled
color field and in the color-plus-edge field. Check exact equality of
the fitted minima, origins and transformed training columns first.
If the checks pass, add the CH and CORR log kernels weighted by their
bandwidths divided by the pooled bandwidth. For the color-plus-edge
field, rescale this sum by the corresponding bandwidth ratio and add
the edge log kernel. Exponentiate each combined value separately.
If any check fails, project all four fields independently.

The transformations are algebraically equivalent in real arithmetic.
Augmented products, grouping and bandwidth operations change float32
rounding. A score near 0.5 or two nearly tied outputs can change
classification or ranking. Keep the original model for bitwise replay.
Use the original shared predictor for comparisons of paired prefix and
refit models in a single call.

## Measurement

The paired benchmark uses the same refitted logistic MSTF predictors
and held-out image blocks as the [color study](SCENE_COLOR.md). It
compares scores without consulting test labels. For each block it
packs one model, measures the peak allocations traced by Python during
one discarded prediction per implementation, then alternates order
for two timed repetitions. Each call scores 400 raw descriptors
against 1,600 training images for 15 labels. The timings include
descriptor transformations, all kernel regressions, calibration and
the downstream tensor calculation. They exclude training, packing
and data loading. Traced peaks exclude persistent model storage and
can miss allocations in native libraries.

There were 8 disjoint test blocks and 48,000 distinct binary
decisions. The maximum absolute score change was 3.271e-06, with
0 changes at the 0.5 threshold. The packed fields required 1,765
dot-product coordinates per image pair, down from 2,143. This includes
the extra norm and intercept columns. Median traced peak temporary
allocation fell from 17.92 to 12.82 MiB.

Average the two CPU times per block before taking medians. Median
time was 1.311 s originally and 1.018 s after packing. The median
paired speedup was **1.27×**, with 6 of 8 blocks faster.
Packing took a median 0.105 s once per model. Counting this cost
against just one 400-image batch gave a median paired speedup of
1.07×. These timings come from a busy shared machine.
They describe batched deployment of the refitted MSTF color predictor.
Training, single-image latency and other deployment models are outside
this timing comparison.

## Reproduction

Prepare the Scene data as described in [NUS.md](NUS.md). Run from the
repository root with one BLAS thread. The command without arguments reads the included timing table.
Use a fresh output path to repeat the study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene_packed
python -m experiments.scene.scene_packed_study
python -m experiments.scene.scene_packed_study data --blocks 8 --repeats 2 -o run_packed.csv
```
