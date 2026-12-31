# NUS-Scene stress test on fresh permutations

[scene.py](../experiments/scene/scene.py) evaluates two fixed pipelines on seeds 40–44. Each permutation samples 2,000 images from the [same 16,404-row Scene pool](NUS.md) and allocates 1,200 / 400 / 400 to training, validation and testing. Each method sees identical row IDs. These are fresh permutations of the available population. They are not an external test dataset.

## Design

- **Reference.** The [refinement pipeline](REFINE.md) averages descriptor kernels within each of the two views. Each view then produces leave-one-out kernel ridge predictions. The validation criterion is mean ACC and macro AUC.
- **Descriptor.** Apply kernel ridge regression separately to each of CH, CORR, EDH, WT and CM, then average the prediction vectors within the same view groups (first three and last two). This lets each descriptor contribute a different fitted mapping. Select the second-stage model by validation macro AUC. This changes both the fusion point and the selection metric, so this comparison measures their joint effect.

Both use the same dual-bandwidth kernel per descriptor, with Gaussian coefficients 1.7 for unit-normalized inputs and 1 for standardized inverse-hyperbolic-sine inputs. Training rows receive analytic deleted predictions. Validation and test rows use the full training fit. Both pipelines use the same MSTF, vMSTF and ridge candidate grids and iteration budgets described in [REFINE.md](REFINE.md). Classification uses threshold 0.5 throughout.

Development used training and validation rows only on seeds 0 and 1. With the original validation criterion, separate descriptor fits increased MSTF validation AUC from .81426 to .81634 and from .78836 to .78861. Alternative signed-square-root and empirical-rank transforms improved only the first seed. We kept the original two kernels, moved averaging after regression and fixed the AUC selection criterion before evaluating seeds 40–44.

## Results

Each pair is mean test ACC / macro AUC. The win counts refer to strict improvements by the descriptor pipeline on each metric, out of five paired permutations. [All 30 measurements](../results/scene.csv) include the selected hyperparameters, stopping counts and times. The ridge control uses the same transformed view scores without interactions.

| Method | Paper | Reference | Descriptor | ACC / AUC wins |
|---|---|---|---|---|
| MSTF | .905 / .817 | 0.86743 / 0.80356 | 0.86683 / 0.80169 | 2 / 2 |
| vMSTF | .903 / .809 | 0.86700 / 0.80354 | 0.86703 / 0.80090 | 3 / 1 |
| ridge | — | 0.86643 / 0.80758 | 0.86483 / 0.80569 | 3 / 1 |

The validation gain did not persist on these five permutations. The descriptor pipeline lowered mean AUC by .00187 for MSTF and .00264 for vMSTF. The reference pipeline also fell below both paper AUC values in this cohort. Ridge had the highest mean AUC under both feature constructions. These results do not support replacing the reference pipeline. The new split IDs also illustrate why the earlier Scene vMSTF AUC result should be treated cautiously.

## Reproduction

Use the prepared `nus-scene.mat` file from [NUS.md](NUS.md). The default command runs both pipelines and writes the reference rows first.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v tests.test_scene
python -m experiments.scene.scene data -o rerun_scene.csv
```

The descriptor pipeline requires five kernel solves per split compared with two for the reference. Computation is shared across downstream models. The preparation time in each CSV row is the same shared cost within a pipeline and seed.
