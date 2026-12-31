# Emotions validation and refitting

Across ten new splits, refitting on the combined training and validation sets
increased mean ACC and AUC for both models. **The larger final fit uses 118
additional labeled examples.** Even the 356-row fits exceeded both Table 3
means with this repository's mapped features. The feature maps and split seeds
differ from the paper, so these figures describe a separate protocol.

| Model | Table 3 ACC / AUC | 356 training rows | 474 training + validation rows |
| --- | --- | --- | --- |
| MSTF | .785 / .820 | .813165 / .853261 | .819608 / .859604 |
| vMSTF | .799 / .842 | .811625 / .853899 | .816947 / .856475 |

Refitting improved ACC on 8 of 10 splits for each model. AUC improved on
8 splits for MSTF and 6 for vMSTF. The splits reuse examples, so the counts
and sample standard deviations are descriptive.

## Do the cross-view terms help?

We tested two controls on exactly the same splits. **Deleted** removes the
interaction contribution from the selected model after fitting by computing
`F(a, 0) + F(0, b) - F(0, 0)` on mapped inputs. **Additive** uses
[RestrictedViews](../mstf/restricted.py) to fit only an intercept and both
sets of main effects, selecting its own hyperparameters on the same grid.

| Model | Fit rows | Deleted ACC / AUC | Additive ACC / AUC |
| --- | ---: | --- | --- |
| MSTF | 356 | .812605 / .853187 | .811204 / .854025 |
| MSTF | 474 | .820168 / .859618 | .816807 / .861414 |
| vMSTF | 356 | .812045 / .854289 | .811485 / .853637 |
| vMSTF | 474 | .816527 / .856463 | .816947 / .856248 |

The evidence for interactions is mixed. For example, full MSTF at 474 rows
has higher ACC and lower AUC than its independently tuned additive control.
Deleting interactions changes mean ACC by less than .0006 in every setting.
These data do not establish a consistent benefit from cross-view products.

## Protocol and replication

The [study](../experiments/emotions.py) uses the [existing evaluator](../experiments/evaluate.py)
with fixed seeds 14000–14009, separate from the [earlier runs](guide.md).
Each permutation gives 356 training, 118 validation and 119 test rows.
Both views use training-set standardization, clipping to ±3 and Gaussian
kernel PCA, mapping the 64 timbre and 8 rhythm features to 64 and 16
components respectively. Each mapped view is scaled to a training
standard deviation of .05.

Validation maximizes the mean of binary accuracy and macro ROC AUC.
The common penalty grid is .0001, .0003 and .001. MSTF also searches
rank fractions .15 and .25. After freezing all choices, the refit recomputes
preprocessing, label offsets and model weights on 474 rows. Only the final
scoring step reads test labels. ACC averages all six binary decisions per
row at threshold .5. AUC averages all six task AUCs on every split.

Print means and sample standard deviations from the [120 archived measurements](../results/emotions_refit.csv)
or run the [checks](../tests/test_emotions.py) without downloading data.

```sh
python -m experiments.emotions
python -m unittest tests.test_emotions
```

For a fresh run put [emotions.mat](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/emotions.mat)
in `data/` and use a new output path. The measured file has SHA-256
`54f72a7926be5953ac2bc51c5e77912069f677a6e7f0b37e3afd9d7ffd119ab1`.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m experiments.emotions data -o rerun_emotions.csv
```
