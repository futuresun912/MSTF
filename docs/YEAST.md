# Comparing Yeast feature maps on the same splits

[Evaluation](../experiments/yeast.py) · [Unsupervised results](../results/yeast.csv) ·
[Supervised results](../results/yeast_loo.csv) · [Checks](../tests/test_yeast.py)

We reused the same 2,417 examples and 14 binary tasks for ten
permutations (seeds 15000–15009). Each split uses 1,450 training,
484 validation and 483 test rows. ACC is binary accuracy over all tasks
at threshold 0.5. AUC is macro ROC AUC. All 14 tasks were eligible on
every test split. Overlapping splits describe sensitivity to the split.

## Unsupervised preprocessing

Both input maps use kernel PCA, retaining 64 components for the first
79 features and 16 for the remaining 24. Standard uses the [previous
mapping](guide.md) with standardization, clipping and a Gaussian kernel.
Local averages two Gaussian kernels per view, computed from raw and
unit-length rows, with exponent −6 times the squared distance divided
by the median training squared distance for each kernel. Centering,
eigenvectors and scale (.05 training standard deviation per view) use
only the fitting rows.

Each method and mapping has a separate validation search with the
[existing grid](../experiments/evaluate.py). We keep the first maximum
of the mean of validation ACC and AUC, retaining only the current best
fit between candidates. For the second column of fitted results, freeze
the chosen settings and rebuild the full pipeline with 484 additional
labels. Each mapping is reported independently. Test scores never
select between mappings.

| Mapping | Method | ACC / AUC at 1,450 | ACC / AUC at 1,934 | Paper ACC / AUC |
|---|---|---:|---:|---:|
| Standard | MSTF | .800444 / .687889 | .800902 / .694891 | .807 / .708 |
| Standard | vMSTF | .801804 / .696915 | .804333 / .705993 | .805 / .707 |
| Local | MSTF | .802248 / .694927 | .803446 / .696015 | .807 / .708 |
| Local | vMSTF | .803150 / .700685 | .804230 / .707179 | .805 / .707 |

Local improved all four mean metrics at 1,450 rows. Both methods still
fell below both reference values. With refitting, local vMSTF was
within .001 of each reference, with slightly lower ACC. Different
preprocessing, splits and training sizes limit comparisons with Table 3.

## Supervised comparison

For a separate follow-up, we reran the [existing supervised extension](REFINE.md)
with its own fixed grid on exactly the same splits. It uses 1,450 training
labels per task, with no refit. Each view predicts all tasks by kernel
ridge regression, using leave-one-out predictions for training examples
and the complete training set for evaluation examples. The comparison
also changes input dimension, target normalization and regularization.
It cannot isolate the effect of the kernel alone.

| Model | ACC / AUC | After deleting interactions | Wins over deletion (ACC / AUC) |
|---|---:|---:|---:|
| MSTF | .813310 / .735788 | .813221 / .735253 | 5 / 10 |
| vMSTF | .813384 / .735777 | .813177 / .735130 | 3 / 3 |
| Linear ridge | .812304 / .736083 | — | — |

Both tensor models exceeded both reference means under this extension.
MSTF had higher AUC than its own interaction-deleted version on all ten
splits, with a mean gain of .000535. An independently tuned linear model
on the same inputs had slightly higher mean AUC than both tensor models.
These results provide limited evidence of a contribution from interactions
and do not establish superiority over linear prediction.

## Reproduce

Download [yeast.mat](https://github.com/futuresun912/MLC_toolbox/blob/7738124a19c1dc82deb751ebbdf3912d6fbccf94/dataset/matfile/yeast.mat)
into `data/`. SHA-256 is `63dbee5a121de2dfc6f69aa47cf9a21f54fa466883da2e7280506aedc8c0a312`.
The first command below summarizes the archived PCA results. Use the
remaining commands for new data runs.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.yeast
python -m experiments.yeast data/yeast.mat -o repeat_yeast.csv
python -m experiments.refine data --datasets yeast --cohorts comparison --cached -o repeat_loo.csv
```
