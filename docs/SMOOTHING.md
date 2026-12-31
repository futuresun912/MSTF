# Lower-cost supervised features on Yeast

[Experiment](../experiments/smoothing.py) · [Paired results](../results/smoothing.csv) · [Checks](../tests/test_smoothing.py)

The default [supervised comparison](REFINE.md) fits kernel ridge regression
separately to each view. The optional cosine smoother reduces preparation
time and uses a bounded block of query weights. On these splits kernel
ridge retained higher mean AUC for all three models.

## What changes

Split the 103 columns into views of 79 and 24 features. Divide each row by
its Euclidean norm, floored at 1e-8. A query receives the weighted average
of the training label vectors, with weights proportional to
$\exp(10 u_i^\top u_j)$ for normalized rows $u_i,u_j$. For training
queries the weight of the row itself is exactly zero before normalization.
The raw average excludes the row's own label. Subsequent column centering
and scaling use all training averages, including that row. Neither
operation uses validation or test labels.

This removes the dense training kernel factorization. For $n$ training
rows, $m$ total rows, $d$ columns and $t$ tasks in one view, smoothing
takes $O(mn(d+t))$ work. The largest weight block is $256\times n$,
about 2.83 MiB in float64 for this study. No full query-by-training
matrix is needed.

We explored distance and cosine weighting on development splits
16000–16002. The reproducible cosine screen uses a linear ridge head
and compares inverse temperatures 6, 10, 14, 20, 32 and 48. The best
mean of validation ACC and AUC was .774225 at 10. We froze this choice
before the paired runs. All splits reuse the same dataset and can overlap.

## Paired results

Seeds 16100–16109 each give 1,450 training, 484 validation and 483 test
rows. Both maps use the [same grids and selection code](../experiments/refine.py).
Each model maximizes mean validation ACC and AUC separately. We evaluate
the selected fit without refitting. ACC averages binary decisions at .5,
and AUC averages all 14 task ROC AUCs. Values are means across splits.
Deletion removes the selected model's interaction terms without refitting.

| Features | Model | ACC / AUC | After deletion | Wins over deletion, ACC / AUC |
|---|---|---:|---:|---:|
| Kernel ridge | MSTF | .818944 / .739806 | .819033 / .739274 | 3 / 10 |
| Kernel ridge | vMSTF | .819373 / .739373 | .819550 / .740034 | 2 / 3 |
| Kernel ridge | Linear ridge | .819077 / .740440 | — | — |
| Cosine | MSTF | .819166 / .736120 | .818900 / .735394 | 7 / 10 |
| Cosine | vMSTF | .818752 / .736302 | .818988 / .735233 | 2 / 4 |
| Cosine | Linear ridge | .818441 / .737066 | — | — |

Both tensor models exceed the Table 3 means (.807 / .708 and .805 / .707)
under these **supervised extensions**. The [unsupervised comparison](YEAST.md)
uses different inputs. In both supervised runs, removing MSTF interactions
reduced AUC on every split. The gains were small, and separately tuned
linear ridge had the highest mean AUC under both maps. The data do not
establish a consistent vMSTF interaction benefit or an advantage over
linear ridge on AUC.

## Cost per split

| Step | Kernel ridge CPU s | Cosine CPU s | Paired speedup |
|---|---:|---:|---:|
| Feature construction | .7311 | .0708 | 10.60× |
| Complete run, all three models | 1.0849 | .4312 | 2.62× |

We alternate method order by seed. Times are medians across ten splits.
Speedups are medians of within-split ratios. Both steps were faster on
all ten splits. The total includes splitting, feature construction,
validation searches, prediction, deletion and scoring. It excludes file
I/O and development screening. Each split's CPU times repeat across its
three CSV rows. Count them once. Fields ending in `_seconds` are separate
wall-clock diagnostics. We used one BLAS thread with Python 3.12.16,
NumPy 2.3.5 and SciPy 1.17.0. Timings will vary with machine load.

## Reproduce

The first command reviews the saved results. For fresh runs, download
[yeast.mat](YEAST.md#reproduce) to `data/` and use a new output path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.smoothing
python -m experiments.smoothing data/yeast.mat --screen
python -m experiments.smoothing data/yeast.mat -o repeat_smoothing.csv
```
