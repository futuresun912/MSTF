# Six-view experiments

The descriptors and label counts match Supplement §8. The experiments use **additional training-only supervised projections**. These results describe the projected pipelines. They should not be read as an exact reproduction of the original inputs, a comparison on matched representations, or evidence that the factorization alone beats the original methods.

## Reproduce

Download the unmasked `mirflickr_six_view.mat` and `corel5k_six_view.mat` from the [MVMLC-DATA folder](https://drive.google.com/drive/folders/1ey17GpSJEYpYchY6Du_AOj5Yzi2Ml7JU) linked by [V2L](https://github.com/justsmart/V2L). Retain the filenames. The cache builder verifies both SHA-256 checksums, reads the compressed MATLAB cell arrays in blocks, and validates feature dimensions, labels and row norms. It is specific to those exact files.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.data.pack_views data corel5k mirflickr
python -m experiments.six_views data corel5k -o corel5k_rerun.csv
python -m experiments.six_views data mirflickr -o mirflickr_rerun.csv
```

| Dataset | Images | Tasks | Test labels eligible for AUC | Per-split results |
|---|---:|---:|---:|---|
| MIRFlickr | 25,000 | 38 | 38 | [mirflickr.csv](../results/mirflickr.csv) |
| Corel5k | 4,999 | 260 | 239–246 | [corel5k.csv](../results/corel5k.csv) |

## Protocol

The six views are DenseHue, DenseSIFT, Gist, HSV, RGB and Lab, in that order. Their original widths are 100, 1,000, 512, 4,096, 4,096 and 4,096. Each row is square-root transformed and normalized to unit length, leaving zero rows unchanged.

Each of five seeds draws a shared 60/20/20 split. We center the binary task targets and divide by their training standard deviations with a floor of 0.05. For each view, compute the left singular vectors of the cross-covariance with standardized targets on training rows. Center and standardize each projected coordinate on training data, clip at ±5 and multiply by 0.1. Validation and test labels never enter this projection.

The core size grows exponentially in the number of views. MSTF keeps 16 coordinates per view and rank two in each mode. The core has 64 coefficients per task. To make full interactions tractable, vMSTF takes one coordinate per view, using the first direction of the first view, the second direction of the second view, and so on through the sixth. Bias augmentation gives 64 explicit interaction columns. These are different representations. The vMSTF run is a reduced-feature diagnostic.

We select tied regularization of 0.0001 or 0.001 by validation macro AUC, allowing 40 iterations. MSTF uses supervised initialization and L-BFGS. Both methods undo target scaling and restore training prevalence. ACC uses a 0.5 threshold over all binary decisions. AUC and balanced accuracy average over labels with both classes in the evaluation split. The reported standard deviations are sample deviations over the five splits.

| Data | Method | Table 3 ACC / AUC | ACC ± SD | AUC ± SD | Majority ACC | Matched ridge AUC |
|---|---|---|---|---|---:|---:|
| MIRFlickr | MSTF | .663 / .663 | .88619 ± .00100 | .75451 ± .00379 | .87608 | .84486 |
| MIRFlickr | vMSTF | .617 / .594 | .88255 ± .00108 | .69833 ± .00576 | .87608 | .69029 |
| Corel5k | MSTF | .829 / .677 | .98692 ± .00006 | .76853 ± .00625 | .98692 | .87037 |
| Corel5k | vMSTF | .818 / .577 | .98701 ± .00010 | .74577 ± .01385 | .98692 | .74658 |

**The high Corel5k accuracy can be reached by predicting the majority class.** Balanced accuracy averages sensitivity and specificity. The secondary operating point below uses each task's training prevalence as its threshold. It illustrates the tradeoff on rare labels. Neither threshold was selected on test data.

| Data | Method | Balanced ACC at 0.5 | Balanced ACC at training prevalence | ACC at training prevalence |
|---|---|---:|---:|---:|
| MIRFlickr | MSTF | .52863 | .68527 | .60204 |
| MIRFlickr | vMSTF | .51609 | .64187 | .61248 |
| Corel5k | MSTF | .50034 | .68737 | .54401 |
| Corel5k | vMSTF | .50170 | .67094 | .58666 |

The linear ridge control concatenates exactly the projected features used by each solver and uses a fixed 0.001 penalty under mean loss. It achieves higher AUC than MSTF on both datasets. The projection explains substantial predictive signal. These results support feasibility on six views with compressed inputs, while leaving the incremental benefit of multiplicative interactions unresolved.
