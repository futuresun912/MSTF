# NUS-Object and NUS-Scene

## Reproduction

See also the [full Scene audit](SCENE_PCA.md) for the population,
descriptor widths and label-level errors. For NUS inputs the current
evaluator uses feature-space PCA on tall training matrices. Append
`--gram-pca` to the evaluation command to replay the original
sample-space calculation behind the archived numbers.

Use the original Train descriptors and label files linked from [prepare.py](../experiments/data/prepare.py). The experiment pools use the official Train files only. They are re-split into training, validation and testing partitions for the protocol in the paper. They do not measure official NUS-WIDE Test performance.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m experiments.data.prepare nus-object /path/to/NUS-WIDE-OBJECT --output data
python -m experiments.data.prepare nus-scene /path/to/NUS-WIDE-SCENE --output data
python -m experiments.evaluate data nus-object nus-scene -o rerun_nus.csv
python -m experiments.kernel_views data nus-object nus-scene yeast -o rerun_kernel.csv
```

The last command also needs the Yeast file described in [README](guide.md).

## Population and splits

The paper does not supply exact task membership or split IDs. We use the task lists from [SPLIT](https://github.com/futuresun912/SPLIT/tree/master/utils), retaining official Train images positive for at least one selected label. This is a pre-defined population filter, so these results apply only to images with a retained label.

| Dataset | Tasks | Table 2 rows | Reconstructed rows |
|---|---:|---:|---:|
| NUS-Object | 7 | 10,370 | 10,370 |
| NUS-Scene | 15 | 16,406 | 16,404 |

The number of NUS-Scene rows differs by two. We did not pad or duplicate observations. We follow Supplement §8 for the view dimensions. Color histograms, color correlation and edge direction histograms form one view (64 + 144 + 73). Wavelet texture and color moments form the other (128 + 225).

Each split samples 2,000 images without replacement and uses a common 1,200/400/400 split across tasks. The base pipeline uses training PCA to 39 coordinates per view. The mapped pipeline applies signed square root and row L2 normalization before the same PCA. Model fitting, validation-only selection and binary metrics follow [evaluate.py](../experiments/evaluate.py). The means below use seeds 0–4. The fixed threshold is 0.5. [All 40 per-split observations](../results/nus.csv) include each selected model's fit and search times.

| Dataset | Method | Paper ACC / AUC | Base ACC / AUC | Mapped ACC / AUC |
|---|---|---|---|---|
| Object | MSTF | .892 / .891 | .89157 / .88208 | .89093 / .87805 |
| Object | vMSTF | .885 / .884 | .88679 / .88196 | .89364 / .88734 |
| Scene | MSTF | .905 / .817 | .86203 / .78415 | .86097 / .78938 |
| Scene | vMSTF | .903 / .809 | .86147 / .78907 | .86203 / .79440 |

Mapped vMSTF exceeds both Object targets. Base MSTF Object accuracy rounds to the paper value and is lower by 0.00043 before rounding. Both methods fall short on Scene. In particular, the exact label subset matters for binary accuracy.

## Additional kernel experiment

[kernel_views.py](../experiments/kernel_views.py) uses a separate set of five permutations, seeds 10–14. It estimates each descriptor block's mean, standard deviation and median squared distance on training rows. It uses an inverse hyperbolic sine transform followed by Gaussian kernels at two bandwidths and combines the kernels within each view. Training kernel PCA produces 39 + 39 coordinates for NUS or 80 + 24 for Yeast. Validation selects among three pairs of scale and penalty. MSTF uses α = 0.30 with a 300-step cap and vMSTF uses a 100-step cap. All [30 measurements](../results/kernel.csv) are included. The different seeds preclude paired comparisons against the preceding table.

| Dataset | Method | ACC ± SD | AUC ± SD |
|---|---|---:|---:|
| Object | MSTF | .89564 ± .00305 | .88994 ± .01080 |
| Object | vMSTF | .89536 ± .00696 | .90253 ± .01041 |
| Scene | MSTF | .86120 ± .00089 | .76938 ± .02723 |
| Scene | vMSTF | .86373 ± .00377 | .78603 ± .01302 |
| Yeast | MSTF | .78841 ± .01053 | .68230 ± .02546 |
| Yeast | vMSTF | .79944 ± .00783 | .70993 ± .01422 |

This extension clears both Object accuracy targets and the Object vMSTF AUC target. The vMSTF Yeast result clears AUC but misses accuracy. Taking the best accuracy and AUC from different experiments would overstate performance. Scene remains unresolved.
