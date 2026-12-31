# MSTF experiments

[Home](../README.md) · [Implementation guide](guide.md) · [Earlier results](EXPERIMENTS.md) · [CSV files](../results/)

Run the commands in these notes from the repository root using `python -m`.
Download data only for the studies you want to reproduce. Keep raw files in
`data/` and send new outputs to a separate directory such as `rerun/`.
The package installed by `pip install .` contains only the solver code.
The studies and tests use the source checkout.

## NUS-Scene and NUS-Object

- [Packed inference for NUS-Scene color models](SCENE_PACKED.md)
- [Task-specific color mixtures on NUS-Scene](SCENE_STACK.md)
- [NUS-Object and NUS-Scene](NUS.md)
- [NUS-Scene stress test on fresh permutations](SCENE.md)
- [NUS-Scene accuracy and error analysis](SCENE_CALIBRATION.md)
- [NUS-Scene with separate color regressions and cross-fitted views](SCENE_COLOR.md)
- [NUS-Scene with descriptor contrasts and task-specific calibration](SCENE_CONTRAST.md)
- [NUS-Scene descriptor fusion](SCENE_FUSION.md)
- [NUS-Scene with texture contrasts and color profiles](SCENE_GEOMETRY.md)
- [Sharing Scene preprocessing across task groups](SCENE_PARTITION.md)
- [NUS-Scene population, PCA and accuracy](SCENE_PCA.md)
- [NUS-Scene with fitted view weights](SCENE_POOL.md)
- [NUS-Scene after validation](SCENE_REFIT.md)
- [NUS-Scene with spatial pooling and per-task offsets](SCENE_RESIDUAL.md)
- [Task-wise kernel ridge regularization for NUS-Scene](SCENE_RIDGE_PATH.md)
- [Faster NUS-Scene feature preparation](SCENE_SPEED.md)

## Tensor solvers

- [Faster screening and lower memory for vMSTF](SCREENED_SPEED.md)
- [Working sets for two-view vMSTF](YEAST_WIDE.md#working-set-solver)
- [Streaming selected products at prediction time](RESTRICTED_PREDICT.md)
- [Faster two-view MSTF training](FIT_SPEED.md)
- [Faster vMSTF training](OPTIMIZATION.md)
- [Scoring shared query rows](PERFORMANCE.md)
- [Batched alternating updates and exact scale optimization](BALANCE.md)
- [Sparse vMSTF prediction](COMPACT.md)
- [Sample-space ALS for many latent products](DUAL_CORE.md)
- [Faster ALS for tasks with shared inputs](FACTOR_GRAM.md)
- [Refitting vMSTF with selected interactions](INTERACTIONS.md)
- [Which cross-view products help?](MASKED.md)
- [Solving each MSTF core inside L-BFGS](PROFILED.md)
- [Faster initialization for two-view vMSTF](SPARSE_START.md)

## Recovery and rank

- [Full width grid and two-to-six view timings](FIGURE3.md)
- [Choosing a small common width in high-signal synthetic regression](RANK_PATH.md)

## Additional datasets

- [New-row kernel prediction and interaction controls on Yeast and Emotions](KERNEL_STUDY.md)
- [Wider unsupervised Yeast features and matched controls](YEAST_WIDE.md)
- [Yeast residual fits and interaction controls](YEAST_RESIDUAL.md)
- [Reusing storage in leave-one-out kernel regression](KERNEL_SPEED.md)
- [Blockwise supervised features on Yeast](SMOOTHING.md)
- [Yeast with unsupervised feature maps](YEAST.md)
- [Emotions selection and refitting](EMOTIONS.md)
- [Two-view refinement with leave-one-out kernel predictions](REFINE.md)
- [Six-view task-specific scores](SIX_REFINE.md)
- [Six-view experiments](SIX_VIEWS.md)
