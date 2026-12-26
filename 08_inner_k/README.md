# 08_inner_k — number of features chosen in the inner CV, plus logistic regression

Until now each outer fold kept a fixed top-40 features, ranked by block-level
ANOVA on its training blocks. Here k is tuned by the inner CV
(`StratifiedGroupKFold` by block, as before), together with the classifier
hyperparameters. L2 logistic regression is added as an extra model.

- **Selection inside the pipeline.**
  `select(k) → impute → NaN guard → scale → classifier`. `BlockAnovaSelector`
  uses the same criterion as `05_models/fold_selection.py`, i.e. ANOVA F on
  block means, computed with `_anova_f_blocks` unchanged.
- **Pre-specified k grid: {10, 20, 40}.** 40 is the current value, so the inner
  CV can always fall back to it.
- **LR grid:** C ∈ {0.001, 0.01, 0.1, 1, 10}, `class_weight='balanced'`.
- **Nothing existing is modified.** `train_evaluate.run_case`, `splits` and
  `data_loader` are called unchanged. The selector and grids are injected at
  runtime in this process only.
- **Data:** the calibration-normalised `center` matrix (proposal 1). The
  comparison therefore isolates the effect of k against
  `07_calibration_norm/step05_center` (k = 40).

## Run

```powershell
powershell -ExecutionPolicy Bypass -File 08_inner_k\run_inner_k.ps1
```

Outputs:
- `08_inner_k/step05_center_innerk/results/`: same files as Step 05, plus
  `k_choice.csv`, which records how often each k was chosen.
- `08_inner_k/comparison_innerk.csv`: original vs k=40 vs inner k, on the same
  blocks, with a Wilcoxon test over subjects.

DL models are not included, because this selector is for the sklearn models.
