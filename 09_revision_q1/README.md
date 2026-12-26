# 09_revision_q1 — control analyses and manuscript figures

Code frozen for the main results: tag `paper-v2` (run `07_calibration_norm/step05_center`).
Nothing in Steps 00–08 is modified by this folder.

## Frozen analysis plan (decided 2026-12-11, before any new result)

| Item | Decision |
| --- | --- |
| Task | Binary 1-Back vs 3-Back; 2-Back used only as external validation |
| Normalisation | Resting-calibration `center` (1 min eyes open before the task). No other use of the test subject's data: no session z-score, no per-subject threshold |
| Fusion (main) | Early fusion, in-fold block-level ANOVA top-40 (the `paper-v2` run) |
| Fusion (comparison) | Late fusion: mean of the per-modality probabilities, equal weights, threshold 0.5; LR and SVM, cases 3–5, from the existing modality ablation |
| Primary model | L2 logistic regression |
| Comparison models | SVM (RBF), RF, XGBoost, KNN, Naive Bayes, BiGRU, Attention. EEGNet dropped |
| Cases | 1–5; cases 1–2 are the within-subject reference |
| Primary metric | Subject-level AUC (pooled held-out blocks per subject), 95 % bootstrap CI over subjects |
| Secondary metrics | Balanced accuracy, F1-macro, Cohen's kappa |
| Inference | Permutation null for LR (1000, cases 3–5, already run); Wilcoxon over subjects with Holm across models |
| Controls | Position-only model; time-matched pairs; detrended features; 2-Back + Bedford |

**Detrended features** were run but are not reported in the paper. LR AUC was
0.742 / 0.706 / 0.763 in cases 3 / 4 / 5, against 0.787 / 0.782 / 0.815 in the
main run. The fixed load sequence is U-shaped in block position, so a quadratic
trend also absorbs load signal and the drop cannot be attributed to time-on-task.

## Files

| File | What it does |
| --- | --- |
| `run_controls.ps1` | Runs stages 1–6 below; logs in `logs/`, outputs in `results/` |
| `controls.py` | `position`, `pairs`, `twoback`, `detrend` (see its docstring) |
| `late_fusion.py` | Averages the per-modality block predictions fold by fold; writes Step 05-format results |
| `compare_fusion.py` | Early vs late fusion on the same blocks, per subject, Wilcoxon + Holm |
| `figures/` | Figures of the manuscript: cases, behavior, main results, ablation, preprocessing pipelines |
| `run_k_sensitivity.ps1` | Top-k sensitivity, LR, cases 3–5: multimodal and EEG k = 10/20/40/80/160, ET k = 5/10/20, ECG k = 5/10/14 (added 2026-12-11; k = 40 stays primary, reported as robustness only) |
| `run_step05_k.py` | Runs `05_models/run_step05.py` with `TOP_N_FEATURES` patched in memory (no edit to 05_models) |
| `k_sensitivity_summary.py` | Per-subject AUC / balanced accuracy with bootstrap CI per (modality, k, case); table + figures |

```powershell
powershell -ExecutionPolicy Bypass -File 09_revision_q1\run_controls.ps1          # all (~1 h, stage 6 is most of it)
powershell -ExecutionPolicy Bypass -File 09_revision_q1\run_controls.ps1 -To 5    # only the fast ones (minutes)
```
