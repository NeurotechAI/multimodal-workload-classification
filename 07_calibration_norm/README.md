# 07_calibration_norm — resting-calibration normalisation (proposal 1)

Test whether normalising each participant × session with its own **eyes-open
resting calibration**, recorded before the first task block, improves
classification of 1-Back vs 3-Back.

## Why it is clean

- Uses only the minute between `eeg_calibration_started` and the eyes-closed
  instruction. That is task-free, label-free, and recorded before any block is
  classified.
- The same transform is applied to every block of a session, whether the
  block ends up in train or test.
- It is deployable: the operator does 1 min of eyes-open rest at the start of
  every session and every following window is referenced to it.
- Nothing existing is modified. `02_process_raw_data`, `03_feature_extraction`
  and `05_models/run_step05.py` are imported or called unchanged. All outputs
  go to new folders.

## What it does

| Step | Script | Output |
|---|---|---|
| 1 | `step1_et_calibration.py` | Re-runs the Step 02 ET preprocessing keeping the calibration. The trim moves to the calibration start, and the EO pseudo-block gets the same 500 ms pupil baseline as a task block. Output: `data/calibration_norm/processed_et_calibration/` |
| 2 | `step2_calibration_features.py` | EO minute as a pseudo-block (0–58 s after calibration start; 4 s trim, 4 s/2 s windows → 26 windows). Features come from the same Step 03 functions. The EC minute is computed for EEG only, as a protocol check (`berger_ratio`). Output: `data/calibration_norm/calibration_features/` |
| 3 | `step3_normalize.py` | Normalised copies of `data/features_4s_50/all_multimodal_features.tsv` (same rows and columns). Fast features: `x − mean_EO` (`center`, primary) or `(x − mean_EO)/sd_EO` (`zscore`, sensitivity). Slow features (ECG/HRV, ET rates, entropy): `x − value_EO` in both modes. Pupil features (`pupil_*`) are left unchanged, because Step 02 already references them to each block's own 500 ms baseline. Output: `data/calibration_norm/features_4s_50_calnorm_<mode>/` |
| 4–5 | `05_models/run_step05.py` (unchanged) | `07_calibration_norm/step05_<mode>/` (splits, results, figures, fold-selection cache) |
| 6 | `step4_compare.py` | `07_calibration_norm/comparison_<mode>.csv`. Old vs new on the same blocks, with a Wilcoxon test over subjects |

**Pre-specified before any result:** `center` is the primary analysis and
`zscore` is a sensitivity analysis. Keep it that way regardless of which turns
out better.

## Run

From the repository root, in PowerShell:

```powershell
# quick check (svm, xgb, knn, nb; ~1-2 h)
powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_calnorm.ps1 -Quick

# full like-for-like run (8 models, ~9 h as stage 7)
powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_calnorm.ps1 -From 4
```

Stages 1–3 take minutes. Before stage 4, check
`data/calibration_norm/calibration_features/calibration_qc.tsv`. Every session
should have `berger_ratio` > 1.2 and ≥ 10 valid EO windows; the step 2 log
lists any that fail.

## Known details

- `sub-14/ses-ecologico` lost its `eeg_calibration_started` marker. Its start
  is reconstructed as `eeg_calibration_end − 120.5 s` (the ecological
  calibration lasts 120.48–120.51 s in all other sessions). It is flagged as
  `start_reconstructed` in the QC file.
- Data gaps (`acq_gap`) inside the calibration are treated exactly as inside
  task blocks, i.e. as the existing Step 02/03 code handles them.
- EEG ocular ICA in Step 02 is fitted from `EXPERIMENT_START` onwards and
  applied to the whole recording, calibration included. This is unsupervised
  and label-free, and unchanged here. A strict online system would fit it on
  the calibration instead.
- Never point `--output` of `run_step05.py` at `05_models`. The fold-selection
  cache key does not include feature values, so a shared folder would reuse
  the original selection.
