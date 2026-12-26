# 06_paper_analyses

Analyses and tooling for the journal paper. Nothing here changes the
classification pipeline (Steps 00-05); it either reads its outputs or
orchestrates a full, frozen re-run of it (from the BIDS conversion on).

## Files

| File | What it does |
| --- | --- |
| `run_paper_pipeline.ps1` | Freezes the code (commit + tag `paper-v1`), archives the previous BIDS and the pre-ICA outputs and re-runs the BIDS conversion (Step 00), Steps 02-05, the post-hoc analyses, the modality ablation and the paper tables. Resumable with `-From <stage>`. |
| `behavioral_bedford.py` | Manipulation check from the raw BIDS events: hit rate, false-alarm rate, accuracy, d' and Bedford rating per n-back level and session, with Friedman / Wilcoxon (Holm) tests and `fig_manipulation_check`. |
| `collect_results.py` | Builds the paper tables from `analysis_aggregate.py` outputs: main table (case x model, mean and 95% bootstrap CI) and the modality-ablation tables with paired Wilcoxon tests against the full model. |
| `protocol_timing.py` | Protocol timing from the raw PsychoPy markers (block durations, rests, Bedford latencies, block orders, time between sessions) -> `results/protocol/`. |
| `sync_audit.py` | Synchronisation audit of the PREVIOUS conversion (reception times) from `lsl_stream.log`: EEG samples lost per session and the resulting offset of the eye-tracking and ECG windows -> `results/sync/`. Shared LSL clock for EEG/ExG/eye tracker since 2026-10-20 (see below); the files in `results/sync/` predate that and understate the eye-tracking error by 0.1-1 s. |
| `sync_check_bids.py` | Physiological check of the alignment of a BIDS dataset, independent of how it was built: eye-tracker blinks vs the frontal EEG blink artefact, ECG R-peaks vs the cardiac field artefact in the EEG; lag per session and per 10-min segment -> `results/sync_check/`. |
| `ecg_rpeak_detector_check.py` | Compares the old two-detector R-peak rule with Pan–Tompkins alone on every analysed session -> `results/ecg/rpeak_detector_check.tsv`. Justifies the 2026-10-19 change to `ecg.py`. |
| `methods_figures.py` | Methods figures for 3.3: preprocessing pipeline diagram (parameters imported from the code), ICA validation (removed components, blink-locked frontal response before/after, group summary) and a ~20 s worked example (pupil, gaze events, Lead II R-peaks) -> `results/methods_figures/`. |

## Running the frozen pipeline (Windows, PowerShell, repository root)

```powershell
powershell -ExecutionPolicy Bypass -File 06_paper_analyses\run_paper_pipeline.ps1
# resume after an interruption, e.g. from Step 05:
powershell -ExecutionPolicy Bypass -File 06_paper_analyses\run_paper_pipeline.ps1 -From 7
```

| Stage | Content |
| --- | --- |
| 0 | `git commit` of pending code + `git tag paper-v1` |
| 1 | Move `data/raw_bids` to `data/_archive_raw_bids_reception_<date>`; move `data/processed`, `data/features_4s_50`, `data/feature_selection_4s_50_binary` and `05_models/{results,figures,splits,fold_selection_cache,models}` to `*_archive_preICA_<date>` |
| 2 | BIDS conversion on the common LSL clock (`00_transform_BIDS`: EEG, metadata patch, eye tracking, ECG); `README` and `participants.*` copied back from the archived BIDS; `run_all_validations.py` and `sync_check_bids.py` on the new and on the archived BIDS (non-blocking) |
| 3 | Step 02, all modalities; EEG now includes the ocular ICA (`eeg_ica.py`) |
| 4 | `validate_eeg_ica.py` (non-blocking) |
| 5 | Step 03, 4 s windows / 2 s stride |
| 6 | Step 04, `--binary`, block-level permutation null |
| 7 | Step 05, 5 cases x 8 models |
| 8 | `run_analyses.py --learning-curve --permutation` |
| 9 | Modality ablation: `eeg`, `et`, `ecg`, `eeg_ecg`, `et_nopupil`, `all_nopupil`, `pupil_only`; cases 3-5; SVM and XGBoost (change with `-AblationModels`, `-AblationCases`) |
| 10 | `collect_results.py`, `behavioral_bedford.py`, `ecg_rpeak_detector_check.py`, `results/RUN_INFO.txt` (commit, tags, `pip freeze`) |

Logs: `06_paper_analyses/logs/`. Outputs: `06_paper_analyses/results/`
(ignored by git, as every `results/` directory in the repository).

## Final run (2026-10-28)

The paper reports the calibration-normalised run (`07_calibration_norm/step05_center`, 9 models, top-40 in-fold).  Its post-hoc analyses, the modality ablation on the normalised features, the tables, the behavioural and R-peak checks and the methods figures are produced by `07_calibration_norm/run_paper_final.ps1` (code tag `paper-v2`).  Permutation null and learning curve use L2 logistic regression (refit with each fold's selected C, in-fold feature re-ranking on the permuted labels).
