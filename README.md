# Multimodal classification of cognitive workload (EEG, eye tracking, ECG)

Code of the paper *Multimodal Classification of Cognitive Workload Using EEG,
Eye-Tracking, and ECG Signals*: from the LSL recordings to every number and
figure of the manuscript.

## Study

- **Participants:** 25 recorded, 22 analyzed (`sub-02`, `sub-16` and `sub-21`
  excluded for incomplete recordings).
- **Task:** visual N-back with three levels (1-, 2- and 3-back), 60-s blocks.
  The classifiers separate 1-back from 3-back; the 2-back blocks are used only
  as external validation.
- **Sessions (same day, neutral first):**
  - *Neutral:* 9 N-back blocks.
  - *Ecological:* 15 N-back blocks, 9 of them preceded by an OpenMATB episode.
    OpenMATB and the N-back are interleaved, not simultaneous.
- **Signals:** EEG (22 channels, 256 Hz, Bitbrain Versatile EEG), ECG (2 leads,
  256 Hz, Bitbrain Versatile Bio) and eye tracking (Tobii Pro Glasses 3, 50 Hz),
  synchronized through LSL and stored in BIDS v1.9.0.

## Method in brief

- 4-s windows with a 2-s step; the first 4 s of each block are discarded.
- 1063 features: 1029 EEG, 20 eye tracking, 14 ECG.
- Features are centered on 1 min of eyes-open rest recorded before the task.
- The 40 best features are selected inside each training fold (block-level ANOVA).
- Primary model: L2-regularized logistic regression. Comparison: SVM, random
  forest, XGBoost, KNN, naive Bayes, BiGRU and a Transformer encoder.
- One prediction per block; metrics per participant (AUC, balanced accuracy,
  macro-F1) with 95 % bootstrap confidence intervals.

| Case | Generalization | Training data | Test data |
|---|---|---|---|
| 1 | Within subject, within session | Same participant and session (3-fold CV) | Held-out blocks |
| 2 | Within subject, across sessions | Same participant, one session | Other session |
| 3 | Across subjects, within session | 21 participants, one session (LOSO) | Left-out participant, same session |
| 4 | Across subjects, across sessions | 21 participants, one session (LOSO) | Left-out participant, other session |
| 5 | Across subjects, both sessions | 21 participants, both sessions (LOSO) | Left-out participant, both sessions |

## Repository structure

| Folder | Content |
|---|---|
| `00_transform_BIDS/` | LSL recordings to BIDS on the common LSL clock, and validators |
| `01_audit_data_quality/` | Eye-tracking quality control |
| `02_process_raw_data/` | Preprocessing of EEG (ocular ICA), eye tracking and ECG |
| `03_feature_extraction/` | Windows and features |
| `04_feature_selection/` | Exploratory feature ranking (the classifiers select in-fold, in Step 05) |
| `05_models/` | Splits, in-fold selection, training, statistics |
| `06_paper_analyses/` | Behavior, signal quality, synchronization, paper tables and figures |
| `07_calibration_norm/` | Normalization to the resting calibration; **main results of the paper** |
| `08_inner_k/` | Number of features tuned by inner cross-validation (not adopted) |
| `09_revision_q1/` | Block-order controls, 2-back validation, late fusion, sensitivity to *k*, manuscript figures |
| `qa_tools/` | Viewer to inspect the preprocessing |

Folders 06 to 09 have their own README. Comments that cite `AUDIT.md` refer to
an internal code audit that is not included.

## Setup

Python 3.11, with the pinned versions of `requirements.txt`:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

The deep-learning models and ICLabel also need PyTorch (2.12.1 was used).
The `.ps1` scripts expect the environment in `venv\` and run on Windows
PowerShell; every Python script can also be run on its own.

## Data

The data are not in this repository. They are available from the corresponding
author on reasonable request; a public release is planned with a separate data
descriptor. The scripts expect the BIDS dataset in `data/raw_bids/`.

## Reproducing the paper

From the BIDS dataset:

```powershell
# 1. Preprocessing and features
cd 02_process_raw_data
python run_step02.py --bids-root ..\data\raw_bids --output-root ..\data\processed
cd ..\03_feature_extraction
python run_step03.py --processed-root ..\data\processed --output-root ..\data\features_4s_50
cd ..

# 2. Resting-calibration normalization and classification
powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_calnorm.ps1 -To 4

# 3. Statistics, permutation test, ablation, tables and figures
powershell -ExecutionPolicy Bypass -File 07_calibration_norm\run_paper_final.ps1 -From 2

# 4. Controls, late fusion and sensitivity to k
powershell -ExecutionPolicy Bypass -File 09_revision_q1\run_controls.ps1
powershell -ExecutionPolicy Bypass -File 09_revision_q1\run_k_sensitivity.ps1
```

`-From 2` skips the stage of `run_paper_final.ps1` that commits and tags the
code. The full run takes many hours.

## Citation

*To be added upon publication.*

## License

MIT, see `LICENSE`.
