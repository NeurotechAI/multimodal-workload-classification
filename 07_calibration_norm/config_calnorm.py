"""
config_calnorm.py — Parameters for the resting-calibration normalisation test.
===============================================================================
Proposal 1 (2026-10-21): normalise every feature per participant and session
using ONLY the eyes-open minute of the resting calibration recorded before the
first task block (markers eeg_calibration_started / eeg_calibration_end).

Nothing in this folder modifies existing code or results.  Every input below is
read-only; every output goes under OUT_ROOT or STEP05_ROOT.

Pre-specified BEFORE seeing any result (do not change after looking at test
scores, or the comparison stops being a test):
    PRIMARY_MODE = "center"    -> x - mean_EO              (reported result)
    "zscore"                   -> (x - mean_EO) / sd_EO    (sensitivity analysis)
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent          # repository root

# Read-only inputs (existing pipeline outputs, never written)
BIDS_ROOT      = ROOT / "data" / "raw_bids"
PROCESSED_ROOT = ROOT / "data" / "processed"
FEATURES_TSV   = ROOT / "data" / "features_4s_50" / "all_multimodal_features.tsv"
OLD_RESULTS    = ROOT / "05_models" / "results"

# New outputs (all new folders)
OUT_ROOT     = ROOT / "data" / "calibration_norm"
ET_CAL_ROOT  = OUT_ROOT / "processed_et_calibration"   # ET re-run keeping the calibration
CAL_FEAT_DIR = OUT_ROOT / "calibration_features"       # features of the calibration minute
STEP05_ROOT  = ROOT / "07_calibration_norm"            # step05_<mode>/ results live here


def norm_features_dir(mode):
    return OUT_ROOT / f"features_4s_50_calnorm_{mode}"


def step05_dir(mode):
    return STEP05_ROOT / f"step05_{mode}"


# ── Calibration timing ───────────────────────────────────────────────────
CAL_START_MARKER = "eeg_calibration_started"   # matched case-insensitively
CAL_END_MARKER   = "eeg_calibration_end"

# Protocol: 1 min eyes open, then 1 min eyes closed.  Verified on the EEG
# (occipito-parietal relative alpha ~0.05 in 0-60 s, ~0.3 in 60-120 s), and
# re-checked for every session by step2 (calibration_qc.tsv, berger_ratio).
#
# The EO segment is treated as a pseudo-block of the same shape as a task
# block: onset = calibration start, baseline = its first 500 ms (pupil),
# first BLOCK_TRIM_START_S (4 s) discarded, then 4 s / 2 s windows.  Ending
# at 58 s keeps 2 s clear of the eyes-closed instruction.
EO_PSEUDOBLOCK_S = (0.0, 58.0)     # seconds after calibration start -> 26 windows
EC_PSEUDOBLOCK_S = (62.0, 120.0)   # QC only (Berger effect); never used to normalise

# If the start marker is missing but the end marker exists (sub-14/ecologico),
# the start is reconstructed as end - median calibration duration of that
# session type (120.5 s ecological, 122.5 s neutral; spread < 0.05 s).
ALLOW_START_RECONSTRUCTION = True

# ET is re-processed from this many seconds before the calibration start, so
# the resampling and filters settle before the EO pseudo-block begins.
ET_TRIM_MARGIN_S = 1.0

# ── Normalisation ────────────────────────────────────────────────────────
MODES = ("center", "zscore")
PRIMARY_MODE = "center"

# A fast (per-window) feature needs at least this many valid EO windows (of
# 26) for its calibration mean/sd to be used; otherwise it is set to NaN for
# that session (and imputed downstream by the training-fold median).
MIN_VALID_WINDOWS = 10

# zscore mode: sd_EO is floored at this fraction of the median sd_EO of that
# feature across sessions, so a near-constant resting value cannot blow up a
# feature.  Uses only calibration data (label-free).
SD_FLOOR_FRAC = 0.10

# Features left UNCHANGED: pupil features are already referenced to each
# block's own baseline in Step 02 (mean of its first 500 ms), which removes
# the per-person / per-luminance offset.  Re-referencing them to a resting
# value would stack a second, noisier baseline on top of the first.
# Pre-specified; set to () to normalise them too.
EXCLUDE_FROM_NORM_PREFIXES = ("pupil_",)

# Slow features (one value per block: ECG/HRV, ET rates, gaze entropy) have a
# single calibration value, so they are always centred, in both modes.

# Meta columns: copied unchanged (same set as 05_models/config_models.py).
META_COLS = {"sub", "ses", "window_id", "window_start", "window_end",
             "block_idx", "block_level", "window_type", "sub_block_idx",
             "span_start", "span_end", "duration", "EEG_spectral_qc_ok"}
