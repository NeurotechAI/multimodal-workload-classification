"""
config.py — Shared configuration for the multimodal preprocessing pipeline.
===========================================================================
All modality-independent constants live here: participant lists, session
definitions, marker names, and global exclusions.  Modality-specific
processing parameters (e.g. blink thresholds, filter windows) stay in
their respective modules to keep coupling low.
"""

# ── Experiment structure ─────────────────────────────────────────────────

TASK = "task-nback"

PARTICIPANTS = [f"sub-{i:02d}" for i in range(1, 26)]
SESSIONS = ["ses-neutral", "ses-ecologico"]

# ── Exclusions ───────────────────────────────────────────────────────────
# Global: excluded from ALL modalities (hardware failures, unrecoverable
# data quality issues confirmed during QC).
EXCLUDE_ALL = {
    "sub-02",   # Poor interocular correlation (eco) + severe timing anomaly (neutral)
    "sub-16",   # Hardware failure — no eye-tracking data in either session
    "sub-21",   # Severe unilateral pupil data loss
}

# Additional per-modality exclusions (on top of EXCLUDE_ALL).
# Fill these in as modality-specific QC identifies further problems.
EXCLUDE_EEG = set()
EXCLUDE_ET  = set()
EXCLUDE_ECG = set()

# ── Marker definitions ───────────────────────────────────────────────────
# Canonical trim point: everything before this marker is calibration /
# setup and gets discarded from the physiological streams.
TRIM_MARKER = "EXPERIMENT_START"

# N-back task blocks (present in both sessions)
NBACK_BLOCK_PAIRS = {
    "1-Back": {"start": "1_BACK_START", "end": "1_BACK_END"},
    "2-Back": {"start": "2_BACK_START", "end": "2_BACK_END"},
    "3-Back": {"start": "3_BACK_START", "end": "3_BACK_END"},
}

# Resting-state blocks
REST_BLOCK_PAIRS = {
    "Rest-1": {"start": "REST_1_START", "end": "REST_1_END"},
    "Rest-2": {"start": "REST_2_START", "end": "REST_2_END"},
    "Rest-3": {"start": "REST_3_START", "end": "REST_3_END"},
}

# Calibration (EEG-specific marker name, but shared event file)
CALIBRATION_BLOCK_PAIR = {
    "Calibration": {"start": "EEG_CALIBRATION_STARTED", "end": "EEG_CALIBRATION_END"},
}

# Ecological-session-only blocks
ECOLOGICAL_BLOCK_PAIRS = {
    "OpenMATB": {"start": "OPENMATB_START", "end": "OPENMATB_END"},
}

# ── EEG preprocessing parameters ────────────────────────────────────────
# These are here (not in eeg.py) because they appear in metadata sidecars
# and QA reports that other modules may read.
EEG_HP_FREQ    = 1.0    # Hz — highpass (removes slow drift)
EEG_LP_FREQ    = 40.0   # Hz — lowpass  (removes muscle artefact)
EEG_NOTCH_FREQ = 50.0   # Hz — notch    (mains hum, Europe)
EEG_MONTAGE    = "standard_1020"   # electrode positions (needed by ICLabel)

# Ocular-artefact ICA, applied after filtering + average reference.
# See preprocessing/eeg_ica.py for the procedure and its justification.
EEG_ICA_ENABLED       = True
EEG_ICA_RANDOM_STATE  = 97
EEG_ICA_EYE_THRESHOLD = 0.80    # ICLabel P(eye) at or above which a component is removed
EEG_ICA_CHUNK_S       = 2.0     # chunk length of the fit-segment screen (s)
EEG_ICA_TUKEY_K       = 3.0     # far-out fence, Q3 + k*IQR of log10 peak-to-peak

# ── ECG preprocessing parameters ────────────────────────────────────────
# Bitbrain Versatile Bio — 2-lead ECG (Lead I + Lead II) at 256 Hz.
# Stored as *_recording-ecg_physio.tsv.gz in the eeg/ BIDS directory.
ECG_FS           = 256     # Hz — native sampling rate
ECG_HP_FREQ      = 0.5    # Hz — highpass (baseline wander removal)
ECG_LP_FREQ      = 40.0   # Hz — lowpass  (HF noise / anti-aliasing)
ECG_NOTCH_FREQ   = 50.0   # Hz — notch    (powerline interference, Europe)
ECG_NOTCH_Q      = 30.0   # Quality factor for IIR notch
ECG_FILTER_ORDER = 4      # Butterworth filter order

# R-peak detection
ECG_RPEAK_MIN_DISTANCE_S  = 0.40   # min inter-beat interval (s)
ECG_RPEAK_PROMINENCE_STD  = 1.5    # prominence gate (× robust σ)
ECG_ARTEFACT_CORR_THRESH  = 0.85   # template correlation threshold
