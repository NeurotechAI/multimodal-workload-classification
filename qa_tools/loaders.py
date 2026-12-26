"""
loaders.py -- Data loading utilities for QA tools.
Reads raw (BIDS) and preprocessed signals for the preprocessing QA dashboard.
"""

from __future__ import annotations

import json
import gzip
from pathlib import Path
from typing import List, Optional, Tuple

import mne
import numpy as np
import pandas as pd

DATA_ROOT = Path(__file__).resolve().parent.parent / "data"
RAW_BIDS = DATA_ROOT / "raw_bids"
PROCESSED = DATA_ROOT / "processed"
TASK = "nback"


def list_subjects() -> List[str]:
    """Return sorted list of subject IDs (e.g. ['sub-01', 'sub-02', ...])."""
    return sorted(
        d.name for d in PROCESSED.iterdir()
        if d.is_dir() and d.name.startswith("sub-")
    )


def list_sessions(sub: str) -> List[str]:
    """Return sorted list of session IDs for a subject."""
    sub_dir = PROCESSED / sub
    if not sub_dir.is_dir():
        return []
    return sorted(
        d.name for d in sub_dir.iterdir()
        if d.is_dir() and d.name.startswith("ses-")
    )


def load_blocks_metadata(sub: str, ses: str) -> pd.DataFrame:
    """Load the blocks_metadata.csv for block boundary overlay."""
    path = PROCESSED / sub / ses / f"{sub}_{ses}_task-{TASK}_blocks_metadata.csv"
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path)
    return df


# ── EEG ──────────────────────────────────────────────────────────────────────

def load_eeg_raw(sub: str, ses: str) -> Optional[mne.io.BaseRaw]:
    """Load raw EEG from BIDS .vhdr file."""
    eeg_dir = RAW_BIDS / sub / ses / "eeg"
    vhdr = list(eeg_dir.glob(f"*_task-{TASK}_eeg.vhdr"))
    if not vhdr:
        return None
    raw = mne.io.read_raw_brainvision(str(vhdr[0]), preload=True, verbose=False)
    return raw


def load_eeg_preprocessed(sub: str, ses: str) -> Optional[mne.io.BaseRaw]:
    """Load preprocessed EEG from .fif file."""
    fif = PROCESSED / sub / ses / "eeg" / f"{sub}_{ses}_task-{TASK}_desc-preproc_eeg.fif"
    if not fif.exists():
        return None
    raw = mne.io.read_raw_fif(str(fif), preload=True, verbose=False)
    return raw


def eeg_to_df(raw: mne.io.BaseRaw, channels: List[str],
              downsample_factor: int = 4) -> pd.DataFrame:
    """Extract selected channels from MNE Raw into a time-indexed DataFrame.

    Downsamples by picking every Nth sample to keep Plotly responsive.
    """
    picks = [ch for ch in channels if ch in raw.ch_names]
    if not picks:
        return pd.DataFrame()

    data, times = raw[picks]
    data_uv = data * 1e6

    if downsample_factor > 1:
        idx = np.arange(0, len(times), downsample_factor)
        times = times[idx]
        data_uv = data_uv[:, idx]

    df = pd.DataFrame(data_uv.T, columns=picks)
    df.insert(0, "time_s", times)
    return df


# ── Eye-tracking ─────────────────────────────────────────────────────────────

def _load_tsv_no_header(path: Path, col_names: List[str]) -> pd.DataFrame:
    """Load a headerless BIDS physio TSV (possibly gzipped)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt") as f:
        df = pd.read_csv(f, sep="\t", header=None, names=col_names)
    return df


def load_et_raw(sub: str, ses: str) -> Optional[pd.DataFrame]:
    """Load raw eye-tracking (eye1 = left eye) from BIDS physio."""
    eeg_dir = RAW_BIDS / sub / ses / "eeg"
    tsv_files = list(eeg_dir.glob(f"*_recording-eye1_physio.tsv.gz"))
    json_files = list(eeg_dir.glob(f"*_recording-eye1_physio.json"))
    if not tsv_files or not json_files:
        return None

    with open(json_files[0]) as f:
        meta = json.load(f)

    col_names = meta.get("Columns", [])
    sfreq = meta.get("SamplingFrequency", 50)
    start_time = meta.get("StartTime", 0.0)

    df = _load_tsv_no_header(tsv_files[0], col_names)

    if "timestamp" not in df.columns:
        n = len(df)
        df.insert(0, "timestamp", start_time + np.arange(n) / sfreq)

    return df


def load_et_preprocessed(sub: str, ses: str) -> Optional[pd.DataFrame]:
    """Load preprocessed pupil data."""
    path = PROCESSED / sub / ses / "eyetracking" / f"{sub}_{ses}_task-{TASK}_pupil_clean.tsv"
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


# ── ECG ──────────────────────────────────────────────────────────────────────

def load_ecg_raw(sub: str, ses: str) -> Optional[pd.DataFrame]:
    """Load raw ECG from BIDS physio."""
    eeg_dir = RAW_BIDS / sub / ses / "eeg"
    tsv_files = list(eeg_dir.glob(f"*_recording-ecg_physio.tsv.gz"))
    json_files = list(eeg_dir.glob(f"*_recording-ecg_physio.json"))
    if not tsv_files or not json_files:
        return None

    with open(json_files[0]) as f:
        meta = json.load(f)

    col_names = meta.get("Columns", [])
    sfreq = meta.get("SamplingFrequency", 256)
    start_time = meta.get("StartTime", 0.0)

    df = _load_tsv_no_header(tsv_files[0], col_names)

    n = len(df)
    df.insert(0, "time_s", start_time + np.arange(n) / sfreq)

    for col in col_names:
        df[col] = df[col] * 1e6

    return df


def load_ecg_preprocessed(sub: str, ses: str) -> Optional[pd.DataFrame]:
    """Load preprocessed ECG."""
    path = PROCESSED / sub / ses / "ecg" / f"{sub}_{ses}_task-{TASK}_desc-preproc_ecg.tsv.gz"
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


# ── R-peaks ──────────────────────────────────────────────────────────────────

def load_rpeaks(sub: str, ses: str) -> Optional[pd.DataFrame]:
    """Load detected R-peaks."""
    path = PROCESSED / sub / ses / "ecg" / f"{sub}_{ses}_task-{TASK}_desc-rpeaks_events.tsv"
    if not path.exists():
        return None
    return pd.read_csv(path, sep="\t")


# ── PSD ──────────────────────────────────────────────────────────────────────

def compute_psd(raw: mne.io.BaseRaw, channels: List[str],
                fmin: float = 1.0, fmax: float = 45.0,
                n_fft: int = 1024) -> Tuple[np.ndarray, np.ndarray]:
    """Compute Welch PSD for selected channels.

    Returns (freqs, psds_uv2hz) where psds_uv2hz has shape (n_channels, n_freqs).
    """
    from scipy.signal import welch

    picks = [ch for ch in channels if ch in raw.ch_names]
    if not picks:
        return np.array([]), np.array([])

    data, _ = raw[picks]
    sfreq = raw.info["sfreq"]

    psds_list = []
    for ch_data in data:
        f, pxx = welch(ch_data, fs=sfreq, nperseg=n_fft,
                       noverlap=n_fft // 2, scaling="density")
        psds_list.append(pxx)

    psds = np.array(psds_list) * 1e12  # V^2/Hz -> uV^2/Hz
    freqs = f

    mask = (freqs >= fmin) & (freqs <= fmax)
    return freqs[mask], psds[:, mask]
