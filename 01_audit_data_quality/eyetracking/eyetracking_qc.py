#!/usr/bin/env python3
"""
Eye-tracking Quality Control Pipeline  v2
==========================================
Tobii Pro Glasses 3 (50 Hz) · BIDS v1.11 · LSL raw backup

Technical validation pipeline for Scientific Data data descriptor.

Changes from v1:
  - Recording duration per session (seconds)
  - Inter-ocular pupil correlation (Pearson r) — Kret & Sjak-Shie 2019
  - Median fs alongside mean (robust to jitter spikes)
  - Pupil distribution: P5, P25, P50, P75, P95
  - Sample-count consistency check across eye1/eye2/eye3
  - Block duration stats from paired BACK_START/BACK_END markers
  - Total data loss % (including blinks) reported separately

Usage:
    python eyetracking_qc_v2.py [--bids_dir data/raw_bids] [--raw_dir data/raw] [--out qc_report.csv]
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats as sp_stats

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
NOMINAL_FS = 50.0            # Hz – Tobii Pro Glasses 3
NOMINAL_DT = 1.0 / NOMINAL_FS  # 20 ms
DROP_THRESHOLD_S = 0.050     # >50 ms ⇒ dropped frame
FS_FLAG_THRESHOLD = 45.0     # Hz – flag if median fs < 45

PUPIL_HARD_MIN = 1.5         # mm
PUPIL_HARD_MAX = 9.0         # mm
PUPIL_PCT_LO = 1             # percentile
PUPIL_PCT_HI = 99

GAP_NOISE_MAX_S = 0.100      # <100 ms → noise
GAP_BLINK_MAX_S = 0.500      # 100-500 ms → blink
                              # >500 ms → track loss

DATA_LOSS_FLAG_THRESHOLD = 0.35   # flag if (track_loss + noise) > 35%

# Inter-ocular pupil correlation thresholds.
# The canonical r > 0.80 (Kret & Sjak-Shie, 2019) applies to stationary
# lab pupilometry.  For mobile eye-trackers (Tobii Glasses) in ecological
# conditions, lower values are expected due to movement, variable lighting,
# and asymmetric track loss.  We flag only severe cases (r < 0.60) and
# report a quality tier for the paper:
#   GOOD  ≥ 0.80   (lab-grade)
#   FAIR  0.60–0.80 (acceptable for mobile)
#   POOR  < 0.60    (flag for review)
INTER_OCULAR_R_FLAG = 0.60        # hard flag: likely hardware / fit issue
INTER_OCULAR_R_GOOD = 0.80        # tier boundary for reporting

EXPECTED_BLOCKS = {"neutral": 9, "ecologico": 15}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("eyetracking_qc")


# ──────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────
def load_physio(tsv_gz_path: Path) -> tuple[pd.DataFrame, dict]:
    """Load a BIDS *_physio.tsv.gz + its JSON sidecar."""
    json_path = tsv_gz_path.with_name(
        tsv_gz_path.name.replace(".tsv.gz", ".json")
    )

    with open(json_path, "r") as f:
        sidecar = json.load(f)

    columns = sidecar["Columns"]

    with gzip.open(tsv_gz_path, "rt") as f:
        df = pd.read_csv(f, sep="\t", header=None, names=columns, na_values="n/a")

    return df, sidecar


def load_events(events_path: Path) -> pd.DataFrame:
    return pd.read_csv(events_path, sep="\t", na_values="n/a")


def discover_participants(bids_dir: Path) -> list[tuple[str, str, Path]]:
    results = []
    for sub_dir in sorted(bids_dir.glob("sub-*")):
        for ses_dir in sorted(sub_dir.glob("ses-*")):
            eeg_dir = ses_dir / "eeg"
            if eeg_dir.is_dir():
                results.append((sub_dir.name, ses_dir.name, eeg_dir))
    return results


def find_raw_gaze2d(raw_dir: Path, sub_id: str, ses_id: str) -> Path | None:
    """Locate the LSL gaze2d_data.csv in the raw/ tree.

    Raw layout:  data/raw/<Session>/<participant_NN>/gaze2d_data.csv
    BIDS layout: sub-NN / ses-<session>

    Mapping examples:
        sub-01  + ses-neutral    → raw/Neutral/participant_01/gaze2d_data.csv
        sub-01  + ses-ecologico  → raw/Ecologico/participant_01/gaze2d_data.csv
    """
    if raw_dir is None:
        return None

    # Extract participant number from sub-XX
    num = sub_id.replace("sub-", "")          # "01"
    participant_dir = f"participant_{num}"     # "participant_01"

    # Map session label to raw folder name
    ses_label = ses_id.replace("ses-", "")    # "neutral" or "ecologico"

    # Try common capitalizations of the session folder
    session_variants = [
        ses_label.capitalize(),   # "Neutral", "Ecologico"
        ses_label,                # "neutral", "ecologico"
        ses_label.upper(),        # "NEUTRAL", "ECOLOGICO"
    ]

    for ses_variant in session_variants:
        candidate = raw_dir / ses_variant / participant_dir / "gaze2d_data.csv"
        if candidate.exists():
            return candidate

    # Fallback: glob for any matching structure
    for ses_variant in session_variants:
        search_base = raw_dir / ses_variant / participant_dir
        if search_base.is_dir():
            hits = list(search_base.rglob("*gaze2d*.csv"))
            if hits:
                return hits[0]

    # Last resort: try the old BIDS-style paths (sub-XX/ses-YY/)
    old_candidates = [
        raw_dir / sub_id / ses_id / "gaze2d_data.csv",
        raw_dir / sub_id / ses_id / "eyetracking" / "gaze2d_data.csv",
    ]
    for c in old_candidates:
        if c.exists():
            return c

    return None


def find_physio_file(eeg_dir: Path, recording_key: str) -> Path | None:
    pattern = f"*recording-{recording_key}_physio.tsv.gz"
    hits = list(eeg_dir.glob(pattern))
    return hits[0] if hits else None


def find_events_file(eeg_dir: Path) -> Path | None:
    hits = list(eeg_dir.glob("*_events.tsv"))
    return hits[0] if hits else None


def _find_col(df: pd.DataFrame, keyword: str) -> str | None:
    """Find the first column whose name contains keyword (case-insensitive)."""
    for c in df.columns:
        if keyword in c.lower():
            return c
    return None


def _find_cols(df: pd.DataFrame, keyword: str) -> list[str]:
    """Find all columns whose name contains keyword (case-insensitive)."""
    return [c for c in df.columns if keyword in c.lower()]


# ──────────────────────────────────────────────────────────────────────
# 1. Temporal integrity (from raw LSL timestamps)
# ──────────────────────────────────────────────────────────────────────
def temporal_integrity(raw_csv: Path | None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "raw_csv_found": False,
        "fs_mean_hz": np.nan,
        "fs_median_hz": np.nan,
        "fs_std_hz": np.nan,
        "jitter_mean_ms": np.nan,
        "jitter_median_ms": np.nan,
        "jitter_std_ms": np.nan,
        "jitter_p95_ms": np.nan,
        "jitter_max_ms": np.nan,
        "n_dropped_frames": np.nan,
        "pct_dropped_frames": np.nan,
        "flag_low_fs": False,
    }

    if raw_csv is None or not raw_csv.exists():
        return result

    result["raw_csv_found"] = True

    try:
        df = pd.read_csv(raw_csv)
    except Exception as e:
        log.warning("Could not read raw CSV %s: %s", raw_csv, e)
        return result

    # Identify timestamp column
    ts_col = None
    for candidate in ["timestamp", "Timestamp", "time", "lsl_timestamp", "ts"]:
        if candidate in df.columns:
            ts_col = candidate
            break
    if ts_col is None and len(df.columns) > 0:
        ts_col = df.columns[0]
    if ts_col is None:
        return result

    timestamps = df[ts_col].dropna().values.astype(float)
    if len(timestamps) < 2:
        return result

    dt = np.diff(timestamps)
    dt = dt[dt > 0]  # remove clock-reset negatives
    if len(dt) == 0:
        return result

    fs_inst = 1.0 / dt
    result["fs_mean_hz"] = round(float(np.mean(fs_inst)), 3)
    result["fs_median_hz"] = round(float(np.median(fs_inst)), 3)
    result["fs_std_hz"] = round(float(np.std(fs_inst)), 3)

    jitter_abs_ms = np.abs(dt - NOMINAL_DT) * 1000
    result["jitter_mean_ms"] = round(float(np.mean(jitter_abs_ms)), 3)
    result["jitter_median_ms"] = round(float(np.median(jitter_abs_ms)), 3)
    result["jitter_std_ms"] = round(float(np.std(jitter_abs_ms)), 3)
    result["jitter_p95_ms"] = round(float(np.percentile(jitter_abs_ms, 95)), 3)
    result["jitter_max_ms"] = round(float(np.max(jitter_abs_ms)), 3)

    dropped = int(np.sum(dt > DROP_THRESHOLD_S))
    result["n_dropped_frames"] = dropped
    result["pct_dropped_frames"] = round(dropped / len(dt) * 100, 3)

    # Flag on median (robust to spikes)
    result["flag_low_fs"] = result["fs_median_hz"] < FS_FLAG_THRESHOLD

    return result


# ──────────────────────────────────────────────────────────────────────
# 2. Pupil physiological sanity checks
# ──────────────────────────────────────────────────────────────────────
def pupil_sanity(df: pd.DataFrame, sidecar: dict, eye_label: str) -> dict[str, Any]:
    """Hybrid filter: Layer 1 hard limits → Layer 2 percentile trim.
    Reports distribution stats (P5-P95) on clean data.
    """
    prefix = f"pupil_{eye_label}"
    result: dict[str, Any] = {
        f"{prefix}_n_total": 0,
        f"{prefix}_n_valid_raw": 0,
        f"{prefix}_pct_nan_raw": np.nan,
        f"{prefix}_n_hard_reject": 0,
        f"{prefix}_n_pct_reject": 0,
        f"{prefix}_n_total_reject": 0,
        f"{prefix}_pct_physio_reject": np.nan,
        f"{prefix}_pct_total_reject": np.nan,
        f"{prefix}_mean_mm": np.nan,
        f"{prefix}_std_mm": np.nan,
        f"{prefix}_p5_mm": np.nan,
        f"{prefix}_p25_mm": np.nan,
        f"{prefix}_p50_mm": np.nan,
        f"{prefix}_p75_mm": np.nan,
        f"{prefix}_p95_mm": np.nan,
    }

    pupil_col = _find_col(df, "pupil")
    if pupil_col is None:
        log.warning("No pupil column found for %s", eye_label)
        return result

    raw = df[pupil_col].copy()
    n_total = len(raw)
    result[f"{prefix}_n_total"] = n_total

    nan_mask = raw.isna()
    n_nan_raw = int(nan_mask.sum())
    result[f"{prefix}_n_valid_raw"] = n_total - n_nan_raw
    result[f"{prefix}_pct_nan_raw"] = round(n_nan_raw / n_total * 100, 3) if n_total else np.nan

    valid = raw.dropna()
    if len(valid) == 0:
        result[f"{prefix}_pct_total_reject"] = 100.0
        return result

    # Layer 1: hard physiological limits
    hard_mask = (valid < PUPIL_HARD_MIN) | (valid > PUPIL_HARD_MAX)
    n_hard = int(hard_mask.sum())

    # Layer 2: percentile trimming on surviving data
    surviving = valid[~hard_mask]
    n_pct = 0
    if len(surviving) > 0:
        lo = np.percentile(surviving, PUPIL_PCT_LO)
        hi = np.percentile(surviving, PUPIL_PCT_HI)
        pct_mask = (surviving < lo) | (surviving > hi)
        n_pct = int(pct_mask.sum())
        clean = surviving[~pct_mask]
    else:
        clean = pd.Series(dtype=float)

    total_reject = n_nan_raw + n_hard + n_pct
    result[f"{prefix}_n_hard_reject"] = n_hard
    result[f"{prefix}_n_pct_reject"] = n_pct
    result[f"{prefix}_n_total_reject"] = total_reject

    # pct_physio_reject: % of *received* samples outside hard physiological
    # limits [1.5–9.0 mm].  The percentile trim (P1–P99) is a preprocessing
    # step for computing clean descriptive stats, NOT a quality indicator —
    # it removes ~2% by construction and would be uninformative to report.
    n_valid = n_total - n_nan_raw
    result[f"{prefix}_pct_physio_reject"] = round(n_hard / n_valid * 100, 3) if n_valid > 0 else np.nan
    # pct_total_reject kept for internal use (NaN + hard + pct, over total)
    result[f"{prefix}_pct_total_reject"] = round(total_reject / n_total * 100, 3) if n_total else np.nan

    if len(clean) > 0:
        arr = clean.values
        result[f"{prefix}_mean_mm"] = round(float(np.mean(arr)), 3)
        result[f"{prefix}_std_mm"] = round(float(np.std(arr)), 3)
        result[f"{prefix}_p5_mm"] = round(float(np.percentile(arr, 5)), 3)
        result[f"{prefix}_p25_mm"] = round(float(np.percentile(arr, 25)), 3)
        result[f"{prefix}_p50_mm"] = round(float(np.percentile(arr, 50)), 3)
        result[f"{prefix}_p75_mm"] = round(float(np.percentile(arr, 75)), 3)
        result[f"{prefix}_p95_mm"] = round(float(np.percentile(arr, 95)), 3)

    return result


def inter_ocular_correlation(
    eye1_df: pd.DataFrame | None, eye2_df: pd.DataFrame | None
) -> dict[str, Any]:
    """Pearson correlation between left & right pupil (Kret & Sjak-Shie 2019).
    Computed on sample-aligned valid pairs only.
    """
    result: dict[str, Any] = {
        "pupil_interocular_r": np.nan,
        "pupil_interocular_p": np.nan,
        "pupil_interocular_n": 0,
        "flag_low_interocular_r": False,
    }

    if eye1_df is None or eye2_df is None:
        return result

    col_l = _find_col(eye1_df, "pupil")
    col_r = _find_col(eye2_df, "pupil")
    if col_l is None or col_r is None:
        return result

    # Align by index (same device, same timestamps)
    n = min(len(eye1_df), len(eye2_df))
    left = eye1_df[col_l].iloc[:n].values.astype(float)
    right = eye2_df[col_r].iloc[:n].values.astype(float)

    # Keep only mutually valid
    valid = ~(np.isnan(left) | np.isnan(right))
    left_v = left[valid]
    right_v = right[valid]

    result["pupil_interocular_n"] = int(len(left_v))

    if len(left_v) < 30:
        return result

    r, p = sp_stats.pearsonr(left_v, right_v)
    result["pupil_interocular_r"] = round(float(r), 4)
    result["pupil_interocular_p"] = float(p)

    # Quality tier for reporting
    if r >= INTER_OCULAR_R_GOOD:
        result["pupil_interocular_tier"] = "good"
    elif r >= INTER_OCULAR_R_FLAG:
        result["pupil_interocular_tier"] = "fair"
    else:
        result["pupil_interocular_tier"] = "poor"

    # Only flag truly problematic sessions (r < 0.60)
    result["flag_low_interocular_r"] = r < INTER_OCULAR_R_FLAG

    return result


# ──────────────────────────────────────────────────────────────────────
# 3. Data loss & gap classification
# ──────────────────────────────────────────────────────────────────────
def classify_gaps(invalid_mask: np.ndarray, fs: float) -> dict[str, int]:
    """Classify consecutive invalid-sample runs into noise / blink / track_loss."""
    counts = {
        "n_gaps_noise": 0, "n_gaps_blink": 0, "n_gaps_track_loss": 0,
        "samples_noise": 0, "samples_blink": 0, "samples_track_loss": 0,
    }
    if len(invalid_mask) == 0:
        return counts

    changes = np.diff(invalid_mask.astype(int))
    starts = np.where(changes == 1)[0] + 1
    ends = np.where(changes == -1)[0] + 1

    if invalid_mask[0]:
        starts = np.concatenate(([0], starts))
    if invalid_mask[-1]:
        ends = np.concatenate((ends, [len(invalid_mask)]))

    if len(starts) == 0:
        return counts

    n = min(len(starts), len(ends))
    starts, ends = starts[:n], ends[:n]
    durations_s = (ends - starts) / fs

    for dur_s, s, e in zip(durations_s, starts, ends):
        n_samples = int(e - s)
        if dur_s < GAP_NOISE_MAX_S:
            counts["n_gaps_noise"] += 1
            counts["samples_noise"] += n_samples
        elif dur_s < GAP_BLINK_MAX_S:
            counts["n_gaps_blink"] += 1
            counts["samples_blink"] += n_samples
        else:
            counts["n_gaps_track_loss"] += 1
            counts["samples_track_loss"] += n_samples

    return counts


def compute_signal_loss(
    df: pd.DataFrame, columns: list[str], label: str, fs: float,
) -> dict[str, Any]:
    prefix = f"loss_{label}"
    result: dict[str, Any] = {}

    existing_cols = [c for c in columns if c in df.columns]
    if not existing_cols:
        result[f"{prefix}_pct_missing"] = np.nan
        return result

    n = len(df)
    invalid = df[existing_cols].isna().any(axis=1).values

    n_invalid = int(invalid.sum())
    result[f"{prefix}_pct_missing"] = round(n_invalid / n * 100, 3) if n else np.nan

    gaps = classify_gaps(invalid, fs)
    for k, v in gaps.items():
        result[f"{prefix}_{k}"] = v

    if n > 0:
        result[f"{prefix}_pct_noise"] = round(gaps["samples_noise"] / n * 100, 3)
        result[f"{prefix}_pct_blink"] = round(gaps["samples_blink"] / n * 100, 3)
        result[f"{prefix}_pct_track_loss"] = round(gaps["samples_track_loss"] / n * 100, 3)
        # Total data loss including all categories
        result[f"{prefix}_pct_total_loss"] = round(
            (gaps["samples_noise"] + gaps["samples_blink"] + gaps["samples_track_loss"]) / n * 100, 3
        )
    else:
        for suffix in ["pct_noise", "pct_blink", "pct_track_loss", "pct_total_loss"]:
            result[f"{prefix}_{suffix}"] = np.nan

    return result


def data_loss_analysis(
    eye1_df: pd.DataFrame | None,
    eye2_df: pd.DataFrame | None,
    eye3_df: pd.DataFrame | None,
    eye1_sidecar: dict | None,
    eye2_sidecar: dict | None,
    eye3_sidecar: dict | None,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    fs = NOMINAL_FS

    # --- Pupil data loss (eye1=left, eye2=right) ---
    for df, sidecar, eye_label in [
        (eye1_df, eye1_sidecar, "left"),
        (eye2_df, eye2_sidecar, "right"),
    ]:
        if df is None:
            result[f"loss_pupil_{eye_label}_pct_missing"] = np.nan
            continue
        fs = sidecar.get("SamplingFrequency", NOMINAL_FS) if sidecar else NOMINAL_FS
        pupil_cols = _find_cols(df, "pupil")
        r = compute_signal_loss(df, pupil_cols, f"pupil_{eye_label}", fs)
        result.update(r)

    # --- Gaze direction (eye1 / eye2) ---
    for df, sidecar, eye_label in [
        (eye1_df, eye1_sidecar, "left"),
        (eye2_df, eye2_sidecar, "right"),
    ]:
        if df is None:
            continue
        if sidecar:
            fs = sidecar.get("SamplingFrequency", NOMINAL_FS)
        dir_cols = _find_cols(df, "gaze_direction") or _find_cols(df, "direction")
        if dir_cols:
            r = compute_signal_loss(df, dir_cols, f"gaze_dir_{eye_label}", fs)
            result.update(r)

    # --- Gaze origin (eye1 / eye2) ---
    for df, sidecar, eye_label in [
        (eye1_df, eye1_sidecar, "left"),
        (eye2_df, eye2_sidecar, "right"),
    ]:
        if df is None:
            continue
        if sidecar:
            fs = sidecar.get("SamplingFrequency", NOMINAL_FS)
        orig_cols = _find_cols(df, "gaze_origin") or _find_cols(df, "origin")
        if orig_cols:
            r = compute_signal_loss(df, orig_cols, f"gaze_orig_{eye_label}", fs)
            result.update(r)

    # --- Gaze position binocular (eye3) ---
    if eye3_df is not None:
        if eye3_sidecar:
            fs = eye3_sidecar.get("SamplingFrequency", NOMINAL_FS)
        pos_cols = _find_cols(eye3_df, "gaze_position") or _find_cols(eye3_df, "position")
        if pos_cols:
            r = compute_signal_loss(eye3_df, pos_cols, "gaze_pos_bino", fs)
            result.update(r)
        pt3d_cols = _find_cols(eye3_df, "gaze_point_3d") or _find_cols(eye3_df, "point_3d")
        if pt3d_cols:
            r = compute_signal_loss(eye3_df, pt3d_cols, "gaze_3d_bino", fs)
            result.update(r)

    # --- Flags ---
    pct_noise = result.get("loss_gaze_pos_bino_pct_noise", 0) or 0
    pct_tl = result.get("loss_gaze_pos_bino_pct_track_loss", 0) or 0
    result["flag_high_data_loss"] = (pct_noise + pct_tl) > (DATA_LOSS_FLAG_THRESHOLD * 100)

    # Total including blinks (for the paper table)
    result["gaze_pos_bino_pct_total_invalid"] = result.get("loss_gaze_pos_bino_pct_total_loss", np.nan)

    return result


# ──────────────────────────────────────────────────────────────────────
# 4. Marker alignment + block durations
# ──────────────────────────────────────────────────────────────────────
def marker_alignment(events_path: Path | None, ses_id: str) -> dict[str, Any]:
    result: dict[str, Any] = {
        "events_found": False,
        "n_back_start": 0,
        "n_back_end": 0,
        "n_paired_blocks": 0,
        "expected_blocks": np.nan,
        "flag_marker_mismatch": False,
        "unpaired_starts": 0,
        "unpaired_ends": 0,
        "block_dur_mean_s": np.nan,
        "block_dur_std_s": np.nan,
        "block_dur_min_s": np.nan,
        "block_dur_max_s": np.nan,
    }

    if events_path is None or not events_path.exists():
        result["flag_marker_mismatch"] = True
        return result

    result["events_found"] = True
    events = load_events(events_path)

    ses_lower = ses_id.lower().replace("ses-", "")
    expected = None
    for key, val in EXPECTED_BLOCKS.items():
        if key in ses_lower:
            expected = val
            break
    result["expected_blocks"] = expected if expected is not None else np.nan

    back_starts = []
    back_ends = []

    for _, row in events.iterrows():
        tt = str(row.get("trial_type", "")).strip()
        val = str(row.get("value", "")).strip()
        onset = row.get("onset", np.nan)

        if "BACK_START" in tt or "BACK_START" in val:
            back_starts.append(onset)
        elif "BACK_END" in tt or "BACK_END" in val:
            back_ends.append(onset)

    result["n_back_start"] = len(back_starts)
    result["n_back_end"] = len(back_ends)

    # Greedy pairing
    starts = sorted(back_starts)
    ends = sorted(back_ends)
    paired = 0
    used_ends = set()
    block_durations = []

    for s in starts:
        for i, e in enumerate(ends):
            if i not in used_ends and e > s:
                paired += 1
                used_ends.add(i)
                block_durations.append(e - s)
                break

    result["n_paired_blocks"] = paired
    result["unpaired_starts"] = len(starts) - paired
    result["unpaired_ends"] = len(ends) - len(used_ends)

    # Block duration stats
    if block_durations:
        bd = np.array(block_durations)
        result["block_dur_mean_s"] = round(float(np.mean(bd)), 2)
        result["block_dur_std_s"] = round(float(np.std(bd)), 2)
        result["block_dur_min_s"] = round(float(np.min(bd)), 2)
        result["block_dur_max_s"] = round(float(np.max(bd)), 2)

    # Flag
    if expected is not None:
        result["flag_marker_mismatch"] = (
            (paired != expected)
            or (result["unpaired_starts"] > 0)
            or (result["unpaired_ends"] > 0)
        )
    else:
        result["flag_marker_mismatch"] = (
            (result["unpaired_starts"] > 0) or (result["unpaired_ends"] > 0)
        )

    return result


# ──────────────────────────────────────────────────────────────────────
# Calibration trim helper
# ──────────────────────────────────────────────────────────────────────
def get_experiment_start(events_path: Path | None, fs: float) -> tuple[int, float]:
    """Find EXPERIMENT_START marker and return (sample_index, onset_seconds).

    The initial calibration period before EXPERIMENT_START contains no valid
    eye-tracking data and must be excluded from data-loss and pupil analyses.

    Returns (0, 0.0) if no marker is found (conservative: analyse everything).
    """
    if events_path is None or not events_path.exists():
        return 0, 0.0

    events = load_events(events_path)

    for _, row in events.iterrows():
        tt = str(row.get("trial_type", "")).strip()
        val = str(row.get("value", "")).strip()
        if "EXPERIMENT_START" in tt or "EXPERIMENT_START" in val:
            onset_s = float(row.get("onset", 0.0))
            sample_idx = int(np.floor(onset_s * fs))
            return sample_idx, onset_s

    return 0, 0.0


def trim_df(df: pd.DataFrame | None, start_idx: int) -> pd.DataFrame | None:
    """Trim a DataFrame from start_idx onwards, resetting the index."""
    if df is None or start_idx <= 0:
        return df
    if start_idx >= len(df):
        log.warning("Trim index %d >= n_samples %d — returning empty DataFrame", start_idx, len(df))
        return df.iloc[0:0]
    return df.iloc[start_idx:].reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────
# Orchestrator
# ──────────────────────────────────────────────────────────────────────
def process_session(
    sub_id: str, ses_id: str, eeg_dir: Path, raw_dir: Path | None
) -> dict[str, Any]:
    log.info("Processing  %s / %s", sub_id, ses_id)

    row: dict[str, Any] = {"subject": sub_id, "session": ses_id}

    # ── Load physio files ──
    eye1_path = find_physio_file(eeg_dir, "eye1")
    eye2_path = find_physio_file(eeg_dir, "eye2")
    eye3_path = find_physio_file(eeg_dir, "eye3")

    eye1_df, eye1_sc = (None, None)
    eye2_df, eye2_sc = (None, None)
    eye3_df, eye3_sc = (None, None)

    if eye1_path:
        try:
            eye1_df, eye1_sc = load_physio(eye1_path)
        except Exception as e:
            log.warning("Failed to load eye1 for %s/%s: %s", sub_id, ses_id, e)
    if eye2_path:
        try:
            eye2_df, eye2_sc = load_physio(eye2_path)
        except Exception as e:
            log.warning("Failed to load eye2 for %s/%s: %s", sub_id, ses_id, e)
    if eye3_path:
        try:
            eye3_df, eye3_sc = load_physio(eye3_path)
        except Exception as e:
            log.warning("Failed to load eye3 for %s/%s: %s", sub_id, ses_id, e)

    row["eye1_found"] = eye1_path is not None
    row["eye2_found"] = eye2_path is not None
    row["eye3_found"] = eye3_path is not None

    n1 = len(eye1_df) if eye1_df is not None else 0
    n2 = len(eye2_df) if eye2_df is not None else 0
    n3 = len(eye3_df) if eye3_df is not None else 0
    row["eye1_n_samples"] = n1
    row["eye2_n_samples"] = n2
    row["eye3_n_samples"] = n3

    # ── NEW: Recording duration ──
    fs_from_sidecar = NOMINAL_FS
    if eye3_sc:
        fs_from_sidecar = eye3_sc.get("SamplingFrequency", NOMINAL_FS)
    elif eye1_sc:
        fs_from_sidecar = eye1_sc.get("SamplingFrequency", NOMINAL_FS)

    n_ref = max(n1, n2, n3)
    row["recording_duration_s"] = round(n_ref / fs_from_sidecar, 2) if n_ref > 0 else np.nan

    # ── NEW: Sample-count consistency ──
    counts = [n for n in [n1, n2, n3] if n > 0]
    if len(counts) >= 2:
        row["flag_sample_count_mismatch"] = len(set(counts)) > 1
        row["sample_count_max_diff"] = max(counts) - min(counts)
    else:
        row["flag_sample_count_mismatch"] = False
        row["sample_count_max_diff"] = 0

    # ── 1. Temporal integrity (uses raw LSL, no trim needed) ──
    raw_csv = find_raw_gaze2d(raw_dir, sub_id, ses_id)
    row.update(temporal_integrity(raw_csv))

    # ── Calibration trim ──────────────────────────────────────────────
    # The initial calibration period (~60 s) before EXPERIMENT_START
    # contains no valid eye-tracking data and must be excluded from
    # pupil sanity, inter-ocular correlation, and data-loss analyses.
    events_path = find_events_file(eeg_dir)
    trim_idx, trim_onset_s = get_experiment_start(events_path, fs_from_sidecar)

    row["calib_trim_onset_s"] = round(trim_onset_s, 3)
    row["calib_trim_samples"] = trim_idx

    if trim_idx > 0:
        log.info("  Trimming %d samples (%.1f s calibration) before EXPERIMENT_START",
                 trim_idx, trim_onset_s)

    # Create trimmed copies for all downstream analyses
    eye1_t = trim_df(eye1_df, trim_idx)
    eye2_t = trim_df(eye2_df, trim_idx)
    eye3_t = trim_df(eye3_df, trim_idx)

    row["n_samples_analysed"] = max(
        len(eye1_t) if eye1_t is not None else 0,
        len(eye2_t) if eye2_t is not None else 0,
        len(eye3_t) if eye3_t is not None else 0,
    )

    # ── 2. Pupil sanity (on trimmed data) ──
    if eye1_t is not None:
        row.update(pupil_sanity(eye1_t, eye1_sc, "left"))
    if eye2_t is not None:
        row.update(pupil_sanity(eye2_t, eye2_sc, "right"))

    # ── Inter-ocular correlation (on trimmed data) ──
    row.update(inter_ocular_correlation(eye1_t, eye2_t))

    # ── 3. Data loss (on trimmed data) ──
    row.update(data_loss_analysis(eye1_t, eye2_t, eye3_t, eye1_sc, eye2_sc, eye3_sc))

    # ── 4. Marker alignment (uses full events, not trimmed physio) ──
    row.update(marker_alignment(events_path, ses_id))

    # ── Global flag summary ──
    row["flag_any"] = any([
        row.get("flag_low_fs", False),
        row.get("flag_high_data_loss", False),
        row.get("flag_marker_mismatch", False),
        row.get("flag_low_interocular_r", False),
        row.get("flag_sample_count_mismatch", False),
    ])

    return row


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Eye-tracking QC pipeline v2 for Tobii Pro Glasses 3 / BIDS v1.11"
    )
    parser.add_argument("--bids_dir", type=Path, default=Path("data/raw_bids"))
    parser.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    parser.add_argument(
        "--out", type=Path,
        default=Path("01_audit_data_quality/eyetracking/qc_report.csv"),
    )
    args = parser.parse_args()

    if not args.bids_dir.exists():
        log.error("BIDS directory not found: %s", args.bids_dir)
        sys.exit(1)

    raw_dir = args.raw_dir if args.raw_dir.exists() else None
    if raw_dir is None:
        log.warning("Raw directory %s not found – skipping temporal checks.", args.raw_dir)

    participants = discover_participants(args.bids_dir)
    if not participants:
        log.error("No sub-*/ses-*/eeg/ directories found under %s", args.bids_dir)
        sys.exit(1)

    log.info("Found %d session(s).", len(participants))

    rows = []
    for sub_id, ses_id, eeg_dir in participants:
        try:
            rows.append(process_session(sub_id, ses_id, eeg_dir, raw_dir))
        except Exception as e:
            log.error("FAILED %s/%s: %s", sub_id, ses_id, e, exc_info=True)
            rows.append({"subject": sub_id, "session": ses_id, "error": str(e)})

    report = pd.DataFrame(rows)

    # Column ordering
    id_cols = ["subject", "session"]
    flag_cols = sorted([c for c in report.columns if c.startswith("flag_")])
    other_cols = [c for c in report.columns if c not in id_cols + flag_cols]
    report = report[id_cols + flag_cols + other_cols]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(args.out, index=False)
    log.info("QC report → %s  (%d rows × %d cols)", args.out, *report.shape)

    n_flagged = int(report["flag_any"].sum()) if "flag_any" in report.columns else 0
    log.info("Summary: %d/%d sessions flagged.", n_flagged, len(report))
    for fc in flag_cols:
        if fc in report.columns and fc != "flag_any":
            log.info("  %-30s %d", fc, int(report[fc].sum()))


if __name__ == "__main__":
    main()