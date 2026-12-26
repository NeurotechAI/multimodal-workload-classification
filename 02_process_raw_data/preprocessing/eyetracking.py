"""
eyetracking.py — Eye-tracking signal processing (Tobii Pro Glasses 3).
=======================================================================
Cleaned and event-detected eye-tracking data from 50 Hz LSL recordings.

This module contains the full processing pipeline:
  Step 1  Trim calibration period (before EXPERIMENT_START)
  Step 2  Resample to a regular 50 Hz grid (validity-aware)
  Step 3  Pupil processing  (blink detect → margins → limits → interp →
                             lowpass → per-block baseline)
  Step 4  Gaze processing   (cyclopean direction → az/el → interp → smooth →
                             velocity → artefact rejection)
  Step 5  Event detection   (blinks; fixations via hybrid I-VT/I-DT; saccades)

Block metadata parsing has been moved to preprocessing/blocks.py (shared
across modalities).  This module receives pre-computed block events in
eye-tracking time coordinates.

All signal processing functions are preserved exactly as validated in
process_eyetracking.py v2.
"""

import json
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import interp1d
from scipy.signal import butter, sosfiltfilt, savgol_filter

try:
    from generate_validation_chart import generate_chart
    _HAVE_CHART = True
except Exception:
    _HAVE_CHART = False

from config import TASK

# ──────────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────────

FS_TARGET = 50.0
DT = 1.0 / FS_TARGET

# --- Pupil processing ---
BLINK_MIN_S = 0.100
BLINK_MAX_S = 0.500
BLINK_MARGIN_S = 0.100
BLINK_MERGE_GAP_S = 0.075
PUPIL_MIN_MM = 1.5
PUPIL_MAX_MM = 9.0
MAX_INTERP_GAP_S = 0.500
PUPIL_LP_CUTOFF = 4.0
PUPIL_LP_ORDER = 3
BASELINE_WINDOW_S = 0.500

# --- Gaze processing ---
GAZE_MAX_INTERP_GAP_S = 0.100
SAVGOL_WINDOW_SAMPLES = 5
SAVGOL_POLY_ORDER = 2
VEL_MAX_DEG_S = 1000.0

# --- Event detection: hybrid I-VT / I-DT ---
IVT_VELOCITY_THRESH = 30.0
DISP_MAX_DEG = 1.0
FIX_MIN_DUR_S = 0.100
FIX_MERGE_GAP_S = 0.075
FIX_MAX_DUR_QC_S = 2.0
SACC_MIN_SAMPLES = 2
SACC_MERGE_GAP_SAMPLES = 1
SACC_MIN_AMP_DEG = 1.0

# --- Known column layouts (fallback when no JSON sidecar) ---
EYE12_COLUMNS = [
    "timestamp", "gaze_dir_x", "gaze_dir_y", "pupil_size",
    "gaze_dir_z", "gaze_origin_x", "gaze_origin_y", "gaze_origin_z",
]
EYE3_COLUMNS = [
    "timestamp", "x_coordinate", "y_coordinate",
    "gaze3d_x", "gaze3d_y", "gaze3d_z",
]
_EYE12_RENAME = {
    "x_coordinate": "gaze_dir_x",
    "y_coordinate": "gaze_dir_y",
    "gaze_direction_z": "gaze_dir_z",
}

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────

def load_physio(tsv_path, json_path, recording):
    """Load a BIDS _physio.tsv(.gz) with optional JSON sidecar."""
    meta = {}
    columns = None
    if json_path is not None and json_path.exists():
        with open(json_path) as f:
            meta = json.load(f)
        columns = meta.get("Columns")

    if columns is None:
        ncols = pd.read_csv(tsv_path, sep="\t", header=None, nrows=1).shape[1]
        if recording in ("eye1", "eye2") and ncols == len(EYE12_COLUMNS):
            columns = EYE12_COLUMNS
        elif recording == "eye3" and ncols == len(EYE3_COLUMNS):
            columns = EYE3_COLUMNS
        else:
            raise ValueError(
                f"No JSON sidecar and unexpected column count "
                f"({ncols}) for {recording}: {tsv_path}"
            )
        log.warning(f"    {recording}: no JSON sidecar — using inferred columns")

    df = pd.read_csv(
        tsv_path, sep="\t", header=None, names=columns,
        na_values=["n/a", ""], dtype={c: np.float64 for c in columns},
    )
    df.rename(columns=_EYE12_RENAME, inplace=True)
    return df, meta


def load_events(events_path):
    return pd.read_csv(events_path, sep="\t", encoding="utf-8-sig")


# ──────────────────────────────────────────────────────────────────────────
# Step 1 — Trim calibration period
# ──────────────────────────────────────────────────────────────────────────

def get_trim_time_et(events, start_time, marker="EXPERIMENT_START"):
    mask = events["trial_type"].astype(str).str.contains(marker, na=False)
    if mask.sum() == 0:
        raise ValueError(f"No {marker} marker found in events")
    onset_eeg = events.loc[mask, "onset"].iloc[0]
    return onset_eeg - start_time


def trim_before_experiment(df, t_start):
    return df.loc[df["timestamp"] >= t_start].copy().reset_index(drop=True)


# ──────────────────────────────────────────────────────────────────────────
# Step 2 — Resample to a regular 50 Hz grid (validity-aware)
# ──────────────────────────────────────────────────────────────────────────

def resample_to_regular(df, fs=FS_TARGET):
    """Interpolate onto an exactly-regular grid at fs.

    Symmetric NaN propagation: a grid point is kept only if it lies closer
    to a valid original sample than to a missing one.
    """
    t_orig = df["timestamp"].values
    t0, t1 = t_orig[0], t_orig[-1]
    n = int(np.floor((t1 - t0) * fs)) + 1
    t_reg = t0 + np.arange(n) * (1.0 / fs)

    out = {"timestamp": t_reg}
    for col in df.columns:
        if col == "timestamp":
            continue
        v = df[col].values
        valid = ~np.isnan(v)
        if valid.sum() < 2:
            out[col] = np.full(n, np.nan)
            continue
        f = interp1d(t_orig[valid], v[valid], kind="linear",
                     bounds_error=False, fill_value=np.nan)
        res = f(t_reg)
        ind = interp1d(t_orig, valid.astype(float), kind="linear",
                       bounds_error=False, fill_value=0.0)(t_reg)
        res[ind < 0.5] = np.nan
        out[col] = res
    return pd.DataFrame(out)


# ──────────────────────────────────────────────────────────────────────────
# Generic gap utilities
# ──────────────────────────────────────────────────────────────────────────

def _nan_runs(mask):
    """Return (start, end_exclusive) index pairs of contiguous True runs."""
    d = np.diff(mask.astype(int))
    starts = list(np.where(d == 1)[0] + 1)
    ends = list(np.where(d == -1)[0] + 1)
    if mask[0]:
        starts = [0] + starts
    if mask[-1]:
        ends = ends + [len(mask)]
    return list(zip(starts, ends))


def interpolate_gaps(signal, timestamps, max_gap_s):
    """Linearly interpolate NaN gaps ≤ max_gap_s; longer gaps stay NaN."""
    s = signal.copy()
    isn = np.isnan(s)
    if not isn.any():
        return s
    for gs, ge in _nan_runs(isn):
        gap_s = (ge - gs) * DT
        if gap_s > max_gap_s:
            continue
        li = gs - 1 if gs > 0 and not np.isnan(s[gs - 1]) else None
        ri = ge if ge < len(s) and not np.isnan(s[ge]) else None
        if li is not None and ri is not None:
            tL, tR = timestamps[li], timestamps[ri]
            s[gs:ge] = s[li] + (s[ri] - s[li]) * (timestamps[gs:ge] - tL) / (tR - tL)
        elif li is not None:
            s[gs:ge] = s[li]
        elif ri is not None:
            s[gs:ge] = s[ri]
    return s


def _valid_segments(is_valid):
    """(start, end_exclusive) index pairs of contiguous True runs."""
    return _nan_runs(is_valid)


# ──────────────────────────────────────────────────────────────────────────
# Step 3 — Pupil processing
# ──────────────────────────────────────────────────────────────────────────

def detect_blinks(pupil, fs=FS_TARGET):
    """Blinks = contiguous NaN gaps of BLINK_MIN_S..BLINK_MAX_S.

    Nearby blinks (≤ BLINK_MERGE_GAP_S) are merged.  Merged blinks
    exceeding BLINK_MAX_S are reclassified as track loss.
    """
    isn = np.isnan(pupil)
    lo = int(round(BLINK_MIN_S * fs))
    hi = int(round(BLINK_MAX_S * fs))
    blinks = [(gs, ge - 1) for gs, ge in _nan_runs(isn) if lo <= (ge - gs) <= hi]

    merge_gap = int(round(BLINK_MERGE_GAP_S * fs))
    merged = []
    for s, e in blinks:
        if merged and (s - merged[-1][1]) <= merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))

    final = [(s, e) for s, e in merged if (e - s + 1) <= hi]
    n_merged = len(blinks) - len(merged)
    n_dropped = len(merged) - len(final)
    if n_merged:
        log.debug(
            f"    Blink merge: {len(blinks)} raw → {len(merged)} "
            f"({n_merged} merged, {n_dropped} reclassified as track loss)"
        )
    return final


def blinks_to_table(blinks, timestamps):
    """Duration is sample-counted: N samples → N×dt."""
    if not blinks:
        return pd.DataFrame(columns=["onset", "offset", "duration"])
    rows = []
    for s, e in blinks:
        n = e - s + 1
        rows.append({"onset": timestamps[s], "offset": timestamps[e],
                      "duration": n * DT})
    return pd.DataFrame(rows)


def extend_blink_margins(pupil, blinks, fs=FS_TARGET):
    p = pupil.copy()
    m = int(round(BLINK_MARGIN_S * fs))
    n = len(p)
    for s, e in blinks:
        p[max(0, s - m):min(n, e + m + 1)] = np.nan
    return p


def apply_pupil_limits(pupil):
    p = pupil.copy()
    p[(p < PUPIL_MIN_MM) | (p > PUPIL_MAX_MM)] = np.nan
    return p


def lowpass_filter(signal, fs=FS_TARGET, cutoff=PUPIL_LP_CUTOFF, order=PUPIL_LP_ORDER):
    """Zero-phase Butterworth lowpass, per contiguous valid segment."""
    sos = butter(order, cutoff, btype="low", fs=fs, output="sos")
    out = signal.copy()
    isv = ~np.isnan(signal)
    if not isv.any():
        return out
    min_len = 3 * (2 * order) + 1
    for ss, se in _valid_segments(isv):
        if (se - ss) >= min_len:
            out[ss:se] = sosfiltfilt(sos, signal[ss:se])
    return out


def baseline_correct(pupil, timestamps, block_events, baseline_s=BASELINE_WINDOW_S):
    """Subtractive per-block baseline = mean pupil in first baseline_s after start."""
    p = pupil.copy()
    for b0, b1, _ in block_events:
        blk = (timestamps >= b0) & (timestamps <= b1)
        if not blk.any():
            continue
        bl = (timestamps >= b0) & (timestamps < b0 + baseline_s)
        vals = p[bl]
        vals = vals[~np.isnan(vals)]
        if len(vals):
            p[blk] -= np.mean(vals)
        else:
            log.warning(f"  No valid pupil in baseline window at t={b0:.1f}s")
    return p


def _merge_blink_lists(a, b):
    if not a:
        return b
    if not b:
        return a
    allb = sorted(a + b, key=lambda x: x[0])
    out = [allb[0]]
    for s, e in allb[1:]:
        ps, pe = out[-1]
        if s <= pe + 1:
            out[-1] = (ps, max(pe, e))
        else:
            out.append((s, e))
    return out


def process_pupil(eye1, eye2, block_events):
    ts = eye1["timestamp"].values
    pl = eye1["pupil_size"].values.copy()
    pr = (eye2["pupil_size"].values.copy()
          if (eye2 is not None and "pupil_size" in eye2.columns)
          else None)

    # 3a. blink detection on raw (NaN-containing) pupil
    bl = detect_blinks(pl)
    if pr is not None:
        bl = _merge_blink_lists(bl, detect_blinks(pr))
    blink_table = blinks_to_table(bl, ts)
    log.info(f"    Blinks detected: {len(bl)}")

    # 3b. margins
    pl = extend_blink_margins(pl, bl)
    if pr is not None:
        pr = extend_blink_margins(pr, bl)
    # 3c. limits
    pl = apply_pupil_limits(pl)
    if pr is not None:
        pr = apply_pupil_limits(pr)
    # 3d. interpolate ≤500 ms
    pl = interpolate_gaps(pl, ts, MAX_INTERP_GAP_S)
    if pr is not None:
        pr = interpolate_gaps(pr, ts, MAX_INTERP_GAP_S)
    # 3e. >500 ms stays NaN
    # 3f. lowpass
    pl = lowpass_filter(pl)
    if pr is not None:
        pr = lowpass_filter(pr)
    # 3g. per-block baseline (on monocular signals first)
    pl = baseline_correct(pl, ts, block_events)
    if pr is not None:
        pr = baseline_correct(pr, ts, block_events)

    # Mean AFTER baseline correction
    if pr is not None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            pmean = np.nanmean(np.stack([pl, pr]), axis=0)
    else:
        pmean = pl.copy()

    return pd.DataFrame({
        "timestamp": ts, "pupil_left": pl,
        "pupil_right": pr if pr is not None else np.nan,
        "pupil_mean": pmean,
    }), blink_table


# ──────────────────────────────────────────────────────────────────────────
# Step 4 — Gaze processing (3D direction based)
# ──────────────────────────────────────────────────────────────────────────

def _normalize_rows(v):
    n = np.sqrt(np.nansum(v ** 2, axis=1, keepdims=True))
    n[n == 0] = np.nan
    return v / n


def cyclopean_direction(eye1, eye2):
    """Mean of normalised L/R direction vectors, renormalised."""
    L = _normalize_rows(
        eye1[["gaze_dir_x", "gaze_dir_y", "gaze_dir_z"]].values.astype(float)
    )
    if eye2 is not None and "gaze_dir_x" in eye2.columns:
        R = _normalize_rows(
            eye2[["gaze_dir_x", "gaze_dir_y", "gaze_dir_z"]].values.astype(float)
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            cyc = np.nanmean(np.stack([L, R]), axis=0)
    else:
        cyc = L
    return _normalize_rows(cyc)


def direction_to_azel(d):
    dx, dy, dz = d[:, 0], d[:, 1], d[:, 2]
    az = np.degrees(np.arctan2(dx, dz))
    el = np.degrees(np.arctan2(dy, np.sqrt(dx ** 2 + dz ** 2)))
    return az, el


def azel_to_unit(az, el):
    a, e = np.radians(az), np.radians(el)
    ce = np.cos(e)
    return np.stack([ce * np.sin(a), np.sin(e), ce * np.cos(a)], axis=1)


def angular_velocity_from_units(u, fs=FS_TARGET):
    """Great-circle angle between consecutive unit vectors → deg/s."""
    a, b = u[:-1], u[1:]
    dot = np.sum(a * b, axis=1)
    crs = np.sqrt(np.sum(np.cross(a, b) ** 2, axis=1))
    theta = np.degrees(np.arctan2(crs, dot))
    return np.concatenate([[0.0], theta * fs])


def _smooth_valid_segments(signal, window, poly):
    out = signal.copy()
    isv = ~np.isnan(signal)
    if not isv.any():
        return out
    for ss, se in _valid_segments(isv):
        seg = se - ss
        if seg >= window:
            w = window if window % 2 == 1 else window - 1
            w = min(w, seg if seg % 2 == 1 else seg - 1)
            if w >= 3 and w > poly:
                out[ss:se] = savgol_filter(signal[ss:se], w, poly)
    return out


def process_gaze(eye1, eye2):
    ts = eye1["timestamp"].values
    cyc = cyclopean_direction(eye1, eye2)
    az, el = direction_to_azel(cyc)

    az = interpolate_gaps(az, ts, GAZE_MAX_INTERP_GAP_S)
    el = interpolate_gaps(el, ts, GAZE_MAX_INTERP_GAP_S)
    az = _smooth_valid_segments(az, SAVGOL_WINDOW_SAMPLES, SAVGOL_POLY_ORDER)
    el = _smooth_valid_segments(el, SAVGOL_WINDOW_SAMPLES, SAVGOL_POLY_ORDER)

    u = azel_to_unit(az, el)
    vel = angular_velocity_from_units(u)

    nanm = np.isnan(az) | np.isnan(el)
    vel[nanm] = np.nan
    vel[np.concatenate([[False], nanm[:-1]])] = np.nan

    glitch = vel > VEL_MAX_DEG_S
    glitch[np.isnan(vel)] = False
    n_glitch = int(np.sum(glitch))
    az[glitch] = np.nan
    el[glitch] = np.nan
    vel[glitch] = np.nan
    vel[np.concatenate([[False], glitch[:-1]])] = np.nan
    if n_glitch:
        log.info(f"    Rejected {n_glitch} glitch samples (>{VEL_MAX_DEG_S:.0f} deg/s)")

    return pd.DataFrame({
        "timestamp": ts, "gaze_x_deg": az,
        "gaze_y_deg": el, "velocity_deg_s": vel,
    })


# ──────────────────────────────────────────────────────────────────────────
# Step 5 — Event detection
# ──────────────────────────────────────────────────────────────────────────

def _idt_split(idx, az, el, disp_max=DISP_MAX_DEG):
    """I-DT within one contiguous low-velocity run."""
    fixes = []
    i = 0
    n = len(idx)
    while i < n:
        mnx = mxx = az[idx[i]]
        mny = mxy = el[idx[i]]
        j = i
        while j + 1 < n:
            k = idx[j + 1]
            nmnx, nmxx = min(mnx, az[k]), max(mxx, az[k])
            nmny, nmxy = min(mny, el[k]), max(mxy, el[k])
            disp = (nmxx - nmnx) + (nmxy - nmny)
            if disp <= disp_max:
                mnx, mxx, mny, mxy = nmnx, nmxx, nmny, nmxy
                j += 1
            else:
                break
        fixes.append((idx[i], idx[j]))
        i = j + 1
    return fixes


def detect_fixations(gaze, blink_events):
    """Hybrid I-VT → I-DT fixation detector."""
    ts = gaze["timestamp"].values
    vel = gaze["velocity_deg_s"].values
    az = gaze["gaze_x_deg"].values
    el = gaze["gaze_y_deg"].values

    quiet = vel < IVT_VELOCITY_THRESH
    quiet[np.isnan(vel)] = False
    quiet[np.isnan(az) | np.isnan(el)] = False
    for _, b in blink_events.iterrows():
        quiet[(ts >= b.onset - BLINK_MARGIN_S) & (ts <= b.offset + BLINK_MARGIN_S)] = False

    raw = []
    for rs, re in _valid_segments(quiet):
        idx = np.arange(rs, re)
        for s, e in _idt_split(idx, az, el):
            raw.append({"_s": s, "_e": e})

    fixes = []
    for f in raw:
        s, e = f["_s"], f["_e"]
        n = e - s + 1
        dur = n * DT
        if dur < FIX_MIN_DUR_S:
            continue
        gx, gy = az[s:e + 1], el[s:e + 1]
        m = ~(np.isnan(gx) | np.isnan(gy))
        cx = np.mean(gx[m]) if m.any() else np.nan
        cy = np.mean(gy[m]) if m.any() else np.nan
        disp = (
            (np.nanmax(gx) - np.nanmin(gx)) + (np.nanmax(gy) - np.nanmin(gy))
            if m.any() else np.nan
        )
        fixes.append({
            "onset": ts[s], "offset": ts[e], "duration": dur,
            "centroid_x": cx, "centroid_y": cy, "dispersion_deg": disp,
            "_s": s, "_e": e,
        })

    merged = _merge_fixations(fixes, az, el)
    for m in merged:
        m.pop("_s", None)
        m.pop("_e", None)

    n_long = sum(1 for m in merged if m["duration"] > FIX_MAX_DUR_QC_S)
    if n_long:
        log.warning(f"    QC: {n_long} fixation(s) > {FIX_MAX_DUR_QC_S}s — inspect")

    if not merged:
        return pd.DataFrame(columns=[
            "onset", "offset", "duration",
            "centroid_x", "centroid_y", "dispersion_deg",
        ])
    return pd.DataFrame(merged)


def _merge_fixations(fixes, az, el):
    """Spatial-AND-temporal merge gated on combined dispersion."""
    if len(fixes) <= 1:
        return fixes
    out = [fixes[0]]
    for f in fixes[1:]:
        p = out[-1]
        gap = f["onset"] - p["offset"]
        s, e = p["_s"], f["_e"]
        gx, gy = az[s:e + 1], el[s:e + 1]
        m = ~(np.isnan(gx) | np.isnan(gy))
        comb_disp = (
            (np.nanmax(gx) - np.nanmin(gx)) + (np.nanmax(gy) - np.nanmin(gy))
            if m.any() else np.inf
        )
        if gap < FIX_MERGE_GAP_S and comb_disp <= DISP_MAX_DEG:
            out[-1] = {
                "onset": p["onset"], "offset": f["offset"],
                "duration": (e - s + 1) * DT,
                "centroid_x": np.mean(gx[m]) if m.any() else np.nan,
                "centroid_y": np.mean(gy[m]) if m.any() else np.nan,
                "dispersion_deg": (
                    (np.nanmax(gx) - np.nanmin(gx)) + (np.nanmax(gy) - np.nanmin(gy))
                    if m.any() else np.nan
                ),
                "_s": s, "_e": e,
            }
        else:
            out.append(f)
    return out


def detect_saccades(gaze, fixation_events, blink_events):
    ts = gaze["timestamp"].values
    vel = gaze["velocity_deg_s"].values
    az = gaze["gaze_x_deg"].values
    el = gaze["gaze_y_deg"].values

    hot = vel >= IVT_VELOCITY_THRESH
    hot[np.isnan(vel)] = False
    for _, f in fixation_events.iterrows():
        hot[(ts >= f.onset) & (ts <= f.offset)] = False
    for _, b in blink_events.iterrows():
        hot[(ts >= b.onset - BLINK_MARGIN_S) & (ts <= b.offset + BLINK_MARGIN_S)] = False

    runs = _valid_segments(hot)
    merged_runs = []
    for s, e in runs:
        if merged_runs and (s - merged_runs[-1][1]) <= SACC_MERGE_GAP_SAMPLES:
            merged_runs[-1] = (merged_runs[-1][0], e)
        else:
            merged_runs.append((s, e))

    saccs = []
    for s, e in merged_runs:
        if (e - s) < SACC_MIN_SAMPLES:
            continue
        onset, offset = ts[s], ts[e - 1]
        dur = (e - s) * DT
        gx0, gy0, gx1, gy1 = az[s], el[s], az[e - 1], el[e - 1]
        if np.any(np.isnan([gx0, gy0, gx1, gy1])):
            amp = np.nan
        else:
            u0 = azel_to_unit(np.array([gx0]), np.array([gy0]))[0]
            u1 = azel_to_unit(np.array([gx1]), np.array([gy1]))[0]
            amp = np.degrees(np.arctan2(
                np.linalg.norm(np.cross(u0, u1)), np.dot(u0, u1),
            ))
        if not np.isnan(amp) and amp < SACC_MIN_AMP_DEG:
            continue
        seg = vel[s:e]
        pv = np.nanmax(seg) if not np.all(np.isnan(seg)) else np.nan
        saccs.append({
            "onset": onset, "offset": offset, "duration": dur,
            "amplitude_deg": amp, "peak_velocity_deg_s": pv,
        })

    if not saccs:
        return pd.DataFrame(columns=[
            "onset", "offset", "duration",
            "amplitude_deg", "peak_velocity_deg_s",
        ])
    return pd.DataFrame(saccs)


# ──────────────────────────────────────────────────────────────────────────
# File-finding helpers
# ──────────────────────────────────────────────────────────────────────────

def _find(eeg_dir, prefix, recording, ext):
    """Find a physio file allowing variant naming conventions."""
    cands = (
        list(eeg_dir.glob(f"{prefix}_recording-{recording}_physio.{ext}"))
        + list(eeg_dir.glob(
            f"{prefix}_recording-{recording}_physio_{ext.replace('.', '_')}"))
        + list(eeg_dir.glob(
            f"{prefix}_recording-{recording}_physio*{ext.split('.')[-1]}"))
    )
    return cands[0] if cands else None


# ──────────────────────────────────────────────────────────────────────────
# Per-session driver
# ──────────────────────────────────────────────────────────────────────────

def preprocess_et_session(sub_id, ses_id, bids_root, output_root, block_events,
                          generate_charts=True, trim_marker="EXPERIMENT_START"):
    """Process one eye-tracking session.

    Parameters
    ----------
    sub_id, ses_id : str
    bids_root   : Path
    output_root : Path
    block_events : list of (onset_et, offset_et, level) — in ET time coords,
                   produced by blocks.nback_blocks_for_et()
    generate_charts : bool
    trim_marker : str

    Returns
    -------
    dict with status and summary info.
    """
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"

    eeg_dir = Path(bids_root) / participant / session / "eeg"
    log.info(f"  ET: processing {participant} / {session}")

    def load_stream(rec, required=True):
        tsv = _find(eeg_dir, prefix, rec, "tsv.gz")
        if tsv is None:
            if required:
                raise FileNotFoundError(f"Missing {rec} physio in {eeg_dir}")
            return None, {}
        jsn = eeg_dir / f"{prefix}_recording-{rec}_physio.json"
        df, meta = load_physio(tsv, jsn if jsn.exists() else None, rec)
        return df, meta

    eye1, meta1 = load_stream("eye1", required=True)
    start_time = float(meta1.get("StartTime", 0.0))
    log.info(f"    Eye1: {len(eye1)} samples, StartTime={start_time:.4f}")
    eye2, _ = load_stream("eye2", required=False)
    if eye2 is None:
        log.warning("    Eye2 missing — left eye only for pupil")
    eye3, _ = load_stream("eye3", required=True)

    events_tsv = eeg_dir / f"{prefix}_events.tsv"
    events = load_events(events_tsv)
    log.info(f"    Events: {len(events)} rows")

    # Step 1 — trim
    t_exp = get_trim_time_et(events, start_time, trim_marker)
    log.info(f"    Step 1 — {trim_marker} at ET {t_exp:.2f}s")
    eye1 = trim_before_experiment(eye1, t_exp)
    if eye2 is not None:
        eye2 = trim_before_experiment(eye2, t_exp)
    eye3 = trim_before_experiment(eye3, t_exp)

    # Step 2 — resample
    log.info("    Step 2 — resample to 50 Hz")
    eye1 = resample_to_regular(eye1)
    if eye2 is not None:
        eye2 = resample_to_regular(eye2)
    eye3 = resample_to_regular(eye3)

    raw_pupil_snap = eye1["pupil_size"].values.copy() if generate_charts else None
    if generate_charts:
        cyc0 = cyclopean_direction(eye1, eye2)
        raw_az_snap, _ = direction_to_azel(cyc0)

    log.info(f"    Blocks (from shared metadata): {len(block_events)}")

    # Step 3 — pupil
    log.info("    Step 3 — pupil")
    pupil_clean, blink_events = process_pupil(eye1, eye2, block_events)

    # Step 4 — gaze
    log.info("    Step 4 — gaze (3D direction)")
    gaze_clean = process_gaze(eye1, eye2)

    # Step 5 — events
    log.info("    Step 5 — event detection")
    fixation_events = detect_fixations(gaze_clean, blink_events)
    saccade_events = detect_saccades(gaze_clean, fixation_events, blink_events)
    log.info(f"      Fixations: {len(fixation_events)} | Saccades: {len(saccade_events)}")

    # Save
    out_dir = Path(output_root) / participant / session / "eyetracking"
    out_dir.mkdir(parents=True, exist_ok=True)
    op = f"{participant}_{session}_{TASK}"

    pupil_clean.to_csv(
        out_dir / f"{op}_pupil_clean.tsv",
        sep="\t", index=False, float_format="%.4f", na_rep="n/a",
    )
    gaze_clean.to_csv(
        out_dir / f"{op}_gaze_clean.tsv",
        sep="\t", index=False, float_format="%.4f", na_rep="n/a",
    )
    blink_events.to_csv(
        out_dir / f"{op}_events_blinks.tsv",
        sep="\t", index=False, float_format="%.4f",
    )
    fixation_events.to_csv(
        out_dir / f"{op}_events_fixations.tsv",
        sep="\t", index=False, float_format="%.4f",
    )
    saccade_events.to_csv(
        out_dir / f"{op}_events_saccades.tsv",
        sep="\t", index=False, float_format="%.4f",
    )
    log.info(f"    Saved → {out_dir}")

    if generate_charts and _HAVE_CHART:
        chart_dir = Path(output_root) / "charts"
        generate_chart(
            timestamps=pupil_clean["timestamp"].values,
            raw_pupil=raw_pupil_snap,
            clean_pupil=pupil_clean["pupil_left"].values,
            raw_gaze_x_deg=raw_az_snap,
            clean_gaze_x_deg=gaze_clean["gaze_x_deg"].values,
            velocity=gaze_clean["velocity_deg_s"].values,
            blink_events=blink_events,
            fixation_events=fixation_events,
            saccade_events=saccade_events,
            block_events=block_events,
            output_path=chart_dir / f"{op}_validation.html",
            title=f"{participant} / {session}",
        )

    n = len(pupil_clean)
    return {
        "modality": "eyetracking",
        "sub": sub_id,
        "ses": ses_id,
        "status": "ok",
        "n_samples": n,
        "n_blocks": len(block_events),
        "n_blinks": len(blink_events),
        "n_fixations": len(fixation_events),
        "n_saccades": len(saccade_events),
        "pupil_valid_pct": round(
            100.0 * pupil_clean["pupil_mean"].notna().sum() / n, 1
        ) if n else 0,
        "gaze_valid_pct": round(
            100.0 * gaze_clean["velocity_deg_s"].notna().sum() / n, 1
        ) if n else 0,
    }
