"""
features_et.py — Eye-tracking features on two time scales.
===========================================================================
FAST, one row per 4 s window (12):
  Pupillometry (6): pupil_mean, pupil_std, pupil_range, pupil_slope,
                    pupil_mean_abs_deriv, pupil_lr_asymmetry
  Fixations (3):    fix_count, fix_mean_dur, fix_dispersion
  Gaze (1):         gaze_path_length
  Occurrence (2):   sacc_present, blink_present

SLOW, one row per block (8):
  Rates (3):        sacc_rate, blink_rate, fix_rate      (events per minute)
  Conditional (3):  sacc_mean_amp, sacc_mean_peak_vel, blink_mean_dur
  Derived (1):      fix_time_ratio    (fraction of block time in fixation)
  Gaze (1):         gaze_entropy_stationary

Why the split
-------------
Saccades and blinks are sparse counting processes.  At the old 3 s window
47.5% of windows contained no saccade and 53.3% no blink, so
``sacc_mean_amp``, ``sacc_mean_peak_vel``, ``blink_mean_dur`` and
``fix_sacc_ratio`` were NaN in about half the rows -- and the missingness
itself carried more label signal than the imputed value (ANOVA F = 18.6 for
the is-NaN indicator against 0.3-8.0 for the value).  Over a ~56 s block a
subject makes ~18 saccades and ~14 blinks, so rates and conditional means are
well defined everywhere.  Fixations are dense enough (~2/s) to stay fast.
See AUDIT.md H7, H15.

Removed
-------
``pupil_cv``  -- std/|mean| on a signal that is baseline-corrected to zero is
    not a coefficient of variation.  26.5% of windows had |mean| < 0.1 and
    returned NaN purely because the block-relative pupil happened to sit near
    its own baseline.  ``pupil_std`` is the meaningful dispersion measure for
    a difference score.  (AUDIT.md I6)
``gaze_entropy_transition`` -- 10,000 transition states estimated from at most
    150 samples.  Almost every transition was unique, so the statistic was
    essentially log2(n valid samples): it measured data availability and gaze
    speed, not scanning strategy (rho = +0.66 with gaze_path_length).
    (AUDIT.md I3)
``fix_sacc_ratio`` -- undefined whenever no saccade occurred.  Replaced by
    ``fix_time_ratio``, the fraction of block time spent in fixation, which is
    defined for every block and is what the name suggests.

``gaze_entropy_stationary`` moves to the block scale and uses FIXED bin edges
in degrees of visual angle.  Previously the edges came from each session's own
gaze range, so a per-window feature depended on data from every other block in
that session.  (AUDIT.md I3)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from config_step03 import (
    ET_FS, ENTROPY_GRID_BINS, GAZE_ENTROPY_RANGE_DEG, SLOW_MIN_DURATION_S,
)

log = logging.getLogger(__name__)
DT = 1.0 / ET_FS

FAST_PUPIL_KEYS = ("pupil_mean", "pupil_std", "pupil_range",
                   "pupil_mean_abs_deriv", "pupil_slope", "pupil_lr_asymmetry")
FAST_KEYS = list(FAST_PUPIL_KEYS) + [
    "fix_count", "fix_mean_dur", "fix_dispersion",
    "gaze_path_length", "sacc_present", "blink_present",
]
SLOW_KEYS = ["sacc_rate", "blink_rate", "fix_rate",
             "sacc_mean_amp", "sacc_mean_peak_vel", "blink_mean_dur",
             "fix_time_ratio", "gaze_entropy_stationary"]


# ──────────────────────────────────────────────────────────────────────────
# Fast features (per window)
# ──────────────────────────────────────────────────────────────────────────

def pupil_features(pupil_win):
    """Pupillometry over one window.

    ``pupil_mean`` is the mean of an upstream signal that is baseline-corrected
    per block (Step 02 subtracts the mean of the first 0.5 s of the block), so
    it is a block-relative deviation, not an absolute diameter.
    """
    pm = pupil_win["pupil_mean"].dropna().to_numpy()
    if len(pm) < 2:
        return {k: np.nan for k in FAST_PUPIL_KEYS}

    slope = np.nan
    if "timestamp" in pupil_win.columns:
        t = pupil_win["timestamp"].to_numpy(dtype=float)
        raw = pupil_win["pupil_mean"].to_numpy(dtype=float)
        ok = ~(np.isnan(raw) | np.isnan(t))
        if ok.sum() >= 2 and np.ptp(t[ok]) > 0:
            slope = float(np.polyfit(t[ok], raw[ok], 1)[0])

    asym = np.nan
    if {"pupil_left", "pupil_right"}.issubset(pupil_win.columns):
        pl = pupil_win["pupil_left"].to_numpy(dtype=float)
        pr = pupil_win["pupil_right"].to_numpy(dtype=float)
        ok = ~(np.isnan(pl) | np.isnan(pr))
        if ok.sum() >= 2:
            asym = float(np.mean(pr[ok] - pl[ok]))

    return {
        "pupil_mean": float(np.mean(pm)),
        "pupil_std": float(np.std(pm, ddof=1)),
        "pupil_range": float(np.max(pm) - np.min(pm)),
        "pupil_mean_abs_deriv": float(np.mean(np.abs(np.diff(pm)))),
        "pupil_slope": slope,
        "pupil_lr_asymmetry": asym,
    }


def fixation_features(fix_win):
    """Fixation count, mean duration and spatial dispersion in one window."""
    n = len(fix_win)
    if n == 0:
        return {"fix_count": 0, "fix_mean_dur": np.nan, "fix_dispersion": np.nan}
    mean_dur = float(fix_win["duration"].mean() * 1000.0)
    disp = np.nan
    if n >= 2 and {"centroid_x", "centroid_y"}.issubset(fix_win.columns):
        cx = fix_win["centroid_x"].dropna().to_numpy()
        cy = fix_win["centroid_y"].dropna().to_numpy()
        if len(cx) >= 2 and len(cy) >= 2:
            disp = float(np.sqrt(np.std(cx, ddof=1) ** 2 + np.std(cy, ddof=1) ** 2))
    return {"fix_count": n, "fix_mean_dur": mean_dur, "fix_dispersion": disp}


def gaze_path_length(gaze_win):
    """Total gaze excursion in one window (degrees)."""
    gx = gaze_win["gaze_x_deg"].to_numpy(dtype=float)
    gy = gaze_win["gaze_y_deg"].to_numpy(dtype=float)
    ok = ~(np.isnan(gx) | np.isnan(gy))
    if ok.sum() < 2:
        return np.nan
    return float(np.sum(np.sqrt(np.diff(gx[ok]) ** 2 + np.diff(gy[ok]) ** 2)))


# ──────────────────────────────────────────────────────────────────────────
# Slow features (per block)
# ──────────────────────────────────────────────────────────────────────────

def _entropy_bins():
    lo, hi = GAZE_ENTROPY_RANGE_DEG
    edges = np.linspace(lo, hi, ENTROPY_GRID_BINS + 1)
    return edges, edges


def gaze_entropy(gaze_block):
    """Stationary gaze entropy over a block, on a fixed spatial grid.

    Fixed edges (degrees of visual angle) make the value comparable across
    blocks, sessions and subjects.  Deriving them from the data would make the
    feature depend on the rest of the session.
    """
    gx = gaze_block["gaze_x_deg"].to_numpy(dtype=float)
    gy = gaze_block["gaze_y_deg"].to_numpy(dtype=float)
    ok = ~(np.isnan(gx) | np.isnan(gy))
    if ok.sum() < 10:
        return np.nan
    xe, ye = _entropy_bins()
    n = ENTROPY_GRID_BINS
    xb = np.clip(np.digitize(gx[ok], xe) - 1, 0, n - 1)
    yb = np.clip(np.digitize(gy[ok], ye) - 1, 0, n - 1)
    counts = np.bincount(xb * n + yb, minlength=n * n).astype(float)
    p = counts[counts > 0] / counts.sum()
    return float(-np.sum(p * np.log2(p)))


def slow_et_features(sacc, blink, fix, gaze, duration_s):
    """Event rates and conditional means over one block."""
    out = {k: np.nan for k in SLOW_KEYS}
    if duration_s is None or duration_s < SLOW_MIN_DURATION_S:
        return out

    per_min = 60.0 / duration_s
    out["sacc_rate"] = float(len(sacc) * per_min)
    out["blink_rate"] = float(len(blink) * per_min)
    out["fix_rate"] = float(len(fix) * per_min)

    if len(sacc) > 0:
        if "amplitude_deg" in sacc.columns:
            out["sacc_mean_amp"] = float(sacc["amplitude_deg"].mean())
        if "peak_velocity_deg_s" in sacc.columns:
            out["sacc_mean_peak_vel"] = float(sacc["peak_velocity_deg_s"].mean())
    if len(blink) > 0 and "duration" in blink.columns:
        out["blink_mean_dur"] = float(blink["duration"].mean() * 1000.0)
    if len(fix) > 0 and "duration" in fix.columns:
        out["fix_time_ratio"] = float(
            min(fix["duration"].sum() / duration_s, 1.0))
    else:
        out["fix_time_ratio"] = 0.0

    if gaze is not None and len(gaze) > 0:
        out["gaze_entropy_stationary"] = gaze_entropy(gaze)
    return out


# ──────────────────────────────────────────────────────────────────────────
# I/O
# ──────────────────────────────────────────────────────────────────────────

def load_et_session(et_dir, prefix):
    """Load the Step 02 eye-tracking streams for a session."""
    et_dir = Path(et_dir)

    def _read(name):
        p = et_dir / f"{prefix}_{name}.tsv"
        return pd.read_csv(p, sep="\t", na_values=["n/a"]) if p.exists() else None

    return {
        "pupil": _read("pupil_clean"),
        "gaze": _read("gaze_clean"),
        "blinks": _read("events_blinks"),
        "fixations": _read("events_fixations"),
        "saccades": _read("events_saccades"),
    }


def _slice_time(df, col, t0, t1):
    if df is None or col not in df.columns:
        return pd.DataFrame()
    return df[(df[col] >= t0) & (df[col] < t1)]


# ──────────────────────────────────────────────────────────────────────────
# Extraction
# ──────────────────────────────────────────────────────────────────────────

def extract_et_features(et_dir, prefix, grid, spans, sub, ses, time_offset=0.0):
    """Fast features per window and slow features per block.

    ``grid`` and ``spans`` are in EEG time; ``time_offset`` converts to ET time.

    Returns (fast DataFrame, slow DataFrame).
    """
    st = load_et_session(et_dir, prefix)
    missing = [k for k, v in st.items() if v is None]
    if missing:
        log.warning("    ET: missing %s — affected features NaN",
                    ", ".join(missing))

    # ---- slow: one row per block -------------------------------------
    slow_rows = []
    for _, b in spans.iterrows():
        t0, t1 = b["span_start"] - time_offset, b["span_end"] - time_offset
        feats = slow_et_features(
            _slice_time(st["saccades"], "onset", t0, t1),
            _slice_time(st["blinks"], "onset", t0, t1),
            _slice_time(st["fixations"], "onset", t0, t1),
            _slice_time(st["gaze"], "timestamp", t0, t1),
            b["duration"],
        )
        slow_rows.append({"sub": sub, "ses": ses,
                          "block_idx": int(b["block_idx"]),
                          "block_level": int(b["block_level"]),
                          **feats})

    # ---- fast: one row per window ------------------------------------
    fast_rows = []
    for _, w in grid.iterrows():
        t0, t1 = w["window_start"] - time_offset, w["window_end"] - time_offset
        feats = {k: np.nan for k in FAST_KEYS}

        pw = _slice_time(st["pupil"], "timestamp", t0, t1)
        if len(pw) > 0:
            feats.update(pupil_features(pw))

        feats.update(fixation_features(_slice_time(st["fixations"], "onset", t0, t1)))

        gw = _slice_time(st["gaze"], "timestamp", t0, t1)
        if len(gw) > 0:
            feats["gaze_path_length"] = gaze_path_length(gw)

        feats["sacc_present"] = float(
            len(_slice_time(st["saccades"], "onset", t0, t1)) > 0)
        feats["blink_present"] = float(
            len(_slice_time(st["blinks"], "onset", t0, t1)) > 0)

        fast_rows.append({
            "sub": sub, "ses": ses,
            "window_id": int(w["window_id"]),
            "window_start": w["window_start"], "window_end": w["window_end"],
            "block_idx": int(w["block_idx"]),
            "block_level": int(w["block_level"]),
            "window_type": w["window_type"],
            **feats,
        })

    return pd.DataFrame(fast_rows), pd.DataFrame(slow_rows)
