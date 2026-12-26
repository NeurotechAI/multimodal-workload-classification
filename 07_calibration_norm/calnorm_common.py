"""
calnorm_common.py — Shared helpers for the calibration-normalisation test.
==========================================================================
Imports the existing Step 02 / Step 03 modules WITHOUT modifying them (only
sys.path is extended), lists the sessions that the current feature matrix
contains, and locates the resting calibration of each session.
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from config_calnorm import (
    ROOT, BIDS_ROOT, FEATURES_TSV,
    CAL_START_MARKER, CAL_END_MARKER, ALLOW_START_RECONSTRUCTION,
)

# Existing pipeline code is imported, never edited.
for _d in (ROOT / "02_process_raw_data", ROOT / "03_feature_extraction"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

TASK = "task-nback"

log = logging.getLogger("calnorm")


def setup_logging():
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(message)s",
                        datefmt="%H:%M:%S")


def prefix(sub, ses):
    return f"sub-{sub}_ses-{ses}_{TASK}"


def sessions_in_features():
    """(sub, ses) pairs present in the current feature matrix, e.g. ('01', 'neutral').

    The calibration test is run on exactly the sessions the classification
    already uses, so exclusions stay those of the main pipeline.
    """
    df = pd.read_csv(FEATURES_TSV, sep="\t", usecols=["sub", "ses"],
                     dtype={"sub": str, "ses": str})
    df["sub"] = df["sub"].str.zfill(2)
    pairs = df.drop_duplicates().sort_values(["sub", "ses"])
    return [tuple(x) for x in pairs.itertuples(index=False)]


def physio_start_time(sub, ses, recording):
    """StartTime of a physio stream relative to the EEG clock (BIDS sidecar)."""
    jsn = (BIDS_ROOT / f"sub-{sub}" / f"ses-{ses}" / "eeg"
           / f"{prefix(sub, ses)}_recording-{recording}_physio.json")
    if jsn.exists():
        with open(jsn) as f:
            return float(json.load(f).get("StartTime", 0.0))
    return 0.0


def _events(sub, ses):
    p = BIDS_ROOT / f"sub-{sub}" / f"ses-{ses}" / "eeg" / f"{prefix(sub, ses)}_events.tsv"
    return pd.read_csv(p, sep="\t", encoding="utf-8-sig")


def _marker_onset(ev, marker):
    m = ev["trial_type"].astype(str).str.lower().str.contains(marker.lower(), na=False)
    return float(ev.loc[m, "onset"].iloc[0]) if m.any() else np.nan


def calibration_table(pairs):
    """Calibration start/end (EEG clock, s) for every session.

    Returns DataFrame [sub, ses, cal_start, cal_end, cal_duration,
    start_reconstructed, has_calibration] for the requested pairs.  The typical
    duration used to reconstruct a lost start marker is always computed over
    all sessions of the feature matrix, so it does not depend on --sub/--ses.
    """
    wanted = list(pairs)
    pairs = sorted(set(sessions_in_features()) | set(wanted))
    rows = []
    for sub, ses in pairs:
        ev = _events(sub, ses)
        rows.append({"sub": sub, "ses": ses,
                     "cal_start": _marker_onset(ev, CAL_START_MARKER),
                     "cal_end": _marker_onset(ev, CAL_END_MARKER)})
    t = pd.DataFrame(rows)
    t["cal_duration"] = t["cal_end"] - t["cal_start"]
    t["start_reconstructed"] = False

    # Lost start marker: start = end - median duration of that session type.
    typical = t.dropna(subset=["cal_duration"]).groupby("ses")["cal_duration"].median()
    miss = t["cal_start"].isna() & t["cal_end"].notna()
    if ALLOW_START_RECONSTRUCTION and miss.any():
        for i in t.index[miss]:
            d = typical.get(t.at[i, "ses"], np.nan)
            if np.isfinite(d) and t.at[i, "cal_end"] - d >= 0:
                t.at[i, "cal_start"] = t.at[i, "cal_end"] - d
                t.at[i, "cal_duration"] = d
                t.at[i, "start_reconstructed"] = True
                log.warning(f"  sub-{t.at[i, 'sub']}/ses-{t.at[i, 'ses']}: calibration "
                            f"start marker missing -> reconstructed as end - {d:.2f} s")
    t["has_calibration"] = t["cal_start"].notna() & t["cal_end"].notna()
    t = t.set_index(["sub", "ses"]).loc[wanted].reset_index()
    for _, r in t[~t["has_calibration"]].iterrows():
        log.warning(f"  sub-{r['sub']}/ses-{r['ses']}: no usable calibration markers")
    return t


def pseudo_blocks(cal_start, segments):
    """Calibration segments as an N-back-like blocks table (EEG clock).

    segments: dict name -> (t0, t1) seconds after cal_start.
    Returns DataFrame [onset, offset, block_level, phase]; block_level is 0
    (no task) and the row index becomes block_idx in Step 03's windowing.
    """
    rows = [{"onset": cal_start + a, "offset": cal_start + b,
             "block_level": 0, "phase": name}
            for name, (a, b) in segments.items()]
    return pd.DataFrame(rows).reset_index(drop=True)
