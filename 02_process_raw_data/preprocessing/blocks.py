"""
blocks.py — Canonical block metadata extraction.
==================================================
Reads the shared _events.tsv (written by mne-bids at 256 Hz EEG rate)
and produces a single blocks_metadata.csv per session.  Every modality
module consumes this file instead of re-parsing markers independently.

The onset/offset times are in the EEG coordinate system (seconds from
EEG recording start).  Modality modules that work in a different time
base (e.g. eye-tracking with its physio StartTime offset) convert
internally.
"""

import logging
import numpy as np
import pandas as pd

from config import (
    NBACK_BLOCK_PAIRS, REST_BLOCK_PAIRS,
    CALIBRATION_BLOCK_PAIR, ECOLOGICAL_BLOCK_PAIRS,
)

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# Core extraction
# ──────────────────────────────────────────────────────────────────────────

def extract_block_metadata(events_path, participant, session):
    """Parse *_events.tsv and return a DataFrame with one row per block.

    Columns:
        Subject_ID, Session_ID, Block_Index, Condition,
        Start_Marker, End_Marker,
        Onset_Start_s, Onset_End_s, Duration_s,
        Count_Correct, Count_Wrong_Pressed, Count_Wrong_Not_Pressed,
        Total_Trials, Accuracy, Error_Rate,
        Bedford_Marker, Bedford_Score, Bedford_Onset_s, Bedford_Delay_s
    """
    df_events = pd.read_csv(
        events_path,
        sep="\t" if str(events_path).endswith(".tsv") else ",",
        encoding="utf-8-sig",
    )

    # Normalise column names (handles both BIDS standard and legacy CSVs)
    if "trial_type" not in df_events.columns and "marker" in df_events.columns:
        df_events = df_events.rename(columns={"marker": "trial_type"})
    if "onset" not in df_events.columns and "timestamp" in df_events.columns:
        df_events["onset"] = df_events["timestamp"] - df_events["timestamp"].iloc[0]

    df_events["trial_type"] = (
        df_events["trial_type"].astype(str).str.strip().str.upper()
    )
    df_events = df_events.sort_values("onset").reset_index(drop=True)

    # Assemble the block-pair dictionary for this session
    block_pairs = {}
    block_pairs.update(CALIBRATION_BLOCK_PAIR)
    block_pairs.update(NBACK_BLOCK_PAIRS)
    block_pairs.update(REST_BLOCK_PAIRS)
    if session == "ses-ecologico":
        block_pairs.update(ECOLOGICAL_BLOCK_PAIRS)

    # Fallback end time
    exp_end_rows = df_events[df_events["trial_type"] == "EXPERIMENT_END"]
    experiment_end = (
        float(exp_end_rows.iloc[0]["onset"]) if not exp_end_rows.empty else np.nan
    )

    # Collect all start markers across conditions
    all_starts = []
    for cond, markers in block_pairs.items():
        starts = df_events[df_events["trial_type"] == markers["start"]].copy()
        if starts.empty:
            continue
        starts["condition"] = cond
        starts["end_marker"] = markers["end"]
        all_starts.append(starts)

    if not all_starts:
        log.warning(f"  No block markers found for {participant}/{session}")
        return pd.DataFrame()

    df_starts = pd.concat(all_starts).sort_values("onset").reset_index(drop=True)

    task_start_markers = [p["start"] for p in NBACK_BLOCK_PAIRS.values()]
    records = []

    for _, row in df_starts.iterrows():
        cond = row["condition"]
        t_start = float(row["onset"])
        end_marker = row["end_marker"]

        # Find the next matching END marker after this START
        df_ends = df_events[
            (df_events["trial_type"] == end_marker) & (df_events["onset"] > t_start)
        ]

        if df_ends.empty:
            if not np.isnan(experiment_end) and experiment_end > t_start:
                t_end = experiment_end
                end_marker_used = "EXPERIMENT_END"
            else:
                log.warning(
                    f"  Block {cond} at {t_start:.2f}s has no end marker — skipped"
                )
                continue
        else:
            t_end = float(df_ends.iloc[0]["onset"])
            end_marker_used = end_marker

        # Performance metrics (only meaningful for N-back blocks)
        df_inner = df_events[
            (df_events["onset"] >= t_start) & (df_events["onset"] <= t_end)
        ]
        n_correct = int(np.sum(df_inner["trial_type"] == "CORRECT"))
        n_wrong_press = int(np.sum(df_inner["trial_type"] == "WRONG_PRESSED"))
        n_wrong_no_press = int(np.sum(df_inner["trial_type"] == "WRONG_NOT_PRESSED"))
        total_trials = n_correct + n_wrong_press + n_wrong_no_press
        accuracy = n_correct / total_trials if total_trials > 0 else np.nan
        error_rate = (n_wrong_press + n_wrong_no_press) / total_trials if total_trials > 0 else np.nan

        # Bedford workload score (follows each N-back block)
        bedford_marker = "None"
        bedford_value = np.nan
        bedford_onset = np.nan

        if "Back" in cond:
            expected_level = cond.split("-")[0]
            expected_prefix = f"{expected_level}_BEDFORD_"
            df_post = df_events[df_events["onset"] >= t_end].sort_values("onset")
            for _, post_row in df_post.iterrows():
                trial_str = str(post_row["trial_type"])
                if trial_str.startswith(expected_prefix):
                    bedford_marker = trial_str
                    bedford_value = int(trial_str.split("_")[-1])
                    bedford_onset = float(post_row["onset"])
                    break
                if trial_str in task_start_markers:
                    break

        records.append({
            "Subject_ID": participant,
            "Session_ID": session,
            "Block_Index": len(records) + 1,
            "Condition": cond,
            "Start_Marker": row["trial_type"],
            "End_Marker": end_marker_used,
            "Onset_Start_s": round(t_start, 3),
            "Onset_End_s": round(t_end, 3),
            "Duration_s": round(t_end - t_start, 2),
            "Count_Correct": n_correct,
            "Count_Wrong_Pressed": n_wrong_press,
            "Count_Wrong_Not_Pressed": n_wrong_no_press,
            "Total_Trials": total_trials,
            "Accuracy": round(accuracy, 3) if not np.isnan(accuracy) else np.nan,
            "Error_Rate": round(error_rate, 3) if not np.isnan(error_rate) else np.nan,
            "Bedford_Marker": bedford_marker,
            "Bedford_Score": bedford_value,
            "Bedford_Onset_s": round(bedford_onset, 3) if not np.isnan(bedford_onset) else np.nan,
            "Bedford_Delay_s": (
                round(bedford_onset - t_end, 3) if not np.isnan(bedford_onset) else np.nan
            ),
        })

    return pd.DataFrame(records)


# ──────────────────────────────────────────────────────────────────────────
# Helpers for downstream modules
# ──────────────────────────────────────────────────────────────────────────

def nback_blocks_for_et(block_meta, start_time):
    """Convert the N-back rows of block_meta to ET-time tuples.

    Parameters
    ----------
    block_meta : DataFrame from extract_block_metadata
    start_time : float — physio StartTime from the eye-tracking JSON sidecar

    Returns
    -------
    list of (onset_et, offset_et, level) tuples in eye-tracking time coords.
    """
    nback = block_meta[block_meta["Condition"].str.contains("Back", na=False)].copy()
    blocks = []
    for _, row in nback.iterrows():
        level = int(row["Condition"].split("-")[0])
        onset_et = row["Onset_Start_s"] - start_time
        offset_et = row["Onset_End_s"] - start_time
        if offset_et > onset_et:
            blocks.append((onset_et, offset_et, level))
    return sorted(blocks, key=lambda x: x[0])
