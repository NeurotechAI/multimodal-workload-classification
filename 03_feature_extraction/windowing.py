"""
windowing.py — Shared window grid and block spans.
===================================================
Builds, from block metadata, the two time bases every modality uses:

    block_spans()        one usable span per N-back block (slow features)
    build_window_grid()  fast windows tiled inside those spans

Windows are generated inside blocks only and never straddle a block
boundary.  The feature extractors (features_eeg.py, features_et.py,
features_ecg.py) slice their own signals with this grid.

Adapted from window_signals.py (Pablo).
"""

import pandas as pd

from config_step03 import (
    WINDOW_SIZE_S, OVERLAP_FRAC, BLOCK_TRIM_START_S,
)


# ──────────────────────────────────────────────────────────────────────────
# Grid generation (modality-agnostic)
# ──────────────────────────────────────────────────────────────────────────

def block_spans(blocks, trim_start=BLOCK_TRIM_START_S):
    """Usable span of each block after trimming the onset transient.

    Returns DataFrame [block_idx, block_level, span_start, span_end, duration].
    This is the span the slow (per-block) features are computed over, and the
    span the fast windows tile.  Keeping one definition for both is what makes
    a broadcast slow feature describe the same stretch of signal as the
    windows it is attached to.
    """
    rows = []
    for idx, row in blocks.iterrows():
        s = row["onset"] + trim_start
        e = row["offset"]
        rows.append({
            "block_idx": int(idx),
            "block_level": int(row["block_level"]),
            "span_start": round(s, 6),
            "span_end": round(e, 6),
            "duration": round(e - s, 6),
        })
    return pd.DataFrame(rows)


def build_window_grid(blocks, window_size=WINDOW_SIZE_S,
                      overlap=OVERLAP_FRAC,
                      trim_start=BLOCK_TRIM_START_S):
    """Tile each block with windows, anchored to the block onset.

    Windows are generated INSIDE blocks only.  A window can therefore never
    straddle a block boundary, so every row carries an unambiguous label and
    block-level cross-validation is exact by construction.  The previous grid
    swept the whole session and labelled windows block / rest / boundary; the
    rest and boundary rows were discarded by every downstream consumer, and
    the boundary rows were the mechanism by which ECG features leaked across
    block edges (AUDIT.md I1).

    Anchoring at ``block onset + trim_start`` with a stride that divides the
    stimulus SOA keeps every window aligned to the task: at the default 4 s /
    2 s each window spans exactly 2 stimuli and advances by exactly 1.

    Returns DataFrame with columns:
        window_id, window_start, window_end, block_idx, block_level, window_type
    ``window_type`` is always "block" and is retained only so downstream code
    that filters on it keeps working.
    """
    stride = window_size * (1.0 - overlap)
    spans = block_spans(blocks, trim_start=trim_start)

    windows = []
    wid = 0
    for _, b in spans.iterrows():
        t = b["span_start"]
        while t + window_size <= b["span_end"] + 1e-9:
            windows.append({
                "window_id": wid,
                "window_start": round(t, 6),
                "window_end": round(t + window_size, 6),
                "block_idx": int(b["block_idx"]),
                "block_level": int(b["block_level"]),
                "window_type": "block",
            })
            wid += 1
            t += stride

    if not windows:
        return pd.DataFrame(columns=["window_id", "window_start", "window_end",
                                     "block_idx", "block_level", "window_type"])
    return pd.DataFrame(windows)


# ──────────────────────────────────────────────────────────────────────────
# Block helpers
# ──────────────────────────────────────────────────────────────────────────

def nback_blocks_df(blocks_meta, time_offset=0.0):
    """Extract N-back blocks from blocks_metadata.csv as a DataFrame.

    Parameters
    ----------
    blocks_meta : DataFrame from blocks_metadata.csv
    time_offset : value to subtract from EEG-time onsets (0 for EEG, StartTime for ET)

    Returns DataFrame with columns [onset, offset, block_level].
    """
    nback = blocks_meta[blocks_meta["Condition"].str.contains("Back", na=False)].copy()
    rows = []
    for _, row in nback.iterrows():
        level = int(row["Condition"].split("-")[0])
        rows.append({
            "onset": row["Onset_Start_s"] - time_offset,
            "offset": row["Onset_End_s"] - time_offset,
            "block_level": level,
        })
    return pd.DataFrame(rows).sort_values("onset").reset_index(drop=True)
