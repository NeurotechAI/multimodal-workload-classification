"""
data_loader.py — Load and prepare the multimodal feature matrix.
=================================================================
Reads the consolidated TSV from Step 03, filters to block windows,
and provides utilities for feature/label extraction and data hashing.
"""

import hashlib
import logging

import pandas as pd

from config_models import META_COLS, LABEL_COL, SELECTED_FEATURES, EXCLUDE_FEATURES, BINARY_CLASSES

log = logging.getLogger(__name__)


# ── Modality classification ─────────────────────────────────────────────
# EEG features are all prefixed (per features_eeg.py naming). ET features
# use functional prefixes (per features_et.py). ECG features are inherited
# from neurokit-style names with no common prefix, so we classify ECG by
# exclusion: anything that is not meta, not EEG-prefixed, and not
# ET-prefixed is ECG. This keeps the classifier robust when new HRV
# features are added upstream without needing to update a hardcoded list.
_ET_PREFIXES  = ("pupil_", "blink_", "fix_", "sacc_", "gaze_")
_EEG_PREFIXES = ("EEG_", "EEGREG_", "EEGASYM_")


def classify_modality(feat_name):
    """Return 'eeg', 'et', or 'ecg' for a feature column name."""
    if feat_name.startswith(_EEG_PREFIXES):
        return "eeg"
    if feat_name.startswith(_ET_PREFIXES):
        return "et"
    return "ecg"


def load_features(path, block_only=True, binary_only=True):
    """Load the feature matrix, optionally filter to block windows.

    Parameters
    ----------
    block_only : bool
        Keep only rows where window_type == "block".
    binary_only : bool
        Keep only rows whose label is in BINARY_CLASSES (1-Back, 3-Back),
        removing intermediate 2-Back blocks entirely.

    Returns a DataFrame with a clean 0-based integer index.
    """
    df = pd.read_csv(path, sep="\t")
    n_total = len(df)

    if block_only:
        df = df[df["window_type"] == "block"].copy()

    df = df.reset_index(drop=True)

    # Basic sanity checks
    assert LABEL_COL in df.columns, f"Missing label column: {LABEL_COL}"
    n_nan_labels = df[LABEL_COL].isna().sum()
    if n_nan_labels:
        log.warning(f"  Dropping {n_nan_labels} rows with NaN labels")
        df = df.dropna(subset=[LABEL_COL]).reset_index(drop=True)

    df[LABEL_COL] = df[LABEL_COL].astype(int)

    if binary_only:
        n_before = len(df)
        df = df[df[LABEL_COL].isin(BINARY_CLASSES)].reset_index(drop=True)
        log.info(f"  Binary filter: {n_before} → {len(df)} windows "
                 f"(kept classes {BINARY_CLASSES})")

    # Ensure sub/ses are always strings (pandas may infer int from "01")
    df["sub"] = df["sub"].astype(str).str.zfill(2)
    df["ses"] = df["ses"].astype(str)

    log.info(f"Loaded {len(df)}/{n_total} block windows from {path}")
    log.info(f"  Subjects:  {sorted(df['sub'].unique())}  ({df['sub'].nunique()})")
    log.info(f"  Sessions:  {sorted(df['ses'].unique())}")
    log.info(f"  Classes:   {dict(df[LABEL_COL].value_counts().sort_index())}")

    return df


def get_feature_cols(df, selected=None):
    """Return the list of feature columns to use.

    Parameters
    ----------
    selected : list[str] | None
        Explicit feature list (from config or CLI).
        None → use all non-meta columns.
    """
    if selected is None:
        selected = SELECTED_FEATURES

    if selected is not None:
        cols = [c for c in selected if c in df.columns]
        missing = set(selected) - set(df.columns)
        if missing:
            log.warning(f"  Selected features not in data: {missing}")
        return cols

    feature_cols = [c for c in df.columns
                    if c not in META_COLS and c not in EXCLUDE_FEATURES]

    if EXCLUDE_FEATURES:
        actually_excluded = [c for c in EXCLUDE_FEATURES if c in df.columns]
        if actually_excluded:
            log.info(f"  Excluded:  {len(actually_excluded)} features "
                     f"(EXCLUDE_FEATURES in config)")

    log.info(f"  Features:  {len(feature_cols)} columns")

    # NaN diagnostic
    nan_counts = df[feature_cols].isna().sum()
    nan_pct = (nan_counts / len(df) * 100).round(1)
    high_nan = nan_pct[nan_pct > 5].sort_values(ascending=False)
    if len(high_nan):
        log.warning(f"  Features with >5% NaN:")
        for feat, pct in high_nan.items():
            log.warning(f"    {feat}: {pct}% ({int(nan_counts[feat])} windows)")

    # Per-subject all-NaN check
    for sub in sorted(df["sub"].unique()):
        sub_df = df[df["sub"] == sub][feature_cols]
        all_nan_cols = sub_df.columns[sub_df.isna().all()].tolist()
        if all_nan_cols:
            log.warning(f"  sub-{sub}: {len(all_nan_cols)} features entirely NaN → "
                        f"{all_nan_cols[:5]}{'...' if len(all_nan_cols) > 5 else ''}")

    return feature_cols


def compute_data_hash(df):
    """Hash the key identity columns so we can detect stale splits.

    Uses (sub, ses, window_id, block_level) — if any of these change
    the hash changes and saved splits are invalidated.
    """
    key_cols = ["sub", "ses", "window_id", LABEL_COL]
    key_str = df[key_cols].to_csv(index=False)
    return hashlib.sha256(key_str.encode()).hexdigest()[:16]
