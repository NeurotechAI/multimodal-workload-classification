"""
step3_normalize.py — Normalise the feature matrix with the resting calibration.
================================================================================
Reads the ORIGINAL feature matrix (data/features_4s_50, read-only) and the
calibration features from step 2, and writes a normalised copy:

  data/calibration_norm/features_4s_50_calnorm_<mode>/all_multimodal_features.tsv

Same rows, same columns, same order; only feature values change.  For every
participant x session and every feature:

  fast features (per window: EEG, pupil, fixations, gaze path):
      center : x - mean_EO
      zscore : (x - mean_EO) / max(sd_EO, floor)
  slow features (per block: ECG/HRV, ET rates, gaze entropy):
      x - value_EO            (one calibration value -> centring only, both modes)

mean_EO / sd_EO come from the 26 eyes-open calibration windows of that same
session, recorded before the first task block.  No task data and no labels are
used, so the transform is identical whether a block ends up in train or test.

A feature whose calibration value is missing for a session (too few valid EO
windows) is set to NaN for that session and imputed downstream by the
training-fold median, as any other missing value.  A session with no
calibration at all is dropped (and listed in the report).

Usage:
  python step3_normalize.py                 # both modes
  python step3_normalize.py --mode center
"""

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd

from config_calnorm import (FEATURES_TSV, CAL_FEAT_DIR, MODES, PRIMARY_MODE,
                            MIN_VALID_WINDOWS, SD_FLOOR_FRAC, META_COLS,
                            EXCLUDE_FROM_NORM_PREFIXES, norm_features_dir)
from calnorm_common import setup_logging, log


def load_inputs():
    log.info(f"Reading original features (read-only): {FEATURES_TSV}")
    df = pd.read_csv(FEATURES_TSV, sep="\t", dtype={"sub": str, "ses": str})
    df["sub"] = df["sub"].str.zfill(2)

    fast = pd.read_csv(CAL_FEAT_DIR / "calibration_fast.tsv", sep="\t",
                       dtype={"sub": str, "ses": str})
    slow = pd.read_csv(CAL_FEAT_DIR / "calibration_slow.tsv", sep="\t",
                       dtype={"sub": str, "ses": str})
    for t in (fast, slow):
        t["sub"] = t["sub"].str.zfill(2)
    fast = fast[fast["phase"] == "EO"]          # eyes-closed never used
    return df, fast, slow


def calibration_stats(df_cols, fast, slow):
    """Per-session calibration mean / sd (fast) and value (slow)."""
    feat_cols = [c for c in df_cols if c not in META_COLS]
    excluded = [c for c in feat_cols if c.startswith(tuple(EXCLUDE_FROM_NORM_PREFIXES))]
    feat_cols = [c for c in feat_cols if c not in excluded]
    fast_cols = [c for c in feat_cols if c in fast.columns]
    slow_cols = [c for c in feat_cols if c in slow.columns and c not in fast_cols]
    other = [c for c in feat_cols if c not in fast_cols and c not in slow_cols]

    g = fast.groupby(["sub", "ses"])[fast_cols]
    mu = g.mean()
    sd = g.std(ddof=1)
    n_valid = g.count()
    insufficient = n_valid < MIN_VALID_WINDOWS
    mu = mu.mask(insufficient)
    sd = sd.mask(insufficient)

    sval = slow.set_index(["sub", "ses"])[slow_cols]
    sval = sval[~sval.index.duplicated()]
    return fast_cols, slow_cols, other, excluded, mu, sd, sval


def normalise(df, mode, fast_cols, slow_cols, mu, sd, sval):
    out = df.copy()
    keys = pd.MultiIndex.from_frame(df[["sub", "ses"]])

    have = keys.isin(mu.index) | keys.isin(sval.index)
    sessions_missing = sorted(set(map(tuple, df.loc[~have, ["sub", "ses"]].values)))
    if sessions_missing:
        log.warning(f"  {len(sessions_missing)} session(s) without calibration -> dropped: "
                    + ", ".join(f"sub-{s}/ses-{t}" for s, t in sessions_missing))

    # fast features
    M = mu.reindex(keys).to_numpy()
    X = out[fast_cols].to_numpy(dtype=float)
    if mode == "zscore":
        floor = SD_FLOOR_FRAC * sd.median(axis=0, skipna=True)
        S = sd.reindex(keys)
        S = np.fmax(S.to_numpy(), floor.to_numpy()[None, :])
        # sd = 0 (a constant feature, e.g. channels per region): centre only.
        # Missing calibration is already NaN in M, so it stays NaN.
        S[~np.isfinite(S) | (S <= 0)] = 1.0
        X = (X - M) / S
    else:
        X = X - M
    out[fast_cols] = X

    # slow features (centring only, both modes)
    V = sval.reindex(keys).to_numpy()
    out[slow_cols] = out[slow_cols].to_numpy(dtype=float) - V

    out = out.loc[have].reset_index(drop=True)
    return out, sessions_missing


def report(df_norm, df_orig, fast_cols, slow_cols, mu, sval, sessions_missing):
    """Per session: how many features lost their value because the calibration was missing."""
    rows = []
    feat = fast_cols + slow_cols
    for (sub, ses), g in df_norm.groupby(["sub", "ses"]):
        o = df_orig[(df_orig["sub"] == sub) & (df_orig["ses"] == ses)]
        was = o[feat].notna().any()
        now = g[feat].notna().any()
        lost = [c for c in feat if was[c] and not now[c]]
        rows.append({"sub": sub, "ses": ses, "n_windows": len(g),
                     "n_features_lost": len(lost),
                     "lost_eeg": sum(c.startswith("EEG") for c in lost),
                     "lost_et": sum(c.startswith(("pupil_", "blink_", "fix_", "sacc_", "gaze_"))
                                    for c in lost),
                     "lost_other": sum(not c.startswith(("EEG", "pupil_", "blink_", "fix_",
                                                         "sacc_", "gaze_")) for c in lost),
                     "examples": ";".join(lost[:5])})
    for sub, ses in sessions_missing:
        rows.append({"sub": sub, "ses": ses, "n_windows": 0,
                     "n_features_lost": len(feat), "examples": "SESSION DROPPED (no calibration)"})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--mode", choices=list(MODES) + ["all"], default="all")
    args = ap.parse_args()
    setup_logging()
    modes = MODES if args.mode == "all" else (args.mode,)

    df, fast, slow = load_inputs()
    fast_cols, slow_cols, other, excluded, mu, sd, sval = calibration_stats(df.columns, fast, slow)
    log.info(f"  features: {len(fast_cols)} fast (window-level calibration), "
             f"{len(slow_cols)} slow (one calibration value), "
             f"{len(excluded)} left unchanged by design {EXCLUDE_FROM_NORM_PREFIXES}, "
             f"{len(other)} without calibration")
    log.info(f"  unchanged by design: {excluded}")
    if other:
        log.warning(f"  Not in the calibration, left UNCHANGED: {other}")

    for mode in modes:
        log.info(f"Mode '{mode}'{' (PRIMARY, pre-specified)' if mode == PRIMARY_MODE else ' (sensitivity)'}")
        out, missing = normalise(df, mode, fast_cols, slow_cols, mu, sd, sval)
        d = norm_features_dir(mode)
        d.mkdir(parents=True, exist_ok=True)
        path = d / "all_multimodal_features.tsv"
        out.to_csv(path, sep="\t", index=False, float_format="%.6f", na_rep="NaN")
        rep = report(out, df, fast_cols, slow_cols, mu, sval, missing)
        rep.to_csv(d / "normalization_report.tsv", sep="\t", index=False)
        with open(d / "README.txt", "w", encoding="utf-8") as f:
            f.write(f"Calibration-normalised copy of {FEATURES_TSV.name} (mode: {mode}).\n"
                    f"Generated by 07_calibration_norm/step3_normalize.py from\n"
                    f"{FEATURES_TSV}\nand {CAL_FEAT_DIR}.\n"
                    f"fast features: {len(fast_cols)}; slow (centred): {len(slow_cols)}; "
                    f"unchanged by design: {excluded}; without calibration: {len(other)}\n")
        log.info(f"  -> {path}  ({len(out)} rows, {out['sub'].nunique()} subjects)")
        bad = rep[rep["n_features_lost"] > 0]
        if len(bad):
            log.warning(f"  {len(bad)} session(s) lost some features (see normalization_report.tsv)")


if __name__ == "__main__":
    main()
