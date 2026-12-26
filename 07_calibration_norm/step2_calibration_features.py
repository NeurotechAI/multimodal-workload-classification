"""
step2_calibration_features.py — Features of the resting calibration minute.
============================================================================
For every session in the current feature matrix, the eyes-open calibration
minute is treated as a pseudo-block and passed through the SAME Step 03 code
(windowing + features_eeg / features_et / features_ecg, unmodified), so its
features are computed exactly like those of a task block:

  EEG  fast, per 4 s window    from data/processed  (continuous .fif)
  ET   fast + slow             from data/calibration_norm/processed_et_calibration (step 1)
  ECG  slow, one value         from data/processed  (continuous ECG + R-peaks)

The eyes-closed minute is windowed for EEG only, to check the protocol order
(alpha must rise with eyes closed: berger_ratio in calibration_qc.tsv).  It is
never used for normalisation.

Outputs (data/calibration_norm/calibration_features/):
  calibration_fast.tsv   one row per window  (phase = EO / EC)
  calibration_slow.tsv   one row per session (EO)
  calibration_qc.tsv     one row per session

Usage:
  python step2_calibration_features.py [--workers 4] [--sub 01 --ses neutral]
"""

import argparse
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd

from config_calnorm import (PROCESSED_ROOT, ET_CAL_ROOT, CAL_FEAT_DIR,
                            EO_PSEUDOBLOCK_S, EC_PSEUDOBLOCK_S)
from calnorm_common import (setup_logging, log, sessions_in_features,
                            calibration_table, physio_start_time, prefix,
                            pseudo_blocks)

# Existing Step 03 code (unmodified)
from config_step03 import WINDOW_SIZE_S, OVERLAP_FRAC, BLOCK_TRIM_START_S
from windowing import build_window_grid, block_spans
from features_eeg import extract_eeg_features
from features_et import extract_et_features
from features_ecg import extract_ecg_block_features

KEEP_META = ["sub", "ses", "window_id", "window_start", "window_end", "block_idx"]


def _session_paths(sub, ses):
    p = prefix(sub, ses)
    d = PROCESSED_ROOT / f"sub-{sub}" / f"ses-{ses}"
    return {
        "eeg_fif": d / "eeg" / f"{p}_desc-preproc_eeg.fif",
        "ecg_dir": d / "ecg",
        "et_dir": ET_CAL_ROOT / f"sub-{sub}" / f"ses-{ses}" / "eyetracking",
    }


def _berger(eeg_fast):
    """EC/EO ratio of occipital relative alpha (protocol-order check)."""
    cols = [c for c in eeg_fast.columns
            if c.startswith(("EEG_O1_", "EEG_O2_", "EEG_Oz_"))
            and c.endswith("RelPower_Alpha_pct")]
    if not cols:
        return np.nan, np.nan, np.nan
    a = eeg_fast[cols].mean(axis=1)
    eo = a[eeg_fast["phase"] == "EO"].mean()
    ec = a[eeg_fast["phase"] == "EC"].mean()
    return eo, ec, (ec / eo if eo and np.isfinite(eo) else np.nan)


def process_session(sub, ses, cal_start, start_reconstructed):
    p = prefix(sub, ses)
    paths = _session_paths(sub, ses)
    qc = {"sub": sub, "ses": ses, "cal_start": cal_start,
          "start_reconstructed": start_reconstructed}

    blocks = pseudo_blocks(cal_start, {"EO": EO_PSEUDOBLOCK_S, "EC": EC_PSEUDOBLOCK_S})
    phase_of = dict(enumerate(blocks["phase"]))          # block_idx -> phase
    grid = build_window_grid(blocks, window_size=WINDOW_SIZE_S,
                             overlap=OVERLAP_FRAC, trim_start=BLOCK_TRIM_START_S)
    spans = block_spans(blocks, trim_start=BLOCK_TRIM_START_S)
    grid["phase"] = grid["block_idx"].map(phase_of)
    eo_idx = [i for i, ph in phase_of.items() if ph == "EO"]
    grid_eo = grid[grid["block_idx"].isin(eo_idx)].reset_index(drop=True)
    spans_eo = spans[spans["block_idx"].isin(eo_idx)].reset_index(drop=True)
    qc["n_eo_windows"] = len(grid_eo)

    fast = grid[["window_id", "window_start", "window_end", "block_idx", "phase"]].copy()
    slow = {"sub": sub, "ses": ses}

    # EEG (EO + EC windows)
    if paths["eeg_fif"].exists():
        eeg = extract_eeg_features(paths["eeg_fif"], grid, sub, ses)
        eeg_cols = [c for c in eeg.columns
                    if c.startswith(("EEG_", "EEGREG_", "EEGASYM_"))]
        fast = fast.merge(eeg[["window_id"] + eeg_cols], on="window_id", how="left")
        eo_mask = fast["phase"] == "EO"
        qc["eeg_eo_valid_windows"] = int((fast.loc[eo_mask, "EEG_spectral_qc_ok"] == 1).sum()) \
            if "EEG_spectral_qc_ok" in fast else 0
        qc["alpha_occ_EO"], qc["alpha_occ_EC"], qc["berger_ratio"] = _berger(fast)
    else:
        log.warning(f"  sub-{sub}/ses-{ses}: no EEG .fif")
        qc["eeg_eo_valid_windows"] = 0

    # ET (EO only), from the step-1 re-processing
    if (paths["et_dir"] / f"{p}_pupil_clean.tsv").exists():
        et_fast, et_slow = extract_et_features(
            paths["et_dir"], p, grid_eo, spans_eo, sub, ses,
            time_offset=physio_start_time(sub, ses, "eye1"))
        et_cols = [c for c in et_fast.columns
                   if c not in KEEP_META + ["block_level", "window_type"]]
        fast = fast.merge(et_fast[["window_id"] + et_cols], on="window_id", how="left")
        qc["et_eo_valid_pupil_windows"] = int(et_fast["pupil_mean"].notna().sum()) \
            if "pupil_mean" in et_fast else 0
        if len(et_slow):
            r = et_slow.iloc[0]
            slow.update({k: r[k] for k in et_slow.columns
                         if k not in ("sub", "ses", "block_idx", "block_level")})
    else:
        log.warning(f"  sub-{sub}/ses-{ses}: no step-1 ET output — ET features NaN")
        qc["et_eo_valid_pupil_windows"] = 0

    # ECG (EO only, one value)
    if paths["ecg_dir"].exists():
        ecg, ecg_qc = extract_ecg_block_features(
            paths["ecg_dir"], p, spans_eo, sub, ses,
            time_offset=physio_start_time(sub, ses, "ecg"))
        if len(ecg):
            r = ecg.iloc[0]
            slow.update({k: r[k] for k in ecg.columns
                         if k not in ("sub", "ses", "block_idx", "block_level",
                                      "span_start", "span_end")})
            q = ecg_qc.iloc[0]
            qc["ecg_pct_clean_beats"] = q.get("pct_clean_beats", np.nan)
            qc["ecg_recording_quality"] = q.get("recording_quality", np.nan)
    else:
        log.warning(f"  sub-{sub}/ses-{ses}: no ECG")

    fast.insert(0, "ses", ses)
    fast.insert(0, "sub", sub)
    qc["status"] = "ok"
    return fast, pd.DataFrame([slow]), qc


def _worker(args):
    sub, ses, cal_start, rec = args
    try:
        return process_session(sub, ses, cal_start, rec)
    except Exception as e:
        traceback.print_exc()
        return None, None, {"sub": sub, "ses": ses, "status": "error", "reason": str(e)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sub", default=None)
    ap.add_argument("--ses", default=None)
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()
    setup_logging()

    pairs = sessions_in_features()
    if args.sub:
        pairs = [p for p in pairs if p[0] == args.sub.replace("sub-", "").zfill(2)]
    if args.ses:
        pairs = [p for p in pairs if p[1] == args.ses.replace("ses-", "")]
    cal = calibration_table(pairs)
    jobs = [(r["sub"], r["ses"], float(r["cal_start"]), bool(r["start_reconstructed"]))
            for _, r in cal.iterrows() if r["has_calibration"]]
    skipped = [{"sub": r["sub"], "ses": r["ses"], "status": "skipped",
                "reason": "no calibration markers"}
               for _, r in cal.iterrows() if not r["has_calibration"]]
    log.info(f"Calibration features: {len(jobs)} sessions "
             f"(EO {EO_PSEUDOBLOCK_S} s, windows {WINDOW_SIZE_S}s/{OVERLAP_FRAC:.0%}, "
             f"trim {BLOCK_TRIM_START_S}s)")

    out = []
    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            out = list(pool.map(_worker, jobs))
    else:
        for j in jobs:
            log.info(f"  sub-{j[0]} / ses-{j[1]}")
            out.append(_worker(j))

    fast = [f for f, _, _ in out if f is not None]
    slow = [s for _, s, _ in out if s is not None]
    qc = pd.DataFrame([q for _, _, q in out] + skipped)

    CAL_FEAT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = "" if not (args.sub or args.ses) else "_partial"
    if fast:
        pd.concat(fast, ignore_index=True).to_csv(
            CAL_FEAT_DIR / f"calibration_fast{suffix}.tsv", sep="\t", index=False,
            float_format="%.6f", na_rep="NaN")
    if slow:
        pd.concat(slow, ignore_index=True).to_csv(
            CAL_FEAT_DIR / f"calibration_slow{suffix}.tsv", sep="\t", index=False,
            float_format="%.6f", na_rep="NaN")
    qc.to_csv(CAL_FEAT_DIR / f"calibration_qc{suffix}.tsv", sep="\t", index=False,
              float_format="%.4f", na_rep="NaN")

    # Console summary
    ok = qc[qc["status"] == "ok"]
    log.info(f"Done: {len(ok)}/{len(qc)} sessions -> {CAL_FEAT_DIR}")
    if "berger_ratio" in ok:
        bad = ok[~(ok["berger_ratio"] > 1.2)]
        log.info(f"  Berger check (EC/EO alpha > 1.2): {len(ok) - len(bad)}/{len(ok)} sessions pass")
        for _, r in bad.iterrows():
            log.warning(f"    CHECK sub-{r['sub']}/ses-{r['ses']}: berger_ratio="
                        f"{r['berger_ratio']:.2f} (eyes-open/closed order or data quality)")
    for col, lim in (("eeg_eo_valid_windows", 10), ("et_eo_valid_pupil_windows", 10)):
        if col in ok:
            low = ok[ok[col] < lim]
            for _, r in low.iterrows():
                log.warning(f"    LOW {col}: sub-{r['sub']}/ses-{r['ses']} = {r[col]}")
    if suffix:
        log.info("  (partial run: files saved with _partial suffix; run without "
                 "--sub/--ses for the full set)")


if __name__ == "__main__":
    main()
