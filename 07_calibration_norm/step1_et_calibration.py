"""
step1_et_calibration.py — Re-run the ET preprocessing keeping the calibration.
==============================================================================
Step 02 trims the eye-tracking streams at EXPERIMENT_START, so the resting
calibration is not in data/processed.  This script calls the SAME Step 02
function (preprocessing.eyetracking.preprocess_et_session, unmodified) with
two differences, both injected from here:

  * trim point = calibration start - ET_TRIM_MARGIN_S, instead of EXPERIMENT_START
  * block_events = the eyes-open pseudo-block only, so the pupil gets the same
    per-block baseline as a task block (mean of its first 500 ms)

Output: data/calibration_norm/processed_et_calibration/sub-XX/ses-YY/eyetracking/
Only the calibration minute of these files is used later; the task blocks keep
their original features from data/features_4s_50.

Usage (from the repository root or this folder):
  python step1_et_calibration.py
  python step1_et_calibration.py --sub 01 --ses neutral
"""

import argparse
import sys
import traceback
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import pandas as pd

from config_calnorm import BIDS_ROOT, ET_CAL_ROOT, EO_PSEUDOBLOCK_S, ET_TRIM_MARGIN_S
from calnorm_common import (setup_logging, log, sessions_in_features,
                            calibration_table, physio_start_time)

from preprocessing import eyetracking as et_mod   # existing Step 02 module


def run_one(sub, ses, cal_start):
    start_time = physio_start_time(sub, ses, "eye1")      # ET clock = EEG clock - StartTime
    trim_et = cal_start - ET_TRIM_MARGIN_S - start_time
    eo_on = cal_start + EO_PSEUDOBLOCK_S[0] - start_time
    eo_off = cal_start + EO_PSEUDOBLOCK_S[1] - start_time

    # Inject the trim point without touching eyetracking.py: the function
    # looks this name up in its module namespace at call time.
    original = et_mod.get_trim_time_et
    et_mod.get_trim_time_et = lambda events, st, marker=None: trim_et
    try:
        return et_mod.preprocess_et_session(
            sub, ses, BIDS_ROOT, ET_CAL_ROOT,
            block_events=[(eo_on, eo_off, 0)],
            generate_charts=False,
            trim_marker="calibration (injected)",
        )
    finally:
        et_mod.get_trim_time_et = original


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--sub", default=None)
    ap.add_argument("--ses", default=None)
    args = ap.parse_args()
    setup_logging()

    pairs = sessions_in_features()
    if args.sub:
        pairs = [p for p in pairs if p[0] == args.sub.replace("sub-", "").zfill(2)]
    if args.ses:
        pairs = [p for p in pairs if p[1] == args.ses.replace("ses-", "")]

    cal = calibration_table(pairs).set_index(["sub", "ses"])
    log.info(f"ET calibration re-processing: {len(pairs)} sessions -> {ET_CAL_ROOT}")

    results = []
    for sub, ses in pairs:
        c = cal.loc[(sub, ses)]
        if not c["has_calibration"]:
            results.append({"sub": sub, "ses": ses, "status": "skipped",
                            "reason": "no calibration markers"})
            continue
        try:
            r = run_one(sub, ses, float(c["cal_start"]))
            r["start_reconstructed"] = bool(c["start_reconstructed"])
            results.append(r)
        except Exception as e:
            log.error(f"  sub-{sub}/ses-{ses} FAILED: {e}")
            traceback.print_exc()
            results.append({"sub": sub, "ses": ses, "status": "error", "reason": str(e)})

    ET_CAL_ROOT.mkdir(parents=True, exist_ok=True)
    summ = pd.DataFrame(results)
    summ.to_csv(ET_CAL_ROOT / "et_calibration_summary.csv", index=False)
    n_ok = int((summ["status"] == "ok").sum()) if "status" in summ else 0
    log.info(f"Done: {n_ok}/{len(pairs)} ok -> {ET_CAL_ROOT / 'et_calibration_summary.csv'}")
    if n_ok < len(pairs):
        log.warning("Some sessions were not processed; see the summary.")


if __name__ == "__main__":
    main()
