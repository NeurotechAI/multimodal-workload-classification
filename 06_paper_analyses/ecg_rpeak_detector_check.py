"""
ecg_rpeak_detector_check.py — Why Step 02 detects R-peaks with Pan–Tompkins only.
=================================================================================
Until 2026-10-19, ``02_process_raw_data/preprocessing/ecg.py`` ran two
detectors on filtered Lead II -- the Pan–Tompkins envelope and a plain
amplitude detector on |ECG| -- and kept whichever found more beats.  This
script re-runs both, on every analysed session, with the parameters of
Step 02, and reports for each session which detector the old rule picked and
the share of beats that pass the template check (r >= 0.85) under each
option.  It reads raw BIDS only and writes nothing outside results/ecg/.

Usage (repository root):
    python 06_paper_analyses/ecg_rpeak_detector_check.py --bids-root data/raw_bids

Output: 06_paper_analyses/results/ecg/rpeak_detector_check.tsv
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "02_process_raw_data"))

from config import (EXCLUDE_ALL, ECG_FS, ECG_RPEAK_MIN_DISTANCE_S,  # noqa: E402
                    ECG_RPEAK_PROMINENCE_STD)
from preprocessing.ecg import (load_physio, reconstruct_leads,  # noqa: E402
                               filter_signal, _pan_tompkins_envelope,
                               annotate_beats)


def _robust_sd(x):
    return float(np.median(np.abs(x - np.median(x)))) * 1.4826


def _refine(x, peaks, fs=ECG_FS):
    w = int(0.020 * fs)
    return np.array([max(0, p - w) + int(np.argmax(np.abs(x[max(0, p - w):min(len(x) - 1, p + w) + 1])))
                     for p in peaks], dtype=int)


def _pct_clean(x, peaks):
    _, art = annotate_beats(x, peaks)
    return 100.0 * (1.0 - art.mean()) if len(peaks) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bids-root", type=Path, default=ROOT / "data" / "raw_bids")
    ap.add_argument("--out", type=Path, default=ROOT / "06_paper_analyses" / "results" / "ecg")
    a = ap.parse_args()

    md = int(ECG_FS * ECG_RPEAK_MIN_DISTANCE_S)
    rows = []
    for f in sorted(a.bids_root.glob("sub-*/ses-*/eeg/*_recording-ecg_physio.tsv.gz")):
        sub, ses = f.parts[-4], f.parts[-3]
        if sub in EXCLUDE_ALL:
            continue
        lead_i, lead_ii, _, _ = load_physio(f)
        x = filter_signal(reconstruct_leads(lead_i, lead_ii)["LeadII"].values)

        env = _pan_tompkins_envelope(x)
        pt, _ = find_peaks(env, distance=md, prominence=_robust_sd(env) * ECG_RPEAK_PROMINENCE_STD)
        simple, _ = find_peaks(np.abs(x), distance=md, prominence=_robust_sd(x) * ECG_RPEAK_PROMINENCE_STD)
        old = pt if len(pt) >= len(simple) else simple

        pt_r, old_r = _refine(x, pt), _refine(x, old)
        rows.append({
            "sub": sub, "ses": ses,
            "n_beats_pan_tompkins": len(pt_r), "n_beats_amplitude": len(simple),
            "old_rule_choice": "pan_tompkins" if old is pt else "amplitude",
            "pct_clean_old_rule": round(_pct_clean(x, old_r), 2),
            "pct_clean_pan_tompkins": round(_pct_clean(x, pt_r), 2),
        })
        print(rows[-1], flush=True)

    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "rpeak_detector_check.tsv", sep="\t", index=False)
    d = df["pct_clean_pan_tompkins"] - df["pct_clean_old_rule"]
    print(f"\nsessions: {len(df)}; old rule picked the amplitude detector in "
          f"{(df.old_rule_choice == 'amplitude').sum()}")
    print(f"Pan–Tompkins alone: clean share >= old rule in {(d >= -1e-9).sum()}, "
          f"higher in {(d > 1e-9).sum()}, lower in {(d < -1e-9).sum()}")
    print(f"mean clean share: old rule {df.pct_clean_old_rule.mean():.1f} %, "
          f"Pan–Tompkins {df.pct_clean_pan_tompkins.mean():.1f} %")


if __name__ == "__main__":
    main()
