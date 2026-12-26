"""
sync_check_bids.py -- Physiological check of the multimodal alignment in a BIDS dataset.
=========================================================================================
Independent of the clock model used to build the dataset: it only reads the
BIDS files (EEG, eye-tracking and ECG physio with their StartTime) and asks
the signals themselves whether they line up.

  Eye tracking -> EEG  Every blink seen by the eye tracker (pupil lost for
                       100-500 ms, in the eye with more such events) produces a large deflection at the
                       frontopolar electrodes.  The ET blink onsets, placed
                       in EEG time with StartTime + timestamp, are
                       cross-correlated with Fp1/Fp2/Fpz (1-s detrended); the
                       lag of the peak is the misalignment plus the latency
                       of the blink artefact after the pupil is lost
                       (~+0.1 s, the same in every session).
  ECG -> EEG           The cardiac field artefact appears in the EEG at the
                       R-peak with no physiological delay.  R-peaks of Lead II
                       (5-15 Hz energy), placed with StartTime, are
                       cross-correlated with the 5-30 Hz EEG; the lag of the
                       peak of the mean power over channels is the
                       misalignment.

Both lags are computed for the whole session and per 10-min segment (the
error of the previous conversion grew during a session).  dominance = height
of the peak / highest value more than 0.3 s away from it; the cardiac
artefact repeats every beat, so a misplaced peak has rivals one RR interval
away.  Segments with fewer than 30 blinks or 200 R-peaks, or dominance < 2,
give no reliable estimate (the cardiac artefact is weak in some
participants' EEG, e.g. sub-06).

Usage:
    python sync_check_bids.py --bids-root ../data/raw_bids --out results/sync_check
    python sync_check_bids.py --bids-root ../data/raw_bids --only 06:neutral 06:ecologico
Output: <out>/sync_check.tsv (one row per session and segment) and a summary
printed to the console.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt

FS = 256
N_CH = 22
FP = [0, 1, 20]            # Fp1, Fp2, Fpz in the BIDS channel order
SEG_MIN = 10
BLINK_MAX_LAG_S = 60.0
CFA_MAX_LAG_S = 12.0
MIN_BLINKS = 30            # fewer events: no estimate for that segment
MIN_RPEAKS = 200
MIN_DOMINANCE = 2.0        # peak / highest value more than 0.3 s away from it


def read_eeg(eeg_dir, pre):
    vhdr = (eeg_dir / f"{pre}_eeg.vhdr").read_text(encoding="utf-8", errors="ignore")
    assert "IEEE_FLOAT_32" in vhdr and "MULTIPLEXED" in vhdr, "unexpected BrainVision layout"
    x = np.fromfile(eeg_dir / f"{pre}_eeg.eeg", dtype="<f4")
    return x.reshape(-1, N_CH).T.astype(float)


def read_physio(eeg_dir, pre, rec):
    js = json.loads((eeg_dir / f"{pre}_recording-{rec}_physio.json").read_text())
    df = pd.read_csv(eeg_dir / f"{pre}_recording-{rec}_physio.tsv.gz", sep="\t",
                     header=None, names=js["Columns"], na_values=["n/a"])
    return df, float(js["StartTime"])


def xcorr_lag(sig, onsets, max_lag_s, min_events):
    """Cross-correlate sig (n_ch, n) with an impulse train at *onsets*."""
    n = sig.shape[1]
    onsets = onsets[(onsets >= 0) & (onsets < n)]
    if len(onsets) < min_events:
        return np.nan, np.nan, len(onsets)
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    b = np.zeros(n)
    np.add.at(b, onsets, 1.0)
    cc = np.fft.irfft(np.fft.rfft(sig, nfft, axis=1) * np.conj(np.fft.rfft(b, nfft))[None, :],
                      nfft, axis=1) / len(onsets)
    L = int(max_lag_s * FS)
    v = np.concatenate([cc[:, -L:], cc[:, :L + 1]], axis=1)
    p = (v ** 2).mean(axis=0)
    i = int(np.argmax(p))
    w = int(0.3 * FS)
    rest = np.r_[p[:max(i - w, 0)], p[i + w + 1:]]
    dominance = p[i] / rest.max() if len(rest) else np.nan
    return (i - L) / FS, dominance, len(onsets)


def blink_onsets(eye):
    """Onsets (s, ET time) of runs of missing pupil lasting 100-500 ms."""
    t = eye["timestamp"].to_numpy()
    miss = eye["pupil_size"].isna().to_numpy().astype(int)
    d = np.diff(np.r_[0, miss, 0])
    s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    dur = t[np.minimum(e, len(t) - 1)] - t[s]
    keep = (dur >= 0.1) & (dur <= 0.5)
    return t[s[keep]]


def r_peaks(ecg_lead2):
    x = ecg_lead2 - np.nanmedian(ecg_lead2)
    x = np.nan_to_num(x)
    env = sosfiltfilt(butter(2, [5, 15], "band", fs=FS, output="sos"), x) ** 2
    pk, _ = find_peaks(env, distance=int(0.4 * FS), height=np.percentile(env, 99) * 0.2)
    return pk


def check_session(bids_root, sub, ses):
    eeg_dir = Path(bids_root) / f"sub-{sub}" / f"ses-{ses}" / "eeg"
    pre = f"sub-{sub}_ses-{ses}_task-nback"
    if not (eeg_dir / f"{pre}_eeg.eeg").exists():
        return []
    eeg = read_eeg(eeg_dir, pre)
    n = eeg.shape[1]
    rows = []

    blink_samples = None
    if (eeg_dir / f"{pre}_recording-eye1_physio.tsv.gz").exists():
        # blinks from the eye with more of them (one pupil is often lost for long stretches)
        cands = []
        for rec in ("eye1", "eye2"):
            if (eeg_dir / f"{pre}_recording-{rec}_physio.tsv.gz").exists():
                eye, st = read_physio(eeg_dir, pre, rec)
                cands.append(blink_onsets(eye) + st)
        on_s = max(cands, key=len)
        blink_samples = np.round(on_s * FS).astype(int)
        fp = eeg[FP].mean(axis=0)
        k = FS
        c = np.cumsum(np.r_[0, fp])
        ma = (c[k:] - c[:-k]) / k
        fp_d = np.zeros_like(fp)
        fp_d[k // 2:k // 2 + len(ma)] = fp[k // 2:k // 2 + len(ma)] - ma
        fp_d = fp_d[None, :]

    cfa_samples = None
    if (eeg_dir / f"{pre}_recording-ecg_physio.tsv.gz").exists():
        ecg, st_e = read_physio(eeg_dir, pre, "ecg")
        cfa_samples = np.round(r_peaks(ecg["ecg_lead_II"].to_numpy()) + st_e * FS).astype(int)
        eeg_b = sosfiltfilt(butter(4, [5, 30], "band", fs=FS, output="sos"), eeg, axis=1)

    segs = [("all", 0, n)] + [(f"{a // (60 * FS)}-{a // (60 * FS) + SEG_MIN}min", a, a + SEG_MIN * 60 * FS)
                              for a in range(0, n, SEG_MIN * 60 * FS)]
    for name, a, b in segs:
        r = {"sub": sub, "ses": ses, "segment": name}
        if blink_samples is not None:
            on = blink_samples[(blink_samples >= a) & (blink_samples < b)]
            r["blink_lag_s"], r["blink_dominance"], r["n_blinks"] = xcorr_lag(fp_d, on, BLINK_MAX_LAG_S, MIN_BLINKS)
        if cfa_samples is not None:
            on = cfa_samples[(cfa_samples >= a) & (cfa_samples < b)]
            r["cfa_lag_s"], r["cfa_dominance"], r["n_rpeaks"] = xcorr_lag(eeg_b, on, CFA_MAX_LAG_S, MIN_RPEAKS)
        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--bids-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/sync_check"))
    ap.add_argument("--only", nargs="*", default=None, metavar="NN:SES",
                    help="e.g. 06:neutral 06:ecologico")
    a = ap.parse_args()
    jobs = ([tuple(o.split(":")) for o in a.only] if a.only else
            [(p.parent.parent.name[4:], p.parent.name[4:])
             for p in sorted(a.bids_root.glob("sub-*/ses-*/eeg"))])
    rows = []
    for sub, ses in jobs:
        try:
            rr = check_session(a.bids_root, sub, ses)
        except Exception as exc:
            rr = [{"sub": sub, "ses": ses, "segment": "all", "error": repr(exc)}]
        rows += rr
        for r in rr[:1]:
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    df = pd.DataFrame(rows)
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "sync_check.tsv", sep="\t", index=False, float_format="%.4f")

    seg = df[df.segment != "all"]
    print(f"\nPer 10-min segment, reliable estimates only (dominance >= {MIN_DOMINANCE:g}):")
    for col, zc in [("blink_lag_s", "blink_dominance"), ("cfa_lag_s", "cfa_dominance")]:
        if col in seg:
            v = seg.loc[seg[zc] >= MIN_DOMINANCE, col]
            print(f"  {col:12s} n={len(v):3d}  median={v.median():+.3f} s  "
                  f"P5-P95=[{v.quantile(.05):+.3f}, {v.quantile(.95):+.3f}] s  "
                  f"|lag - median| > 0.25 s: {int((np.abs(v - v.median()) > 0.25).sum())}")


if __name__ == "__main__":
    main()
