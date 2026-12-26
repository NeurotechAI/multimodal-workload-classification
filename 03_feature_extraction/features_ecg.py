"""
features_ecg.py — ECG / HRV features, one row per block.
==========================================================================
Computes, over the usable span of each n-back block (~56 s, ~70 beats):

  Time-domain HRV (7):   meanRR_ms, RR_sd_ms, RMSSD_ms, pNN50_pct,
                         CV_RR, meanHR_bpm, sdHR_bpm
  Poincare (3):          SD1_ms, SD2_ms, SD1_SD2
  Morphological (4):     LeadII_amplitude_mean_uV, LeadII_amplitude_std_uV,
                         Twave_amplitude_uV, beat_template_std_uV

Signal-quality and beat-count metrics are computed too, but returned
separately: they are QC, not physiology, and a beat count at a fixed window
length is heart rate by construction (AUDIT.md H8).

What is deliberately NOT computed
---------------------------------
Frequency-domain HRV (VLF / LF / HF / LF_HF / LFn / HFn / total_power) and
DFA_alpha1.  At a 56 s record the LF band (0.04-0.15 Hz) spans 2.2 cycles and
VLF less than one, so neither is resolvable; total power was algebraically
identical to the RR variance (Pearson r = 0.999996 against sdRR^2, because the
Lomb-Scargle PSD was renormalised to it); HF, at 8.4 cycles of its lowest
frequency, correlated rho = +0.96 with RMSSD, which IS validated at this
length; and DFA_alpha1 needs >= 500 beats, so its guard fired in 100.00% of
windows and the column was entirely NaN.  Removing them also removes the
Lomb-Scargle code path, which paired RR values with the wrong timestamps
whenever the physiological filter dropped an interval (3.78% of windows).
See AUDIT.md H9.

Naming note
-----------
``RR_sd_ms`` was previously ``sdRR_ms`` and documented as SDNN.  It is the
standard deviation of the RR intervals within the block span; it is NOT
clinical SDNN, which is defined over 5 min and indexes variability components
this record length cannot contain.  Renamed so the column means what it says.
"""

import gzip
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt
from scipy.stats import kurtosis

from config_step03 import (
    ECG_FS, ECG_BEAT_WIN_S, ECG_TWAVE_WIN_S,
    ECG_RR_MIN_MS, ECG_RR_MAX_MS, SLOW_MIN_DURATION_S,
)

log = logging.getLogger(__name__)

PRIMARY = "LeadII"

TIME_KEYS = ["meanRR_ms", "RR_sd_ms", "RMSSD_ms", "pNN50_pct",
             "CV_RR", "meanHR_bpm", "sdHR_bpm"]
POINCARE_KEYS = ["SD1_ms", "SD2_ms", "SD1_SD2"]
MORPH_KEYS = ["LeadII_amplitude_mean_uV", "LeadII_amplitude_std_uV",
              "Twave_amplitude_uV", "beat_template_std_uV"]
QC_KEYS = ["pSQI", "kSQI", "pct_clean_beats", "n_beats_clean",
           "n_beats_total", "pct_artefact", "rr_valid_count",
           "beat_corr_mean", "recording_quality"]

FEATURE_KEYS = TIME_KEYS + POINCARE_KEYS + MORPH_KEYS

# Fewest pairs of adjacent valid RR intervals for RMSSD, pNN50 and Poincare
# (3, the threshold Poincare already had); fewer -> NaN.  Only blocks with
# most beats flagged reach it -- a normal ~56 s block has ~70 pairs.
MIN_SUCC_PAIRS = 3


# ──────────────────────────────────────────────────────────────────────────
# Signal helpers
# ──────────────────────────────────────────────────────────────────────────

def _bandpass(x, lo=0.5, hi=40, fs=ECG_FS, order=4):
    nyq = fs / 2
    b, a = butter(order, [lo / nyq, hi / nyq], btype="band")
    return filtfilt(b, a, x)


def _pSQI(x, fs=ECG_FS):
    """Power-spectral quality index: QRS-band power / total 5–40 Hz power."""
    freqs = np.fft.rfftfreq(len(x), 1 / fs)
    power = np.abs(np.fft.rfft(x)) ** 2
    qrs = power[(freqs >= 5) & (freqs <= 15)].sum()
    full = power[(freqs >= 5) & (freqs <= 40)].sum()
    return float(qrs / full) if full > 0 else 0.0


def _kSQI(x):
    """Kurtosis-based quality index."""
    return float(kurtosis(x, fisher=False))


# ──────────────────────────────────────────────────────────────────────────
# Time-domain and Poincare HRV
# ──────────────────────────────────────────────────────────────────────────

def time_domain_hrv(rr_ms, succ_diff=None):
    """Time-domain HRV from clean RR intervals (ms).

    *succ_diff*: differences between ADJACENT valid intervals (RR_{i+1} - RR_i
    with both intervals valid and consecutive in the beat sequence).  RMSSD and
    pNN50 are defined on these only.  If None, every interval in *rr_ms* is
    taken to be adjacent to the next one.
    """
    if len(rr_ms) < 2:
        return {k: np.nan for k in TIME_KEYS}
    diff = np.diff(rr_ms) if succ_diff is None else np.asarray(succ_diff, dtype=float)
    return {
        "meanRR_ms":  float(np.mean(rr_ms)),
        "RR_sd_ms":   float(np.std(rr_ms, ddof=1)),
        "RMSSD_ms":   float(np.sqrt(np.mean(diff ** 2))) if len(diff) >= MIN_SUCC_PAIRS else np.nan,
        "pNN50_pct":  (float(np.sum(np.abs(diff) > 50) / len(diff) * 100)
                       if len(diff) >= MIN_SUCC_PAIRS else np.nan),
        "CV_RR":      float(np.std(rr_ms, ddof=1) / np.mean(rr_ms)),
        "meanHR_bpm": float(60000 / np.mean(rr_ms)),
        "sdHR_bpm":   float(np.std(60000 / rr_ms, ddof=1)),
    }


def poincare_hrv(rr_ms, pairs=None):
    """Poincare plot descriptors SD1, SD2 and their ratio.

    *pairs*: (RR_i, RR_{i+1}) arrays of ADJACENT valid intervals (see
    time_domain_hrv).  If None, consecutive entries of *rr_ms*.
    """
    rr1, rr2 = (rr_ms[:-1], rr_ms[1:]) if pairs is None else pairs
    if len(rr1) < MIN_SUCC_PAIRS:
        return {k: np.nan for k in POINCARE_KEYS}
    sd1 = float(np.std((rr2 - rr1) / np.sqrt(2), ddof=1))
    sd2 = float(np.std((rr2 + rr1) / np.sqrt(2), ddof=1))
    return {"SD1_ms": sd1, "SD2_ms": sd2, "SD1_SD2": sd1 / (sd2 + 1e-12)}


# ──────────────────────────────────────────────────────────────────────────
# Morphological features (Lead II)
# ──────────────────────────────────────────────────────────────────────────

def morphological_features(ecg, peak_samples, fs=ECG_FS):
    """Beat morphology from a Lead II segment.

    ecg          : 1-D array of Lead II samples for the span
    peak_samples : R-peak indices into *ecg*
    """
    if len(peak_samples) < 2 or ecg is None or len(ecg) == 0:
        return {k: np.nan for k in MORPH_KEYS}

    win = int(ECG_BEAT_WIN_S * fs)
    beats = [ecg[p - win: p + win]
             for p in peak_samples
             if p - win >= 0 and p + win < len(ecg)]
    if len(beats) < 2:
        return {k: np.nan for k in MORPH_KEYS}

    beats_arr = np.array(beats)
    template = beats_arr.mean(axis=0)
    center = len(template) // 2

    amps = [ecg[p] for p in peak_samples if 0 <= p < len(ecg)]
    amp_mean = float(np.mean(amps))
    amp_std = float(np.std(amps, ddof=1)) if len(amps) > 1 else np.nan
    beat_std = float(np.std(beats_arr, axis=0).mean())

    baseline = float(np.median(template[:max(int(0.05 * fs), 1)]))

    # QRS_duration_ms is NOT computed.  The threshold-crossing estimate it used
    # was not a QRS duration: across 120 blocks from 5 subjects it saturated at
    # the +-80 ms search-window edge (p95 = 152.3 ms at every threshold tried)
    # and swung by a factor of three under the threshold parameter alone
    # (0.03 -> 152 ms, 0.05 -> 121 ms, 0.08 -> 94 ms, CV 0.14-0.38).  A real
    # QRS duration needs wavelet delineation of Q-onset and S-offset.
    # See AUDIT.md I7.

    # T wave: peak deflection 200-400 ms after R, relative to baseline.
    # ECG_BEAT_WIN_S is 0.45 s so the full window fits inside the template.
    t_start = center + int(ECG_TWAVE_WIN_S[0] * fs)
    t_end = min(center + int(ECG_TWAVE_WIN_S[1] * fs), len(template))
    t_amp = (float(template[t_start:t_end].max() - baseline)
             if t_end > t_start else np.nan)

    return {
        "LeadII_amplitude_mean_uV": amp_mean,
        "LeadII_amplitude_std_uV": amp_std,
        "Twave_amplitude_uV": t_amp,
        "beat_template_std_uV": beat_std,
    }


def quality_features(ecg, rpeaks_span, template_corr=None):
    """QC metrics.  Returned separately from the feature set (AUDIT.md H8)."""
    out = {k: np.nan for k in QC_KEYS}
    if ecg is not None and len(ecg) > 0:
        filt = _bandpass(ecg)
        out["pSQI"] = _pSQI(filt)
        out["kSQI"] = _kSQI(filt)
    n_total = len(rpeaks_span)
    out["n_beats_total"] = n_total
    if n_total > 0 and "artefact" in rpeaks_span.columns:
        n_clean = int((rpeaks_span["artefact"] == 0).sum())
        out["n_beats_clean"] = n_clean
        out["pct_clean_beats"] = float(n_clean / n_total * 100)
        out["pct_artefact"] = float(rpeaks_span["artefact"].sum() / n_total * 100)
    if template_corr is not None and len(template_corr):
        out["beat_corr_mean"] = float(np.nanmean(template_corr))
    return out


# ──────────────────────────────────────────────────────────────────────────
# I/O
# ──────────────────────────────────────────────────────────────────────────

def _load_ecg(ecg_dir, prefix):
    """Load the preprocessed ECG and the R-peak events for a session."""
    ecg_dir = Path(ecg_dir)
    sig_path = ecg_dir / f"{prefix}_desc-preproc_ecg.tsv.gz"
    rp_path = ecg_dir / f"{prefix}_desc-rpeaks_events.tsv"

    sig = None
    if sig_path.exists():
        with gzip.open(sig_path, "rt") as fh:
            sig = pd.read_csv(fh, sep="\t", na_values=["n/a"])
    rp = (pd.read_csv(rp_path, sep="\t", na_values=["n/a"])
          if rp_path.exists() else None)
    return sig, rp


# ──────────────────────────────────────────────────────────────────────────
# Block-level extraction
# ──────────────────────────────────────────────────────────────────────────

def extract_ecg_block_features(ecg_dir, prefix, spans, sub, ses,
                               time_offset=0.0):
    """One row of ECG features per block.

    Parameters
    ----------
    ecg_dir     : directory holding the Step 02 ECG outputs
    prefix      : "sub-XX_ses-YY_task-nback"
    spans       : DataFrame from windowing.block_spans(), in EEG time
    time_offset : subtract from span times to reach ECG time

    Returns (features DataFrame, qc DataFrame), one row per block each.
    """
    sig, rp = _load_ecg(ecg_dir, prefix)
    if sig is None or rp is None:
        log.warning("    ECG: missing signal or R-peaks — all features NaN")

    feat_rows, qc_rows = [], []
    for _, b in spans.iterrows():
        t0 = b["span_start"] - time_offset
        t1 = b["span_end"] - time_offset
        meta = {"sub": sub, "ses": ses,
                "block_idx": int(b["block_idx"]),
                "block_level": int(b["block_level"]),
                "span_start": b["span_start"], "span_end": b["span_end"]}

        feats = {k: np.nan for k in FEATURE_KEYS}
        qc = {k: np.nan for k in QC_KEYS}

        if sig is not None and rp is not None and b["duration"] >= SLOW_MIN_DURATION_S:
            seg = sig[(sig["time_s"] >= t0) & (sig["time_s"] < t1)]
            ecg = seg[PRIMARY].to_numpy(dtype=float) if PRIMARY in seg.columns else None

            rw = rp[(rp["onset"] >= t0) & (rp["onset"] < t1)].sort_values("sample")
            clean = rw[rw["artefact"] == 0] if "artefact" in rw.columns else rw
            peaks = np.sort(clean["sample"].to_numpy(dtype=float)).astype(int)

            # RR intervals between CONSECUTIVE detected beats; an interval is
            # dropped if either of its beats is flagged as an artefact (same
            # rule as Step 02, ecg.rr_intervals).  Differencing the clean beats
            # only -- the previous code -- turned every dropped beat into one
            # spurious interval spanning two real ones (1.6 % of all RR, 22 %
            # in sub-08 ecologico), inflating RMSSD and SDNN.  (2026-10-19)
            all_samples = rw["sample"].to_numpy(dtype=float)
            art = (rw["artefact"].to_numpy(dtype=int).astype(bool)
                   if "artefact" in rw.columns else np.zeros(len(rw), bool))
            rr_all = np.diff(all_samples) / ECG_FS * 1000
            valid = (~(art[:-1] | art[1:])
                     & (rr_all > ECG_RR_MIN_MS) & (rr_all < ECG_RR_MAX_MS))
            rr_ms = rr_all[valid]

            # Successive differences (RMSSD, pNN50) and Poincare pairs only
            # between ADJACENT valid intervals.  Differencing the compacted
            # rr_ms -- the 2026-10-19 code -- paired intervals on either side
            # of every dropped one: on the pre-ICA run, RMSSD was off by >10 %
            # in 23 of 346 analysed blocks and by up to +272 %, nearly all in
            # ecological sessions with many artefact beats.  (2026-10-20)
            adj = valid[:-1] & valid[1:]
            succ_diff = np.diff(rr_all)[adj]
            pairs = (rr_all[:-1][adj], rr_all[1:][adj])

            feats.update(time_domain_hrv(rr_ms, succ_diff))
            feats.update(poincare_hrv(rr_ms, pairs))

            if ecg is not None and len(seg) > 0:
                samp0 = int(round(seg["time_s"].iloc[0] * ECG_FS))
                local = peaks - samp0
                local = local[(local >= 0) & (local < len(ecg))]
                feats.update(morphological_features(ecg, local))

            qc = quality_features(ecg, rw, clean.get("corr_template"))
            qc["rr_valid_count"] = len(rr_ms)
            qc["recording_quality"] = int(
                (qc.get("pct_clean_beats") or 0) >= 80 and len(rr_ms) >= 20
            )

        feat_rows.append({**meta, **feats})
        qc_rows.append({**meta, **qc})

    return pd.DataFrame(feat_rows), pd.DataFrame(qc_rows)
