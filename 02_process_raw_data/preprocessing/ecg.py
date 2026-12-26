"""
ecg.py — ECG signal processing (Bitbrain Versatile Bio).
==========================================================
Reads raw BIDS ECG physio files (2-lead, 256 Hz), reconstructs 6 limb
leads via Einthoven identities, applies a filter cascade (HP → LP →
Notch), detects R-peaks (Pan–Tompkins), and annotates beat quality.

Samples the amplifier lost are n/a in the raw physio (since 2026-10-20 the
BIDS conversion places the ECG on a uniform 256 Hz grid of the session's
common LSL clock, 00_transform_BIDS/lsl_clock.py).  They are linearly
interpolated before filtering, and the beats on either side of each gap are
flagged as artefacts, so no RR interval spans a gap.

Block metadata parsing is handled by preprocessing/blocks.py (shared
across modalities).  This module does not produce block-level outputs;
block segmentation happens in Step 03 via the shared window grid.

Input (raw BIDS):
  sub-XX/ses-YY/eeg/
    sub-XX_ses-YY_task-nback_recording-ecg_physio.tsv.gz  (no header, V)
    sub-XX_ses-YY_task-nback_recording-ecg_physio.json

Outputs per session (data/processed/sub-XX/ses-YY/ecg/):
    sub-XX_ses-YY_task-nback_desc-rawrecon_ecg.tsv.gz   6-lead raw (µV)
    sub-XX_ses-YY_task-nback_desc-rawrecon_ecg.json
    sub-XX_ses-YY_task-nback_desc-preproc_ecg.tsv.gz    6-lead filtered
    sub-XX_ses-YY_task-nback_desc-preproc_ecg.json
    sub-XX_ses-YY_task-nback_desc-rpeaks_events.tsv     R-peak events
    sub-XX_ses-YY_task-nback_desc-rpeaks_events.json
"""

import gzip
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, find_peaks
from scipy.stats import pearsonr

from config import (
    TASK,
    ECG_FS, ECG_HP_FREQ, ECG_LP_FREQ, ECG_NOTCH_FREQ, ECG_NOTCH_Q,
    ECG_FILTER_ORDER,
    ECG_RPEAK_MIN_DISTANCE_S, ECG_RPEAK_PROMINENCE_STD,
    ECG_ARTEFACT_CORR_THRESH,
)

log = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────
# Constants (module-internal)
# ──────────────────────────────────────────────────────────────────────────

V_TO_UV = 1_000_000   # Volts → microvolts
LEADS_OUT = ["LeadI", "LeadII", "LeadIII", "aVR", "aVL", "aVF"]


# ──────────────────────────────────────────────────────────────────────────
# Lead reconstruction
# ──────────────────────────────────────────────────────────────────────────

def reconstruct_leads(lead_I_V: np.ndarray, lead_II_V: np.ndarray) -> pd.DataFrame:
    """Convert Volt measurements to µV and reconstruct all 6 limb leads
    using Einthoven's Law: Lead III = Lead II − Lead I."""
    I  = lead_I_V  * V_TO_UV
    II = lead_II_V * V_TO_UV

    III = II - I
    aVR = -(I + II) / 2.0
    aVL = (2 * I  - II) / 2.0
    aVF = (2 * II - I ) / 2.0

    return pd.DataFrame({
        "LeadI": I, "LeadII": II, "LeadIII": III,
        "aVR": aVR, "aVL": aVL, "aVF": aVF,
    })


# ──────────────────────────────────────────────────────────────────────────
# Filter cascade
# ──────────────────────────────────────────────────────────────────────────

def _hp(fs=ECG_FS):
    nyq = fs / 2
    return butter(ECG_FILTER_ORDER, ECG_HP_FREQ / nyq, btype="high")

def _lp(fs=ECG_FS):
    nyq = fs / 2
    return butter(ECG_FILTER_ORDER, ECG_LP_FREQ / nyq, btype="low")

def _notch(fs=ECG_FS):
    nyq = fs / 2
    return iirnotch(ECG_NOTCH_FREQ / nyq, ECG_NOTCH_Q)

def filter_signal(x: np.ndarray, fs: int = ECG_FS) -> np.ndarray:
    """HP → LP → Notch filter cascade (zero-phase)."""
    b, a = _hp(fs);    x = filtfilt(b, a, x)
    b, a = _lp(fs);    x = filtfilt(b, a, x)
    b, a = _notch(fs);  x = filtfilt(b, a, x)
    return x

def filter_all_leads(leads_df: pd.DataFrame) -> pd.DataFrame:
    """Apply filter cascade to every lead independently."""
    out = {}
    for lead in LEADS_OUT:
        out[lead] = filter_signal(leads_df[lead].values)
    return pd.DataFrame(out)


# ──────────────────────────────────────────────────────────────────────────
# R-peak detection & artefact annotation
# ──────────────────────────────────────────────────────────────────────────

def _pan_tompkins_envelope(ecg: np.ndarray, fs: int = ECG_FS) -> np.ndarray:
    """Pan–Tompkins QRS detection envelope (bandpass → derivative →
    squaring → moving-window integration)."""
    nyq = fs / 2

    # Band-pass 5–15 Hz
    b, a = butter(2, [5.0 / nyq, 15.0 / nyq], btype="band")
    ecg_bp = filtfilt(b, a, ecg)

    # Derivative (5-point central difference)
    diff_kernel = np.array([-1, -2, 0, 2, 1], dtype=float) / (8.0 / fs)
    ecg_diff = np.convolve(ecg_bp, diff_kernel, mode="same")

    # Squaring
    ecg_sq = ecg_diff ** 2

    # Moving-window integration (150 ms)
    win_len = int(0.150 * fs)
    kernel = np.ones(win_len) / win_len
    ecg_mwi = np.convolve(ecg_sq, kernel, mode="same")

    return ecg_mwi


def detect_rpeaks(ecg_filt: np.ndarray, fs: int = ECG_FS) -> np.ndarray:
    """Detect R-peaks in filtered Lead II using Pan–Tompkins (1985).

    Peaks of the Pan–Tompkins envelope separated by at least
    ECG_RPEAK_MIN_DISTANCE_S and with a prominence of at least
    ECG_RPEAK_PROMINENCE_STD robust (MAD-based) standard deviations of the
    envelope.  Peaks are refined to the absolute maximum of the filtered
    signal within ±20 ms.

    A second, amplitude-only detector on |ECG| used to run in parallel, and
    whichever found more beats was kept.  It was removed for the paper
    (2026-10-19): it was selected in 36 of 44 analysed sessions, nearly
    always by adding beats that the template check then flagged as
    artefacts, and Pan–Tompkins alone gave an equal or higher share of
    clean beats in 42 of 44 sessions (06_paper_analyses/ecg_rpeak_detector_check.py).
    """
    min_dist = int(fs * ECG_RPEAK_MIN_DISTANCE_S)

    # --- Pan–Tompkins envelope ---
    envelope = _pan_tompkins_envelope(ecg_filt, fs)
    env_mad = float(np.median(np.abs(envelope - np.median(envelope))))
    env_noise = env_mad * 1.4826  # robust σ
    peaks, _ = find_peaks(
        envelope,
        distance=min_dist,
        prominence=env_noise * ECG_RPEAK_PROMINENCE_STD,
    )

    # --- Refine to absolute max within ±20 ms ---
    refine_win = int(0.020 * fs)
    refined = []
    for p in peaks:
        lo = max(0, p - refine_win)
        hi = min(len(ecg_filt) - 1, p + refine_win)
        refined.append(lo + int(np.argmax(np.abs(ecg_filt[lo:hi + 1]))))
    return np.array(refined, dtype=int)


def annotate_beats(ecg_filt: np.ndarray, peaks: np.ndarray,
                   fs: int = ECG_FS) -> tuple:
    """Compute beat-to-template Pearson correlation for each beat.

    Returns (corrs, artefact_mask) aligned to *peaks*.
    Beats with corr < ECG_ARTEFACT_CORR_THRESH are flagged.

    Two-pass robust template with adaptive window:
      Window capped at 40 % of median RR interval (bounds: 100–300 ms).
      Pass 1: median template from all beats.
      Pass 2: final template from top 50 % by pass-1 correlation.
    """
    # Adaptive window: 40 % of median RR, capped 100–300 ms
    if len(peaks) >= 3:
        rr_samps = np.diff(peaks)
        median_rr = float(np.median(rr_samps))
        win_samps = int(median_rr * 0.40)
        win_min = int(0.10 * fs)
        win_max = int(0.30 * fs)
        win = max(win_min, min(win_samps, win_max))
    else:
        win = int(0.30 * fs)  # fallback

    beats, valid_idx = [], []
    for i, p in enumerate(peaks):
        if p - win >= 0 and p + win < len(ecg_filt):
            beats.append(ecg_filt[p - win: p + win])
            valid_idx.append(i)

    corrs = np.full(len(peaks), np.nan)
    artefact = np.ones(len(peaks), dtype=bool)  # default: flag everything

    if len(beats) >= 3:
        beats_arr = np.array(beats)

        # Amplitude normalisation
        ranges = np.ptp(beats_arr, axis=1, keepdims=True)
        ranges[ranges < 1e-6] = 1.0
        beats_norm = beats_arr / ranges

        # Pass 1: robust median template
        median_template = np.median(beats_norm, axis=0)
        corrs_pass1 = np.array([
            pearsonr(b, median_template)[0] for b in beats_norm
        ])

        # Pass 2: final template from best 50 %
        threshold_p1 = np.percentile(corrs_pass1, 50)
        good_mask = corrs_pass1 >= threshold_p1
        if good_mask.sum() >= 3:
            final_template = beats_norm[good_mask].mean(axis=0)
        else:
            final_template = median_template

        # Final correlation
        corrs_v = np.array([
            pearsonr(b, final_template)[0] for b in beats_norm
        ])
        for i, vi in enumerate(valid_idx):
            corrs[vi] = corrs_v[i]
            artefact[vi] = corrs_v[i] < ECG_ARTEFACT_CORR_THRESH

    return corrs, artefact


def flag_beats_near_gaps(peaks: np.ndarray, artefact: np.ndarray,
                         missing: np.ndarray) -> np.ndarray:
    """Flag as artefacts the beats around acquisition gaps.

    *missing* marks samples with no recorded value (interpolated in
    load_physio).  A beat detected inside a gap is not real, and an interval
    between two beats with a gap in between is not a real RR interval (beats
    may be missing in the gap).  Both beats of such an interval are flagged;
    rr_intervals() and Step 03 drop every interval that touches a flagged
    beat.
    """
    art = artefact.copy()
    if len(peaks) == 0 or not missing.any():
        return art
    art |= missing[peaks]
    if len(peaks) >= 2:
        cs = np.concatenate([[0], np.cumsum(missing)])
        spans_gap = (cs[peaks[1:] + 1] - cs[peaks[:-1]]) > 0
        art[:-1] |= spans_gap
        art[1:] |= spans_gap
    return art


def rr_intervals(peaks: np.ndarray, artefact: np.ndarray,
                 fs: int = ECG_FS) -> tuple:
    """Compute RR intervals (ms) and a flag array.

    An interval is flagged if either adjacent beat is an artefact
    or the interval falls outside the 300–1500 ms physiological range.
    """
    rr = np.diff(peaks) / fs * 1000
    flag = artefact[:-1] | artefact[1:]
    flag = flag | (rr < 300) | (rr > 1500)
    return rr, flag


# ──────────────────────────────────────────────────────────────────────────
# I/O helpers
# ──────────────────────────────────────────────────────────────────────────

def load_physio(tsv_gz_path, json_path=None):
    """Load *_recording-ecg_physio.tsv.gz (no header, 2 cols: Lead I, II).

    n/a samples (lost by the amplifier) are linearly interpolated so the
    filters see a continuous signal.

    Returns (lead_I_V, lead_II_V, sidecar_meta, missing), *missing* being the
    boolean mask of the interpolated samples.
    """
    meta = {}
    if json_path is not None and Path(json_path).exists():
        with open(json_path) as fh:
            meta = json.load(fh)

    with gzip.open(tsv_gz_path, "rt") as fh:
        raw = pd.read_csv(fh, sep="\t", header=None, names=["lead_I", "lead_II"],
                          na_values=["n/a"])

    # Acquisition gaps and sensor drop-outs: linear inside, nearest at the ends
    missing = raw.isna().any(axis=1).to_numpy()
    raw = raw.interpolate(method="linear", limit_area="inside").ffill().bfill()

    return raw["lead_I"].values, raw["lead_II"].values, meta, missing


# ──────────────────────────────────────────────────────────────────────────
# Output writers
# ──────────────────────────────────────────────────────────────────────────

def _write_rawrecon(raw_df, t, out_dir, prefix, meta_in):
    """Write raw reconstructed ECG (pre-filter) as BIDS tsv.gz + JSON."""
    stem = f"{prefix}_desc-rawrecon_ecg"
    tsv_gz = out_dir / f"{stem}.tsv.gz"

    out_df = pd.DataFrame({"time_s": t})
    for lead in LEADS_OUT:
        out_df[lead] = raw_df[lead].values

    with gzip.open(tsv_gz, "wt") as fh:
        out_df.to_csv(fh, sep="\t", index=False, float_format="%.6f")

    sidecar = {
        "SamplingFrequency": ECG_FS,
        "StartTime": meta_in.get("StartTime", 0.0),
        "Columns": ["time_s"] + LEADS_OUT,
        "Units": {"time_s": "s", **{l: "uV" for l in LEADS_OUT}},
        "Description": (
            "Raw reconstructed ECG before filtering. "
            "LeadI, LeadII: direct measurements (V→µV). "
            "LeadIII, aVR, aVL, aVF: Einthoven identities."
        ),
    }
    with open(out_dir / f"{stem}.json", "w") as fh:
        json.dump(sidecar, fh, indent=2)

    return tsv_gz


def _write_preproc(filt_df, t, out_dir, prefix, meta_in):
    """Write filtered 6-lead ECG as BIDS tsv.gz + JSON."""
    stem = f"{prefix}_desc-preproc_ecg"
    tsv_gz = out_dir / f"{stem}.tsv.gz"

    out_df = pd.DataFrame({"time_s": t})
    for lead in LEADS_OUT:
        out_df[lead] = filt_df[lead].values

    with gzip.open(tsv_gz, "wt") as fh:
        out_df.to_csv(fh, sep="\t", index=False, float_format="%.6f")

    sidecar = {
        "SamplingFrequency": ECG_FS,
        "StartTime": meta_in.get("StartTime", 0.0),
        "Columns": ["time_s"] + LEADS_OUT,
        "Units": {"time_s": "s", **{l: "uV" for l in LEADS_OUT}},
        "FilteringDescription": {
            "HighPass": f"Butterworth {ECG_HP_FREQ} Hz order {ECG_FILTER_ORDER}",
            "LowPass": f"Butterworth {ECG_LP_FREQ} Hz order {ECG_FILTER_ORDER}",
            "Notch": f"IIR notch {ECG_NOTCH_FREQ} Hz Q={ECG_NOTCH_Q}",
        },
        "LeadDerivation": (
            "LeadI, LeadII: direct measurements (V→µV). "
            "LeadIII, aVR, aVL, aVF: Einthoven identities."
        ),
        "Manufacturer": "Bitbrain",
        "ManufacturersModelName": "Bitbrain Versatile Bio",
    }
    with open(out_dir / f"{stem}.json", "w") as fh:
        json.dump(sidecar, fh, indent=2)

    return tsv_gz


def _write_rpeaks(peaks, artefact, corrs, t, out_dir, prefix,
                  ecg_amplitude):
    """Write R-peak event file (BIDS *_events.tsv convention)."""
    stem = f"{prefix}_desc-rpeaks_events"

    rows = []
    for i, p in enumerate(peaks):
        rows.append({
            "onset": round(float(t[p]), 6),
            "offset": round(float(t[p]), 6),
            "duration": 0.0,
            "trial_type": "R_peak",
            "sample": int(p),
            "amplitude_uV": (
                round(float(ecg_amplitude[p]), 2)
                if ecg_amplitude is not None and 0 <= p < len(ecg_amplitude)
                else "n/a"
            ),
            "corr_template": (
                round(float(corrs[i]), 4)
                if not np.isnan(corrs[i]) else "n/a"
            ),
            "artefact": int(artefact[i]),
        })

    ev_df = pd.DataFrame(rows)
    tsv_path = out_dir / f"{stem}.tsv"
    ev_df.to_csv(tsv_path, sep="\t", index=False)

    ev_json = {
        "onset": {"Description": "R-peak onset relative to recording start (s)"},
        "offset": {"Description": "Same as onset (point event)"},
        "duration": {"Description": "0 — point event"},
        "trial_type": {"Description": "Always R_peak"},
        "sample": {"Description": "Sample index in the filtered ECG"},
        "amplitude_uV": {"Description": (
            "Filtered Lead II amplitude at R-peak (µV). "
            "Lead II has the largest QRS deflection."
        )},
        "corr_template": {"Description": "Pearson r with mean beat template"},
        "artefact": {"Description": (
            f"1 if corr < {ECG_ARTEFACT_CORR_THRESH}, or the beat lies inside or "
            "next to an acquisition gap (samples lost by the amplifier)"
        )},
    }
    with open(out_dir / f"{stem}.json", "w") as fh:
        json.dump(ev_json, fh, indent=2)

    return tsv_path


# ──────────────────────────────────────────────────────────────────────────
# Per-session driver
# ──────────────────────────────────────────────────────────────────────────

def preprocess_ecg_session(sub_id, ses_id, bids_root, output_root):
    """Process one ECG session: reconstruct → filter → R-peaks → save.

    Parameters
    ----------
    sub_id, ses_id : str  (e.g. "01", "neutral")
    bids_root   : Path — raw BIDS root
    output_root : Path — processed data root

    Returns
    -------
    dict with status and summary info, or None if files missing.
    """
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"

    eeg_dir = Path(bids_root) / participant / session / "eeg"
    physio_gz = eeg_dir / f"{prefix}_recording-ecg_physio.tsv.gz"
    physio_json = eeg_dir / f"{prefix}_recording-ecg_physio.json"

    if not physio_gz.exists():
        log.warning(f"  ECG: no physio file at {physio_gz} — skipped")
        return None

    log.info(f"  ECG: processing {participant} / {session}")

    # 1. Load raw physio
    lead_I_V, lead_II_V, meta, missing = load_physio(
        physio_gz, physio_json if physio_json.exists() else None,
    )
    n_samples = len(lead_I_V)
    start_time = float(meta.get("StartTime", 0.0))
    log.info(f"    Raw: {n_samples:,} samples, StartTime={start_time:.4f}s, "
             f"{int(missing.sum()) / ECG_FS:.2f} s missing (interpolated)")

    # 2. Lead reconstruction (V → µV, Einthoven)
    log.info("    Step 1 — lead reconstruction (V→µV, Einthoven)")
    raw_leads = reconstruct_leads(lead_I_V, lead_II_V)
    t = np.arange(n_samples) / ECG_FS

    # 3. Filter cascade
    log.info(f"    Step 2 — filter cascade: HP {ECG_HP_FREQ}Hz → "
             f"LP {ECG_LP_FREQ}Hz → Notch {ECG_NOTCH_FREQ}Hz")
    filt_leads = filter_all_leads(raw_leads)

    # 4. R-peak detection on Lead II
    log.info("    Step 3 — R-peak detection (Lead II, Pan–Tompkins)")
    ecg_filt = filt_leads["LeadII"].values
    peaks = detect_rpeaks(ecg_filt)
    corrs, artefact = annotate_beats(ecg_filt, peaks)
    n_art_template = int(artefact.sum())
    artefact = flag_beats_near_gaps(peaks, artefact, missing)
    n_gap_flagged = int(artefact.sum()) - n_art_template
    rr_ms, rr_flag = rr_intervals(peaks, artefact)

    n_clean = int((~artefact).sum())
    n_art = int(artefact.sum())
    rr_clean = rr_ms[~rr_flag]
    mean_hr = (round(float(60000 / rr_clean.mean()), 1)
               if len(rr_clean) else float("nan"))
    sdnn = (round(float(rr_clean.std()), 2)
            if len(rr_clean) > 1 else float("nan"))
    rmssd = (round(float(np.sqrt(np.mean(np.diff(rr_clean) ** 2))), 2)
             if len(rr_clean) > 2 else float("nan"))
    pct_clean = round(n_clean / max(len(peaks), 1) * 100, 1)

    log.info(f"    Beats: {len(peaks)} total, {n_clean} clean ({pct_clean}%), "
             f"{n_art} artefact ({n_gap_flagged} of them next to acquisition gaps)")
    log.info(f"    HR={mean_hr} bpm  SDNN={sdnn} ms  RMSSD={rmssd} ms")

    # 5. Write outputs
    out_dir = Path(output_root) / participant / session / "ecg"
    out_dir.mkdir(parents=True, exist_ok=True)

    _write_rawrecon(raw_leads, t, out_dir, prefix, meta)
    _write_preproc(filt_leads, t, out_dir, prefix, meta)
    _write_rpeaks(peaks, artefact, corrs, t, out_dir, prefix,
                  ecg_amplitude=ecg_filt)

    log.info(f"    Saved → {out_dir}")

    return {
        "modality": "ecg",
        "sub": sub_id,
        "ses": ses_id,
        "status": "ok",
        "n_samples": n_samples,
        "missing_s": round(int(missing.sum()) / ECG_FS, 3),
        "duration_s": round(float(t[-1]), 1),
        "n_beats_total": len(peaks),
        "n_beats_clean": n_clean,
        "n_beats_artefact": n_art,
        "n_beats_gap_flagged": n_gap_flagged,
        "pct_beats_clean": pct_clean,
        "mean_hr_bpm": mean_hr,
        "sdnn_ms": sdnn,
        "rmssd_ms": rmssd,
    }
