"""
features_eeg.py — EEG feature extraction (per-channel + regional + asymmetry).
===============================================================================
Reads the preprocessed continuous .fif (Step 02) and the shared window grid,
then extracts features per 2-second window matching the colleague's
04_extract_eeg_epoch_features.py.

Feature groups
--------------
TEMPORAL (11 features × 22 channels = 242)
  Mean_uV, SD_uV, RMS_uV, P2P_uV, Skewness, Kurtosis, LineLength_uV,
  ZCR_Hz, Hjorth_Activity_uV2, Hjorth_Mobility, Hjorth_Complexity

SPECTRAL (27 features × 22 channels = 594)
  TotalPower_1_40_uV2, SpectralEntropy_1_40, SpectralEdge95_1_40_Hz,
  AperiodicSlope_2_40, AlphaPeak_8_12_Hz
  Per band (Delta, Theta, Alpha, Beta, Gamma):
    AbsPower_{band}_uV2, RelPower_{band}_pct, DE_{band}
  Ratios (8):
    Ratio_Theta_Alpha, Ratio_Theta_Beta, Ratio_Beta_Alpha,
    Ratio_Alpha_Beta, Engagement_Beta_AlphaTheta,
    Ratio_ThetaAlpha_Gamma, Ratio_Theta_AlphaBeta, Ratio_Beta_ThetaAlpha

REGIONAL (6 regions x 27 spectral features ~162)
  Prefrontal, Frontal, Central, Temporal, Parietal, Occipital
  + EEGREG_MWL_FrontalTheta_ParietalAlpha  (key workload index)

ASYMMETRY (6 electrode pairs x 5 bands = 30)
  log(right_power) - log(left_power) for Fp2/Fp1, AF8/AF7, F4/F3,
  F8/F7, T8/T7, P4/P3

All absolute powers are in uV2/Hz (MNE V2/Hz x 1e12).
No re-filtering or re-referencing is performed here.

Architecture note
-----------------
The colleague works from per-block .fif + MNE Epochs objects.
This module works from the continuous preprocessed .fif + the shared
window grid -- same mathematics, different I/O path.
"""

from __future__ import annotations

import logging
import re
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import mne
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch

log = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────

EPS = 1e-20
V2_TO_UV2 = 1e12   # 1 V^2/Hz = 1e12 uV^2/Hz

# Five frequency bands (adds Gamma vs the old four-band config)
FREQ_BANDS: Dict[str, Tuple[float, float]] = {
    "Delta": (1.0,  4.0),
    "Theta": (4.0,  8.0),
    "Alpha": (8.0, 12.0),
    "Beta":  (13.0, 30.0),
    "Gamma": (30.0, 40.0),
}
TOTAL_BAND = (1.0, 40.0)
APERIODIC_SLOPE_BAND = (2.0, 40.0)

# Regions -- only channels actually present in the recording are used
REGION_CHANNELS: Dict[str, List[str]] = {
    "Prefrontal": ["FP1", "FP2"],
    "Frontal":    ["FP1", "FP2", "AF3", "AF4", "AF7", "AF8",
                   "F7", "F8", "F3", "F4", "FZ", "F9", "F10"],
    "Central":    ["FC1", "FC2", "FC5", "FC6", "C3", "C4", "CZ", "CP1", "CP2"],
    "Temporal":   ["FT7", "FT8", "T7", "T8", "TP7", "TP8"],
    "Parietal":   ["CP1", "CP2", "P3", "P4", "PZ"],
    "Occipital":  ["PO3", "PO4", "POZ", "O1", "O2", "OZ"],
}

# Asymmetry pairs: (right_channel, left_channel)
ASYMMETRY_PAIRS: List[Tuple[str, str]] = [
    ("Fp2", "Fp1"),
    ("AF8", "AF7"),
    ("F4",  "F3"),
    ("F8",  "F7"),
    ("T8",  "T7"),
    ("P4",  "P3"),
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _clean_name(name: str) -> str:
    """Safe column name: strip special chars, collapse underscores."""
    out = re.sub(r"[^A-Za-z0-9]+", "_", str(name).strip())
    return re.sub(r"_+", "_", out).strip("_") or "unknown"


def _channel_key(ch: str) -> str:
    """Uppercase alphanumeric key for channel-name matching."""
    return re.sub(r"[^A-Za-z0-9]", "", ch).upper()


def _safe_ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    return num / (den + EPS)


# ── Spectral helpers ──────────────────────────────────────────────────────────

def _bandpower(psds_uvhz: np.ndarray, freqs: np.ndarray,
               band: Tuple[float, float]) -> np.ndarray:
    """Trapezoid integration of PSD in a frequency band.

    psds_uvhz : (n_channels, n_freqs) in uV^2/Hz
    Returns   : (n_channels,) in uV^2
    """
    lo, hi = band
    hi = min(hi, float(freqs[-1]))
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 2:
        return np.full(psds_uvhz.shape[0], np.nan)
    # np.trapz was removed in NumPy 2.0 — use np.trapezoid, falling back
    # to np.trapz on older NumPy. Silently getting np.nan here would poison
    # every downstream spectral/asymmetry/regional feature (see the
    # try/except in _compute_window_features).
    _trap = getattr(np, "trapezoid", None) or np.trapz
    return _trap(psds_uvhz[:, mask], freqs[mask], axis=-1)


def _spectral_entropy(psds_uvhz: np.ndarray, freqs: np.ndarray,
                      band: Tuple[float, float]) -> np.ndarray:
    lo, hi = band
    hi = min(hi, float(freqs[-1]))
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 2:
        return np.full(psds_uvhz.shape[0], np.nan)
    p = psds_uvhz[:, mask].copy()
    p = p / (np.sum(p, axis=-1, keepdims=True) + EPS)
    ent = -np.sum(p * np.log(p + EPS), axis=-1)
    return ent / np.log(mask.sum())


def _spectral_edge(psds_uvhz: np.ndarray, freqs: np.ndarray,
                   band: Tuple[float, float], edge: float = 0.95) -> np.ndarray:
    lo, hi = band
    hi = min(hi, float(freqs[-1]))
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 2:
        return np.full(psds_uvhz.shape[0], np.nan)
    local = psds_uvhz[:, mask]
    local_freqs = freqs[mask]
    csum = np.cumsum(local, axis=-1)
    total = csum[:, -1]
    idx = np.argmax(csum >= (edge * total[:, None]), axis=-1)
    sef = local_freqs[idx].astype(float)
    sef[total <= EPS] = np.nan
    return sef


def _peak_frequency(psds_uvhz: np.ndarray, freqs: np.ndarray,
                    band: Tuple[float, float]) -> np.ndarray:
    lo, hi = band
    hi = min(hi, float(freqs[-1]))
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 1:
        return np.full(psds_uvhz.shape[0], np.nan)
    local_freqs = freqs[mask]
    return local_freqs[np.argmax(psds_uvhz[:, mask], axis=-1)].astype(float)


def _aperiodic_slope(psds_uvhz: np.ndarray, freqs: np.ndarray,
                     band: Tuple[float, float]) -> np.ndarray:
    """OLS slope of log10(PSD) ~ log10(freq), per channel."""
    lo, hi = band
    hi = min(hi, float(freqs[-1]))
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 3:
        return np.full(psds_uvhz.shape[0], np.nan)
    x = np.log10(freqs[mask])
    y = np.log10(np.maximum(psds_uvhz[:, mask], EPS))
    x0 = x - x.mean()
    y0 = y - y.mean(axis=-1, keepdims=True)
    denom = np.sum(x0 ** 2)
    return np.sum(y0 * x0, axis=-1) / (denom + EPS)


# ── Feature computation from one window's data array ─────────────────────────

def _compute_psd(data_v: np.ndarray, sfreq: float
                 ) -> Tuple[np.ndarray, np.ndarray]:
    """Welch PSD per channel, converted to uV^2/Hz.

    data_v : (n_channels, n_times) in Volts
    Returns: psds_uvhz (n_channels, n_freqs), freqs (n_freqs,)
    """
    n_times = data_v.shape[-1]
    n_per_seg = n_times  # single segment = entire window

    psds_list = []
    for ch_data in data_v:
        f, pxx = welch(ch_data, fs=sfreq, nperseg=n_per_seg,
                       noverlap=0, scaling="density")
        psds_list.append(pxx)

    psds_v = np.array(psds_list)   # (n_channels, n_freqs)  V^2/Hz
    psds_uv = psds_v * V2_TO_UV2   # uV^2/Hz

    # Restrict to TOTAL_BAND
    mask = (f >= TOTAL_BAND[0]) & (f <= TOTAL_BAND[1])
    return psds_uv[:, mask], f[mask]


def _spectral_features(psds_uvhz: np.ndarray, freqs: np.ndarray,
                        ) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    """All spectral features from per-channel PSD.

    psds_uvhz : (n_channels, n_freqs)
    Returns (feats dict of name -> (n_channels,), abs_power dict).
    """
    abs_power: Dict[str, np.ndarray] = {}
    for band_name, band in FREQ_BANDS.items():
        abs_power[band_name] = _bandpower(psds_uvhz, freqs, band)

    total = _bandpower(psds_uvhz, freqs, TOTAL_BAND)

    feats: Dict[str, np.ndarray] = {
        "TotalPower_1_40_uV2":    total,
        "SpectralEntropy_1_40":   _spectral_entropy(psds_uvhz, freqs, TOTAL_BAND),
        "SpectralEdge95_1_40_Hz": _spectral_edge(psds_uvhz, freqs, TOTAL_BAND),
        "AperiodicSlope_2_40":    _aperiodic_slope(psds_uvhz, freqs, APERIODIC_SLOPE_BAND),
        "AlphaPeak_8_12_Hz":      _peak_frequency(psds_uvhz, freqs, FREQ_BANDS["Alpha"]),
    }

    for band_name, band in FREQ_BANDS.items():
        ap = abs_power[band_name]
        feats[f"AbsPower_{band_name}_uV2"]  = ap
        feats[f"RelPower_{band_name}_pct"]  = _safe_ratio(ap, total) * 100.0
        feats[f"DE_{band_name}"] = 0.5 * np.log(
            2.0 * np.pi * np.e * np.maximum(ap, EPS)
        )

    theta = abs_power["Theta"]
    alpha = abs_power["Alpha"]
    beta  = abs_power["Beta"]
    gamma = abs_power["Gamma"]

    feats["Ratio_Theta_Alpha"]           = _safe_ratio(theta, alpha)
    feats["Ratio_Theta_Beta"]            = _safe_ratio(theta, beta)
    feats["Ratio_Beta_Alpha"]            = _safe_ratio(beta,  alpha)
    feats["Ratio_Alpha_Beta"]            = _safe_ratio(alpha, beta)
    feats["Engagement_Beta_AlphaTheta"]  = _safe_ratio(beta,  alpha + theta)
    feats["Ratio_ThetaAlpha_Gamma"]      = _safe_ratio(theta + alpha, gamma)
    feats["Ratio_Theta_AlphaBeta"]       = _safe_ratio(theta, alpha + beta)
    feats["Ratio_Beta_ThetaAlpha"]       = _safe_ratio(beta,  theta + alpha)

    return feats, abs_power


def _temporal_features(data_v: np.ndarray, sfreq: float
                        ) -> Dict[str, np.ndarray]:
    """Temporal features per channel.

    data_v : (n_channels, n_times) in Volts
    Returns dict of feature_name -> (n_channels,) arrays in uV units.
    """
    data_uv = data_v * 1e6  # V -> uV
    duration_s = data_uv.shape[-1] / sfreq

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        skewness = stats.skew(data_uv, axis=-1, bias=False)
        kurt = stats.kurtosis(data_uv, axis=-1, fisher=True, bias=False)

    d1 = np.diff(data_uv, axis=-1)
    d2 = np.diff(d1,      axis=-1)

    var0 = np.var(data_uv, axis=-1)
    var1 = np.var(d1,      axis=-1)
    var2 = np.var(d2,      axis=-1)

    mobility    = np.sqrt(var1 / (var0 + EPS))
    mobility_d1 = np.sqrt(var2 / (var1 + EPS))
    complexity  = mobility_d1 / (mobility + EPS)

    zero_crossings = np.sum(np.diff(np.signbit(data_uv), axis=-1), axis=-1)

    return {
        "Mean_uV":              np.mean(data_uv, axis=-1),
        "SD_uV":                np.std(data_uv,  axis=-1),
        "RMS_uV":               np.sqrt(np.mean(data_uv ** 2, axis=-1)),
        "P2P_uV":               np.ptp(data_uv,  axis=-1),
        "Skewness":             skewness,
        "Kurtosis":             kurt,
        "LineLength_uV":        np.sum(np.abs(d1), axis=-1),
        "ZCR_Hz":               zero_crossings / max(duration_s, EPS),
        "Hjorth_Activity_uV2":  var0,
        "Hjorth_Mobility":      mobility,
        "Hjorth_Complexity":    complexity,
    }


def _regional_features(ch_names: List[str],
                        psds_uvhz: np.ndarray,
                        freqs: np.ndarray,
                        abs_power: Dict[str, np.ndarray],
                        ) -> Dict[str, float]:
    """Regional averages + the MWL fronto-parietal index.

    Returns flat dict: feature_name -> scalar (averaged over region channels).
    """
    ch_key_to_idx = {_channel_key(ch): i for i, ch in enumerate(ch_names)}
    out: Dict[str, float] = {}

    for region, region_chs in REGION_CHANNELS.items():
        idxs = [ch_key_to_idx[_channel_key(ch)]
                for ch in region_chs
                if _channel_key(ch) in ch_key_to_idx]

        out[f"EEGREG_{region}_NChannels"] = float(len(idxs))
        if not idxs:
            continue

        # Average PSD across region channels, then compute spectral features
        reg_psd = np.mean(psds_uvhz[idxs, :], axis=0, keepdims=True)  # (1, n_freqs)
        reg_spec, _ = _spectral_features(reg_psd, freqs)

        for feat_name, val_arr in reg_spec.items():
            out[f"EEGREG_{region}_{feat_name}"] = float(val_arr[0])

    # MWL index: frontal theta / parietal alpha
    frontal_idxs  = [ch_key_to_idx[_channel_key(ch)]
                     for ch in REGION_CHANNELS["Frontal"]
                     if _channel_key(ch) in ch_key_to_idx]
    parietal_idxs = [ch_key_to_idx[_channel_key(ch)]
                     for ch in REGION_CHANNELS["Parietal"]
                     if _channel_key(ch) in ch_key_to_idx]

    if frontal_idxs and parietal_idxs:
        frontal_theta  = float(np.nanmean(abs_power["Theta"][frontal_idxs]))
        parietal_alpha = float(np.nanmean(abs_power["Alpha"][parietal_idxs]))
        out["EEGREG_MWL_FrontalTheta_ParietalAlpha"] = (
            frontal_theta / (parietal_alpha + EPS)
        )
    else:
        out["EEGREG_MWL_FrontalTheta_ParietalAlpha"] = np.nan

    return out


def _asymmetry_features(ch_names: List[str],
                         abs_power: Dict[str, np.ndarray],
                         ) -> Dict[str, float]:
    """Log power asymmetry: log(right) - log(left) per band per pair."""
    ch_key_to_idx = {_channel_key(ch): i for i, ch in enumerate(ch_names)}
    out: Dict[str, float] = {}

    for right, left in ASYMMETRY_PAIRS:
        rk, lk = _channel_key(right), _channel_key(left)
        if rk not in ch_key_to_idx or lk not in ch_key_to_idx:
            continue
        r_idx = ch_key_to_idx[rk]
        l_idx = ch_key_to_idx[lk]
        pair  = f"{_clean_name(right)}_minus_{_clean_name(left)}"
        for band in FREQ_BANDS:
            rp = float(abs_power[band][r_idx])
            lp = float(abs_power[band][l_idx])
            out[f"EEGASYM_{pair}_{band}_logPower"] = (
                np.log(rp + EPS) - np.log(lp + EPS)
            )

    return out


# ── Window-level entry point ──────────────────────────────────────────────────

def _compute_window_features(raw: mne.io.BaseRaw,
                              tmin: float, tmax: float,
                              ch_names: List[str],
                              ) -> Dict[str, float]:
    """Extract all features for one window. Returns flat dict of scalars."""
    sfreq = raw.info["sfreq"]

    # Guard: window must lie within the recording
    if tmin < raw.times[0] or tmax > raw.times[-1] + 1.0 / sfreq:
        return {}

    try:
        segment = raw.copy().crop(tmin=tmin, tmax=tmax, include_tmax=False)
    except Exception:
        return {}

    if (segment.times[-1] - segment.times[0]) < 0.5:
        return {}

    data_v = segment.get_data()   # (n_channels, n_times) in Volts

    try:
        psds_uvhz, freqs = _compute_psd(data_v, sfreq)
    except Exception as exc:
        log.debug(f"PSD failed [{tmin:.2f}-{tmax:.2f}s]: {exc}")
        return {}

    feats: Dict[str, float] = {}

    # ── Per-channel temporal ──────────────────────────────────────────
    try:
        temp = _temporal_features(data_v, sfreq)
        for feat_name, vals in temp.items():
            for ch, v in zip(ch_names, vals):
                feats[f"EEG_{_clean_name(ch)}_{feat_name}"] = float(v)
    except Exception as exc:
        log.debug(f"Temporal features failed: {exc}")

    # ── Per-channel spectral ──────────────────────────────────────────
    try:
        spec, abs_power = _spectral_features(psds_uvhz, freqs)
        for feat_name, vals in spec.items():
            for ch, v in zip(ch_names, vals):
                feats[f"EEG_{_clean_name(ch)}_{feat_name}"] = float(v)
        feats["EEG_spectral_qc_ok"] = 1.0
    except Exception as exc:
        log.warning(f"Spectral features failed [{tmin:.2f}-{tmax:.2f}s]: "
                    f"{type(exc).__name__}: {exc} — spectral/regional/"
                    f"asymmetry features for this window will be invalid.")
        abs_power = {b: np.zeros(len(ch_names)) for b in FREQ_BANDS}
        feats["EEG_spectral_qc_ok"] = 0.0

    # ── Regional ─────────────────────────────────────────────────────
    try:
        feats.update(_regional_features(ch_names, psds_uvhz, freqs, abs_power))
    except Exception as exc:
        log.debug(f"Regional features failed: {exc}")

    # ── Asymmetry ─────────────────────────────────────────────────────
    try:
        feats.update(_asymmetry_features(ch_names, abs_power))
    except Exception as exc:
        log.debug(f"Asymmetry features failed: {exc}")

    return feats


# ── Session-level extraction ──────────────────────────────────────────────────

def extract_eeg_features(fif_path: Path,
                          grid: pd.DataFrame,
                          sub: str,
                          ses: str,
                          ) -> pd.DataFrame:
    """Extract EEG features for every window in a session.

    Parameters
    ----------
    fif_path : Path to preprocessed continuous .fif from Step 02
    grid     : DataFrame with columns
               [window_id, window_start, window_end, block_idx,
                block_level, window_type]
               Timestamps in EEG time (seconds from recording start).
    sub, ses : str identifiers

    Returns
    -------
    DataFrame -- one row per window, meta columns + all EEG feature columns.
    """
    fif_path = Path(fif_path)
    if not fif_path.exists():
        raise FileNotFoundError(f"EEG .fif not found: {fif_path}")

    log.info(f"    EEG: loading {fif_path.name}")
    raw = mne.io.read_raw_fif(str(fif_path), preload=True, verbose=False)
    ch_names = raw.ch_names
    sfreq    = raw.info["sfreq"]
    log.info(f"    EEG: {len(ch_names)} channels, {sfreq} Hz, "
             f"{raw.times[-1]:.1f}s")
    log.info(f"    EEG: extracting per-channel temporal + spectral + "
             f"regional + asymmetry features...")

    rows = []
    for _, w in grid.iterrows():
        meta = {
            "sub":          sub,
            "ses":          ses,
            "window_id":    int(w["window_id"]),
            "window_start": w["window_start"],
            "window_end":   w["window_end"],
            "block_idx":    int(w["block_idx"]),
            "block_level":  w["block_level"],
            "window_type":  w.get("window_type", "block"),
        }
        feat_dict = _compute_window_features(
            raw, w["window_start"], w["window_end"], ch_names
        )
        rows.append({**meta, **feat_dict})

    df = pd.DataFrame(rows)
    n_feat = len(df.columns) - 8   # subtract 8 meta columns
    log.info(f"    EEG: {len(df)} windows x {n_feat} features")
    return df