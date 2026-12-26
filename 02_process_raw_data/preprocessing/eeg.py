"""
eeg.py — EEG continuous preprocessing.
=======================================
Loads raw BrainVision EEG, applies standard preprocessing (notch →
bandpass → average reference), removes ocular ICA components
(eeg_ica.py), and saves the preprocessed continuous signal as a .fif with
a BIDS-derivative JSON sidecar.

Block extraction has been moved to blocks.py (shared).
Block cropping and epoching have been moved to Step 03 (shared windowing).
"""

import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

from config import (
    TASK, EEG_HP_FREQ, EEG_LP_FREQ, EEG_NOTCH_FREQ, EEG_ICA_ENABLED,
)
from .eeg_ica import remove_ocular_components

log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# Preprocessing core
# ──────────────────────────────────────────────────────────────────────────

def preprocess_continuous(raw):
    """Standard continuous preprocessing.

    Order: Notch (50 Hz) → Bandpass (1–40 Hz, FIR Hamming) → Average ref.
    Returns a new Raw object; the input is not modified.
    """
    raw_proc = raw.copy()
    raw_proc.notch_filter(freqs=EEG_NOTCH_FREQ, verbose=False)
    raw_proc.filter(
        l_freq=EEG_HP_FREQ, h_freq=EEG_LP_FREQ,
        method="fir", fir_window="hamming", verbose=False,
    )
    raw_proc.set_eeg_reference("average", projection=False, verbose=False)
    return raw_proc


# ──────────────────────────────────────────────────────────────────────────
# QA plot
# ──────────────────────────────────────────────────────────────────────────

def plot_preprocessing_qa(raw_orig, raw_proc, participant, session, results_path):
    """Spectral QA figure: PSD before and after preprocessing."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        f"Preprocessing QA — {participant} | {session}",
        fontsize=12, fontweight="bold",
    )

    titles = [
        "Raw (Unfiltered)",
        f"Preprocessed\n(Notch {EEG_NOTCH_FREQ}Hz + BP {EEG_HP_FREQ}–{EEG_LP_FREQ}Hz + Avg Ref"
        f"{' + ocular ICA' if EEG_ICA_ENABLED else ''})",
    ]

    for ax, raw_plot, title in zip(axes, [raw_orig, raw_proc], titles):
        raw_viz = raw_plot.copy().apply_function(
            lambda x: x - x.mean(), verbose=False,
        )
        spectrum = raw_viz.compute_psd(
            method="welch", fmin=1, fmax=80, n_fft=2048, verbose=False,
        )
        psds, freqs = spectrum.get_data(return_freqs=True)
        psds_db = 10 * np.log10(psds + 1e-12)
        mean_psd = np.mean(psds_db, axis=0)
        std_psd = np.std(psds_db, axis=0)

        ax.fill_between(
            freqs, mean_psd - std_psd, mean_psd + std_psd,
            color="royalblue", alpha=0.15,
        )
        ax.plot(freqs, mean_psd, color="navy", lw=2)
        ax.axvline(x=50, color="red", linestyle="--", alpha=0.5, label="50 Hz Line")
        ax.axvline(x=EEG_HP_FREQ, color="green", linestyle=":", alpha=0.7)
        ax.axvline(x=EEG_LP_FREQ, color="orange", linestyle=":", alpha=0.7)
        ax.set_xlabel("Frequency (Hz)", fontsize=10)
        ax.set_ylabel("Power (dB/Hz)", fontsize=10)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, frameon=True, facecolor="white")
        ax.grid(True, linestyle=":", alpha=0.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    qa_dir = Path(results_path) / "preprocessing_qa"
    qa_dir.mkdir(parents=True, exist_ok=True)
    fig_path = qa_dir / f"{participant}_{session}_preproc_qa.png"
    plt.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info(f"    QA plot → {fig_path}")


# ──────────────────────────────────────────────────────────────────────────
# Per-session driver
# ──────────────────────────────────────────────────────────────────────────

def preprocess_eeg_session(sub_id, ses_id, bids_root, output_root, results_root):
    """Preprocess one EEG session: filter → ocular ICA → save .fif + .json + QA plot.

    Parameters
    ----------
    sub_id, ses_id : str  (e.g. "01", "neutral")
    bids_root   : Path — raw BIDS root
    output_root : Path — processed data root
    results_root: Path — for QA artefacts (plots, reports)

    Returns
    -------
    dict with status and summary info, or None if files missing.
    """
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"

    eeg_dir = Path(bids_root) / participant / session / "eeg"
    vhdr = eeg_dir / f"{prefix}_eeg.vhdr"

    if not vhdr.exists():
        log.warning(f"  EEG: no .vhdr found at {vhdr} — skipped")
        return None

    deriv_dir = Path(output_root) / participant / session / "eeg"
    deriv_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load
    log.info(f"  EEG: loading {vhdr.name}")
    raw = mne.io.read_raw_brainvision(str(vhdr), preload=True, verbose=False)

    # 2. Preprocess
    log.info("  EEG: filtering (notch → bandpass → avg ref)")
    raw_proc = preprocess_continuous(raw)

    # 3. Ocular-artefact ICA (in place; length and timing unchanged)
    ica_meta = {"Applied": False}
    if EEG_ICA_ENABLED:
        log.info("  EEG: ocular ICA")
        ica_meta = remove_ocular_components(
            raw_proc, eeg_dir / f"{prefix}_events.tsv", deriv_dir, prefix,
            results_root, title=f"{participant} | {session}",
        )

    # 4. Save preprocessed continuous .fif
    out_fif = deriv_dir / f"{prefix}_desc-preproc_eeg.fif"
    raw_proc.save(str(out_fif), overwrite=True, verbose=False)
    log.info(f"  EEG: saved → {out_fif.name}")

    # 5. JSON sidecar
    out_json = out_fif.with_suffix(".json")
    meta = {
        "Description": "Continuous preprocessed EEG (Step 02).",
        "HighpassFrequency": EEG_HP_FREQ,
        "LowpassFrequency": EEG_LP_FREQ,
        "NotchFrequency": EEG_NOTCH_FREQ,
        "EEGReference": "average",
        "OcularICA": ica_meta,
        "Software": "MNE-Python",
    }
    with open(out_json, "w") as f:
        json.dump(meta, f, indent=2)

    # 6. QA plot
    plot_preprocessing_qa(raw, raw_proc, participant, session, results_root)

    return {
        "modality": "eeg",
        "sub": sub_id,
        "ses": ses_id,
        "status": "ok",
        "n_channels": len(raw_proc.ch_names),
        "duration_s": round(raw_proc.times[-1], 1),
        "sfreq": raw_proc.info["sfreq"],
        "ica_applied": ica_meta["Applied"],
        "ica_n_removed": len(ica_meta.get("ExcludedComponents", [])),
        "ica_fit_chunks_kept": ica_meta.get("FitChunksKeptFraction"),
    }
