"""
eeg_ica.py — Ocular artefact removal with ICA (Step 02, EEG).
==============================================================
Runs on the continuous EEG right after the standard preprocessing in
eeg.py (notch -> 1-40 Hz band-pass -> common average reference) and
before the signal is saved, so every downstream consumer (Step 03
features, EEGNet) reads the corrected recording through the same file.

Only ocular components are removed.  Muscle, cardiac, line-noise and
channel-noise components are left in place: the purpose is to stop eye
activity -- whose rate differs between workload levels -- from reaching
the EEG features, not to clean the recording in general.

Procedure, per session
----------------------
1. Fit span: EXPERIMENT_START to the end of the recording (the period
   every analysed block lies in; the pre-experiment set-up is excluded).
2. Fit-segment screen: the span is cut into 2 s chunks; a chunk is left
   out of the FIT if, on any channel, its log10 peak-to-peak amplitude
   exceeds that channel's Tukey far-out fence (Q3 + 3 IQR).  The fence
   is per channel and per session, so one permanently noisy electrode
   cannot veto the whole recording the way a fixed amplitude threshold
   does, and blinks -- present in a large share of chunks -- sit inside
   the distribution rather than beyond its fence.  Nothing is removed
   from the data itself.
3. ICA: Picard with extended=True, ortho=False (equivalent to extended
   Infomax, the decomposition ICLabel was trained on), with
   n_components = n_channels - 1 because the average reference removes
   one dimension.  Fixed random_state.
4. Labelling: ICLabel.  A component is removed when its "eye" class
   probability is >= EEG_ICA_EYE_THRESHOLD.  The decision uses no task
   labels, so it cannot leak condition information into any fold.
5. The unmixing is applied to the whole recording; length and sample
   timing are unchanged.

Deviation from ICLabel's nominal input (1-100 Hz), and why
----------------------------------------------------------
ICLabel is documented for data band-passed at 1-100 Hz.  On this dataset
a decomposition fitted on a 1-100 Hz copy did isolate the blink component
in the ecological sessions (blink-locked to the eye-tracker's blinks,
z = 14.7 and 93.9), but ICLabel gave it P(eye) = 0.24 and 0.45, so it
would not have been removed.  Fitted on the 1-40 Hz data that is
actually analysed, the same component received P(eye) = 0.88 in both.
Across nine sessions checked against eye-tracker blinks, the removed
component was always the one most strongly blink-locked, and the frontal
blink response fell by 67-96 %.  The 1-40 Hz fit is therefore used, and
ICLabel's filter warning is expected.
"""

import json
import logging
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.preprocessing import ICA

from config import (
    TRIM_MARKER,
    EEG_ICA_RANDOM_STATE, EEG_ICA_EYE_THRESHOLD,
    EEG_ICA_CHUNK_S, EEG_ICA_TUKEY_K, EEG_MONTAGE,
)

log = logging.getLogger(__name__)

# Column order of mne_icalabel.iclabel.iclabel_label_components
ICLABEL_CLASSES = ["brain", "muscle", "eye", "heart", "line_noise",
                   "channel_noise", "other"]
EYE = ICLABEL_CLASSES.index("eye")


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def experiment_start(events_tsv):
    """Onset (s, EEG time) of the TRIM_MARKER in the session's events.tsv."""
    ev = pd.read_csv(events_tsv, sep="\t", encoding="utf-8-sig")
    hit = ev[ev["trial_type"].astype(str).str.strip().str.upper() == TRIM_MARKER]
    if hit.empty:
        raise ValueError(f"No {TRIM_MARKER} marker in {events_tsv}")
    return float(hit["onset"].iloc[0])


def screen_fit_segments(raw_fit, chunk_s=EEG_ICA_CHUNK_S, k=EEG_ICA_TUKEY_K):
    """Annotate chunks that must not enter the ICA fit (see module docstring).

    *raw_fit* is the fit copy: its annotations are replaced by
    ``BAD_ica_fit`` spans (the stimulus annotations play no part in the fit).
    Returns the fraction of chunks kept.
    """
    data = raw_fit.get_data()
    n = int(round(chunk_s * raw_fit.info["sfreq"]))
    n_chunks = data.shape[1] // n
    chunks = data[:, :n_chunks * n].reshape(data.shape[0], n_chunks, n)
    p2p = chunks.max(axis=2) - chunks.min(axis=2)
    log_p2p = np.log10(np.maximum(p2p, np.finfo(float).tiny))
    q1, q3 = np.percentile(log_p2p, [25, 75], axis=1)
    fence = q3 + k * (q3 - q1)
    bad = (log_p2p > fence[:, None]).any(axis=0)

    sfreq = raw_fit.info["sfreq"]
    onsets = np.flatnonzero(bad) * n / sfreq
    raw_fit.set_annotations(mne.Annotations(
        onsets, [n / sfreq] * len(onsets), ["BAD_ica_fit"] * len(onsets),
        orig_time=None))   # orig_time=None: onsets relative to raw_fit's first sample

    # The samples MNE will omit must be exactly the flagged chunks.
    keep = np.ones(data.shape[1], dtype=bool)
    keep[:n_chunks * n] = np.repeat(~bad, n)
    omitted = raw_fit.get_data(reject_by_annotation="omit")
    assert omitted.shape[1] == keep.sum() and np.array_equal(omitted, data[:, keep]), \
        "BAD_ica_fit annotations do not match the flagged chunks"
    return float(1.0 - bad.mean())


def plot_components(ica, probs, excluded, info, title, out_path):
    """Topography of every component with its ICLabel verdict."""
    n = ica.n_components_
    ncols = 7
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.0 * ncols, 2.1 * nrows))
    maps = ica.get_components()
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off")
            continue
        mne.viz.plot_topomap(maps[:, i], info, axes=ax, show=False)
        top = int(np.argmax(probs[i]))
        ax.set_title(f"IC{i:02d} {ICLABEL_CLASSES[top]} {probs[i, top]:.2f}\n"
                     f"P(eye)={probs[i, EYE]:.2f}", fontsize=8,
                     color="red" if i in excluded else "black",
                     fontweight="bold" if i in excluded else "normal")
    fig.suptitle(f"{title}  —  removed (red): {excluded or 'none'}", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=110)
    plt.close(fig)


# ──────────────────────────────────────────────────────────────────────────
# Main entry point
# ──────────────────────────────────────────────────────────────────────────

def remove_ocular_components(raw_proc, events_tsv, deriv_dir, prefix,
                             results_root, title):
    """Fit ICA, remove ocular components from *raw_proc* in place.

    *raw_proc* must already be filtered and average-referenced.  Writes the
    fitted ICA, a per-component table and a QA figure, and returns a dict
    of metadata for the JSON sidecar and the Step 02 summary.
    """
    from mne_icalabel import __version__ as icalabel_version
    from mne_icalabel.iclabel import iclabel_label_components
    from picard import __version__ as picard_version

    raw_proc.set_montage(EEG_MONTAGE)
    n_components = len(raw_proc.ch_names) - 1   # average reference: rank n-1

    t0 = experiment_start(events_tsv)
    raw_fit = raw_proc.copy().crop(tmin=t0)
    kept_frac = screen_fit_segments(raw_fit)
    log.info(f"  EEG ICA: fit span {t0:.1f}s-end, "
             f"{100 * kept_frac:.1f}% of 2 s chunks kept for the fit")

    ica = ICA(n_components=n_components, method="picard",
              fit_params=dict(extended=True, ortho=False),
              random_state=EEG_ICA_RANDOM_STATE, max_iter="auto")
    ica.fit(raw_fit, reject_by_annotation=True)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        probs = iclabel_label_components(raw_fit, ica, inplace=False)
    for w in caught:
        # The filter warning is expected (see module docstring); anything
        # else is surfaced.
        if "filtered between 1 and 100 Hz" not in str(w.message):
            log.warning(f"  EEG ICA (ICLabel): {w.message}")

    excluded = [int(i) for i in np.flatnonzero(probs[:, EYE] >= EEG_ICA_EYE_THRESHOLD)]
    ica.exclude = excluded
    ica.apply(raw_proc)
    log.info(f"  EEG ICA: {ica.n_components_} components, removed {excluded} "
             f"(P(eye) = {[round(float(probs[i, EYE]), 3) for i in excluded]})")

    # ── Outputs ──────────────────────────────────────────────────────
    deriv_dir = Path(deriv_dir)
    ica.save(deriv_dir / f"{prefix}_desc-ocular_ica.fif", overwrite=True)

    table = pd.DataFrame(probs, columns=[f"p_{c}" for c in ICLABEL_CLASSES])
    table.insert(0, "component", np.arange(ica.n_components_))
    table["label"] = [ICLABEL_CLASSES[i] for i in probs.argmax(axis=1)]
    table["excluded"] = table["component"].isin(excluded)
    table.to_csv(deriv_dir / f"{prefix}_desc-ocular_components.tsv", sep="\t",
                 index=False, float_format="%.4f")

    plot_components(ica, probs, excluded, raw_proc.info, title,
                    Path(results_root) / "ica_qa" / f"{prefix}_ica_components.png")

    return {
        "Applied": True,
        "Method": "picard (extended=True, ortho=False; extended Infomax equivalent)",
        "NComponents": int(ica.n_components_),
        "RandomState": EEG_ICA_RANDOM_STATE,
        "FitStartMarker": TRIM_MARKER,
        "FitStart_s": round(t0, 3),
        "FitSegmentScreen": (f"{EEG_ICA_CHUNK_S:g} s chunks; excluded from the fit "
                             f"when log10 peak-to-peak exceeds Q3 + "
                             f"{EEG_ICA_TUKEY_K:g} IQR on any channel"),
        "FitChunksKeptFraction": round(kept_frac, 4),
        "Classifier": f"ICLabel (mne-icalabel {icalabel_version})",
        "EyeProbabilityThreshold": EEG_ICA_EYE_THRESHOLD,
        "ExcludedComponents": excluded,
        "ExcludedEyeProbability": [round(float(probs[i, EYE]), 4) for i in excluded],
        "Software": {"mne": mne.__version__, "mne-icalabel": icalabel_version,
                     "python-picard": picard_version},
    }
