"""
validate_eeg_ica.py — Read-only validation of the Step 02 ocular ICA.
=====================================================================
For every session with ICA outputs, reconstructs the pre-ICA signal from the
raw BIDS recording (same preprocess_continuous as Step 02), re-applies the
saved ICA and checks it reproduces the saved .fif, then measures:

  Consistency
    max_abs_diff_uV       saved .fif vs ICA re-applied to the reconstruction
  Ocular removal (EEG only)
    frontal_delta_ratio   1-4 Hz power after/before, mean of Fp1 Fp2 Fpz AF7 AF8
    removed_frontal_var_1back / _3back
                          share of frontal variance removed inside 1-Back and
                          3-Back blocks (descriptive: size of the ocular
                          component the features were carrying per condition)
  Preservation
    occipital_alpha_ratio 8-13 Hz power after/before, mean of O1 O2
    occ_removed_corr_fp1  correlation of the signal removed at O1/O2 with the
                          pre-ICA Fp1 signal (near -1: the occipital change is
                          ocular signal spread by the average reference)
  Eye-tracker ground truth (independent of ICLabel)
    et_align_z            blink-locked frontal response to eye-tracker blinks
                          vs random onsets.  The ET metrics below are only
                          computed when et_align_z >= 10.  (Before the
                          2026-10-20 common-clock BIDS conversion the ET and
                          EEG were misaligned by up to 48 s in some sessions;
                          the gate is kept as a safeguard.)
    blink_erp_reduction_pct
                          frontal blink-locked peak-to-peak, % removed
    top_blink_ic, top_blink_ic_z, top_blink_ic_removed
                          the component most locked to ET blinks

Flags: NO_EYE_COMPONENT, LOW_FIT_DATA (<50 % of chunks kept),
LOW_BLINK_REDUCTION (<50 %), MISSED_BLINK_COMPONENT (top blink-locked IC with
z > 10 not removed), LOW_OCCIPITAL_ALPHA (<0.70), INCONSISTENT (>0.01 uV).

Usage:
  python validate_eeg_ica.py --bids-root ../data/raw_bids --processed-root ../data/processed
  python validate_eeg_ica.py --bids-root ../data/raw_bids --processed-root ../data/processed --sub 05 --ses neutral

Outputs (default results root: <processed-root>/../results/02_preprocessing):
  ica_validation/ica_validation.tsv
  ica_validation/ica_validation_summary.png
"""

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from scipy.signal import welch

from config import (
    TASK, PARTICIPANTS, SESSIONS, EXCLUDE_ALL, EXCLUDE_EEG, EEG_MONTAGE,
)
from preprocessing.eeg import preprocess_continuous
from preprocessing.eeg_ica import experiment_start

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)
mne.set_log_level("ERROR")

FRONTAL = ["Fp1", "Fp2", "Fpz", "AF7", "AF8"]
OCCIPITAL = ["O1", "O2"]
ET_ALIGN_Z_MIN = 10.0
N_NULL = 200
SEED = 42


def band_power(x, sfreq, lo, hi):
    f, p = welch(x, fs=sfreq, nperseg=int(4 * sfreq))
    return p[..., (f >= lo) & (f < hi)].sum(axis=-1)


def locked_response(sig, onsets, n_after):
    """Max |mean| over 0..n_after samples after each onset; sig (n_sig, n_times)."""
    idx = onsets[:, None] + np.arange(n_after)[None, :]
    return np.abs(sig[:, idx].mean(axis=1)).max(axis=1)


def locked_z(sig, onsets, lo, hi, n_after, rng):
    obs = locked_response(sig, onsets, n_after)
    null = np.array([locked_response(sig, rng.integers(lo, hi, len(onsets)), n_after)
                     for _ in range(N_NULL)])
    return (obs - null.mean(axis=0)) / null.std(axis=0)


def validate_session(sub, ses, bids_root, processed_root):
    participant, session = f"sub-{sub}", f"ses-{ses}"
    prefix = f"{participant}_{session}_{TASK}"
    eeg_raw_dir = Path(bids_root) / participant / session / "eeg"
    eeg_dir = Path(processed_root) / participant / session / "eeg"

    sidecar = json.loads((eeg_dir / f"{prefix}_desc-preproc_eeg.json").read_text())
    ica_meta = sidecar.get("OcularICA", {})
    if not ica_meta.get("Applied"):
        return None
    excluded = ica_meta["ExcludedComponents"]

    post = mne.io.read_raw_fif(eeg_dir / f"{prefix}_desc-preproc_eeg.fif", preload=True)
    ica = mne.preprocessing.read_ica(eeg_dir / f"{prefix}_desc-ocular_ica.fif")
    raw = mne.io.read_raw_brainvision(eeg_raw_dir / f"{prefix}_eeg.vhdr", preload=True)
    pre = preprocess_continuous(raw)
    pre.set_montage(EEG_MONTAGE)
    sf = pre.info["sfreq"]

    check = pre.copy()
    ica.apply(check, exclude=excluded)
    max_diff = float(np.abs(check.get_data() - post.get_data()).max() * 1e6)

    t0 = experiment_start(eeg_raw_dir / f"{prefix}_events.tsv")
    s0 = int(round(t0 * sf))
    b = pre.get_data()
    a = post.get_data()
    ch = pre.ch_names
    fr = [ch.index(c) for c in FRONTAL]
    oc = [ch.index(c) for c in OCCIPITAL]

    row = {
        "sub": sub, "ses": ses,
        "n_removed": len(excluded),
        "removed": " ".join(map(str, excluded)),
        "removed_p_eye": " ".join(f"{p:.2f}" for p in ica_meta["ExcludedEyeProbability"]),
        "fit_chunks_kept": ica_meta["FitChunksKeptFraction"],
        "max_abs_diff_uV": max_diff,
        "frontal_delta_ratio": float(np.mean(band_power(a[fr, s0:], sf, 1, 4)
                                             / band_power(b[fr, s0:], sf, 1, 4))),
        "occipital_alpha_ratio": float(np.mean(band_power(a[oc, s0:], sf, 8, 13)
                                               / band_power(b[oc, s0:], sf, 8, 13))),
    }
    removed = b - a
    row["occ_removed_corr_fp1"] = float(np.mean(
        [np.corrcoef(removed[i, s0:], b[ch.index("Fp1"), s0:])[0, 1] for i in oc]))

    # Removed frontal variance per condition (inside N-back blocks)
    blocks = pd.read_csv(Path(processed_root) / participant / session
                         / f"{prefix}_blocks_metadata.csv")
    for level in (1, 3):
        rows = blocks[blocks["Condition"] == f"{level}-Back"]
        if rows.empty:
            row[f"removed_frontal_var_{level}back"] = np.nan
            continue
        mask = np.zeros(b.shape[1], bool)
        for _, r in rows.iterrows():
            mask[int(r["Onset_Start_s"] * sf):int(r["Onset_End_s"] * sf)] = True
        vb = b[fr][:, mask].var(axis=1)
        va = a[fr][:, mask].var(axis=1)
        row[f"removed_frontal_var_{level}back"] = float(np.mean(1 - va / vb))

    # Eye-tracker ground truth
    blinks_tsv = (Path(processed_root) / participant / session / "eyetracking"
                  / f"{prefix}_events_blinks.tsv")
    et_json = eeg_raw_dir / f"{prefix}_recording-eye1_physio.json"
    row.update(et_align_z=np.nan, blink_erp_reduction_pct=np.nan, top_blink_ic=np.nan,
               top_blink_ic_z=np.nan, top_blink_ic_removed=np.nan, n_et_blinks=0)
    if blinks_tsv.exists() and et_json.exists():
        start_time = float(json.loads(et_json.read_text()).get("StartTime", 0.0))
        bl = pd.read_csv(blinks_tsv, sep="\t")
        n_pre, n_post = int(0.25 * sf), int(0.75 * sf)
        lo, hi = s0 + n_pre, b.shape[1] - n_post
        on = np.round((bl["onset"].to_numpy() + start_time) * sf).astype(int)
        on = on[(on > lo) & (on < hi)]
        row["n_et_blinks"] = int(len(on))
        if len(on) >= 20:
            rng = np.random.default_rng(SEED)
            n_after = int(0.4 * sf)
            frontal_mean = b[fr].mean(axis=0, keepdims=True)
            z_align = float(locked_z(frontal_mean, on, lo, hi, n_after, rng)[0])
            row["et_align_z"] = z_align
            if z_align >= ET_ALIGN_Z_MIN:
                idx = on[:, None] + np.arange(-n_pre, n_post)[None, :]
                p2p_b = np.ptp(b[fr][:, idx].mean(axis=1), axis=1)
                p2p_a = np.ptp(a[fr][:, idx].mean(axis=1), axis=1)
                row["blink_erp_reduction_pct"] = float(100 * (1 - p2p_a.mean() / p2p_b.mean()))
                src = ica.get_sources(pre).get_data()
                z = locked_z(src, on, lo, hi, n_after, rng)
                top = int(np.argmax(z))
                row.update(top_blink_ic=top, top_blink_ic_z=float(z[top]),
                           top_blink_ic_removed=top in excluded)

    flags = []
    if row["n_removed"] == 0:
        flags.append("NO_EYE_COMPONENT")
    if row["fit_chunks_kept"] < 0.5:
        flags.append("LOW_FIT_DATA")
    if row["blink_erp_reduction_pct"] < 50:
        flags.append("LOW_BLINK_REDUCTION")
    if row["top_blink_ic_removed"] is False and row["top_blink_ic_z"] > 10:
        flags.append("MISSED_BLINK_COMPONENT")
    if row["occipital_alpha_ratio"] < 0.70:
        flags.append("LOW_OCCIPITAL_ALPHA")
    if max_diff > 0.01:
        flags.append("INCONSISTENT")
    row["flags"] = " ".join(flags)
    return row


def summary_figure(df, out_path):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    specs = [("n_removed", "Components removed", None),
             ("blink_erp_reduction_pct", "Blink response removed (%)", 50),
             ("frontal_delta_ratio", "Frontal delta power after/before", None),
             ("occipital_alpha_ratio", "Occipital alpha power after/before", 0.70)]
    rng = np.random.default_rng(0)
    for ax, (col, title, ref) in zip(axes, specs):
        for x, ses in enumerate(["neutral", "ecologico"]):
            v = df.loc[df["ses"] == ses, col].dropna().to_numpy(dtype=float)
            ax.scatter(x + rng.uniform(-0.12, 0.12, len(v)), v, s=22, alpha=0.7)
            if len(v):
                ax.hlines(np.median(v), x - 0.25, x + 0.25, color="black", lw=2)
        if ref is not None:
            ax.axhline(ref, color="grey", lw=1, ls=":")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["neutral", "ecologico"])
        ax.set_title(title, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description="Validate the Step 02 ocular ICA (read-only)")
    ap.add_argument("--bids-root", type=Path, required=True)
    ap.add_argument("--processed-root", type=Path, required=True)
    ap.add_argument("--results-root", type=Path, default=None)
    ap.add_argument("--sub", default=None)
    ap.add_argument("--ses", default=None)
    args = ap.parse_args()
    results_root = args.results_root or args.processed_root.parent / "results" / "02_preprocessing"

    participants = [f"sub-{args.sub.replace('sub-', '')}"] if args.sub else PARTICIPANTS
    sessions = [f"ses-{args.ses.replace('ses-', '')}"] if args.ses else SESSIONS

    rows = []
    for participant in participants:
        if participant in (EXCLUDE_ALL | EXCLUDE_EEG):
            continue
        for session in sessions:
            sub, ses = participant.replace("sub-", ""), session.replace("ses-", "")
            try:
                row = validate_session(sub, ses, args.bids_root, args.processed_root)
            except FileNotFoundError as e:
                log.warning(f"  {participant} {session}: missing file ({e.filename}) — skipped")
                continue
            except Exception as e:
                log.error(f"  {participant} {session}: FAILED {e}")
                traceback.print_exc()
                continue
            if row is None:
                log.warning(f"  {participant} {session}: ICA not applied — skipped")
                continue
            log.info(f"  {participant} {session}: removed {row['removed'] or '-'} | "
                     f"blink {row['blink_erp_reduction_pct']:.0f}% | "
                     f"occ alpha {row['occipital_alpha_ratio']:.2f} | "
                     f"diff {row['max_abs_diff_uV']:.1e} uV | {row['flags'] or 'ok'}")
            rows.append(row)

    if not rows:
        log.error("No sessions validated.")
        return
    df = pd.DataFrame(rows)
    out_dir = results_root / "ica_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "ica_validation.tsv", sep="\t", index=False, float_format="%.4f")
    summary_figure(df, out_dir / "ica_validation_summary.png")

    et = df[df["blink_erp_reduction_pct"].notna()]
    log.info("=" * 65)
    log.info(f" Sessions validated: {len(df)}   with ET ground truth: {len(et)}")
    log.info(f" Components removed per session: median {df['n_removed'].median():.0f} "
             f"(range {df['n_removed'].min()}-{df['n_removed'].max()})")
    if len(et):
        log.info(f" Blink response removed: median {et['blink_erp_reduction_pct'].median():.1f}% "
                 f"| top blink-locked IC removed in {int(et['top_blink_ic_removed'].sum())}/{len(et)}")
    log.info(f" Occipital alpha after/before: median {df['occipital_alpha_ratio'].median():.3f}")
    log.info(f" Removed frontal variance, 1-Back {df['removed_frontal_var_1back'].median():.3f} "
             f"vs 3-Back {df['removed_frontal_var_3back'].median():.3f} (median)")
    flagged = df[df["flags"] != ""]
    log.info(f" Flagged sessions: {len(flagged)}")
    for _, r in flagged.iterrows():
        log.info(f"   sub-{r['sub']} ses-{r['ses']}: {r['flags']}")
    log.info(f" Table: {out_dir / 'ica_validation.tsv'}")


if __name__ == "__main__":
    main()
