#!/usr/bin/env python3
"""
methods_figures.py -- The three methods figures of the paper (section 3.3).
==========================================================================
Read-only: reads data/raw_bids, data/processed and the ICA validation table
written by 02_process_raw_data/validate_eeg_ica.py.  Changes nothing.

  fig_preprocessing_pipeline   three columns (EEG / eye tracking / ECG), every
                               Step 02 operation with its parameters, plus the
                               Step 03 windowing.  Parameters are imported from
                               the pipeline modules, not retyped, so the figure
                               cannot drift from the code.
  fig_ica_validation           (a) scalp maps of the ocular components removed
                               in the example session, (b) frontal response
                               locked to eye-tracker blinks before / after ICA
                               in that session, (c, d) group summary over every
                               session: % of the blink response removed and
                               occipital alpha power after / before.
  fig_worked_example           ~20 s of one N-back block: raw vs clean pupil
                               with blinks shaded, gaze velocity with fixations
                               and saccades, Lead II with clean and flagged
                               R-peaks.

Usage (repository root or this folder):
  python methods_figures.py --bids-root ../data/raw_bids --processed-root ../data/processed
  python methods_figures.py ... --sub 13 --ses neutral --t0 812.0   # fix the window

Default example session: sub-13 neutral (best eye-tracker-validated ICA).
If --t0 is not given, the example window is chosen automatically inside a
3-Back block: the 20 s with 2-4 blinks, preferring one with a flagged beat.
Its start is printed and written to the figure's .txt sidecar, so the choice
is reproducible.

Outputs (default results/methods_figures/): PNG (300 dpi) + PDF of each
figure, and fig_worked_example.txt / fig_ica_validation.txt with the numbers
shown.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT / "02_process_raw_data", ROOT / "03_feature_extraction"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import config as C02                                     # noqa: E402
from preprocessing import eyetracking as ET              # noqa: E402
import config_step03 as C03                              # noqa: E402

TASK = C02.TASK
MM = 1 / 25.4
W1, W2 = 90 * MM, 190 * MM
OKABE = {"orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73",
         "yellow": "#F0E442", "blue": "#0072B2", "verm": "#D55E00",
         "purple": "#CC79A7", "grey": "#7F7F7F", "black": "#000000"}
FRONTAL = ["Fp1", "Fp2", "Fpz", "AF7", "AF8"]
ET_ALIGN_Z_MIN = 10.0          # same gate as validate_eeg_ica.py


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Palatino Linotype", "Palatino", "TeX Gyre Pagella",
                       "Times New Roman", "DejaVu Serif"],
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "pdf.fonttype": 42, "svg.fonttype": "none",
    })


def save(fig, out_dir, name):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"  -> {out_dir / name}.png|pdf")


def panel(ax, letter, x=-0.12, y=1.04):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="bottom", ha="left")


# ════════════════════════════════════════════════════════════════════════════
# 1. Pipeline diagram
# ════════════════════════════════════════════════════════════════════════════

def pipeline_steps():
    E = ET
    eeg = [
        ("Common LSL clock", "256 Hz grid; lost samples\ninterpolated, listed as acq_gap"),
        ("Notch", f"{C02.EEG_NOTCH_FREQ:g} Hz"),
        ("Band-pass", f"{C02.EEG_HP_FREQ:g}–{C02.EEG_LP_FREQ:g} Hz, FIR (Hamming)"),
        ("Re-reference", "common average"),
        ("Ocular ICA", "Picard (extended Infomax),\nn = channels − 1; fit from task start"),
        ("Fit-segment screen", f"{C02.EEG_ICA_CHUNK_S:g} s chunks; drop if log p2p\n> Q3 + {C02.EEG_ICA_TUKEY_K:g} IQR"),
        ("Component removal", f"ICLabel P(eye) ≥ {C02.EEG_ICA_EYE_THRESHOLD:.2f}"),
    ]
    et = [
        ("Trim + resample", f"from task start; regular\n{E.FS_TARGET:g} Hz grid, validity-aware"),
        ("Blink detection", f"pupil gaps {E.BLINK_MIN_S*1e3:.0f}–{E.BLINK_MAX_S*1e3:.0f} ms;\nmerge ≤ {E.BLINK_MERGE_GAP_S*1e3:.0f} ms"),
        ("Pupil cleaning", f"±{E.BLINK_MARGIN_S*1e3:.0f} ms margins; {E.PUPIL_MIN_MM:g}–{E.PUPIL_MAX_MM:g} mm;\nlinear interp. ≤ {E.MAX_INTERP_GAP_S*1e3:.0f} ms"),
        ("Pupil filter + baseline", f"{E.PUPIL_LP_CUTOFF:g} Hz Butterworth ({E.PUPIL_LP_ORDER}), zero-phase;\n− mean of first {E.BASELINE_WINDOW_S*1e3:.0f} ms of block"),
        ("Gaze direction", f"cyclopean 3-D vector → az/el;\ninterp. < {E.GAZE_MAX_INTERP_GAP_S*1e3:.0f} ms; Savitzky–Golay ({E.SAVGOL_WINDOW_SAMPLES}, {E.SAVGOL_POLY_ORDER})"),
        ("Angular velocity", f"great-circle angle × fs;\n> {E.VEL_MAX_DEG_S:g} °/s rejected"),
        ("Fixations / saccades", f"I-VT {E.IVT_VELOCITY_THRESH:g} °/s + I-DT {E.DISP_MAX_DEG:g}°, ≥ {E.FIX_MIN_DUR_S*1e3:.0f} ms;\nsaccades ≥ {E.SACC_MIN_SAMPLES} samples, ≥ {E.SACC_MIN_AMP_DEG:g}°"),
    ]
    ecg = [
        ("Common LSL clock", f"{C02.ECG_FS} Hz grid; lost samples\ninterpolated before filtering"),
        ("Leads", "I and II recorded;\nR-peaks and morphology on Lead II"),
        ("Filtering", f"Butterworth ({C02.ECG_FILTER_ORDER}) {C02.ECG_HP_FREQ:g}–{C02.ECG_LP_FREQ:g} Hz;\nnotch {C02.ECG_NOTCH_FREQ:g} Hz (Q = {C02.ECG_NOTCH_Q:g})"),
        ("R-peak detection", f"Pan–Tompkins; min. RR {C02.ECG_RPEAK_MIN_DISTANCE_S:g} s,\nprominence {C02.ECG_RPEAK_PROMINENCE_STD:g} robust SD"),
        ("Beat quality", f"template r < {C02.ECG_ARTEFACT_CORR_THRESH:g} → artefact;\nbeats at acquisition gaps flagged"),
        ("RR intervals", f"drop if either beat flagged;\n{C03.ECG_RR_MIN_MS}–{C03.ECG_RR_MAX_MS} ms"),
    ]
    stride = C03.WINDOW_SIZE_S * (1 - C03.OVERLAP_FRAC)
    common = (f"Step 03 — windows of {C03.WINDOW_SIZE_S:g} s, stride {stride:g} s; "
              f"first {C03.BLOCK_TRIM_START_S:g} s of each block discarded; "
              f"slow features (HRV, blink and entropy measures) once per block")
    return eeg, et, ecg, common


def fig_pipeline(out_dir):
    eeg, et, ecg, common = pipeline_steps()
    cols = [("EEG", eeg, OKABE["blue"]), ("Eye tracking", et, OKABE["green"]),
            ("ECG", ecg, OKABE["verm"])]
    n_max = max(len(c[1]) for c in cols)
    box_h, gap = 1.0, 0.32
    height = n_max * (box_h + gap) + 1.8
    fig = plt.figure(figsize=(W2, height * 0.36))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 3)
    ax.set_ylim(-1.3, n_max * (box_h + gap) + 0.5)
    ax.axis("off")

    top = n_max * (box_h + gap)
    for ci, (title, steps, color) in enumerate(cols):
        x0, w = ci + 0.04, 0.92
        ax.text(ci + 0.5, top + 0.2, title, ha="center", va="bottom",
                fontsize=8.5, fontweight="bold", color=color)
        for si, (name, detail) in enumerate(steps):
            y = top - (si + 1) * (box_h + gap) + gap
            ax.add_patch(FancyBboxPatch(
                (x0, y), w, box_h, boxstyle="round,pad=0,rounding_size=0.04",
                fc=matplotlib.colors.to_rgba(color, 0.08), ec=color, lw=0.7))
            ax.text(x0 + 0.03, y + box_h - 0.07, name, ha="left", va="top",
                    fontsize=6.8, fontweight="bold")
            ax.text(x0 + 0.03, y + box_h - 0.30, detail, ha="left", va="top",
                    fontsize=5.9, linespacing=1.15)
            if si < len(steps) - 1:
                ax.annotate("", xy=(ci + 0.5, y - gap + 0.02), xytext=(ci + 0.5, y - 0.02),
                            arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#555555",
                                            mutation_scale=6))
        y_last = top - len(steps) * (box_h + gap) + gap
        ax.annotate("", xy=(ci + 0.5, -0.55), xytext=(ci + 0.5, y_last - 0.02),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="#555555",
                                    mutation_scale=6))
    ax.add_patch(FancyBboxPatch((0.04, -1.2), 2.92, 0.62,
                                boxstyle="round,pad=0,rounding_size=0.04",
                                fc="#F2F2F2", ec="#555555", lw=0.7))
    ax.text(1.5, -0.89, common, ha="center", va="center", fontsize=6.4)
    save(fig, out_dir, "fig_preprocessing_pipeline")


# ════════════════════════════════════════════════════════════════════════════
# 2. ICA validation
# ════════════════════════════════════════════════════════════════════════════

def fig_ica(bids_root, processed_root, ica_table, sub, ses, out_dir):
    import mne
    from preprocessing.eeg import preprocess_continuous
    mne.set_log_level("ERROR")

    participant, session = f"sub-{sub}", f"ses-{ses}"
    prefix = f"{participant}_{session}_{TASK}"
    raw_dir = Path(bids_root) / participant / session / "eeg"
    eeg_dir = Path(processed_root) / participant / session / "eeg"
    meta = json.loads((eeg_dir / f"{prefix}_desc-preproc_eeg.json").read_text())["OcularICA"]
    excluded = list(meta["ExcludedComponents"])
    p_eye = list(meta["ExcludedEyeProbability"])

    post = mne.io.read_raw_fif(eeg_dir / f"{prefix}_desc-preproc_eeg.fif", preload=True)
    ica = mne.preprocessing.read_ica(eeg_dir / f"{prefix}_desc-ocular_ica.fif")
    raw = mne.io.read_raw_brainvision(raw_dir / f"{prefix}_eeg.vhdr", preload=True)
    pre = preprocess_continuous(raw)
    pre.set_montage(C02.EEG_MONTAGE)
    sf = pre.info["sfreq"]
    ch = pre.ch_names
    fr = [ch.index(c) for c in FRONTAL if c in ch]
    b = pre.get_data()[fr].mean(axis=0) * 1e6
    a = post.get_data()[fr].mean(axis=0) * 1e6

    events = pd.read_csv(raw_dir / f"{prefix}_events.tsv", sep="\t")
    t_exp = float(events.loc[events["trial_type"] == C02.TRIM_MARKER, "onset"].iloc[0])
    et_start = float(json.loads((raw_dir / f"{prefix}_recording-eye1_physio.json")
                                .read_text()).get("StartTime", 0.0))
    bl = pd.read_csv(Path(processed_root) / participant / session / "eyetracking"
                     / f"{prefix}_events_blinks.tsv", sep="\t")
    n_pre, n_post = int(0.25 * sf), int(0.75 * sf)
    on = np.round((bl["onset"].to_numpy() + et_start) * sf).astype(int)
    on = on[(on > int(t_exp * sf) + n_pre) & (on < len(b) - n_post)]
    idx = on[:, None] + np.arange(-n_pre, n_post)[None, :]
    tt = np.arange(-n_pre, n_post) / sf
    eb, ea = b[idx], a[idx]

    k = len(excluded)
    fig = plt.figure(figsize=(W2, 2.35))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.05 * max(k, 1), 2.2, 1.35, 1.35],
                          wspace=0.55)
    gtop = gs[0].subgridspec(1, max(k, 1), wspace=0.08)
    info = mne.pick_info(pre.info, mne.pick_channels(pre.ch_names, ica.ch_names, ordered=True))
    comps = ica.get_components()
    for j, (c, pe) in enumerate(zip(excluded, p_eye)):
        axt = fig.add_subplot(gtop[0, j])
        mne.viz.plot_topomap(comps[:, c], info, axes=axt, show=False,
                             contours=0, sensors=True, cmap="RdBu_r")
        axt.set_title(f"IC {c}\nP(eye) = {pe:.2f}", fontsize=6.8)
        if j == 0:
            panel(axt, "a", x=-0.05, y=1.35)

    ax = fig.add_subplot(gs[1])
    for e, lab, col in ((eb, "before ICA", OKABE["grey"]), (ea, "after ICA", OKABE["blue"])):
        m, s = e.mean(axis=0), e.std(axis=0, ddof=1) / np.sqrt(len(e))
        ax.fill_between(tt, m - s, m + s, color=col, alpha=0.25, lw=0)
        ax.plot(tt, m, color=col, lw=1.1, label=lab)
    ax.axvline(0, color="#999999", lw=0.6, ls=":")
    red = 100 * (1 - np.ptp(ea.mean(axis=0)) / np.ptp(eb.mean(axis=0)))
    ax.set_xlabel("Time from eye-tracker blink onset (s)")
    ax.set_ylabel("Frontal EEG (µV)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.52, 0.58),
              fontsize=6, handlelength=1.4,
              title=f"{participant} {ses}\n{len(on)} blinks\n{red:.0f} % removed",
              title_fontsize=5.8)
    ax.get_legend()._legend_box.align = "left"
    panel(ax, "b", x=-0.22)

    df = pd.read_csv(ica_table, sep="\t", dtype={"sub": str})
    df["sub"] = df["sub"].str.zfill(2)
    gated = df["et_align_z"] >= ET_ALIGN_Z_MIN
    specs = [("blink_erp_reduction_pct", "Blink response removed (%)", gated, "c"),
             ("occipital_alpha_ratio", "Occipital alpha, after / before", None, "d")]
    rng = np.random.default_rng(0)
    lines = [f"Example: {participant} {ses}; removed ICs {excluded} (P(eye) {p_eye}); "
             f"{len(on)} ET blinks; frontal blink response removed {red:.1f} %"]
    for gi, (col, label, mask, letter) in enumerate(specs):
        axg = fig.add_subplot(gs[2 + gi])
        sel = df if mask is None else df[mask]
        for x, s_ in enumerate(["neutral", "ecologico"]):
            v = sel.loc[sel["ses"] == s_, col].dropna().to_numpy(float)
            axg.scatter(x + rng.uniform(-0.13, 0.13, len(v)), v, s=7,
                        color=[OKABE["blue"], OKABE["verm"]][x], alpha=0.75, lw=0)
            if len(v):
                axg.hlines(np.median(v), x - 0.27, x + 0.27, color="black", lw=1.1)
            lines.append(f"{col} {s_}: n={len(v)}, median={np.median(v):.3f}, "
                         f"IQR=[{np.percentile(v,25):.3f}, {np.percentile(v,75):.3f}], "
                         f"min={v.min():.3f}" if len(v) else f"{col} {s_}: n=0")
        hl = df[(df["sub"] == sub) & (df["ses"] == ses)]
        if not hl.empty and (mask is None or bool(mask[hl.index[0]])):
            axg.scatter([0 if ses == "neutral" else 1], [hl[col].iloc[0]], s=22,
                        facecolor="none", edgecolor="black", lw=0.8, zorder=5)
        if col == "occipital_alpha_ratio":
            axg.axhline(1.0, color="#999999", lw=0.6, ls=":")
        axg.set_xticks([0, 1])
        axg.set_xticklabels(["Neutral", "Ecological"])
        axg.set_xlim(-0.5, 1.5)
        axg.set_ylabel(label)
        panel(axg, letter, x=-0.42)
    n_excl = int((~gated).sum())
    lines.append(f"Sessions without a reliable ET-EEG blink alignment (et_align_z < "
                 f"{ET_ALIGN_Z_MIN:g}), left out of panel c: {n_excl}")
    lines.append(f"Sessions with no component removed: {int((df['n_removed'] == 0).sum())}; "
                 f"flags: " + "; ".join(f"sub-{r['sub']} {r['ses']}: {r['flags']}"
                                         for _, r in df.iterrows()
                                         if isinstance(r["flags"], str) and r["flags"].strip()))
    save(fig, out_dir, "fig_ica_validation")
    (out_dir / "fig_ica_validation.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join("     " + l for l in lines))


# ════════════════════════════════════════════════════════════════════════════
# 3. Worked example
# ════════════════════════════════════════════════════════════════════════════

def choose_window(blocks, blinks_eeg, beats_eeg, flagged, dur, margin=5.0):
    """First 20 s inside a 3-Back block with 2-4 blinks, a flagged beat preferred."""
    best = None
    for _, r in blocks[blocks["Condition"] == "3-Back"].iterrows():
        for t0 in np.arange(r["Onset_Start_s"] + margin, r["Onset_End_s"] - dur, 1.0):
            nb = int(((blinks_eeg >= t0) & (blinks_eeg < t0 + dur)).sum())
            nf = int(((beats_eeg >= t0) & (beats_eeg < t0 + dur) & flagged).sum())
            if not 2 <= nb <= 4:
                continue
            score = (1 if nf else 0, -abs(nb - 3))
            if best is None or score > best[0]:
                best = (score, float(t0), r)
            if score == (1, 0):
                return best[1], best[2]
    if best is None:
        r = blocks[blocks["Condition"] == "3-Back"].iloc[0]
        return float(r["Onset_Start_s"] + margin), r
    return best[1], best[2]


def shade(ax, ev, t0, t1, color, alpha, label=None):
    first = True
    for on, off in ev:
        if off < t0 or on > t1:
            continue
        ax.axvspan(max(on, t0) - t0, min(off, t1) - t0, color=color, alpha=alpha,
                   lw=0, label=label if first else None)
        first = False


def fig_example(bids_root, processed_root, sub, ses, t0_arg, dur, out_dir):
    participant, session = f"sub-{sub}", f"ses-{ses}"
    prefix = f"{participant}_{session}_{TASK}"
    raw_dir = Path(bids_root) / participant / session / "eeg"
    pdir = Path(processed_root) / participant / session
    et_dir, ecg_dir = pdir / "eyetracking", pdir / "ecg"

    e1, m1 = ET.load_physio(ET._find(raw_dir, prefix, "eye1", "tsv.gz"),
                            raw_dir / f"{prefix}_recording-eye1_physio.json", "eye1")
    e2, _ = ET.load_physio(ET._find(raw_dir, prefix, "eye2", "tsv.gz"),
                           raw_dir / f"{prefix}_recording-eye2_physio.json", "eye2")
    st_et = float(m1.get("StartTime", 0.0))
    pupil = pd.read_csv(et_dir / f"{prefix}_pupil_clean.tsv", sep="\t")
    gaze = pd.read_csv(et_dir / f"{prefix}_gaze_clean.tsv", sep="\t")
    blinks = pd.read_csv(et_dir / f"{prefix}_events_blinks.tsv", sep="\t")
    fix = pd.read_csv(et_dir / f"{prefix}_events_fixations.tsv", sep="\t")
    sac = pd.read_csv(et_dir / f"{prefix}_events_saccades.tsv", sep="\t")
    for d in (e1, e2, pupil, gaze):
        d["t"] = d["timestamp"] + st_et
    for d in (blinks, fix, sac):
        d["on"], d["off"] = d["onset"] + st_et, d["offset"] + st_et

    ecg_meta = json.loads((ecg_dir / f"{prefix}_desc-preproc_ecg.json").read_text())
    st_ecg = float(ecg_meta.get("StartTime", 0.0))
    ecg = pd.read_csv(ecg_dir / f"{prefix}_desc-preproc_ecg.tsv.gz", sep="\t",
                      usecols=["time_s", "LeadII"])
    ecg["t"] = ecg["time_s"] + st_ecg
    rp = pd.read_csv(ecg_dir / f"{prefix}_desc-rpeaks_events.tsv", sep="\t")
    rp["t"] = rp["onset"] + st_ecg
    flagged = rp["artefact"].astype(int).to_numpy() == 1

    blocks = pd.read_csv(pdir / f"{prefix}_blocks_metadata.csv")
    if t0_arg is None:
        t0, blk = choose_window(blocks, blinks["on"].to_numpy(), rp["t"].to_numpy(),
                                flagged, dur)
    else:
        t0 = float(t0_arg)
        inb = blocks[(blocks["Onset_Start_s"] <= t0) & (blocks["Onset_End_s"] > t0)]
        blk = inb.iloc[0] if not inb.empty else None
    t1 = t0 + dur

    def win(d):
        return d[(d["t"] >= t0) & (d["t"] <= t1)]

    fig, axes = plt.subplots(4, 1, figsize=(W2, 4.6), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1, 1, 1.1], hspace=0.28))
    bl_ev = list(zip(blinks["on"], blinks["off"]))

    ax = axes[0]
    for d, lab, col in ((win(e1), "left", OKABE["blue"]), (win(e2), "right", OKABE["orange"])):
        ax.plot(d["t"] - t0, d["pupil_size"], lw=0.7, color=col, label=f"raw, {lab} eye")
    shade(ax, bl_ev, t0, t1, OKABE["grey"], 0.25, "detected blink")
    ax.set_ylabel("Pupil (mm)")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22))
    panel(ax, "a", x=-0.10)

    ax = axes[1]
    p = win(pupil)
    ax.plot(p["t"] - t0, p["pupil_mean"], lw=0.9, color=OKABE["black"],
            label="clean, binocular mean (baseline-corrected)")
    shade(ax, bl_ev, t0, t1, OKABE["grey"], 0.25)
    ax.set_ylabel("Δ pupil (mm)")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, 1.22))
    panel(ax, "b", x=-0.10)

    ax = axes[2]
    g = win(gaze)
    shade(ax, list(zip(fix["on"], fix["off"])), t0, t1, OKABE["green"], 0.18, "fixation")
    shade(ax, list(zip(sac["on"], sac["off"])), t0, t1, OKABE["verm"], 0.45, "saccade")
    shade(ax, bl_ev, t0, t1, OKABE["grey"], 0.25)
    ax.plot(g["t"] - t0, g["velocity_deg_s"], lw=0.7, color=OKABE["black"])
    ax.axhline(ET.IVT_VELOCITY_THRESH, color=OKABE["purple"], lw=0.7, ls="--",
               label=f"I-VT threshold ({ET.IVT_VELOCITY_THRESH:g} °/s)")
    vmax = np.nanpercentile(g["velocity_deg_s"], 99.5) if len(g) else 100
    ax.set_ylim(0, max(60, vmax * 1.1))
    ax.set_ylabel("Gaze velocity (°/s)")
    ax.legend(frameon=False, ncol=3, loc="upper left", bbox_to_anchor=(0, 1.22))
    panel(ax, "c", x=-0.10)

    ax = axes[3]
    e = win(ecg)
    ax.plot(e["t"] - t0, e["LeadII"] / 1000, lw=0.6, color=OKABE["black"])
    r = rp[(rp["t"] >= t0) & (rp["t"] <= t1)]
    amp = np.interp(r["t"], ecg["t"], ecg["LeadII"]) / 1000
    good = r["artefact"].astype(int).to_numpy() == 0
    ax.scatter(r["t"][good] - t0, amp[good], s=9, color=OKABE["blue"], zorder=4,
               label="R-peak", lw=0)
    ax.scatter(r["t"][~good] - t0, amp[~good], s=16, marker="x", color=OKABE["verm"],
               zorder=5, label="flagged beat", lw=0.9)
    ax.set_ylabel("Lead II (mV)")
    ax.set_xlabel("Time (s)")
    ax.set_xlim(0, dur)
    ax.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.22))
    panel(ax, "d", x=-0.10)

    cond = blk["Condition"] if blk is not None else "?"
    rel = t0 - float(blk["Onset_Start_s"]) if blk is not None else float("nan")
    n_bl = int(((blinks["on"] < t1) & (blinks["off"] > t0)).sum())
    n_fx = int(((fix["on"] < t1) & (fix["off"] > t0)).sum())
    n_sc = int(((sac["on"] < t1) & (sac["off"] > t0)).sum())
    info = [f"{participant} {ses}, {cond} block, window {t0:.2f}-{t1:.2f} s "
            f"(EEG time; {rel:.1f} s after block start)",
            f"blinks {n_bl}, fixations {n_fx}, saccades {n_sc}, "
            f"R-peaks {len(r)} (flagged {int((~good).sum())})",
            f"reproduce: --sub {sub} --ses {ses} --t0 {t0:.2f}"]
    save(fig, out_dir, "fig_worked_example")
    (out_dir / "fig_worked_example.txt").write_text("\n".join(info) + "\n", encoding="utf-8")
    print("\n".join("     " + l for l in info))


def main():
    ap = argparse.ArgumentParser(description="Methods figures (paper 3.3)")
    ap.add_argument("--bids-root", type=Path, default=ROOT / "data" / "raw_bids")
    ap.add_argument("--processed-root", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--ica-table", type=Path,
                    default=ROOT / "data" / "results" / "02_preprocessing"
                    / "ica_validation" / "ica_validation.tsv")
    ap.add_argument("--sub", default="13")
    ap.add_argument("--ses", default="neutral", choices=["neutral", "ecologico"])
    ap.add_argument("--t0", type=float, default=None,
                    help="Start of the worked-example window (EEG time, s)")
    ap.add_argument("--dur", type=float, default=20.0)
    ap.add_argument("--only", nargs="*", choices=["pipeline", "ica", "example"],
                    default=["pipeline", "ica", "example"])
    ap.add_argument("--out", type=Path, default=HERE / "results" / "methods_figures")
    args = ap.parse_args()
    setup_style()
    sub = args.sub.replace("sub-", "").zfill(2)
    if "pipeline" in args.only:
        print("[1] pipeline diagram")
        fig_pipeline(args.out)
    if "ica" in args.only:
        print("[2] ICA validation")
        fig_ica(args.bids_root, args.processed_root, args.ica_table, sub, args.ses, args.out)
    if "example" in args.only:
        print("[3] worked example")
        fig_example(args.bids_root, args.processed_root, sub, args.ses, args.t0,
                    args.dur, args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
