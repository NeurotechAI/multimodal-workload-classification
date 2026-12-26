"""
app_preprocessing_qa.py -- Streamlit QA dashboard for preprocessing inspection.
================================================================================
Shows raw vs preprocessed signals for EEG, eye-tracking, and ECG with
time-aligned zoom/pan and N-back block boundary overlays.

Run:  streamlit run qa_tools/app_preprocessing_qa.py
"""

from __future__ import annotations

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd

from loaders import (
    list_subjects, list_sessions, load_blocks_metadata,
    load_eeg_raw, load_eeg_preprocessed, eeg_to_df,
    load_et_raw, load_et_preprocessed,
    load_ecg_raw, load_ecg_preprocessed,
    load_rpeaks, compute_psd,
)

st.set_page_config(
    page_title="Preprocessing QA",
    layout="wide",
    initial_sidebar_state="expanded",
)

BLOCK_COLORS = {
    "1-Back": "rgba(86, 180, 233, 0.15)",
    "2-Back": "rgba(230, 159, 0, 0.15)",
    "3-Back": "rgba(213, 94, 0, 0.15)",
    "Rest":   "rgba(200, 200, 200, 0.08)",
    "Calibration": "rgba(180, 180, 180, 0.05)",
}

BLOCK_BORDER_COLORS = {
    "1-Back": "rgba(86, 180, 233, 0.4)",
    "2-Back": "rgba(230, 159, 0, 0.4)",
    "3-Back": "rgba(213, 94, 0, 0.4)",
    "Rest":   "rgba(200, 200, 200, 0.2)",
    "Calibration": "rgba(180, 180, 180, 0.1)",
}


def add_block_bands(fig, blocks_df, row=None, rows=None):
    """Overlay N-back block boundaries as vertical shaded rectangles."""
    if blocks_df.empty:
        return

    target_rows = rows if rows else ([row] if row else [1])

    for _, blk in blocks_df.iterrows():
        cond = blk.get("Condition", "")
        if cond == "Calibration":
            continue

        t_start = blk.get("Onset_Start_s", None)
        t_end = blk.get("Onset_End_s", None)
        if pd.isna(t_start) or pd.isna(t_end):
            continue

        label = cond if "Back" in cond else "Rest" if "Rest" in cond else cond
        fill = BLOCK_COLORS.get(label, "rgba(128,128,128,0.1)")
        border = BLOCK_BORDER_COLORS.get(label, "rgba(128,128,128,0.2)")

        for r in target_rows:
            fig.add_vrect(
                x0=t_start, x1=t_end,
                fillcolor=fill,
                line=dict(color=border, width=0.5),
                row=r, col=1,
                annotation_text=label if r == target_rows[0] else None,
                annotation_position="top left" if r == target_rows[0] else None,
                annotation_font_size=9,
            )


def make_signal_figure(title, raw_time, raw_val, clean_time, clean_val,
                       ylabel, blocks_df, raw_label="Raw", clean_label="Preprocessed"):
    """Create a two-row Plotly figure: raw on top, preprocessed on bottom."""
    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=(f"{title} - {raw_label}", f"{title} - {clean_label}"),
    )

    fig.add_trace(
        go.Scattergl(x=raw_time, y=raw_val, mode="lines",
                     line=dict(width=0.5, color="#0072B2"), name=raw_label),
        row=1, col=1,
    )
    fig.add_trace(
        go.Scattergl(x=clean_time, y=clean_val, mode="lines",
                     line=dict(width=0.5, color="#D55E00"), name=clean_label),
        row=2, col=1,
    )

    add_block_bands(fig, blocks_df, rows=[1, 2])

    fig.update_yaxes(title_text=ylabel, row=1, col=1)
    fig.update_yaxes(title_text=ylabel, row=2, col=1)
    fig.update_xaxes(title_text="Time (s)", row=2, col=1)
    fig.update_layout(
        height=500,
        margin=dict(l=60, r=20, t=40, b=40),
        showlegend=False,
        hovermode="x unified",
    )
    return fig


# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.title("Preprocessing QA")
st.sidebar.markdown("Inspect raw vs preprocessed signals with block boundaries.")

subjects = list_subjects()
if not subjects:
    st.error("No subjects found in data/processed/. Check data paths.")
    st.stop()

sub = st.sidebar.selectbox("Subject", subjects, index=0)
sessions = list_sessions(sub)
if not sessions:
    st.error(f"No sessions found for {sub}.")
    st.stop()

ses = st.sidebar.selectbox("Session", sessions, index=0)

st.sidebar.markdown("---")
show_eeg = st.sidebar.checkbox("Show EEG", value=True)
show_et = st.sidebar.checkbox("Show Eye-tracking", value=True)
show_ecg = st.sidebar.checkbox("Show ECG", value=True)

downsample = st.sidebar.slider("EEG downsample factor", 1, 16, 4,
                                help="Higher = faster rendering, lower resolution")

blocks_df = load_blocks_metadata(sub, ses)

st.title(f"Preprocessing QA: {sub} / {ses}")

if not blocks_df.empty:
    n_blocks = len(blocks_df[blocks_df["Condition"].str.contains("Back", na=False)])
    conditions = blocks_df[blocks_df["Condition"].str.contains("Back", na=False)]["Condition"].unique()
    st.caption(f"{n_blocks} N-back blocks: {', '.join(sorted(conditions))}")

# ── EEG Panel ────────────────────────────────────────────────────────────────

if show_eeg:
    st.header("EEG")

    with st.spinner("Loading EEG data..."):
        eeg_raw = load_eeg_raw(sub, ses)
        eeg_clean = load_eeg_preprocessed(sub, ses)

    if eeg_raw is None and eeg_clean is None:
        st.warning("No EEG data found for this session.")
    else:
        available_channels = []
        if eeg_clean is not None:
            available_channels = eeg_clean.ch_names
        elif eeg_raw is not None:
            available_channels = eeg_raw.ch_names

        default_channels = available_channels[:4] if len(available_channels) >= 4 else available_channels
        selected_channels = st.multiselect(
            "EEG channels", available_channels, default=default_channels,
            max_selections=6,
        )

        if selected_channels:
            for ch in selected_channels:
                raw_df = eeg_to_df(eeg_raw, [ch], downsample) if eeg_raw else pd.DataFrame()
                clean_df = eeg_to_df(eeg_clean, [ch], downsample) if eeg_clean else pd.DataFrame()

                has_raw = not raw_df.empty and ch in raw_df.columns
                has_clean = not clean_df.empty and ch in clean_df.columns

                if has_raw and has_clean:
                    fig = make_signal_figure(
                        ch,
                        raw_df["time_s"], raw_df[ch],
                        clean_df["time_s"], clean_df[ch],
                        "Amplitude (uV)", blocks_df,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                elif has_clean:
                    fig = go.Figure()
                    fig.add_trace(go.Scattergl(
                        x=clean_df["time_s"], y=clean_df[ch],
                        mode="lines", line=dict(width=0.5, color="#D55E00"),
                    ))
                    add_block_bands(fig, blocks_df, row=None, rows=[1])
                    fig.update_layout(
                        title=f"{ch} - Preprocessed only",
                        xaxis_title="Time (s)", yaxis_title="Amplitude (uV)",
                        height=300, margin=dict(l=60, r=20, t=40, b=40),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                elif has_raw:
                    fig = go.Figure()
                    fig.add_trace(go.Scattergl(
                        x=raw_df["time_s"], y=raw_df[ch],
                        mode="lines", line=dict(width=0.5, color="#0072B2"),
                    ))
                    fig.update_layout(
                        title=f"{ch} - Raw only",
                        xaxis_title="Time (s)", yaxis_title="Amplitude (uV)",
                        height=300, margin=dict(l=60, r=20, t=40, b=40),
                    )
                    st.plotly_chart(fig, use_container_width=True)

        # ── PSD: Raw vs Preprocessed ─────────────────────────────────
        st.subheader("EEG Power Spectral Density")

        psd_channels = st.multiselect(
            "PSD channels", available_channels,
            default=selected_channels[:3] if selected_channels else [],
            max_selections=4,
            key="psd_channels",
        )

        if psd_channels:
            has_raw_psd = eeg_raw is not None
            has_clean_psd = eeg_clean is not None

            if has_raw_psd or has_clean_psd:
                fig_psd = make_subplots(
                    rows=2, cols=1,
                    shared_xaxes=True,
                    vertical_spacing=0.10,
                    subplot_titles=("PSD - Raw", "PSD - Preprocessed"),
                )

                palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]

                if has_raw_psd:
                    freqs_raw, psds_raw = compute_psd(eeg_raw, psd_channels)
                    for i, ch in enumerate(psd_channels):
                        if ch in eeg_raw.ch_names:
                            ch_idx = [c for c in psd_channels if c in eeg_raw.ch_names].index(ch)
                            if ch_idx < psds_raw.shape[0]:
                                fig_psd.add_trace(
                                    go.Scatter(
                                        x=freqs_raw, y=10 * np.log10(psds_raw[ch_idx] + 1e-20),
                                        mode="lines", name=f"{ch} (raw)",
                                        line=dict(width=1.2, color=palette[i % len(palette)]),
                                        legendgroup=ch, showlegend=True,
                                    ),
                                    row=1, col=1,
                                )

                if has_clean_psd:
                    freqs_clean, psds_clean = compute_psd(eeg_clean, psd_channels)
                    for i, ch in enumerate(psd_channels):
                        if ch in eeg_clean.ch_names:
                            ch_idx = [c for c in psd_channels if c in eeg_clean.ch_names].index(ch)
                            if ch_idx < psds_clean.shape[0]:
                                fig_psd.add_trace(
                                    go.Scatter(
                                        x=freqs_clean, y=10 * np.log10(psds_clean[ch_idx] + 1e-20),
                                        mode="lines", name=f"{ch} (clean)",
                                        line=dict(width=1.2, color=palette[i % len(palette)]),
                                        legendgroup=ch, showlegend=True,
                                    ),
                                    row=2, col=1,
                                )

                # Band shading
                bands = [
                    ("Delta", 1, 4, "rgba(150,150,150,0.08)"),
                    ("Theta", 4, 8, "rgba(86,180,233,0.08)"),
                    ("Alpha", 8, 12, "rgba(0,158,115,0.08)"),
                    ("Beta", 13, 30, "rgba(230,159,0,0.08)"),
                    ("Gamma", 30, 45, "rgba(213,94,0,0.08)"),
                ]
                for band_name, lo, hi, fill_color in bands:
                    for r in [1, 2]:
                        fig_psd.add_vrect(
                            x0=lo, x1=hi, fillcolor=fill_color,
                            line_width=0, row=r, col=1,
                            annotation_text=band_name if r == 1 else None,
                            annotation_position="top left" if r == 1 else None,
                            annotation_font_size=8,
                        )

                fig_psd.update_yaxes(title_text="Power (dB uV²/Hz)", row=1, col=1)
                fig_psd.update_yaxes(title_text="Power (dB uV²/Hz)", row=2, col=1)
                fig_psd.update_xaxes(title_text="Frequency (Hz)", row=2, col=1)
                fig_psd.update_layout(
                    height=550,
                    margin=dict(l=60, r=20, t=40, b=40),
                    hovermode="x unified",
                )
                st.plotly_chart(fig_psd, use_container_width=True)

# ── Eye-tracking Panel ───────────────────────────────────────────────────────

if show_et:
    st.header("Eye-tracking (Pupillometry)")

    with st.spinner("Loading eye-tracking data..."):
        et_raw = load_et_raw(sub, ses)
        et_clean = load_et_preprocessed(sub, ses)

    if et_raw is None and et_clean is None:
        st.warning("No eye-tracking data found for this session.")
    else:
        has_raw = et_raw is not None and "pupil_size" in et_raw.columns
        has_clean = et_clean is not None and "pupil_mean" in et_clean.columns

        if has_raw and has_clean:
            raw_ds = et_raw.iloc[::2].reset_index(drop=True) if len(et_raw) > 50000 else et_raw
            fig = make_signal_figure(
                "Pupil diameter",
                raw_ds["timestamp"], raw_ds["pupil_size"],
                et_clean["timestamp"], et_clean["pupil_mean"],
                "Diameter (mm)", blocks_df,
                raw_label="Raw (left eye)", clean_label="Cleaned (mean L+R)",
            )
            st.plotly_chart(fig, use_container_width=True)
        elif has_clean:
            fig = go.Figure()
            fig.add_trace(go.Scattergl(
                x=et_clean["timestamp"], y=et_clean["pupil_mean"],
                mode="lines", line=dict(width=0.5, color="#D55E00"),
            ))
            add_block_bands(fig, blocks_df, row=None, rows=[1])
            fig.update_layout(
                title="Pupil diameter - Preprocessed",
                xaxis_title="Time (s)", yaxis_title="Diameter (mm)",
                height=350, margin=dict(l=60, r=20, t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

# ── ECG Panel ────────────────────────────────────────────────────────────────

if show_ecg:
    st.header("ECG")

    with st.spinner("Loading ECG data..."):
        ecg_raw = load_ecg_raw(sub, ses)
        ecg_clean = load_ecg_preprocessed(sub, ses)
        rpeaks = load_rpeaks(sub, ses)

    if ecg_raw is None and ecg_clean is None:
        st.warning("No ECG data found for this session.")
    else:
        raw_col = "ecg_lead_II" if ecg_raw is not None and "ecg_lead_II" in ecg_raw.columns else None
        clean_col = "LeadII" if ecg_clean is not None and "LeadII" in ecg_clean.columns else None

        if raw_col and clean_col:
            raw_ds = ecg_raw.iloc[::4].reset_index(drop=True) if len(ecg_raw) > 100000 else ecg_raw
            fig = make_signal_figure(
                "ECG Lead II",
                raw_ds["time_s"], raw_ds[raw_col],
                ecg_clean["time_s"], ecg_clean[clean_col],
                "Amplitude (uV)", blocks_df,
            )

            if rpeaks is not None and "time_s" in rpeaks.columns:
                rpeak_times = rpeaks["time_s"].values
                rpeak_amps = np.interp(rpeak_times, ecg_clean["time_s"].values,
                                        ecg_clean[clean_col].values)
                fig.add_trace(
                    go.Scattergl(
                        x=rpeak_times, y=rpeak_amps,
                        mode="markers", marker=dict(color="red", size=3),
                        name="R-peaks",
                    ),
                    row=2, col=1,
                )

            st.plotly_chart(fig, use_container_width=True)
        elif clean_col:
            fig = go.Figure()
            fig.add_trace(go.Scattergl(
                x=ecg_clean["time_s"], y=ecg_clean[clean_col],
                mode="lines", line=dict(width=0.5, color="#D55E00"),
            ))
            add_block_bands(fig, blocks_df, row=None, rows=[1])
            fig.update_layout(
                title="ECG Lead II - Preprocessed",
                xaxis_title="Time (s)", yaxis_title="Amplitude (uV)",
                height=350, margin=dict(l=60, r=20, t=40, b=40),
            )
            st.plotly_chart(fig, use_container_width=True)

# ── Block summary table ──────────────────────────────────────────────────────

if not blocks_df.empty:
    st.header("Block summary")
    display_cols = ["Block_Index", "Condition", "Onset_Start_s", "Onset_End_s",
                    "Duration_s", "Total_Trials", "Accuracy"]
    display_cols = [c for c in display_cols if c in blocks_df.columns]
    st.dataframe(blocks_df[display_cols], use_container_width=True, hide_index=True)
