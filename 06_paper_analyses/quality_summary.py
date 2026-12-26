#!/usr/bin/env python3
"""
quality_summary.py -- Reproducible signal-quality table for the classification paper.
=====================================================================================
Read-only. Sources:
  data/processed/processing_summary_step02.csv      EEG ocular ICA per session
  data/processed/sub-XX/ses-YY/eyetracking/*        clean pupil, clean gaze, blink events
  data/features_4s_50/all_ecg_qc.tsv                ECG quality per block
  <features>                                         defines the analysed blocks

Analysed blocks = the 1-Back and 3-Back blocks present in the classification
matrix (default: the calibration-normalised `center` matrix; 22 participants,
352 blocks).  Each block is analysed over the same span as the features: block
onset + 4 s trim to block end (span_start/span_end in all_ecg_qc.tsv, ~56 s).

Definitions (identical to Step 02, applied per block instead of per session):
  pupil valid (%)   samples of pupil_clean.tsv in the span with pupil_mean not NaN
                    (after Step 02 cleaning: gaps <= 500 ms interpolated, track
                    loss > 500 ms left as NaN)
  gaze valid (%)    samples of gaze_clean.tsv in the span with velocity_deg_s not NaN
  blinks / min      blink onsets (events_blinks.tsv, 100-500 ms) in the span / span length
  ICA components    ica_n_removed per session (ocular components removed)
  ICA fit data (%)  ica_fit_chunks_kept x 100: share of the recording's chunks
                    that passed the artefact screen and entered the ICA fit
  ECG clean beats   pct_clean_beats per block; poor block = pct_clean_beats < 80
                    or rr_valid_count < 20

Writes, under --out (default results/quality):
  quality_summary.tsv   metric x group (all, neutral, ecologico): n, mean, sd, min, max, median
  quality_blocks.tsv    one row per analysed block (all per-block metrics)
  quality_sessions.tsv  one row per session (ICA + session means of the block metrics)
  ecg_poor_blocks.tsv   blocks failing either ECG criterion

Usage (from 06_paper_analyses):
  python quality_summary.py
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASK = "task-nback"
ECG_MIN_CLEAN_PCT = 80.0
ECG_MIN_RR = 20


def analysed_blocks(features):
    m = pd.read_csv(features, sep="\t", dtype={"sub": str},
                    usecols=["sub", "ses", "block_idx", "block_level", "window_type"])
    m = m[(m["window_type"] == "block") & m["block_level"].isin([1, 3])]
    b = m.drop_duplicates(["sub", "ses", "block_idx", "block_level"]).drop(columns="window_type")
    b["sub"] = b["sub"].str.zfill(2)
    return b.sort_values(["sub", "ses", "block_idx"]).reset_index(drop=True)


def et_block_metrics(blocks, processed):
    rows = []
    for (sub, ses), g in blocks.groupby(["sub", "ses"]):
        d = processed / f"sub-{sub}" / f"ses-{ses}" / "eyetracking"
        op = f"sub-{sub}_ses-{ses}_{TASK}"
        pup = pd.read_csv(d / f"{op}_pupil_clean.tsv", sep="\t", na_values="n/a",
                          usecols=["timestamp", "pupil_mean"])
        gaz = pd.read_csv(d / f"{op}_gaze_clean.tsv", sep="\t", na_values="n/a",
                          usecols=["timestamp", "velocity_deg_s"])
        bl = pd.read_csv(d / f"{op}_events_blinks.tsv", sep="\t")
        for r in g.itertuples(index=False):
            t0, t1 = r.span_start, r.span_end
            p = pup[(pup["timestamp"] >= t0) & (pup["timestamp"] < t1)]
            v = gaz[(gaz["timestamp"] >= t0) & (gaz["timestamp"] < t1)]
            nb = int(((bl["onset"] >= t0) & (bl["onset"] < t1)).sum())
            dur = t1 - t0
            rows.append({"sub": sub, "ses": ses, "block_idx": r.block_idx,
                         "et_n_samples": len(p),
                         "et_expected_samples": int(round(dur * 50)),
                         "pupil_valid_pct": 100 * p["pupil_mean"].notna().mean() if len(p) else np.nan,
                         "gaze_valid_pct": 100 * v["velocity_deg_s"].notna().mean() if len(v) else np.nan,
                         "n_blinks": nb, "blinks_per_min": nb / (dur / 60)})
    return pd.DataFrame(rows)


def describe(df, col, metric, unit, level, source):
    out = []
    for grp, d in [("all", df)] + [(s, df[df["ses"] == s]) for s in ("neutral", "ecologico")]:
        x = d[col].dropna()
        out.append({"metric": metric, "unit": unit, "level": level, "group": grp, "n": len(x),
                    "mean": x.mean(), "sd": x.std(ddof=1), "min": x.min(), "max": x.max(),
                    "median": x.median(), "source": source})
    return out


def count_row(df, mask_col, metric, source):
    out = []
    for grp, d in [("all", df)] + [(s, df[df["ses"] == s]) for s in ("neutral", "ecologico")]:
        k = int(d[mask_col].sum())
        out.append({"metric": metric, "unit": "blocks", "level": "block", "group": grp,
                    "n": len(d), "mean": np.nan, "sd": np.nan, "min": np.nan, "max": np.nan,
                    "median": np.nan, "count": k, "pct": 100 * k / len(d) if len(d) else np.nan,
                    "source": source})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--features", type=Path, default=ROOT / "data" / "calibration_norm" /
                    "features_4s_50_calnorm_center" / "all_multimodal_features.tsv")
    ap.add_argument("--processed", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--ecg-qc", type=Path, default=ROOT / "data" / "features_4s_50" / "all_ecg_qc.tsv")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "quality")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    blocks = analysed_blocks(a.features)
    ecg = pd.read_csv(a.ecg_qc, sep="\t")
    ecg["sub"] = ecg["sub"].astype(str).str.zfill(2)
    blocks = blocks.merge(ecg, on=["sub", "ses", "block_idx", "block_level"], how="left",
                          validate="one_to_one")
    if blocks["span_start"].isna().any():
        raise SystemExit("Some analysed blocks are missing from all_ecg_qc.tsv")
    n_sub, n_ses = blocks["sub"].nunique(), blocks.groupby(["sub", "ses"]).ngroups
    print(f"Analysed blocks: {len(blocks)} ({n_sub} participants, {n_ses} sessions)")

    et = et_block_metrics(blocks, a.processed)
    blk = blocks.merge(et, on=["sub", "ses", "block_idx"], validate="one_to_one")
    blk["ecg_low_clean"] = blk["pct_clean_beats"] < ECG_MIN_CLEAN_PCT
    blk["ecg_low_rr"] = blk["rr_valid_count"] < ECG_MIN_RR
    blk["ecg_poor"] = blk["ecg_low_clean"] | blk["ecg_low_rr"]
    short = blk["et_n_samples"] < 0.95 * blk["et_expected_samples"]
    if short.any():
        print(f"WARNING: {short.sum()} blocks with < 95 % of the expected ET samples")

    ps = pd.read_csv(a.processed / "processing_summary_step02.csv", dtype={"sub": str})
    ps["sub"] = ps["sub"].str.zfill(2)
    eeg = ps[(ps["modality"] == "eeg") & (ps["status"] == "ok")][
        ["sub", "ses", "ica_applied", "ica_n_removed", "ica_fit_chunks_kept"]].copy()
    eeg["ica_fit_pct"] = 100 * eeg["ica_fit_chunks_kept"]
    keys = blk[["sub", "ses"]].drop_duplicates()
    eeg = keys.merge(eeg, on=["sub", "ses"], how="left", validate="one_to_one")
    if eeg["ica_n_removed"].isna().any():
        raise SystemExit(f"No ICA row for: {eeg[eeg['ica_n_removed'].isna()][['sub','ses']].values.tolist()}")

    sess = eeg.merge(blk.groupby(["sub", "ses"]).agg(
        n_blocks=("block_idx", "size"), pupil_valid_pct=("pupil_valid_pct", "mean"),
        gaze_valid_pct=("gaze_valid_pct", "mean"), blinks_per_min=("blinks_per_min", "mean"),
        pct_clean_beats=("pct_clean_beats", "mean"), n_ecg_poor=("ecg_poor", "sum")).reset_index(),
        on=["sub", "ses"])

    src_ps, src_et, src_ecg = ("processing_summary_step02.csv", "eyetracking/*_clean.tsv + events_blinks.tsv",
                               "all_ecg_qc.tsv")
    rows = []
    rows += describe(eeg, "ica_n_removed", "EEG ocular ICA components removed", "components", "session", src_ps)
    rows += describe(eeg, "ica_fit_pct", "EEG data used to fit the ICA", "%", "session", src_ps)
    rows += describe(blk, "pupil_valid_pct", "Valid pupil samples", "%", "block", src_et)
    rows += describe(blk, "gaze_valid_pct", "Valid gaze samples", "%", "block", src_et)
    rows += describe(blk, "blinks_per_min", "Blink rate", "blinks/min", "block", src_et)
    rows += describe(blk, "pct_clean_beats", "ECG clean beats", "%", "block", src_ecg)
    rows += describe(blk, "rr_valid_count", "ECG valid RR intervals", "intervals", "block", src_ecg)
    rows += count_row(blk, "ecg_low_clean", f"ECG blocks with < {ECG_MIN_CLEAN_PCT:g} % clean beats", src_ecg)
    rows += count_row(blk, "ecg_low_rr", f"ECG blocks with < {ECG_MIN_RR} valid RR intervals", src_ecg)
    rows += count_row(blk, "ecg_poor", "ECG blocks failing either criterion", src_ecg)
    summ = pd.DataFrame(rows)
    cols = ["metric", "unit", "level", "group", "n", "mean", "sd", "min", "max", "median",
            "count", "pct", "source"]
    summ = summ.reindex(columns=cols)
    summ["mean_sd"] = summ.apply(lambda r: "" if pd.isna(r["mean"]) else f"{r['mean']:.2f} ± {r['sd']:.2f}", axis=1)
    summ["range"] = summ.apply(lambda r: "" if pd.isna(r["min"]) else f"{r['min']:.2f}–{r['max']:.2f}", axis=1)
    summ.to_csv(a.out / "quality_summary.tsv", sep="\t", index=False, float_format="%.3f")

    blk.to_csv(a.out / "quality_blocks.tsv", sep="\t", index=False, float_format="%.3f")
    sess.to_csv(a.out / "quality_sessions.tsv", sep="\t", index=False, float_format="%.3f")
    blk[blk["ecg_poor"]][["sub", "ses", "block_idx", "block_level", "pct_clean_beats",
                           "rr_valid_count", "ecg_low_clean", "ecg_low_rr"]].to_csv(
        a.out / "ecg_poor_blocks.tsv", sep="\t", index=False, float_format="%.2f")

    pd.set_option("display.width", 200)
    show = summ[summ["group"] == "all"][["metric", "level", "n", "mean_sd", "range", "count", "pct"]]
    print(show.to_string(index=False))
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
