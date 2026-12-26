#!/usr/bin/env python3
"""
feature_selection_frequency.py -- How often each feature enters the in-fold top-40.
==================================================================================
Read-only on 07_calibration_norm/step05_center/fold_selection_cache/*.json
(one entry per outer fold: the 40 features ranked by block-level ANOVA F on
that fold's training blocks, best first).

Writes, under --out (default results/feature_selection_frequency):
  selection_frequency_long.tsv   case x feature: modality, n_folds, n_selected,
                                 pct_folds, mean/median rank when selected (1 = best)
  selection_frequency_wide.tsv   feature x case (% of folds), sorted by the mean of cases 3 and 5
  top20_case<N>.tsv              20 most frequently selected features per case
                                 (figures also print the mean rank, which separates
                                 features tied at 100 %)
  modality_share.tsv             case x modality: mean share of the 40 slots (%), SD over folds
  fig_selection_frequency_case3_case5.png|pdf   main figure (cases 3 and 5)
  fig_selection_frequency_case1_case2_case4.png|pdf   supplementary

Ties in pct_folds are broken by mean rank (lower = selected higher up).

Usage (from 06_paper_analyses):
  python feature_selection_frequency.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from paper_style import (setup_style, save, classify_modality,
                         MODALITY_COLOR, MODALITY_LABEL, W2, MM)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CASE_NAME = {1: "Case 1 · within-subject, within-session",
             2: "Case 2 · within-subject, cross-session",
             3: "Case 3 · cross-subject, within-session",
             4: "Case 4 · cross-subject, cross-session",
             5: "Case 5 · cross-subject, combined sessions"}


def load_cache(cache_dir, k):
    out = {}
    for f in sorted(cache_dir.glob(f"case*_k{k}_*.json")):
        case = int(f.name.split("_")[0].replace("case", ""))
        if case in out:
            raise SystemExit(f"Two caches for case {case} in {cache_dir}; pass --cache-dir to one run")
        folds = json.load(open(f, encoding="utf-8"))
        bad = {n: len(v) for n, v in folds.items() if len(v) != k}
        if bad:
            raise SystemExit(f"{f.name}: folds without {k} features: {bad}")
        out[case] = (f.name, folds)
    return out


def frequency(folds):
    n = len(folds)
    rec = {}
    for feats in folds.values():
        for r, feat in enumerate(feats, start=1):
            rec.setdefault(feat, []).append(r)
    rows = [{"feature": f, "modality": classify_modality(f), "n_folds": n,
             "n_selected": len(r), "pct_folds": 100 * len(r) / n,
             "mean_rank": float(np.mean(r)), "median_rank": float(np.median(r))}
            for f, r in rec.items()]
    return (pd.DataFrame(rows)
            .sort_values(["pct_folds", "mean_rank"], ascending=[False, True])
            .reset_index(drop=True))


def modality_share(folds, k):
    shares = pd.DataFrame([{m: 100 * sum(classify_modality(f) == m for f in feats) / k
                            for m in ("eeg", "et", "ecg")} for feats in folds.values()])
    return shares.agg(["mean", "std"]).T


def plot_cases(long, cases, out_dir, name, top=20):
    n = len(cases)
    if n <= 2:   # side by side (main figure)
        fig, axes = plt.subplots(1, n, figsize=(W2, (8 + 2.6 * top) * MM),
                                 gridspec_kw={"wspace": 0.95})
    else:        # stacked, one case per row (supplementary figure)
        fig, axes = plt.subplots(n, 1, figsize=(W2 * 0.62, n * (14 + 2.6 * top) * MM),
                                 gridspec_kw={"hspace": 0.45})
    axes = np.atleast_1d(axes)
    for i, (ax, case) in enumerate(zip(axes, cases)):
        d = long[long["case"] == case].head(top).iloc[::-1]
        y = np.arange(len(d))
        cols = [MODALITY_COLOR[m] for m in d["modality"]]
        ax.hlines(y, 0, d["pct_folds"], color=cols, lw=1.1)
        ax.scatter(d["pct_folds"], y, color=cols, s=14, zorder=3, lw=0)
        ax.set_yticks(y)
        ax.set_yticklabels(d["feature"], fontsize=5.6)
        for yy, (pct, rk) in enumerate(zip(d["pct_folds"], d["mean_rank"])):
            ax.text(104, yy, f"{rk:.1f}", va="center", ha="left", fontsize=5.6, color="0.3")
        ax.text(104, len(d) - 0.2, "mean\nrank", va="bottom", ha="left", fontsize=5.6, color="0.3")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xlabel("Folds in which the feature is in the top 40 (%)")
        nf = int(d["n_folds"].iloc[0])
        ax.set_title(f"{CASE_NAME[case]}\n({nf} outer folds)", fontsize=7, loc="left")
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", lw=0.3, color="0.85")
        ax.set_axisbelow(True)
    handles = [Patch(color=MODALITY_COLOR[m], label=MODALITY_LABEL[m]) for m in ("eeg", "et", "ecg")]
    ax.set_xlim(0, 100)
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    for i, ax in enumerate(axes):
        ax.set_clip_on(False)
        bb = ax.get_tightbbox(r).transformed(inv)
        fig.text(bb.x0, bb.y1 + 0.01, "abcde"[i], fontsize=9, fontweight="bold",
                 va="bottom", ha="left")
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False,
               bbox_to_anchor=(0.5, -0.02))
    save(fig, out_dir, name)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--cache-dir", type=Path,
                    default=ROOT / "07_calibration_norm" / "step05_center" / "fold_selection_cache")
    ap.add_argument("--k", type=int, default=40)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--out", type=Path, default=HERE / "results" / "feature_selection_frequency")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    setup_style()

    caches = load_cache(a.cache_dir, a.k)
    long, share = [], []
    for case, (fname, folds) in sorted(caches.items()):
        fr = frequency(folds)
        fr.insert(0, "case", case)
        long.append(fr)
        ms = modality_share(folds, a.k).reset_index().rename(
            columns={"index": "modality", "mean": "share_mean_pct", "std": "share_sd_pct"})
        ms.insert(0, "case", case)
        ms.insert(1, "n_folds", len(folds))
        share.append(ms)
        fr.head(a.top).to_csv(a.out / f"top{a.top}_case{case}.tsv", sep="\t", index=False,
                              float_format="%.2f")
        print(f"case {case}: {fname}  {len(folds)} folds, {len(fr)} distinct features selected")
    long = pd.concat(long, ignore_index=True)
    long.to_csv(a.out / "selection_frequency_long.tsv", sep="\t", index=False, float_format="%.2f")
    pd.concat(share, ignore_index=True).to_csv(a.out / "modality_share.tsv", sep="\t",
                                               index=False, float_format="%.2f")

    wide = long.pivot_table(index=["feature", "modality"], columns="case",
                            values="pct_folds", fill_value=0.0)
    wide.columns = [f"case{c}_pct" for c in wide.columns]
    key = [c for c in ("case3_pct", "case5_pct") if c in wide.columns]
    wide = wide.assign(_k=wide[key].mean(axis=1)).sort_values("_k", ascending=False).drop(columns="_k")
    wide.reset_index().to_csv(a.out / "selection_frequency_wide.tsv", sep="\t", index=False,
                              float_format="%.2f")

    plot_cases(long, [c for c in (3, 5) if c in caches], a.out,
               "fig_selection_frequency_case3_case5", a.top)
    plot_cases(long, [c for c in (1, 2, 4) if c in caches], a.out,
               "fig_selection_frequency_case1_case2_case4", a.top)
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
