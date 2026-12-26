#!/usr/bin/env python3
"""
analysis_per_subject.py — Per-subject AUC distribution for the LOSO cases.
=========================================================================
Shows the AUC of every individual held-out subject, so a mean that hides
non-working subjects cannot pass unnoticed.

A caveat that is built into the figure
--------------------------------------
A subject's AUC is computed on that subject's blocks only — 10 blocks in
Case 3, 16 in Case 5.  With 5 positives and 5 negatives an AUC can only
take multiples of 1/25 and, under the null, has a standard deviation of
roughly 0.17.  Counting how many subjects sit above 0.5 therefore
overstates precision: about half of them would land above 0.5 by chance
alone.  When a permutation null is available
(``results/permutation/*_per_subject_null.csv``, produced by
``analysis_permutation.py``) the figure shades the null's central 95 %
band and additionally reports how many subjects clear its 95th
percentile, which is the defensible version of "this subject works".

Outputs
    results/per_subject_auc_summary.csv
    figures/analysis/per_subject_auc.png|svg

Usage
    python analysis_per_subject.py --results_dir results
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from analysis_common import (
    ALL_MODELS, CASE_SHORT, CHANCE_AUC, LOSO_CASES, MODEL_COLORS,
    MODEL_DISPLAY, FIG_W_DOUBLE, save_fig, setup_style,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def load_null_bands(results_dir, metric="auc_roc"):
    """Per (case, model) percentiles of the per-subject permutation null."""
    perm_dir = Path(results_dir) / "permutation"
    if not perm_dir.exists():
        return {}
    bands = {}
    for path in sorted(perm_dir.glob("*_per_subject_null.csv")):
        df = pd.read_csv(path)
        if metric not in df.columns:
            continue
        for (case, model), grp in df.groupby(["case", "model"]):
            vals = grp[metric].dropna().values
            if len(vals) < 20:
                continue
            bands[(int(case), model)] = {
                "p2_5": float(np.percentile(vals, 2.5)),
                "p50": float(np.percentile(vals, 50)),
                "p95": float(np.percentile(vals, 95)),
                "p97_5": float(np.percentile(vals, 97.5)),
                "n": int(len(vals)),
            }
    return bands


def plot_distribution(scores, cases, models, bands, fig_dir,
                      metric="auc_roc"):
    fig, axes = plt.subplots(1, len(cases), figsize=(FIG_W_DOUBLE, 3.0),
                             squeeze=False, sharey=True)
    rng = np.random.default_rng(42)

    for ax, case in zip(axes[0], cases):
        present = [m for m in models
                   if not scores[(scores["case"] == case)
                                 & (scores["model"] == m)][metric]
                   .dropna().empty]
        for i, model in enumerate(present):
            vals = scores[(scores["case"] == case)
                          & (scores["model"] == model)][metric].dropna().values
            color = MODEL_COLORS.get(model, "#666666")

            band = bands.get((case, model))
            if band is not None:
                ax.add_patch(plt.Rectangle(
                    (i - 0.42, band["p2_5"]), 0.84,
                    band["p97_5"] - band["p2_5"],
                    facecolor="#BBBBBB", alpha=0.25, edgecolor="none",
                    zorder=0))
                ax.plot([i - 0.42, i + 0.42], [band["p95"]] * 2,
                        color="#666666", linewidth=0.7, linestyle="--",
                        zorder=1)

            ax.boxplot([vals], positions=[i], widths=0.45,
                       patch_artist=True, showfliers=False,
                       boxprops=dict(facecolor=color, alpha=0.25,
                                     edgecolor=color),
                       medianprops=dict(color=color, linewidth=1.5),
                       whiskerprops=dict(color=color),
                       capprops=dict(color=color), zorder=2)
            jitter = rng.uniform(-0.13, 0.13, len(vals))
            ax.scatter(np.full(len(vals), i) + jitter, vals, s=14,
                       color=color, alpha=0.75, edgecolors="white",
                       linewidths=0.3, zorder=3)

            n_above = int((vals > CHANCE_AUC).sum())
            label = f"{n_above}/{len(vals)}"
            if band is not None:
                label += f"\n{int((vals > band['p95']).sum())}/{len(vals)}*"
            ax.text(i, -0.055, label, ha="center", va="top", fontsize=6,
                    transform=ax.get_xaxis_transform())

        ax.axhline(CHANCE_AUC, color="#333333", linestyle=":", linewidth=0.8)
        ax.set_xticks(range(len(present)))
        ax.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in present],
                           rotation=30, ha="right")
        ax.set_title(CASE_SHORT.get(case, f"Case {case}"), fontsize=8,
                     loc="left")
        ax.set_ylim(-0.02, 1.06)

    axes[0][0].set_ylabel("AUC-ROC per held-out subject")
    note = ("Counts under each box: subjects above 0.5"
            + (";  * above the 95th percentile of the permutation null"
               if bands else ""))
    fig.suptitle("Per-subject performance, cross-subject cases",
                 fontsize=9, y=1.03)
    fig.text(0.5, -0.10, note, ha="center", fontsize=6.5, color="#444444")
    fig.tight_layout()
    return save_fig(fig, fig_dir, "per_subject_auc")


def main():
    ap = argparse.ArgumentParser(
        description="Per-subject AUC distribution for the LOSO cases")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--fig_dir", default="figures/analysis")
    ap.add_argument("--cases", nargs="*", type=int, default=LOSO_CASES)
    ap.add_argument("--models", nargs="*", default=ALL_MODELS)
    ap.add_argument("--metric", default="auc_roc")
    args = ap.parse_args()

    setup_style()
    results_dir = Path(args.results_dir)
    scores_path = results_dir / "subject_level_scores.csv"
    if not scores_path.exists():
        log.error("%s not found — run analysis_aggregate.py first.",
                  scores_path)
        return 1

    scores = pd.read_csv(scores_path, dtype={"subject": str})
    scores = scores[scores["case"].isin(args.cases)
                    & scores["model"].isin(args.models)]
    if scores.empty:
        log.error("No scores for the requested cases/models.")
        return 1

    bands = load_null_bands(results_dir, args.metric)
    if bands:
        log.info("Permutation null available for %d case x model "
                 "combinations", len(bands))
    else:
        log.info("No permutation null found; the figure will show the 0.5 "
                 "reference line only. Run analysis_permutation.py to add "
                 "the null band.")

    rows = []
    for (case, model), grp in scores.groupby(["case", "model"]):
        vals = grp[args.metric].dropna()
        band = bands.get((case, model))
        rows.append({
            "case": case, "model": model, "metric": args.metric,
            "n_subjects": int(len(vals)),
            "n_subjects_no_auc": int(grp[args.metric].isna().sum()),
            "mean": float(vals.mean()) if len(vals) else np.nan,
            "median": float(vals.median()) if len(vals) else np.nan,
            "min": float(vals.min()) if len(vals) else np.nan,
            "max": float(vals.max()) if len(vals) else np.nan,
            "n_above_chance": int((vals > CHANCE_AUC).sum()),
            "frac_above_chance": (float((vals > CHANCE_AUC).mean())
                                  if len(vals) else np.nan),
            "null_p95": band["p95"] if band else np.nan,
            "n_above_null_p95": (int((vals > band["p95"]).sum())
                                 if band else np.nan),
        })
    summary = pd.DataFrame(rows).sort_values(["case", "model"])
    out_path = results_dir / "per_subject_auc_summary.csv"
    summary.to_csv(out_path, index=False, float_format="%.6f")
    log.info("Summary -> %s", out_path)

    present_models = [m for m in args.models
                      if m in set(scores["model"].unique())]
    plot_distribution(scores, args.cases, present_models, bands, args.fig_dir,
                      args.metric)

    print("\n" + "=" * 78)
    print("SUBJECTS ABOVE CHANCE (per-subject AUC)")
    print("=" * 78)
    for _, row in summary.iterrows():
        line = (f"  case {int(row['case'])} {row['model']:<10} "
                f"mean={row['mean']:.3f}  "
                f"above 0.5: {int(row['n_above_chance'])}/"
                f"{int(row['n_subjects'])}")
        if not np.isnan(row["null_p95"]):
            line += (f"   above null p95 ({row['null_p95']:.3f}): "
                     f"{int(row['n_above_null_p95'])}/{int(row['n_subjects'])}")
        if row["n_subjects_no_auc"]:
            line += f"   [{int(row['n_subjects_no_auc'])} subj. w/o both classes]"
        print(line)
    if not bands:
        print("\n  NOTE: with ~10-16 blocks per subject, roughly half of the "
              "subjects\n  would sit above 0.5 under the null. Run "
              "analysis_permutation.py for a\n  calibrated reference.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
