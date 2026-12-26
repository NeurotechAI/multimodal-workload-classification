#!/usr/bin/env python3
"""
results_figures.py -- Results figures for the classification paper.
===================================================================
Read-only on results/classification/ (written by collect_results.py):

  (a) fig_main_performance   balanced accuracy and AUC per case x model, mean and
                             95 % bootstrap CI over subjects (main_table.tsv)
  (b) fig_modality_ablation  each feature configuration vs all modalities, LR and
                             SVM, cases 3-5, mean and 95 % CI (ablation_long.tsv).
                             Filled marker + asterisk = paired Wilcoxon against
                             "EEG + ET + ECG" significant after Holm correction
                             (p_holm < 0.05 in ablation_vs_all.tsv; Holm family =
                             the 7 configurations within case x model x metric).

Writes PNG + PDF and the plotted values (fig_*_data.tsv) under --out
(default results/results_figures).

Usage (from 06_paper_analyses):
  python results_figures.py
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from paper_style import setup_style, save, panel, OKABE, W2, MM

HERE = Path(__file__).resolve().parent
ML = ["nb", "knn", "svm", "rf", "lr", "xgb"]
DL = ["attention", "bigru", "eegnet"]
MODEL_LABEL = {"nb": "NB", "knn": "KNN", "svm": "SVM", "rf": "RF", "lr": "LR",
               "xgb": "XGBoost", "attention": "Attention", "bigru": "BiGRU",
               "eegnet": "EEGNet"}
MODEL_COLOR = {"nb": OKABE["grey"], "knn": OKABE["yellow"], "svm": OKABE["blue"],
               "rf": OKABE["green"], "lr": OKABE["verm"], "xgb": OKABE["sky"],
               "attention": OKABE["purple"], "bigru": OKABE["orange"], "eegnet": OKABE["black"]}
CASE_SHORT = {1: "Case 1\nwithin-subj.\nwithin-sess.", 2: "Case 2\nwithin-subj.\ncross-sess.",
              3: "Case 3\ncross-subj.\nwithin-sess.", 4: "Case 4\ncross-subj.\ncross-sess.",
              5: "Case 5\ncross-subj.\ncombined"}
METRIC_LABEL = {"balanced_accuracy": "Balanced accuracy", "auc_roc": "AUC"}
CONFIG_ORDER = ["all", "eeg", "et", "ecg", "eeg_ecg", "et_nopupil", "all_nopupil", "pupil_only"]
CONFIG_LABEL = {"all": "EEG + ET + ECG", "eeg": "EEG only", "et": "ET only", "ecg": "ECG only",
                "eeg_ecg": "EEG + ECG", "et_nopupil": "ET without pupil",
                "all_nopupil": "All without pupil", "pupil_only": "Pupil only"}
_CI = re.compile(r"^\s*([-\d.]+)\s*\[\s*([-\d.]+)\s*,\s*([-\d.]+)\s*\]\s*$")


def parse_main(path):
    t = pd.read_csv(path, sep="\t")
    rows = []
    for r in t.itertuples(index=False):
        for met in METRIC_LABEL:
            m = _CI.match(str(getattr(r, met)))
            if not m:
                raise SystemExit(f"Cannot parse {met}={getattr(r, met)!r} (case {r.case}, {r.model})")
            rows.append({"case": int(r.case), "model": r.model, "metric": met,
                         "mean": float(m[1]), "ci_lo": float(m[2]), "ci_hi": float(m[3])})
    return pd.DataFrame(rows)


def fig_main(d, out):
    models = [m for m in ML + DL if m in set(d["model"])]
    cases = sorted(d["case"].unique())
    fig, axes = plt.subplots(2, 1, figsize=(W2, 120 * MM), sharex=True,
                             gridspec_kw={"hspace": 0.12})
    width = 0.84
    step = width / len(models)
    for ax, met, letter in zip(axes, METRIC_LABEL, "ab"):
        for j, mdl in enumerate(models):
            s = d[(d["metric"] == met) & (d["model"] == mdl)].set_index("case").reindex(cases)
            x = np.arange(len(cases)) - width / 2 + step * (j + 0.5)
            dl = mdl in DL
            ax.errorbar(x, s["mean"], yerr=[s["mean"] - s["ci_lo"], s["ci_hi"] - s["mean"]],
                        fmt="s" if dl else "o", ms=3.4, color=MODEL_COLOR[mdl],
                        mfc="white" if dl else MODEL_COLOR[mdl], mew=0.9, elinewidth=0.8,
                        capsize=0, label=MODEL_LABEL[mdl])
        ax.axhline(0.5, color="0.4", lw=0.6, ls="--", zorder=0)
        for k in range(1, len(cases)):
            ax.axvline(k - 0.5, color="0.88", lw=0.5, zorder=0)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_ylabel(METRIC_LABEL[met])
        panel(ax, letter, x=-0.07, y=0.98)
    axes[-1].set_xticks(range(len(cases)))
    axes[-1].set_xticklabels([CASE_SHORT[c] for c in cases])
    axes[-1].set_xlim(-0.5, len(cases) - 0.5)
    for ax in axes:
        ax.tick_params(axis="x", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(models), frameon=False,
               bbox_to_anchor=(0.5, 0.995), handletextpad=0.2, columnspacing=1.0)
    fig.text(0.99, 0.003, "Filled circles: classical ML; open squares: deep learning. "
             "Error bars: 95 % bootstrap CI over subjects (n = 22). Dashed line: chance.",
             ha="right", va="bottom", fontsize=5.8, color="0.35")
    save(fig, out, "fig_main_performance")


def fig_ablation(long, vs, out, models=("lr", "svm"), cases=(3, 4, 5)):
    long = long[long["model"].isin(models) & long["case"].isin(cases)
                & long["metric"].isin(METRIC_LABEL)].copy()
    sig = vs[vs["model"].isin(models) & vs["case"].isin(cases) & vs["metric"].isin(METRIC_LABEL)]
    sig = sig.set_index(["case", "model", "metric", "config"])
    long["p_holm"] = [sig["p_holm"].get((r.case, r.model, r.metric, r.config), np.nan)
                      for r in long.itertuples()]
    long["mean_diff_vs_all"] = [sig["mean_diff"].get((r.case, r.model, r.metric, r.config), np.nan)
                                for r in long.itertuples()]
    long["significant"] = long["p_holm"] < 0.05
    configs = [c for c in CONFIG_ORDER if c in set(long["config"])]
    col = {"lr": OKABE["verm"], "svm": OKABE["blue"]}
    off = {m: (i - (len(models) - 1) / 2) * 0.26 for i, m in enumerate(models)}

    fig, axes = plt.subplots(len(METRIC_LABEL), len(cases), figsize=(W2, 118 * MM),
                             sharey=True, sharex=True, gridspec_kw={"wspace": 0.08, "hspace": 0.3})
    for i, met in enumerate(METRIC_LABEL):
        for j, case in enumerate(cases):
            ax = axes[i, j]
            ax.axhspan(-0.5, 0.5, color="0.94", zorder=0, lw=0)
            for mdl in models:
                s = (long[(long["metric"] == met) & (long["case"] == case) & (long["model"] == mdl)]
                     .set_index("config").reindex(configs))
                y = np.arange(len(configs)) + off[mdl]
                ax.axvline(s.loc["all", "mean"], color=col[mdl], lw=0.6, ls=":", zorder=1)
                ax.hlines(y, s["ci_lo"], s["ci_hi"], color=col[mdl], lw=0.8, zorder=2)
                filled = s["significant"].fillna(False).to_numpy(bool)
                ax.scatter(s["mean"][~filled], y[~filled], s=13, facecolor="white",
                           edgecolor=col[mdl], lw=0.8, zorder=3)
                ax.scatter(s["mean"][filled], y[filled], s=13, color=col[mdl], lw=0, zorder=3)
                for yy, hi, f in zip(y, s["ci_hi"], filled):
                    if f:
                        ax.text(hi + 0.012, yy, "*", color=col[mdl], va="center",
                                ha="left", fontsize=7, fontweight="bold")
            ax.axvline(0.5, color="0.4", lw=0.6, ls="--", zorder=0)
            ax.set_xlim(0, 1)
            ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
            ax.set_xticklabels(["0", ".25", ".5", ".75", "1"])
            ax.set_ylim(len(configs) - 0.5, -0.5)
            ax.tick_params(axis="y", length=0)
            if i == 0:
                ax.set_title(CASE_SHORT[case].replace("\n", " · ", 1).replace("\n", ", "), fontsize=7)
            if j == 0:
                ax.set_yticks(range(len(configs)))
                ax.set_yticklabels([CONFIG_LABEL[c] for c in configs])
                panel(ax, "ab"[i], x=-0.62, y=1.0)
            ax.text(0.02, 0.02, METRIC_LABEL[met], transform=ax.transAxes, fontsize=6.2,
                    color="0.35", ha="left", va="bottom")
    handles = [Line2D([], [], marker="o", ls="", color=col[m], label=MODEL_LABEL[m]) for m in models]
    handles += [Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", label="n.s. vs all"),
                Line2D([], [], marker="o", ls="", color="0.3", label="p$_{Holm}$ < 0.05 vs all (*)")]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.55, 1.02))
    fig.text(0.99, -0.01, "Mean and 95 % bootstrap CI over subjects (n = 22). Dotted line: same model "
             "with all modalities. Paired Wilcoxon over subjects, Holm-corrected within case × model × metric.",
             ha="right", va="top", fontsize=5.6, color="0.35")
    save(fig, out, "fig_modality_ablation")
    return long


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--tables", type=Path, default=HERE / "results" / "classification")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "results_figures")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    setup_style()

    main_d = parse_main(a.tables / "main_table.tsv")
    main_d.to_csv(a.out / "fig_main_performance_data.tsv", sep="\t", index=False, float_format="%.3f")
    fig_main(main_d, a.out)

    long = pd.read_csv(a.tables / "ablation_long.tsv", sep="\t")
    vs = pd.read_csv(a.tables / "ablation_vs_all.tsv", sep="\t")
    abl = fig_ablation(long, vs, a.out)
    abl.to_csv(a.out / "fig_modality_ablation_data.tsv", sep="\t", index=False, float_format="%.4f")
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
