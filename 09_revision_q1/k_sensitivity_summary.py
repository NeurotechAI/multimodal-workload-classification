#!/usr/bin/env python3
"""k_sensitivity_summary.py -- table and figure for the top-k sensitivity curve.

Reads <root>/<mod>_k<k>/results/case<c>/lr_fold_predictions.csv, computes
per-subject AUC and balanced accuracy on pooled held-out blocks (same as
compare_fusion.py), and reports the mean with a subject-bootstrap 95% CI.

Usage (from 09_revision_q1/):
  python k_sensitivity_summary.py --root results\\k_sensitivity --out results\\k_sensitivity
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_fusion import per_subject

OKABE = {"all": "#000000", "eeg": "#0072B2", "et": "#D55E00", "ecg": "#009E73"}
LABEL = {"all": "Multimodal", "eeg": "EEG", "et": "Eye tracking", "ecg": "ECG"}


def boot_ci(x, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    m = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return np.percentile(m, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cases", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--model", default="lr")
    a = ap.parse_args()
    rows = []
    for d in sorted(Path(a.root).iterdir()):
        m = re.fullmatch(r"(all|eeg|et|ecg)_k(\d+)", d.name)
        if not m:
            continue
        for c in a.cases:
            f = d / "results" / f"case{c}" / f"{a.model}_fold_predictions.csv"
            if not f.exists():
                continue
            ps = per_subject(f)
            for met in ["auc_roc", "balanced_accuracy"]:
                x = ps[met].to_numpy()
                lo, hi = boot_ci(x)
                rows.append({"modality": m.group(1), "k": int(m.group(2)), "case": c, "metric": met,
                             "n_subjects": len(x), "mean": x.mean(), "ci_low": lo, "ci_high": hi})
    r = pd.DataFrame(rows).sort_values(["metric", "case", "modality", "k"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "k_sensitivity.csv", index=False, float_format="%.4f")
    print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    plt.rcParams.update({"font.family": "serif", "font.serif": ["Palatino Linotype", "Palatino", "DejaVu Serif"],
                         "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    for met, ylab in [("auc_roc", "AUC"), ("balanced_accuracy", "Balanced accuracy")]:
        fig, axs = plt.subplots(1, len(a.cases), figsize=(190 / 25.4, 2.4), sharey=True)
        for ax, c in zip(np.atleast_1d(axs), a.cases):
            for mod in ["all", "eeg", "et", "ecg"]:
                g = r[(r.metric == met) & (r.case == c) & (r.modality == mod)].sort_values("k")
                if g.empty:
                    continue
                ax.plot(g.k, g["mean"], "o-", ms=3, lw=1, color=OKABE[mod], label=LABEL[mod])
                ax.fill_between(g.k, g.ci_low, g.ci_high, color=OKABE[mod], alpha=0.12, lw=0)
            ax.axvline(40, color="0.6", lw=0.6, ls="--")
            ax.axhline(0.5, color="0.8", lw=0.6)
            ax.set_xscale("log", base=2); ax.set_ylim(0, 1)
            ax.set_title(f"Case {c}"); ax.set_xlabel("Top-k features")
        np.atleast_1d(axs)[0].set_ylabel(ylab)
        np.atleast_1d(axs)[-1].legend(frameon=False, fontsize=7, loc="lower right")
        fig.tight_layout()
        fig.savefig(out / f"k_sensitivity_{met}.png", dpi=300)
        fig.savefig(out / f"k_sensitivity_{met}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
