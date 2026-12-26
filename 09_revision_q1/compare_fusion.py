#!/usr/bin/env python3
"""compare_fusion.py -- early (main run) vs late fusion, same blocks, per subject.

Per subject and per (case, model): AUC and balanced accuracy computed once on the
subject's pooled held-out blocks (as analysis_aggregate.py does), then a paired
Wilcoxon test over subjects.  Holm correction across the comparisons in the table.

Usage (from 09_revision_q1/):
  python compare_fusion.py --early ..\\07_calibration_norm\\step05_center\\results ^
                           --late fusion_late\\results --out results\\fusion_comparison.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

POS = 3


def per_subject(path):
    d = pd.read_csv(path, dtype={"sub": str, "ses": str, "block_idx": str})
    d["sub"] = d["sub"].str.replace("sub-", "").str.zfill(2)
    d = d.groupby(["sub", "ses", "block_idx"], as_index=False).agg(
        y=("y_true", "first"), p=("y_prob_pos", "mean"))
    out = {}
    for s, g in d.groupby("sub"):
        y = (g["y"] == POS).to_numpy()
        out[s] = (balanced_accuracy_score(y, g["p"] > 0.5), roc_auc_score(y, g["p"]))
    return pd.DataFrame(out, index=["balanced_accuracy", "auc_roc"]).T


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--early", required=True)
    ap.add_argument("--late", required=True)
    ap.add_argument("--cases", nargs="+", type=int, default=[3, 4, 5])
    ap.add_argument("--models", nargs="+", default=["lr", "svm"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for c in a.cases:
        for m in a.models:
            fe = Path(a.early) / f"case{c}" / f"{m}_fold_predictions.csv"
            fl = Path(a.late) / f"case{c}" / f"{m}_fold_predictions.csv"
            if not (fe.exists() and fl.exists()):
                continue
            e, l = per_subject(fe), per_subject(fl)
            subs = e.index.intersection(l.index)
            for met in ["auc_roc", "balanced_accuracy"]:
                x, y = e.loc[subs, met].to_numpy(), l.loc[subs, met].to_numpy()
                try:
                    p = wilcoxon(y, x).pvalue
                except ValueError:
                    p = 1.0
                rows.append({"case": c, "model": m, "metric": met, "n_subjects": len(subs),
                             "early": x.mean(), "late": y.mean(), "diff_late_minus_early": (y - x).mean(),
                             "subjects_better_late": int((y > x).sum()),
                             "subjects_worse_late": int((y < x).sum()), "wilcoxon_p": p})
    r = pd.DataFrame(rows)
    r["p_holm"] = holm(r["wilcoxon_p"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    r.to_csv(a.out, index=False, float_format="%.4f")
    print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
