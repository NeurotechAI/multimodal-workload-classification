#!/usr/bin/env python3
"""late_fusion.py -- late (decision-level) fusion of the per-modality runs.

Each modality (EEG, eye tracking, ECG) is classified by its own run of
05_models/run_step05.py, on the same splits and with the same in-fold feature
selection (top-40 of that modality's pool; the ET and ECG pools are smaller,
so they keep every feature).  This script fuses them by averaging the three
block-level probabilities of the positive class (3-Back), block by block and
fold by fold.

Pre-specified (README.md): equal weights, mean of probabilities, threshold
0.5 (the rule used by Step 05).  No weight is learned, so nothing here can see
the test blocks.

Outputs, in the Step 05 format so that analysis_aggregate.py and the figures
work unchanged:
    <out>/results/caseN/{model}_fold_predictions.csv
    <out>/results/caseN/{model}_fold_metrics.csv

Usage (from 09_revision_q1/), on the modality ablation already run for paper-v2:
    python late_fusion.py --root ..\\07_calibration_norm\\ablation_center --pattern "{mod}" \\
        --cases 3 4 5 --models lr svm --out fusion_late
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, f1_score, roc_auc_score)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("late_fusion")

POS, NEG = 3, 1
KEYS = ["fold_id", "unit_id"]
MODELS = ["lr", "svm", "rf", "xgb", "knn", "nb", "bigru", "attention"]


def load(root, mod, case, model, pattern="step05_{mod}"):
    p = Path(root) / pattern.format(mod=mod) / "results" / f"case{case}" / f"{model}_fold_predictions.csv"
    if not p.exists():
        return None
    df = pd.read_csv(p, dtype={"sub": str, "ses": str, "block_idx": str})
    if not (df["unit_level"] == "block").all():
        raise ValueError(f"{p}: expected block-level predictions")
    return df


def fold_metrics(df):
    rows = []
    for fid, g in df.groupby("fold_id", sort=False):
        yt = (g["y_true"] == POS).astype(int).to_numpy()
        yp = (g["y_pred"] == POS).astype(int).to_numpy()
        auc = roc_auc_score(yt, g["y_prob_pos"]) if 0 < yt.sum() < len(yt) else np.nan
        rows.append({
            "fold_id": fid, "model": g["model"].iloc[0],
            "accuracy": accuracy_score(yt, yp),
            "balanced_accuracy": balanced_accuracy_score(yt, yp) if 0 < yt.sum() < len(yt) else np.nan,
            "f1_macro": f1_score(yt, yp, average="macro", zero_division=0),
            "cohen_kappa": cohen_kappa_score(yt, yp) if len(set(yt)) > 1 else np.nan,
            "auc_roc": auc, "n_test": len(g),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=".", help="folder holding one run per modality")
    ap.add_argument("--pattern", default="step05_{mod}",
                    help="sub-folder name per modality; '{mod}' for 07_calibration_norm/ablation_center")
    ap.add_argument("--modalities", nargs="+", default=["eeg", "et", "ecg"])
    ap.add_argument("--out", default="fusion_late")
    ap.add_argument("--cases", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    ap.add_argument("--models", nargs="+", default=MODELS)
    a = ap.parse_args()

    n_done, problems = 0, []
    for case in a.cases:
        for model in a.models:
            parts = {m: load(a.root, m, case, model, a.pattern) for m in a.modalities}
            missing = [m for m, d in parts.items() if d is None]
            if missing:
                problems.append(f"case{case}/{model}: missing {missing}")
                continue
            base = parts[a.modalities[0]]
            merged = base.drop(columns=["y_prob_pos", "y_pred"]).copy()
            probs = []
            for m in a.modalities:
                d = parts[m][KEYS + ["y_true", "y_prob_pos"]].rename(
                    columns={"y_true": f"y_true_{m}", "y_prob_pos": f"p_{m}"})
                merged = merged.merge(d, on=KEYS, how="inner")
                probs.append(f"p_{m}")
            # Same folds, same blocks, same labels in every modality, or stop.
            for m in a.modalities:
                n_m = len(parts[m])
                if n_m != len(base) or len(merged) != len(base):
                    raise ValueError(f"case{case}/{model}: modality {m} has {n_m} rows, "
                                     f"base {len(base)}, merged {len(merged)} -- splits differ")
                if not (merged[f"y_true_{m}"] == merged["y_true"]).all():
                    raise ValueError(f"case{case}/{model}: labels differ for {m}")
            merged["y_prob_pos"] = merged[probs].mean(axis=1)
            merged["y_pred"] = np.where(merged["y_prob_pos"] > 0.5, POS, NEG)
            out_dir = Path(a.out) / "results" / f"case{case}"
            out_dir.mkdir(parents=True, exist_ok=True)
            cols = list(base.columns) + probs
            merged[cols].to_csv(out_dir / f"{model}_fold_predictions.csv", index=False,
                                float_format="%.6f")
            fold_metrics(merged).to_csv(out_dir / f"{model}_fold_metrics.csv", index=False,
                                        float_format="%.4f")
            n_done += 1
            log.info("case%d %-9s fused %d blocks over %d folds", case, model,
                     len(merged), merged["fold_id"].nunique())
    for p in problems:
        log.warning(p)
    log.info("Fused %d case x model pairs -> %s", n_done, Path(a.out).resolve())
    return 0 if n_done else 1


if __name__ == "__main__":
    sys.exit(main())
