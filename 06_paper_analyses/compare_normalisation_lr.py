#!/usr/bin/env python3
"""
compare_normalisation_lr.py -- Add logistic regression to the original vs
calibration-normalised comparison.
==========================================================================
The original (unnormalised) Step 05 run in 05_models/results has no LR, so
step4_compare.py cannot compare it.  LR on the original matrix is run into its
own folder (never 05_models: the fold-selection cache key does not include
feature values):

    cd 05_models
    ..\\venv\\Scripts\\python.exe run_step05.py ^
        --features ..\\data\\features_4s_50\\all_multimodal_features.tsv ^
        --output ..\\07_calibration_norm\\step05_orig_lr --model lr --all --no-save-models

(07_calibration_norm/step05_orig_lr/splits holds a byte-identical copy of the
step05_center splits, same data hash, so both runs use the same folds.)

This script then runs the unchanged step4_compare.compare() with
OLD_RESULTS -> step05_orig_lr/results and its output folder redirected here,
so it compares LR on the same blocks.  It appends that row set to the
existing 07_calibration_norm/comparison_center.csv (other 8 models, read-only)
and adds a Holm correction over the models within each case.

Read-only on 05_models/results, 07_calibration_norm/step05_center and
07_calibration_norm/comparison_center.csv.

Writes under --out (default results/normalisation_comparison):
  comparison_center_lr.csv           LR only (written by step4_compare)
  comparison_center_with_lr.csv      9 models x 5 cases, + wilcoxon_p_holm_case

Usage (from 06_paper_analyses, with the project venv):
  ..\\venv\\Scripts\\python.exe compare_normalisation_lr.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CAL = ROOT / "07_calibration_norm"
sys.path.insert(0, str(CAL))
import step4_compare as s4  # noqa: E402


def holm(p):
    p = np.asarray(p, float)
    adj = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    q = p[ok]
    order = np.argsort(q)
    out, running = np.empty_like(q), 0.0
    for k, idx in enumerate(order):
        running = max(running, (len(q) - k) * q[idx])
        out[idx] = min(1.0, running)
    adj[ok] = out
    return adj


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--orig-lr", type=Path, default=CAL / "step05_orig_lr" / "results")
    ap.add_argument("--existing", type=Path, default=CAL / "comparison_center.csv")
    ap.add_argument("--out", type=Path, default=HERE / "results" / "normalisation_comparison")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if not any(a.orig_lr.glob("case*/lr_fold_predictions.csv")):
        raise SystemExit(f"No lr_fold_predictions.csv under {a.orig_lr}; run Step 05 LR first")

    # step4_compare reads these module-level names at call time; redirecting them
    # here changes nothing on disk outside --out.
    s4.OLD_RESULTS = a.orig_lr
    s4.STEP05_ROOT = a.out
    lr = s4.compare("center")
    lr = lr[lr["model"] == "lr"]
    (a.out / "comparison_center.csv").rename(a.out / "comparison_center_lr.csv")

    old = pd.read_csv(a.existing)
    if "lr" in set(old["model"]):
        old = old[old["model"] != "lr"]
    allm = pd.concat([old, lr], ignore_index=True)
    allm["wilcoxon_p_holm_case"] = np.nan
    for case, idx in allm.groupby("case").groups.items():
        allm.loc[idx, "wilcoxon_p_holm_case"] = holm(allm.loc[idx, "wilcoxon_p"])
    allm = allm.sort_values(["case", "model"]).reset_index(drop=True)
    allm.to_csv(a.out / "comparison_center_with_lr.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(allm[["case", "model", "n_blocks", "acc_old", "acc_new", "d_acc", "auc_old", "auc_new",
                "d_auc", "subjects_better", "subjects_worse", "wilcoxon_p",
                "wilcoxon_p_holm_case"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"Saved -> {a.out}")


if __name__ == "__main__":
    main()
