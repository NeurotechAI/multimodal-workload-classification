"""
step4_compare.py — Original vs calibration-normalised classification results.
==============================================================================
Reads block-level predictions (read-only) from
    05_models/results/case<N>/<model>_fold_predictions.csv          (original)
    07_calibration_norm/step05_<mode>/results/case<N>/...            (normalised)
and compares them on the SAME blocks (intersection of unit_id).

Per case x model:
    accuracy and AUC pooled over blocks, old vs new
    mean per-subject accuracy, old vs new
    Wilcoxon signed-rank test on per-subject accuracy (subject = unit of
    independence; blocks of one subject are not independent)

Output: 07_calibration_norm/comparison_<mode>.csv  (+ printed table)

Usage:
  python step4_compare.py                  # primary mode
  python step4_compare.py --mode zscore
"""

import argparse
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from config_calnorm import OLD_RESULTS, PRIMARY_MODE, MODES, STEP05_ROOT, step05_dir


def _auc(d):
    d = d.dropna(subset=["y_prob_pos"])
    if d["y_true"].nunique() < 2:
        return np.nan
    return roc_auc_score(d["y_true"] == d["pos_label"].iloc[0], d["y_prob_pos"])


def compare(mode):
    new_root = step05_dir(mode) / "results"
    rows = []
    for case_dir in sorted(new_root.glob("case*")):
        case = case_dir.name
        for f_new in sorted(case_dir.glob("*_fold_predictions.csv")):
            model = f_new.name.replace("_fold_predictions.csv", "")
            f_old = OLD_RESULTS / case / f_new.name
            if not f_old.exists():
                continue
            old = pd.read_csv(f_old, dtype={"sub": str})
            new = pd.read_csv(f_new, dtype={"sub": str})
            common = sorted(set(old["unit_id"]) & set(new["unit_id"]))
            old = old[old["unit_id"].isin(common)].copy()
            new = new[new["unit_id"].isin(common)].copy()
            for d in (old, new):
                d["ok"] = d["y_true"] == d["y_pred"]
            ps_old = old.groupby("sub")["ok"].mean()
            ps_new = new.groupby("sub")["ok"].mean().reindex(ps_old.index)
            diff = (ps_new - ps_old).dropna()
            try:
                p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            except ValueError:
                p = np.nan
            rows.append({
                "case": case, "model": model, "n_blocks": len(common),
                "n_subjects": len(ps_old),
                "acc_old": old["ok"].mean(), "acc_new": new["ok"].mean(),
                "auc_old": _auc(old), "auc_new": _auc(new),
                "subj_acc_old": ps_old.mean(), "subj_acc_new": ps_new.mean(),
                "subjects_better": int((diff > 0).sum()),
                "subjects_worse": int((diff < 0).sum()),
                "wilcoxon_p": p,
            })
    res = pd.DataFrame(rows)
    if res.empty:
        print(f"No comparable predictions found under {new_root}")
        return res
    res["d_acc"] = res["acc_new"] - res["acc_old"]
    res["d_auc"] = res["auc_new"] - res["auc_old"]
    out = STEP05_ROOT / f"comparison_{mode}.csv"
    res.to_csv(out, index=False, float_format="%.4f")

    pd.set_option("display.width", 200)
    show = res[["case", "model", "n_blocks", "acc_old", "acc_new", "d_acc",
                "auc_old", "auc_new", "d_auc", "subjects_better", "subjects_worse",
                "wilcoxon_p"]]
    print(f"\nOriginal vs calibration-normalised ({mode}) — block-level, same blocks\n")
    print(show.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print(f"\nSaved -> {out}")
    print("Note: one comparison per case x model; correct for multiplicity before "
          "claiming any single p-value, and confirm with the permutation test.")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--mode", choices=MODES, default=PRIMARY_MODE)
    args = ap.parse_args()
    compare(args.mode)


if __name__ == "__main__":
    main()
