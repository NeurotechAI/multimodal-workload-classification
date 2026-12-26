"""
compare_inner_k.py — Fixed k=40 vs k chosen in the inner CV (read-only on all inputs).
=====================================================================================
Compares block-level predictions on the same blocks:

    orig      05_models/results                         (original features, k=40)
    k40       07_calibration_norm/step05_center/results (calibration-normalised, k=40)
    innerk    08_inner_k/step05_center_innerk/results   (calibration-normalised, k from inner CV)

The Wilcoxon test is innerk vs k40 on per-subject accuracy (subject = unit of
independence).  LR has no k=40 baseline (it is a new model); it is shown
against the best k=40 model of the same case for reference.

Output: 08_inner_k/comparison_innerk.csv (+ printed table)

Usage (from the repository root):
  venv\\Scripts\\python.exe 08_inner_k\\compare_inner_k.py
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load(root, case, model):
    p = Path(root) / case / f"{model}_fold_predictions.csv"
    if not p.exists():
        return None
    d = pd.read_csv(p, dtype={"sub": str})
    d["ok"] = d["y_true"] == d["y_pred"]
    return d


def _auc(d):
    d = d.dropna(subset=["y_prob_pos"])
    if d["y_true"].nunique() < 2:
        return np.nan
    return roc_auc_score(d["y_true"] == d["pos_label"].iloc[0], d["y_prob_pos"])


def _k(root, case, model):
    p = Path(root) / case / f"{model}_best_params.json"
    if not p.exists():
        return ""
    params = json.load(open(p))
    c = Counter(int(x["select__k"]) for x in params if "select__k" in x)
    return " ".join(f"{k}:{n}" for k, n in sorted(c.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--orig", default=ROOT / "05_models" / "results")
    ap.add_argument("--k40", default=ROOT / "07_calibration_norm" / "step05_center" / "results")
    ap.add_argument("--innerk", default=HERE / "step05_center_innerk" / "results")
    ap.add_argument("--out", default=HERE / "comparison_innerk.csv")
    args = ap.parse_args()

    rows = []
    for case_dir in sorted(Path(args.innerk).glob("case*")):
        case = case_dir.name
        for f in sorted(case_dir.glob("*_fold_predictions.csv")):
            model = f.name.replace("_fold_predictions.csv", "")
            new = _load(args.innerk, case, model)
            k40 = _load(args.k40, case, model)
            orig = _load(args.orig, case, model)
            r = {"case": case, "model": model,
                 "acc_innerk": new["ok"].mean(), "auc_innerk": _auc(new),
                 "k_chosen (k:folds)": _k(args.innerk, case, model)}
            if orig is not None:
                o = orig[orig["unit_id"].isin(new["unit_id"])]
                r.update(acc_orig=o["ok"].mean(), auc_orig=_auc(o))
            if k40 is not None:
                b = k40[k40["unit_id"].isin(new["unit_id"])]
                r.update(acc_k40=b["ok"].mean(), auc_k40=_auc(b))
                ps_b = b.groupby("sub")["ok"].mean()
                ps_n = new.groupby("sub")["ok"].mean().reindex(ps_b.index)
                diff = (ps_n - ps_b).dropna()
                r["subjects_better"] = int((diff > 0).sum())
                r["subjects_worse"] = int((diff < 0).sum())
                try:
                    r["wilcoxon_p_vs_k40"] = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
                except ValueError:
                    r["wilcoxon_p_vs_k40"] = np.nan
            rows.append(r)

    res = pd.DataFrame(rows)
    if res.empty:
        print(f"No predictions under {args.innerk}")
        return
    cols = ["case", "model", "acc_orig", "acc_k40", "acc_innerk", "auc_orig", "auc_k40",
            "auc_innerk", "subjects_better", "subjects_worse", "wilcoxon_p_vs_k40",
            "k_chosen (k:folds)"]
    res = res.reindex(columns=cols)
    res.to_csv(args.out, index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print("\nBlock-level, same blocks.  orig = original features k=40 | k40 = calibration-"
          "normalised k=40 | innerk = calibration-normalised, k from inner CV\n")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.3f}", na_rep="-"))
    print(f"\nSaved -> {args.out}")


if __name__ == "__main__":
    main()
