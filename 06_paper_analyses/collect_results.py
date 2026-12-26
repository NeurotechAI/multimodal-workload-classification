#!/usr/bin/env python3
"""
collect_results.py -- Paper tables for classification and modality ablation.
=============================================================================
Reads the subject-level outputs of analysis_aggregate.py (one metric per
subject on pooled held-out predictions, bootstrap CIs over subjects) for

  * the main run          05_models/results/                 -> config "all"
  * every ablation run    05_models/ablation/<config>/results/

and writes, under --out:

  main_table.tsv            case x model, mean [95% CI] of bAcc, F1, AUC, kappa
  ablation_long.tsv         one row per config x case x model x metric
  ablation_auc_pivot.tsv    rows = config, columns = case/model, AUC mean
  ablation_bacc_pivot.tsv   same for balanced accuracy
  ablation_vs_all.tsv       paired Wilcoxon (by subject) of each config
                            against "all" for the same case and model,
                            Holm-corrected within case x model x metric

Run analysis_aggregate.py on each results directory first (the runbook
does this).

Usage:
  python collect_results.py --main ../05_models/results \
      --ablation-root ../05_models/ablation --out results/classification
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ["balanced_accuracy", "f1_macro", "auc_roc", "cohen_kappa"]
CONFIG_ORDER = ["all", "eeg", "et", "ecg", "eeg_ecg", "et_nopupil",
                "all_nopupil", "pupil_only"]
CONFIG_LABEL = {
    "all": "EEG + ET + ECG", "eeg": "EEG only", "et": "ET only",
    "ecg": "ECG only", "eeg_ecg": "EEG + ECG (no ET)",
    "et_nopupil": "ET without pupil", "all_nopupil": "All without pupil",
    "pupil_only": "Pupil features only",
}


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj, running = np.empty_like(p), 0.0
    for k, idx in enumerate(order):
        running = max(running, (len(p) - k) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def load(results_dir, config):
    summ = results_dir / "subject_level_summary.csv"
    scores = results_dir / "subject_level_scores.csv"
    if not summ.exists():
        return None, None
    s = pd.read_csv(summ, dtype={"subject": str})
    s.insert(0, "config", config)
    sc = pd.read_csv(scores, dtype={"subject": str}) if scores.exists() else None
    if sc is not None:
        sc.insert(0, "config", config)
    return s, sc


def fmt(row, m):
    return f"{row[f'{m}_mean']:.3f} [{row[f'{m}_ci_lo']:.3f}, {row[f'{m}_ci_hi']:.3f}]"


def main():
    ap = argparse.ArgumentParser(description="Collect paper tables")
    ap.add_argument("--main", type=Path, default=Path("../05_models/results"))
    ap.add_argument("--ablation-root", type=Path, default=Path("../05_models/ablation"))
    ap.add_argument("--out", type=Path, default=Path("results/classification"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    summaries, scores = [], []
    s, sc = load(args.main, "all")
    if s is None:
        raise SystemExit(f"No subject_level_summary.csv in {args.main}; "
                         "run analysis_aggregate.py first.")
    summaries.append(s)
    if sc is not None:
        scores.append(sc)
    if args.ablation_root.exists():
        for d in sorted(p for p in args.ablation_root.iterdir() if p.is_dir()):
            s, sc = load(d / "results", d.name)
            if s is None:
                print(f"  skip {d.name}: no subject_level_summary.csv")
                continue
            summaries.append(s)
            if sc is not None:
                scores.append(sc)
    summ = pd.concat(summaries, ignore_index=True)

    # Main table (config "all")
    main_rows = []
    for _, r in summ[summ.config == "all"].sort_values(["case", "model"]).iterrows():
        main_rows.append({"case": r["case"], "model": r["model"], "n_subjects": r["n_subjects"],
                          **{m: fmt(r, m) for m in METRICS}})
    pd.DataFrame(main_rows).to_csv(args.out / "main_table.tsv", sep="\t", index=False)

    # Long + pivots
    long = []
    for _, r in summ.iterrows():
        for m in METRICS:
            long.append({"config": r["config"], "config_label": CONFIG_LABEL.get(r["config"], r["config"]),
                         "case": r["case"], "model": r["model"], "metric": m,
                         "mean": r[f"{m}_mean"], "ci_lo": r[f"{m}_ci_lo"], "ci_hi": r[f"{m}_ci_hi"]})
    long = pd.DataFrame(long)
    long.to_csv(args.out / "ablation_long.tsv", sep="\t", index=False)
    order = {c: i for i, c in enumerate(CONFIG_ORDER)}
    for m, name in [("auc_roc", "auc"), ("balanced_accuracy", "bacc")]:
        piv = (long[long.metric == m]
               .pivot_table(index="config", columns=["case", "model"], values="mean"))
        piv = piv.loc[sorted(piv.index, key=lambda c: order.get(c, 99))]
        piv.round(3).to_csv(args.out / f"ablation_{name}_pivot.tsv", sep="\t")

    # Paired tests against "all"
    if scores:
        sc = pd.concat(scores, ignore_index=True)
        rows = []
        for (case, model), g in sc.groupby(["case", "model"]):
            ref = g[g.config == "all"].set_index("subject")
            if ref.empty:
                continue
            for m in ["balanced_accuracy", "auc_roc"]:
                recs, ps = [], []
                for cfg, h in g[g.config != "all"].groupby("config"):
                    j = ref[[m]].join(h.set_index("subject")[[m]], rsuffix="_cfg", how="inner").dropna()
                    if len(j) < 5:
                        continue
                    diff = j[f"{m}_cfg"] - j[m]
                    p = stats.wilcoxon(diff, zero_method="wilcox").pvalue if (diff != 0).any() else 1.0
                    ps.append(p)
                    recs.append({"case": case, "model": model, "metric": m, "config": cfg,
                                 "n": len(j), "mean_all": j[m].mean(), "mean_cfg": j[f"{m}_cfg"].mean(),
                                 "mean_diff": diff.mean(), "p": p})
                for rec, pa in zip(recs, holm(ps) if ps else []):
                    rec["p_holm"] = pa
                    rows.append(rec)
        pd.DataFrame(rows).to_csv(args.out / "ablation_vs_all.tsv", sep="\t", index=False)

    print(f"Configs found: {sorted(summ.config.unique(), key=lambda c: order.get(c, 99))}")
    print(f"Tables written to {args.out}")


if __name__ == "__main__":
    main()
