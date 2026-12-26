#!/usr/bin/env python3
"""
analysis_aggregate.py — Subject-level aggregation with bootstrap CIs.
=====================================================================
Re-aggregates the existing per-fold predictions by **subject** instead of
by fold, and attaches 95 % bootstrap confidence intervals resampled over
subjects.

Why this is not just a different average
----------------------------------------
The per-fold summary in ``global_summary.csv`` averages a metric that was
computed separately inside each fold.  In Case 1 a fold holds only 3-4
test blocks, so its accuracy can only take a handful of values and its
AUC only {0, 0.5, 1} — the reported SD of ~0.33 is a property of that
granularity, not of between-subject variability.  Averaging those fold
metrics per subject would shrink the SD without fixing the estimand.

Instead, every prediction a subject ever received as held-out data is
concatenated first (the folds of a subject partition that subject's
blocks, so each block appears exactly once) and the metric is computed
**once** on the pooled set.  That gives one honest score per subject, and
the bootstrap over subjects then answers the question the paper asks:
how would this generalise to new people?

Outputs (written next to ``global_summary.csv``)
    subject_level_scores.csv    one row per case x model x subject
    subject_level_summary.csv   parallel table to global_summary.csv,
                                with mean, CI lower and CI upper
    fold_vs_subject_sd.csv      the two aggregations side by side

Usage
    python analysis_aggregate.py --results_dir results
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_common import (
    ALL_CASES, ALL_MODELS, METRICS, MODEL_DISPLAY,
    bootstrap_table, load_all_predictions, missing_predictions,
    subject_scores, pooled_scores,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)


def fold_level_reference(results_dir, cases, models):
    """Mean/SD of the per-fold metrics, for side-by-side comparison."""
    rows = []
    for case in cases:
        for model in models:
            path = Path(results_dir) / f"case{case}" / f"{model}_fold_metrics.csv"
            if not path.exists():
                continue
            df = pd.read_csv(path)
            row = {"case": case, "model": model, "n_folds": len(df)}
            for metric in METRICS:
                if metric in df.columns:
                    vals = df[metric].dropna()
                    row[f"{metric}_fold_mean"] = float(vals.mean())
                    row[f"{metric}_fold_sd"] = float(vals.std())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(
        description="Subject-level aggregation with bootstrap CIs")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--cases", nargs="*", type=int, default=ALL_CASES)
    ap.add_argument("--models", nargs="*", default=ALL_MODELS)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)

    absent = missing_predictions(results_dir, args.cases, args.models)
    if absent:
        log.warning("No prediction file for %d (case, model) pairs — these "
                    "are skipped: %s", len(absent),
                    ", ".join(f"case{c}/{m}" for c, m in absent))

    preds = load_all_predictions(results_dir, args.cases, args.models,
                                 block_level=True)
    if preds is None:
        log.error("No prediction files found under %s. Re-run the pipeline "
                  "so that {model}_fold_predictions.csv is written.",
                  results_dir)
        return 1

    log.info("Loaded %d block-level predictions across %d case x model "
             "combinations", len(preds),
             preds.groupby(["case", "model"]).ngroups)

    # ── Per-subject pooled scores ────────────────────────────────────
    scores = subject_scores(preds)
    scores = scores.sort_values(["case", "model", "subject"])
    scores_path = results_dir / "subject_level_scores.csv"
    scores.to_csv(scores_path, index=False, float_format="%.6f")
    log.info("Per-subject scores -> %s (%d rows)", scores_path, len(scores))

    if (scores["n_duplicated_blocks"] > 0).any():
        log.warning("Some subjects had blocks tested in more than one fold; "
                    "their probabilities were averaged before scoring.")

    # ── Bootstrap CIs over subjects ──────────────────────────────────
    summary = bootstrap_table(scores, METRICS, n_boot=args.n_boot,
                              seed=args.seed)
    summary_path = results_dir / "subject_level_summary.csv"
    summary.to_csv(summary_path, index=False, float_format="%.6f")
    log.info("Bootstrap summary -> %s (%d resamples)", summary_path,
             args.n_boot)

    # ── Pooled (micro) scores, for the ROC analysis to cross-check ───
    pooled = pooled_scores(preds)
    pooled.to_csv(results_dir / "pooled_block_level_scores.csv", index=False,
                  float_format="%.6f")

    # ── Fold-level vs subject-level dispersion ───────────────────────
    fold_ref = fold_level_reference(results_dir, args.cases, args.models)
    if not fold_ref.empty:
        comp = fold_ref.merge(
            summary[["case", "model", "n_subjects"]
                    + [f"{m}_{s}" for m in METRICS for s in ("mean", "sd")]],
            on=["case", "model"], how="outer",
        )
        comp_path = results_dir / "fold_vs_subject_sd.csv"
        comp.to_csv(comp_path, index=False, float_format="%.6f")
        log.info("Fold vs subject comparison -> %s", comp_path)

    # ── Console report ───────────────────────────────────────────────
    print("\n" + "=" * 78)
    print("SUBJECT-LEVEL METRICS (mean [95 % bootstrap CI over subjects])")
    print("=" * 78)
    for case in sorted(summary["case"].unique()):
        print(f"\nCase {case}")
        sub = summary[summary["case"] == case]
        print(f"  {'model':<16}{'n':>4}  {'accuracy':>22} {'AUC-ROC':>22}")
        for _, row in sub.iterrows():
            acc = (f"{row['accuracy_mean']:.3f} "
                   f"[{row['accuracy_ci_lo']:.3f}, {row['accuracy_ci_hi']:.3f}]")
            auc = (f"{row['auc_roc_mean']:.3f} "
                   f"[{row['auc_roc_ci_lo']:.3f}, {row['auc_roc_ci_hi']:.3f}]"
                   if not np.isnan(row["auc_roc_mean"]) else "—")
            print(f"  {MODEL_DISPLAY.get(row['model'], row['model']):<16}"
                  f"{int(row['n_subjects']):>4}  {acc:>22} {auc:>22}")

    if not fold_ref.empty:
        print("\n" + "=" * 78)
        print("DISPERSION: per-fold SD vs per-subject SD (accuracy)")
        print("=" * 78)
        for _, row in comp.sort_values(["case", "model"]).iterrows():
            fold_sd = row.get("accuracy_fold_sd", np.nan)
            subj_sd = row.get("accuracy_sd", np.nan)
            if np.isnan(fold_sd) or np.isnan(subj_sd):
                continue
            print(f"  case {int(row['case'])} {row['model']:<10} "
                  f"fold SD={fold_sd:.3f} (n={int(row['n_folds'])} folds)   "
                  f"subject SD={subj_sd:.3f} "
                  f"(n={int(row['n_subjects'])} subjects)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
