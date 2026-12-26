#!/usr/bin/env python3
"""
analysis_learning_curve.py — Performance vs number of training subjects.
========================================================================
Answers "would more participants help?" by rerunning the LOSO protocol
with progressively larger random subsets of *training subjects*, keeping
the held-out subject and everything else untouched.

Design choices that matter for interpretation
---------------------------------------------
* The test set never changes: each point still evaluates on the complete
  held-out subject.  Only the training pool shrinks, so the curve
  isolates training-set size.
* The configuration is frozen per fold to the one the real run selected
  (see ``analysis_refit``).  Re-tuning at every size would blend "more
  data" with "better hyperparameter selection" and make the curve
  uninterpretable.
* Several random subject subsets are drawn per size, because *which*
  subjects land in the training pool matters as much as how many.
* This differs from ``plots.plot_learning_curves``, which varies the
  number of *windows* under a shuffled stratified CV — that split places
  blocks from the same subject on both sides, so it cannot say anything
  about cross-subject generalisation.

A caveat to carry into the paper: with at most ~21 training subjects, a
flattening curve is evidence that the curve has flattened *in the
observed range*.  It does not license extrapolation to a claim that the
task saturates at this sample size.

Outputs
    results/learning_curve/case{N}_{model}_raw.csv       one row per point
    results/learning_curve/case{N}_{model}_summary.csv   aggregated + CI
    figures/analysis/learning_curve_case{N}_{model}.png|svg

Usage
    python analysis_learning_curve.py --features ../data/features_3s_20/all_multimodal_features.tsv \
                                      --case 3 --model attention --n_reps 5
Resumable: already-computed (fold, size, rep) points are skipped.
"""

import argparse
import logging
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from analysis_common import (
    CASE_SHORT, CHANCE_AUC, MODEL_COLORS, MODEL_DISPLAY, FIG_W_DOUBLE,
    bootstrap_ci, metric_bundle, pick_best_model, save_fig, setup_style,
)
from analysis_refit import (
    REFITTABLE, load_case_split, load_fold_configs, load_pipeline_data,
    refit_fold, seed_everything, subject_index, subset_train_indices,
    training_subjects,
)
from config_models import RANDOM_SEED, SPLITS_DIR

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

DEFAULT_SIZES = [2, 4, 8, 12, 16, 20]
PLOT_METRICS = [("auc_roc", "AUC-ROC"), ("accuracy", "Accuracy")]


def build_jobs(split_def, subject_ids, sizes, n_reps):
    """Every (fold, size, rep) point the curve needs."""
    jobs = []
    for fold in split_def["folds"]:
        available = training_subjects(subject_ids, fold["train_idx"])
        n_avail = len(available)
        wanted = sorted({s for s in sizes if 2 <= s <= n_avail} | {n_avail})
        for size in wanted:
            # At the maximum size every draw is the same subject set.
            reps = 1 if size == n_avail else n_reps
            for rep in range(reps):
                jobs.append({
                    "fold_id": fold["fold_id"], "n_subjects": size,
                    "rep": rep, "n_available": n_avail,
                })
    return jobs


def main():
    ap = argparse.ArgumentParser(
        description="Learning curve over the number of training subjects")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--splits_dir", default=str(SPLITS_DIR))
    ap.add_argument("--fig_dir", default="figures/analysis")
    ap.add_argument("--case", type=int, default=3, choices=[3, 4, 5],
                    help="Only the cross-subject cases have a subject axis")
    ap.add_argument("--model", choices=REFITTABLE, default=None)
    ap.add_argument("--sizes", nargs="*", type=int, default=DEFAULT_SIZES)
    ap.add_argument("--n_reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--plot_only", action="store_true")
    args = ap.parse_args()

    setup_style()
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "learning_curve"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = args.model
    if model is None:
        scores_path = results_dir / "subject_level_scores.csv"
        if scores_path.exists():
            model = pick_best_model(pd.read_csv(scores_path), case=5,
                                    metric="auc_roc")
        if model not in REFITTABLE:
            model = "attention"
        log.info("Model: %s", model)

    raw_path = out_dir / f"case{args.case}_{model}_raw.csv"

    if not args.plot_only:
        df, feature_cols, data_hash = load_pipeline_data(args.features)
        split_def = load_case_split(args.case, args.splits_dir, data_hash)
        configs = load_fold_configs(results_dir, args.case, model)
        subject_ids = subject_index(df)

        jobs = build_jobs(split_def, subject_ids, args.sizes, args.n_reps)
        folds_by_id = {f["fold_id"]: f for f in split_def["folds"]}

        done = set()
        if raw_path.exists():
            prev = pd.read_csv(raw_path)
            done = set(zip(prev["fold_id"], prev["n_subjects"], prev["rep"]))
            log.info("Resuming: %d points already computed", len(done))

        todo = [j for j in jobs
                if (j["fold_id"], j["n_subjects"], j["rep"]) not in done]
        log.info("%d points to compute (%d total in the design)",
                 len(todo), len(jobs))

        t_start = time.time()
        for n_done, job in enumerate(todo, start=1):
            fold = folds_by_id[job["fold_id"]]
            available = training_subjects(subject_ids, fold["train_idx"])

            # crc32 rather than hash(): Python's string hash is salted per
            # process, which would make the sampled subject subsets differ
            # between runs and break resumability.
            key = (f"{args.seed}|{job['fold_id']}|{job['n_subjects']}"
                   f"|{job['rep']}")
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            chosen = sorted(rng.choice(available, size=job["n_subjects"],
                                       replace=False).tolist())
            train_idx = subset_train_indices(subject_ids, fold["train_idx"],
                                             chosen)

            seed_everything(args.seed)
            t0 = time.time()
            preds = refit_fold(model, df, feature_cols, train_idx,
                               fold["test_idx"], configs[job["fold_id"]])
            if preds is None or preds.empty:
                log.warning("%s @ %d subjects: degenerate fold, skipped",
                            job["fold_id"], job["n_subjects"])
                continue

            bundle = metric_bundle(preds["y_true"], preds["y_pred"],
                                   preds["y_prob_pos"])
            row = {
                "case": args.case, "model": model, **job,
                "train_blocks": len(train_idx),
                "subjects_used": "|".join(chosen),
                "seconds": round(time.time() - t0, 1),
                **bundle,
            }
            pd.DataFrame([row]).to_csv(
                raw_path, mode="a", header=not raw_path.exists(),
                index=False, float_format="%.6f")

            if n_done % 10 == 0 or n_done == len(todo):
                mean_dt = (time.time() - t_start) / n_done
                log.info("[%d/%d] %s @ %d subj: AUC=%.3f acc=%.3f "
                         "(ETA %.0f min)", n_done, len(todo), job["fold_id"],
                         job["n_subjects"],
                         bundle["auc_roc"], bundle["accuracy"],
                         (len(todo) - n_done) * mean_dt / 60)

    if not raw_path.exists():
        log.error("No results at %s", raw_path)
        return 1

    # ── Aggregate: average reps within a fold, then bootstrap folds ──
    raw = pd.read_csv(raw_path)
    per_fold = (raw.groupby(["n_subjects", "fold_id"], as_index=False)
                   .agg({m: "mean" for m, _ in PLOT_METRICS}))

    rows = []
    for size, grp in per_fold.groupby("n_subjects"):
        row = {"case": args.case, "model": model, "n_subjects": int(size),
               "n_folds": int(grp["fold_id"].nunique())}
        for metric, _ in PLOT_METRICS:
            ci = bootstrap_ci(grp[metric].values, n_boot=10000,
                              seed=args.seed)
            row[f"{metric}_mean"] = ci["mean"]
            row[f"{metric}_sd"] = ci["sd"]
            row[f"{metric}_ci_lo"] = ci["ci_lo"]
            row[f"{metric}_ci_hi"] = ci["ci_hi"]
        rows.append(row)
    summary = pd.DataFrame(rows).sort_values("n_subjects")
    summary_path = out_dir / f"case{args.case}_{model}_summary.csv"
    summary.to_csv(summary_path, index=False, float_format="%.6f")

    # ── Figure ───────────────────────────────────────────────────────
    color = MODEL_COLORS.get(model, "#332288")
    fig, axes = plt.subplots(1, len(PLOT_METRICS),
                             figsize=(FIG_W_DOUBLE, 2.7), squeeze=False)
    for ax, (metric, label) in zip(axes[0], PLOT_METRICS):
        x = summary["n_subjects"].values
        ax.fill_between(x, summary[f"{metric}_ci_lo"],
                        summary[f"{metric}_ci_hi"], color=color, alpha=0.18,
                        linewidth=0, label="95 % CI (bootstrap over subjects)")
        ax.plot(x, summary[f"{metric}_mean"], "o-", color=color,
                markersize=3.5, linewidth=1.3, label="Mean")
        ax.axhline(CHANCE_AUC, color="#999999", linestyle=":", linewidth=0.7)
        ax.set_xlabel("Training subjects")
        ax.set_ylabel(label)
        ax.set_xticks(x)
        ax.legend(frameon=False, fontsize=6, loc="lower right")
    fig.suptitle(f"{CASE_SHORT.get(args.case, f'Case {args.case}')} — "
                 f"{MODEL_DISPLAY.get(model, model)}: learning curve over "
                 f"training subjects", fontsize=9, y=1.03)
    fig.tight_layout()
    save_fig(fig, args.fig_dir, f"learning_curve_case{args.case}_{model}")

    print("\n" + "=" * 78)
    print(f"LEARNING CURVE — case {args.case}, "
          f"{MODEL_DISPLAY.get(model, model)}")
    print("=" * 78)
    print(f"  {'subjects':>9}  {'AUC (95 % CI)':>26}  {'accuracy':>10}")
    for _, row in summary.iterrows():
        print(f"  {int(row['n_subjects']):>9}  "
              f"{row['auc_roc_mean']:.3f} "
              f"[{row['auc_roc_ci_lo']:.3f}, {row['auc_roc_ci_hi']:.3f}]"
              f"{'':>4}  {row['accuracy_mean']:.3f}")

    if len(summary) >= 3:
        tail = summary.tail(3)
        slope = np.polyfit(tail["n_subjects"], tail["auc_roc_mean"], 1)[0]
        print(f"\n  Slope over the last three points: {slope:+.4f} AUC per "
              f"added subject.")
        print("  Read this as behaviour within the observed range only — "
              "with at most\n  ~21 training subjects it cannot establish "
              "saturation.")
    return 0


def _hard_exit(code):
    """Flush and exit without interpreter teardown.  On Windows torch/OpenMP
    crash natively at shutdown (exit 0xC0000409) after the work is done and
    saved, which made orchestrators treat finished runs as failed."""
    import os, sys as _sys
    logging.shutdown()
    _sys.stdout.flush(); _sys.stderr.flush()
    os._exit(int(code or 0))


if __name__ == "__main__":
    _hard_exit(main())
