#!/usr/bin/env python3
"""
analysis_permutation.py — Label-permutation null for the LOSO pipeline.
=======================================================================
Re-runs the complete cross-validation with randomly permuted labels to
obtain the null distribution of the reported metrics, and an empirical
p-value (Ojala & Garriga, 2010).  With ~22 subjects and a small number of
blocks per subject this is the strongest available evidence that the
reported AUC is not an artefact of the evaluation protocol.

How labels are permuted
-----------------------
Block labels are shuffled **within each subject x session** (see
``analysis_refit.permute_labels_within_subject``).  Every subject keeps
its own class balance and block count, so the null answers "is there
label information in the features?" rather than the much easier question
"can the model exploit differences in class balance between subjects?".

What is held fixed
------------------
Each fold is refit with the configuration the real run selected for it;
the inner configuration search is not repeated.  See ``analysis_refit``
for why.  Because of that, two observed values are reported:

  ``observed_refit``   the same fixed-configuration procedure on the real
                       labels — this is the value the p-value is computed
                       against, since it is the matched comparison;
  ``observed_run``     the value from the actual pipeline run, read from
                       the saved predictions, for reference.

Resolution
----------
With ``n_perm`` permutations the smallest reachable p-value is
1/(n_perm+1): 200 permutations bottom out at p ≈ 0.005.

Outputs
    results/permutation/case{N}_{model}_null.csv
    results/permutation/case{N}_{model}_per_subject_null.csv
    results/permutation/case{N}_{model}_pvalues.csv
    figures/analysis/permutation_case{N}_{model}.png|svg

Usage
    python analysis_permutation.py --features ../data/features_3s_20/all_multimodal_features.tsv \
                                   --case 3 --model attention --n_perm 200
The script is resumable: re-running it continues from the permutations
already present in the null CSV.
"""

import argparse
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib.pyplot as plt

from joblib import Parallel, delayed, parallel_backend

from analysis_common import (
    CASE_SHORT, MODEL_DISPLAY, FIG_W_DOUBLE,
    load_predictions, metric_bundle, pick_best_model, save_fig, setup_style,
)
from analysis_refit import (
    LabelPermuter, REFITTABLE, attach_subject, load_case_split,
    load_fold_configs, load_pipeline_data, permute_labels_within_subject,
    refit_fold, seed_everything,
)
from config_models import RANDOM_SEED, SPLITS_DIR

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

STATISTICS = ["auc_pooled", "auc_subject_mean", "accuracy_subject_mean",
              "balanced_accuracy_subject_mean", "f1_macro_subject_mean"]


def run_all_folds(model_name, df, feature_cols, split_def, configs):
    """Refit every fold of a case and concatenate the block predictions."""
    frames = []
    for fold in split_def["folds"]:
        fold_id = fold["fold_id"]
        config = configs.get(fold_id)
        if config is None:
            log.warning("No stored config for fold %s — skipped", fold_id)
            continue
        preds = refit_fold(model_name, df, feature_cols,
                           fold["train_idx"], fold["test_idx"], config)
        if preds is None or preds.empty:
            continue
        preds["fold_id"] = fold_id
        frames.append(preds)
    if not frames:
        return None
    return attach_subject(pd.concat(frames, ignore_index=True))


def _one_permutation(perm_id, seed, model, df, feature_cols, split_def,
                     configs, permuter):
    """One full CV pass under permutation *perm_id*.

    Safe to run out of order or in parallel: the draw depends only on
    (seed, perm_id), never on how many passes ran before it, so a parallel
    run reproduces a sequential one exactly.  Returns None when the pass
    yields no predictions.
    """
    t0 = time.time()
    seed_everything(seed)
    if perm_id == 0:
        df_perm = df                       # the unpermuted reference pass
    else:
        rng = np.random.default_rng(seed + perm_id)
        df_perm = permute_labels_within_subject(df, rng, permuter)

    preds = run_all_folds(model, df_perm, feature_cols, split_def, configs)
    if preds is None:
        return None
    stats, per_subject = summarise(preds)
    return perm_id, stats, per_subject, time.time() - t0


def summarise(preds):
    """Collapse one full CV pass into the scalar statistics of interest."""
    pooled = metric_bundle(preds["y_true"], preds["y_pred"],
                           preds["y_prob_pos"])

    per_subject = []
    for subject, grp in preds.groupby("subject"):
        bundle = metric_bundle(grp["y_true"], grp["y_pred"], grp["y_prob_pos"])
        per_subject.append({"subject": subject, **bundle})
    per_subject = pd.DataFrame(per_subject)

    stats = {
        "auc_pooled": pooled["auc_roc"],
        "auc_subject_mean": float(per_subject["auc_roc"].mean(skipna=True)),
        "accuracy_subject_mean": float(per_subject["accuracy"].mean()),
        "balanced_accuracy_subject_mean":
            float(per_subject["balanced_accuracy"].mean()),
        "f1_macro_subject_mean": float(per_subject["f1_macro"].mean()),
        "n_subjects": int(len(per_subject)),
        "n_blocks": int(len(preds)),
    }
    return stats, per_subject


def observed_from_run(results_dir, case, model):
    """Statistics of the actual pipeline run, from its saved predictions."""
    preds = load_predictions(results_dir, case, model, block_level=True)
    if preds is None:
        return None
    preds = preds.dropna(subset=["y_prob_pos"])
    if preds.empty:
        return None
    stats, _ = summarise(preds.rename(columns={"subject": "subject"}))
    return stats


def append_rows(path, rows, columns=None):
    df = pd.DataFrame(rows, columns=columns)
    header = not Path(path).exists()
    df.to_csv(path, mode="a", header=header, index=False,
              float_format="%.6f")


def done_permutations(path):
    if not Path(path).exists():
        return set()
    try:
        return set(pd.read_csv(path)["perm_id"].astype(int).tolist())
    except Exception:
        return set()


def empirical_p(null_values, observed, tail="greater"):
    """(1 + #{null at least as extreme}) / (1 + n) — never returns 0."""
    null_values = np.asarray(null_values, dtype=float)
    null_values = null_values[~np.isnan(null_values)]
    n = len(null_values)
    if n == 0 or np.isnan(observed):
        return np.nan, 0
    if tail == "greater":
        count = int((null_values >= observed).sum())
    else:
        count = int((null_values <= observed).sum())
    return (1 + count) / (1 + n), n


def plot_null(null_df, observed, case, model, fig_dir, pvalues):
    stats = [s for s in ("auc_pooled", "auc_subject_mean") if s in null_df]
    fig, axes = plt.subplots(1, len(stats), figsize=(FIG_W_DOUBLE, 2.6),
                             squeeze=False)

    for ax, stat in zip(axes[0], stats):
        vals = null_df[stat].dropna().values
        ax.hist(vals, bins=30, color="#BBBBBB", edgecolor="white",
                linewidth=0.4)
        ax.axvline(np.percentile(vals, 95), color="#666666", linestyle="--",
                   linewidth=0.9, label="null p95")
        obs = observed.get(stat, np.nan)
        if not np.isnan(obs):
            ax.axvline(obs, color="#D55E00", linewidth=1.6,
                       label=f"observed = {obs:.3f}")
        p = pvalues.get(stat, np.nan)
        ax.set_title(f"{stat.replace('_', ' ')}  (p = {p:.4f})",
                     fontsize=8, loc="left")
        ax.set_xlabel(stat.replace("_", " "))
        ax.legend(frameon=False, fontsize=6, loc="upper left")

    axes[0][0].set_ylabel(f"Permutations (n = {len(null_df)})")
    fig.suptitle(f"{CASE_SHORT.get(case, f'Case {case}')} — "
                 f"{MODEL_DISPLAY.get(model, model)}: permutation null",
                 fontsize=9, y=1.03)
    fig.tight_layout()
    return save_fig(fig, fig_dir, f"permutation_case{case}_{model}")


def main():
    ap = argparse.ArgumentParser(description="Label-permutation null")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--splits_dir", default=str(SPLITS_DIR))
    ap.add_argument("--fig_dir", default="figures/analysis")
    ap.add_argument("--case", type=int, default=3, choices=[1, 2, 3, 4, 5])
    ap.add_argument("--model", choices=REFITTABLE, default=None,
                    help="Default: best model on Case 5 AUC")
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--n_jobs", type=int, default=1,
                    help="Permutations to run concurrently (-1 = all cores). "
                         "Each is an independent CV pass whose draw depends "
                         "only on (seed, perm_id), so results are identical "
                         "to a sequential run; only wall time changes.")
    ap.add_argument("--seed", type=int, default=RANDOM_SEED)
    ap.add_argument("--plot_only", action="store_true",
                    help="Skip computation, just redraw from the saved null")
    args = ap.parse_args()

    setup_style()
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "permutation"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = args.model
    if model is None:
        scores_path = results_dir / "subject_level_scores.csv"
        if scores_path.exists():
            model = pick_best_model(pd.read_csv(scores_path), case=5,
                                    metric="auc_roc")
        if model not in REFITTABLE:
            log.warning("Best model %s cannot be refit here; falling back to "
                        "attention", model)
            model = "attention"
        log.info("Model: %s", model)

    null_path = out_dir / f"case{args.case}_{model}_null.csv"
    subj_path = out_dir / f"case{args.case}_{model}_per_subject_null.csv"

    # ── Observed value from the real run ─────────────────────────────
    obs_run = observed_from_run(results_dir, args.case, model)

    if not args.plot_only:
        df, feature_cols, data_hash = load_pipeline_data(args.features)
        split_def = load_case_split(args.case, args.splits_dir, data_hash)
        configs = load_fold_configs(results_dir, args.case, model)
        log.info("Case %d: %d folds, %d stored configs", args.case,
                 len(split_def["folds"]), len(configs))

        already = done_permutations(null_path)
        todo = [p for p in range(0, args.n_perm + 1) if p not in already]
        if already:
            log.info("Resuming: %d permutations already on disk, %d to go",
                     len(already), len(todo))

        permuter = LabelPermuter(df)
        n_jobs = args.n_jobs if args.n_jobs > 0 else (os.cpu_count() or 1)
        n_jobs = max(1, min(n_jobs, len(todo)))
        log.info("Running %d permutations on %d worker(s)", len(todo), n_jobs)

        t_start = time.time()
        n_done = 0
        # Chunked rather than one flat Parallel call so that partial progress
        # reaches disk: the script's resume path reads the null CSV, and a run
        # killed halfway should not lose the work it already did.
        for start in range(0, len(todo), n_jobs):
            chunk = todo[start:start + n_jobs]
            if n_jobs == 1:
                out = [_one_permutation(p, args.seed, model, df, feature_cols,
                                        split_def, configs, permuter)
                       for p in chunk]
            else:
                # inner_max_num_threads=1 stops models that carry n_jobs=-1
                # (rf, knn) from oversubscribing every core inside each worker.
                with parallel_backend("loky", inner_max_num_threads=1):
                    out = Parallel(n_jobs=n_jobs)(
                        delayed(_one_permutation)(
                            p, args.seed, model, df, feature_cols,
                            split_def, configs, permuter)
                        for p in chunk)

            for perm_id, res in zip(chunk, out):
                if res is None:
                    log.warning("Permutation %d produced no predictions", perm_id)
                    continue
                _, stats, per_subject, elapsed = res
                append_rows(null_path, [{
                    "perm_id": perm_id, "case": args.case, "model": model,
                    "is_observed": perm_id == 0, "seconds": round(elapsed, 1),
                    **stats,
                }])
                per_subject.insert(0, "perm_id", perm_id)
                per_subject.insert(1, "case", args.case)
                per_subject.insert(2, "model", model)
                append_rows(subj_path, per_subject.to_dict("records"))
                n_done += 1
                log.info("perm %3d/%d  AUC_pooled=%.4f  AUC_subj=%.4f (%.0fs)",
                         perm_id, args.n_perm, stats["auc_pooled"],
                         stats["auc_subject_mean"], elapsed)

            if n_done:
                mean_dt = (time.time() - t_start) / n_done
                remaining = (len(todo) - n_done) * mean_dt
                log.info("  %d/%d done, ETA %.0f min",
                         n_done, len(todo), remaining / 60)

    if not null_path.exists():
        log.error("No null distribution at %s", null_path)
        return 1

    # ── p-values ─────────────────────────────────────────────────────
    full = pd.read_csv(null_path)
    observed_row = full[full["perm_id"] == 0]
    null_df = full[full["perm_id"] != 0]

    if null_df.empty:
        log.error("Only the observed pass is present; nothing to test yet.")
        return 1

    observed = {}
    for stat in STATISTICS:
        if not observed_row.empty and stat in observed_row:
            observed[stat] = float(observed_row.iloc[0][stat])
        elif obs_run is not None:
            observed[stat] = obs_run.get(stat, np.nan)
        else:
            observed[stat] = np.nan

    rows, pvalues = [], {}
    for stat in STATISTICS:
        p, n = empirical_p(null_df[stat], observed[stat])
        pvalues[stat] = p
        rows.append({
            "case": args.case, "model": model, "statistic": stat,
            "observed_refit": observed[stat],
            "observed_run": (obs_run.get(stat, np.nan)
                             if obs_run else np.nan),
            "null_mean": float(null_df[stat].mean(skipna=True)),
            "null_sd": float(null_df[stat].std(skipna=True)),
            "null_p95": float(np.nanpercentile(null_df[stat], 95)),
            "n_permutations": n,
            "p_empirical": p,
            "p_floor": 1 / (n + 1) if n else np.nan,
        })
    pval_df = pd.DataFrame(rows)
    pval_path = out_dir / f"case{args.case}_{model}_pvalues.csv"
    pval_df.to_csv(pval_path, index=False, float_format="%.6f")

    plot_null(null_df, observed, args.case, model, args.fig_dir, pvalues)

    print("\n" + "=" * 78)
    print(f"PERMUTATION TEST — case {args.case}, "
          f"{MODEL_DISPLAY.get(model, model)}, {len(null_df)} permutations")
    print("=" * 78)
    for _, row in pval_df.iterrows():
        print(f"  {row['statistic']:<32} observed={row['observed_refit']:.4f}  "
              f"null={row['null_mean']:.4f}+/-{row['null_sd']:.4f}  "
              f"p={row['p_empirical']:.4f}"
              + ("  (at the resolution floor)"
                 if row["p_empirical"] <= row["p_floor"] + 1e-12 else ""))
    if obs_run is not None:
        print(f"\n  Reference — actual pipeline run (with config search): "
              f"pooled AUC={obs_run['auc_pooled']:.4f}, "
              f"subject-mean AUC={obs_run['auc_subject_mean']:.4f}")
    print(f"\n  -> {pval_path}")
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
