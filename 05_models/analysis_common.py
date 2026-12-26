#!/usr/bin/env python3
"""
analysis_common.py — Shared helpers for the post-hoc result analyses.
=====================================================================
Everything in this module is *read-only* with respect to the trained
pipeline: it consumes the artefacts written by ``run_step05.py``
(``{model}_fold_metrics.csv`` and ``{model}_fold_predictions.csv``) and
never retrains, re-tunes or re-splits anything.  The numbers reported in
``global_summary.csv`` are therefore unaffected by any of it.

Two conventions used throughout:

*Positive class*
    The binary task is 1-Back (low load) vs 3-Back (high load).  Class 3
    is the positive class, so "sensitivity" is the recall of high load
    and "specificity" the recall of low load.

*Unit of analysis*
    Every model is scored per **block**, which is the experimental unit:
    one n-back block is one manipulation of workload and carries one
    label.  The pipeline now writes block-level predictions for all
    models, so :func:`to_block_level` is a no-op on current artefacts and
    exists only to rescue window-level prediction files written before
    the sklearn path was moved to block-level scoring.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Conventions ──────────────────────────────────────────────────────────
POS_LABEL = 3           # 3-Back = high cognitive load
NEG_LABEL = 1           # 1-Back = low cognitive load
CHANCE_AUC = 0.5

ALL_MODELS = ["attention", "eegnet", "bigru", "rf", "svm", "xgb", "knn", "nb", "lr"]
ALL_CASES = [1, 2, 3, 4, 5]
LOSO_CASES = [3, 4, 5]

MODEL_DISPLAY = {
    "attention": "Attention",
    "eegnet": "EEGNet-adapted",
    "bigru": "BiGRU",
    "rf": "Random Forest",
    "svm": "SVM (RBF)",
    "xgb": "XGBoost",
    "knn": "KNN",
    "nb": "Naive Bayes",
    "lr": "Logistic Regression",
}
MODEL_COLORS = {
    "attention": "#332288",
    "eegnet": "#009E73",
    "bigru": "#E69F00",
    "rf": "#D55E00",
    "svm": "#0072B2",
    "xgb": "#CC79A7",
    "knn": "#56B4E9",
    "nb": "#7F7F7F",
    "lr": "#000000",
}
CASE_LABELS = {
    1: "Case 1: within-subject, within-session",
    2: "Case 2: within-subject, cross-session",
    3: "Case 3: cross-subject, within-session (LOSO)",
    4: "Case 4: cross-subject, cross-session (LOSO)",
    5: "Case 5: cross-subject, combined (LOSO)",
}
CASE_SHORT = {
    1: "Case 1 (within-subj.)",
    2: "Case 2 (cross-sess.)",
    3: "Case 3 (LOSO)",
    4: "Case 4 (LOSO x-sess.)",
    5: "Case 5 (LOSO comb.)",
}

METRICS = ["accuracy", "balanced_accuracy", "f1_macro", "auc_roc",
           "cohen_kappa"]
METRIC_DISPLAY = {
    "accuracy": "Accuracy",
    "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "F1-macro",
    "auc_roc": "AUC-ROC",
    "cohen_kappa": "Cohen's kappa",
}

# ── Figure style (matches the existing publication figures) ─────────────
DPI = 300
FIG_W_DOUBLE = 7.48     # 190 mm


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Palatino", "Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def save_fig(fig, out_dir, name):
    """Save a figure as PNG and SVG at 300 dpi."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("png", "svg"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=DPI, format=ext)
        paths.append(path)
    plt.close(fig)
    return paths


# ═══════════════════════════════════════════════════════════════════════════
# Loading
# ═══════════════════════════════════════════════════════════════════════════

def predictions_path(results_dir, case, model):
    return Path(results_dir) / f"case{case}" / f"{model}_fold_predictions.csv"


def load_predictions(results_dir, case, model, block_level=True):
    """Load per-fold predictions for one (case, model).

    Returns ``None`` when the file does not exist — i.e. when the run that
    produced ``results_dir`` predates prediction persistence.  With
    ``block_level=True`` window-level predictions are pooled to blocks so
    that every model is scored on the same unit.
    """
    path = predictions_path(results_dir, case, model)
    if not path.exists():
        return None

    df = pd.read_csv(path, dtype={"sub": str, "ses": str, "block_idx": str})
    if df.empty:
        return None

    df["model"] = model
    df["case"] = case
    df["subject"] = normalise_subject(df["sub"])

    if block_level:
        df = to_block_level(df)
    return df


def normalise_subject(series):
    """Zero-pad subject ids so '1' and '01' are the same subject."""
    return series.astype(str).str.replace(r"^sub-", "", regex=True).str.zfill(2)


def to_block_level(pred_df):
    """Pool window-level rows into block-level rows (mean probability).

    Only reachable for legacy prediction files; current runs already
    write blocks.  A block's label is constant by construction, so
    ``y_true`` is taken as the first value, and the threshold matches the
    argmax rule used by ``dl_utils.aggregate_windows_to_blocks``.
    """
    if (pred_df["unit_level"] == "block").all():
        return pred_df.copy()

    keys = ["case", "model", "fold_id", "subject", "ses", "block_idx"]
    agg = (pred_df.groupby(keys, as_index=False, sort=False)
                  .agg(y_true=("y_true", "first"),
                       y_prob_pos=("y_prob_pos", "mean"),
                       n_windows=("y_true", "size")))
    agg["y_pred"] = np.where(agg["y_prob_pos"] > 0.5, POS_LABEL, NEG_LABEL)
    agg["unit_level"] = "block(pooled from windows)"
    agg["unit_id"] = (agg["subject"] + "_" + agg["ses"] + "_"
                      + agg["block_idx"])
    agg["pos_label"] = POS_LABEL
    return agg


def load_all_predictions(results_dir, cases=None, models=None,
                         block_level=True):
    """Concatenate predictions across cases and models; skip what is absent."""
    cases = cases or ALL_CASES
    models = models or ALL_MODELS
    frames = []
    for case in cases:
        for model in models:
            df = load_predictions(results_dir, case, model, block_level)
            if df is not None:
                frames.append(df)
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def missing_predictions(results_dir, cases=None, models=None):
    """List (case, model) pairs with no prediction file on disk."""
    cases = cases or ALL_CASES
    models = models or ALL_MODELS
    return [(c, m) for c in cases for m in models
            if not predictions_path(results_dir, c, m).exists()]


# ═══════════════════════════════════════════════════════════════════════════
# Metrics
# ═══════════════════════════════════════════════════════════════════════════

def metric_bundle(y_true, y_pred, y_prob=None):
    """All reported metrics for one set of pooled predictions.

    AUC is ``nan`` when only one class is present, which is the honest
    answer rather than an arbitrary 0.5.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro",
                                   zero_division=0)),
        "cohen_kappa": float(cohen_kappa_score(y_true, y_pred)),
        "auc_roc": np.nan,
        "n_blocks": int(len(y_true)),
        "n_pos": int((y_true == POS_LABEL).sum()),
        "n_neg": int((y_true == NEG_LABEL).sum()),
    }
    if y_prob is not None and len(np.unique(y_true)) == 2:
        y_prob = np.asarray(y_prob, dtype=float)
        if not np.isnan(y_prob).any():
            out["auc_roc"] = float(roc_auc_score(
                (y_true == POS_LABEL).astype(int), y_prob))
    return out


def subject_scores(pred_df):
    """One row of pooled metrics per (case, model, subject).

    Predictions from every fold in which a subject was held out are
    concatenated first, then the metric is computed **once**.  This is the
    key difference from averaging per-fold metrics: in Case 1 a fold holds
    only 3-4 blocks, so a per-fold AUC is not estimable and its mean is
    not meaningful either, whereas the pooled set covers each of the
    subject's blocks exactly once.
    """
    rows = []
    for (case, model, subject), grp in pred_df.groupby(
            ["case", "model", "subject"], sort=True):
        dup = grp.duplicated(subset=["ses", "block_idx"]).sum()
        if dup:
            # No case in the current design re-tests a block, but if a
            # future split does, average the probabilities rather than
            # silently double-counting the block.
            grp = (grp.groupby(["ses", "block_idx"], as_index=False)
                      .agg(y_true=("y_true", "first"),
                           y_prob_pos=("y_prob_pos", "mean")))
            grp["y_pred"] = np.where(grp["y_prob_pos"] >= 0.5,
                                     POS_LABEL, NEG_LABEL)
        bundle = metric_bundle(grp["y_true"], grp["y_pred"],
                               grp["y_prob_pos"])
        rows.append({"case": case, "model": model, "subject": subject,
                     "n_duplicated_blocks": int(dup), **bundle})
    return pd.DataFrame(rows)


def pooled_scores(pred_df):
    """Metrics over all blocks of a (case, model) pooled together.

    This is the "micro" view that the aggregated ROC curve corresponds to.
    It differs from the mean of per-subject scores whenever subjects carry
    different numbers of blocks or different score calibration.
    """
    rows = []
    for (case, model), grp in pred_df.groupby(["case", "model"], sort=True):
        bundle = metric_bundle(grp["y_true"], grp["y_pred"],
                               grp["y_prob_pos"])
        rows.append({"case": case, "model": model,
                     "n_subjects": grp["subject"].nunique(), **bundle})
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Bootstrap
# ═══════════════════════════════════════════════════════════════════════════

def bootstrap_ci(values, n_boot=10000, alpha=0.05, seed=42, statistic=np.mean):
    """Percentile bootstrap CI for a statistic over the *subject* axis.

    Resampling subjects (not folds, not blocks) is what makes the interval
    a statement about generalisation to new people, which is the claim the
    paper actually makes.  With ~22 subjects the interval is wide; that is
    a property of the sample size, not of the estimator.
    """
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    n = len(values)
    if n == 0:
        return dict(mean=np.nan, sd=np.nan, ci_lo=np.nan, ci_hi=np.nan, n=0)
    if n == 1:
        v = float(values[0])
        return dict(mean=v, sd=np.nan, ci_lo=v, ci_hi=v, n=1)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = statistic(values[idx], axis=1)
    return dict(
        mean=float(statistic(values)),
        sd=float(values.std(ddof=1)),
        ci_lo=float(np.percentile(boot, 100 * alpha / 2)),
        ci_hi=float(np.percentile(boot, 100 * (1 - alpha / 2))),
        n=int(n),
    )


def bootstrap_table(scores_df, metrics=None, n_boot=10000, seed=42):
    """Per (case, model) bootstrap summary of the per-subject scores."""
    metrics = metrics or METRICS
    rows = []
    for (case, model), grp in scores_df.groupby(["case", "model"], sort=True):
        row = {"case": case, "model": model,
               "n_subjects": int(grp["subject"].nunique()),
               "n_blocks_total": int(grp["n_blocks"].sum())}
        for metric in metrics:
            ci = bootstrap_ci(grp[metric].values, n_boot=n_boot, seed=seed)
            row[f"{metric}_mean"] = ci["mean"]
            row[f"{metric}_sd"] = ci["sd"]
            row[f"{metric}_ci_lo"] = ci["ci_lo"]
            row[f"{metric}_ci_hi"] = ci["ci_hi"]
            row[f"{metric}_n"] = ci["n"]
        rows.append(row)
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════
# Model / case selection helpers
# ═══════════════════════════════════════════════════════════════════════════

def pick_best_model(scores_df, case=5, metric="auc_roc"):
    """Best model for a case by mean per-subject score.

    Defaults to Case 5 (LOSO, both sessions combined) on AUC because it is
    the most realistic deployment scenario in this design and AUC is
    threshold-free.
    """
    sub = scores_df[scores_df["case"] == case]
    if sub.empty:
        return None
    ranked = sub.groupby("model")[metric].mean().sort_values(ascending=False)
    return ranked.index[0] if len(ranked) else None
