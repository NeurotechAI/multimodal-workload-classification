#!/usr/bin/env python3
"""
analysis_roc.py — Aggregated ROC curves and operating-point selection.
======================================================================
Builds, for the chosen model and the cross-subject cases (3, 4, 5):

  * the **pooled** ROC — every held-out block from every fold thrown into
    one curve.  This is the curve a deployed detector with a single fixed
    threshold would actually trace;
  * the **subject-averaged** ROC — one curve per held-out subject,
    vertically averaged with a ±1 SD band.  This is what the mean of the
    per-fold AUCs in ``global_summary.csv`` corresponds to.

Both are reported because they answer different questions and they
disagree whenever subjects' scores are calibrated differently — which is
exactly the situation in cross-subject workload decoding.  The gap
between them is itself a result worth reporting.

Operating points
----------------
Three thresholds are reported for each case:

  ``youden``        maximises sensitivity + specificity − 1;
  ``sens_target``   the highest threshold still reaching the requested
                    sensitivity (0.85 by default), chosen **on the same
                    predictions it is evaluated on** — it is therefore
                    optimistically biased and is reported as a
                    descriptive best case, not as an achievable operating
                    point;
  ``sens_target_loso``  the honest version: for each held-out subject the
                    threshold is chosen on the *other* subjects' held-out
                    predictions and then applied to that subject.  The
                    reported sensitivity/specificity is what the detector
                    actually delivers on people it never saw.

Outputs
    results/roc/roc_points_case{N}.csv        pooled ROC coordinates
    results/roc/threshold_table_case{N}.csv   the full threshold sweep
    results/roc/operating_points.csv          the three points per case
    figures/analysis/roc_{model}.png|svg
    figures/analysis/operating_point_{model}.png|svg

Usage
    python analysis_roc.py --results_dir results --model attention
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

import matplotlib.pyplot as plt

from analysis_common import (
    ALL_MODELS, CASE_SHORT, LOSO_CASES, MODEL_COLORS, MODEL_DISPLAY,
    POS_LABEL, FIG_W_DOUBLE,
    load_predictions, pick_best_model, save_fig, setup_style,
)

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

CASE_LINESTYLES = {3: "-", 4: "--", 5: "-."}


# ═══════════════════════════════════════════════════════════════════════════
# Threshold arithmetic
# ═══════════════════════════════════════════════════════════════════════════

def confusion_at(y_true, y_prob, threshold):
    """Counts for 'predict high load when p >= threshold'."""
    y_true = np.asarray(y_true)
    pred_pos = np.asarray(y_prob, dtype=float) >= threshold
    is_pos = y_true == POS_LABEL
    tp = int((pred_pos & is_pos).sum())
    fn = int((~pred_pos & is_pos).sum())
    fp = int((pred_pos & ~is_pos).sum())
    tn = int((~pred_pos & ~is_pos).sum())
    return tp, fn, fp, tn


def rates_at(y_true, y_prob, threshold):
    """Sensitivity / specificity / false-alarm rate / precision at a cut."""
    tp, fn, fp, tn = confusion_at(y_true, y_prob, threshold)
    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    ppv = tp / (tp + fp) if (tp + fp) else np.nan
    npv = tn / (tn + fn) if (tn + fn) else np.nan
    f1 = (2 * ppv * sens / (ppv + sens)
          if ppv and sens and not np.isnan(ppv) and not np.isnan(sens)
          and (ppv + sens) > 0 else np.nan)
    return {
        "threshold": float(threshold),
        "sensitivity": sens,
        "specificity": spec,
        "false_alarm_rate": 1 - spec if not np.isnan(spec) else np.nan,
        "precision_high": ppv,
        "npv_low": npv,
        "f1_high": f1,
        "youden_j": (sens + spec - 1
                     if not (np.isnan(sens) or np.isnan(spec)) else np.nan),
        "accuracy": ((tp + tn) / (tp + tn + fp + fn)
                     if (tp + tn + fp + fn) else np.nan),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }


def threshold_sweep(y_true, y_prob, grid=None):
    """Rates across a threshold grid (0.05 … 0.95 by default)."""
    if grid is None:
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    return pd.DataFrame([rates_at(y_true, y_prob, t) for t in grid])


def threshold_for_sensitivity(y_true, y_prob, target=0.85):
    """Highest threshold that still reaches ``target`` sensitivity.

    Taking the highest such threshold maximises specificity subject to the
    sensitivity constraint.  Returns ``nan`` when the target is
    unreachable (only possible if there are no positives).
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob, dtype=float)
    pos = y_prob[y_true == POS_LABEL]
    if len(pos) == 0:
        return np.nan
    # Sensitivity at threshold t is mean(pos >= t); it is a step function
    # that only changes at the observed positive scores.
    candidates = np.unique(pos)
    ok = [t for t in candidates if (pos >= t).mean() >= target]
    return float(max(ok)) if ok else float(np.min(candidates))


def youden_threshold(y_true, y_prob):
    fpr, tpr, thr = roc_curve((np.asarray(y_true) == POS_LABEL).astype(int),
                              np.asarray(y_prob, dtype=float))
    j = tpr - fpr
    best = int(np.argmax(j))
    t = thr[best]
    # roc_curve prepends an infinite threshold for the (0,0) point.
    return float(t) if np.isfinite(t) else float(np.max(y_prob))


# ═══════════════════════════════════════════════════════════════════════════
# Nested (leave-one-subject-out) threshold selection
# ═══════════════════════════════════════════════════════════════════════════

def loso_nested_operating_point(df, target=0.85):
    """Choose the threshold without ever using the subject it is scored on.

    Only the held-out predictions of the *other* subjects are used to set
    the cut for each subject.  Rates are then accumulated over all
    subjects' blocks, so the result is a genuine out-of-sample estimate of
    what the requested sensitivity costs in specificity.
    """
    subjects = sorted(df["subject"].unique())
    tp = fn = fp = tn = 0
    per_subject, thresholds = [], []

    for subject in subjects:
        held = df[df["subject"] == subject]
        rest = df[df["subject"] != subject]
        if rest.empty or rest["y_true"].nunique() < 2:
            continue
        t = threshold_for_sensitivity(rest["y_true"], rest["y_prob_pos"],
                                      target)
        if np.isnan(t):
            continue
        thresholds.append(t)
        s_tp, s_fn, s_fp, s_tn = confusion_at(held["y_true"],
                                              held["y_prob_pos"], t)
        tp += s_tp; fn += s_fn; fp += s_fp; tn += s_tn
        per_subject.append({
            "subject": subject, "threshold": t,
            "sensitivity": s_tp / (s_tp + s_fn) if (s_tp + s_fn) else np.nan,
            "specificity": s_tn / (s_tn + s_fp) if (s_tn + s_fp) else np.nan,
            "n_blocks": len(held),
        })

    sens = tp / (tp + fn) if (tp + fn) else np.nan
    spec = tn / (tn + fp) if (tn + fp) else np.nan
    return {
        "threshold": float(np.median(thresholds)) if thresholds else np.nan,
        "threshold_iqr": (float(np.percentile(thresholds, 75)
                                - np.percentile(thresholds, 25))
                          if thresholds else np.nan),
        "sensitivity": sens,
        "specificity": spec,
        "false_alarm_rate": 1 - spec if not np.isnan(spec) else np.nan,
        "youden_j": (sens + spec - 1
                     if not (np.isnan(sens) or np.isnan(spec)) else np.nan),
        "accuracy": ((tp + tn) / (tp + tn + fp + fn)
                     if (tp + tn + fp + fn) else np.nan),
        "tp": tp, "fn": fn, "fp": fp, "tn": tn,
    }, pd.DataFrame(per_subject)


# ═══════════════════════════════════════════════════════════════════════════
# Curves
# ═══════════════════════════════════════════════════════════════════════════

FPR_GRID = np.linspace(0.0, 1.0, 201)

# np.trapz was removed in NumPy 2.0 in favour of np.trapezoid.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


def pooled_roc(df):
    y = (df["y_true"].values == POS_LABEL).astype(int)
    p = df["y_prob_pos"].values.astype(float)
    fpr, tpr, thr = roc_curve(y, p)
    return fpr, tpr, thr, float(roc_auc_score(y, p))


def subject_averaged_roc(df):
    """Vertical average of per-subject ROC curves on a common FPR grid."""
    curves = []
    for _, grp in df.groupby("subject"):
        if grp["y_true"].nunique() < 2:
            continue
        y = (grp["y_true"].values == POS_LABEL).astype(int)
        fpr, tpr, _ = roc_curve(y, grp["y_prob_pos"].values.astype(float))
        curves.append(np.interp(FPR_GRID, fpr, tpr))
    if not curves:
        return None, None, np.nan, 0
    curves = np.vstack(curves)
    mean_tpr = curves.mean(axis=0)
    mean_tpr[0], mean_tpr[-1] = 0.0, 1.0
    return mean_tpr, curves.std(axis=0, ddof=1), float(
        _trapezoid(mean_tpr, FPR_GRID)), len(curves)


# ═══════════════════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════════════════

def plot_roc(case_data, model, fig_dir, target):
    n = len(case_data)
    fig, axes = plt.subplots(1, n, figsize=(FIG_W_DOUBLE, 2.7),
                             squeeze=False, sharey=True)

    for ax, (case, d) in zip(axes[0], sorted(case_data.items())):
        color = MODEL_COLORS.get(model, "#332288")

        if d["mean_tpr"] is not None:
            lo = np.clip(d["mean_tpr"] - d["sd_tpr"], 0, 1)
            hi = np.clip(d["mean_tpr"] + d["sd_tpr"], 0, 1)
            ax.fill_between(FPR_GRID, lo, hi, color=color, alpha=0.15,
                            linewidth=0)
            ax.plot(FPR_GRID, d["mean_tpr"], color=color, linestyle="--",
                    linewidth=1.0,
                    label=f"Subject-averaged (AUC={d['auc_subject']:.3f})")

        ax.plot(d["fpr"], d["tpr"], color=color, linewidth=1.4,
                label=f"Pooled (AUC={d['auc_pooled']:.3f})")
        ax.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=0.7)

        op = d["op_sens_target"]
        ax.plot(op["false_alarm_rate"], op["sensitivity"], marker="o",
                markersize=5, color="#D55E00", zorder=5, linestyle="none",
                label=f"Sens={target:.2f} (in-sample)")
        nested = d["op_nested"]
        if not np.isnan(nested["sensitivity"]):
            ax.plot(nested["false_alarm_rate"], nested["sensitivity"],
                    marker="s", markersize=5, color="#000000", zorder=5,
                    linestyle="none", markerfacecolor="none",
                    label="Sens target, LOSO-nested")

        ax.set_title(CASE_SHORT.get(case, f"Case {case}"), fontsize=8,
                     loc="left")
        ax.set_xlabel("False alarm rate (1 − specificity)")
        ax.set_xlim(-0.02, 1.02)
        ax.set_ylim(-0.02, 1.02)
        ax.set_aspect("equal")
        ax.legend(loc="lower right", frameon=False, fontsize=6)

    axes[0][0].set_ylabel("Sensitivity (recall of high load)")
    fig.suptitle(f"{MODEL_DISPLAY.get(model, model)} — aggregated ROC, "
                 f"held-out subjects", fontsize=9, y=1.02)
    fig.tight_layout()
    return save_fig(fig, fig_dir, f"roc_{model}")


def plot_threshold_tradeoff(case_data, model, fig_dir, target):
    fig, ax = plt.subplots(figsize=(FIG_W_DOUBLE / 2, 2.6))
    for case, d in sorted(case_data.items()):
        sweep = d["sweep"]
        ax.plot(sweep["threshold"], sweep["sensitivity"],
                linestyle=CASE_LINESTYLES.get(case, "-"), linewidth=1.2,
                color="#0072B2", label=f"Sensitivity — case {case}")
        ax.plot(sweep["threshold"], sweep["specificity"],
                linestyle=CASE_LINESTYLES.get(case, "-"), linewidth=1.2,
                color="#D55E00", label=f"Specificity — case {case}")
    ax.axhline(target, color="#333333", linestyle=":", linewidth=0.8)
    ax.text(0.02, target + 0.02, f"target sensitivity = {target:.2f}",
            fontsize=6.5, color="#333333")
    ax.set_xlabel("Decision threshold on P(high load)")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="lower left")
    ax.set_title(f"{MODEL_DISPLAY.get(model, model)} — sensitivity /"
                 f" specificity trade-off", fontsize=8, loc="left")
    fig.tight_layout()
    return save_fig(fig, fig_dir, f"operating_point_{model}")


# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Aggregated ROC curves and operating points")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--fig_dir", default="figures/analysis")
    ap.add_argument("--model", choices=ALL_MODELS, default=None,
                    help="Default: best model on Case 5 AUC")
    ap.add_argument("--cases", nargs="*", type=int, default=LOSO_CASES)
    ap.add_argument("--target_sensitivity", type=float, default=0.85)
    args = ap.parse_args()

    setup_style()
    results_dir = Path(args.results_dir)
    out_dir = results_dir / "roc"
    out_dir.mkdir(parents=True, exist_ok=True)

    model = args.model
    if model is None:
        scores_path = results_dir / "subject_level_scores.csv"
        if not scores_path.exists():
            log.error("Need --model, or run analysis_aggregate.py first so "
                      "the best model can be chosen from %s", scores_path)
            return 1
        model = pick_best_model(pd.read_csv(scores_path), case=5,
                                metric="auc_roc")
        log.info("Best model on Case 5 AUC: %s", model)

    target = args.target_sensitivity
    case_data, op_rows, per_subject_rows = {}, [], []

    for case in args.cases:
        df = load_predictions(results_dir, case, model, block_level=True)
        if df is None:
            log.warning("No predictions for case %d / %s — skipped",
                        case, model)
            continue
        df = df.dropna(subset=["y_prob_pos"])
        if df["y_true"].nunique() < 2:
            log.warning("Case %d has a single class — skipped", case)
            continue

        fpr, tpr, thr, auc_pooled = pooled_roc(df)
        mean_tpr, sd_tpr, auc_subject, n_curves = subject_averaged_roc(df)

        sweep = threshold_sweep(df["y_true"], df["y_prob_pos"])
        t_youden = youden_threshold(df["y_true"], df["y_prob_pos"])
        t_target = threshold_for_sensitivity(df["y_true"], df["y_prob_pos"],
                                             target)
        op_youden = rates_at(df["y_true"], df["y_prob_pos"], t_youden)
        op_target = rates_at(df["y_true"], df["y_prob_pos"], t_target)
        op_nested, nested_per_subject = loso_nested_operating_point(df, target)

        case_data[case] = dict(
            fpr=fpr, tpr=tpr, auc_pooled=auc_pooled,
            mean_tpr=mean_tpr, sd_tpr=sd_tpr, auc_subject=auc_subject,
            n_curves=n_curves, sweep=sweep,
            op_sens_target=op_target, op_nested=op_nested,
        )

        pd.DataFrame({"fpr": fpr, "tpr": tpr, "threshold": thr}).to_csv(
            out_dir / f"roc_points_case{case}.csv", index=False,
            float_format="%.6f")
        sweep.to_csv(out_dir / f"threshold_table_case{case}.csv", index=False,
                     float_format="%.4f")
        nested_per_subject.to_csv(
            out_dir / f"nested_threshold_per_subject_case{case}.csv",
            index=False, float_format="%.4f")

        for name, op in (("youden", op_youden),
                         ("sens_target_in_sample", op_target),
                         ("sens_target_loso_nested", op_nested)):
            op_rows.append({
                "case": case, "model": model, "operating_point": name,
                "target_sensitivity": target if "sens_target" in name else np.nan,
                "auc_pooled": auc_pooled, "auc_subject_averaged": auc_subject,
                "n_blocks": len(df), "n_subjects": df["subject"].nunique(),
                **{k: op.get(k) for k in
                   ("threshold", "sensitivity", "specificity",
                    "false_alarm_rate", "youden_j", "accuracy",
                    "tp", "fn", "fp", "tn")},
            })
        nested_per_subject["case"] = case
        per_subject_rows.append(nested_per_subject)

    if not case_data:
        log.error("Nothing to plot.")
        return 1

    op_df = pd.DataFrame(op_rows)
    op_df.to_csv(out_dir / "operating_points.csv", index=False,
                 float_format="%.6f")
    if per_subject_rows:
        pd.concat(per_subject_rows, ignore_index=True).to_csv(
            out_dir / "nested_threshold_per_subject.csv", index=False,
            float_format="%.4f")

    plot_roc(case_data, model, args.fig_dir, target)
    plot_threshold_tradeoff(case_data, model, args.fig_dir, target)

    # ── Console report ───────────────────────────────────────────────
    print("\n" + "=" * 78)
    print(f"ROC AND OPERATING POINTS — {MODEL_DISPLAY.get(model, model)}")
    print("=" * 78)
    for case, d in sorted(case_data.items()):
        print(f"\nCase {case}: pooled AUC={d['auc_pooled']:.4f}   "
              f"subject-averaged AUC={d['auc_subject']:.4f} "
              f"({d['n_curves']} subjects with both classes)")
        op = d["op_sens_target"]
        print(f"  Threshold for sensitivity >= {target:.2f} "
              f"(in-sample, optimistic): t={op['threshold']:.4f}")
        print(f"    sensitivity={op['sensitivity']:.4f}  "
              f"specificity={op['specificity']:.4f}  "
              f"false alarms={op['false_alarm_rate']:.4f}")
        nested = d["op_nested"]
        print(f"  Same target, LOSO-nested (honest): "
              f"median t={nested['threshold']:.4f}")
        print(f"    sensitivity={nested['sensitivity']:.4f}  "
              f"specificity={nested['specificity']:.4f}  "
              f"false alarms={nested['false_alarm_rate']:.4f}")

    print("\nFull threshold sweeps: %s" % (out_dir / "threshold_table_case*.csv"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
