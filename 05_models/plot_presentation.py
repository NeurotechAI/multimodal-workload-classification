#!/usr/bin/env python3
"""
plot_presentation.py — Slide-ready result figures for Step 05.
===============================================================
Read-only, like the analysis_*.py layer: it consumes
``results/case{N}/{model}_fold_predictions.csv`` and never touches the
training artefacts.  Every number is recomputed from the block-level
predictions, so all eight models are scored on the same unit.

Figures written per case (``figures/presentation/case{N}/``):

    case{N}_accuracy_f1_raincloud   accuracy and macro-F1 side by side:
                                    distribution over evaluation units
                                    (cloud + dots), mean and 95% CI
    case{N}_accuracy_f1_dumbbell    compact alternative: accuracy vs F1
                                    per model on one axis
    case{N}_roc                     averaged ROC curves (best ML and best DL
                                    highlighted) + AUC leaderboard

Plus ``overview_all_cases`` (heatmaps of the 5 cases x 8 models, useful to
justify which case goes on the slide) and ``presentation_summary.csv``
with every number drawn.

Unit of analysis
    One point = one test fold for cases 2-5 (case 5: one left-out subject;
    cases 2-4: one subject x session or subject x transfer direction).
    Case 1 folds hold 2-4 blocks, too few for a per-fold AUC, so its unit is
    subject x session with the three folds' predictions pooled.  For cases
    2-5 the means therefore equal ``{model}_summary.json``.
    CIs are percentile bootstraps that resample *subjects* (with all their
    units), so repeated units from one person are never treated as
    independent.

Usage
    python plot_presentation.py                     # 5 cases, Spanish, light
    python plot_presentation.py --case 5 --lang en --theme dark
"""

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import f1_score, roc_auc_score, roc_curve

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from analysis_common import POS_LABEL, NEG_LABEL, load_predictions  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Models ───────────────────────────────────────────────────────────────
ML_MODELS = ["svm", "knn", "rf", "xgb", "nb", "lr"]
DL_MODELS = ["bigru", "attention", "eegnet"]
MODELS = ML_MODELS + DL_MODELS
MODEL_NAMES = {
    "svm": "SVM (RBF)", "knn": "KNN", "rf": "Random Forest",
    "xgb": "XGBoost", "nb": "Naive Bayes", "lr": "Logistic Regression",
    "bigru": "BiGRU", "attention": "Attention",
    # config_models still says "EEGNet-adapted" from the feature-sequence
    # variant; the current EEGNet runs on raw EEG.
    "eegnet": "EEGNet",
}
CASES = [1, 2, 3, 4, 5]

N_BOOT = 4000
SEED = 42
FPR_GRID = np.linspace(0.0, 1.0, 201)

# ── Text ─────────────────────────────────────────────────────────────────
STRINGS = {
    "es": {
        "case_title": {
            1: "Caso 1 · Intra-sujeto, intra-sesión",
            2: "Caso 2 · Intra-sujeto, entre sesiones",
            3: "Caso 3 · Entre sujetos (LOSO), intra-sesión",
            4: "Caso 4 · Entre sujetos (LOSO), entre sesiones",
            5: "Caso 5 · Entre sujetos (LOSO), sesiones combinadas",
        },
        "case_short": {1: "Caso 1", 2: "Caso 2", 3: "Caso 3", 4: "Caso 4", 5: "Caso 5"},
        "unit": {
            1: "sujeto × sesión (3 folds agregados)",
            2: "sujeto × dirección de transferencia",
            3: "sujeto excluido × sesión",
            4: "sujeto excluido × dirección de transferencia",
            5: "sujeto excluido",
        },
        "accuracy": "Accuracy", "f1": "F1-macro", "auc": "AUC-ROC",
        "ml": "ML clásico", "dl": "Deep learning",
        "chance": "azar",
        "rain_sub": "Cada punto = un {unit} (n = {n})  ·  círculo = media  ·  barra = IC 95 % (bootstrap por sujeto)",
        "roc_sub": "Curva ROC media por {unit} (n = {n})  ·  banda = IC 95 % del mejor modelo (bootstrap por sujeto)",
        "roc_title": "Curva ROC media",
        "score": "Puntuación", "fpr": "Tasa de falsos positivos (1 − especificidad)",
        "tpr": "Tasa de verdaderos positivos (sensibilidad)",
        "others": "Resto de modelos", "auc_rank": "AUC-ROC por modelo",
        "overview": "Visión global · 5 casos × 8 modelos",
        "overview_sub": "Media por unidad de evaluación  ·  recuadro = mejor modelo del caso",
    },
    "en": {
        "case_title": {
            1: "Case 1 · Within-subject, within-session",
            2: "Case 2 · Within-subject, cross-session",
            3: "Case 3 · Cross-subject (LOSO), within-session",
            4: "Case 4 · Cross-subject (LOSO), cross-session",
            5: "Case 5 · Cross-subject (LOSO), sessions combined",
        },
        "case_short": {1: "Case 1", 2: "Case 2", 3: "Case 3", 4: "Case 4", 5: "Case 5"},
        "unit": {
            1: "subject × session (3 folds pooled)",
            2: "subject × transfer direction",
            3: "left-out subject × session",
            4: "left-out subject × transfer direction",
            5: "left-out subject",
        },
        "accuracy": "Accuracy", "f1": "Macro-F1", "auc": "ROC-AUC",
        "ml": "Classical ML", "dl": "Deep learning",
        "chance": "chance",
        "rain_sub": "Each dot = one {unit} (n = {n})  ·  circle = mean  ·  bar = 95% CI (subject bootstrap)",
        "roc_sub": "Mean ROC over {unit} (n = {n})  ·  band = 95% CI of the best model (subject bootstrap)",
        "roc_title": "Mean ROC curve",
        "score": "Score", "fpr": "False positive rate (1 − specificity)",
        "tpr": "True positive rate (sensitivity)",
        "others": "Other models", "auc_rank": "ROC-AUC by model",
        "overview": "Overview · 5 cases × 8 models",
        "overview_sub": "Mean over evaluation units  ·  outlined = best model in the case",
    },
}

# ── Themes (validated 2-slot categorical pair + neutral chrome) ─────────
THEMES = {
    "light": dict(surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
                  grid="#e1e0d9", axis="#c3c2b7", faded="#cfcdc6",
                  ml="#2a78d6", dl="#eb6834",
                  ramp=["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                        "#256abf", "#184f95", "#0d366b"]),
    "dark": dict(surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", muted="#898781",
                 grid="#2c2c2a", axis="#383835", faded="#4a4945",
                 ml="#3987e5", dl="#d95926",
                 ramp=["#0d366b", "#104281", "#1c5cab", "#2a78d6",
                       "#5598e7", "#86b6ef", "#cde2fb"]),
}


# ═══════════════════════════════════════════════════════════════════════════
# Scores
# ═══════════════════════════════════════════════════════════════════════════

def unit_keys(case):
    return ["subject", "ses"] if case == 1 else ["fold_id"]


def unit_scores(pred):
    """Accuracy, macro-F1 and AUC per evaluation unit, plus the unit's ROC."""
    case = int(pred["case"].iloc[0])
    rows, curves = [], []
    for key, g in pred.groupby(unit_keys(case), sort=True):
        y_true = g["y_true"].to_numpy()
        y_pred = g["y_pred"].to_numpy()
        y_bin = (y_true == POS_LABEL).astype(int)
        row = dict(unit=key if isinstance(key, str) else "_".join(map(str, key)),
                   subject=g["subject"].iloc[0], n_blocks=len(g),
                   accuracy=float((y_true == y_pred).mean()),
                   f1=float(f1_score(y_true, y_pred, labels=[NEG_LABEL, POS_LABEL],
                                     average="macro", zero_division=0)),
                   auc=np.nan)
        if len(np.unique(y_bin)) == 2:
            p = g["y_prob_pos"].to_numpy(dtype=float)
            row["auc"] = float(roc_auc_score(y_bin, p))
            fpr, tpr, _ = roc_curve(y_bin, p)
            curve = np.interp(FPR_GRID, fpr, tpr)
            curve[0] = 0.0
            curves.append((row["subject"], curve))
        rows.append(row)
    return pd.DataFrame(rows), curves


def cluster_bootstrap_mean(values, clusters, n_boot=N_BOOT, seed=SEED):
    """Percentile CI of the mean, resampling whole clusters (subjects).

    *values* may be 1-D (one score per unit) or 2-D (one curve per unit);
    the CI is taken along the first axis in both cases.
    """
    values = np.asarray(values, dtype=float)
    clusters = np.asarray(clusters)
    ok = ~np.isnan(values) if values.ndim == 1 else ~np.isnan(values).any(axis=1)
    values, clusters = values[ok], clusters[ok]
    uniq = np.unique(clusters)
    sums = np.stack([values[clusters == c].sum(axis=0) for c in uniq])
    counts = np.array([(clusters == c).sum() for c in uniq], dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    boot = sums[idx].sum(axis=1) / counts[idx].sum(axis=1).reshape(
        (n_boot,) + (1,) * (values.ndim - 1))
    return (values.mean(axis=0), np.percentile(boot, 2.5, axis=0),
            np.percentile(boot, 97.5, axis=0))


def score_case(results_dir, case):
    """Per-unit scores, bootstrap summary and mean ROC for every model."""
    units, summary, rocs = {}, [], {}
    for model in MODELS:
        pred = load_predictions(results_dir, case, model)
        if pred is None:
            log.warning(f"  case {case}: no predictions for {model}, skipped")
            continue
        df, curves = unit_scores(pred)
        units[model] = df
        row = dict(case=case, model=model,
                   family="DL" if model in DL_MODELS else "ML",
                   n_units=len(df), n_subjects=df["subject"].nunique())
        for metric in ("accuracy", "f1", "auc"):
            m, lo, hi = cluster_bootstrap_mean(df[metric], df["subject"])
            row.update({f"{metric}_mean": float(m), f"{metric}_ci_lo": float(lo),
                        f"{metric}_ci_hi": float(hi)})
        summary.append(row)
        subj, mat = zip(*curves)
        mean_tpr, lo_tpr, hi_tpr = cluster_bootstrap_mean(np.vstack(mat), subj)
        rocs[model] = dict(mean=mean_tpr, lo=lo_tpr, hi=hi_tpr)
    return units, pd.DataFrame(summary), rocs


# ═══════════════════════════════════════════════════════════════════════════
# Style helpers
# ═══════════════════════════════════════════════════════════════════════════

def apply_style(t):
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 11,
        "figure.facecolor": t["surface"], "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "text.color": t["ink"], "axes.labelcolor": t["ink2"],
        "xtick.color": t["muted"], "ytick.color": t["ink"],
        "axes.edgecolor": t["axis"], "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": t["grid"], "grid.linewidth": 1.0,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.major.pad": 6, "ytick.major.pad": 8,
        "legend.frameon": False,
        "svg.fonttype": "none",
    })


def family_color(model, t):
    return t["dl"] if model in DL_MODELS else t["ml"]


def header(fig, title, subtitle, t, y=0.975):
    fig.text(0.012, y, title, fontsize=17, fontweight="semibold", color=t["ink"],
             ha="left", va="top")
    if subtitle:
        fig.text(0.012, y - 0.058, subtitle, fontsize=10.5, color=t["ink2"],
                 ha="left", va="top")


def family_legend(fig, t, s, y):
    handles = [Line2D([], [], marker="o", ls="", ms=9, mfc=t["ml"], mec=t["surface"], mew=1.5,
                      label=s["ml"]),
               Line2D([], [], marker="o", ls="", ms=9, mfc=t["dl"], mec=t["surface"], mew=1.5,
                      label=s["dl"])]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, y), ncol=2,
               fontsize=10.5, handletextpad=0.3, columnspacing=1.4, labelcolor=t["ink2"])


def style_value_axis(ax, t, lo, hi, ticks, fmt):
    ax.set_xlim(lo, hi)
    ax.set_xticks(ticks)
    ax.set_xticklabels([fmt(v) for v in ticks], fontsize=10)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    for side in ("left", "top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(t["axis"])


def chance_line(ax, t, s, x=0.5, label_y=None):
    ax.axvline(x, color=t["muted"], lw=1.2, zorder=1)
    if label_y is not None:
        ax.text(x, label_y, f" {s['chance']}", color=t["muted"], fontsize=9.5,
                ha="left", va="bottom", clip_on=False)


def pct(v):
    return f"{100 * v:.0f}%"


def save(fig, out_dir, name, formats):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in formats:
        fig.savefig(out_dir / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    log.info(f"  wrote {out_dir / name}.[{','.join(formats)}]")


# ═══════════════════════════════════════════════════════════════════════════
# Figures
# ═══════════════════════════════════════════════════════════════════════════

def plot_raincloud(case, units, summary, t, s, out_dir, formats):
    """Accuracy and macro-F1: distribution (cloud + dots), mean and 95% CI."""
    order = summary.sort_values("accuracy_mean", ascending=True)["model"].tolist()
    n_units = int(summary["n_units"].max())
    rng = np.random.default_rng(SEED)
    jitter = {m: rng.uniform(0, 1, size=len(units[m])) for m in order}

    fig, axes = plt.subplots(1, 2, figsize=(14, 0.62 * len(order) + 2.3), sharey=True,
                             gridspec_kw=dict(wspace=0.42))
    fig.subplots_adjust(left=0.11, right=0.93, top=0.80, bottom=0.10)
    grid_x = np.linspace(0, 1, 400)

    for ax, metric in zip(axes, ("accuracy", "f1")):
        for y, model in enumerate(order):
            color = family_color(model, t)
            vals = units[model][metric].to_numpy(dtype=float)
            row = summary.set_index("model").loc[model]

            # Cloud: KDE above the row, a thin outline over a light wash.
            # Cut at the observed range so the tails do not suggest scores
            # nobody obtained.
            if np.ptp(vals) > 0:
                span = (grid_x >= vals.min() - 0.02) & (grid_x <= vals.max() + 0.02)
                gx = grid_x[span]
                dens = gaussian_kde(vals, bw_method=0.35)(gx)
                dens = dens / dens.max() * 0.36
                ax.fill_between(gx, y + 0.06, y + 0.06 + dens, color=color, alpha=0.13,
                                lw=0, zorder=2)
                ax.plot(gx, y + 0.06 + dens, color=color, lw=1.3, alpha=0.9, zorder=2,
                        solid_capstyle="round")

            # Rain: one dot per evaluation unit below the row.
            ax.scatter(vals, y - 0.12 - 0.22 * jitter[model], s=16, color=color, alpha=0.5,
                       edgecolor=t["surface"], linewidth=0.6, zorder=3)

            # Mean and 95% CI on the row line.
            ax.plot([row[f"{metric}_ci_lo"], row[f"{metric}_ci_hi"]], [y, y], color=color,
                    lw=3.2, solid_capstyle="round", zorder=4)
            ax.scatter([row[f"{metric}_mean"]], [y], s=95, color=color,
                       edgecolor=t["surface"], linewidth=2, zorder=5)

            # Value column to the right of the panel.
            tr = blended_transform_factory(ax.transAxes, ax.transData)
            mean_txt = (f"{100 * row[f'{metric}_mean']:.1f}%" if metric == "accuracy"
                        else f"{row[f'{metric}_mean']:.3f}")
            ci_txt = (f"[{100 * row[f'{metric}_ci_lo']:.0f}–{100 * row[f'{metric}_ci_hi']:.0f}]"
                      if metric == "accuracy"
                      else f"[{row[f'{metric}_ci_lo']:.2f}–{row[f'{metric}_ci_hi']:.2f}]")
            ax.text(1.03, y + 0.1, mean_txt, transform=tr, ha="left", va="center",
                    fontsize=11.5, fontweight="semibold", color=t["ink"], clip_on=False)
            ax.text(1.03, y - 0.2, ci_txt, transform=tr, ha="left", va="center",
                    fontsize=9, color=t["muted"], clip_on=False)

        fmt = pct if metric == "accuracy" else (lambda v: f"{v:.2f}")
        style_value_axis(ax, t, 0.0, 1.0, [0, 0.25, 0.5, 0.75, 1.0], fmt)
        chance_line(ax, t, s, label_y=len(order) - 0.45)
        ax.set_ylim(-0.55, len(order) - 0.45)
        ax.set_title(s[metric], loc="left", fontsize=13.5, fontweight="semibold",
                     color=t["ink"], pad=14)

    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([MODEL_NAMES[m] for m in order], fontsize=11.5)
    header(fig, s["case_title"][case],
           s["rain_sub"].format(unit=s["unit"][case], n=n_units), t)
    family_legend(fig, t, s, y=0.985)
    save(fig, out_dir, f"case{case}_accuracy_f1_raincloud", formats)


def plot_dumbbell(case, summary, t, s, out_dir, formats):
    """Accuracy vs macro-F1 per model on one 0-1 axis."""
    order = summary.sort_values("accuracy_mean", ascending=True)["model"].tolist()
    idx = summary.set_index("model")
    fig, ax = plt.subplots(figsize=(12, 0.58 * len(order) + 2.1))
    fig.subplots_adjust(left=0.14, right=0.80, top=0.82, bottom=0.12)
    tr = blended_transform_factory(ax.transAxes, ax.transData)

    for y, model in enumerate(order):
        color = family_color(model, t)
        row = idx.loc[model]
        acc, f1 = row["accuracy_mean"], row["f1_mean"]
        ax.plot([f1, acc], [y, y], color=color, lw=3, alpha=0.35,
                solid_capstyle="round", zorder=2)
        ax.scatter([acc], [y], s=120, color=color, edgecolor=t["surface"], lw=2, zorder=4)
        ax.scatter([f1], [y], s=120, marker="D", color=t["surface"], edgecolor=color,
                   lw=2.2, zorder=4)
        ax.text(1.04, y, f"{100 * acc:.1f}%", transform=tr, ha="left", va="center",
                fontsize=11.5, fontweight="semibold", color=t["ink"], clip_on=False)
        ax.text(1.17, y, f"{f1:.3f}", transform=tr, ha="left", va="center",
                fontsize=11.5, color=t["ink2"], clip_on=False)

    top = len(order) - 0.4
    ax.text(1.04, top, s["accuracy"], transform=tr, ha="left", va="bottom", fontsize=9.5,
            color=t["muted"], clip_on=False)
    ax.text(1.17, top, s["f1"], transform=tr, ha="left", va="bottom", fontsize=9.5,
            color=t["muted"], clip_on=False)

    style_value_axis(ax, t, 0.3, 1.0, [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                     lambda v: f"{v:.1f}")
    chance_line(ax, t, s, label_y=top)
    ax.set_ylim(-0.6, top)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([MODEL_NAMES[m] for m in order], fontsize=13)
    ax.set_xlabel(s["score"], fontsize=10.5, labelpad=8)

    header(fig, s["case_title"][case], None, t)
    handles = [
        Line2D([], [], marker="o", ls="", ms=10, mfc=t["ink2"], mec=t["surface"], mew=1.5,
               label=s["accuracy"]),
        Line2D([], [], marker="D", ls="", ms=8.5, mfc=t["surface"], mec=t["ink2"], mew=2,
               label=s["f1"]),
        Line2D([], [], marker="s", ls="", ms=9, mfc=t["ml"], mec=t["ml"], label=s["ml"]),
        Line2D([], [], marker="s", ls="", ms=9, mfc=t["dl"], mec=t["dl"], label=s["dl"]),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=4,
               fontsize=10.5, handletextpad=0.3, columnspacing=1.3, labelcolor=t["ink2"])
    save(fig, out_dir, f"case{case}_accuracy_f1_dumbbell", formats)


def plot_roc(case, summary, rocs, t, s, out_dir, formats):
    """Mean ROC (best ML and best DL highlighted) and an AUC leaderboard."""
    idx = summary.set_index("model")
    ranked = summary.sort_values("auc_mean", ascending=False)["model"].tolist()
    best_ml = next(m for m in ranked if m in ML_MODELS)
    best_dl = next((m for m in ranked if m in DL_MODELS), None)
    highlight = [m for m in (best_ml, best_dl) if m is not None]
    n_units = int(summary["n_units"].max())

    fig = plt.figure(figsize=(14, 6.9))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.05], wspace=0.30,
                          left=0.06, right=0.90, top=0.80, bottom=0.10)
    ax = fig.add_subplot(gs[0, 0])
    lb = fig.add_subplot(gs[0, 1])

    # ── Left: curves ──
    ax.plot([0, 1], [0, 1], color=t["muted"], lw=1.1, zorder=1)
    ax.text(0.62, 0.55, s["chance"], color=t["muted"], fontsize=9.5, rotation=45,
            rotation_mode="anchor", ha="left", va="bottom")
    for model in ranked:
        if model in highlight:
            continue
        ax.plot(FPR_GRID, rocs[model]["mean"], color=t["faded"], lw=1.3, zorder=2)
    # One band only: two overlapping bands turn into an unreadable third colour,
    # and every model's AUC interval is on the leaderboard anyway.
    top = ranked[0]
    ax.fill_between(FPR_GRID, rocs[top]["lo"], rocs[top]["hi"], color=family_color(top, t),
                    alpha=0.13, lw=0, zorder=3)
    for model in highlight[::-1]:
        ax.plot(FPR_GRID, rocs[model]["mean"], color=family_color(model, t), lw=2.6,
                solid_capstyle="round", zorder=4)

    handles = []
    for model in highlight:
        row = idx.loc[model]
        handles.append(Line2D([], [], color=family_color(model, t), lw=2.6,
                              label=f"{MODEL_NAMES[model]}  ·  AUC {row['auc_mean']:.3f} "
                                    f"[{row['auc_ci_lo']:.2f}–{row['auc_ci_hi']:.2f}]"))
    handles.append(Line2D([], [], color=t["faded"], lw=1.6, label=s["others"]))
    ax.legend(handles=handles, loc="lower right", fontsize=10.5, handlelength=1.6,
              labelcolor=t["ink"], borderaxespad=0.2)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.005)
    ax.set_aspect("equal")
    ticks = [0, 0.25, 0.5, 0.75, 1.0]
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels([f"{v:.2f}" for v in ticks], fontsize=10)
    ax.set_yticklabels([f"{v:.2f}" for v in ticks], fontsize=10, color=t["muted"])
    ax.grid(True)
    ax.set_axisbelow(True)
    ax.set_xlabel(s["fpr"], fontsize=10.5, labelpad=8)
    ax.set_ylabel(s["tpr"], fontsize=10.5, labelpad=8)
    ax.spines["left"].set_color(t["axis"])
    ax.spines["bottom"].set_color(t["axis"])
    ax.set_title(s["roc_title"], loc="left", fontsize=13.5, fontweight="semibold",
                 color=t["ink"], pad=14)

    # ── Right: leaderboard ──
    order = ranked[::-1]
    tr = blended_transform_factory(lb.transAxes, lb.transData)
    for y, model in enumerate(order):
        row = idx.loc[model]
        c = family_color(model, t)
        lb.plot([0.5, row["auc_mean"]], [y, y], color=c, lw=2.2, alpha=0.35,
                solid_capstyle="round", zorder=2)
        lb.plot([row["auc_ci_lo"], row["auc_ci_hi"]], [y, y], color=c, lw=4.5, alpha=0.9,
                solid_capstyle="round", zorder=3)
        lb.scatter([row["auc_mean"]], [y], s=120, color=c, edgecolor=t["surface"], lw=2.2,
                   zorder=4)
        weight = "semibold" if model in highlight else "normal"
        lb.text(1.03, y + 0.1, f"{row['auc_mean']:.3f}", transform=tr, ha="left",
                va="center", fontsize=11.5, fontweight=weight, color=t["ink"], clip_on=False)
        lb.text(1.03, y - 0.24, f"[{row['auc_ci_lo']:.2f}–{row['auc_ci_hi']:.2f}]",
                transform=tr, ha="left", va="center", fontsize=9, color=t["muted"],
                clip_on=False)
    style_value_axis(lb, t, 0.4, 1.0, [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
                     lambda v: f"{v:.1f}")
    chance_line(lb, t, s, label_y=len(order) - 0.45)
    lb.set_ylim(-0.6, len(order) - 0.45)
    lb.set_yticks(range(len(order)))
    lb.set_yticklabels([MODEL_NAMES[m] for m in order], fontsize=11.5)
    for label, model in zip(lb.get_yticklabels(), order):
        if model in highlight:
            label.set_fontweight("semibold")
    lb.set_title(s["auc_rank"], loc="left", fontsize=13.5, fontweight="semibold",
                 color=t["ink"], pad=14)

    header(fig, s["case_title"][case],
           s["roc_sub"].format(unit=s["unit"][case], n=n_units), t)
    family_legend(fig, t, s, y=0.985)
    save(fig, out_dir, f"case{case}_roc", formats)


def plot_overview(summary, t, s, out_dir, formats):
    """Three heatmaps (accuracy, F1, AUC): rows = models, columns = cases."""
    cases = sorted(summary["case"].unique())
    order = (summary.groupby("model")["accuracy_mean"].mean()
             .sort_values(ascending=False).index.tolist())
    cmap = LinearSegmentedColormap.from_list("seq", t["ramp"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 0.55 * len(order) + 2.4),
                             gridspec_kw=dict(wspace=0.08))
    fig.subplots_adjust(left=0.09, right=0.995, top=0.74, bottom=0.04)

    for k, (ax, metric) in enumerate(zip(axes, ("accuracy", "f1", "auc"))):
        mat = (summary.pivot(index="model", columns="case", values=f"{metric}_mean")
               .reindex(index=order, columns=cases))
        vals = mat.to_numpy(dtype=float)
        vmin, vmax = np.nanmin(vals), np.nanmax(vals)
        ax.imshow(vals, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        # 2px surface gaps between cells.
        ax.set_xticks(np.arange(-0.5, len(cases), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(order), 1), minor=True)
        ax.grid(which="minor", color=t["surface"], linewidth=3)
        ax.tick_params(which="minor", length=0)
        best = np.nanargmax(vals, axis=0)
        for j in range(len(cases)):
            for i in range(len(order)):
                v = vals[i, j]
                if np.isnan(v):
                    continue
                shade = (v - vmin) / (vmax - vmin) if vmax > vmin else 0.5
                r, g, b = to_rgb(cmap(shade))
                lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
                txt = f"{100 * v:.1f}" if metric == "accuracy" else f"{v:.2f}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                        fontweight="semibold" if best[j] == i else "normal",
                        color="#0b0b0b" if lum > 0.45 else "#ffffff")
            ax.add_patch(plt.Rectangle((j - 0.47, best[j] - 0.45), 0.94, 0.9, fill=False,
                                       ec=t["ink"], lw=1.8, zorder=5))
        ax.set_xticks(range(len(cases)))
        ax.set_xticklabels([s["case_short"][c] for c in cases], fontsize=10.5)
        ax.xaxis.tick_top()
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([MODEL_NAMES[m] for m in order] if k == 0 else [], fontsize=11)
        ax.set_frame_on(False)
        title = s[metric] + (" (%)" if metric == "accuracy" else "")
        ax.set_title(title, loc="left", fontsize=13.5, fontweight="semibold",
                     color=t["ink"], pad=30)

    header(fig, s["overview"], s["overview_sub"], t, y=0.985)
    save(fig, out_dir, "overview_all_cases", formats)


# ═══════════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(description="Slide-ready Step 05 result figures")
    ap.add_argument("--results", type=Path, default=_SCRIPT_DIR / "results")
    ap.add_argument("--output", type=Path, default=_SCRIPT_DIR / "figures" / "presentation")
    ap.add_argument("--case", type=int, action="append", choices=CASES,
                    help="Case(s) to plot (repeatable). Default: all five.")
    ap.add_argument("--lang", choices=sorted(STRINGS), default="es")
    ap.add_argument("--theme", choices=sorted(THEMES), default="light")
    ap.add_argument("--formats", nargs="+", default=["png", "svg"],
                    choices=["png", "svg", "pdf"])
    args = ap.parse_args()

    t, s = THEMES[args.theme], STRINGS[args.lang]
    apply_style(t)
    cases = sorted(set(args.case or CASES))
    suffix = "" if args.theme == "light" else f"_{args.theme}"
    out_root = args.output if not suffix else args.output.with_name(args.output.name + suffix)

    summaries = []
    for case in cases:
        log.info(f"Case {case}")
        units, summary, rocs = score_case(args.results, case)
        if summary.empty:
            continue
        summaries.append(summary)
        case_dir = out_root / f"case{case}"
        plot_raincloud(case, units, summary, t, s, case_dir, args.formats)
        plot_dumbbell(case, summary, t, s, case_dir, args.formats)
        plot_roc(case, summary, rocs, t, s, case_dir, args.formats)

    if not summaries:
        log.error("No predictions found — nothing to plot.")
        return
    table = pd.concat(summaries, ignore_index=True)
    out_root.mkdir(parents=True, exist_ok=True)
    table.round(4).to_csv(out_root / "presentation_summary.csv", index=False)
    if len(cases) > 1:
        plot_overview(table, t, s, out_root, args.formats)

    best = table.loc[table.groupby("case")["auc_mean"].idxmax()]
    log.info("Best model per case (by mean AUC):")
    for _, r in best.iterrows():
        log.info(f"  case {r['case']}: {MODEL_NAMES[r['model']]:<14} "
                 f"acc {100 * r['accuracy_mean']:.1f}%  F1 {r['f1_mean']:.3f}  "
                 f"AUC {r['auc_mean']:.3f} [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}]")


if __name__ == "__main__":
    main()
