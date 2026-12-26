"""
plots.py — Publication-quality figures for ML classification results.
======================================================================
All figures follow Nature Scientific Data style guidelines:
  - Serif font (Palatino / Times), 9 pt base
  - Single-column width: 90 mm (3.54 in)
  - Double-column width: 190 mm (7.48 in)
  - 300 DPI minimum
  - Colourblind-safe palette (Okabe-Ito inspired)

Generated figures per case:
  1. model_comparison       — Accuracy & F1-macro bar chart with std error bars
  2. overfitting_diagnostic — Train vs test accuracy paired comparison
  3. confusion_matrices     — Aggregated normalised confusion matrix (one per model)
  4. per_class_f1           — Per-class F1 grouped by model
  5. per_subject_accuracy   — (Case 2 only) Per-subject dot plot

Optional (computationally expensive):
  6. learning_curves        — Train/test score vs training set size
"""

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

from config_models import (
    CLASS_NAMES, FIG_DPI, FIG_FORMAT, FIG_FONT_FAMILY,
    FIG_FONT_SIZE, FIG_SINGLE_COL_W, FIG_DOUBLE_COL_W,
    MODEL_COLORS, MODEL_LABELS, FIGURES_DIR, RESULTS_DIR,
)

log = logging.getLogger(__name__)


def _case_classes(case_num):
    """Return the sorted class keys and label dict for a given case."""
    return sorted(CLASS_NAMES.keys()), dict(CLASS_NAMES)


# ═══════════════════════════════════════════════════════════════════════════
# Global matplotlib style
# ═══════════════════════════════════════════════════════════════════════════

def _apply_style():
    """Set publication-quality matplotlib defaults."""
    plt.rcParams.update({
        "font.family":       FIG_FONT_FAMILY,
        "font.size":         FIG_FONT_SIZE,
        "axes.titlesize":    FIG_FONT_SIZE + 1,
        "axes.labelsize":    FIG_FONT_SIZE,
        "xtick.labelsize":   FIG_FONT_SIZE - 1,
        "ytick.labelsize":   FIG_FONT_SIZE - 1,
        "legend.fontsize":   FIG_FONT_SIZE - 1,
        "figure.dpi":        FIG_DPI,
        "savefig.dpi":       FIG_DPI,
        "savefig.bbox":      "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "axes.linewidth":    0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size":  3,
        "ytick.major.size":  3,
        "lines.linewidth":   1.0,
        "grid.linewidth":    0.4,
        "grid.alpha":        0.3,
        "legend.frameon":    False,
    })


def _save(fig, fig_dir, name, case_num):
    """Save figure in both PDF and PNG."""
    fig_dir = Path(fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    stem = f"case{case_num}_{name}"
    for fmt in [FIG_FORMAT, "png"]:
        path = fig_dir / f"{stem}.{fmt}"
        fig.savefig(path)
    plt.close(fig)
    log.info(f"    Saved: {stem}.{{{FIG_FORMAT},png}}")


def _color(m):
    return MODEL_COLORS.get(m, "#888888")

def _label(m):
    return MODEL_LABELS.get(m, m)


# ═══════════════════════════════════════════════════════════════════════════
# 1. Model comparison bar chart
# ═══════════════════════════════════════════════════════════════════════════

# Same sans face and chrome as plot_presentation.py.  The metric hues are a
# validated pair (violet/aqua, normal-vision dE 36) chosen to stay clear of
# the blue/orange that the slide figures use for ML vs DL.
_SANS = ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"]
_INK, _INK2, _MUTED = "#0b0b0b", "#52514e", "#898781"
_GRID, _AXIS = "#e1e0d9", "#c3c2b7"
_METRIC_STYLE = [("accuracy", "Accuracy", "#4a3aa7"),
                 ("f1_macro", "F1-macro", "#1baf7a")]
_CASE_SUBTITLES = {
    1: "Within-subject, within-session",
    2: "Within-subject, cross-session",
    3: "Cross-subject (LOSO), within-session",
    4: "Cross-subject (LOSO), cross-session",
    5: "Cross-subject (LOSO), sessions combined",
}
_TICK_NAMES = {"rf": "Random\nForest", "nb": "Naive\nBayes", "svm": "SVM\n(RBF)",
               "eegnet": "EEGNet", "lr": "Logistic\nRegression"}


def plot_model_comparison(all_metrics, models, case_num, fig_dir):
    """Grouped bars: accuracy and F1-macro per model, mean +/- 1 SD over folds.

    Models are ordered by mean accuracy.  The exact means sit in a two-row
    table under the axis rather than on the bars, where the error bars would
    run through them.
    """
    class_keys, _ = _case_classes(case_num)
    chance = 1.0 / len(class_keys)
    models = [m for m in models if (all_metrics["model"] == m).any()]
    stats = (all_metrics[all_metrics["model"].isin(models)]
             .groupby("model")[[k for k, _, _ in _METRIC_STYLE]]
             .agg(["mean", "std"]))
    order = stats[("accuracy", "mean")].sort_values(ascending=False).index.tolist()
    n_folds = int(all_metrics.groupby("model")["fold_id"].nunique().max())

    style = {
        "font.family": "sans-serif", "font.sans-serif": _SANS,
        "font.size": 9, "text.color": _INK,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.spines.left": False, "axes.edgecolor": _AXIS, "axes.linewidth": 0.8,
        "xtick.major.size": 0, "ytick.major.size": 0,
        "xtick.color": _INK, "ytick.color": _MUTED,
        "figure.dpi": FIG_DPI, "savefig.dpi": FIG_DPI,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.08,
        "legend.frameon": False, "svg.fonttype": "none",
    }
    with plt.rc_context(style):
        fig, ax = plt.subplots(figsize=(FIG_DOUBLE_COL_W, 3.9))
        fig.subplots_adjust(left=0.10, right=0.97, top=0.80, bottom=0.30)
        x = np.arange(len(order))
        bar_w = 0.36

        for j, (key, label, color) in enumerate(_METRIC_STYLE):
            means = stats.loc[order, (key, "mean")].to_numpy()
            sds = stats.loc[order, (key, "std")].to_numpy()
            # SD whiskers are clipped to the score range; the raw SD is
            # symmetric and would otherwise run past 1.0 in Case 1.
            err = np.vstack([np.minimum(sds, means), np.minimum(sds, 1 - means)])
            offset = (j - 0.5) * bar_w
            ax.bar(x + offset, means, bar_w, color=color, edgecolor="white",
                   linewidth=1.2, label=label, zorder=2)
            ax.errorbar(x + offset, means, yerr=err, fmt="none", ecolor=_INK2,
                        elinewidth=0.9, capsize=2.2, capthick=0.9, zorder=3)

        ax.axhline(chance, color=_MUTED, lw=0.9, zorder=1, label="Chance")

        ax.set_xlim(-0.6, len(order) - 0.4)
        ax.set_ylim(0, 1.0)
        ax.set_yticks(np.arange(0, 1.01, 0.2))
        ax.set_yticklabels([f"{v:.1f}" for v in np.arange(0, 1.01, 0.2)], fontsize=8)
        ax.yaxis.grid(True, color=_GRID, linewidth=0.7)
        ax.set_axisbelow(True)
        ax.set_ylabel("Score", color=_INK2, fontsize=8.5, labelpad=6)
        ax.set_xticks(x)
        ax.set_xticklabels([_TICK_NAMES.get(m, _label(m)) for m in order], fontsize=8.5,
                           linespacing=1.05)
        ax.tick_params(axis="x", pad=5)

        # Value table under the model names.
        tr = ax.get_xaxis_transform()
        for r, (key, label, color) in enumerate(_METRIC_STYLE):
            y_row = -0.25 - r * 0.085
            ax.plot([-0.62 - 0.52], [y_row], marker="s", ms=5.5, color=color,
                    transform=tr, clip_on=False)
            ax.text(-0.62 - 0.42, y_row, label, transform=tr, ha="left", va="center",
                    fontsize=7.5, color=_INK2, clip_on=False)
            for i, m in enumerate(order):
                ax.text(i, y_row, f"{stats.loc[m, (key, 'mean')]:.3f}", transform=tr,
                        ha="center", va="center", fontsize=8,
                        fontweight="semibold" if r == 0 else "normal",
                        color=_INK if r == 0 else _INK2, clip_on=False)

        fig.text(0.012, 0.975, f"Case {case_num} — Model performance", fontsize=12,
                 fontweight="semibold", color=_INK, ha="left", va="top")
        fig.text(0.012, 0.905,
                 f"{_CASE_SUBTITLES.get(case_num, '')}  ·  mean ± 1 SD over "
                 f"{n_folds} test folds", fontsize=8.5, color=_INK2, ha="left", va="top")
        fig.legend(loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=3, fontsize=8.5,
                   handlelength=1.0, handleheight=0.8, columnspacing=1.2,
                   labelcolor=_INK2)

        _save(fig, fig_dir, "model_comparison", case_num)


# ═══════════════════════════════════════════════════════════════════════════
# 2. Overfitting diagnostic
# ═══════════════════════════════════════════════════════════════════════════

def plot_overfitting_diagnostic(all_metrics, models, case_num, fig_dir):
    """Paired train vs test accuracy: box + strip plot per model."""
    _apply_style()

    class_keys, _ = _case_classes(case_num)
    chance = 1.0 / len(class_keys)

    fig, ax = plt.subplots(
        figsize=(FIG_DOUBLE_COL_W * 0.65, FIG_SINGLE_COL_W * 0.85),
    )

    positions = []
    tick_labels = []
    bp_data_train = []
    bp_data_test = []

    for i, m in enumerate(models):
        mdf = all_metrics[all_metrics["model"] == m]
        center = i * 3
        positions.append(center)
        tick_labels.append(_label(m))
        bp_data_train.append(mdf["train_accuracy"].values)
        bp_data_test.append(mdf["accuracy"].values)

    pos_arr = np.array(positions)

    # Boxplots
    bp_kw = dict(
        widths=0.6, patch_artist=True, showfliers=False,
        medianprops=dict(color="black", linewidth=0.8),
        whiskerprops=dict(linewidth=0.6),
        capprops=dict(linewidth=0.6),
        boxprops=dict(linewidth=0.5),
    )

    bp_train = ax.boxplot(
        bp_data_train, positions=pos_arr - 0.4, **bp_kw,
    )
    bp_test = ax.boxplot(
        bp_data_test, positions=pos_arr + 0.4, **bp_kw,
    )

    # Colour the boxes
    for i, m in enumerate(models):
        c = _color(m)
        bp_train["boxes"][i].set_facecolor(c)
        bp_train["boxes"][i].set_alpha(0.35)
        bp_test["boxes"][i].set_facecolor(c)
        bp_test["boxes"][i].set_alpha(0.75)

    # Jittered individual points
    rng = np.random.default_rng(42)
    for i, m in enumerate(models):
        n = len(bp_data_train[i])
        jitter = rng.uniform(-0.12, 0.12, n)
        ax.scatter(
            np.full(n, positions[i] - 0.4) + jitter,
            bp_data_train[i], s=6, alpha=0.4, color=_color(m),
            edgecolors="none", zorder=3,
        )
        ax.scatter(
            np.full(n, positions[i] + 0.4) + jitter,
            bp_data_test[i], s=6, alpha=0.4, color=_color(m),
            edgecolors="none", zorder=3,
        )

    ax.set_xticks(pos_arr)
    ax.set_xticklabels(tick_labels, rotation=20, ha="right")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.axhline(chance, color="#999999", ls="--", lw=0.5, zorder=0)

    # Legend patches
    from matplotlib.patches import Patch
    ax.legend(
        handles=[Patch(facecolor="#888888", alpha=0.35, label="Train"),
                 Patch(facecolor="#888888", alpha=0.75, label="Test")],
        loc="upper right", fontsize=FIG_FONT_SIZE - 2,
    )
    ax.set_title(f"Case {case_num} — Overfitting Diagnostic (Train vs Test)")

    fig.tight_layout()
    _save(fig, fig_dir, "overfitting_diagnostic", case_num)


# ═══════════════════════════════════════════════════════════════════════════
# 3. Confusion matrices (aggregated, normalised)
# ═══════════════════════════════════════════════════════════════════════════

def plot_confusion_matrices(all_results, models, case_num, fig_dir):
    """One normalised confusion matrix per model, arranged in a row."""
    _apply_style()

    class_keys, class_names = _case_classes(case_num)
    n_cls = len(class_keys)
    class_labels = [class_names[c] for c in class_keys]

    n_models = len(models)

    fig, axes = plt.subplots(
        1, n_models,
        figsize=(FIG_DOUBLE_COL_W, FIG_DOUBLE_COL_W / n_models * 0.85),
        squeeze=False,
    )
    axes = axes[0]

    for idx, m in enumerate(models):
        m_results = [r for r in all_results if r["model"] == m]
        cm_sum = np.zeros((n_cls, n_cls), dtype=float)
        for r in m_results:
            cm_fold = np.array(r["confusion_matrix"])
            if cm_fold.shape == (n_cls, n_cls):
                cm_sum += cm_fold

        row_sums = cm_sum.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        cm_norm = cm_sum / row_sums

        ax = axes[idx]
        im = ax.imshow(cm_norm, vmin=0, vmax=1, cmap="Blues", aspect="equal")

        for i in range(n_cls):
            for j in range(n_cls):
                val = cm_norm[i, j]
                color = "white" if val > 0.6 else "black"
                ax.text(j, i, f"{val:.2f}",
                        ha="center", va="center", fontsize=FIG_FONT_SIZE - 1,
                        color=color)

        ax.set_xticks(range(n_cls))
        ax.set_yticks(range(n_cls))
        ax.set_xticklabels(class_labels, rotation=45, ha="right")
        if idx == 0:
            ax.set_yticklabels(class_labels)
            ax.set_ylabel("True label")
        else:
            ax.set_yticklabels([])
        ax.set_xlabel("Predicted")
        ax.set_title(_label(m), fontsize=FIG_FONT_SIZE, pad=4)

    fig.suptitle(
        f"Case {case_num} — Normalised Confusion Matrices",
        fontsize=FIG_FONT_SIZE + 1, y=1.02,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, fig_dir, "confusion_matrices", case_num)


# ═══════════════════════════════════════════════════════════════════════════
# 4. Per-class F1
# ═══════════════════════════════════════════════════════════════════════════

def plot_per_class_f1(all_metrics, models, case_num, fig_dir):
    """Grouped bar chart: F1 per class per model."""
    _apply_style()

    class_keys, class_names = _case_classes(case_num)
    class_labels = [class_names[c] for c in class_keys]
    chance = 1.0 / len(class_keys)

    n_cls = len(class_keys)
    n_models = len(models)
    x = np.arange(n_cls)
    w = 0.8 / n_models

    fig, ax = plt.subplots(
        figsize=(FIG_SINGLE_COL_W, FIG_SINGLE_COL_W * 0.75),
    )

    for j, m in enumerate(models):
        mdf = all_metrics[all_metrics["model"] == m]
        means, stds = [], []
        for cls in class_keys:
            col = f"f1_class{cls}"
            if col in mdf.columns:
                means.append(mdf[col].mean())
                stds.append(mdf[col].std())
            else:
                means.append(0)
                stds.append(0)

        offset = (j - (n_models - 1) / 2) * w
        ax.bar(
            x + offset, means, w, yerr=stds,
            color=_color(m), alpha=0.8, capsize=2,
            edgecolor="white", linewidth=0.3,
            label=_label(m),
            error_kw={"linewidth": 0.5, "capthick": 0.5},
        )

    ax.set_xticks(x)
    ax.set_xticklabels(class_labels)
    ax.set_ylabel("F1 Score")
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_locator(mticker.MultipleLocator(0.1))
    ax.axhline(chance, color="#999999", ls="--", lw=0.5, zorder=0)
    ax.legend(ncol=2, loc="upper right", fontsize=FIG_FONT_SIZE - 2)
    ax.set_title(f"Case {case_num} — Per-class F1")

    fig.tight_layout()
    _save(fig, fig_dir, "per_class_f1", case_num)


# ═══════════════════════════════════════════════════════════════════════════
# 5. Per-subject accuracy (Case 2)
# ═══════════════════════════════════════════════════════════════════════════

def plot_per_subject_accuracy(all_metrics, models, case_num, fig_dir):
    """Dot plot: accuracy per subject, coloured by model (Case 2 only).

    Also shows a heatmap variant for compact comparison.
    """
    _apply_style()

    if "sub" not in all_metrics.columns:
        log.warning("    No 'sub' column — skipping per-subject plot")
        return

    subs = sorted(all_metrics["sub"].unique())
    n_subs = len(subs)
    n_models = len(models)

    # ── Heatmap version ──
    mat = np.full((n_models, n_subs), np.nan)
    for i, m in enumerate(models):
        for j, s in enumerate(subs):
            vals = all_metrics[(all_metrics["model"] == m) &
                               (all_metrics["sub"] == s)]["accuracy"]
            if len(vals):
                mat[i, j] = vals.values[0]

    fig, ax = plt.subplots(
        figsize=(FIG_DOUBLE_COL_W, FIG_DOUBLE_COL_W * 0.32),
    )
    im = ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1)

    # Annotate
    for i in range(n_models):
        for j in range(n_subs):
            val = mat[i, j]
            if not np.isnan(val):
                color = "white" if val < 0.35 or val > 0.85 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=FIG_FONT_SIZE - 2.5, color=color)

    ax.set_xticks(range(n_subs))
    ax.set_xticklabels([f"{s}" for s in subs],
                        rotation=90, fontsize=FIG_FONT_SIZE - 2)
    ax.set_yticks(range(n_models))
    ax.set_yticklabels([_label(m) for m in models])
    ax.set_xlabel("Subject")
    ax.set_title(f"Case {case_num} — Per-subject Accuracy (neutral → ecological)")

    cbar = fig.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("Accuracy", fontsize=FIG_FONT_SIZE - 1)

    fig.tight_layout()
    _save(fig, fig_dir, "per_subject_accuracy", case_num)


# ═══════════════════════════════════════════════════════════════════════════
# 6. Learning curves (optional, computationally expensive)
# ═══════════════════════════════════════════════════════════════════════════

def plot_learning_curves(df, feature_cols, models, case_num, fig_dir):
    """Train/test score vs training set size using sklearn learning_curve.

    Only applicable to ML models (sklearn pipelines). DL models
    (attention, eegnet, bigru) are skipped.
    """
    from sklearn.model_selection import learning_curve, StratifiedKFold
    from config_models import LABEL_COL, RANDOM_SEED, ML_MODELS

    ml_models = [m for m in models if m in ML_MODELS]
    if not ml_models:
        log.info("    No ML models — skipping learning curves")
        return

    _apply_style()

    class_keys, _ = _case_classes(case_num)
    chance = 1.0 / len(class_keys)

    X = df[feature_cols].values.astype(float)
    y = df[LABEL_COL].values.astype(int)

    from sklearn.impute import SimpleImputer
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(X)
    X = np.nan_to_num(X, nan=0.0)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    train_sizes_frac = np.linspace(0.2, 1.0, 6)

    n_models = len(ml_models)
    ncols = min(3, n_models)
    nrows = (n_models + ncols - 1) // ncols

    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(FIG_DOUBLE_COL_W, FIG_SINGLE_COL_W * nrows * 0.85),
        squeeze=False, sharex=True, sharey=True,
    )

    for idx, m in enumerate(ml_models):
        from train_evaluate import build_pipeline
        pipe = build_pipeline(m)
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        try:
            train_sizes_abs, train_scores, test_scores = learning_curve(
                pipe, X, y, cv=cv,
                train_sizes=train_sizes_frac,
                scoring="f1_macro",
                n_jobs=-1,
                random_state=RANDOM_SEED,
            )

            train_mean = train_scores.mean(axis=1)
            train_std = train_scores.std(axis=1)
            test_mean = test_scores.mean(axis=1)
            test_std = test_scores.std(axis=1)

            c = _color(m)
            ax.fill_between(train_sizes_abs, train_mean - train_std,
                            train_mean + train_std, alpha=0.15, color=c)
            ax.fill_between(train_sizes_abs, test_mean - test_std,
                            test_mean + test_std, alpha=0.15, color=c)
            ax.plot(train_sizes_abs, train_mean, "o-", color=c,
                    markersize=3, label="Train", alpha=0.7)
            ax.plot(train_sizes_abs, test_mean, "s--", color=c,
                    markersize=3, label="Test")

        except Exception as e:
            ax.text(0.5, 0.5, f"Error:\n{e}", transform=ax.transAxes,
                    ha="center", va="center", fontsize=FIG_FONT_SIZE - 2)

        ax.set_title(_label(m), fontsize=FIG_FONT_SIZE)
        ax.set_ylim(0, 1.05)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.2))
        ax.axhline(chance, color="#999999", ls="--", lw=0.5, zorder=0)
        if row == nrows - 1:
            ax.set_xlabel("Training samples")
        if col == 0:
            ax.set_ylabel("F1-macro")
        if idx == 0:
            ax.legend(fontsize=FIG_FONT_SIZE - 2)

    for idx in range(n_models, nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(
        f"Case {case_num} — Learning Curves",
        fontsize=FIG_FONT_SIZE + 1, y=1.01,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    _save(fig, fig_dir, "learning_curves", case_num)


# ═══════════════════════════════════════════════════════════════════════════
# Master entry point
# ═══════════════════════════════════════════════════════════════════════════

def generate_all_plots(all_results, all_metrics_df, models, case_num,
                       output_root, df=None, feature_cols=None,
                       learning_curves=False):
    """Generate all relevant figures for a given case.

    Parameters
    ----------
    all_results : list[dict]
        Raw fold results (includes confusion_matrix).
    all_metrics_df : pd.DataFrame
        Concatenated fold_metrics for all models in this case.
    models : list[str]
        Model names in display order.
    case_num : int
    output_root : Path
    df : DataFrame (optional)
        Needed for learning curves only.
    feature_cols : list[str] (optional)
    learning_curves : bool
        If True, also generate (slow) learning curves.
    """
    fig_dir = Path(output_root) / FIGURES_DIR / f"case{case_num}"

    log.info(f"  Generating figures → {fig_dir}/")

    plot_model_comparison(all_metrics_df, models, case_num, fig_dir)
    plot_overfitting_diagnostic(all_metrics_df, models, case_num, fig_dir)
    plot_confusion_matrices(all_results, models, case_num, fig_dir)
    plot_per_class_f1(all_metrics_df, models, case_num, fig_dir)

    if case_num == 2:
        plot_per_subject_accuracy(all_metrics_df, models, case_num, fig_dir)

    if learning_curves and df is not None and feature_cols is not None:
        log.info("    Computing learning curves (this may take a while)...")
        plot_learning_curves(df, feature_cols, models, case_num, fig_dir)


# ═══════════════════════════════════════════════════════════════════════════
# Standalone re-rendering
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    # Redraws the model-comparison figure from the saved fold metrics, so a
    # style change does not need a retraining run.  The other figures need
    # confusion matrices that only exist in memory during training.
    import argparse

    from config_models import CASE_MODELS

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    ap = argparse.ArgumentParser(description="Re-render model_comparison figures")
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    ap.add_argument("--case", type=int, action="append", choices=[1, 2, 3, 4, 5])
    args = ap.parse_args()

    for case in args.case or [1, 2, 3, 4, 5]:
        result_dir = args.output / RESULTS_DIR / f"case{case}"
        frames = []
        for m in CASE_MODELS[case]:
            path = result_dir / f"{m}_fold_metrics.csv"
            if path.exists():
                frames.append(pd.read_csv(path).assign(model=m))
        if not frames:
            log.warning(f"case {case}: no fold metrics in {result_dir}")
            continue
        plot_model_comparison(pd.concat(frames, ignore_index=True), CASE_MODELS[case],
                              case, args.output / FIGURES_DIR / f"case{case}")
