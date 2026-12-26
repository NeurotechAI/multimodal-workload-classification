#!/usr/bin/env python3
"""
statistical_comparison.py — Statistical tests for model comparison.
====================================================================
Applies Friedman test + Nemenyi post-hoc for comparing classifiers
across subjects, following Demšar (2006) guidelines, plus pairwise
Wilcoxon signed-rank tests with Holm correction.

Unit of analysis
----------------
Every test is paired **by subject**.  Scores are read from
``subject_level_scores.csv`` (written by ``analysis_aggregate.py``),
where each subject's held-out predictions were pooled before the metric
was computed.  That matters most in Case 1, where an individual fold
holds only 3-4 blocks and its per-fold metric is too coarse to average
meaningfully.  When that file is absent the script falls back to
averaging the per-fold metrics and says so.

Cross-case comparison
---------------------
``--cross_case 1 3`` additionally runs a paired Wilcoxon between two
cases for each model.  Read it as descriptive only: Case 1 trains on
6-7 blocks from the subject itself while Case 3 trains on ~210 blocks
from 21 other subjects, so the two differ in personalisation *and* in
training-set size at once.  A significant difference does not isolate
either factor.

Outputs per case and metric:
  {case}_{metric}_friedman/nemenyi/wilcoxon_holm.tsv
  {case}_per_subject_scores.tsv        Scores used for the tests
  fig_{case}_{metric}_model_comparison_stats.png|svg

Usage:
  python statistical_comparison.py --results_dir results \
      --output_dir results/statistics --metrics f1_macro auc_roc \
      --cross_case 1 3
"""

import argparse
import logging
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ALL_MODELS = ["attention", "eegnet", "bigru", "rf", "svm", "xgb", "knn", "nb", "lr"]
MODEL_DISPLAY = {
    "attention": "Attention", "eegnet": "EEGNet-adapted", "bigru": "BiGRU",
    "rf": "Random Forest", "svm": "SVM (RBF)", "xgb": "XGBoost",
    "knn": "KNN", "nb": "Naive Bayes", "lr": "Logistic Regression",
}
DEFAULT_METRICS = ["f1_macro", "auc_roc"]
METRIC_DISPLAY = {
    "accuracy": "Accuracy", "balanced_accuracy": "Balanced accuracy",
    "f1_macro": "F1-macro", "auc_roc": "AUC-ROC",
    "cohen_kappa": "Cohen's kappa",
}
POOLED_SCORES_FILE = "subject_level_scores.csv"

DPI = 300
FIG_WIDTH_SINGLE = 90 / 25.4
FIG_WIDTH_DOUBLE = 190 / 25.4

CASE_LABELS = {
    "case1": "Case 1: Within-subject, within-session",
    "case2": "Case 2: Within-subject, cross-session",
    "case3": "Case 3: Cross-subject, within-session (LOSO)",
    "case4": "Case 4: Cross-subject, cross-session (LOSO)",
    "case5": "Case 5: Cross-subject, combined (LOSO)",
}


def setup_plot_style():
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


def load_model_scores(results_dir, case_name, model_name):
    """Load fold metrics for a model, handling ordinal→bigru name mapping."""
    case_dir = Path(results_dir) / case_name

    # Try canonical name first, then legacy "ordinal"
    candidates = [f"{model_name}_fold_metrics.csv"]
    if model_name == "bigru":
        candidates.append("ordinal_fold_metrics.csv")

    for fname in candidates:
        path = case_dir / fname
        if path.exists():
            df = pd.read_csv(path)
            df["model"] = model_name
            return df

    return None


def load_pooled_subject_scores(results_dir):
    """Per-subject scores computed on pooled predictions, if available.

    This is the preferred source: the metric was computed once on all of
    a subject's held-out blocks rather than averaged over folds that hold
    only a handful of blocks each.
    """
    path = Path(results_dir) / POOLED_SCORES_FILE
    if not path.exists():
        return None
    df = pd.read_csv(path, dtype={"subject": str})
    df["subject"] = df["subject"].str.zfill(2)
    return df


def aggregate_per_subject(df, case_name, metric):
    """Fallback: average the per-fold metrics of each subject.

    Only used when pooled per-subject scores are unavailable.
    """
    sub_col = None
    if "left_out_sub" in df.columns:
        sub_col = "left_out_sub"
    elif "sub" in df.columns:
        sub_col = "sub"

    if sub_col is None:
        log.warning("  No subject column found, using fold_id as key")
        df["_subject"] = df["fold_id"]
    else:
        df["_subject"] = df[sub_col].astype(str).str.zfill(2)

    agg = df.groupby("_subject")[metric].mean().reset_index()
    agg.columns = ["subject", metric]
    return agg


def nemenyi_critical_distance(k, n, alpha=0.05):
    """Compute Nemenyi critical distance.

    CD = q_alpha * sqrt(k * (k + 1) / (6 * n))

    q_alpha values from the Studentized Range table for Nemenyi test.
    """
    # q_alpha values for k classifiers at alpha=0.05
    # Source: Demšar (2006), Table 5
    q_table = {
        2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728,
        6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
    }
    q = q_table.get(k)
    if q is None:
        from scipy.stats import studentized_range
        q = studentized_range.ppf(1 - alpha, k, np.inf)

    cd = q * np.sqrt(k * (k + 1) / (6.0 * n))
    return cd


def friedman_test(scores_dict):
    """Run Friedman test on aligned score arrays.

    Parameters
    ----------
    scores_dict : dict[str, np.ndarray]
        model_name -> array of scores (one per subject, aligned)

    Returns
    -------
    chi2 : float
    p_value : float
    effect_size : float (Kendall's W)
    """
    models = sorted(scores_dict.keys())
    k = len(models)
    arrays = [scores_dict[m] for m in models]
    n = len(arrays[0])

    chi2, p = stats.friedmanchisquare(*arrays)

    # Kendall's W = chi2 / (n * (k - 1))
    w = chi2 / (n * (k - 1)) if n * (k - 1) > 0 else 0.0

    return chi2, p, w


def nemenyi_posthoc(scores_dict, alpha=0.05):
    """Nemenyi post-hoc pairwise comparison.

    Returns DataFrame with pairs, mean rank difference, CD, significant.
    """
    models = sorted(scores_dict.keys())
    k = len(models)
    n = len(scores_dict[models[0]])

    # Compute ranks per subject (across models)
    data = np.column_stack([scores_dict[m] for m in models])
    # Higher is better → rank ascending (rank 1 = worst) then invert
    ranks = np.zeros_like(data)
    for i in range(n):
        ranks[i] = stats.rankdata(-data[i])  # rank 1 = best

    mean_ranks = ranks.mean(axis=0)
    rank_map = {m: mean_ranks[j] for j, m in enumerate(models)}

    cd = nemenyi_critical_distance(k, n, alpha)

    rows = []
    for m1, m2 in itertools.combinations(models, 2):
        diff = abs(rank_map[m1] - rank_map[m2])
        rows.append({
            "model_1": m1,
            "model_2": m2,
            "mean_rank_1": round(rank_map[m1], 3),
            "mean_rank_2": round(rank_map[m2], 3),
            "rank_diff": round(diff, 3),
            "critical_distance": round(cd, 3),
            "significant": diff > cd,
        })

    return pd.DataFrame(rows), rank_map, cd


def wilcoxon_pairwise(scores_dict, alpha=0.05):
    """Wilcoxon signed-rank pairwise tests with Holm correction.

    Fallback when Friedman is significant but we want exact p-values.
    """
    models = sorted(scores_dict.keys())
    rows = []
    p_values = []

    for m1, m2 in itertools.combinations(models, 2):
        d = scores_dict[m1] - scores_dict[m2]
        if np.all(d == 0):
            stat, p = 0.0, 1.0
        else:
            stat, p = stats.wilcoxon(scores_dict[m1], scores_dict[m2],
                                      alternative="two-sided")
        # Cliff's delta (effect size)
        n = len(d)
        dominance = sum(1 for x in d if x > 0) - sum(1 for x in d if x < 0)
        cliffs_d = dominance / n if n > 0 else 0.0

        rows.append({
            "model_1": m1,
            "model_2": m2,
            "wilcoxon_stat": round(stat, 4),
            "p_value_raw": round(p, 6),
            "cliffs_delta": round(cliffs_d, 4),
        })
        p_values.append(p)

    result = pd.DataFrame(rows)

    # Holm correction
    n_tests = len(p_values)
    sorted_idx = np.argsort(p_values)
    p_adjusted = np.ones(n_tests)
    for rank, idx in enumerate(sorted_idx):
        p_adjusted[idx] = min(1.0, p_values[idx] * (n_tests - rank))
    # Enforce monotonicity
    for i in range(1, n_tests):
        idx = sorted_idx[i]
        prev_idx = sorted_idx[i - 1]
        p_adjusted[idx] = max(p_adjusted[idx], p_adjusted[prev_idx])

    result["p_value_holm"] = np.round(p_adjusted, 6)
    result["significant_holm"] = p_adjusted < alpha

    return result


def plot_comparison(scores_dict, case_name, case_label, friedman_p,
                    nemenyi_df, output_dir, metric):
    """Box + strip plot with significance annotations."""
    models = sorted(scores_dict.keys())

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_SINGLE, 2.8))

    colors = {
        "attention": "#332288", "eegnet": "#009E73", "bigru": "#E69F00",
        "rf": "#D55E00", "svm": "#0072B2",
    }
    positions = list(range(len(models)))

    for i, model in enumerate(models):
        scores = scores_dict[model]
        bp = ax.boxplot([scores], positions=[i], widths=0.45,
                        patch_artist=True, showfliers=False,
                        boxprops=dict(facecolor=colors.get(model, "#999"),
                                      alpha=0.3, edgecolor=colors.get(model, "#999")),
                        medianprops=dict(color=colors.get(model, "#999"),
                                         linewidth=1.5),
                        whiskerprops=dict(color=colors.get(model, "#999")),
                        capprops=dict(color=colors.get(model, "#999")))

        jitter = np.random.default_rng(42).uniform(-0.12, 0.12, len(scores))
        ax.scatter(np.full_like(scores, i) + jitter, scores,
                   color=colors.get(model, "#999"), s=14, alpha=0.6,
                   edgecolors="white", linewidths=0.3, zorder=3)

    ax.set_xticks(positions)
    ax.set_xticklabels([MODEL_DISPLAY.get(m, m) for m in models])
    ax.set_ylabel(f"{METRIC_DISPLAY.get(metric, metric)} (per subject)")
    ax.axhline(y=0.5, color="#CCCCCC", linestyle=":", linewidth=0.6)

    # Add significance bars from Nemenyi
    if nemenyi_df is not None:
        sig_pairs = nemenyi_df[nemenyi_df["significant"]]
        y_max = max(max(scores_dict[m]) for m in models)
        y_offset = y_max + 0.04
        for _, pair in sig_pairs.iterrows():
            i1 = models.index(pair["model_1"])
            i2 = models.index(pair["model_2"])
            ax.plot([i1, i1, i2, i2], [y_offset, y_offset + 0.02,
                     y_offset + 0.02, y_offset],
                    color="#333333", linewidth=0.8)
            ax.text((i1 + i2) / 2, y_offset + 0.025, "*",
                    ha="center", fontsize=9, fontweight="bold", color="#333333")
            y_offset += 0.06

    p_str = f"p = {friedman_p:.4f}" if friedman_p >= 0.0001 else f"p < 0.0001"
    sig_label = "**" if friedman_p < 0.01 else "*" if friedman_p < 0.05 else "n.s."
    ax.set_title(f"{case_name.replace('case', 'Case ')}: Friedman {p_str} {sig_label}",
                 fontsize=8, fontweight="bold", loc="left")

    fig.tight_layout()
    stem = f"fig_{case_name}_{metric}_model_comparison_stats"
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output_dir / f"{stem}.{ext}", dpi=DPI, format=ext)
    plt.close(fig)


def collect_subject_scores(results_dir, case_name, metric, pooled):
    """model -> Series of per-subject scores, from pooled data if possible."""
    case_num = int(case_name.replace("case", ""))

    if pooled is not None:
        sub = pooled[pooled["case"] == case_num]
        if not sub.empty and metric in sub.columns:
            out = {}
            for model, grp in sub.groupby("model"):
                series = grp.set_index("subject")[metric].dropna()
                if not series.empty:
                    out[model] = series
            if len(out) >= 2:
                log.info("  Using pooled per-subject scores (%d models)",
                         len(out))
                return out, "pooled"

    log.warning("  Pooled per-subject scores unavailable for %s/%s — "
                "falling back to averaging per-fold metrics", case_name,
                metric)
    out = {}
    for model in ALL_MODELS:
        df = load_model_scores(results_dir, case_name, model)
        if df is None or metric not in df.columns:
            continue
        agg = aggregate_per_subject(df, case_name, metric)
        series = agg.set_index("subject")[metric].dropna()
        if not series.empty:
            out[model] = series
    return out, "fold-mean"


def run_case(results_dir, case_name, output_dir, metric="f1_macro",
             pooled=None):
    """Run statistical comparison for one case and one metric."""
    log.info("=" * 60)
    log.info("  %s  [%s]", CASE_LABELS.get(case_name, case_name), metric)
    log.info("=" * 60)

    subject_scores, source = collect_subject_scores(
        results_dir, case_name, metric, pooled)

    if len(subject_scores) < 2:
        log.warning("  Need at least 2 models, found %d. Skipping.",
                    len(subject_scores))
        return None

    # Align on common subjects
    common_subjects = sorted(
        set.intersection(*[set(s.index) for s in subject_scores.values()])
    )
    log.info("  Common subjects: %d", len(common_subjects))

    if len(common_subjects) < 5:
        log.warning("  Too few subjects (%d) for reliable statistical tests.",
                     len(common_subjects))

    aligned = {m: subject_scores[m].loc[common_subjects].values
               for m in subject_scores}

    # Save per-subject scores
    scores_df = pd.DataFrame({"subject": common_subjects})
    for model in sorted(aligned.keys()):
        scores_df[f"{metric}_{model}"] = aligned[model]
    scores_df.to_csv(
        output_dir / f"{case_name}_{metric}_per_subject_scores.tsv",
        sep="\t", index=False)

    # Descriptive stats
    for model in sorted(aligned.keys()):
        vals = aligned[model]
        log.info("  %s: %.3f ± %.3f  (median=%.3f)",
                 MODEL_DISPLAY.get(model, model),
                 vals.mean(), vals.std(), np.median(vals))

    # Friedman test
    chi2, p, w = friedman_test(aligned)
    log.info("  Friedman: chi2=%.4f, p=%.6f, Kendall's W=%.4f", chi2, p, w)

    friedman_result = {
        "case": case_name,
        "metric": metric,
        "score_source": source,
        "n_subjects": len(common_subjects),
        "n_models": len(aligned),
        "friedman_chi2": round(chi2, 4),
        "friedman_p": round(p, 6),
        "kendalls_w": round(w, 4),
        "significant_005": p < 0.05,
    }

    # Post-hoc: Nemenyi
    nemenyi_df, rank_map, cd = nemenyi_posthoc(aligned)
    for model, rank in rank_map.items():
        friedman_result[f"mean_rank_{model}"] = round(rank, 3)
    nemenyi_df.to_csv(output_dir / f"{case_name}_{metric}_nemenyi.tsv",
                      sep="\t", index=False)

    # Post-hoc: Wilcoxon + Holm
    wilcoxon_df = wilcoxon_pairwise(aligned)
    wilcoxon_df.to_csv(
        output_dir / f"{case_name}_{metric}_wilcoxon_holm.tsv",
        sep="\t", index=False)

    # Plot
    plot_comparison(aligned, case_name, CASE_LABELS.get(case_name, case_name),
                    p, nemenyi_df, output_dir, metric)

    log.info("  Nemenyi CD=%.3f", cd)
    for _, row in nemenyi_df.iterrows():
        sig = "***" if row["significant"] else "n.s."
        log.info("    %s vs %s: rank_diff=%.3f  %s",
                 row["model_1"], row["model_2"], row["rank_diff"], sig)

    for _, row in wilcoxon_df.iterrows():
        sig = "***" if row["significant_holm"] else "n.s."
        log.info("    Wilcoxon %s vs %s: p_holm=%.4f  Cliff's d=%.3f  %s",
                 row["model_1"], row["model_2"], row["p_value_holm"],
                 row["cliffs_delta"], sig)

    return friedman_result


def cross_case_wilcoxon(pooled, case_a, case_b, metrics, output_dir):
    """Paired Wilcoxon between two cases, per model, matched by subject.

    Interpret descriptively.  The two cases differ in more than one
    respect at a time (training-set composition *and* size, and the
    number of test blocks per subject), so a significant difference
    localises nothing on its own.
    """
    if pooled is None:
        log.warning("Cross-case comparison needs %s — skipped",
                    POOLED_SCORES_FILE)
        return None

    rows = []
    for metric in metrics:
        for model in ALL_MODELS:
            a = pooled[(pooled["case"] == case_a) & (pooled["model"] == model)]
            b = pooled[(pooled["case"] == case_b) & (pooled["model"] == model)]
            if a.empty or b.empty or metric not in pooled.columns:
                continue
            merged = (a[["subject", metric]]
                      .merge(b[["subject", metric]], on="subject",
                             suffixes=(f"_case{case_a}", f"_case{case_b}"))
                      .dropna())
            if len(merged) < 5:
                continue

            va = merged[f"{metric}_case{case_a}"].values
            vb = merged[f"{metric}_case{case_b}"].values
            d = va - vb
            if np.all(d == 0):
                stat, p = 0.0, 1.0
            else:
                stat, p = stats.wilcoxon(va, vb, alternative="two-sided")
            n = len(d)
            cliffs = (sum(1 for x in d if x > 0)
                      - sum(1 for x in d if x < 0)) / n

            rows.append({
                "metric": metric, "model": model,
                "case_a": case_a, "case_b": case_b,
                "n_subjects": n,
                f"mean_case{case_a}": round(float(va.mean()), 4),
                f"mean_case{case_b}": round(float(vb.mean()), 4),
                "mean_difference": round(float(d.mean()), 4),
                "median_difference": round(float(np.median(d)), 4),
                "wilcoxon_stat": round(float(stat), 4),
                "p_value": round(float(p), 6),
                "cliffs_delta": round(cliffs, 4),
            })

    if not rows:
        return None

    df = pd.DataFrame(rows)
    path = output_dir / f"cross_case_case{case_a}_vs_case{case_b}.tsv"
    df.to_csv(path, sep="\t", index=False)

    print("\n" + "=" * 70)
    print(f"CROSS-CASE PAIRED WILCOXON — case {case_a} vs case {case_b}")
    print("  Descriptive only: the cases differ in personalisation AND in")
    print("  training-set size, so this does not isolate either factor.")
    print("=" * 70)
    for _, row in df.iterrows():
        sig = "*" if row["p_value"] < 0.05 else "n.s."
        print(f"  {row['metric']:<12} {row['model']:<10} "
              f"case{case_a}={row[f'mean_case{case_a}']:.3f}  "
              f"case{case_b}={row[f'mean_case{case_b}']:.3f}  "
              f"diff={row['mean_difference']:+.3f}  "
              f"p={row['p_value']:.4f} {sig}")
    log.info("Cross-case results -> %s", path)
    return df


def main():
    parser = argparse.ArgumentParser(
        description="Statistical comparison of models (Friedman + Nemenyi "
                    "+ Wilcoxon), paired by subject")
    parser.add_argument("--results_dir", default="results",
                        help="Root directory with case1/, case2/, etc.")
    parser.add_argument("--output_dir", default="results/statistics",
                        help="Output directory for statistical results")
    parser.add_argument("--cases", nargs="*", default=None,
                        help="Cases to analyze (e.g., case1 case3). Default: all.")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS,
                        help="Metrics to test (default: f1_macro auc_roc)")
    parser.add_argument("--cross_case", nargs=2, type=int, default=[1, 3],
                        metavar=("CASE_A", "CASE_B"),
                        help="Paired cross-case comparison. Use 0 0 to skip.")
    args = parser.parse_args()

    setup_plot_style()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    cases = args.cases or ["case1", "case2", "case3", "case4", "case5"]
    pooled = load_pooled_subject_scores(args.results_dir)
    if pooled is None:
        log.warning("%s not found — run analysis_aggregate.py first for "
                    "subject-pooled scores. Falling back to per-fold means.",
                    POOLED_SCORES_FILE)

    all_results = []
    for metric in args.metrics:
        for case_name in cases:
            case_dir = Path(args.results_dir) / case_name
            if not case_dir.exists():
                log.warning("Case directory not found: %s", case_dir)
                continue
            result = run_case(args.results_dir, case_name, out, metric, pooled)
            if result:
                all_results.append(result)

    if all_results:
        summary = pd.DataFrame(all_results)
        summary.to_csv(out / "friedman_summary.tsv", sep="\t", index=False)
        log.info("=" * 60)
        log.info("Summary saved to %s", out / "friedman_summary.tsv")

        print("\n" + "=" * 60)
        print("STATISTICAL COMPARISON SUMMARY")
        print("=" * 60)
        for r in all_results:
            sig = "SIGNIFICANT" if r["significant_005"] else "not significant"
            print(f"\n{CASE_LABELS.get(r['case'], r['case'])}  "
                  f"[{r['metric']}, {r['score_source']}]")
            print(f"  Friedman chi2={r['friedman_chi2']:.3f}, "
                  f"p={r['friedman_p']:.4f}, W={r['kendalls_w']:.3f} -> {sig}")
            for m in ALL_MODELS:
                key = f"mean_rank_{m}"
                if key in r:
                    print(f"  {MODEL_DISPLAY[m]:12s} mean rank = {r[key]:.2f}")

    case_a, case_b = args.cross_case
    if case_a and case_b:
        cross_case_wilcoxon(pooled, case_a, case_b, args.metrics, out)

    log.info("Done.")


if __name__ == "__main__":
    main()
