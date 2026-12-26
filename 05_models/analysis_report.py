#!/usr/bin/env python3
"""
analysis_report.py — Collect every analysis output into results_summary.md.
===========================================================================
Reads whatever the other ``analysis_*`` scripts have produced and renders
it as one markdown document with the tables in publication order.
Sections whose inputs are missing are reported as "not yet computed"
rather than silently skipped, so the document doubles as a checklist.

Usage
    python analysis_report.py --results_dir results --out results_summary.md
"""

import argparse
import logging
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from analysis_common import ALL_MODELS, METRIC_DISPLAY, MODEL_DISPLAY

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

MISSING = "_Not yet computed._"


def md_table(df, columns=None, floatfmt="{:.3f}"):
    """Render a DataFrame as a GitHub-flavoured markdown table."""
    if df is None or df.empty:
        return MISSING
    df = df[columns] if columns else df

    def fmt(v):
        if isinstance(v, float):
            return "—" if np.isnan(v) else floatfmt.format(v)
        return str(v)

    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |"
            for row in df.itertuples(index=False)]
    return "\n".join([header, sep] + body)


def read(path, **kwargs):
    path = Path(path)
    if not path.exists():
        return None
    try:
        return pd.read_csv(path, **kwargs)
    except Exception as exc:                      # noqa: BLE001
        log.warning("Could not read %s: %s", path, exc)
        return None


def ci_cell(row, metric):
    m, lo, hi = (row.get(f"{metric}_mean"), row.get(f"{metric}_ci_lo"),
                 row.get(f"{metric}_ci_hi"))
    if m is None or (isinstance(m, float) and np.isnan(m)):
        return "—"
    return f"{m:.3f} [{lo:.3f}, {hi:.3f}]"


# ═══════════════════════════════════════════════════════════════════════════
# Sections
# ═══════════════════════════════════════════════════════════════════════════

def section_subject_summary(results_dir):
    df = read(results_dir / "subject_level_summary.csv")
    if df is None:
        return MISSING

    metrics = ["accuracy", "balanced_accuracy", "f1_macro", "auc_roc",
               "cohen_kappa"]
    rows = []
    for _, r in df.sort_values(["case", "model"]).iterrows():
        rows.append({
            "Case": int(r["case"]),
            "Model": MODEL_DISPLAY.get(r["model"], r["model"]),
            "n subj.": int(r["n_subjects"]),
            **{METRIC_DISPLAY[m]: ci_cell(r, m) for m in metrics},
        })
    return md_table(pd.DataFrame(rows))


def section_fold_vs_subject(results_dir):
    df = read(results_dir / "fold_vs_subject_sd.csv")
    if df is None:
        return MISSING
    rows = []
    for _, r in df.sort_values(["case", "model"]).iterrows():
        if np.isnan(r.get("accuracy_fold_sd", np.nan)):
            continue
        rows.append({
            "Case": int(r["case"]),
            "Model": MODEL_DISPLAY.get(r["model"], r["model"]),
            "n folds": int(r["n_folds"]),
            "Acc. SD (per fold)": r["accuracy_fold_sd"],
            "n subjects": int(r["n_subjects"]),
            "Acc. SD (per subject)": r["accuracy_sd"],
            "AUC SD (per fold)": r.get("auc_roc_fold_sd", np.nan),
            "AUC SD (per subject)": r.get("auc_roc_sd", np.nan),
        })
    return md_table(pd.DataFrame(rows))


def section_operating_points(results_dir):
    df = read(results_dir / "roc" / "operating_points.csv")
    if df is None:
        return MISSING
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Case": int(r["case"]),
            "Model": MODEL_DISPLAY.get(r["model"], r["model"]),
            "Operating point": r["operating_point"],
            "Threshold": r["threshold"],
            "Sensitivity": r["sensitivity"],
            "Specificity": r["specificity"],
            "False alarms": r["false_alarm_rate"],
            "Pooled AUC": r["auc_pooled"],
            "Subj.-avg AUC": r["auc_subject_averaged"],
        })
    return md_table(pd.DataFrame(rows))


def section_threshold_tables(results_dir):
    parts = []
    for path in sorted((results_dir / "roc").glob("threshold_table_case*.csv")):
        case = path.stem.replace("threshold_table_case", "")
        df = read(path)
        if df is None:
            continue
        cols = ["threshold", "sensitivity", "specificity",
                "false_alarm_rate", "precision_high", "youden_j"]
        sub = df[cols].rename(columns={
            "threshold": "Threshold", "sensitivity": "Sensitivity",
            "specificity": "Specificity",
            "false_alarm_rate": "False alarm rate",
            "precision_high": "Precision (high)", "youden_j": "Youden J",
        })
        parts.append(f"**Case {case}**\n\n" + md_table(sub))
    return "\n\n".join(parts) if parts else MISSING


def section_per_subject(results_dir):
    df = read(results_dir / "per_subject_auc_summary.csv")
    if df is None:
        return MISSING
    rows = []
    for _, r in df.iterrows():
        cell = f"{int(r['n_above_chance'])}/{int(r['n_subjects'])}"
        null_cell = ("—" if np.isnan(r.get("n_above_null_p95", np.nan))
                     else f"{int(r['n_above_null_p95'])}/{int(r['n_subjects'])}")
        rows.append({
            "Case": int(r["case"]),
            "Model": MODEL_DISPLAY.get(r["model"], r["model"]),
            "Mean AUC": r["mean"],
            "Median": r["median"],
            "Min": r["min"],
            "Max": r["max"],
            "Above 0.5": cell,
            "Above null p95": null_cell,
        })
    return md_table(pd.DataFrame(rows))


def section_permutation(results_dir):
    perm_dir = results_dir / "permutation"
    if not perm_dir.exists():
        return MISSING
    frames = [read(p) for p in sorted(perm_dir.glob("*_pvalues.csv"))]
    frames = [f for f in frames if f is not None]
    if not frames:
        return MISSING
    df = pd.concat(frames, ignore_index=True)
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "Case": int(r["case"]),
            "Model": MODEL_DISPLAY.get(r["model"], r["model"]),
            "Statistic": r["statistic"],
            "Observed": r["observed_refit"],
            "Null mean": r["null_mean"],
            "Null SD": r["null_sd"],
            "Null p95": r["null_p95"],
            "n perm.": int(r["n_permutations"]),
            "p (empirical)": r["p_empirical"],
        })
    return md_table(pd.DataFrame(rows), floatfmt="{:.4f}")


def section_learning_curve(results_dir):
    lc_dir = results_dir / "learning_curve"
    if not lc_dir.exists():
        return MISSING
    parts = []
    for path in sorted(lc_dir.glob("*_summary.csv")):
        df = read(path)
        if df is None or df.empty:
            continue
        case = int(df["case"].iloc[0])
        model = df["model"].iloc[0]
        rows = []
        for _, r in df.iterrows():
            rows.append({
                "Training subjects": int(r["n_subjects"]),
                "n folds": int(r["n_folds"]),
                "AUC (95 % CI)": (f"{r['auc_roc_mean']:.3f} "
                                  f"[{r['auc_roc_ci_lo']:.3f}, "
                                  f"{r['auc_roc_ci_hi']:.3f}]"),
                "Accuracy (95 % CI)": (f"{r['accuracy_mean']:.3f} "
                                       f"[{r['accuracy_ci_lo']:.3f}, "
                                       f"{r['accuracy_ci_hi']:.3f}]"),
            })
        parts.append(f"**Case {case} — {MODEL_DISPLAY.get(model, model)}**"
                     f"\n\n" + md_table(pd.DataFrame(rows)))
    return "\n\n".join(parts) if parts else MISSING


def section_stats(results_dir):
    stats_dir = results_dir / "statistics"
    friedman = read(stats_dir / "friedman_summary.tsv", sep="\t")
    parts = []

    if friedman is not None:
        rows = []
        for _, r in friedman.iterrows():
            row = {
                "Case": r["case"],
                "Metric": r.get("metric", "f1_macro"),
                "Source": r.get("score_source", "—"),
                "n subj.": int(r["n_subjects"]),
                "chi2": r["friedman_chi2"],
                "p": r["friedman_p"],
                "Kendall W": r["kendalls_w"],
            }
            for m in ALL_MODELS:
                key = f"mean_rank_{m}"
                if key in r and not pd.isna(r[key]):
                    row[f"rank {m}"] = r[key]
            rows.append(row)
        parts.append("**Friedman omnibus test**\n\n"
                     + md_table(pd.DataFrame(rows), floatfmt="{:.4f}"))

    wil = []
    for path in sorted(stats_dir.glob("case*_wilcoxon_holm.tsv")):
        df = read(path, sep="\t")
        if df is None:
            continue
        stem = path.stem.replace("_wilcoxon_holm", "")
        df = df.copy()
        df.insert(0, "case_metric", stem)
        wil.append(df)
    if wil:
        parts.append("**Pairwise Wilcoxon signed-rank (Holm-corrected)**"
                     "\n\n" + md_table(
                         pd.concat(wil, ignore_index=True), floatfmt="{:.4f}"))

    for path in sorted(stats_dir.glob("cross_case_*.tsv")):
        df = read(path, sep="\t")
        if df is not None:
            parts.append(f"**{path.stem}** — descriptive; the cases differ "
                         f"in personalisation *and* training-set size, so a "
                         f"significant result does not isolate either "
                         f"factor.\n\n" + md_table(df, floatfmt="{:.4f}"))

    return "\n\n".join(parts) if parts else MISSING


# ═══════════════════════════════════════════════════════════════════════════

PREAMBLE = """\
# Results summary — additional analyses

Generated {today} from `{results_dir}`.

Every number below is derived from the artefacts of a single pipeline run.
No architecture, hyperparameter, preprocessing, feature or split was
modified to produce them; the aggregated metrics in `global_summary.csv`
are unchanged and remain the primary reported results. This document adds
the aggregation, interval estimates and significance tests that
`global_summary.csv` does not provide.

Two conventions apply throughout:

* **Positive class** is 3-Back (high load), so *sensitivity* is the recall
  of high load and *false alarm rate* is 1 − specificity.
* **Unit of analysis** is the block — one n-back block is one manipulation
  of workload and carries one label. Every model is scored per block: the
  sequence models predict per block directly, while EEGNet and the sklearn
  baselines average their window probabilities within each block first.
  Windows are an instrumental partition of a block and are strongly
  autocorrelated, so scoring them as independent samples would both answer
  the wrong question and understate the dispersion.
"""

SECTIONS = [
    ("1. Subject-level metrics with 95 % bootstrap CIs",
     """Metrics are computed **once per subject** on that subject's pooled
held-out predictions, then bootstrapped over subjects (10,000 resamples,
percentile interval). Pooling first matters most in Case 1, where a single
fold holds only 3–4 test blocks: a per-fold AUC there can only take a
handful of values, so neither it nor its average is a usable estimate.
This table is the intended companion to `global_summary.csv`, not a
replacement for it.""",
     section_subject_summary),

    ("2. Fold-level vs subject-level dispersion",
     """The large standard deviations in `global_summary.csv` are not
inflated estimates of between-subject variability — they are correct
descriptions of between-*fold* variability, which is dominated by how few
blocks each fold scores. Reporting the per-subject column answers the
question the paper actually asks.""",
     section_fold_vs_subject),

    ("3. Operating points",
     """`sens_target_in_sample` picks the threshold on the same predictions
it is scored on and is therefore optimistically biased — it is the best
case, not an achievable one. `sens_target_loso_nested` picks the threshold
for each subject using only the other subjects' held-out predictions, so
its sensitivity and specificity are what a deployed detector would deliver
on a new person. Report the nested row.""",
     section_operating_points),

    ("4. Threshold sweep",
     """Sensitivity, specificity and false alarm rate across the decision
threshold on P(high load), pooled over all held-out blocks.""",
     section_threshold_tables),

    ("5. Per-subject AUC distribution",
     """With 10–16 blocks per subject, a per-subject AUC is a coarse
statistic: under the null roughly half of the subjects land above 0.5 by
chance. The "above null p95" column is the calibrated version of "this
subject works" and is the one to quote.""",
     section_per_subject),

    ("6. Permutation test",
     """Labels were permuted within each subject × session, preserving every
subject's class balance and block count, and the full cross-validation was
re-run. The selected configuration was held fixed per fold, so `Observed`
is the matched unpermuted pass of the same procedure. The smallest
reachable p-value is 1/(n permutations + 1).""",
     section_permutation),

    ("7. Learning curve over training subjects",
     """LOSO re-run with random subsets of training subjects; the held-out
subject and everything else are unchanged. Read the trend within the
observed range only — with at most ~21 training subjects this cannot
establish saturation.""",
     section_learning_curve),

    ("8. Statistical model comparison",
     """Friedman omnibus test with Nemenyi and Holm-corrected Wilcoxon
post-hoc tests, all paired by subject.""",
     section_stats),
]


def main():
    ap = argparse.ArgumentParser(description="Render results_summary.md")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out", default="results_summary.md")
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    chunks = [PREAMBLE.format(today=date.today().isoformat(),
                              results_dir=results_dir)]

    missing = []
    for title, blurb, fn in SECTIONS:
        body = fn(results_dir)
        if body == MISSING:
            missing.append(title)
        chunks.append(f"\n## {title}\n\n{blurb}\n\n{body}\n")

    if missing:
        chunks.append("\n## Outstanding\n\n"
                      "The following sections have no inputs on disk yet:\n\n"
                      + "\n".join(f"* {t}" for t in missing) + "\n")

    out_path = Path(args.out)
    out_path.write_text("\n".join(chunks), encoding="utf-8")
    log.info("Wrote %s (%d sections, %d still missing)", out_path,
             len(SECTIONS), len(missing))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
