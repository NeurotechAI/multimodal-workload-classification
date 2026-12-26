#!/usr/bin/env python3
"""
run_analyses.py — Orchestrator for the post-hoc result analyses.
================================================================
Runs the analyses that only read the pipeline's artefacts (fast, always
on) and, on request, the two that retrain (slow, opt-in).  Finishes by
rendering ``results_summary.md``.

Prerequisite: the pipeline must have been run with prediction
persistence enabled, i.e. ``results/case*/{model}_fold_predictions.csv``
must exist.  Runs produced before that was added will need re-running.

    # everything cheap (seconds to minutes)
    python run_analyses.py --features ../data/features_3s_20/all_multimodal_features.tsv

    # add the learning curve (~30 min with a frozen configuration)
    python run_analyses.py --features ... --learning-curve

    # add the permutation null (hours; resumable)
    python run_analyses.py --features ... --permutation --n_perm 200

Each stage is also runnable on its own; see the module docstring of the
corresponding ``analysis_*.py``.
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

HERE = Path(__file__).resolve().parent


def run(script, *cli_args, optional=False):
    cmd = [sys.executable, str(HERE / script), *[str(a) for a in cli_args]]
    log.info("-> %s", " ".join(cmd[1:]))
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=HERE)
    dt = time.time() - t0
    if proc.returncode != 0:
        level = log.warning if optional else log.error
        level("%s exited with code %d after %.0fs", script, proc.returncode,
              dt)
        return False
    log.info("   done in %.0fs", dt)
    return True


def main():
    ap = argparse.ArgumentParser(description="Run the post-hoc analyses")
    ap.add_argument("--features", type=Path, default=None,
                    help="Required for --learning-curve / --permutation")
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--fig_dir", default="figures/analysis")
    ap.add_argument("--splits_dir", default="splits")
    ap.add_argument("--model", default=None,
                    help="Model for the ROC / curve / permutation analyses "
                         "(default: best on Case 5 AUC)")
    ap.add_argument("--refit_model", default=None,
                    help="Model for the two refitting analyses (permutation, "
                         "learning curve); default: --model.  Lets the ROC "
                         "keep the best model while the slow refits use a fast one")
    ap.add_argument("--n_jobs", type=int, default=1,
                    help="Permutations run concurrently (passed through)")
    ap.add_argument("--target_sensitivity", type=float, default=0.85)
    ap.add_argument("--learning-curve", action="store_true")
    ap.add_argument("--lc_cases", nargs="*", type=int, default=[3])
    ap.add_argument("--n_reps", type=int, default=5)
    ap.add_argument("--permutation", action="store_true")
    ap.add_argument("--perm_cases", nargs="*", type=int, default=[3, 5])
    ap.add_argument("--n_perm", type=int, default=200)
    ap.add_argument("--out", default="results_summary.md")
    args = ap.parse_args()

    model_args = ["--model", args.model] if args.model else []
    refit_model = args.refit_model or args.model
    refit_args = ["--model", refit_model] if refit_model else []

    # ── 1. Subject-level aggregation + bootstrap CIs ─────────────────
    if not run("analysis_aggregate.py", "--results_dir", args.results_dir):
        log.error("Aggregation failed — the later stages depend on it. "
                  "Most likely cause: no {model}_fold_predictions.csv on "
                  "disk, i.e. the pipeline predates prediction persistence.")
        return 1

    # ── 2. ROC curves and operating points ───────────────────────────
    run("analysis_roc.py", "--results_dir", args.results_dir,
        "--fig_dir", args.fig_dir,
        "--target_sensitivity", args.target_sensitivity, *model_args)

    # ── 3. Permutation null (slow, opt-in; feeds the null band below) ─
    if args.permutation:
        if args.features is None:
            log.error("--permutation needs --features")
            return 1
        for case in args.perm_cases:
            run("analysis_permutation.py", "--features", args.features,
                "--results_dir", args.results_dir,
                "--splits_dir", args.splits_dir, "--fig_dir", args.fig_dir,
                "--case", case, "--n_perm", args.n_perm, "--n_jobs", args.n_jobs,
                *refit_args,
                optional=True)

    # ── 4. Per-subject distribution (uses the null band when present) ─
    run("analysis_per_subject.py", "--results_dir", args.results_dir,
        "--fig_dir", args.fig_dir)

    # ── 5. Learning curve (slow, opt-in) ─────────────────────────────
    if args.learning_curve:
        if args.features is None:
            log.error("--learning-curve needs --features")
            return 1
        for case in args.lc_cases:
            run("analysis_learning_curve.py", "--features", args.features,
                "--results_dir", args.results_dir,
                "--splits_dir", args.splits_dir, "--fig_dir", args.fig_dir,
                "--case", case, "--n_reps", args.n_reps, *refit_args,
                optional=True)

    # ── 6. Statistical tests ─────────────────────────────────────────
    run("statistical_comparison.py", "--results_dir", args.results_dir,
        "--output_dir", f"{args.results_dir}/statistics",
        "--metrics", "f1_macro", "auc_roc", "--cross_case", "1", "3")

    # ── 7. Report ────────────────────────────────────────────────────
    run("analysis_report.py", "--results_dir", args.results_dir,
        "--out", args.out)

    log.info("All done. See %s", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
