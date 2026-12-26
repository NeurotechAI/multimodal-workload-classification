"""
run_step05.py — CLI orchestrator for Step 05 (Classification).
================================================================
Binary classification of cognitive workload: 1-Back vs 3-Back.

Deep learning models: Attention, EEGNet, BiGRU.
Traditional ML models available via --model flag but not assigned
to cases by default.

Workflow:
  1. Generate splits once             (--generate-splits)
  2. Train one or more cases          (--case N  or  --all)
  3. Optionally restrict to a model   (--model attention)
  4. Publication figures auto-generated after each case

Usage examples:
  # Train all 5 cases with all DL models
  python run_step05.py --features ../data/features/all_multimodal_features.tsv \
                       --output .  --generate-splits  --all

  # Train only Case 1 with EEGNet
  python run_step05.py --features ... --output . --case 1 --model eegnet

  # Train Cases 1 & 3 with Attention only
  python run_step05.py --features ... --output . --case 1 --case 3 --model attention

Output tree (under --output):
  splits/    case{1..5}_*.json
  models/    case{N}/*.pt
  results/   case{N}/*_fold_metrics.csv / *_summary.json / *_best_params.json
  figures/   case{N}/*.pdf + *.png
"""

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

import warnings
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from config_models import (
    CASE_MODELS, DL_MODEL_NAMES, ALL_MODEL_NAMES,
    SPLITS_DIR, RESULTS_DIR, PRIMARY_RANKING_PATH, TOP_N_FEATURES,
    SELECTION_IN_FOLD, FOLD_SELECTION_CACHE,
)
from fold_selection import select_per_fold
from data_loader import (
    load_features, get_feature_cols, compute_data_hash,
    classify_modality,
)
from splits import (
    generate_and_save_splits,
    load_splits,
    CASE_DESCRIPTIONS,
)
from train_evaluate import run_case, log_training_plan
from train_attention import run_attention_case
from train_eegnet import run_eegnet_case
from train_ordinal import run_bigru_case
from plots import generate_all_plots

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# Maps DL model names to their case-level runner functions
_DL_RUNNERS = {
    "attention": run_attention_case,
    "eegnet":    run_eegnet_case,
    "bigru":     run_bigru_case,
}


def main():
    ap = argparse.ArgumentParser(
        description="Step 05 — Binary workload classification (1-Back vs 3-Back)",
    )
    ap.add_argument("--features", type=Path, required=True,
                    help="Path to all_multimodal_features.tsv")
    ap.add_argument("--output", type=Path, default=Path("."),
                    help="Output root (splits/, models/, results/, figures/)")

    # Actions
    ap.add_argument("--generate-splits", action="store_true",
                    help="Generate and save train/test splits")
    ap.add_argument("--case", type=int, action="append",
                    choices=[1, 2, 3, 4, 5],
                    help="Train a specific case (repeatable: --case 1 --case 3)")
    ap.add_argument("--all", action="store_true",
                    help="Train all 5 cases")

    # Options
    ap.add_argument("--model", choices=ALL_MODEL_NAMES,
                    help="Train only this model (default: per-case DL models)")
    ap.add_argument("--no-save-models", action="store_true",
                    help="Skip saving model checkpoint files")
    ap.add_argument("--no-plots", action="store_true",
                    help="Skip figure generation")
    ap.add_argument("--learning-curves", action="store_true",
                    help="Include learning curve plots (slow)")
    ap.add_argument(
        "--modality", nargs="+", default=None,
        choices=["eeg", "et", "eyetracking", "ecg"],
        metavar="MOD",
        help="Restrict to one or more modalities (default: all). "
             "'eyetracking' is an alias for 'et'. "
             "Example: --modality eeg ecg",
    )

    # Feature-subset filters for the modality ablation (paper, 2026-10).
    # Applied to the ranked pool after --modality; both default to off.
    ap.add_argument("--drop-regex", default=None, metavar="REGEX",
                    help="Remove pool features whose name matches REGEX "
                         "(e.g. '^pupil_' for the no-pupil ablation)")
    ap.add_argument("--keep-regex", default=None, metavar="REGEX",
                    help="Keep only pool features whose name matches REGEX "
                         "(e.g. '^pupil_' for the pupil-only ablation)")

    args = ap.parse_args()

    modalities = None
    if args.modality:
        modalities = sorted({"et" if m == "eyetracking" else m
                             for m in args.modality})

    # ── Load data ─────────────────────────────────────────────────────
    log.info("=" * 65)
    log.info(" Step 05 — Binary Classification (1-Back vs 3-Back)")
    log.info("=" * 65)

    ranking = pd.read_csv(PRIMARY_RANKING_PATH, sep='\t')
    ranking = ranking.sort_values('rank')

    if modalities is not None:
        pre = len(ranking)
        ranking = ranking[ranking['feature'].map(classify_modality).isin(modalities)]
        log.info(f"  Modality filter: {sorted(modalities)} -> "
                 f"{len(ranking)}/{pre} ranked features remain")

    if args.drop_regex:
        pre = len(ranking)
        ranking = ranking[~ranking['feature'].str.contains(args.drop_regex, regex=True)]
        log.info(f"  Drop filter /{args.drop_regex}/ -> "
                 f"{len(ranking)}/{pre} ranked features remain")
    if args.keep_regex:
        pre = len(ranking)
        ranking = ranking[ranking['feature'].str.contains(args.keep_regex, regex=True)]
        log.info(f"  Keep filter /{args.keep_regex}/ -> "
                 f"{len(ranking)}/{pre} ranked features remain")
    if ranking.empty:
        log.error("No features left after filtering; nothing to train.")
        sys.exit(1)

    log.info(f"  Ranking:   {PRIMARY_RANKING_PATH}")
    if SELECTION_IN_FOLD:
        # The pool, not the choice.  Each fold re-ranks it on its own training
        # rows and takes the top TOP_N_FEATURES, so Step 04's ordering -- which
        # was computed with the held-out blocks in view -- never reaches a model.
        pool_features = ranking['feature'].tolist()
        log.info(f"             in-fold re-ranking: pool of {len(pool_features)}, "
                 f"top {TOP_N_FEATURES} chosen per fold")
    else:
        pool_features = ranking['feature'].head(TOP_N_FEATURES).tolist()
        log.info(f"             ANOVA F vs block-level permutation null, "
                 f"top {TOP_N_FEATURES} (global, selected outside the CV loop)")

    df = load_features(args.features, block_only=True, binary_only=True)
    feature_cols = get_feature_cols(df, selected=pool_features)
    data_hash = compute_data_hash(df)

    mod_counts = {"eeg": 0, "et": 0, "ecg": 0}
    for c in feature_cols:
        mod_counts[classify_modality(c)] += 1
    log.info(f"  {'Pool:     ' if SELECTION_IN_FOLD else 'Features: '} "
             f"{len(feature_cols)} columns "
             f"(EEG={mod_counts['eeg']}, ET={mod_counts['et']}, "
             f"ECG={mod_counts['ecg']})")
    log.info(f"  Data hash: {data_hash}")

    splits_dir = args.output / SPLITS_DIR

    # ── Generate splits ───────────────────────────────────────────────
    if args.generate_splits:
        log.info(f"\n{'─' * 65}")
        log.info(" Generating train/test splits")
        log.info(f"{'─' * 65}")
        generate_and_save_splits(df, output_dir=splits_dir)

        if not args.case and not args.all:
            log.info("\nSplits saved. Use --case N or --all to train.")
            return

    # ── Decide what to train ──────────────────────────────────────────
    cases = []
    if args.case:
        cases = sorted(set(args.case))
    elif args.all:
        cases = [1, 2, 3, 4, 5]

    if not cases:
        log.info("\nNothing to train. Use --case N or --all.")
        return

    models_override = args.model

    # ── Build full (case, model) plan and log it ──────────────────────
    all_pairs = []
    for case_num in cases:
        if models_override:
            models = [models_override]
        else:
            models = CASE_MODELS.get(case_num, DL_MODEL_NAMES)
        for m in models:
            all_pairs.append((case_num, m))

    log_training_plan(all_pairs, args.output)

    # ── Train ─────────────────────────────────────────────────────────
    global_summary = []

    for case_num in cases:
        log.info(f"\n{'=' * 65}")
        log.info(f" Case {case_num}: {CASE_DESCRIPTIONS[case_num]}")
        log.info(f"{'=' * 65}")

        if models_override:
            models = [models_override]
        else:
            models = CASE_MODELS.get(case_num, DL_MODEL_NAMES)

        # Auto-generate splits if not found
        try:
            split_def = load_splits(case_num, splits_dir=splits_dir,
                                    data_hash=data_hash)
        except (FileNotFoundError, ValueError) as exc:
            log.warning(f"  {exc}")
            log.info("  Generating splits now...")
            generate_and_save_splits(df, output_dir=splits_dir)
            split_def = load_splits(case_num, splits_dir=splits_dir,
                                    data_hash=data_hash)

        log.info(f"  Folds: {split_def['n_folds']}   "
                 f"Train: {split_def['train_size_range']}   "
                 f"Test: {split_def['test_size_range']}")

        # One selection per fold, shared by every model trained on this case:
        # it depends only on the fold's training rows, so re-deriving it per
        # model would repeat identical work and risk the models disagreeing
        # about which features they were given.
        fold_features = None
        if SELECTION_IN_FOLD:
            fold_features = select_per_fold(
                df, feature_cols, split_def, TOP_N_FEATURES, data_hash,
                cache_dir=args.output / FOLD_SELECTION_CACHE,
            )

        case_results = []
        case_metrics = []

        for model_name in models:
            log.info(f"\n  -- {model_name.upper()} "
                     f"{'─' * (50 - len(model_name))}")

            # Route to the appropriate trainer
            if model_name in _DL_RUNNERS:
                fold_results, summary = _DL_RUNNERS[model_name](
                    df, feature_cols, split_def,
                    output_root=args.output,
                    save_models=not args.no_save_models,
                    fold_features=fold_features,
                )
            else:
                # ML model (sklearn pipeline)
                fold_results, summary = run_case(
                    df, feature_cols, split_def, model_name,
                    output_root=args.output,
                    save_models=not args.no_save_models,
                    fold_features=fold_features,
                )

            # ── Handle skipped models ─────────────────────────────────
            result_dir = args.output / RESULTS_DIR / f"case{case_num}"
            metrics_csv = result_dir / f"{model_name}_fold_metrics.csv"
            summary_json = result_dir / f"{model_name}_summary.json"

            if fold_results is None:
                if summary_json.exists():
                    import json
                    with open(summary_json) as f:
                        summary = json.load(f)
                    log.info(f"  {model_name:8s}  (loaded existing summary)")
                if metrics_csv.exists():
                    mdf = pd.read_csv(metrics_csv)
                    mdf["model"] = model_name
                    case_metrics.append(mdf)
                if summary is not None:
                    global_summary.append(summary)
                continue

            global_summary.append(summary)
            case_results.extend(fold_results)

            mdf = pd.read_csv(metrics_csv)
            mdf["model"] = model_name
            case_metrics.append(mdf)

        # ── Generate figures ──────────────────────────────────────────
        if not args.no_plots and len(case_metrics) > 0:
            all_metrics_df = pd.concat(case_metrics, ignore_index=True)
            generate_all_plots(
                all_results=case_results,
                all_metrics_df=all_metrics_df,
                models=models,
                case_num=case_num,
                output_root=args.output,
                df=df,
                feature_cols=feature_cols,
                learning_curves=args.learning_curves,
            )

    # ── Global summary ────────────────────────────────────────────────
    global_summary = [s for s in global_summary if s is not None]
    if global_summary:
        results_dir = args.output / RESULTS_DIR
        results_dir.mkdir(parents=True, exist_ok=True)

        # Rebuild from every <model>_summary.json on disk, not only the models
        # trained in this call: a single-model run (--model lr) used to
        # overwrite the CSV and drop every other model.
        import json
        on_disk = []
        for p in sorted(results_dir.glob("case*/*_summary.json")):
            with open(p) as f:
                on_disk.append(json.load(f))
        summary_df = pd.DataFrame(on_disk or global_summary)
        _order = {m: i for i, m in enumerate(ALL_MODEL_NAMES)}
        summary_df = (summary_df
                      .assign(_o=summary_df["model"].map(_order).fillna(99))
                      .sort_values(["case", "_o"]).drop(columns="_o")
                      .reset_index(drop=True))
        summary_path = results_dir / "global_summary.csv"
        summary_df.to_csv(summary_path, index=False, float_format="%.4f")

        log.info(f"\n{'=' * 65}")
        log.info(" GLOBAL SUMMARY")
        log.info(f"{'=' * 65}")
        for _, row in summary_df.iterrows():
            c  = int(row["case"])
            m  = row["model"]
            am = row.get("accuracy_mean", 0)
            a_s = row.get("accuracy_std", 0)
            fm = row.get("f1_macro_mean", 0)
            fs = row.get("f1_macro_std", 0)
            ta = row.get("train_accuracy_mean", 0)
            ts = row.get("train_accuracy_std", 0)
            gap = ta - am
            log.info(f"  Case {c} | {m:10s} | "
                     f"acc {am:.3f}+/-{a_s:.3f}  "
                     f"F1m {fm:.3f}+/-{fs:.3f}  "
                     f"train {ta:.3f}  D={gap:+.3f}")

        log.info(f"\n  Saved -> {summary_path}")


def _hard_exit(code):
    """Flush and exit without interpreter teardown.  On Windows torch/OpenMP
    crash natively at shutdown (exit 0xC0000409) after the work is done and
    saved, which made orchestrators treat finished runs as failed."""
    import os, sys as _sys
    logging.shutdown()
    _sys.stdout.flush(); _sys.stderr.flush()
    os._exit(int(code or 0))


if __name__ == "__main__":
    main()
    _hard_exit(0)
