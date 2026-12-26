"""
run_inner_k.py — Step 05 with k (number of features) chosen by the inner CV,
plus L2 logistic regression as an extra model.
=============================================================================
Uses the existing 05_models code (data_loader, splits, train_evaluate.run_case)
WITHOUT editing it.  Three things are injected at runtime, in this process only:

  1. train_evaluate.build_pipeline is wrapped so every pipeline starts with
     BlockAnovaSelector (inner_k_selector.py):
         select(k) -> impute -> NaN guard -> scale -> classifier
  2. config_models.ML_MODELS gets "select__k": K_GRID added to every grid,
     and a new "lr" entry (L2 logistic regression).
  3. The pool of candidate features is passed whole to every fold (no outer
     top-40 pre-selection); column 0 carries the block code the selector needs.

Everything else is identical to run_step05.py: same splits, block-grouped inner
CV (StratifiedGroupKFold), block-level evaluation, same output files.

Usage (from the repository root):
  venv\\Scripts\\python.exe 08_inner_k\\run_inner_k.py ^
      --features data\\calibration_norm\\features_4s_50_calnorm_center\\all_multimodal_features.tsv ^
      --output 08_inner_k\\step05_center_innerk --models lr svm xgb knn nb
"""

import argparse
import json
import logging
import os
import sys
from collections import Counter
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent
_S05 = _ROOT / "05_models"
for _d in (_HERE, _S05):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

import config_models
from config_models import ML_MODELS, PRIMARY_RANKING_PATH, RESULTS_DIR, SPLITS_DIR, RANDOM_SEED
from data_loader import load_features, get_feature_cols, compute_data_hash
from splits import generate_and_save_splits, load_splits, CASE_DESCRIPTIONS
import train_evaluate as te
from inner_k_selector import BlockAnovaSelector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("inner_k")

# Pre-specified before running: 40 is the current fixed value, so the search
# can only do as well as or better than it on the INNER folds.
K_GRID = [10, 20, 40]

LR_SPEC = {
    "class": "sklearn.linear_model.LogisticRegression",
    "params": {"max_iter": 5000, "class_weight": "balanced",
               "random_state": RANDOM_SEED},
    "grid": {"classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0]},
}

BLOCK_CODE = "__block_code__"


def patch_pipeline(k_grid):
    """Inject the selector and the k grid (this process only; files untouched)."""
    ML_MODELS["lr"] = LR_SPEC
    for name, cfg in ML_MODELS.items():
        cfg["grid"] = {**cfg.get("grid", {}), "select__k": list(k_grid)}

    original = te.build_pipeline

    def build_with_selector(model_name, n_classes=None):
        base = original(model_name, n_classes=n_classes)
        return Pipeline([("select", BlockAnovaSelector(k=max(k_grid)))] + base.steps)

    te.build_pipeline = build_with_selector


def k_choices(result_dir, model):
    p = Path(result_dir) / f"{model}_best_params.json"
    if not p.exists():
        return {}
    with open(p) as f:
        params = json.load(f)
    return dict(sorted(Counter(int(d["select__k"]) for d in params if "select__k" in d).items()))


def main():
    ap = argparse.ArgumentParser(description="Step 05 with k tuned in the inner CV")
    ap.add_argument("--features", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--case", type=int, action="append", choices=[1, 2, 3, 4, 5],
                    help="repeatable; default all five")
    ap.add_argument("--models", nargs="+", default=["lr", "svm", "xgb", "knn", "nb"],
                    choices=["lr", "svm", "xgb", "knn", "nb", "rf"])
    ap.add_argument("--k-grid", nargs="+", type=int, default=K_GRID)
    args = ap.parse_args()

    out = args.output.resolve()
    patch_pipeline(args.k_grid)

    log.info("=" * 65)
    log.info(" Step 05 — inner-CV choice of k  (k grid: %s)", args.k_grid)
    log.info("=" * 65)

    ranking = pd.read_csv(_S05 / PRIMARY_RANKING_PATH, sep="\t").sort_values("rank")
    pool = ranking["feature"].tolist()

    df = load_features(args.features, block_only=True, binary_only=True)
    pool_cols = get_feature_cols(df, selected=pool)
    data_hash = compute_data_hash(df)
    df[BLOCK_CODE] = pd.factorize(df["sub"].astype(str) + "_" + df["ses"].astype(str)
                                  + "_" + df["block_idx"].astype(str))[0].astype(float)
    feature_cols = [BLOCK_CODE] + pool_cols
    log.info(f"  Pool: {len(pool_cols)} candidate features (selection inside the pipeline)")
    log.info(f"  Data hash: {data_hash}")

    splits_dir = out / SPLITS_DIR
    generate_and_save_splits(df.drop(columns=[BLOCK_CODE]), output_dir=splits_dir)

    cases = sorted(set(args.case)) if args.case else [1, 2, 3, 4, 5]
    summaries, kchoice = [], []
    for case_num in cases:
        log.info(f"\n{'=' * 65}\n Case {case_num}: {CASE_DESCRIPTIONS[case_num]}\n{'=' * 65}")
        split_def = load_splits(case_num, splits_dir=splits_dir, data_hash=data_hash)
        for model in args.models:
            log.info(f"\n  -- {model.upper()} {'-' * (50 - len(model))}")
            _, summary = te.run_case(df, feature_cols, split_def, model,
                                     output_root=out, save_models=False,
                                     fold_features=None)
            if summary is None:
                continue
            summaries.append(summary)
            kc = k_choices(out / RESULTS_DIR / f"case{case_num}", model)
            kchoice.append({"case": case_num, "model": model,
                            **{f"k{k}": n for k, n in kc.items()}})
            log.info(f"  {model:8s}  k chosen per fold: {kc}")

    res_dir = out / RESULTS_DIR
    res_dir.mkdir(parents=True, exist_ok=True)
    if summaries:
        pd.DataFrame(summaries).to_csv(res_dir / "global_summary.csv", index=False,
                                       float_format="%.4f")
        pd.DataFrame(kchoice).fillna(0).to_csv(res_dir / "k_choice.csv", index=False)
        log.info(f"\n{'=' * 65}\n GLOBAL SUMMARY\n{'=' * 65}")
        for s in summaries:
            log.info(f"  Case {s['case']} | {s['model']:4s} | acc {s['accuracy_mean']:.3f}  "
                     f"train {s['train_accuracy_mean']:.3f}")
        log.info(f"\n  Saved -> {res_dir / 'global_summary.csv'} and k_choice.csv")

    # torch/OpenMP can abort the interpreter at exit on Windows (0xC0000409)
    # after everything is written; skip native teardown.
    logging.shutdown()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
