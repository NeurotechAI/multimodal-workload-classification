"""
train_evaluate.py — Model training with hyperparameter tuning.
=================================================================
Trains sklearn pipelines (imputer → NaN guard → scaler → classifier)
with nested cross-validation: inner CV (GridSearchCV) for hyperparameter
selection, outer CV for generalisation estimation.

Saved artefacts per case × model:
  models/caseN/   {fold_id}_{model}.joblib     (best Pipeline)
  results/caseN/  {model}_fold_metrics.csv      (one row per fold)
                  {model}_summary.json          (aggregated stats)
                  {model}_best_params.json      (selected hyperparams per fold)
                  {model}_fold_predictions.csv  (raw test predictions)

The predictions file is written for post-hoc analysis only (ROC curves,
operating points, per-subject pooling — see analysis_*.py). Nothing in
the training pipeline reads it back and no metric depends on it.
"""

import json
import logging
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config_models import (
    LABEL_COL, ML_MODELS, MODELS_DIR, RESULTS_DIR,
    N_INNER_FOLDS, RANDOM_SEED, FORCE_RETRAIN,
)
# dl_utils only imports train_evaluate lazily (inside run_dl_case), so this
# top-level import does not create a cycle.
from dl_utils import (
    aggregate_windows_to_blocks,
    drop_private_keys,
    pack_predictions,
    prediction_rows,
    write_fold_predictions,
)

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Custom transformers
# ═══════════════════════════════════════════════════════════════════════════

class NaNGuard(BaseEstimator, TransformerMixin):
    """Replace any residual NaN / inf with 0 after imputation."""
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


# ═══════════════════════════════════════════════════════════════════════════
# Dynamic model loading
# ═══════════════════════════════════════════════════════════════════════════

def _import_class(dotpath):
    """Import a class from a dotted module path string."""
    module_path, class_name = dotpath.rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def build_pipeline(model_name, n_classes=None):
    """Build an sklearn Pipeline: impute → NaN guard → scale → classify.

    Parameters
    ----------
    n_classes : int, optional
        Number of distinct classes in the training fold.  Only consulted
        for model_name == "xgb": the config's fixed objective/eval_metric
        ("multi:softprob" / "mlogloss") is built for the 3-class cases
        (1-5) and fails for binary problems like Case 0 ({1,3} -> 2
        classes), since multi:softprob does not reliably infer num_class
        on its own. When n_classes == 2, swap to the binary-appropriate
        objective/eval_metric. n_classes is None or >2 keeps the
        config defaults unchanged (original behaviour for Cases 1-5).
    """
    cfg = ML_MODELS[model_name]
    clf_class = _import_class(cfg["class"])
    params = dict(cfg["params"])

    if model_name == "xgb" and n_classes == 2:
        params["objective"]   = "binary:logistic"
        params["eval_metric"] = "logloss"

    clf = clf_class(**params)
    return Pipeline([
        ("imputer",    SimpleImputer(strategy="median",
                                     keep_empty_features=True)),
        ("nan_guard",  NaNGuard()),
        ("scaler",     StandardScaler()),
        ("classifier", clf),
    ])


# ═══════════════════════════════════════════════════════════════════════════
# Per-fold training with hyperparameter tuning
# ═══════════════════════════════════════════════════════════════════════════

def predict_blocks(pipe, X, y, block_ids):
    """Block-level predictions from a window-level sklearn pipeline.

    The pipeline still *fits* and *predicts* on windows; only the
    evaluation unit changes.  Window probabilities are averaged within
    each block and the block label is the argmax of that mean — the same
    rule EEGNet applies internally — so every model in the study is
    scored on the same unit and with the same n.

    Returns (block_true, block_pred, block_probs) with block_pred and
    block_true in the pipeline's own label space.
    """
    classes = list(pipe.classes_)

    if hasattr(pipe, "predict_proba"):
        window_probs = pipe.predict_proba(X)
    else:
        # No probability estimates: one-hot the hard predictions so that
        # averaging within a block degenerates to a majority vote.
        window_pred = pipe.predict(X)
        window_probs = np.zeros((len(window_pred), len(classes)))
        for i, p in enumerate(window_pred):
            window_probs[i, classes.index(p)] = 1.0

    pred_idx, block_true, block_probs = aggregate_windows_to_blocks(
        window_probs, list(y), list(block_ids))
    block_pred = np.array([classes[i] for i in pred_idx])
    return np.array(block_true), block_pred, block_probs


def train_fold(X_train, y_train, X_test, y_test, model_name,
               groups_train=None, blocks_train=None, blocks_test=None):
    """Train one fold: inner GridSearchCV -> evaluate on held-out test.

    Fitting and hyperparameter tuning happen at window level; the
    reported metrics are computed at **block** level (see
    :func:`predict_blocks`).  Tuning stays window-level on purpose: it is
    a selection procedure rather than a reported result, and the inner CV
    is already grouped by block so the autocorrelation cannot leak across
    the inner split.

    Parameters
    ----------
    groups_train : array-like, optional
        Block indices for the training set.  When provided, the inner CV
        uses StratifiedGroupKFold so that windows from the same block are
        never split across inner-train and inner-validation.  This prevents
        the high within-block autocorrelation from inflating tuning scores.
    blocks_train, blocks_test : array-like
        Block identifier per window, used to aggregate predictions before
        scoring.  Required — without them the metrics would silently fall
        back to counting autocorrelated windows as independent samples.

    Returns (fitted_pipeline, metrics_dict, best_params_dict).
    """
    if blocks_train is None or blocks_test is None:
        raise ValueError(
            "train_fold needs blocks_train/blocks_test: metrics are computed "
            "per block, not per window.")

    n_classes = len(np.unique(y_train))
    pipe = build_pipeline(model_name, n_classes=n_classes)
    cfg = ML_MODELS[model_name]
    param_grid = cfg.get("grid", {})

    # -- XGBoost requires 0-based, CONTIGUOUS integer labels [0..n_classes-1] -
    # Ternary cases (1,2,3 -> Case 1-5) are min-shiftable, but Case 0 uses
    # {1, 3} (2-Back excluded by design) which is NOT contiguous after a
    # plain min-subtraction (1,3 -> 0,2). Build an explicit old->new map
    # from the labels actually observed in y_train, and invert it for
    # predictions/metrics. This is correct for any label set, contiguous
    # or not, and subsumes the old min-shift behaviour as a special case.
    xgb_label_map = None
    if model_name == "xgb":
        xgb_classes = np.unique(y_train)
        xgb_label_map = {orig: new for new, orig in enumerate(xgb_classes)}
        xgb_inverse_map = {new: orig for orig, new in xgb_label_map.items()}
        y_train = np.array([xgb_label_map[v] for v in y_train])
        # y_test classes are validated against y_train downstream (see the
        # assertion after prediction) — Cases 0-2 guarantee the same class
        # set in train and test, so .get() with a passthrough default would
        # only mask a real bug here; let unmapped values raise instead.
        y_test = np.array([xgb_label_map[v] if v in xgb_label_map else v
                            for v in y_test])

    # -- Inner CV for hyperparameter tuning --------------------------------
    if param_grid:
        if groups_train is not None:
            # Block-aware inner CV: prevents within-block autocorrelation
            # from inflating tuning scores.  n_splits is capped by the
            # number of unique groups per class to avoid empty folds.
            n_groups_per_class = min(
                len(np.unique(groups_train[y_train == c]))
                for c in np.unique(y_train)
            )
            n_inner = min(N_INNER_FOLDS, n_groups_per_class)
            if n_inner < 2:
                n_inner = 2
            inner_cv = StratifiedGroupKFold(n_splits=n_inner)
        else:
            inner_cv = StratifiedKFold(
                n_splits=min(N_INNER_FOLDS, _min_class_count(y_train)),
                shuffle=True, random_state=RANDOM_SEED,
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs = GridSearchCV(
                pipe, param_grid,
                cv=inner_cv,
                scoring="f1_macro",
                n_jobs=-1,
                refit=True,
                error_score=0.0,
            )
            fit_params = {}
            if groups_train is not None:
                fit_params["groups"] = groups_train
            gs.fit(X_train, y_train, **fit_params)
        best_pipe = gs.best_estimator_
        best_params = gs.best_params_
        inner_best_score = gs.best_score_
    else:
        pipe.fit(X_train, y_train)
        best_pipe = pipe
        best_params = {}
        inner_best_score = None

    # -- Evaluate (block level) --------------------------------------------
    y_test_b, y_pred_test, y_prob = predict_blocks(
        best_pipe, X_test, y_test, blocks_test)
    y_train_b, y_pred_train, _ = predict_blocks(
        best_pipe, X_train, y_train, blocks_train)
    # Block ids in the order aggregate_windows_to_blocks emits them.
    test_block_ids = list(dict.fromkeys(blocks_test))

    if model_name == "xgb":
        # Map predictions and labels back to original label space (e.g.
        # {0,1} -> {1,3} for Case 0).  Predictions can only be values
        # the model was trained on, so the inverse map always covers them.
        # y_test classes not seen in y_train would break this mapping;
        # XGB only runs on Cases 0-2 (CASE_MODELS), where train/test share
        # the same class set by construction, so this should never trigger.
        unmapped = set(np.unique(y_test_b)) - set(xgb_inverse_map.keys())
        assert not unmapped, (
            f"y_test contains classes {unmapped} absent from y_train — "
            f"cannot invert XGB label map. This should not happen for "
            f"Cases 0-2; check fold construction."
        )
        y_pred_test  = np.array([xgb_inverse_map[v] for v in y_pred_test])
        y_pred_train = np.array([xgb_inverse_map[v] for v in y_pred_train])
        y_train_b = np.array([xgb_inverse_map[v] for v in y_train_b])
        y_test_b  = np.array([xgb_inverse_map[v] for v in y_test_b])

    classes = sorted(np.unique(np.concatenate([y_train_b, y_test_b])))
    report = classification_report(
        y_test_b, y_pred_test, output_dict=True, zero_division=0,
    )

    metrics = {
        # ── Test metrics (one observation per block) ──
        "accuracy":            float(accuracy_score(y_test_b, y_pred_test)),
        "balanced_accuracy":   float(balanced_accuracy_score(y_test_b, y_pred_test)),
        "f1_macro":            float(f1_score(y_test_b, y_pred_test,
                                              average="macro", zero_division=0)),
        "f1_weighted":         float(f1_score(y_test_b, y_pred_test,
                                              average="weighted", zero_division=0)),
        "precision_macro":     float(precision_score(y_test_b, y_pred_test,
                                                     average="macro", zero_division=0)),
        "recall_macro":        float(recall_score(y_test_b, y_pred_test,
                                                  average="macro", zero_division=0)),
        "cohen_kappa":         float(cohen_kappa_score(y_test_b, y_pred_test)),
        # ── Train metrics (for overfitting diagnosis) ──
        "train_accuracy":      float(accuracy_score(y_train_b, y_pred_train)),
        "train_f1_macro":      float(f1_score(y_train_b, y_pred_train,
                                              average="macro", zero_division=0)),
    }

    # AUC-ROC from the block-level mean probabilities
    try:
        if y_prob is not None and len(y_prob):
            if len(classes) == 2:
                y_test_bin = (np.array(y_test_b) == classes[1]).astype(int)
                metrics["auc_roc"] = float(roc_auc_score(
                    y_test_bin, y_prob[:, 1]))
            else:
                from sklearn.preprocessing import label_binarize
                y_test_bin = label_binarize(y_test_b, classes=classes)
                metrics["auc_roc"] = float(roc_auc_score(
                    y_test_bin, y_prob, multi_class="ovr", average="macro"))
        else:
            metrics["auc_roc"] = float("nan")
    except ValueError:
        metrics["auc_roc"] = float("nan")

    if inner_best_score is not None:
        metrics["inner_cv_f1_macro"] = float(inner_best_score)

    # Per-class breakdown
    for cls in classes:
        cls_s = str(cls)
        if cls_s in report:
            metrics[f"f1_class{cls}"]        = report[cls_s]["f1-score"]
            metrics[f"precision_class{cls}"] = report[cls_s]["precision"]
            metrics[f"recall_class{cls}"]    = report[cls_s]["recall"]

    metrics["confusion_matrix"] = confusion_matrix(
        y_test_b, y_pred_test, labels=classes,
    ).tolist()
    # Block counts, so they mean the same thing as in the DL models.
    metrics["n_train"] = len(y_train_b)
    metrics["n_test"]  = len(y_test_b)
    metrics["n_train_windows"] = len(y_train)
    metrics["n_test_windows"]  = len(y_test)
    # Raw test predictions for post-hoc analysis; excluded from the metrics
    # CSV and never read back by the pipeline.
    metrics["_predictions"] = pack_predictions(
        y_test_b, y_pred_test, y_prob, classes, unit_ids=test_block_ids,
    )

    return best_pipe, metrics, best_params


def _min_class_count(y):
    """Minimum number of samples in any class (for safe CV splitting)."""
    _, counts = np.unique(y, return_counts=True)
    return int(counts.min())


# ═══════════════════════════════════════════════════════════════════════════
# Case-level runner
# ═══════════════════════════════════════════════════════════════════════════

def should_skip_model(model_name, case_num, output_root):
    """Check whether a model can be skipped based on FORCE_RETRAIN config.

    Returns (skip: bool, reason: str).
    A model is skipped when:
      - FORCE_RETRAIN is not None (selective mode is active), AND
      - the model is NOT in the FORCE_RETRAIN list, AND
      - its summary file already exists on disk.
    """
    if FORCE_RETRAIN is None:
        return False, "FORCE_RETRAIN is None → retrain all"

    result_dir = Path(output_root) / RESULTS_DIR / f"case{case_num}"
    summary_file = result_dir / f"{model_name}_summary.json"

    if model_name in FORCE_RETRAIN:
        return False, f"listed in FORCE_RETRAIN → will retrain"

    if summary_file.exists():
        return True, f"results exist and not in FORCE_RETRAIN → skip"

    return False, "no existing results → will train"


def run_case(df, feature_cols, split_def, model_name, output_root,
             save_models=True, fold_features=None):
    """Run all folds for one (case × model).

    *feature_cols* is the candidate pool.  When *fold_features* is given it maps
    fold_id -> the feature names that fold's own training rows selected, and
    each fold trains on those columns only; otherwise every fold uses the whole
    pool.  See fold_selection.py.

    Returns (fold_results_list, summary_dict) or (None, None) if skipped.
    """
    case_num  = split_def["case"]
    folds     = split_def["folds"]

    # ── Check whether this model should be skipped ───────────────────
    skip, reason = should_skip_model(model_name, case_num, output_root)
    if skip:
        log.info(f"  {model_name:8s}  SKIP  (case {case_num}: {reason})")
        return None, None

    model_dir  = Path(output_root) / MODELS_DIR  / f"case{case_num}"
    result_dir = Path(output_root) / RESULTS_DIR / f"case{case_num}"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    X = df[feature_cols].values.astype(float)
    y = df[LABEL_COL].values.astype(int)
    col_pos = {name: i for i, name in enumerate(feature_cols)}

    # Create unique block group IDs for the inner CV.
    # Windows from the same physical (sub-)block stay together to
    # prevent within-block autocorrelation from inflating tuning scores.
    #
    # When sub_block_idx is present (N_SUBBLOCKS_PER_BLOCK > 1),
    # the grouping granularity matches the sub-block level used in
    # the outer split — so the inner CV respects the same grouping.
    if "block_idx" in df.columns:
        key_parts = [
            df["sub"].astype(str),
            df["ses"].astype(str),
            df["block_idx"].astype(str),
        ]
        if "sub_block_idx" in df.columns:
            key_parts.append(df["sub_block_idx"].astype(str))
        group_keys = key_parts[0].str.cat(key_parts[1:], sep="_")
        groups = pd.factorize(group_keys)[0]
    else:
        groups = None

    # Evaluation unit: the physical block, matching what the DL models use
    # (dl_utils.group_windows_to_blocks groups by sub/ses/block_idx and
    # ignores sub_block_idx).  Deliberately *not* the same key as `groups`
    # above, which may be finer-grained for the inner CV.
    block_ids = (df["sub"].astype(str) + "_" + df["ses"].astype(str)
                 + "_" + df["block_idx"].astype(str)).to_numpy()

    fold_results = []
    all_best_params = []
    all_pred_rows = []
    log_every = max(1, len(folds) // 10)

    for i, fold in enumerate(folds):
        fold_id  = fold["fold_id"]
        train_i  = fold["train_idx"]
        test_i   = fold["test_idx"]

        groups_train = groups[train_i] if groups is not None else None

        if fold_features is not None:
            sel = np.array([col_pos[n] for n in fold_features[fold_id]])
            Xf = X[:, sel]
        else:
            Xf = X

        best_pipe, metrics, best_params = train_fold(
            Xf[train_i], y[train_i],
            Xf[test_i],  y[test_i],
            model_name,
            groups_train=groups_train,
            blocks_train=block_ids[train_i],
            blocks_test=block_ids[test_i],
        )

        preds = metrics.pop("_predictions", None)
        if preds is not None:
            all_pred_rows.extend(prediction_rows(
                fold_id, model_name, preds, unit_level="block",
            ))

        if save_models:
            joblib.dump(best_pipe, model_dir / f"{fold_id}_{model_name}.joblib")

        result = {"fold_id": fold_id, "model": model_name, **metrics}
        for key in ("sub", "ses", "fold_k", "left_out_sub", "direction"):
            if key in fold:
                result[key] = fold[key]
        fold_results.append(result)
        all_best_params.append({"fold_id": fold_id, **best_params})

        if (i + 1) % log_every == 0 or i == len(folds) - 1:
            gap = metrics["train_accuracy"] - metrics["accuracy"]
            log.info(
                f"    [{i+1:>4d}/{len(folds)}] {fold_id}: "
                f"acc={metrics['accuracy']:.3f} (train={metrics['train_accuracy']:.3f} "
                f"Δ={gap:+.3f})  F1m={metrics['f1_macro']:.3f}"
            )

    # ── Persist per-fold metrics ─────────────────────────────────────
    csv_rows = [drop_private_keys(r) for r in fold_results]
    metrics_df = pd.DataFrame(csv_rows)
    metrics_df.to_csv(
        result_dir / f"{model_name}_fold_metrics.csv",
        index=False, float_format="%.4f",
    )

    write_fold_predictions(all_pred_rows, result_dir, model_name)

    # ── Persist best params per fold ─────────────────────────────────
    with open(result_dir / f"{model_name}_best_params.json", "w") as f:
        json.dump(all_best_params, f, indent=2, default=str)

    # ── Aggregate summary ────────────────────────────────────────────
    num_cols = [c for c in metrics_df.select_dtypes("number").columns
                if c not in ("fold_k", "n_train", "n_test",
                             "n_train_windows", "n_test_windows")]
    summary = {"case": case_num, "model": model_name,
               "n_folds": len(folds)}
    for col in num_cols:
        vals = metrics_df[col].dropna()
        summary[f"{col}_mean"] = round(float(vals.mean()), 4)
        summary[f"{col}_std"]  = round(float(vals.std()),  4)

    with open(result_dir / f"{model_name}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    log.info(
        f"  {model_name:8s}  "
        f"acc={summary['accuracy_mean']:.3f}±{summary['accuracy_std']:.3f}  "
        f"F1m={summary['f1_macro_mean']:.3f}±{summary['f1_macro_std']:.3f}  "
        f"train_acc={summary['train_accuracy_mean']:.3f}±{summary['train_accuracy_std']:.3f}"
    )

    return fold_results, summary


# ═══════════════════════════════════════════════════════════════════════════
# Training plan preview
# ═══════════════════════════════════════════════════════════════════════════

def log_training_plan(cases_and_models, output_root):
    """Log which (case, model) pairs will train vs skip.

    Call this at the start of a run to give a clear summary before any
    heavy computation begins.

    Parameters
    ----------
    cases_and_models : list[tuple[int, str]]
        Each entry is (case_num, model_name).
    output_root : str | Path
        Root output directory (same one passed to run_case / run_attention_case).
    """
    will_train = []
    will_skip  = []

    for case_num, model_name in cases_and_models:
        skip, reason = should_skip_model(model_name, case_num, output_root)
        entry = f"  case {case_num:d} / {model_name:10s}  — {reason}"
        if skip:
            will_skip.append(entry)
        else:
            will_train.append(entry)

    log.info("=" * 64)
    log.info("TRAINING PLAN")
    if FORCE_RETRAIN is None:
        log.info("  FORCE_RETRAIN = None → retraining everything")
    else:
        log.info(f"  FORCE_RETRAIN = {FORCE_RETRAIN}")
    log.info("-" * 64)

    if will_train:
        log.info(f"WILL TRAIN ({len(will_train)}):")
        for line in will_train:
            log.info(line)
    if will_skip:
        log.info(f"WILL SKIP  ({len(will_skip)}):")
        for line in will_skip:
            log.info(line)

    log.info("=" * 64)
    return will_train, will_skip