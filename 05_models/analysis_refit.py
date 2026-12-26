#!/usr/bin/env python3
"""
analysis_refit.py — Re-run the trained pipeline on modified inputs.
===================================================================
Shared machinery for the two analyses that genuinely need to retrain:
the subject-count learning curve and the label-permutation null.

Both reuse the pipeline's own code paths — ``prepare_fold_data``,
``retrain_with_early_stopping``, ``evaluate_model``, ``build_pipeline`` —
so no architecture, preprocessing or split logic is duplicated or
altered here.

One deliberate deviation: the inner configuration search is **not**
repeated.  Each fold is refit with the configuration that the real run
already selected for it (read back from ``{model}_best_params.json``).
Two reasons:

  * *Correctness.*  A learning curve that re-tunes at every training size
    confounds "more subjects" with "better hyperparameter selection", and
    a permutation null that re-tunes on permuted labels measures a
    different procedure at every draw.  Freezing the configuration
    isolates the effect under study.
  * *Cost.*  Each fold trains 6 candidate configurations plus a final
    refit; freezing removes 6 of those 7 trainings, which is what makes
    a 200-permutation null finish overnight instead of over two days.

This is a documented approximation, not a silent one: report it as
"permutation null with the selected configuration held fixed".
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from config_models import (
    LABEL_COL, PRIMARY_RANKING_PATH, RANDOM_SEED, SPLITS_DIR, TOP_N_FEATURES,
    SELECTION_IN_FOLD,
)
from fold_selection import select_for_train_rows
from data_loader import (
    classify_modality, compute_data_hash, get_feature_cols, load_features,
)
from dl_utils import (
    BlockSequenceDataset, aggregate_windows_to_blocks,
    collate_block_sequences, evaluate_model, prepare_fold_data,
    retrain_with_early_stopping,
)
from splits import load_splits

log = logging.getLogger(__name__)

# Models this module can refit.  EEGNet is intentionally excluded: it
# reads raw .fif recordings per fold, which makes hundreds of refits
# impractical, and it is the weakest model in every case anyway.
# lr added 2026-10-28: refit through the generic sklearn path (_refit_ml),
# used by the permutation null and the learning curve of the paper.
REFITTABLE = ["attention", "bigru", "rf", "svm", "lr"]
DL_REFITTABLE = ["attention", "bigru"]

_CONFIG_META_KEYS = {"fold_id", "config_selection_skipped", "n_val_blocks",
                     "input_channels", "input_timepoints"}


# ═══════════════════════════════════════════════════════════════════════════
# Data
# ═══════════════════════════════════════════════════════════════════════════

def load_pipeline_data(features_path, modalities=None):
    """Load features exactly the way ``run_step05.py`` does.

    Under SELECTION_IN_FOLD this returns the candidate *pool*, not a chosen
    subset: refit_fold re-ranks it on whatever training rows it is handed.  That
    matters most for the learning curve, which trains on a shrinking subset of
    subjects -- selecting once up front would let every point on the curve use
    features derived from subjects that point has not seen.
    """
    ranking = pd.read_csv(PRIMARY_RANKING_PATH, sep="\t")
    ranking = ranking.sort_values("rank")
    if modalities:
        ranking = ranking[ranking["feature"].map(classify_modality).isin(modalities)]
    if SELECTION_IN_FOLD:
        selected = ranking["feature"].tolist()
    else:
        selected = ranking["feature"].head(TOP_N_FEATURES).tolist()

    df = load_features(features_path, block_only=True, binary_only=True)
    feature_cols = get_feature_cols(df, selected=selected)
    data_hash = compute_data_hash(df)
    log.info("Loaded %d windows x %d %s (data hash %s)",
             len(df), len(feature_cols),
             "pool features" if SELECTION_IN_FOLD else "features", data_hash)
    return df, feature_cols, data_hash


def load_case_split(case, splits_dir=SPLITS_DIR, data_hash=None):
    return load_splits(case, splits_dir=splits_dir, data_hash=data_hash)


class LabelPermuter:
    """Shuffles block labels **within each subject x session**.

    Permuting globally would also destroy each subject's class balance,
    which makes the null easier to beat and the resulting p-value
    optimistic.  Shuffling within subject x session keeps every subject's
    class proportions and block count exactly as observed, so the null
    isolates the question of interest: does the feature-label association
    carry information beyond subject identity and session?

    The row-to-block mapping is precomputed once, so drawing a
    permutation is a couple of numpy scatters rather than a groupby and
    a full copy of a multi-hundred-megabyte frame — which matters when
    this runs a few hundred times.
    """

    def __init__(self, df):
        keys = (df["sub"].astype(str) + "|" + df["ses"].astype(str) + "|"
                + df["block_idx"].astype(str))
        self.block_of_row, block_keys = pd.factorize(keys, sort=False)

        first_row = pd.Series(np.arange(len(df))).groupby(
            self.block_of_row).first().to_numpy()
        self.block_labels = df[LABEL_COL].to_numpy()[first_row]

        # Blocks grouped by their "sub|ses" prefix — one shuffle per group.
        session_of_block = pd.Series(
            [str(k).rsplit("|", 1)[0] for k in block_keys])
        self.groups = [np.asarray(idx) for idx in
                       session_of_block.groupby(session_of_block)
                       .indices.values()]

    def draw(self, rng):
        """A permuted label vector aligned with the DataFrame's rows."""
        permuted = self.block_labels.copy()
        for group in self.groups:
            permuted[group] = rng.permutation(self.block_labels[group])
        return permuted[self.block_of_row]


def permute_labels_within_subject(df, rng, permuter=None):
    """Convenience wrapper returning a frame with permuted labels.

    Pass a reusable ``LabelPermuter`` when calling this in a loop; the
    returned frame shares its feature columns with ``df`` and only the
    label column is replaced.
    """
    permuter = permuter or LabelPermuter(df)
    out = df.copy(deep=False)
    out[LABEL_COL] = permuter.draw(rng)
    assert out[LABEL_COL].notna().all(), "label permutation left gaps"
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Configurations
# ═══════════════════════════════════════════════════════════════════════════

def _candidate_configs(model_name):
    if model_name == "attention":
        from train_attention import ATTENTION_CONFIGS
        return ATTENTION_CONFIGS
    if model_name == "bigru":
        from train_ordinal import BIGRU_CONFIGS
        return BIGRU_CONFIGS
    return []


def _train_one_config_fn(model_name):
    if model_name == "attention":
        from train_attention import _train_one_config
        return _train_one_config
    if model_name == "bigru":
        from train_ordinal import _train_one_config
        return _train_one_config
    raise ValueError(f"No DL trainer for {model_name}")


def _match_full_config(stored, candidates):
    """Recover the full config dict from the subset persisted per fold.

    ``best_params.json`` only stores the architecture-facing keys, so
    training-time keys such as ``label_smoothing`` and ``mixup_alpha``
    have to be recovered by matching against the candidate list.
    """
    keys = [k for k in stored if k not in _CONFIG_META_KEYS]
    for cfg in candidates:
        if all(k in cfg and cfg[k] == stored[k] for k in keys):
            return dict(cfg)
    if candidates:
        merged = dict(candidates[0])
        merged.update({k: stored[k] for k in keys})
        log.warning("Config for fold %s did not match any candidate; "
                    "merged onto defaults", stored.get("fold_id"))
        return merged
    return {k: stored[k] for k in keys}


def load_fold_configs(results_dir, case, model_name):
    """fold_id -> configuration selected by the real run for that fold."""
    path = Path(results_dir) / f"case{case}" / f"{model_name}_best_params.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found — the analyses reuse the configuration the "
            f"real run selected, so case {case} / {model_name} must have "
            f"been trained first.")
    with open(path) as f:
        stored = json.load(f)

    candidates = _candidate_configs(model_name)
    out = {}
    for entry in stored:
        fold_id = entry["fold_id"]
        if model_name in DL_REFITTABLE:
            out[fold_id] = _match_full_config(entry, candidates)
        else:
            out[fold_id] = {k: v for k, v in entry.items()
                            if k not in _CONFIG_META_KEYS}
    return out


# ═══════════════════════════════════════════════════════════════════════════
# Refit + predict
# ═══════════════════════════════════════════════════════════════════════════

def _refit_dl(model_name, df, feature_cols, train_idx, test_idx, config):
    data = prepare_fold_data(df, feature_cols, train_idx, test_idx)
    if data["n_classes"] < 2:
        return None

    train_one = _train_one_config_fn(model_name)
    model = retrain_with_early_stopping(
        data["train_seqs"], data["train_labels"],
        data["n_features"], data["n_classes"], config, train_one,
    )
    model.eval()

    loader = DataLoader(
        BlockSequenceDataset(data["test_seqs"], data["test_labels"]),
        batch_size=64, shuffle=False, collate_fn=collate_block_sequences,
    )
    preds, true, probs = evaluate_model(model, loader)

    inv = data["inv_map"]
    prob_pos = (probs[:, 1] if probs.ndim == 2 and probs.shape[1] == 2
                else np.full(len(preds), np.nan))
    out = pd.DataFrame({
        "unit_id": data["test_block_ids"],
        "y_true": [inv[t] for t in true],
        "y_pred": [inv[p] for p in preds],
        "y_prob_pos": prob_pos,
    })
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def _refit_ml(model_name, df, feature_cols, train_idx, test_idx, params):
    from train_evaluate import build_pipeline

    # Same casts train_evaluate.run_case applies before fitting.
    X = df[feature_cols].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy().astype(int)

    pipe = build_pipeline(model_name)
    if params:
        pipe.set_params(**params)
    pipe.fit(X[train_idx], y[train_idx])

    classes = list(pipe.classes_)
    prob = pipe.predict_proba(X[test_idx])

    # Pool windows to blocks with the pipeline's own rule, so a refit here
    # is scored exactly the way train_evaluate scores the real run.
    meta = df.iloc[test_idx]
    block_ids = (meta["sub"].astype(str) + "_" + meta["ses"].astype(str)
                 + "_" + meta["block_idx"].astype(str)).tolist()
    pred_idx, block_true, block_prob = aggregate_windows_to_blocks(
        prob, list(y[test_idx]), block_ids)

    return pd.DataFrame({
        "unit_id": list(dict.fromkeys(block_ids)),
        "y_true": block_true,
        "y_pred": [classes[i] for i in pred_idx],
        "y_prob_pos": (block_prob[:, classes.index(max(classes))]
                       if len(classes) == 2
                       else np.full(len(block_true), np.nan)),
    })


def refit_fold(model_name, df, feature_cols, train_idx, test_idx, config):
    """Refit one fold with a fixed configuration; return block predictions.

    Under SELECTION_IN_FOLD *feature_cols* arrives as the candidate pool and the
    top TOP_N_FEATURES are re-ranked here, from *train_idx* only -- so a caller
    that shrinks the training set (the learning curve) gets features derived
    from exactly the data that point of the curve is allowed to see.

    Returns a DataFrame with unit_id / y_true / y_pred / y_prob_pos, or
    ``None`` when the fold degenerates to a single class.
    """
    if SELECTION_IN_FOLD and len(feature_cols) > TOP_N_FEATURES:
        feature_cols = select_for_train_rows(df, list(feature_cols),
                                             train_idx, TOP_N_FEATURES)
    if model_name in DL_REFITTABLE:
        return _refit_dl(model_name, df, feature_cols, train_idx, test_idx,
                         config)
    if model_name in REFITTABLE:
        return _refit_ml(model_name, df, feature_cols, train_idx, test_idx,
                         config)
    raise ValueError(
        f"{model_name} cannot be refit here (supported: {REFITTABLE})")


def subject_of(unit_id):
    return str(unit_id).rsplit("_", 2)[0].zfill(2)


def attach_subject(pred_df):
    pred_df = pred_df.copy()
    pred_df["subject"] = pred_df["unit_id"].map(subject_of)
    return pred_df


# ═══════════════════════════════════════════════════════════════════════════
# Fold-level bookkeeping
# ═══════════════════════════════════════════════════════════════════════════

def subject_index(df):
    """Zero-padded subject id per DataFrame row, as a numpy array."""
    return df["sub"].astype(str).str.zfill(2).to_numpy()


def training_subjects(subject_ids, train_idx):
    return sorted(set(subject_ids[np.asarray(train_idx)]))


def subset_train_indices(subject_ids, train_idx, keep_subjects):
    """Training rows restricted to a subset of subjects."""
    train_idx = np.asarray(train_idx)
    keep = set(keep_subjects)
    mask = np.array([s in keep for s in subject_ids[train_idx]])
    return train_idx[mask].tolist()


def seed_everything(seed=RANDOM_SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
