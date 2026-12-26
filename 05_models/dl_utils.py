"""
dl_utils.py — Shared infrastructure for deep learning models.
==============================================================
Dataset handling, block-level sequence construction, preprocessing,
and evaluation infrastructure shared across Attention, EEGNet, and
BiGRU models.

Alongside the metrics, each fold's raw test predictions are written to
``results/caseN/{model}_fold_predictions.csv`` for post-hoc analysis
(see analysis_*.py). That file is write-only from the pipeline's point
of view: nothing reads it back and no metric depends on it.
"""

import json
import logging
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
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

from config_models import (
    LABEL_COL, MODELS_DIR, RESULTS_DIR, RANDOM_SEED,
)

log = logging.getLogger(__name__)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MIN_VAL_BLOCKS_FOR_SELECTION = 4
MIN_POOL_FOR_INNER_SPLIT = 4
MIN_POOL_FOR_ES_SPLIT = 6

SEARCH_MAX_EPOCHS = 60
SEARCH_PATIENCE = 10


# ═══════════════════════════════════════════════════════════════════════════
# Dataset
# ═══════════════════════════════════════════════════════════════════════════

class BlockSequenceDataset(Dataset):
    """Each sample is a block's sequence of window feature vectors."""

    def __init__(self, sequences, labels, augment=False):
        self.sequences = sequences
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        x = torch.tensor(self.sequences[idx], dtype=torch.float32)
        if self.augment:
            x = augment_sequence(x)
        return x, torch.tensor(self.labels[idx], dtype=torch.long)


def collate_block_sequences(batch):
    """Pad sequences to the max length in the batch.

    Returns (padded, labels, mask) where mask is True for padded positions
    (PyTorch convention for src_key_padding_mask).
    """
    seqs, labels = zip(*batch)
    lengths = [s.size(0) for s in seqs]
    max_len = max(lengths)
    n_feat = seqs[0].size(1)

    padded = torch.zeros(len(seqs), max_len, n_feat)
    mask = torch.ones(len(seqs), max_len, dtype=torch.bool)

    for i, (s, l) in enumerate(zip(seqs, lengths)):
        padded[i, :l] = s
        mask[i, :l] = False

    labels = torch.stack(labels)
    return padded, labels, mask


# ═══════════════════════════════════════════════════════════════════════════
# Block grouping and preprocessing
# ═══════════════════════════════════════════════════════════════════════════

def group_windows_to_blocks(df, indices, feature_cols):
    """Group window-level indices into block-level sequences.

    Returns
    -------
    sequences : list[np.ndarray]
        Each (seq_len, n_features), sorted by window_start within each block.
    labels : list[int]
        Block label for each sequence.
    block_ids : list[str]
        Unique block identifier for each sequence.
    """
    sub_df = df.iloc[indices].copy()
    sub_df["_orig_idx"] = indices

    sequences = []
    labels = []
    block_ids = []

    for (sub, ses, bidx), grp in sub_df.groupby(
        ["sub", "ses", "block_idx"], sort=False
    ):
        grp = grp.sort_values("window_start")
        feat_vals = grp[feature_cols].values.astype(float)
        label = int(grp[LABEL_COL].iloc[0])

        sequences.append(feat_vals)
        labels.append(label)
        block_ids.append(f"{sub}_{ses}_{bidx}")

    return sequences, labels, block_ids


def aggregate_windows_to_blocks(window_probs, window_labels, block_ids):
    """Aggregate window-level probabilities to block-level predictions.

    The block is the experimental unit of this study — one n-back block
    is one manipulation of workload and carries one label — so every
    model is scored per block.  Windows are an instrumental partition of
    a block and are strongly autocorrelated, so counting them as
    independent test samples would both answer the wrong question and
    understate the dispersion of the estimate.

    Mean probability (rather than majority vote) keeps the block score
    continuous, which is what AUC, the ROC curve and threshold selection
    need.

    Returns (block_preds, block_true, block_probs), where block_preds
    indexes the columns of ``window_probs`` and blocks come out in
    first-appearance order of ``block_ids``.
    """
    blocks = OrderedDict()
    for i, bid in enumerate(block_ids):
        if bid not in blocks:
            blocks[bid] = {"probs": [], "label": window_labels[i]}
        blocks[bid]["probs"].append(window_probs[i])

    block_preds, block_true, block_probs = [], [], []
    for info in blocks.values():
        avg_prob = np.mean(info["probs"], axis=0)
        block_preds.append(int(np.argmax(avg_prob)))
        block_true.append(info["label"])
        block_probs.append(avg_prob)

    return block_preds, block_true, np.array(block_probs)


def preprocess_sequences(train_seqs, test_seqs):
    """Impute NaN and standardise using training statistics.

    Fits SimpleImputer + StandardScaler on the flattened training windows,
    then transforms both train and test sequences.
    """
    train_flat = np.vstack(train_seqs)

    imputer = SimpleImputer(strategy="median")
    imputer.fit(train_flat)

    scaler = StandardScaler()
    scaler.fit(imputer.transform(train_flat))

    def transform(seqs):
        out = []
        for s in seqs:
            s = imputer.transform(s)
            s = np.nan_to_num(s, nan=0.0, posinf=0.0, neginf=0.0)
            s = scaler.transform(s)
            out.append(s)
        return out

    return transform(train_seqs), transform(test_seqs)


# ═══════════════════════════════════════════════════════════════════════════
# Data augmentation
# ═══════════════════════════════════════════════════════════════════════════

def augment_sequence(x, p=0.5, noise_std=0.05, scale_range=(0.85, 1.15),
                     max_mask_steps=2, feat_drop_p=0.1):
    """Apply random augmentation to a single sequence tensor.

    Applied independently with probability *p* per technique:
      - Gaussian noise injection
      - Per-feature random scaling
      - Temporal step masking (zero-out random time steps)
      - Feature dropout (zero-out random features across all time steps)
    """
    seq_len, n_feat = x.size()

    if torch.rand(1).item() < p:
        x = x + torch.randn_like(x) * noise_std

    if torch.rand(1).item() < p:
        scale = torch.empty(n_feat).uniform_(*scale_range)
        x = x * scale.unsqueeze(0)

    if torch.rand(1).item() < p and seq_len > 2:
        n_mask = torch.randint(1, min(max_mask_steps, seq_len - 1) + 1,
                               (1,)).item()
        mask_idx = torch.randperm(seq_len)[:n_mask]
        x[mask_idx] = 0.0

    if torch.rand(1).item() < p and n_feat > 2:
        feat_mask = torch.rand(n_feat) < feat_drop_p
        if feat_mask.any():
            x[:, feat_mask] = 0.0

    return x


def mixup_batch(x, y, mask, alpha=0.2):
    """Apply mixup to a collated batch.

    Returns (mixed_x, y_a, y_b, lam, mixed_mask) where the loss should be
    computed as ``lam * loss(logits, y_a) + (1-lam) * loss(logits, y_b)``.
    The mixed mask is the union (conservative: only attend where both had data).
    """
    if alpha <= 0:
        return x, y, y, 1.0, mask
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1.0 - lam) * x[index]
    mixed_mask = mask | mask[index]
    return mixed_x, y, y[index], lam, mixed_mask


def build_label_mapping(train_labels, test_labels):
    """Build contiguous 0-based label mapping that preserves order.

    Returns (all_labels_sorted, n_classes, label_map, inv_map).
    """
    all_labels = sorted(set(train_labels + test_labels))
    n_classes = len(all_labels)
    label_map = {orig: new for new, orig in enumerate(all_labels)}
    inv_map = {new: orig for orig, new in label_map.items()}
    return all_labels, n_classes, label_map, inv_map


# ═══════════════════════════════════════════════════════════════════════════
# Stratified block splitting
# ═══════════════════════════════════════════════════════════════════════════

def stratified_block_split(seqs, labels, val_fraction=0.2, min_per_class=1,
                           seed=RANDOM_SEED):
    """Split block sequences into inner-train/val, stratified by class.

    Guarantees at least min_per_class blocks per class in validation
    when the class has enough members.

    Returns (train_idx, val_idx) as lists of positional indices.
    """
    rng = np.random.RandomState(seed)
    labels_arr = np.asarray(labels)
    val_idx, train_idx = [], []

    for cls in np.unique(labels_arr):
        cls_idx = np.where(labels_arr == cls)[0]
        rng.shuffle(cls_idx)
        n_cls = len(cls_idx)
        n_val_cls = int(round(n_cls * val_fraction))
        n_val_cls = max(n_val_cls, min_per_class) if n_cls > min_per_class else 0
        n_val_cls = min(n_val_cls, n_cls - 1) if n_cls > 1 else 0

        val_idx.extend(cls_idx[:n_val_cls].tolist())
        train_idx.extend(cls_idx[n_val_cls:].tolist())

    return train_idx, val_idx


# ═══════════════════════════════════════════════════════════════════════════
# Metrics computation
# ═══════════════════════════════════════════════════════════════════════════

def compute_fold_metrics(y_true, y_pred, y_true_train, y_pred_train,
                         all_labels, best_config_f1=float("nan"),
                         config_selection_skipped=False, n_val_blocks=0,
                         n_train=0, n_test=0, y_prob_test=None,
                         unit_ids=None):
    """Compute classification metrics for a single fold.

    ``unit_ids`` optionally labels each test sample (block id or window
    index).  When given, the raw test predictions are attached to the
    returned dict under the private ``_predictions`` key so the case
    runner can persist them; they are excluded from the metrics CSV and
    do not affect any computed metric.
    """
    classes = sorted(all_labels)
    report = classification_report(
        y_true, y_pred, output_dict=True, zero_division=0,
    )

    metrics = {
        "accuracy":            float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy":   float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro":            float(f1_score(y_true, y_pred,
                                              average="macro", zero_division=0)),
        "f1_weighted":         float(f1_score(y_true, y_pred,
                                              average="weighted", zero_division=0)),
        "precision_macro":     float(precision_score(y_true, y_pred,
                                                      average="macro", zero_division=0)),
        "recall_macro":        float(recall_score(y_true, y_pred,
                                                  average="macro", zero_division=0)),
        "cohen_kappa":         float(cohen_kappa_score(y_true, y_pred)),
        "train_accuracy":      float(accuracy_score(y_true_train, y_pred_train)),
        "train_f1_macro":      float(f1_score(y_true_train, y_pred_train,
                                              average="macro", zero_division=0)),
        "inner_cv_f1_macro":   float(best_config_f1),
        "config_selection_skipped": config_selection_skipped,
        "n_val_blocks": n_val_blocks,
    }

    if y_prob_test is not None and len(y_prob_test) > 0:
        try:
            if len(classes) == 2:
                y_true_bin = (np.asarray(y_true) == classes[1]).astype(int)
                metrics["auc_roc"] = float(roc_auc_score(
                    y_true_bin, y_prob_test[:, 1]))
            else:
                from sklearn.preprocessing import label_binarize
                y_true_bin = label_binarize(y_true, classes=classes)
                metrics["auc_roc"] = float(roc_auc_score(
                    y_true_bin, y_prob_test, multi_class="ovr",
                    average="macro"))
        except ValueError:
            metrics["auc_roc"] = float("nan")
    else:
        metrics["auc_roc"] = float("nan")

    for cls in classes:
        cls_s = str(cls)
        if cls_s in report:
            metrics[f"f1_class{cls}"]        = report[cls_s]["f1-score"]
            metrics[f"precision_class{cls}"] = report[cls_s]["precision"]
            metrics[f"recall_class{cls}"]    = report[cls_s]["recall"]

    metrics["confusion_matrix"] = confusion_matrix(
        y_true, y_pred, labels=classes,
    ).tolist()
    metrics["n_train"] = n_train
    metrics["n_test"]  = n_test
    metrics["_predictions"] = pack_predictions(
        y_true, y_pred, y_prob_test, classes, unit_ids,
    )

    return metrics


# ═══════════════════════════════════════════════════════════════════════════
# Per-fold prediction persistence
# ═══════════════════════════════════════════════════════════════════════════
#
# Predictions are stored purely as an *additional* output: they are never
# read back by the training pipeline and no metric depends on them.  They
# exist so that post-hoc analyses (ROC curves, operating points, per-subject
# pooling, bootstrap CIs) can be computed without retraining anything.

PREDICTION_COLUMNS = [
    "fold_id", "model", "unit_level", "unit_id",
    "sub", "ses", "block_idx", "pos_label",
    "y_true", "y_pred", "y_prob_pos",
]


def pack_predictions(y_true, y_pred, y_prob, classes, unit_ids=None):
    """Bundle a fold's test predictions into a plain, JSON-safe dict."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    pos_label = classes[-1] if len(classes) == 2 else None
    prob_pos = None
    if (pos_label is not None and y_prob is not None
            and len(y_prob) == n and np.ndim(y_prob) == 2
            and np.shape(y_prob)[1] == 2):
        prob_pos = [float(v) for v in np.asarray(y_prob)[:, 1]]

    if unit_ids is None:
        unit_ids = list(range(n))

    return {
        "unit_id": [str(u) for u in unit_ids][:n],
        "y_true": [int(v) for v in y_true],
        "y_pred": [int(v) for v in y_pred],
        "y_prob_pos": prob_pos,
        "pos_label": pos_label,
    }


def parse_block_unit_id(unit_id):
    """Split a ``"<sub>_<ses>_<block_idx>"`` block id into its parts."""
    parts = str(unit_id).rsplit("_", 2)
    if len(parts) == 3:
        return {"sub": parts[0], "ses": parts[1], "block_idx": parts[2]}
    return {"sub": None, "ses": None, "block_idx": None}


def prediction_rows(fold_id, model_name, preds, unit_level, extra_meta=None):
    """Expand one fold's packed predictions into long-format rows.

    ``extra_meta`` maps a column name to a per-sample sequence; it is used
    by the window-level (sklearn) path to attach sub/ses/block_idx, which
    cannot be recovered from the unit id.
    """
    n = len(preds["y_true"])
    probs = preds.get("y_prob_pos")
    rows = []

    for i in range(n):
        unit_id = preds["unit_id"][i]
        row = {
            "fold_id": fold_id,
            "model": model_name,
            "unit_level": unit_level,
            "unit_id": unit_id,
            "sub": None,
            "ses": None,
            "block_idx": None,
            "pos_label": preds.get("pos_label"),
            "y_true": preds["y_true"][i],
            "y_pred": preds["y_pred"][i],
            "y_prob_pos": probs[i] if probs is not None else np.nan,
        }
        if unit_level == "block":
            row.update(parse_block_unit_id(unit_id))
        if extra_meta is not None:
            for col, values in extra_meta.items():
                row[col] = values[i]
        rows.append(row)

    return rows


def write_fold_predictions(rows, result_dir, model_name):
    """Persist long-format per-fold predictions, if any were collected."""
    if not rows:
        return None
    path = Path(result_dir) / f"{model_name}_fold_predictions.csv"
    pd.DataFrame(rows, columns=PREDICTION_COLUMNS).to_csv(
        path, index=False, float_format="%.6f",
    )
    log.info("      predictions -> %s (%d rows)", path.name, len(rows))
    return path


def drop_private_keys(record):
    """Strip non-scalar / private entries before writing the metrics CSV."""
    return {k: v for k, v in record.items()
            if k != "confusion_matrix" and not k.startswith("_")}


# ═══════════════════════════════════════════════════════════════════════════
# Training utilities
# ═══════════════════════════════════════════════════════════════════════════

def make_class_weights(labels, n_classes):
    """Inverse-frequency class weights as a DEVICE tensor."""
    class_counts = np.bincount(labels, minlength=n_classes).astype(float)
    class_counts = np.maximum(class_counts, 1.0)
    weights = torch.tensor(
        len(labels) / (n_classes * class_counts), dtype=torch.float32
    ).to(DEVICE)
    return weights


def evaluate_model(model, data_loader):
    """Run inference and return (predictions, ground_truth, probabilities)."""
    model.eval()
    use_amp = DEVICE.type == "cuda"
    all_preds, all_true, all_probs = [], [], []
    with torch.no_grad():
        for x, y, mask in data_loader:
            x, mask = x.to(DEVICE), mask.to(DEVICE)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x, src_key_padding_mask=mask)
            logits = logits.float()
            preds = logits.argmax(dim=1).cpu().numpy()
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_true.extend(y.numpy())
            all_probs.append(probs)
    all_probs = np.vstack(all_probs) if all_probs else np.empty((0, 0))
    return all_preds, all_true, all_probs


def prepare_fold_data(df, feature_cols, train_idx, test_idx):
    """Shared fold preparation: group, map labels, preprocess.

    Returns a dict with all the data needed for any DL model's training loop.
    """
    train_seqs, train_labels, train_block_ids = group_windows_to_blocks(
        df, train_idx, feature_cols
    )
    test_seqs, test_labels, test_block_ids = group_windows_to_blocks(
        df, test_idx, feature_cols
    )

    all_labels, n_classes, label_map, inv_map = build_label_mapping(
        train_labels, test_labels
    )

    train_labels_mapped = [label_map[l] for l in train_labels]
    test_labels_mapped = [label_map[l] for l in test_labels]

    train_seqs, test_seqs = preprocess_sequences(train_seqs, test_seqs)

    return {
        "train_seqs": train_seqs,
        "test_seqs": test_seqs,
        "train_labels": train_labels_mapped,
        "test_labels": test_labels_mapped,
        "train_block_ids": train_block_ids,
        "test_block_ids": test_block_ids,
        "all_labels": all_labels,
        "n_classes": n_classes,
        "n_features": len(feature_cols),
        "label_map": label_map,
        "inv_map": inv_map,
    }


# ═══════════════════════════════════════════════════════════════════════════
# Config selection infrastructure
# ═══════════════════════════════════════════════════════════════════════════

def select_or_default_config(train_seqs, train_labels, n_features, n_classes,
                             configs, train_one_config_fn,
                             default_idx=0):
    """Select the best config via inner validation, or use a default.

    Parameters
    ----------
    train_one_config_fn : callable
        (train_seqs, train_labels, val_seqs, val_labels,
         n_features, n_classes, config) -> (val_f1, state_dict, model)

    Returns (best_config, best_f1, config_selection_skipped, n_val_blocks).
    """
    n_train = len(train_seqs)
    config_selection_skipped = False
    n_val_blocks = 0

    if n_train >= MIN_POOL_FOR_INNER_SPLIT:
        train_idx_local, val_idx_local = stratified_block_split(
            train_seqs, train_labels, val_fraction=0.2,
            min_per_class=1, seed=RANDOM_SEED,
        )
        n_val_blocks = len(val_idx_local)
    else:
        train_idx_local, val_idx_local = list(range(n_train)), []

    if n_val_blocks < MIN_VAL_BLOCKS_FOR_SELECTION:
        config_selection_skipped = True
        best_config = configs[default_idx]
        best_f1 = float("nan")
        log.info(f"      (n_val_blocks={n_val_blocks} "
                 f"< {MIN_VAL_BLOCKS_FOR_SELECTION}) — using default config")
    else:
        val_seqs = [train_seqs[i] for i in val_idx_local]
        val_labels = [train_labels[i] for i in val_idx_local]
        train_seqs_inner = [train_seqs[i] for i in train_idx_local]
        train_labels_inner = [train_labels[i] for i in train_idx_local]

        best_f1 = -1.0
        best_config = configs[default_idx]

        for cfg in configs:
            val_f1, _, _ = train_one_config_fn(
                train_seqs_inner, train_labels_inner,
                val_seqs, val_labels,
                n_features, n_classes, cfg,
                max_epochs=SEARCH_MAX_EPOCHS,
                patience=SEARCH_PATIENCE,
            )
            cfg_desc = " ".join(f"{k}={v}" for k, v in cfg.items()
                                if k not in ("lr", "weight_decay"))
            log.info(f"      config {cfg_desc}: val_f1={val_f1:.3f} "
                     f"(n_val={n_val_blocks})")
            if val_f1 > best_f1:
                best_f1 = val_f1
                best_config = cfg

    return best_config, best_f1, config_selection_skipped, n_val_blocks


def retrain_with_early_stopping(train_seqs, train_labels, n_features,
                                n_classes, best_config, train_one_config_fn):
    """Retrain best config with an early-stopping hold-out split.

    Uses ~15 % of training blocks for early stopping when the pool is
    large enough; otherwise trains for a fixed epoch budget.
    """
    n_train = len(train_seqs)

    if n_train >= MIN_POOL_FOR_ES_SPLIT:
        es_train_idx, es_val_idx = stratified_block_split(
            train_seqs, train_labels, val_fraction=0.15,
            min_per_class=1, seed=RANDOM_SEED + 1,
        )
        es_train_seqs   = [train_seqs[i] for i in es_train_idx]
        es_train_labels = [train_labels[i] for i in es_train_idx]
        es_val_seqs     = [train_seqs[i] for i in es_val_idx]
        es_val_labels   = [train_labels[i] for i in es_val_idx]
        log.info(f"      retrain: {len(es_train_idx)} train + "
                 f"{len(es_val_idx)} val blocks (early stopping)")
        _, best_state, model = train_one_config_fn(
            es_train_seqs, es_train_labels,
            es_val_seqs, es_val_labels,
            n_features, n_classes, best_config,
            max_epochs=200, patience=30,
        )
    else:
        log.info(f"      retrain: {n_train} blocks, fixed 80 epochs (no ES)")
        _, best_state, model = train_one_config_fn(
            train_seqs, train_labels,
            train_seqs, train_labels,
            n_features, n_classes, best_config,
            max_epochs=80, patience=80,
        )

    model.load_state_dict(best_state)
    return model


# ═══════════════════════════════════════════════════════════════════════════
# Generic case-level runner
# ═══════════════════════════════════════════════════════════════════════════

def run_dl_case(df, feature_cols, split_def, model_name, output_root,
                train_fold_fn, save_models=True, fold_features=None):
    """Run all folds for one case with a deep learning model.

    Parameters
    ----------
    train_fold_fn : callable
        (df, feature_cols, train_idx, test_idx) -> (metrics, config_info, model)
    fold_features : dict | None
        fold_id -> feature names chosen from that fold's training rows.  When
        given, the fold trains on those columns instead of the whole pool; see
        fold_selection.py.

    Returns (fold_results, summary) or (None, None) if skipped.
    """
    from train_evaluate import should_skip_model

    case_num = split_def["case"]
    folds = split_def["folds"]

    skip, reason = should_skip_model(model_name, case_num, output_root)
    if skip:
        log.info(f"  {model_name:8s}  SKIP  (case {case_num}: {reason})")
        return None, None

    model_dir  = Path(output_root) / MODELS_DIR  / f"case{case_num}"
    result_dir = Path(output_root) / RESULTS_DIR / f"case{case_num}"
    model_dir.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=True)

    fold_results = []
    all_best_params = []
    all_pred_rows = []

    for i, fold in enumerate(folds):
        fold_id = fold["fold_id"]
        train_i = fold["train_idx"]
        test_i  = fold["test_idx"]

        log.info(f"    [{i+1}/{len(folds)}] {fold_id}")

        cols = (fold_features[fold_id] if fold_features is not None
                else feature_cols)
        metrics, config_info, model = train_fold_fn(
            df, cols, train_i, test_i,
        )

        preds = metrics.pop("_predictions", None)
        if preds is not None:
            all_pred_rows.extend(prediction_rows(
                fold_id, model_name, preds, unit_level="block",
            ))

        if save_models:
            torch.save(
                model.state_dict(),
                model_dir / f"{fold_id}_{model_name}.pt",
            )

        result = {"fold_id": fold_id, "model": model_name, **metrics}
        for key in ("sub", "ses", "fold_k", "left_out_sub", "direction"):
            if key in fold:
                result[key] = fold[key]
        fold_results.append(result)
        all_best_params.append({"fold_id": fold_id, **config_info})

        gap = metrics["train_accuracy"] - metrics["accuracy"]
        log.info(
            f"      acc={metrics['accuracy']:.3f} "
            f"(train={metrics['train_accuracy']:.3f} Δ={gap:+.3f})  "
            f"F1m={metrics['f1_macro']:.3f}"
        )

    # Persist per-fold metrics
    csv_rows = [drop_private_keys(r) for r in fold_results]
    metrics_df = pd.DataFrame(csv_rows)
    metrics_df.to_csv(
        result_dir / f"{model_name}_fold_metrics.csv",
        index=False, float_format="%.4f",
    )

    write_fold_predictions(all_pred_rows, result_dir, model_name)

    with open(result_dir / f"{model_name}_best_params.json", "w") as f:
        json.dump(all_best_params, f, indent=2, default=str)

    num_cols = [c for c in metrics_df.select_dtypes("number").columns
                if c not in ("fold_k", "n_train", "n_test")]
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
        f"train_acc={summary['train_accuracy_mean']:.3f}"
        f"±{summary['train_accuracy_std']:.3f}"
    )

    return fold_results, summary
