"""
train_eegnet.py — EEGNet for block-level workload classification.
=================================================================
Implements EEGNet (Lawhern et al., 2018) operating on raw preprocessed
EEG signals (22 channels, 256 Hz, 1-40 Hz bandpass, average reference).

Each window of raw EEG forms a (1, 22, T) tensor where T = fs * window_s.
Classification is window-level during training; at test time, window
predictions are aggregated to block-level via mean probability pooling.

Architecture (following Lawhern et al., 2018):
    Input (1 x n_channels x T)
      -> Temporal Conv2D (fs/2 kernel)  — temporal EEG patterns
      -> BatchNorm -> DepthwiseConv2D   — spatial cross-channel filters
      -> BatchNorm -> ELU -> AvgPool -> Dropout
      -> SeparableConv2D (fs/8 kernel)  — higher-level features
      -> BatchNorm -> ELU -> AvgPool -> Dropout
      -> AdaptiveAvgPool -> Linear classifier
"""

import logging
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config_models import RANDOM_SEED, PROCESSED_EEG_ROOT
from dl_utils import (
    DEVICE,
    build_label_mapping,
    compute_fold_metrics,
    make_class_weights,
    run_dl_case,
    stratified_block_split,
    MIN_VAL_BLOCKS_FOR_SELECTION,
    SEARCH_MAX_EPOCHS,
    SEARCH_PATIENCE,
)
from eeg_dataset import (
    EEG_FS,
    RawEEGDataset,
    collate_raw_eeg,
    load_raw_eeg_for_fold,
    aggregate_windows_to_blocks,
)

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════

class EEGNetClassifier(nn.Module):
    """EEGNet for raw multi-channel EEG (Lawhern et al., 2018).

    Kernel sizes are derived from the sampling rate following the
    original paper's recommendations: temporal kernel = fs/2,
    separable kernel = fs/8.
    """

    def __init__(self, n_channels, n_classes, F1=8, D=2, dropout=0.25,
                 fs=EEG_FS):
        super().__init__()
        F2 = F1 * D
        temporal_kernel = fs // 2
        sep_kernel = fs // 8

        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, temporal_kernel),
                      padding=(0, temporal_kernel // 2), bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F2, (n_channels, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 4)),
            nn.Dropout(dropout),
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(F2, F2, (1, sep_kernel),
                      padding=(0, sep_kernel // 2), groups=F2, bias=False),
            nn.Conv2d(F2, F2, 1, bias=False),
            nn.BatchNorm2d(F2),
            nn.ELU(),
            nn.AvgPool2d((1, 8)),
            nn.Dropout(dropout),
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(F2, n_classes)

    def forward(self, x, src_key_padding_mask=None):
        """x : (batch, 1, n_channels, T)."""
        x = self.block1(x)
        x = self.block2(x)
        x = self.pool(x)
        x = x.flatten(1)
        return self.classifier(x)


# ═══════════════════════════════════════════════════════════════════════════
# Config search space
# ═══════════════════════════════════════════════════════════════════════════

EEGNET_CONFIGS = [
    {"F1": 8,  "D": 2, "dropout": 0.25,
     "lr": 1e-3, "weight_decay": 1e-4},
    {"F1": 8,  "D": 2, "dropout": 0.5,
     "lr": 5e-4, "weight_decay": 1e-3},
    {"F1": 8,  "D": 4, "dropout": 0.25,
     "lr": 1e-3, "weight_decay": 1e-4},
]


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════

def _train_one_config(train_segs, train_labels, val_segs, val_labels,
                      n_channels, n_classes, config,
                      max_epochs=150, patience=20, val_block_ids=None):
    """Train one EEGNet config; return (best_val_f1, state_dict, model)."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    model = EEGNetClassifier(
        n_channels=n_channels, n_classes=n_classes,
        F1=config["F1"], D=config["D"], dropout=config["dropout"],
    ).to(DEVICE)

    train_ds = RawEEGDataset(train_segs, train_labels, augment=True)
    val_ds = RawEEGDataset(val_segs, val_labels)

    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True,
        collate_fn=collate_raw_eeg)
    val_loader = DataLoader(
        val_ds, batch_size=128, shuffle=False,
        collate_fn=collate_raw_eeg)

    weights = make_class_weights(train_labels, n_classes)
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=config.get("label_smoothing", 0.0))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"], weight_decay=config["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs)

    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_state = None
    no_improve = 0

    for epoch in range(max_epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(x), y)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            scheduler.step()

        model.eval()
        all_probs, all_true = [], []
        with torch.no_grad():
            for x, y in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    logits = model(x.to(DEVICE))
                probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
                all_probs.append(probs)
                all_true.extend(y.numpy())
        all_probs = np.vstack(all_probs)

        if val_block_ids is not None:
            block_preds, block_true, _ = aggregate_windows_to_blocks(
                all_probs, all_true, val_block_ids)
            from sklearn.metrics import f1_score as f1
            val_f1 = f1(block_true, block_preds,
                        average="macro", zero_division=0)
        else:
            from sklearn.metrics import f1_score as f1
            val_f1 = f1(all_true, all_probs.argmax(axis=1),
                        average="macro", zero_division=0)

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    return best_val_f1, best_state, model


# ═══════════════════════════════════════════════════════════════════════════
# Config selection (block-aware for window-level model)
# ═══════════════════════════════════════════════════════════════════════════

def _select_config(train_segs, train_labels, train_block_ids,
                   n_channels, n_classes, configs, default_idx=0):
    """Block-aware config selection for window-level EEGNet."""
    unique_blocks = list(dict.fromkeys(train_block_ids))
    block_label_map = {}
    for bid, lbl in zip(train_block_ids, train_labels):
        block_label_map[bid] = lbl

    n_blocks = len(unique_blocks)
    block_labels = [block_label_map[b] for b in unique_blocks]

    n_val_blocks = 0
    if n_blocks >= MIN_VAL_BLOCKS_FOR_SELECTION + 2:
        _, val_block_idx = stratified_block_split(
            unique_blocks, block_labels, val_fraction=0.2,
            min_per_class=1, seed=RANDOM_SEED)
        val_block_set = {unique_blocks[i] for i in val_block_idx}
        n_val_blocks = len(val_block_set)
    else:
        val_block_set = set()

    if n_val_blocks < MIN_VAL_BLOCKS_FOR_SELECTION:
        log.info(f"      (n_blocks={n_blocks}, n_val={n_val_blocks} "
                 f"< {MIN_VAL_BLOCKS_FOR_SELECTION}) -> default config")
        return configs[default_idx], float("nan"), True, n_val_blocks

    it_segs, it_lbl = [], []
    iv_segs, iv_lbl, iv_bids = [], [], []
    for seg, lbl, bid in zip(train_segs, train_labels, train_block_ids):
        if bid in val_block_set:
            iv_segs.append(seg)
            iv_lbl.append(lbl)
            iv_bids.append(bid)
        else:
            it_segs.append(seg)
            it_lbl.append(lbl)

    best_f1, best_config = -1.0, configs[default_idx]
    for cfg in configs:
        vf1, _, _ = _train_one_config(
            it_segs, it_lbl, iv_segs, iv_lbl,
            n_channels, n_classes, cfg,
            max_epochs=SEARCH_MAX_EPOCHS,
            patience=SEARCH_PATIENCE,
            val_block_ids=iv_bids)
        cfg_desc = f"F1={cfg['F1']} D={cfg['D']} drop={cfg['dropout']}"
        log.info(f"      config {cfg_desc}: val_f1={vf1:.3f}")
        if vf1 > best_f1:
            best_f1 = vf1
            best_config = cfg

    return best_config, best_f1, False, n_val_blocks


def _retrain_final(train_segs, train_labels, train_block_ids,
                   n_channels, n_classes, best_config):
    """Retrain best config with early stopping on a held-out block split."""
    unique_blocks = list(dict.fromkeys(train_block_ids))
    n_blocks = len(unique_blocks)

    if n_blocks >= 6:
        block_label_map = {bid: lbl
                           for bid, lbl in zip(train_block_ids, train_labels)}
        block_labels = [block_label_map[b] for b in unique_blocks]

        _, es_val_idx = stratified_block_split(
            unique_blocks, block_labels, val_fraction=0.15,
            min_per_class=1, seed=RANDOM_SEED + 1)
        es_val_set = {unique_blocks[i] for i in es_val_idx}

        es_t, es_tl, es_v, es_vl, es_vb = [], [], [], [], []
        for seg, lbl, bid in zip(train_segs, train_labels, train_block_ids):
            if bid in es_val_set:
                es_v.append(seg); es_vl.append(lbl); es_vb.append(bid)
            else:
                es_t.append(seg); es_tl.append(lbl)

        log.info(f"      retrain: {len(es_t)} train + "
                 f"{len(es_v)} val windows (early stopping)")
        _, best_state, model = _train_one_config(
            es_t, es_tl, es_v, es_vl,
            n_channels, n_classes, best_config,
            max_epochs=200, patience=30, val_block_ids=es_vb)
    else:
        log.info(f"      retrain: {len(train_segs)} windows, "
                 f"fixed 80 epochs (no ES)")
        _, best_state, model = _train_one_config(
            train_segs, train_labels, train_segs, train_labels,
            n_channels, n_classes, best_config,
            max_epochs=80, patience=80)

    model.load_state_dict(best_state)
    return model


def _predict_windows(model, segments, labels):
    """Window-level inference, returns (probs, preds) arrays."""
    ds = RawEEGDataset(segments, labels)
    loader = DataLoader(ds, batch_size=128, shuffle=False,
                        collate_fn=collate_raw_eeg)
    use_amp = DEVICE.type == "cuda"
    all_probs = []
    model.eval()
    with torch.no_grad():
        for x, _ in loader:
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x.to(DEVICE))
            probs = torch.softmax(logits.float(), dim=1).cpu().numpy()
            all_probs.append(probs)
    all_probs = np.vstack(all_probs)
    return all_probs, all_probs.argmax(axis=1).tolist()


# ═══════════════════════════════════════════════════════════════════════════
# Per-fold entry point
# ═══════════════════════════════════════════════════════════════════════════

def train_eegnet_fold(df, feature_cols, train_idx, test_idx):
    """Train EEGNet on raw EEG for one fold.

    Returns (metrics_dict, config_info_dict, model).
    """
    data = load_raw_eeg_for_fold(
        df, train_idx, test_idx, PROCESSED_EEG_ROOT)

    all_labels, n_classes, label_map, inv_map = build_label_mapping(
        data["train_labels"], data["test_labels"])
    train_labels = [label_map[l] for l in data["train_labels"]]
    test_labels = [label_map[l] for l in data["test_labels"]]

    best_config, best_f1, skipped, n_val = _select_config(
        data["train_segments"], train_labels, data["train_block_ids"],
        data["n_channels"], n_classes, EEGNET_CONFIGS)

    model = _retrain_final(
        data["train_segments"], train_labels, data["train_block_ids"],
        data["n_channels"], n_classes, best_config)
    model.eval()

    # Test: window -> block aggregation
    test_probs, _ = _predict_windows(
        model, data["test_segments"], test_labels)
    block_preds, block_true, block_probs = aggregate_windows_to_blocks(
        test_probs, test_labels, data["test_block_ids"])

    # Train predictions (overfitting diagnostic)
    train_probs, _ = _predict_windows(
        model, data["train_segments"], train_labels)
    train_bpreds, train_btrue, _ = aggregate_windows_to_blocks(
        train_probs, train_labels, data["train_block_ids"])

    y_pred_test = np.array([inv_map[p] for p in block_preds])
    y_true_test = np.array([inv_map[t] for t in block_true])
    y_pred_train = np.array([inv_map[p] for p in train_bpreds])
    y_true_train = np.array([inv_map[t] for t in train_btrue])

    metrics = compute_fold_metrics(
        y_true_test, y_pred_test, y_true_train, y_pred_train,
        all_labels, best_config_f1=best_f1,
        config_selection_skipped=skipped, n_val_blocks=n_val,
        # Block counts: EEGNet already scores blocks (it pools window
        # probabilities above), so the counts should say blocks too.
        n_train=len(set(data["train_block_ids"])),
        n_test=len(set(data["test_block_ids"])),
        y_prob_test=block_probs,
        # aggregate_windows_to_blocks preserves first-appearance order,
        # so de-duplicating the window block ids re-creates the block order.
        unit_ids=list(dict.fromkeys(data["test_block_ids"])),
    )

    config_info = {
        "F1": best_config["F1"],
        "D": best_config["D"],
        "dropout": best_config["dropout"],
        "lr": best_config["lr"],
        "weight_decay": best_config["weight_decay"],
        "config_selection_skipped": skipped,
        "n_val_blocks": n_val,
        "input_channels": data["n_channels"],
        "input_timepoints": data["n_timepoints"],
    }

    return metrics, config_info, model


# ═══════════════════════════════════════════════════════════════════════════
# Case-level runner
# ═══════════════════════════════════════════════════════════════════════════

def run_eegnet_case(df, feature_cols, split_def, output_root,
                    save_models=True, fold_features=None):
    """Run all folds for one case with EEGNet on raw EEG.

    *fold_features* is accepted and deliberately not forwarded: train_eegnet_fold
    reads raw EEG from PROCESSED_EEG_ROOT and never touches the feature table,
    so in-fold feature selection cannot change what this model sees.  EEGNet is
    therefore the one model whose numbers are unaffected by that change.
    """
    return run_dl_case(
        df, feature_cols, split_def, "eegnet", output_root,
        train_fold_fn=train_eegnet_fold,
        save_models=save_models,
    )
