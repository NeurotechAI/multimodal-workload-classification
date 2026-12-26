"""
train_ordinal.py — BiGRU for block-level workload classification.
=================================================================
Bidirectional GRU backbone for temporal sequence processing with
standard cross-entropy classification.

Architecture:
    Input (seq_len x n_features)
      -> Bidirectional GRU  (temporal encoding)
      -> Last hidden state concatenation (forward + backward)
      -> LayerNorm -> Dropout
      -> FC -> ReLU -> Dropout
      -> Linear classifier
"""

import logging
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config_models import RANDOM_SEED
from dl_utils import (
    DEVICE,
    BlockSequenceDataset,
    collate_block_sequences,
    prepare_fold_data,
    select_or_default_config,
    retrain_with_early_stopping,
    compute_fold_metrics,
    evaluate_model,
    make_class_weights,
    mixup_batch,
    run_dl_case,
)

log = logging.getLogger(__name__)


# ═══════════════════════════════════════════════════════════════════════════
# Model
# ═══════════════════════════════════════════════════════════════════════════

class BiGRUClassifier(nn.Module):
    """BiGRU backbone with linear classification head.

    Parameters
    ----------
    n_features : int
        Number of input features per time step.
    n_classes : int
        Number of output classes.
    hidden_dim : int
        GRU hidden dimension (per direction; total = 2 * hidden_dim).
    n_gru_layers : int
        Number of stacked GRU layers.
    dropout : float
        Dropout rate for regularisation.
    """

    def __init__(self, n_features, n_classes, hidden_dim=32,
                 n_gru_layers=1, dropout=0.4):
        super().__init__()

        self.gru = nn.GRU(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if n_gru_layers > 1 else 0.0,
        )

        gru_out_dim = hidden_dim * 2  # bidirectional
        self.norm = nn.LayerNorm(gru_out_dim)
        self.dropout1 = nn.Dropout(dropout)

        self.fc = nn.Sequential(
            nn.Linear(gru_out_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, x, src_key_padding_mask=None):
        """
        x : (batch, seq_len, n_features)
        src_key_padding_mask : (batch, seq_len), True for padded positions.
        """
        if src_key_padding_mask is not None:
            lengths = (~src_key_padding_mask).sum(dim=1).cpu()
            lengths = lengths.clamp(min=1)
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False,
            )
            _, h_n = self.gru(packed)
        else:
            _, h_n = self.gru(x)

        # h_n: (n_layers * 2, batch, hidden_dim) -> take last layer
        h_forward = h_n[-2]   # last layer forward
        h_backward = h_n[-1]  # last layer backward
        h = torch.cat([h_forward, h_backward], dim=1)

        h = self.norm(h)
        h = self.dropout1(h)
        h = self.fc(h)

        return self.classifier(h)


# ═══════════════════════════════════════════════════════════════════════════
# Config search space
# ═══════════════════════════════════════════════════════════════════════════

BIGRU_CONFIGS = [
    {"hidden_dim": 32,  "n_gru_layers": 1, "dropout": 0.5,
     "lr": 1e-3, "weight_decay": 1e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.2},
    {"hidden_dim": 64,  "n_gru_layers": 1, "dropout": 0.5,
     "lr": 5e-4, "weight_decay": 1e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.2},
    {"hidden_dim": 64,  "n_gru_layers": 1, "dropout": 0.4,
     "lr": 1e-3, "weight_decay": 1e-3, "label_smoothing": 0.1,
     "mixup_alpha": 0.2},
    {"hidden_dim": 32,  "n_gru_layers": 1, "dropout": 0.5,
     "lr": 1e-3, "weight_decay": 5e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.3},
    {"hidden_dim": 64,  "n_gru_layers": 2, "dropout": 0.4,
     "lr": 1e-3, "weight_decay": 1e-3, "label_smoothing": 0.1,
     "mixup_alpha": 0.0},
]


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════

def _train_one_config(train_seqs, train_labels, val_seqs, val_labels,
                      n_features, n_classes, config,
                      max_epochs=150, patience=20):
    """Train a single BiGRU config; return (best_val_f1, state_dict, model)."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    model = BiGRUClassifier(
        n_features=n_features,
        n_classes=n_classes,
        hidden_dim=config["hidden_dim"],
        n_gru_layers=config["n_gru_layers"],
        dropout=config["dropout"],
    ).to(DEVICE)

    train_ds = BlockSequenceDataset(train_seqs, train_labels, augment=True)
    val_ds = BlockSequenceDataset(val_seqs, val_labels)

    train_loader = DataLoader(
        train_ds, batch_size=32, shuffle=True,
        collate_fn=collate_block_sequences,
    )
    val_loader = DataLoader(
        val_ds, batch_size=64, shuffle=False,
        collate_fn=collate_block_sequences,
    )

    weights = make_class_weights(train_labels, n_classes)
    criterion = nn.CrossEntropyLoss(
        weight=weights,
        label_smoothing=config.get("label_smoothing", 0.0),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        weight_decay=config["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs,
    )

    use_amp = DEVICE.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_state = None
    no_improve = 0

    mix_alpha = config.get("mixup_alpha", 0.0)

    for epoch in range(max_epochs):
        model.train()
        for x, y, mask in train_loader:
            x, y, mask = x.to(DEVICE), y.to(DEVICE), mask.to(DEVICE)
            if mix_alpha > 0 and x.size(0) > 1:
                x, y_a, y_b, lam, mask = mixup_batch(
                    x, y, mask, alpha=mix_alpha)
            else:
                y_a, y_b, lam = y, y, 1.0
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x, src_key_padding_mask=mask)
                loss = lam * criterion(logits, y_a) + (1.0 - lam) * criterion(logits, y_b)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            scheduler.step()

        model.eval()
        all_preds, all_true, _ = evaluate_model(model, val_loader)

        from sklearn.metrics import f1_score as f1
        val_f1 = f1(all_true, all_preds, average="macro", zero_division=0)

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
# Per-fold entry point
# ═══════════════════════════════════════════════════════════════════════════

def train_bigru_fold(df, feature_cols, train_idx, test_idx):
    """Train BiGRU model for one fold with config selection.

    Returns (metrics_dict, config_info_dict, model).
    """
    data = prepare_fold_data(df, feature_cols, train_idx, test_idx)

    best_config, best_f1, skipped, n_val = select_or_default_config(
        data["train_seqs"], data["train_labels"],
        data["n_features"], data["n_classes"],
        BIGRU_CONFIGS, _train_one_config,
    )

    model = retrain_with_early_stopping(
        data["train_seqs"], data["train_labels"],
        data["n_features"], data["n_classes"],
        best_config, _train_one_config,
    )
    model.eval()

    # Test predictions
    test_ds = BlockSequenceDataset(data["test_seqs"], data["test_labels"])
    test_loader = DataLoader(
        test_ds, batch_size=64, shuffle=False,
        collate_fn=collate_block_sequences,
    )
    all_preds, all_true, test_probs = evaluate_model(model, test_loader)

    # Train predictions (overfitting diagnostic)
    train_ds = BlockSequenceDataset(data["train_seqs"], data["train_labels"])
    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=False,
        collate_fn=collate_block_sequences,
    )
    train_preds, train_true, _ = evaluate_model(model, train_loader)

    # Map back to original labels
    inv = data["inv_map"]
    y_pred_test  = np.array([inv[p] for p in all_preds])
    y_true_test  = np.array([inv[t] for t in all_true])
    y_pred_train = np.array([inv[p] for p in train_preds])
    y_true_train = np.array([inv[t] for t in train_true])

    metrics = compute_fold_metrics(
        y_true_test, y_pred_test, y_true_train, y_pred_train,
        data["all_labels"], best_config_f1=best_f1,
        config_selection_skipped=skipped, n_val_blocks=n_val,
        n_train=len(data["train_seqs"]), n_test=len(data["test_seqs"]),
        y_prob_test=test_probs,
        unit_ids=data["test_block_ids"],
    )

    config_info = {
        "hidden_dim": best_config["hidden_dim"],
        "n_gru_layers": best_config["n_gru_layers"],
        "dropout": best_config["dropout"],
        "lr": best_config["lr"],
        "weight_decay": best_config["weight_decay"],
        "config_selection_skipped": skipped,
        "n_val_blocks": n_val,
    }

    return metrics, config_info, model


# ═══════════════════════════════════════════════════════════════════════════
# Case-level runner
# ═══════════════════════════════════════════════════════════════════════════

def run_bigru_case(df, feature_cols, split_def, output_root,
                   save_models=True, fold_features=None):
    """Run all folds for one case with the BiGRU model."""
    return run_dl_case(
        df, feature_cols, split_def, "bigru", output_root,
        train_fold_fn=train_bigru_fold,
        save_models=save_models,
        fold_features=fold_features,
    )
