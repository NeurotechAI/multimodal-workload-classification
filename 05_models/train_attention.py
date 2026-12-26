"""
train_attention.py — Temporal Attention model for block-level classification.
================================================================================
Groups consecutive windows within each block into temporal sequences,
then classifies each block using a Transformer Encoder with self-attention.

Architecture:
    Input (seq_len x n_features)
      -> Linear projection to d_model
      -> Learnable positional encoding
      -> TransformerEncoder (self-attention layers)
      -> Mean pooling over non-padded positions
      -> LayerNorm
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

class TemporalAttentionClassifier(nn.Module):
    """Transformer Encoder for temporal block classification."""

    def __init__(self, n_features, n_classes, d_model=64, nhead=4,
                 num_layers=2, dim_feedforward=256, dropout=0.1,
                 max_seq_len=100):
        super().__init__()
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_encoding = nn.Parameter(
            torch.randn(1, max_seq_len, d_model) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers
        )
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, x, src_key_padding_mask=None):
        """
        x : (batch, seq_len, n_features)
        src_key_padding_mask : (batch, seq_len) — True for padded positions
        """
        x = self.input_proj(x)
        x = x + self.pos_encoding[:, :x.size(1), :]
        x = self.transformer(x, src_key_padding_mask=src_key_padding_mask)

        if src_key_padding_mask is not None:
            valid = (~src_key_padding_mask).unsqueeze(-1).float()
            x = (x * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1)
        else:
            x = x.mean(dim=1)

        x = self.norm(x)
        return self.classifier(x)


# ═══════════════════════════════════════════════════════════════════════════
# Config search space
# ═══════════════════════════════════════════════════════════════════════════

ATTENTION_CONFIGS = [
    {"d_model": 32,  "nhead": 4, "num_layers": 2, "dim_feedforward": 128,
     "dropout": 0.4, "lr": 1e-3, "weight_decay": 1e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.2},
    {"d_model": 64,  "nhead": 4, "num_layers": 2, "dim_feedforward": 256,
     "dropout": 0.4, "lr": 5e-4, "weight_decay": 1e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.2},
    {"d_model": 32,  "nhead": 4, "num_layers": 1, "dim_feedforward": 128,
     "dropout": 0.5, "lr": 1e-3, "weight_decay": 5e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.3},
    {"d_model": 64,  "nhead": 4, "num_layers": 2, "dim_feedforward": 256,
     "dropout": 0.3, "lr": 1e-3, "weight_decay": 1e-3, "label_smoothing": 0.1,
     "mixup_alpha": 0.2},
    {"d_model": 64,  "nhead": 4, "num_layers": 2, "dim_feedforward": 256,
     "dropout": 0.5, "lr": 5e-4, "weight_decay": 1e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.3},
    {"d_model": 32,  "nhead": 4, "num_layers": 2, "dim_feedforward": 128,
     "dropout": 0.5, "lr": 1e-3, "weight_decay": 1e-2, "label_smoothing": 0.1,
     "mixup_alpha": 0.0},
]


# ═══════════════════════════════════════════════════════════════════════════
# Training loop
# ═══════════════════════════════════════════════════════════════════════════

def _train_one_config(train_seqs, train_labels, val_seqs, val_labels,
                      n_features, n_classes, config,
                      max_epochs=150, patience=20):
    """Train a single attention config; return (best_val_f1, state_dict, model)."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    model = TemporalAttentionClassifier(
        n_features=n_features,
        n_classes=n_classes,
        d_model=config["d_model"],
        nhead=config["nhead"],
        num_layers=config["num_layers"],
        dim_feedforward=config["dim_feedforward"],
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
        optimizer, T_max=max_epochs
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

def train_attention_fold(df, feature_cols, train_idx, test_idx):
    """Train Attention model for one fold with config selection.

    Returns (metrics_dict, config_info_dict, model).
    """
    data = prepare_fold_data(df, feature_cols, train_idx, test_idx)

    best_config, best_f1, skipped, n_val = select_or_default_config(
        data["train_seqs"], data["train_labels"],
        data["n_features"], data["n_classes"],
        ATTENTION_CONFIGS, _train_one_config,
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
        "d_model": best_config["d_model"],
        "nhead": best_config["nhead"],
        "num_layers": best_config["num_layers"],
        "dim_feedforward": best_config["dim_feedforward"],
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

def run_attention_case(df, feature_cols, split_def, output_root,
                       save_models=True, fold_features=None):
    """Run all folds for one case with the Attention model."""
    return run_dl_case(
        df, feature_cols, split_def, "attention", output_root,
        train_fold_fn=train_attention_fold,
        save_models=save_models,
        fold_features=fold_features,
    )
