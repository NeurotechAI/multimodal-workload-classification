"""
eeg_dataset.py — Raw EEG signal loading and dataset for EEGNet.
================================================================
Loads preprocessed EEG FIF files (22 channels, 256 Hz) and segments
them into windows matching the feature extraction grid, enabling
EEGNet to operate on raw multi-channel EEG.

Window-level classification is aggregated to block-level via mean
probability pooling for comparison with other models.
"""

import logging
from pathlib import Path

import mne
import numpy as np
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

EEG_FS = 128


class RawEEGDataset(Dataset):
    """Window-level raw EEG dataset.  Each sample is (1, C, T)."""

    def __init__(self, segments, labels, augment=False):
        self.segments = segments
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        x = torch.tensor(self.segments[idx], dtype=torch.float32)
        x = x.unsqueeze(0)  # (1, C, T)
        if self.augment:
            x = _augment_eeg(x)
        return x, torch.tensor(self.labels[idx], dtype=torch.long)


def _augment_eeg(x, p=0.5, noise_std=0.1, scale_range=(0.9, 1.1)):
    """Random augmentation for standardised EEG tensor (1, C, T)."""
    if torch.rand(1).item() < p:
        x = x + torch.randn_like(x) * noise_std
    if torch.rand(1).item() < p:
        scale = torch.empty(1, x.size(1), 1).uniform_(*scale_range)
        x = x * scale
    if torch.rand(1).item() < p and x.size(2) > 20:
        mask_len = max(1, int(x.size(2) * 0.1 * torch.rand(1).item()))
        start = torch.randint(0, x.size(2) - mask_len, (1,)).item()
        x[:, :, start:start + mask_len] = 0.0
    return x


def collate_raw_eeg(batch):
    """Stack same-length raw EEG samples into a batch."""
    segments, labels = zip(*batch)
    return torch.stack(segments), torch.stack(labels)


# ═══════════════════════════════════════════════════════════════════════════
# Data loading
# ═══════════════════════════════════════════════════════════════════════════

def load_raw_eeg_for_fold(df, train_idx, test_idx, processed_root,
                          fs=EEG_FS):
    """Load raw EEG segments for train and test windows.

    Returns dict with segments (channel-wise standardised), labels,
    block_ids, n_channels, and n_timepoints.
    """
    processed_root = Path(processed_root)

    row0 = df.iloc[train_idx[0]]
    window_dur = row0["window_end"] - row0["window_start"]
    target_samples = int(round(window_dur * fs))

    train_segs, train_labels, train_blocks = _extract_windows(
        df, train_idx, processed_root, fs, target_samples)
    test_segs, test_labels, test_blocks = _extract_windows(
        df, test_idx, processed_root, fs, target_samples)

    train_segs, test_segs = _standardize_channels(train_segs, test_segs)

    log.info(f"      raw EEG: {len(train_segs)} train + {len(test_segs)} "
             f"test windows  ({train_segs[0].shape[0]}ch x {target_samples}t)")

    return {
        "train_segments": train_segs,
        "test_segments": test_segs,
        "train_labels": train_labels,
        "test_labels": test_labels,
        "train_block_ids": train_blocks,
        "test_block_ids": test_blocks,
        "n_channels": train_segs[0].shape[0],
        "n_timepoints": target_samples,
    }


def _extract_windows(df, indices, processed_root, fs, target_samples):
    """Load and crop raw EEG segments for the given DataFrame indices."""
    sub_df = df.iloc[indices]

    fif_cache = {}
    segments, labels, block_ids = [], [], []

    for _, row in sub_df.iterrows():
        sub_str = f"sub-{row['sub']}"
        ses_str = f"ses-{row['ses']}"
        key = (sub_str, ses_str)

        if key not in fif_cache:
            fif_path = (processed_root / sub_str / ses_str / "eeg" /
                        f"{sub_str}_{ses_str}_task-nback_desc-preproc_eeg.fif")
            raw = mne.io.read_raw_fif(
                str(fif_path), preload=True, verbose=False)
            if raw.info["sfreq"] != fs:
                raw.resample(fs, verbose=False)
            fif_cache[key] = raw.get_data()
            log.debug(f"Loaded {fif_path.name} "
                      f"({fif_cache[key].shape[0]}ch, "
                      f"{fif_cache[key].shape[1]} samp)")

        full_data = fif_cache[key]
        start = int(round(row["window_start"] * fs))
        end = min(start + target_samples, full_data.shape[1])

        segment = full_data[:, start:end].copy()
        if segment.shape[1] < target_samples:
            segment = np.pad(
                segment, ((0, 0), (0, target_samples - segment.shape[1])))

        segments.append(segment)
        labels.append(int(row["block_level"]))
        block_ids.append(
            f"{row['sub']}_{row['ses']}_{int(row['block_idx'])}")

    return segments, labels, block_ids


def _standardize_channels(train_segs, test_segs):
    """Channel-wise z-score standardisation fit on training data."""
    train_stack = np.stack(train_segs)          # (N, C, T)
    means = train_stack.mean(axis=(0, 2), keepdims=True)
    stds = np.maximum(train_stack.std(axis=(0, 2), keepdims=True), 1e-8)

    train_out = [(seg - means[0]) / stds[0] for seg in train_segs]
    test_out = [(seg - means[0]) / stds[0] for seg in test_segs]
    return train_out, test_out


# ═══════════════════════════════════════════════════════════════════════════
# Block aggregation
# ═══════════════════════════════════════════════════════════════════════════

# Moved to dl_utils so the sklearn path can reuse it without importing
# mne/torch; re-exported here for the existing EEGNet import site.
from dl_utils import aggregate_windows_to_blocks  # noqa: E402,F401
