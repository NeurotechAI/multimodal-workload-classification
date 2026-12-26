"""
splits.py — Train/test split generation for the 5 experimental cases.
======================================================================
Binary classification: 1-Back (low) vs 3-Back (high).  Data is filtered
to these two classes before split generation; all cases operate on
the same binary label set.

Each case defines a different generalisation question:

  Case 1  Within-subject, within-session   (3-fold block-stratified CV)
  Case 2  Within-subject, cross-session    (bidirectional)
  Case 3  Cross-subject, within-session    (LOSO-CV per session)
  Case 4  Cross-subject, cross-session     (bidirectional LOSO)
  Case 5  Cross-subject, combined          (LOSO, both sessions pooled)

Splits are saved as JSON so they can be re-used across training runs
without regeneration.  A SHA-256 hash of the key data columns is stored
inside each file; at load-time the hash is verified to catch stale splits.

Case 1 note: uses StratifiedGroupKFold with groups=(block_idx, sub_block_idx)
so that windows from the same (sub-)block are never split across train and
test.  n_splits=3: neutral has 3 blocks per class (6 total after binary
filter) -> 1 block per class per fold, giving balanced binary test sets.
"""

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config_models import N_FOLDS_CASE1, N_SUBBLOCKS_PER_BLOCK, RANDOM_SEED, LABEL_COL, SPLITS_DIR
from data_loader import compute_data_hash

log = logging.getLogger(__name__)


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy scalars and arrays."""
    def default(self, obj):
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# ═══════════════════════════════════════════════════════════════════════════
# Sub-blocking (Case 1 temporal dispersion)
# ═══════════════════════════════════════════════════════════════════════════

def compute_sub_block_idx(df, n_subblocks=N_SUBBLOCKS_PER_BLOCK):
    """Assign each window to a temporal sub-block within its parent block.

    Divides each (sub, ses, block_idx) into *n_subblocks* equal temporal
    slices based on window_start, assigning sub_block_idx ∈ [0, n_subblocks).

    With n_subblocks=1, every window gets sub_block_idx=0 (no-op).

    NOTE: This does NOT create new data or features — it only adds a
    column that changes the grouping unit for CV.  Sub-blocks from the
    same parent block are still highly autocorrelated (~0.8); the benefit
    is that StratifiedGroupKFold can now distribute different temporal
    phases of the session across train/test more evenly.
    """
    if n_subblocks < 1:
        raise ValueError(f"N_SUBBLOCKS_PER_BLOCK must be >= 1, got {n_subblocks}")

    if n_subblocks == 1:
        df["sub_block_idx"] = 0
        return df

    sub_block_indices = np.zeros(len(df), dtype=int)

    for (_sub, _ses, _bidx), grp in df.groupby(["sub", "ses", "block_idx"]):
        t_min = grp["window_start"].min()
        t_max = grp["window_start"].max()

        if t_max == t_min:
            # Single window in block — assign to sub-block 0
            sub_block_indices[grp.index] = 0
        else:
            # Divide the temporal range into n_subblocks equal bins.
            # Add tiny epsilon to t_max so the last sample falls inside
            # the last bin rather than creating an extra bin.
            edges = np.linspace(t_min, t_max + 1e-9, n_subblocks + 1)
            assignments = np.digitize(grp["window_start"].values, edges[1:])
            assignments = np.clip(assignments, 0, n_subblocks - 1)

            # Boundary margin (AUDIT.md R20/I10).  Windows overlap by 20%, so
            # a window whose span straddles an internal sub-block edge shares
            # raw samples with the window on the other side.  Assigning them
            # to different CV groups would put literally identical signal in
            # both train and test -- not merely autocorrelated signal, the
            # same samples.  Mark those windows -1; _case1 drops them.
            if {"window_start", "window_end"}.issubset(grp.columns):
                ws = grp["window_start"].values
                we = grp["window_end"].values
                straddles = np.zeros(len(grp), dtype=bool)
                for edge in edges[1:-1]:          # internal edges only
                    straddles |= (ws < edge) & (we > edge)
                assignments = np.where(straddles, -1, assignments)

            sub_block_indices[grp.index] = assignments

    df["sub_block_idx"] = sub_block_indices
    return df


# ═══════════════════════════════════════════════════════════════════════════
# Case generators
# ═══════════════════════════════════════════════════════════════════════════

def _case1(df):
    """Case 1: 3-fold block-stratified CV within each (subject, session).

    Uses StratifiedGroupKFold with groups derived from (block_idx,
    sub_block_idx) so that all windows belonging to the same (sub-)block
    stay together in either train or test.

    Binary: neutral has 3 blocks per class (6 total), ecologico has 5
    per class (10 total).  With n_splits=3 each fold tests on 1 block
    per class (neutral) or ~2 blocks per class (ecologico).
    """
    folds = []
    n_sub = N_SUBBLOCKS_PER_BLOCK
    sgkf = StratifiedGroupKFold(n_splits=N_FOLDS_CASE1, shuffle=True, random_state=RANDOM_SEED)

    has_subblocks = "sub_block_idx" in df.columns and n_sub > 1

    for sub in sorted(df["sub"].unique()):
        for ses in sorted(df["ses"].unique()):
            mask = (df["sub"] == sub) & (df["ses"] == ses)
            idx = df.index[mask].values

            # Drop windows straddling a sub-block edge; they share raw samples
            # with the neighbouring sub-block (AUDIT.md R20/I10).  No-op when
            # N_SUBBLOCKS_PER_BLOCK == 1, which assigns every window 0.
            if has_subblocks:
                n_before = len(idx)
                idx = idx[df.loc[idx, "sub_block_idx"].values >= 0]
                if len(idx) < n_before:
                    log.info(
                        f"  Case 1 {sub}/{ses}: dropped {n_before - len(idx)} "
                        f"of {n_before} windows straddling a sub-block edge"
                    )

            y = df.loc[idx, LABEL_COL].values

            if len(idx) == 0:
                continue

            # Build group IDs: (block_idx, sub_block_idx) → unique int
            if has_subblocks:
                group_keys = (df.loc[idx, "block_idx"].astype(str) + "_"
                              + df.loc[idx, "sub_block_idx"].astype(str))
                groups = pd.factorize(group_keys)[0]
            else:
                groups = df.loc[idx, "block_idx"].values

            # Sanity check: enough groups per class for n_folds
            unique_classes = np.unique(y)
            n_groups_per_class = min(
                len(np.unique(groups[y == c])) for c in unique_classes
            )
            if n_groups_per_class < N_FOLDS_CASE1:
                log.warning(
                    f"  Case 1 skip {sub}/{ses}: only {n_groups_per_class} "
                    f"groups/class (need {N_FOLDS_CASE1})"
                )
                continue

            if has_subblocks and n_groups_per_class % N_FOLDS_CASE1 != 0:
                log.info(
                    f"  Case 1 {sub}/{ses}: {n_groups_per_class} sub-blocks/class "
                    f"not evenly divisible by {N_FOLDS_CASE1} folds — folds will "
                    f"have unequal test sizes"
                )

            for k, (train_pos, test_pos) in enumerate(
                sgkf.split(idx, y, groups=groups)
            ):
                folds.append({
                    "fold_id": f"sub-{sub}_ses-{ses}_fold-{k}",
                    "sub": sub, "ses": ses, "fold_k": k,
                    "train_idx": idx[train_pos].tolist(),
                    "test_idx":  idx[test_pos].tolist(),
                })
    return folds


def _case2(df):
    """Case 2: within-subject cross-session transfer (bidirectional).

    For each subject, two folds:
      - neutral → ecológico  (lab-to-field transfer)
      - ecológico → neutral  (field-to-lab transfer)

    The 'direction' field in each fold enables separate reporting.
    """
    folds = []
    directions = [
        ("neutral",    "ecologico", "neutral_to_eco"),
        ("ecologico",  "neutral",   "eco_to_neutral"),
    ]
    for sub in sorted(df["sub"].unique()):
        for train_ses, test_ses, direction in directions:
            train_idx = df.index[
                (df["sub"] == sub) & (df["ses"] == train_ses)
            ].values.tolist()
            test_idx = df.index[
                (df["sub"] == sub) & (df["ses"] == test_ses)
            ].values.tolist()

            if train_idx and test_idx:
                folds.append({
                    "fold_id": f"sub-{sub}_{direction}",
                    "sub": sub,
                    "direction": direction,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                })
    return folds


def _case3(df):
    """Case 3: LOSO-CV within each session type."""
    folds = []
    subjects = sorted(df["sub"].unique())

    for ses in sorted(df["ses"].unique()):
        ses_mask = df["ses"] == ses
        for left_out in subjects:
            train_idx = df.index[ses_mask & (df["sub"] != left_out)].values.tolist()
            test_idx = df.index[ses_mask & (df["sub"] == left_out)].values.tolist()

            if train_idx and test_idx:
                folds.append({
                    "fold_id": f"ses-{ses}_loso-sub-{left_out}",
                    "ses": ses, "left_out_sub": left_out,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                })
    return folds


def _case4(df):
    """Case 4: cross-subject cross-session transfer (bidirectional LOSO).

    For each left-out subject, two folds:
      - train=neutral(N-1), test=eco(left-out)    → lab-to-field
      - train=eco(N-1),     test=neutral(left-out) → field-to-lab

    The 'direction' field in each fold enables separate reporting.
    """
    folds = []
    directions = [
        ("neutral",    "ecologico", "neutral_to_eco"),
        ("ecologico",  "neutral",   "eco_to_neutral"),
    ]
    for left_out in sorted(df["sub"].unique()):
        for train_ses, test_ses, direction in directions:
            train_idx = df.index[
                (df["ses"] == train_ses) & (df["sub"] != left_out)
            ].values.tolist()
            test_idx = df.index[
                (df["ses"] == test_ses) & (df["sub"] == left_out)
            ].values.tolist()

            if train_idx and test_idx:
                folds.append({
                    "fold_id": f"loso-sub-{left_out}_{direction}",
                    "left_out_sub": left_out,
                    "direction": direction,
                    "train_idx": train_idx,
                    "test_idx": test_idx,
                })
    return folds


def _case5(df):
    """Case 5: LOSO with both sessions pooled (combined)."""
    folds = []
    for left_out in sorted(df["sub"].unique()):
        train_idx = df.index[df["sub"] != left_out].values.tolist()
        test_idx = df.index[df["sub"] == left_out].values.tolist()

        if train_idx and test_idx:
            folds.append({
                "fold_id": f"loso-sub-{left_out}_combined",
                "left_out_sub": left_out,
                "train_idx": train_idx,
                "test_idx": test_idx,
            })
    return folds


# ═══════════════════════════════════════════════════════════════════════════
# Registry
# ═══════════════════════════════════════════════════════════════════════════

CASE_GENERATORS = {
    1: ("within_subject_within_session", _case1),
    2: ("within_subject_cross_session",  _case2),
    3: ("cross_subject_within_session",  _case3),
    4: ("cross_subject_cross_session",   _case4),
    5: ("cross_subject_combined",        _case5),
}

CASE_DESCRIPTIONS = {
    1: "Within-subject, within-session (3-fold block-stratified CV)",
    2: "Within-subject, cross-session (bidirectional)",
    3: "Cross-subject, within-session (LOSO-CV per session)",
    4: "Cross-subject, cross-session (bidirectional LOSO)",
    5: "Cross-subject, cross-session combined (LOSO, both sessions pooled)",
}


# ═══════════════════════════════════════════════════════════════════════════
# Save / load
# ═══════════════════════════════════════════════════════════════════════════

def generate_and_save_splits(df, output_dir=SPLITS_DIR):
    """Generate splits for all 5 cases and persist them as JSON.

    Also generates split-assignment figures via splits_plots.py (wrapped
    in try/except so a plotting failure never breaks the split generation).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Normalize sub/ses ONCE, before any fold generation ────────────
    # Critical: if sub/ses are normalized after folds are generated,
    # the fold["sub"] strings won't match the DataFrame values and the
    # figures will render empty.
    df["sub"] = df["sub"].astype(str).str.zfill(2)
    df["ses"] = df["ses"].astype(str)

    # ── Compute sub-block indices (used by Case 1) ───────────────────
    n_sub = N_SUBBLOCKS_PER_BLOCK
    df = compute_sub_block_idx(df, n_subblocks=n_sub)

    if n_sub > 1:
        example = df.groupby(["sub", "ses", "block_idx"])["sub_block_idx"].nunique()
        log.info(f"  Sub-blocking: N={n_sub} → "
                 f"{example.median():.0f} sub-blocks/block (median)")

    data_hash = compute_data_hash(df)

    split_defs = {}   # collect for figure generation

    for case_num, (name, gen_fn) in CASE_GENERATORS.items():
        folds = gen_fn(df)

        train_sizes = [len(f["train_idx"]) for f in folds]
        test_sizes  = [len(f["test_idx"])  for f in folds]

        split_def = {
            "case":              case_num,
            "name":              name,
            "description":       CASE_DESCRIPTIONS[case_num],
            "data_hash":         data_hash,
            "n_windows_total":   len(df),
            "n_folds":           len(folds),
            "train_size_range":  [int(min(train_sizes)), int(max(train_sizes))],
            "test_size_range":   [int(min(test_sizes)),  int(max(test_sizes))],
            "folds":             folds,
        }

        if case_num == 1:
            split_def["n_subblocks_per_block"] = n_sub

        out_path = output_dir / f"case{case_num}_{name}.json"
        with open(out_path, "w") as f:
            json.dump(split_def, f, cls=_NumpyEncoder)

        split_defs[case_num] = split_def

        log.info(f"  Case {case_num}: {len(folds):>3d} folds → {out_path.name}")
        log.info(f"    train {min(train_sizes):>6,}–{max(train_sizes):>6,}   "
                 f"test {min(test_sizes):>5,}–{max(test_sizes):>5,}")

    # ── Generate split-assignment figures ─────────────────────────────
    try:
        from splits_plots import generate_split_figures
        figures_dir = output_dir / "figures"
        generate_split_figures(df, split_defs, figures_dir)
        log.info(f"  Split figures saved to {figures_dir}/")
    except Exception as exc:
        log.warning(f"  Could not generate split figures: {exc}")
        log.warning("  (Splits were saved successfully — figures are optional)")


def load_splits(case_num, splits_dir=SPLITS_DIR, data_hash=None):
    """Load a saved split definition, optionally validating the hash."""
    splits_dir = Path(splits_dir)
    matches = list(splits_dir.glob(f"case{case_num}_*.json"))

    if not matches:
        raise FileNotFoundError(
            f"No split file for case {case_num} in {splits_dir}/. "
            f"Run with --generate-splits first."
        )

    with open(matches[0]) as f:
        split_def = json.load(f)

    if data_hash and split_def.get("data_hash") != data_hash:
        raise ValueError(
            f"Data hash mismatch for case {case_num}: "
            f"splits expect {split_def['data_hash']}, data has {data_hash}. "
            f"Regenerate with --generate-splits."
        )

    return split_def