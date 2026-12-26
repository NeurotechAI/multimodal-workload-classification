#!/usr/bin/env python3
"""fold_selection.py -- feature selection performed inside the CV loop.

Step 04 ranks features using every block in the dataset.  Feeding the top-N of
that ranking to Step 05 lets the ranking see the test folds before they are
tested, which is selection bias in the sense of Ambroise & McLachlan (2002):
the reported error is optimistic because the features were chosen with
knowledge of the held-out data.

Measured on this dataset the inflation is small but systematic -- +0.015
accuracy on average, inflating in 34 of 40 model x k comparisons (sign test
p < 0.0001).  It is worth removing regardless of size, because "feature
selection outside the cross-validation loop" is a standing methodological
objection that a reader should not have to weigh.

This module re-runs the univariate ANOVA ranking using only each fold's
training rows.  The selection is a deterministic function of (training rows,
pool, k), so it is computed once per (case, k) and cached on disk, then reused
across every model trained on that case.

What is deliberately NOT re-done per fold: the EXCLUDE_* filtering from Step 04
(always-NaN, exact duplicates, non-physiological columns).  Those exclusions
are properties of the instrument, not of the labels, so computing them once
over the whole dataset leaks nothing.

The ranking here is ANOVA F alone -- the same headline criterion as
primary_ranking.tsv, minus the permutation null.  The null costs 1000 ANOVA
passes per fold and its only role at this stage would be to gate the pool; with
a fixed budget of k features taken from the top of the ordering, the gate never
binds (k is far smaller than the number of features that clear it).
"""

import hashlib
import json
import logging
import warnings
from pathlib import Path

import numpy as np

from config_models import LABEL_COL

log = logging.getLogger(__name__)


def _anova_f_blocks(M, y):
    """One-way ANOVA F per column, NaN-aware, vectorised.

    *M* is already one row per block, so each row is one independent
    observation and the statistic needs no further correction.
    """
    classes = np.unique(y)
    ok = ~np.isnan(M)

    n_c, s_c, q_c = [], [], []
    for c in classes:
        m = (y == c)[:, None]
        n_c.append((ok & m).sum(axis=0))
        s_c.append(np.nansum(np.where(m, M, np.nan), axis=0))
        q_c.append(np.nansum(np.where(m, M ** 2, np.nan), axis=0))
    n_c, s_c, q_c = np.array(n_c), np.array(s_c), np.array(q_c)

    N = n_c.sum(axis=0)
    k = len(classes)
    valid = (n_c >= 2).all(axis=0) & (N > k)

    with np.errstate(divide="ignore", invalid="ignore"):
        mu_c = np.where(n_c > 0, s_c / n_c, 0.0)
        mu = np.where(N > 0, s_c.sum(axis=0) / N, 0.0)
        ssb = (n_c * (mu_c - mu[None, :]) ** 2).sum(axis=0)
        ssw = (q_c - n_c * mu_c ** 2).sum(axis=0)
        f = np.where(valid & (ssw > 0),
                     (ssb / (k - 1)) / (ssw / np.maximum(N - k, 1)), 0.0)

    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)


def select_for_train_rows(df, pool, train_idx, k):
    """Rank *pool* on the rows in *train_idx* alone; return the top *k* names.

    The single-fold primitive behind select_per_fold.  Exposed separately for
    the analyses that refit on a subset of the training set (the learning
    curve): those must re-select on whatever subset they actually train on, or
    the features would carry information from subjects the curve is pretending
    it has not seen yet.
    """
    train_idx = np.asarray(train_idx)
    X = df[pool].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy()
    block_ids = (df["sub"].astype(str) + "_" + df["ses"].astype(str)
                 + "_" + df["block_idx"].astype(str)).to_numpy()

    M, yb = _collapse_to_blocks(X, y, block_ids, train_idx)
    f = _anova_f_blocks(M, yb)
    return [pool[i] for i in np.argsort(-f)[:k]]


def _collapse_to_blocks(X, y, block_ids, rows):
    """Mean the given rows down to one row per block, with that block's label."""
    b = block_ids[rows]
    order = np.argsort(b, kind="stable")
    b_sorted = b[order]
    starts = np.flatnonzero(np.r_[True, b_sorted[1:] != b_sorted[:-1]])
    groups = np.split(order, starts[1:])
    # A feature that is NaN across every window of a block yields NaN for that
    # block; _anova_f_blocks masks those out per feature, so the all-NaN slice
    # is expected rather than a problem to report.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        M = np.vstack([np.nanmean(X[rows[g]], axis=0) for g in groups])
    yb = np.array([y[rows[g[0]]] for g in groups])
    return M, yb


def _cache_key(case_num, k, data_hash, pool):
    pool_hash = hashlib.sha256("\n".join(pool).encode()).hexdigest()[:12]
    return f"case{case_num}_k{k}_{data_hash}_{pool_hash}.json"


def select_per_fold(df, pool, split_def, k, data_hash, cache_dir=None):
    """Rank features within each fold's training rows; return the top *k*.

    Returns {fold_id: [feature names]}, ordered best-first.

    The ANOVA is computed over block means rather than raw windows: the ~27
    windows of a block share one label and are not independent observations,
    and scoring them as if they were is what inflated the Step 04 statistics
    before the block-level null was introduced (AUDIT.md H5).
    """
    case_num = split_def["case"]
    cache_path = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / _cache_key(case_num, k, data_hash, pool)
        if cache_path.exists():
            sel = json.loads(cache_path.read_text())
            log.info(f"  In-fold selection: loaded from cache "
                     f"({len(sel)} folds, k={k})")
            return {fid: list(cols) for fid, cols in sel.items()}

    X = df[pool].to_numpy(dtype=float)
    y = df[LABEL_COL].to_numpy()
    block_ids = (df["sub"].astype(str) + "_" + df["ses"].astype(str)
                 + "_" + df["block_idx"].astype(str)).to_numpy()

    folds = split_def["folds"]
    log.info(f"  In-fold selection: ranking {len(pool)} features on the "
             f"training rows of {len(folds)} folds (top {k})")

    selection = {}
    for fold in folds:
        train_i = np.asarray(fold["train_idx"])
        M, yb = _collapse_to_blocks(X, y, block_ids, train_i)
        f = _anova_f_blocks(M, yb)
        selection[fold["fold_id"]] = [pool[i] for i in np.argsort(-f)[:k]]

    if cache_path is not None:
        cache_path.write_text(json.dumps(selection, indent=1))
        log.info(f"  In-fold selection: cached to {cache_path.name}")

    _log_stability(selection, k)
    return selection


def _log_stability(selection, k):
    """Report how much the selected set moves between folds.

    A set that is identical across folds means the in-fold selection changed
    nothing; a set that shares almost nothing means the ranking was unstable
    and the previous single global ranking was overstating its own authority.
    """
    sets = [set(v) for v in selection.values()]
    if len(sets) < 2:
        return
    counts = {}
    for s in sets:
        for feat in s:
            counts[feat] = counts.get(feat, 0) + 1
    n_folds = len(sets)
    always = sum(1 for c in counts.values() if c == n_folds)
    pairwise = []
    for i in range(min(len(sets), 20)):
        for j in range(i + 1, min(len(sets), 20)):
            inter = len(sets[i] & sets[j])
            pairwise.append(inter / k)
    log.info(f"    stability: {always}/{k} features selected in every fold; "
             f"mean pairwise overlap {np.mean(pairwise):.2f}; "
             f"{len(counts)} distinct features used across folds")
