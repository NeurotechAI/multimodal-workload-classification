"""
inner_k_selector.py — Block-level ANOVA feature selection as a pipeline step.
=============================================================================
Moves the "top-k features" choice INSIDE the sklearn pipeline, so that
GridSearchCV can tune k together with the classifier hyperparameters.

Same criterion as 05_models/fold_selection.py: one-way ANOVA F computed on
BLOCK MEANS (one row per block = one independent observation), NaN-aware,
using fold_selection._anova_f_blocks unchanged.  The difference is only
where it runs:

    before : once per outer fold, fixed k = TOP_N_FEATURES (40)
    now    : on every inner-training split and on the final refit, with
             k chosen by the inner CV from K_GRID

How the selector knows the blocks
---------------------------------
sklearn does not pass group labels to transformers, so column 0 of X carries
a numeric block code (added by run_inner_k.py).  fit() uses it to collapse
windows to block means; transform() drops it.  The code is an identifier,
never a feature: it is removed before imputation, scaling and the classifier.

Speed
-----
The F ranking depends only on WHICH training blocks are present, not on k or
on the classifier's hyperparameters.  It is cached per set of blocks, so a
grid of k x C x gamma recomputes the ANOVA once per inner split, not once per
grid point.  (Each joblib worker keeps its own cache.)
"""

import hashlib

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from fold_selection import _anova_f_blocks   # existing 05_models code, unchanged

_RANK_CACHE = {}
_CACHE_MAX = 512


def _ranking(X, y):
    """Feature indices (relative to X[:, 1:]) sorted by block-level ANOVA F, best first."""
    codes = X[:, 0]
    key = (X.shape[1], hashlib.sha1(np.unique(codes).tobytes()).hexdigest())
    hit = _RANK_CACHE.get(key)
    if hit is not None:
        return hit

    feats = pd.DataFrame(X[:, 1:])
    grp = feats.groupby(codes, sort=True)
    M = grp.mean().to_numpy(dtype=float)                       # NaN-aware block means
    yb = pd.Series(np.asarray(y)).groupby(codes, sort=True).first().to_numpy()
    f = _anova_f_blocks(M, yb)
    order = np.argsort(-f, kind="stable")

    if len(_RANK_CACHE) >= _CACHE_MAX:
        _RANK_CACHE.clear()
    _RANK_CACHE[key] = order
    return order


class BlockAnovaSelector(BaseEstimator, TransformerMixin):
    """Keep the top-k features by block-level ANOVA F; drop the block-code column."""

    def __init__(self, k=40):
        self.k = k

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        order = _ranking(X, y)
        self.selected_ = np.sort(order[: min(self.k, len(order))])
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)
        return X[:, 1:][:, self.selected_]
