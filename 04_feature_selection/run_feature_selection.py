#!/usr/bin/env python3
"""
run_feature_selection.py -- Feature ranking against a block-level null
=======================================================================
Step 04 of the expedienteV2 pipeline.

Applies 5 ranking methods per modality (ET, EEG, ECG) and on the combined
multimodal feature set.  The headline output is primary_ranking.tsv: ANOVA F
with a block-level label-permutation null (permutation p, BH q, and a
max-statistic FWER flag).  The other methods travel alongside it as a
robustness panel.

Methods:
  1. ANOVA F-test           (univariate parametric)     <- primary
  2. Mutual Information      (univariate non-parametric, 30 seeds)
  3. Random Forest importance (multivariate non-linear, permutation)
  4. LDA discriminant coefs   (multivariate linear supervised, shrunk)
  5. PCA variance-weighted    (multivariate linear UNSUPERVISED)

PCA is computed and reported but never sees the label.  No aggregation of
the per-method rankings is produced: equal-weight rank averaging (the retired
Borda Count) assumes the input rankings are noisy views of one true ordering,
and the measured inter-method concordance (Kendall tau -0.07..+0.09)
falsifies that.  See AUDIT.md H1, H2, H3.

Usage:
  # Run all modalities + combined (default):
  python run_feature_selection.py --input_dir data/features --output_dir results/feature_selection

  # Run only one modality:
  python run_feature_selection.py --input_dir data/features --output_dir results/feature_selection --modality et

  # Run only the combined multimodal analysis:
  python run_feature_selection.py --input_dir data/features --output_dir results/feature_selection --modality combined

  # Regenerate plots only (no feature selection), from existing results:
  python run_feature_selection.py --output_dir results/feature_selection --only_plots

Output per analysis:
  {analysis}/primary_ranking.tsv       <- headline: ANOVA F + permutation null
  {analysis}/permutation_null.tsv      <- per-feature p / q / FWER, ANOVA and MI
  {analysis}/fig_permutation_null.png
  {analysis}/scores_anova.tsv
  {analysis}/scores_mi.tsv
  {analysis}/scores_rf.tsv
  {analysis}/scores_lda.tsv
  {analysis}/scores_pca.tsv
  {analysis}/concordance_kendall_tau.tsv
  {analysis}/nan_report.tsv
  {analysis}/report.txt
  {analysis}/fig_method_rankings_top10.png
  {analysis}/fig_method_rankings_top5.png
"""

import argparse
import glob
import logging
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import f_oneway, kendalltau

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.inspection import permutation_importance
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.decomposition import PCA

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# -- Constants ------------------------------------------------------------
META_COLS = {
    "sub", "ses", "window_id", "window_start", "window_end",
    "block_idx", "block_level", "window_type",
    # block-level files carry the span they were computed over
    "span_start", "span_end", "duration",
}

# Columns that must not enter any ranking.  Three disjoint reasons (AUDIT.md R9).
#
# (a) Never computable at the ECG window length in use, so always NaN.
#     _dfa needs N >= 2*win_max = 32 RR intervals; the maximum observed in a
#     10 s window is 21, so the guard at features_ecg.py:161 fires in 100.0%
#     of block windows.
#
# (b) Exact algebraic duplicates of a column already in the pool.  Verified
#     max|difference| == 0.0 on the released table:
#       EEG_*_Ratio_Beta_ThetaAlpha == EEG_*_Engagement_Beta_AlphaTheta
#         features_eeg.py:262 and :265 are the same expression under two
#         names (28 pairs).  The Pope engagement index is kept.
#       HFn == 1 - LFn exactly (sd of the sum = 0.0e+00 over 8051 windows),
#         so the two are affine images and every method here scores them
#         identically.  LFn is kept.
#       EEGREG_*_NChannels are constant montage metadata (zero variance).
#     NOTE: DE_{band} and the reciprocal ratio pairs are deliberately NOT
#     excluded.  DE_ is a log transform, and ANOVA/LDA/PCA are not
#     rank-invariant, so it carries information AbsPower does not
#     (e.g. EEG_Cz_DE_Theta F = 16.5 vs EEG_Cz_AbsPower_Theta_uV2 F = 0.40).
#
# (c) Not physiological measurements.  Signal-quality indices and beat counts
#     belong in a QC sidecar: at a fixed window length a beat count IS heart
#     rate (Spearman(n_beats_total, meanHR_bpm) = +0.92).
EXCLUDE_ALWAYS_NAN = {
    "DFA_alpha1",
}
EXCLUDE_DUPLICATE = {
    "HFn",     # retired in Step 03; kept for older tables
}
EXCLUDE_NON_PHYSIOLOGICAL = {
    # Step 03 now writes these to a separate ecg_qc.tsv sidecar, so most will
    # not appear at all; listed so older feature tables are handled too.
    "pSQI", "kSQI", "pct_clean_beats", "n_beats_clean", "n_beats_total",
    "pct_artefact", "rr_valid_count", "recording_quality", "beat_corr_mean",
    "EEG_spectral_qc_ok",
}
# Suffix rules for the families that cannot be listed by name.
_EXCLUDE_SUFFIXES = (
    "_Ratio_Beta_ThetaAlpha",   # duplicate of _Engagement_Beta_AlphaTheta
    "_NChannels",               # constant montage metadata
)

EXCLUDE_FEATURES = (EXCLUDE_ALWAYS_NAN | EXCLUDE_DUPLICATE
                    | EXCLUDE_NON_PHYSIOLOGICAL)


def is_excluded_feature(col):
    """True if *col* must not enter any ranking.  See the EXCLUDE_* sets."""
    return col in EXCLUDE_FEATURES or col.endswith(_EXCLUDE_SUFFIXES)

LABEL_COL = "block_level"
BINARY_CLASSES = (1, 3)
MI_N_SEEDS = 30
RF_N_ESTIMATORS = 200
RF_N_SPLITS = 5
RANDOM_STATE = 42

# Block-level label-permutation null (AUDIT.md R4/H3).
# The parametric p-value from f_oneway treats each window as an independent
# observation.  It is not: n windows are ~n/24 blocks, each contributing ~24
# overlapping 3 s windows that share a single label.  The block-level null is
# 2.4x (EEG) to 5.3x (ET) wider than the parametric reference.
N_PERM_ANOVA = 1000     # cheap: fully vectorised over features
N_PERM_MI = 200         # expensive: one mutual_info_classif pass per permutation
FDR_ALPHA = 0.05
FWER_ALPHA = 0.05

# File patterns per modality
FILE_PATTERNS = {
    "et":       "**/*_task-nback_et_features.tsv",         # fast, per window
    "et_block": "**/*_task-nback_et_block_features.tsv",   # slow, per block
    "eeg":      "**/*_task-nback_eeg_features.tsv",        # fast, per window
    "ecg":      "**/*_task-nback_ecg_features.tsv",        # slow, per block
    "combined": "**/*_task-nback_multimodal_features.tsv", # both, per window
}

# -- Plot style -----------------------------------------------------------
# Okabe-Ito colorblind-safe palette
OI_COLORS = {
    "anova":  "#E69F00",  # orange
    "mi":     "#56B4E9",  # sky blue
    "rf":     "#009E73",  # green
    "lda":    "#F0E442",  # yellow
    "pca":    "#0072B2",  # blue
}
METHOD_LABELS = {
    "anova": "ANOVA F-test",
    "mi":    "Mutual Information",
    "rf":    "Random Forest",
    "lda":   "LDA",
    "pca":   "PCA",
}
MODALITY_LABELS = {
    "et":       "Eye-tracking (per window)",
    "et_block": "Eye-tracking (per block)",
    "eeg":      "EEG",
    "ecg":      "ECG",
    "combined": "All modalities",
}

DPI = 300
FIG_WIDTH_SINGLE = 90 / 25.4   # 90mm Nature single column
FIG_WIDTH_DOUBLE = 190 / 25.4  # 190mm Nature double column


def setup_plot_style():
    """Set publication-quality matplotlib defaults."""
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Palatino", "Times New Roman", "DejaVu Serif"],
        "font.size": 8.5,
        "axes.titlesize": 9,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7,
        "figure.dpi": DPI,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.05,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


# =====================================================================
#  DATA LOADING
# =====================================================================

def collapse_to_blocks(data):
    """Reduce a window-level table to one row per block.

    Step 03 emits features on two time scales: FAST features per 4 s window,
    and SLOW features (HRV, ocular event rates) per block, broadcast onto that
    block's windows.  Scoring the broadcast rows as independent observations
    is what inflated the previous run's statistics -- ANOVA F rose by a median
    2.26x while eta^2 was unchanged (ratio 0.955), and mutual information by a
    median 12.3x, because the k-NN estimator reads a cluster of exact
    duplicates that necessarily share a block, and therefore a label, as
    perfect local class purity.  Under a block-level permutation kSQI scored
    0.1386 against a null median of 0.1383 (p = 0.459): no label information at
    all.  See AUDIT.md H5.

    Collapsing puts every modality on the same footing at the design's true
    unit of independence.  Fast features are averaged over the block, which is
    the natural summary for a per-block label and a lower-variance estimate
    than any single window; slow features are constant within a block, so the
    mean returns them unchanged.

    The per-modality eeg and et analyses keep full window-level resolution --
    only the cross-modality comparison pays the power cost.
    """
    keys = ["sub", "ses", "block_idx"]
    if not all(k in data.columns for k in keys):
        return data

    numeric = data.select_dtypes(include=[np.number]).columns
    agg_cols = [c for c in numeric if c not in keys]
    out = data.groupby(keys, as_index=False, observed=True)[agg_cols].mean()

    # block_level survives the mean unchanged (constant within a block) but
    # must come back as an integer label.
    if LABEL_COL in out.columns:
        out[LABEL_COL] = out[LABEL_COL].round().astype(int)
    if "window_type" in data.columns:
        out["window_type"] = "block"

    log.info("  Collapsed to blocks: %d windows -> %d blocks "
             "(the design's unit of independence)", len(data), len(out))
    return out


def load_modality_data(input_dir, modality, binary=False):
    """Load and concatenate all feature files for a modality.

    Returns (DataFrame, list_of_feature_cols).
    """
    pattern = FILE_PATTERNS[modality]
    files = sorted(glob.glob(str(Path(input_dir) / pattern), recursive=True))

    if not files:
        log.warning("No files found for '%s' with pattern: %s", modality, pattern)
        return None, []

    log.info("Loading %d files for '%s'", len(files), modality)
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, sep="\t")
            dfs.append(df)
        except Exception as e:
            log.warning("  Skipping %s: %s", f, e)

    if not dfs:
        return None, []

    data = pd.concat(dfs, ignore_index=True)
    log.info("  Total rows (raw): %d", len(data))

    # Filter to block windows only
    if "window_type" in data.columns:
        data = data[data["window_type"] == "block"].copy()
        log.info("  Block windows: %d", len(data))

    # Filter to binary classes (1-Back vs 3-Back) if requested
    if binary:
        data = data[data[LABEL_COL].isin(BINARY_CLASSES)].copy()
        log.info("  Binary filter (classes %s): %d rows",
                 BINARY_CLASSES, len(data))

    # The combined table mixes per-window and per-block features; score them
    # all at the block level so no modality is pseudo-replicated.  The ecg and
    # et_block files are already one row per block, so this is a no-op there.
    if modality in ("combined", "ecg", "et_block"):
        data = collapse_to_blocks(data)

    # Detect feature columns
    feature_cols = [
        c for c in data.columns
        if c not in META_COLS and not is_excluded_feature(c)
    ]

    excluded_present = [c for c in data.columns
                        if c not in META_COLS and is_excluded_feature(c)]
    if excluded_present:
        log.info("  Excluded %d columns (always-NaN / exact duplicate / "
                 "non-physiological — see EXCLUDE_* in this module):",
                 len(excluded_present))
        for reason, members in [
            ("always NaN", EXCLUDE_ALWAYS_NAN),
            ("exact duplicate", EXCLUDE_DUPLICATE),
            ("non-physiological", EXCLUDE_NON_PHYSIOLOGICAL),
        ]:
            hit = sorted(c for c in excluded_present if c in members)
            if hit:
                log.info("    %-18s %d: %s", reason, len(hit), ", ".join(hit))
        for suf in _EXCLUDE_SUFFIXES:
            hit = [c for c in excluded_present if c.endswith(suf)]
            if hit:
                log.info("    %-18s %d matching *%s",
                         "exact duplicate", len(hit), suf)

    log.info("  Feature columns: %d", len(feature_cols))
    return data, feature_cols


# =====================================================================
#  NaN ANALYSIS
# =====================================================================

def nan_report(data, feature_cols, output_dir):
    """Compute and save per-feature NaN rates."""
    rows = []
    for col in feature_cols:
        n_nan = data[col].isna().sum()
        pct = 100.0 * n_nan / len(data)
        rows.append({"feature": col, "n_nan": n_nan, "pct_nan": round(pct, 2)})

    report = pd.DataFrame(rows).sort_values("pct_nan", ascending=False)
    report.to_csv(output_dir / "nan_report.tsv", sep="\t", index=False)
    return report


# =====================================================================
#  RANKING METHODS
# =====================================================================

def rank_anova(X, y, feature_cols):
    """ANOVA F-test per feature. Returns DataFrame(feature, score, rank)."""
    scores = []
    for i, col in enumerate(feature_cols):
        vals = X[:, i]
        mask = ~np.isnan(vals)
        if mask.sum() < 10:
            scores.append(0.0)
            continue
        groups = [vals[mask & (y == c)] for c in np.unique(y)]
        groups = [g for g in groups if len(g) >= 2]
        if len(groups) < 2:
            scores.append(0.0)
            continue
        f_stat, _ = f_oneway(*groups)
        scores.append(f_stat if np.isfinite(f_stat) else 0.0)

    df = pd.DataFrame({"feature": feature_cols, "score": scores})
    df["rank"] = df["score"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank")


def rank_mi(X, y, feature_cols):
    """Mutual Information averaged over MI_N_SEEDS random seeds."""
    # Impute NaN for MI (requires no NaN)
    X_imp = X.copy()
    for i in range(X_imp.shape[1]):
        mask = np.isnan(X_imp[:, i])
        if mask.any():
            X_imp[mask, i] = np.nanmedian(X_imp[:, i])

    all_scores = np.zeros(len(feature_cols))
    for seed in range(MI_N_SEEDS):
        mi = mutual_info_classif(X_imp, y, random_state=seed, n_neighbors=5)
        all_scores += mi
    all_scores /= MI_N_SEEDS

    df = pd.DataFrame({"feature": feature_cols, "score": all_scores})
    df["rank"] = df["score"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank")


def rank_rf(X, y, feature_cols, groups=None):
    """Random Forest cross-validated permutation importance."""
    # Impute NaN
    X_imp = X.copy()
    for i in range(X_imp.shape[1]):
        mask = np.isnan(X_imp[:, i])
        if mask.any():
            X_imp[mask, i] = np.nanmedian(X_imp[:, i])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    importances = np.zeros(len(feature_cols))
    n_folds_actual = 0

    # Use StratifiedGroupKFold with block groups to avoid autocorrelation leakage
    n_splits = min(RF_N_SPLITS, _min_group_count(y, groups)) if groups is not None else RF_N_SPLITS
    if n_splits < 2:
        log.warning("  RF: not enough groups for CV, using full-fit importance")
        rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                    random_state=RANDOM_STATE, n_jobs=-1)
        rf.fit(X_scaled, y)
        importances = rf.feature_importances_
    else:
        if groups is not None:
            cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                      random_state=RANDOM_STATE)
            splits = cv.split(X_scaled, y, groups)
        else:
            from sklearn.model_selection import StratifiedKFold
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=RANDOM_STATE)
            splits = cv.split(X_scaled, y)

        for train_idx, val_idx in splits:
            rf = RandomForestClassifier(n_estimators=RF_N_ESTIMATORS,
                                        random_state=RANDOM_STATE, n_jobs=-1)
            rf.fit(X_scaled[train_idx], y[train_idx])
            perm = permutation_importance(
                rf, X_scaled[val_idx], y[val_idx],
                n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1,
            )
            importances += perm.importances_mean
            n_folds_actual += 1

        importances /= n_folds_actual

    df = pd.DataFrame({"feature": feature_cols, "score": importances})
    df["rank"] = df["score"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank")


def rank_lda(X, y, feature_cols):
    """LDA: discriminant coefficient magnitudes weighted by explained variance."""
    X_imp = X.copy()
    for i in range(X_imp.shape[1]):
        mask = np.isnan(X_imp[:, i])
        if mask.any():
            X_imp[mask, i] = np.nanmedian(X_imp[:, i])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    n_classes = len(np.unique(y))
    n_components = min(n_classes - 1, X_scaled.shape[1])

    # Ledoit-Wolf shrinkage is REQUIRED here, not optional.  With ~1069
    # features and 352 independent blocks the within-class scatter matrix is
    # singular: on the EEG matrix the condition number is 6.3e17 with 34
    # exactly-zero singular values (numerical rank 1023 of 1057).  The default
    # solver='svd', shrinkage=None then returns scalings_ whose components in
    # that null space are floating-point noise, and the ranking reads them.
    #
    # The consequence was concrete: unregularised, the top four features were
    # EEG_Fpz/AF7_TotalPower and _AbsPower_Delta -- the four with the strongest
    # blink dependence (power 7.7-9.5x higher in windows containing a blink)
    # and essentially no relationship to the label (eta^2 = 0.0003, ANOVA
    # F = 2.1). Under shrinkage they fall to ranks 766-813 and the top of the
    # ranking becomes EEG_Fz_RelPower_Theta_pct, EEG_AF7_RelPower_Gamma_pct and
    # the line-length features. Kendall tau between the two rankings is +0.076,
    # i.e. the unregularised ranking was carrying almost no real information.
    lda = LinearDiscriminantAnalysis(n_components=n_components,
                                     solver="eigen", shrinkage="auto")
    try:
        lda.fit(X_scaled, y)
    except Exception as e:
        log.warning("  LDA failed: %s", e)
        df = pd.DataFrame({"feature": feature_cols, "score": 0.0})
        df["rank"] = range(1, len(feature_cols) + 1)
        return df

    # Weight coefficients by explained variance ratio
    coefs = np.abs(lda.scalings_[:, :n_components])  # (n_features, n_components)
    ev_ratio = lda.explained_variance_ratio_[:n_components]
    weighted = (coefs * ev_ratio[np.newaxis, :]).sum(axis=1)

    df = pd.DataFrame({"feature": feature_cols, "score": weighted})
    df["rank"] = df["score"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank")


def rank_pca(X, y, feature_cols):
    """PCA: variance-weighted absolute loadings."""
    X_imp = X.copy()
    for i in range(X_imp.shape[1]):
        mask = np.isnan(X_imp[:, i])
        if mask.any():
            X_imp[mask, i] = np.nanmedian(X_imp[:, i])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_imp)

    n_components = min(len(feature_cols), X_scaled.shape[0])
    pca = PCA(n_components=n_components, random_state=RANDOM_STATE)
    pca.fit(X_scaled)

    # Weight loadings by explained variance ratio
    loadings = np.abs(pca.components_)  # (n_components, n_features)
    ev_ratio = pca.explained_variance_ratio_
    weighted = (loadings * ev_ratio[:, np.newaxis]).sum(axis=0)

    df = pd.DataFrame({"feature": feature_cols, "score": weighted})
    df["rank"] = df["score"].rank(ascending=False, method="min").astype(int)
    return df.sort_values("rank")


def _min_group_count(y, groups):
    """Minimum number of unique groups across classes."""
    if groups is None:
        return len(np.unique(y))
    min_g = np.inf
    for c in np.unique(y):
        n_groups = len(np.unique(groups[y == c]))
        min_g = min(min_g, n_groups)
    return int(min_g)


# =====================================================================
#  BLOCK-LEVEL PERMUTATION NULL
# =====================================================================

def _anova_f_vectorised(X, y):
    """One-way ANOVA F for every column of *X* at once, NaN-aware.

    Same estimand as rank_anova (complete case per feature), but vectorised so
    that a permutation loop is affordable.  Reproduces rank_anova to 9.2e-13
    on the released EEG matrix.
    """
    classes = np.unique(y)
    n_feat = X.shape[1]
    ok = ~np.isnan(X)

    n_c, sum_c, sq_c = [], [], []
    for c in classes:
        m = (y == c)[:, None]
        n_c.append((ok & m).sum(axis=0))
        sum_c.append(np.nansum(np.where(m, X, np.nan), axis=0))
        sq_c.append(np.nansum(np.where(m, X ** 2, np.nan), axis=0))
    n_c, sum_c, sq_c = np.array(n_c), np.array(sum_c), np.array(sq_c)

    N = n_c.sum(axis=0)
    k = len(classes)
    valid = (n_c >= 2).all(axis=0) & (N > k)

    with np.errstate(divide="ignore", invalid="ignore"):
        mu_c = np.where(n_c > 0, sum_c / n_c, 0.0)
        mu = np.where(N > 0, sum_c.sum(axis=0) / N, 0.0)
        ssb = (n_c * (mu_c - mu[None, :]) ** 2).sum(axis=0)
        ssw = (sq_c - n_c * mu_c ** 2).sum(axis=0)
        f = np.where(valid & (ssw > 0),
                     (ssb / (k - 1)) / (ssw / np.maximum(N - k, 1)), 0.0)

    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), N, k


def _bh_fdr(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty(m)
    q[order] = np.clip(ranked, 0.0, 1.0)
    return q


def _permuted_labels(y, blocks, sessions, rng):
    """Shuffle labels at BLOCK level, within each session.

    Window-level permutation would break the temporal-autocorrelation
    structure and give an anti-conservative null.  Permuting within session
    also preserves each session's class balance and block count, so the null
    isolates the feature-label association rather than subject or session
    identity.
    """
    b_ids, b_inv = np.unique(blocks, return_inverse=True)
    first = np.zeros(len(b_ids), dtype=int)
    first[b_inv[::-1]] = np.arange(len(y))[::-1]     # any row of each block
    b_label = y[first]
    b_session = np.asarray(sessions)[first]

    out = b_label.copy()
    for s in np.unique(b_session):
        idx = np.where(b_session == s)[0]
        out[idx] = rng.permutation(b_label[idx])
    return out[b_inv]


def permutation_null(X, y, blocks, sessions, feature_cols,
                     mi_scores=None, n_perm_anova=N_PERM_ANOVA,
                     n_perm_mi=N_PERM_MI):
    """Block-level label-permutation null for ANOVA F and (optionally) MI.

    Returns a DataFrame with, per feature: the observed statistic, the
    permutation p-value, the BH q-value, and whether the feature clears the
    max-statistic family-wise threshold.  The max-statistic (Westfall-Young)
    correction controls FWER exactly under the same dependence structure as
    the data, which matters here because the features are heavily collinear.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    f_obs, _, _ = _anova_f_vectorised(X, y)

    log.info("    ANOVA null: %d block-level permutations...", n_perm_anova)
    null_f = np.empty((n_perm_anova, X.shape[1]), dtype=np.float32)
    for i in range(n_perm_anova):
        null_f[i], _, _ = _anova_f_vectorised(
            X, _permuted_labels(y, blocks, sessions, rng))
    null_max = null_f.max(axis=1)
    fwer_thresh = float(np.percentile(null_max, 100 * (1 - FWER_ALPHA)))

    p_anova = ((null_f >= f_obs[None, :]).sum(axis=0) + 1) / (n_perm_anova + 1)
    res = pd.DataFrame({
        "feature": feature_cols,
        "anova_F": f_obs,
        "anova_p_perm": p_anova,
        "anova_q_fdr": _bh_fdr(p_anova),
        "anova_pass_fwer": f_obs > fwer_thresh,
        "anova_null_F_p95": np.percentile(null_f, 95, axis=0),
    })

    if mi_scores is not None and n_perm_mi > 0:
        log.info("    MI null: %d block-level permutations "
                 "(this is the slow one)...", n_perm_mi)
        X_imp = X.copy()
        for i in range(X_imp.shape[1]):
            m = np.isnan(X_imp[:, i])
            if m.any():
                X_imp[m, i] = np.nanmedian(X_imp[:, i])
        null_mi = np.empty((n_perm_mi, X.shape[1]))
        for i in range(n_perm_mi):
            null_mi[i] = mutual_info_classif(
                X_imp, _permuted_labels(y, blocks, sessions, rng),
                random_state=i, n_neighbors=5)
        p_mi = ((null_mi >= np.asarray(mi_scores)[None, :]).sum(axis=0) + 1) \
            / (n_perm_mi + 1)
        res["mi_score"] = np.asarray(mi_scores)
        res["mi_null_median"] = np.median(null_mi, axis=0)
        res["mi_p_perm"] = p_mi
        res["mi_q_fdr"] = _bh_fdr(p_mi)

    res.attrs["null_max"] = null_max
    res.attrs["fwer_thresh"] = fwer_thresh
    res.attrs["n_perm_anova"] = n_perm_anova
    return res


def plot_permutation_null(null_df, output_dir, modality):
    """Supplementary figure: the null max-F distribution vs the observed max."""
    null_max = null_df.attrs["null_max"]
    thresh = null_df.attrs["fwer_thresh"]
    f_obs = null_df["anova_F"].to_numpy()

    fig, ax = plt.subplots(figsize=(FIG_WIDTH_SINGLE, 2.2))
    ax.hist(null_max, bins=40, color="#999999", edgecolor="none",
            label=f"null max $F$ ({null_df.attrs['n_perm_anova']} perms)")
    ax.axvline(thresh, color="#E69F00", linestyle="--", linewidth=1.0,
               label=f"FWER {FWER_ALPHA:.2f} = {thresh:.1f}")
    ax.axvline(f_obs.max(), color="#0072B2", linewidth=1.2,
               label=f"observed max = {f_obs.max():.1f}")
    ax.set_xlabel("ANOVA $F$")
    ax.set_ylabel("permutations")
    ax.set_title(f"{MODALITY_LABELS.get(modality, modality)} — block-level "
                 f"permutation null", fontsize=9, fontweight="bold", loc="left")
    ax.legend(fontsize=6, frameon=False)

    n_raw = int((null_df["anova_p_perm"] < FDR_ALPHA).sum())
    n_fdr = int((null_df["anova_q_fdr"] < FDR_ALPHA).sum())
    n_fwer = int(null_df["anova_pass_fwer"].sum())
    ax.text(0.98, 0.55,
            f"$p<{FDR_ALPHA}$: {n_raw}/{len(null_df)}\n"
            f"FDR $q<{FDR_ALPHA}$: {n_fdr}\nFWER: {n_fwer}",
            transform=ax.transAxes, ha="right", va="top", fontsize=6,
            color="#555555")

    fig.tight_layout()
    fname = output_dir / "fig_permutation_null.png"
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    log.info("  Plot saved: %s", fname)


# =====================================================================
#  PRIMARY RANKING
# =====================================================================

def primary_ranking(rankings, null_df, feature_cols):
    """The headline ranking: ANOVA F with its block-level permutation null.

    Ordered by observed ANOVA F.  The other methods are carried alongside as
    per-method rank columns so a reader can see agreement or disagreement
    directly, instead of having it averaged away by an aggregation whose
    assumptions the data do not meet (see the module docstring).

    Without a null (n_perm_anova = 0) this degrades to an ANOVA-only ordering
    and the significance columns are absent.
    """
    if null_df is not None:
        out = null_df.copy()
    else:
        anova = rankings["anova"].set_index("feature")["score"]
        out = pd.DataFrame({"feature": feature_cols,
                            "anova_F": anova.reindex(feature_cols).to_numpy()})

    for name, df in rankings.items():
        out[f"rank_{name}"] = (df.set_index("feature")["rank"]
                                 .reindex(out["feature"]).to_numpy())

    out = out.sort_values("anova_F", ascending=False).reset_index(drop=True)
    out.insert(1, "rank", np.arange(1, len(out) + 1))
    return out


# =====================================================================
#  CONCORDANCE MATRIX
# =====================================================================

def concordance_matrix(rankings_dict, feature_cols):
    """Kendall tau between all method pairs."""
    methods = list(rankings_dict.keys())
    n = len(methods)
    mat = np.ones((n, n))

    for i in range(n):
        ri = rankings_dict[methods[i]].set_index("feature")["rank"]
        for j in range(i + 1, n):
            rj = rankings_dict[methods[j]].set_index("feature")["rank"]
            common = ri.index.intersection(rj.index)
            if len(common) < 3:
                mat[i, j] = mat[j, i] = np.nan
            else:
                tau, _ = kendalltau(ri.loc[common], rj.loc[common])
                mat[i, j] = mat[j, i] = round(tau, 3)

    return pd.DataFrame(mat, index=methods, columns=methods)


# =====================================================================
#  TEXT REPORT
# =====================================================================

def write_report(output_dir, modality, rankings, concordance_df,
                 nan_df, n_samples, n_features, null_df=None,
                 n_blocks=None):
    """Write a human-readable summary report."""
    path = output_dir / "report.txt"
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Feature Selection Report: {MODALITY_LABELS.get(modality, modality)}\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Samples (block windows): {n_samples}\n")
        if n_blocks is not None:
            f.write(f"Independent blocks:      {n_blocks}"
                    f"   <- the effective n for significance\n")
        f.write(f"Features analysed:       {n_features}\n\n")

        # NaN summary
        high_nan = nan_df[nan_df["pct_nan"] > 10]
        if len(high_nan) > 0:
            f.write("Features with >10% NaN:\n")
            for _, row in high_nan.iterrows():
                f.write(f"  {row['feature']:30s}  {row['pct_nan']:5.1f}%\n")
            f.write("\n")

        # Per-method top 10
        for method_name, df in rankings.items():
            label = METHOD_LABELS.get(method_name, method_name)
            f.write(f"--- {label} (top 10) ---\n")
            for _, row in df.head(10).iterrows():
                f.write(f"  {row['rank']:2d}. {row['feature']:30s}  "
                        f"score={row['score']:.4f}\n")
            f.write("\n")

        # Primary ranking + block-level permutation null
        if null_df is not None:
            thr = null_df.attrs["fwer_thresh"]
            f.write(f"--- PRIMARY RANKING: ANOVA F vs a block-level "
                    f"permutation null "
                    f"({null_df.attrs['n_perm_anova']} permutations) ---\n")
            f.write(f"  max-statistic FWER {FWER_ALPHA:.2f} threshold: "
                    f"F > {thr:.2f}\n")
            f.write(f"  passing FWER          : "
                    f"{int(null_df['anova_pass_fwer'].sum())} / {len(null_df)}\n")
            f.write(f"  passing FDR q<{FDR_ALPHA:.2f}     : "
                    f"{int((null_df['anova_q_fdr'] < FDR_ALPHA).sum())} "
                    f"/ {len(null_df)}\n")
            f.write(f"  permutation p<{FDR_ALPHA:.2f}     : "
                    f"{int((null_df['anova_p_perm'] < FDR_ALPHA).sum())} "
                    f"/ {len(null_df)}\n\n")
            f.write(f"  {'rk':>3}  {'feature':38s} {'F':>9} {'p_perm':>8} "
                    f"{'q_FDR':>8}  FWER\n")
            top = null_df.sort_values("anova_F", ascending=False).head(15)
            for i, (_, row) in enumerate(top.iterrows(), 1):
                f.write(f"  {i:3d}  {row['feature']:38s} "
                        f"{row['anova_F']:9.2f} {row['anova_p_perm']:8.4f} "
                        f"{row['anova_q_fdr']:8.4f}  "
                        f"{'PASS' if row['anova_pass_fwer'] else ''}\n")
            if "mi_p_perm" in null_df.columns:
                n_sig = int((null_df["mi_p_perm"] < FDR_ALPHA).sum())
                n_below = int((null_df["mi_score"]
                               < null_df["mi_null_median"]).sum())
                f.write(f"\n  Mutual information against the same null: "
                        f"{n_sig} / {len(null_df)} with p < {FDR_ALPHA:.2f}.\n")
                f.write(f"  {n_below} features score BELOW their own null "
                        f"median -- for those, the MI value is measuring the\n")
                f.write(f"  feature's tie structure, not information about "
                        f"the label.\n")
            f.write("\n")

        # Concordance
        f.write("--- Inter-method concordance (Kendall tau) ---\n")
        f.write(concordance_df.to_string())
        f.write("\n")

    log.info("  Report written: %s", path)


# =====================================================================
#  PLOTTING
# =====================================================================

def plot_method_rankings(rankings, output_dir, top_n, modality):
    """Composite figure: one subplot per method, showing top_n features.

    Scores are normalized to [0, 100] per method so that a single dominant
    feature does not squash all other bars into invisibility.
    """
    methods = list(rankings.keys())
    n_methods = len(methods)

    fig, axes = plt.subplots(1, n_methods,
                             figsize=(FIG_WIDTH_DOUBLE, max(2.5, top_n * 0.25)),
                             sharey=False)
    if n_methods == 1:
        axes = [axes]

    for ax, method_name in zip(axes, methods):
        df = rankings[method_name].head(top_n).iloc[::-1]  # reverse for bottom-up
        scores = df["score"].values
        max_s = scores.max() if scores.max() > 0 else 1.0
        scores_norm = 100.0 * scores / max_s
        color = OI_COLORS.get(method_name, "#999999")
        ax.barh(range(len(df)), scores_norm, color=color, edgecolor="none",
                height=0.7)
        ax.set_yticks(range(len(df)))
        ax.set_yticklabels(df["feature"].values)
        ax.set_title(METHOD_LABELS.get(method_name, method_name), fontsize=7,
                     fontweight="bold")
        ax.set_xlabel("Norm. score (%)", fontsize=6)
        ax.set_xlim(0, 110)
        ax.tick_params(axis="both", labelsize=6)

    fig.suptitle(f"{MODALITY_LABELS.get(modality, modality)} -- Top {top_n} per method",
                 fontsize=9, fontweight="bold", y=1.02)
    fig.tight_layout()

    fname = output_dir / f"fig_method_rankings_top{top_n}.png"
    fig.savefig(fname, dpi=DPI)
    plt.close(fig)
    log.info("  Plot saved: %s", fname)


# =====================================================================
#  MAIN ANALYSIS
# =====================================================================

def run_analysis(data, feature_cols, modality, output_dir,
                 n_perm_anova=N_PERM_ANOVA, n_perm_mi=N_PERM_MI):
    """Rank one dataset with all five methods.

    Returns the primary ranking (ANOVA F with its block-level permutation
    null).
    """
    out = Path(output_dir) / modality
    out.mkdir(parents=True, exist_ok=True)

    log.info("=" * 60)
    log.info("ANALYSIS: %s (%d features, %d samples)",
             MODALITY_LABELS.get(modality, modality),
             len(feature_cols), len(data))
    log.info("=" * 60)

    # NaN report
    nan_df = nan_report(data, feature_cols, out)

    # Prepare arrays
    X = data[feature_cols].values.astype(float)
    y = data[LABEL_COL].values.astype(int)

    # Build block groups for RF cross-validation
    groups = None
    if all(c in data.columns for c in ["sub", "ses", "block_idx"]):
        groups = (data["sub"].astype(str) + "_" + data["ses"].astype(str)
                  + "_" + data["block_idx"].astype(str)).values
        log.info("  Groups for RF CV: %d unique (sub_ses_blockIdx)",
                 len(np.unique(groups)))

    # Run methods
    log.info("  Running ANOVA...")
    r_anova = rank_anova(X, y, feature_cols)

    log.info("  Running Mutual Information (%d seeds)...", MI_N_SEEDS)
    r_mi = rank_mi(X, y, feature_cols)

    log.info("  Running Random Forest (permutation importance)...")
    r_rf = rank_rf(X, y, feature_cols, groups=groups)

    log.info("  Running LDA...")
    r_lda = rank_lda(X, y, feature_cols)

    log.info("  Running PCA...")
    r_pca = rank_pca(X, y, feature_cols)

    rankings = {
        "anova": r_anova,
        "mi": r_mi,
        "rf": r_rf,
        "lda": r_lda,
        "pca": r_pca,
    }

    # Save per-method scores
    for name, df in rankings.items():
        df.to_csv(out / f"scores_{name}.tsv", sep="\t", index=False)

    # ---- Block-level permutation null (AUDIT.md R4/H3) ------------------
    null_df = None
    if n_perm_anova > 0 and groups is not None:
        sessions = (data["sub"].astype(str) + "_" + data["ses"].astype(str)).values
        mi_scores = r_mi.set_index("feature")["score"].reindex(feature_cols).to_numpy()
        null_df = permutation_null(
            X, y, groups, sessions, feature_cols,
            mi_scores=mi_scores,
            n_perm_anova=n_perm_anova, n_perm_mi=n_perm_mi,
        )
        null_df.to_csv(out / "permutation_null.tsv", sep="\t", index=False)
        plot_permutation_null(null_df, out, modality)
        log.info("  Null: FWER threshold F > %.2f — %d/%d features pass; "
                 "FDR q<%.2f: %d; permutation p<%.2f: %d",
                 null_df.attrs["fwer_thresh"],
                 int(null_df["anova_pass_fwer"].sum()), len(null_df), FDR_ALPHA,
                 int((null_df["anova_q_fdr"] < FDR_ALPHA).sum()), FDR_ALPHA,
                 int((null_df["anova_p_perm"] < FDR_ALPHA).sum()))
    elif groups is None:
        log.warning("  No block groups available — permutation null SKIPPED. "
                    "Rankings have no reference distribution.")

    # ---- Primary ranking (AUDIT.md R5/H1/H2) ----------------------------
    # The headline.  Ranked by ANOVA F, which is the only
    # method here with a null distribution; the other methods travel with it
    # as a robustness panel rather than being averaged into it.
    primary_df = primary_ranking(rankings, null_df, feature_cols)
    primary_df.to_csv(out / "primary_ranking.tsv", sep="\t", index=False)

    # Concordance — PCA is kept here on purpose: its anti-correlation with the
    # supervised methods is a reportable finding, not something to hide.
    conc = concordance_matrix(rankings, feature_cols)
    conc.to_csv(out / "concordance_kendall_tau.tsv", sep="\t")

    # Text report
    write_report(out, modality, rankings, conc, nan_df,
                 n_samples=len(data), n_features=len(feature_cols),
                 null_df=null_df,
                 n_blocks=(len(np.unique(groups)) if groups is not None else None))

    # Plots
    plot_method_rankings(rankings, out, top_n=10, modality=modality)
    plot_method_rankings(rankings, out, top_n=5, modality=modality)

    log.info("  Done: %s", modality)
    return primary_df


# =====================================================================
#  CLI
# =====================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Feature ranking against a block-level null (Step 04)")
    parser.add_argument("--input_dir", default=None,
                        help="Root of feature files (data/features). "
                             "Not required with --only_plots.")
    parser.add_argument("--output_dir", required=True,
                        help="Where to save results")
    parser.add_argument("--modality", default=None,
                        choices=["et", "et_block", "eeg", "ecg",
                                 "combined", "all"],
                        help="Run one modality, 'combined', or 'all' (default: all)")
    parser.add_argument("--binary", action="store_true",
                        help="Use only 1-Back and 3-Back (exclude 2-Back) "
                             "for binary feature selection")
    parser.add_argument("--n_permutations", type=int, default=N_PERM_ANOVA,
                        help=f"Block-level label permutations for the ANOVA "
                             f"null (default: {N_PERM_ANOVA}; 0 disables the "
                             f"null entirely, which leaves every ranking "
                             f"without a reference distribution)")
    parser.add_argument("--n_permutations_mi", type=int, default=N_PERM_MI,
                        help=f"Permutations for the mutual-information null "
                             f"(default: {N_PERM_MI}; 0 to skip). One full "
                             f"mutual_info_classif pass per permutation, so "
                             f"this dominates runtime on large pools.")
    parser.add_argument("--only_plots", action="store_true",
                        help="Skip feature selection; regenerate the per-method "
                             "ranking plots from existing scores_*.tsv files "
                             "in --output_dir")
    args = parser.parse_args()

    setup_plot_style()

    if not args.only_plots and not args.input_dir:
        parser.error("--input_dir is required unless using --only_plots")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which analyses to run
    if args.modality is None or args.modality == "all":
        modalities_to_run = ["et", "et_block", "eeg", "ecg", "combined"]
    else:
        modalities_to_run = [args.modality]

    if args.only_plots:
        # ---- PLOTS-ONLY MODE: regenerate figures from existing scores ----
        log.info("--only_plots: loading existing scores_*.tsv files")
        for modality in modalities_to_run:
            mod_dir = output_dir / modality
            rankings = {}
            for method in ["anova", "mi", "rf", "lda", "pca"]:
                score_path = mod_dir / f"scores_{method}.tsv"
                if score_path.exists():
                    rankings[method] = pd.read_csv(score_path, sep="	")
            if not rankings:
                log.warning("  No scores_*.tsv in %s, skipping '%s'",
                            mod_dir, modality)
                continue
            plot_method_rankings(rankings, mod_dir, top_n=10, modality=modality)
            plot_method_rankings(rankings, mod_dir, top_n=5, modality=modality)
    else:
        # ---- FULL MODE: run feature selection + plots ----
        for modality in modalities_to_run:
            data, feature_cols = load_modality_data(args.input_dir, modality,
                                                    binary=args.binary)
            if data is None or len(feature_cols) == 0:
                log.warning("Skipping '%s': no data or no features found.", modality)
                continue

            run_analysis(data, feature_cols, modality, output_dir,
                         n_perm_anova=args.n_permutations,
                         n_perm_mi=args.n_permutations_mi)

    log.info("All done. Results in: %s", output_dir)


if __name__ == "__main__":
    main()