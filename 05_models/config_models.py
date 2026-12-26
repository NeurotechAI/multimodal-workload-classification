"""
config_models.py — Configuration for Step 05 (Classification).
=================================================================
Binary classification of cognitive workload: 1-Back (low) vs
3-Back (high), excluding the intermediate 2-Back level.

Deep learning models:
  - Attention:  Transformer encoder with temporal self-attention
  - EEGNet:    Adapted convolutional architecture for feature sequences
  - BiGRU:     Bidirectional GRU for temporal sequence classification

Traditional ML models are retained for optional reference runs but are
not assigned to any case by default.
"""

from pathlib import Path

# ── Reproducibility ──────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── Eye-tracking-only feature subset ─────────────────────────────────────
ET_FEATURES = [
    # Pupilometry (6)
    "pupil_mean", "pupil_std", "pupil_range", "pupil_cv",
    "pupil_slope", "pupil_mean_abs_deriv",
    # Blinks (2)
    "blink_rate", "blink_mean_dur",
    # Fixations (3)
    "fix_count", "fix_mean_dur", "fix_dispersion",
    # Saccades (3)
    "sacc_count", "sacc_mean_amp", "sacc_mean_peak_vel",
    # Gaze patterns (3)
    "gaze_path_length", "gaze_entropy_stationary", "gaze_entropy_transition",
    # Integrated (2)
    "fix_sacc_ratio", "pupil_lr_asymmetry",
]
assert len(ET_FEATURES) == 19

# ── Classification target ────────────────────────────────────────────────
LABEL_COL = "block_level"
BINARY_CLASSES = (1, 3)
CLASS_NAMES = {1: "1-Back", 3: "3-Back"}

# ── Meta columns (never used as features) ────────────────────────────────
META_COLS = {"sub", "ses", "window_id", "window_start", "window_end",
             "block_idx", "block_level", "window_type",
             "sub_block_idx",
             # block-level files carry the span they were computed over
             "span_start", "span_end", "duration",
             "EEG_spectral_qc_ok"}

# ── Feature selection ────────────────────────────────────────────────────
# Step 04's primary ranking: ANOVA F referenced to a block-level permutation
# null, with FDR and max-statistic FWER columns.  Borda was retired (AUDIT
# H1/H2, R5) and Step 04 no longer writes it.
PRIMARY_RANKING_PATH = "../data/feature_selection_4s_50_binary/combined/primary_ranking.tsv"
TOP_N_FEATURES = 40
SELECTED_FEATURES = None

# Re-rank inside the CV loop instead of trusting Step 04's global ordering.
# Step 04 ranks using every block, including the ones each fold holds out, so
# the top-N it publishes has already seen the test data.  With this on, the
# ranking is recomputed from each fold's training rows alone and only the pool
# (and Step 04's label-independent EXCLUDE_* filtering) is shared.  See
# fold_selection.py for why this matters and what the measured inflation was.
# Set False to reproduce the pre-2026-09 behaviour.
SELECTION_IN_FOLD = True
FOLD_SELECTION_CACHE = "fold_selection_cache"
EXCLUDE_FEATURES = {
    "DFA_alpha1",
}

# ── Sub-blocking (Case 1 temporal dispersion) ───────────────────────────
N_SUBBLOCKS_PER_BLOCK = 1

# ── Cross-validation ────────────────────────────────────────────────────
N_FOLDS_CASE1 = 3          # Binary: neutral has 3 blocks per class (6 total)
                            # → 1 block per class per fold, balanced test sets.
N_INNER_FOLDS = 3           # inner CV for ML hyperparameter tuning

# ── ML models (reference — not assigned to cases by default) ────────────
ML_MODELS = {
    "nb": {
        "class": "sklearn.naive_bayes.GaussianNB",
        "params": {},
        "grid": {
            "classifier__var_smoothing": [1e-12, 1e-9, 1e-6, 1e-3, 1e-1],
        },
    },
    "knn": {
        "class": "sklearn.neighbors.KNeighborsClassifier",
        "params": {"n_jobs": -1},
        "grid": {
            "classifier__n_neighbors": [7, 9, 11, 15],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"],
        },
    },
    "svm": {
        "class": "sklearn.svm.SVC",
        "params": {
            "kernel": "rbf",
            "class_weight": "balanced",
            "probability": True,
            "random_state": RANDOM_SEED,
        },
        "grid": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0],
            "classifier__gamma": ["scale", "auto", 0.01, 0.1],
        },
    },
    "rf": {
        "class": "sklearn.ensemble.RandomForestClassifier",
        "params": {
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
        },
        "grid": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [3, 5],
            "classifier__max_features": [0.3, 0.5, "sqrt"],
            "classifier__min_samples_leaf": [2, 5, 10, 20],
            "classifier__min_samples_split": [5, 10],
        },
    },
    # L2 logistic regression (added 2026-10-22). Same spec as the one tested
    # in 08_inner_k; here it uses the fixed in-fold top-40, like the others.
    "lr": {
        "class": "sklearn.linear_model.LogisticRegression",
        "params": {
            "max_iter": 5000,
            "class_weight": "balanced",
            "random_state": RANDOM_SEED,
        },
        "grid": {
            "classifier__C": [0.001, 0.01, 0.1, 1.0, 10.0],
        },
    },
    "xgb": {
        "class": "xgboost.XGBClassifier",
        "params": {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "use_label_encoder": False,
            "random_state": RANDOM_SEED,
            "n_jobs": -1,
            "verbosity": 0,
        },
        "grid": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [3, 5, 7],
            "classifier__learning_rate": [0.01, 0.1, 0.3],
            "classifier__subsample": [0.8, 1.0],
            "classifier__colsample_bytree": [0.8, 1.0],
        },
    },
}

# ── Deep learning model names ────────────────────────────────────────────
DL_MODEL_NAMES = ["attention", "eegnet", "bigru"]

# All valid model names (for CLI argument validation)
ALL_MODEL_NAMES = list(ML_MODELS.keys()) + DL_MODEL_NAMES

# ── ML baseline model names ─────────────────────────────────────────────
ML_BASELINE_NAMES = ["rf", "svm", "nb", "knn", "xgb", "lr"]

# ── Model assignment per case ────────────────────────────────────────────
CASE_MODELS = {
    1: DL_MODEL_NAMES.copy() + ML_BASELINE_NAMES.copy(),
    2: DL_MODEL_NAMES.copy() + ML_BASELINE_NAMES.copy(),
    3: DL_MODEL_NAMES.copy() + ML_BASELINE_NAMES.copy(),
    4: DL_MODEL_NAMES.copy() + ML_BASELINE_NAMES.copy(),
    5: DL_MODEL_NAMES.copy() + ML_BASELINE_NAMES.copy(),
}

# ── Selective retraining ─────────────────────────────────────────────────
#   None          -> retrain everything unconditionally.
#   []            -> skip every model whose result files already exist.
#   ["attention"] -> only retrain attention; skip the rest if results exist.
FORCE_RETRAIN = None

# ── Processed EEG data (for raw-signal EEGNet) ─────────────────────────
PROCESSED_EEG_ROOT = Path("../data/processed")

# ── Output directories (relative to --output root) ──────────────────────
SPLITS_DIR  = Path("splits")
MODELS_DIR  = Path("models")
RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")

# ── Publication figure style ─────────────────────────────────────────────
FIG_DPI = 300
FIG_FORMAT = "pdf"
FIG_FONT_FAMILY = "serif"
FIG_FONT_SIZE = 9
FIG_SINGLE_COL_W = 3.54     # inches (90 mm — single column)
FIG_DOUBLE_COL_W = 7.48     # inches (190 mm — double column)

MODEL_COLORS = {
    "attention": "#332288",   # indigo
    "eegnet":    "#009E73",   # teal
    "bigru":     "#E69F00",   # amber
    # ML models (reference)
    "nb":        "#56B4E9",
    "knn":       "#56B4E9",
    "svm":       "#0072B2",
    "rf":        "#D55E00",
    "xgb":       "#CC79A7",
    "lr":        "#000000",
}
MODEL_LABELS = {
    "attention": "Attention",
    "eegnet":    "EEGNet-adapted",
    "bigru":     "BiGRU",
    # ML models (reference)
    "nb":        "Naive Bayes",
    "knn":       "KNN",
    "svm":       "SVM (RBF)",
    "rf":        "Random Forest",
    "xgb":       "XGBoost",
    "lr":        "Logistic Regression",
}
