#!/usr/bin/env python3
"""controls.py -- control and validity analyses for the Q1 revision.

None of these analyses changes the main result.  They answer the objections
a reviewer will raise about the design (fixed block order) and about the
binary 1-Back vs 3-Back label.

Sub-commands
  position   A random forest that sees only the block position and the session,
             LOSO over subjects (Case 5 design).  Shows how much the fixed,
             identical block order alone could predict.
  pairs      Time-matched pairs: within each subject x session, take the
             1-Back / 3-Back blocks that are adjacent in time and score how
             often the 3-Back block gets the higher probability.  Uses the
             saved block predictions of any run, no retraining.  Drift with
             time-on-task cannot separate two neighbouring blocks.
  detrend    Writes a copy of the feature matrix with a quadratic trend in
             block position removed from every feature, per subject x
             session.  The trend is fitted on the block means of ALL blocks
             (1-, 2- and 3-Back), so it never sees a label.  It uses the
             whole session: a CONTROL, not a deployable model.  Then run
             05_models/run_step05.py on it (see README.md).
  twoback    The primary model (L2 logistic regression, in-fold top-40, the
             Step 05 grid and inner CV) trained LOSO on 1-Back vs 3-Back,
             then applied to every block of the left-out subject, 2-Back
             included.  Reports the mean probability per level and the
             within-subject Spearman correlation of the probability with the
             n-back level and with the Bedford rating.

Run from 09_revision_q1/ with the repository venv, e.g.
  ..\\venv\\Scripts\\python.exe controls.py twoback --features <tsv> --out results\\controls
"""
import argparse
import logging
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, wilcoxon

HERE = Path(__file__).resolve().parent
S05 = HERE.parent / "05_models"
sys.path.insert(0, str(S05))

from config_models import (ML_MODELS, LABEL_COL, META_COLS, TOP_N_FEATURES,  # noqa: E402
                           N_INNER_FOLDS, RANDOM_SEED, PRIMARY_RANKING_PATH)
from fold_selection import select_for_train_rows  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("controls")
POS, NEG = 3, 1


# ---------------------------------------------------------------- helpers
def load_matrix(path, levels=(1, 2, 3)):
    df = pd.read_csv(path, sep="\t")
    df = df[df["window_type"] == "block"].copy()
    df[LABEL_COL] = df[LABEL_COL].astype(int)
    df = df[df[LABEL_COL].isin(levels)].reset_index(drop=True)
    df["sub"] = df["sub"].astype(str).str.zfill(2)
    df["ses"] = df["ses"].astype(str)
    df["block_uid"] = df["sub"] + "_" + df["ses"] + "_" + df["block_idx"].astype(str)
    return df


def ranked_pool(df):
    """Same candidate pool as run_step05.py (Step 04 ranking, label-free filters)."""
    ranking = pd.read_csv(S05 / PRIMARY_RANKING_PATH, sep="\t").sort_values("rank")
    return [f for f in ranking["feature"] if f in df.columns]


def subject_mean_ci(x, n_boot=10000, seed=RANDOM_SEED):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    boots = rng.choice(x, (n_boot, len(x))).mean(axis=1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), len(x)


def adjacent_pairs(blocks):
    """(sub, ses, idx_1back, idx_3back) for 1/3-Back blocks adjacent in time."""
    out = []
    for (s, ses), g in blocks.groupby(["sub", "ses"]):
        g = g.sort_values("block_idx")
        idx, lev = g["block_idx"].to_numpy(), g[LABEL_COL].to_numpy()
        for i in range(len(g) - 1):
            if idx[i + 1] == idx[i] + 1 and {lev[i], lev[i + 1]} == {1, 3}:
                i1, i3 = (idx[i], idx[i + 1]) if lev[i] == 1 else (idx[i + 1], idx[i])
                out.append((s, ses, int(i1), int(i3)))
    return out


# ---------------------------------------------------------------- position
def cmd_position(a):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    df = load_matrix(a.features, levels=(1, 3))
    b = df.groupby("block_uid").agg(sub=("sub", "first"), ses=("ses", "first"),
                                     block_idx=("block_idx", "first"),
                                     y=(LABEL_COL, "first")).reset_index()
    b["eco"] = (b["ses"] == "ecologico").astype(int)
    rows = []
    for s in sorted(b["sub"].unique()):
        tr, te = b[b["sub"] != s], b[b["sub"] == s]
        rf = RandomForestClassifier(n_estimators=500, random_state=RANDOM_SEED)
        rf.fit(tr[["block_idx", "eco"]], tr["y"] == POS)
        p = rf.predict_proba(te[["block_idx", "eco"]])[:, 1]
        yt = (te["y"] == POS).to_numpy()
        rows.append({"subject": s, "balanced_accuracy": balanced_accuracy_score(yt, p > 0.5),
                     "auc_roc": roc_auc_score(yt, p)})
    r = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "position_only_subject_scores.csv", index=False, float_format="%.4f")
    for m in ["balanced_accuracy", "auc_roc"]:
        mu, lo, hi, n = subject_mean_ci(r[m])
        log.info("position-only RF, Case 5 design: %s = %.3f [%.3f, %.3f] (n=%d)", m, mu, lo, hi, n)


# ---------------------------------------------------------------- pairs
def cmd_pairs(a):
    df = load_matrix(a.features, levels=(1, 3))
    blocks = df.groupby("block_uid").first().reset_index()
    pairs = adjacent_pairs(blocks)
    log.info("%d adjacent 1-Back/3-Back pairs in %d sessions", len(pairs),
             len({(p[0], p[1]) for p in pairs}))
    rows = []
    for case in a.cases:
        for model in a.models:
            f = Path(a.results_dir) / f"case{case}" / f"{model}_fold_predictions.csv"
            if not f.exists():
                continue
            pr = pd.read_csv(f, dtype={"sub": str, "ses": str})
            pr["sub"] = pr["sub"].str.replace("sub-", "").str.zfill(2)
            pr["ses"] = pr["ses"].str.replace("ses-", "")
            # Case 2/4 test a block once per direction; average if repeated.
            p = pr.groupby(["sub", "ses", "block_idx"])["y_prob_pos"].mean()
            per_sub_pair, per_sub_all = {}, {}
            for s, ses, i1, i3 in pairs:
                k1, k3 = (s, ses, i1), (s, ses, i3)
                if k1 in p.index and k3 in p.index:
                    v = float(p[k3] > p[k1]) + 0.5 * float(p[k3] == p[k1])
                    per_sub_pair.setdefault(s, []).append(v)
            # all-pairs AUC within subject x session, as the reference
            for (s, ses), g in pr.groupby(["sub", "ses"]):
                g = g.groupby("block_idx").agg(y=("y_true", "first"), p=("y_prob_pos", "mean"))
                p3, p1 = g.loc[g.y == POS, "p"].to_numpy(), g.loc[g.y == NEG, "p"].to_numpy()
                if len(p3) and len(p1):
                    cmp = (p3[:, None] > p1[None, :]) + 0.5 * (p3[:, None] == p1[None, :])
                    per_sub_all.setdefault(s, []).append(cmp.mean())
            subs = sorted(set(per_sub_pair) & set(per_sub_all))
            x = np.array([np.mean(per_sub_pair[s]) for s in subs])
            y = np.array([np.mean(per_sub_all[s]) for s in subs])
            mu, lo, hi, n = subject_mean_ci(x)
            mu_all = y.mean()
            try:
                pw = wilcoxon(x, y).pvalue
            except ValueError:
                pw = np.nan
            rows.append({"case": case, "model": model, "n_subjects": n,
                         "auc_time_matched_pairs": mu, "ci_low": lo, "ci_high": hi,
                         "auc_all_pairs_within_session": mu_all,
                         "wilcoxon_p_matched_vs_all": pw})
    r = pd.DataFrame(rows)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    r.to_csv(out / "time_matched_pairs.csv", index=False, float_format="%.4f")
    print(r.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


# ---------------------------------------------------------------- detrend
def cmd_detrend(a):
    df = pd.read_csv(a.features, sep="\t")
    meta = set(META_COLS) | {"window_type"}
    feats = [c for c in df.columns if c not in meta and pd.api.types.is_numeric_dtype(df[c])]
    blk = df[df["window_type"] == "block"]
    means = blk.groupby(["sub", "ses", "block_idx"])[feats].mean()
    out_df = df.copy()
    for (s, ses), g in means.groupby(level=[0, 1]):
        t = g.index.get_level_values("block_idx").to_numpy(float)
        A = np.c_[np.ones_like(t), t, t ** 2]
        Y = g.to_numpy(float)
        coef = np.full((3, Y.shape[1]), np.nan)
        for j in range(Y.shape[1]):
            ok = ~np.isnan(Y[:, j])
            if ok.sum() >= 4:
                coef[:, j] = np.linalg.lstsq(A[ok], Y[ok, j], rcond=None)[0]
        rows = (out_df["sub"] == s) & (out_df["ses"] == ses)
        tw = out_df.loc[rows, "block_idx"].to_numpy(float)
        trend = np.c_[np.zeros_like(tw), tw, tw ** 2] @ np.nan_to_num(coef)  # keep the intercept
        out_df.loc[rows, feats] = out_df.loc[rows, feats].to_numpy(float) - trend
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dst = out / "all_multimodal_features.tsv"
    out_df.to_csv(dst, sep="\t", index=False)
    (out / "README.txt").write_text(
        "Control matrix: quadratic trend in block position removed per subject x session,\n"
        "fitted on block means of all 1/2/3-Back blocks (label-free, uses the whole session).\n"
        f"Source: {a.features}\n")
    log.info("Detrended matrix -> %s (%d features)", dst, len(feats))


# ---------------------------------------------------------------- twoback
def cmd_twoback(a):
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    df = load_matrix(a.features, levels=(1, 2, 3))
    pool = ranked_pool(df)
    binary = df[df[LABEL_COL].isin([1, 3])].reset_index(drop=True)
    cfg = ML_MODELS["lr"]
    rows = []
    for s in sorted(df["sub"].unique()):
        tr_idx = np.flatnonzero(binary["sub"].to_numpy() != s)
        feats = select_for_train_rows(binary, pool, tr_idx, TOP_N_FEATURES)
        tr = binary.iloc[tr_idx]
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
                         ("scaler", StandardScaler()),
                         ("classifier", LogisticRegression(**cfg["params"]))])
        X = np.nan_to_num(tr[feats].to_numpy(float), nan=np.nan, posinf=np.nan, neginf=np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gs = GridSearchCV(pipe, cfg["grid"], scoring="f1_macro", n_jobs=-1, refit=True,
                              cv=StratifiedGroupKFold(n_splits=N_INNER_FOLDS))
            gs.fit(X, tr[LABEL_COL].to_numpy(), groups=tr["block_uid"].to_numpy())
        te = df[df["sub"] == s]
        Xt = np.nan_to_num(te[feats].to_numpy(float), nan=np.nan, posinf=np.nan, neginf=np.nan)
        pos_col = list(gs.best_estimator_.classes_).index(POS)
        pw = gs.best_estimator_.predict_proba(Xt)[:, pos_col]
        blk = te.assign(p=pw).groupby("block_uid").agg(
            sub=("sub", "first"), ses=("ses", "first"), block_idx=("block_idx", "first"),
            level=(LABEL_COL, "first"), p=("p", "mean")).reset_index()
        rows.append(blk)
        log.info("sub-%s: C=%s, mean p by level %s", s, gs.best_params_["classifier__C"],
                 blk.groupby("level")["p"].mean().round(3).to_dict())
    B = pd.concat(rows, ignore_index=True)

    beh = pd.read_csv(a.behavioral, sep="\t")
    beh["sub"] = beh["sub"].str.replace("sub-", "").str.zfill(2)
    beh["ses"] = beh["ses"].str.replace("ses-", "")
    beh = beh.rename(columns={"block_pos": "block_idx"})
    B = B.merge(beh[["sub", "ses", "block_idx", "bedford", "reconstructed"]],
                on=["sub", "ses", "block_idx"], how="left")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    B.to_csv(out / "twoback_block_probabilities.csv", index=False, float_format="%.5f")

    summ = []
    per_sub = B.groupby(["sub", "level"])["p"].mean().unstack()
    for lev in [1, 2, 3]:
        mu, lo, hi, n = subject_mean_ci(per_sub[lev])
        summ.append({"quantity": f"mean_p_level{lev}", "mean": mu, "ci_low": lo, "ci_high": hi, "n": n})
    for name, col in [("spearman_p_vs_level", "level"), ("spearman_p_vs_bedford", "bedford")]:
        rs = []
        for s, g in B[~B["reconstructed"].fillna(False).astype(bool)].groupby("sub"):
            g = g.dropna(subset=[col])
            if g[col].nunique() > 1:
                rs.append(spearmanr(g["p"], g[col]).statistic)
        mu, lo, hi, n = subject_mean_ci(rs)
        summ.append({"quantity": name, "mean": mu, "ci_low": lo, "ci_high": hi, "n": n})
    # 2-Back between 1- and 3-Back within each subject?
    d21 = (per_sub[2] - per_sub[1]).to_numpy(); d32 = (per_sub[3] - per_sub[2]).to_numpy()
    summ.append({"quantity": "subjects_with_p1<p2<p3", "mean": float(np.mean((d21 > 0) & (d32 > 0))),
                 "ci_low": np.nan, "ci_high": np.nan, "n": len(d21)})
    summ.append({"quantity": "wilcoxon_p_level2_vs_level1", "mean": wilcoxon(d21).pvalue,
                 "ci_low": np.nan, "ci_high": np.nan, "n": len(d21)})
    summ.append({"quantity": "wilcoxon_p_level3_vs_level2", "mean": wilcoxon(d32).pvalue,
                 "ci_low": np.nan, "ci_high": np.nan, "n": len(d32)})
    S = pd.DataFrame(summ)
    S.to_csv(out / "twoback_summary.csv", index=False, float_format="%.4f")
    print(S.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


def main():
    ap = argparse.ArgumentParser(description="Control analyses for the Q1 revision")
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ["position", "pairs", "detrend", "twoback"]:
        p = sp.add_parser(name)
        p.add_argument("--features", required=True, help="all_multimodal_features.tsv")
        p.add_argument("--out", required=True)
        if name == "pairs":
            p.add_argument("--results_dir", required=True, help="Step 05 results/ folder")
            p.add_argument("--cases", nargs="+", type=int, default=[3, 4, 5])
            p.add_argument("--models", nargs="+",
                           default=["lr", "svm", "rf", "xgb", "knn", "nb", "bigru", "attention"])
        if name == "twoback":
            p.add_argument("--behavioral", required=True, help="blocks_behavioral.tsv")
    a = ap.parse_args()
    {"position": cmd_position, "pairs": cmd_pairs, "detrend": cmd_detrend,
     "twoback": cmd_twoback}[a.cmd](a)


if __name__ == "__main__":
    main()
