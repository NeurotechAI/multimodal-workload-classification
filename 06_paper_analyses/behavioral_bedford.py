#!/usr/bin/env python3
"""
behavioral_bedford.py -- Manipulation check: N-back performance and Bedford ratings.
=====================================================================================
Paper analysis (not part of the classification pipeline).  Reads only the raw
BIDS event files, so it does not depend on Steps 02-05.

Question it answers
-------------------
Did the 3-Back blocks actually impose more workload than the 1-Back blocks?
If performance drops and perceived workload rises with N, the objective task
level is a defensible label for the 1-Back vs 3-Back classifier.

Per block (one row per n-back block, both sessions)
---------------------------------------------------
  hits      'Correct'            press on a target
  misses    'Wrong_Not_Pressed'  no press on a target
  fa        'Wrong_Pressed'      press on a non-target
  n_trials  block duration / 2 s (one stimulus every 2 s -> 30 per block)
  targets   hits + misses ;  nontargets = n_trials - targets ;  cr = nontargets - fa
  hit_rate, fa_rate, accuracy = (hits + cr) / n_trials
  dprime    z(H) - z(FA), log-linear correction (Hautus, 1995)
  bedford   the {N}_BEDFORD_{score} marker given in the rest after the block (1-10)
  matb      ecological session only: block lies inside the PHASE_OPENMATB span,
            i.e. it was preceded by an OpenMATB episode
  reconstructed
            START or END marker re-created by the BIDS conversion
            (source = 'reconstructed' in *_events.tsv): the marker stream was
            lost, so the block's responses and rating were not recorded
            (sub-06 / ecologico, two blocks).  Kept in blocks_behavioral.tsv,
            EXCLUDED from every mean and test.

Statistics (subject = unit; one mean per subject x session x level)
-------------------------------------------------------------------
  Friedman test across 1/2/3-Back (+ Kendall's W), per session and metric
  Pairwise Wilcoxon signed-rank (1v2, 2v3, 1v3), Holm-corrected within
  session x metric, effect size = matched-pairs rank-biserial r
  Neutral vs ecological per level (Wilcoxon, Holm across levels)

Usage
-----
  python behavioral_bedford.py --bids-root ../data/raw_bids --out results/behavioral
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "02_process_raw_data"))
from config import PARTICIPANTS, SESSIONS, EXCLUDE_ALL, TASK  # noqa: E402

STIM_INTERVAL_S = 2.0
NOMINAL_BLOCK_S = 60.0
LEVELS = (1, 2, 3)
METRICS = ["accuracy", "hit_rate", "fa_rate", "dprime", "bedford"]
SESSION_LABEL = {"ses-neutral": "Neutral", "ses-ecologico": "Ecological"}

RE_START = re.compile(r"^([123])_BACK_START$")
RE_BEDFORD = re.compile(r"^([123])_BEDFORD_(\d+)$")


def _intervals(ev, start_label, end_label):
    """Pair START/END markers of a phase into [t0, t1) intervals."""
    out, t0 = [], None
    for _, r in ev.iterrows():
        if r.trial_type == start_label:
            t0 = r.onset
        elif r.trial_type == end_label and t0 is not None:
            out.append((t0, r.onset))
            t0 = None
    return out


def parse_session(events_path, sub, ses):
    ev = pd.read_csv(events_path, sep="\t")
    if "source" not in ev.columns:
        ev["source"] = "psychopy"
    ev = ev[["onset", "trial_type", "source"]]
    ev = ev.dropna().sort_values("onset", kind="stable").reset_index(drop=True)
    ev["trial_type"] = ev["trial_type"].astype(str).str.strip()
    ev = ev[ev.trial_type != "acq_gap"].reset_index(drop=True)

    starts = ev[ev.trial_type.str.match(RE_START)].reset_index(drop=True)
    matb_phases = _intervals(ev, "PHASE_OPENMATB_START", "PHASE_OPENMATB_END")

    rows = []
    for i, st in starts.iterrows():
        level = int(RE_START.match(st.trial_type).group(1))
        t0 = st.onset
        t_next = starts.onset.iloc[i + 1] if i + 1 < len(starts) else np.inf

        ends = ev[(ev.trial_type == f"{level}_BACK_END") & (ev.onset > t0) & (ev.onset <= t_next)]
        end_marker_ok = len(ends) > 0
        t1 = ends.onset.iloc[0] if end_marker_ok else min(t0 + NOMINAL_BLOCK_S, t_next)
        reconstructed = (st.source == "reconstructed"
                         or (end_marker_ok and ends.source.iloc[0] == "reconstructed"))

        inside = ev[(ev.onset > t0) & (ev.onset <= t1)]
        hits = int((inside.trial_type == "Correct").sum())
        misses = int((inside.trial_type == "Wrong_Not_Pressed").sum())
        fa = int((inside.trial_type == "Wrong_Pressed").sum())

        n_trials = int(round((t1 - t0) / STIM_INTERVAL_S))
        targets = hits + misses
        nontargets = n_trials - targets
        cr = nontargets - fa

        bed = ev[(ev.onset >= t1) & (ev.onset < t_next) & ev.trial_type.str.match(RE_BEDFORD)]
        bedford, bedford_level_ok = np.nan, np.nan
        if len(bed):
            m = RE_BEDFORD.match(bed.trial_type.iloc[0])
            bedford = int(m.group(2))
            bedford_level_ok = int(m.group(1)) == level

        h = (hits + 0.5) / (targets + 1.0)
        f = (fa + 0.5) / (nontargets + 1.0)
        rows.append({
            "sub": sub, "ses": ses, "block_pos": i, "level": level,
            "matb": any(a <= t0 < b for a, b in matb_phases) if ses == "ses-ecologico" else False,
            "onset_s": round(t0, 3), "duration_s": round(t1 - t0, 3),
            "end_marker_ok": end_marker_ok,
            "reconstructed": bool(reconstructed),
            "n_trials": n_trials, "targets": targets, "nontargets": nontargets,
            "hits": hits, "misses": misses, "fa": fa, "cr": cr,
            "hit_rate": hits / targets if targets else np.nan,
            "fa_rate": fa / nontargets if nontargets else np.nan,
            "accuracy": (hits + cr) / n_trials if n_trials else np.nan,
            "dprime": stats.norm.ppf(h) - stats.norm.ppf(f),
            "bedford": bedford, "bedford_level_ok": bedford_level_ok,
        })
    return rows


def rank_biserial(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return (r[d > 0].sum() - r[d < 0].sum()) / r.sum()


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for k, idx in enumerate(order):
        running = max(running, (len(p) - k) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


def describe(subj):
    """Mean, SD and 95% t-CI of subject means, per session x level x metric."""
    out = []
    for (ses, level), g in subj.groupby(["ses", "level"]):
        for m in METRICS:
            v = g[m].dropna().to_numpy()
            n = len(v)
            mean, sd = v.mean(), v.std(ddof=1)
            half = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n) if n > 1 else np.nan
            out.append({"ses": ses, "level": level, "metric": m, "n": n,
                        "mean": mean, "sd": sd, "ci95_low": mean - half, "ci95_high": mean + half,
                        "median": np.median(v), "q1": np.percentile(v, 25), "q3": np.percentile(v, 75)})
    return pd.DataFrame(out)


def level_tests(subj):
    fr_rows, pw_rows = [], []
    for ses, g in subj.groupby("ses"):
        for m in METRICS:
            wide = g.pivot(index="sub", columns="level", values=m).dropna()
            n = len(wide)
            chi2, p = stats.friedmanchisquare(*[wide[l] for l in LEVELS])
            fr_rows.append({"ses": ses, "metric": m, "n": n, "chi2": chi2, "df": 2,
                            "p": p, "kendall_w": chi2 / (n * (len(LEVELS) - 1))})
            pairs = [(1, 2), (2, 3), (1, 3)]
            ps, recs = [], []
            for a, b in pairs:
                res = stats.wilcoxon(wide[a], wide[b], zero_method="wilcox")
                ps.append(res.pvalue)
                recs.append({"ses": ses, "metric": m, "contrast": f"{a}-Back vs {b}-Back", "n": n,
                             "median_a": wide[a].median(), "median_b": wide[b].median(),
                             "W": res.statistic, "p": res.pvalue,
                             "r_rb": rank_biserial(wide[b], wide[a])})
            for rec, padj in zip(recs, holm(ps)):
                rec["p_holm"] = padj
                pw_rows.append(rec)
    return pd.DataFrame(fr_rows), pd.DataFrame(pw_rows)


def session_tests(subj):
    rows = []
    for m in METRICS:
        recs, ps = [], []
        for level in LEVELS:
            g = subj[subj.level == level].pivot(index="sub", columns="ses", values=m).dropna()
            res = stats.wilcoxon(g["ses-neutral"], g["ses-ecologico"], zero_method="wilcox")
            ps.append(res.pvalue)
            recs.append({"metric": m, "level": level, "n": len(g),
                         "median_neutral": g["ses-neutral"].median(),
                         "median_ecological": g["ses-ecologico"].median(),
                         "W": res.statistic, "p": res.pvalue,
                         "r_rb": rank_biserial(g["ses-ecologico"], g["ses-neutral"])})
        for rec, padj in zip(recs, holm(ps)):
            rec["p_holm"] = padj
            rows.append(rec)
    return pd.DataFrame(rows)


def plot(subj, desc, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6,
                         "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    colors = {"ses-neutral": "#0072B2", "ses-ecologico": "#D55E00"}
    offsets = {"ses-neutral": -0.17, "ses-ecologico": 0.17}
    panels = [("dprime", "Sensitivity d′", "a"), ("bedford", "Bedford rating (1–10)", "b")]

    fig, axes = plt.subplots(1, 2, figsize=(7.48, 2.9), constrained_layout=True)
    rng = np.random.default_rng(0)
    for ax, (metric, ylabel, tag) in zip(axes, panels):
        for ses in SESSIONS:
            c = colors[ses]
            g = subj[subj.ses == ses]
            wide = g.pivot(index="sub", columns="level", values=metric)
            jitter = rng.uniform(-0.04, 0.04, size=len(wide))
            for k, (_, row) in enumerate(wide.iterrows()):
                xs = np.array(LEVELS) + offsets[ses] + jitter[k]
                ax.plot(xs, row.to_numpy(), color=c, alpha=0.18, lw=0.6, zorder=1)
                ax.scatter(xs, row.to_numpy(), s=6, color=c, alpha=0.35, lw=0, zorder=2)
            d = desc[(desc.ses == ses) & (desc.metric == metric)].sort_values("level")
            xs = d.level.to_numpy() + offsets[ses]
            ax.errorbar(xs, d["mean"], yerr=[d["mean"] - d.ci95_low, d.ci95_high - d["mean"]],
                        color=c, lw=2, capsize=0, marker="o", ms=5.5, mec="white", mew=1,
                        zorder=3, label=SESSION_LABEL[ses])
        ax.set_xticks(LEVELS, [f"{l}-Back" for l in LEVELS])
        ax.set_xlim(0.5, 3.5)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", lw=0.4, color="#d9d9d9")
        ax.set_axisbelow(True)
        ax.set_title(f"({tag})", loc="left", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0.5, 10.5)
    axes[1].set_yticks(range(1, 11))
    axes[0].legend(frameon=False, loc="upper right")
    # Caption (LaTeX): thin lines = individual participants; markers and bars =
    # mean and 95% CI of participant means.
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"fig_manipulation_check.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--bids-root", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("results/behavioral"))
    ap.add_argument("--include-excluded", action="store_true",
                    help="Also analyse the subjects in EXCLUDE_ALL")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    subs = [s for s in PARTICIPANTS if args.include_excluded or s not in EXCLUDE_ALL]
    rows, missing = [], []
    for sub in subs:
        for ses in SESSIONS:
            f = args.bids_root / sub / ses / "eeg" / f"{sub}_{ses}_{TASK}_events.tsv"
            if not f.exists():
                missing.append(str(f))
                continue
            rows.extend(parse_session(f, sub, ses))
    blocks = pd.DataFrame(rows)
    blocks.to_csv(args.out / "blocks_behavioral.tsv", sep="\t", index=False)
    excluded = blocks[blocks.reconstructed]
    blocks = blocks[~blocks.reconstructed]   # no recorded responses: out of every statistic

    subj = (blocks.groupby(["sub", "ses", "level"])[METRICS].mean().reset_index())
    subj.to_csv(args.out / "subject_means.tsv", sep="\t", index=False)

    desc = describe(subj)
    desc.to_csv(args.out / "descriptives.tsv", sep="\t", index=False)
    fr, pw = level_tests(subj)
    fr.to_csv(args.out / "stats_friedman_levels.tsv", sep="\t", index=False)
    pw.to_csv(args.out / "stats_wilcoxon_levels.tsv", sep="\t", index=False)
    st = session_tests(subj)
    st.to_csv(args.out / "stats_wilcoxon_sessions.tsv", sep="\t", index=False)

    # Ecological session split by OpenMATB context (descriptive)
    eco = blocks[blocks.ses == "ses-ecologico"]
    eco_ctx = (eco.groupby(["sub", "matb", "level"])[METRICS].mean().reset_index()
               .groupby(["matb", "level"])[METRICS].agg(["mean", "std"]))
    eco_ctx.to_csv(args.out / "ecological_by_matb_context.tsv", sep="\t")

    plot(subj, desc, args.out)

    # QC summary
    qc = blocks.groupby(["ses"]).agg(blocks=("level", "size"),
                                     missing_end_marker=("end_marker_ok", lambda s: int((~s).sum())),
                                     missing_bedford=("bedford", lambda s: int(s.isna().sum())),
                                     bedford_level_mismatch=("bedford_level_ok",
                                                             lambda s: int((s == False).sum())))  # noqa: E712
    blocks_per = blocks.groupby(["sub", "ses"]).size().unstack()
    with open(args.out / "qc_summary.txt", "w", encoding="utf-8") as fh:
        fh.write(f"Subjects analysed: {len(subs)} ({', '.join(subs)})\n")
        fh.write(f"Missing event files: {missing or 'none'}\n")
        fh.write(f"Blocks excluded (reconstructed markers, no responses recorded): {len(excluded)}"
                 + "".join(f"\n  {r.sub} {r.ses} block_pos={r.block_pos} level={r.level}"
                           for r in excluded.itertuples()) + "\n\n")
        fh.write(qc.to_string() + "\n\nBlocks per subject x session:\n")
        fh.write(blocks_per.to_string() + "\n\nTrials per block (n_trials):\n")
        fh.write(blocks.n_trials.value_counts().to_string() + "\n\nTargets per block:\n")
        fh.write(blocks.targets.describe().to_string() + "\n")

    pd.set_option("display.width", 160)
    print(qc.to_string(), "\n")
    print(desc[desc.metric.isin(["accuracy", "hit_rate", "fa_rate", "dprime", "bedford"])]
          .round(3).to_string(index=False), "\n")
    print(fr.round(4).to_string(index=False), "\n")
    print(pw.round(4).to_string(index=False), "\n")
    print(st.round(4).to_string(index=False), "\n")
    print(eco_ctx.round(3).to_string())


if __name__ == "__main__":
    main()
