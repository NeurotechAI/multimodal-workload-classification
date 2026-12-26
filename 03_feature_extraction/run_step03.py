"""
run_step03.py — Multimodal feature extraction on two time scales (Step 03).
============================================================================
For each (participant, session):
  1. Load block metadata from Step 02 and derive the usable span of every
     n-back block (block onset + BLOCK_TRIM_START_S .. block offset)
  2. Tile each span with fast windows (4 s, 2 s stride, stimulus-aligned)
  3. FAST features, one row per window:  EEG (all) + pupil + fixations + gaze
     path + saccade/blink occurrence indicators
  4. SLOW features, one row per block:   ECG/HRV + ocular event rates and
     conditional means + gaze entropy
  5. Broadcast the slow rows onto the fast windows of the same block
  6. Consolidate all sessions

Why two scales
--------------
Saccades, blinks and heartbeats are sparse counting processes.  On a 3 s
window 47.5% of rows had no saccade and 53.3% no blink, and an ECG window
held ~11 RR intervals -- too few for anything but mean rate.  Over a ~56 s
block a subject makes ~24 saccades, ~14 blinks and ~75 beats, so rates,
conditional means and time-domain HRV are all well defined.  EEG spectra and
pupil dynamics, by contrast, are stationary enough over 4 s and benefit from
the extra rows.  See AUDIT.md H7, H9, H15.

Broadcasting a per-block value onto that block's windows is valid for
MODELLING -- it is the cardiac / oculomotor context of the window -- but not
for significance testing, which is why Step 04 de-duplicates to one row per
block before scoring slow features.

Windows never straddle a block boundary, so block-level cross-validation is
exact by construction.  The previous design mapped ECG features onto the
primary grid by nearest window centre, which attached out-of-block cardiac
data to 10.8% of rows (AUDIT.md I1).

Usage:
  python run_step03.py --processed-root ../data/processed --output-root ../data/features_4s_50
  python run_step03.py --processed-root ../data/processed --output-root ../data/features_4s_50 --sub 04 --ses neutral
  python run_step03.py --processed-root ../data/processed --output-root ../data/features_4s_50 --modality eeg
  python run_step03.py --processed-root ../data/processed --output-root ../data/features_4s_50 --workers 4

Output structure:
  <output-root>/sub-XX/ses-YY/
      window_grid.tsv                                   fast grid (4 s)
      block_spans.tsv                                   slow spans (~56 s)
      sub-XX_ses-YY_task-nback_eeg_features.tsv         fast, per window
      sub-XX_ses-YY_task-nback_et_features.tsv          fast, per window
      sub-XX_ses-YY_task-nback_et_block_features.tsv    slow, per block
      sub-XX_ses-YY_task-nback_ecg_features.tsv         slow, per block
      sub-XX_ses-YY_task-nback_ecg_qc.tsv               QC sidecar, per block
      sub-XX_ses-YY_task-nback_multimodal_features.tsv  merged, per window
  <output-root>/
      all_multimodal_features.tsv
      all_ecg_qc.tsv
      feature_extraction_summary.csv
"""

import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

import pandas as pd

# Ensure project imports work
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from config_step03 import (
    TASK, PARTICIPANTS, SESSIONS,
    EXCLUDE_ALL, EXCLUDE_EEG, EXCLUDE_ET, EXCLUDE_ECG,
    WINDOW_SIZE_S, OVERLAP_FRAC, BLOCK_TRIM_START_S,
)
from windowing import build_window_grid, block_spans, nback_blocks_df
from features_et import extract_et_features
from features_eeg import extract_eeg_features
from features_ecg import extract_ecg_block_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

META_COLS = ["sub", "ses", "window_id", "window_start", "window_end",
             "block_idx", "block_level", "window_type"]


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def load_blocks_metadata(processed_root, sub_id, ses_id):
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    path = Path(processed_root) / participant / session / f"{prefix}_blocks_metadata.csv"
    if not path.exists():
        return None, path
    return pd.read_csv(path), path


def _physio_start_time(processed_root, sub_id, ses_id, recording):
    """StartTime of a physio stream, from its BIDS JSON sidecar."""
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    jsn = (Path(processed_root).parent / "raw_bids" / participant / session
           / "eeg" / f"{prefix}_recording-{recording}_physio.json")
    if jsn.exists():
        with open(jsn) as f:
            return float(json.load(f).get("StartTime", 0.0))
    return 0.0


def get_et_start_time(processed_root, sub_id, ses_id):
    return _physio_start_time(processed_root, sub_id, ses_id, "eye1")


def get_ecg_start_time(processed_root, sub_id, ses_id):
    return _physio_start_time(processed_root, sub_id, ses_id, "ecg")


def _session_dir(processed_root, sub_id, ses_id, sub_path=None):
    d = Path(processed_root) / f"sub-{sub_id}" / f"ses-{ses_id}"
    return d / sub_path if sub_path else d


def has_et_data(processed_root, sub_id, ses_id):
    d = _session_dir(processed_root, sub_id, ses_id, "eyetracking")
    return d.exists() and any(d.glob("*_pupil_clean.tsv"))


def has_eeg_data(processed_root, sub_id, ses_id):
    return get_eeg_fif_path(processed_root, sub_id, ses_id).exists()


def get_eeg_fif_path(processed_root, sub_id, ses_id):
    prefix = f"sub-{sub_id}_ses-{ses_id}_{TASK}"
    return _session_dir(processed_root, sub_id, ses_id, "eeg") / f"{prefix}_desc-preproc_eeg.fif"


def has_ecg_data(processed_root, sub_id, ses_id):
    d = _session_dir(processed_root, sub_id, ses_id, "ecg")
    return d.exists() and any(d.glob("*_desc-preproc_ecg.tsv.gz"))


def broadcast_slow(slow_df, grid, sub, ses):
    """Attach one slow row per block to every fast window of that block.

    Valid for modelling; Step 04 de-duplicates before scoring (AUDIT.md H5).
    """
    drop = [c for c in ("sub", "ses", "block_level", "span_start", "span_end")
            if c in slow_df.columns]
    slim = slow_df.drop(columns=drop)
    return grid[["window_id", "block_idx"]].merge(slim, on="block_idx", how="left")


# ──────────────────────────────────────────────────────────────────────────
# Per-session processing
# ──────────────────────────────────────────────────────────────────────────

def process_one_session(sub_id, ses_id, processed_root, output_root, modalities,
                        window_size=WINDOW_SIZE_S, overlap=OVERLAP_FRAC,
                        trim_start=BLOCK_TRIM_START_S):
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    results = []

    log.info(f"\n{'─' * 65}")
    log.info(f" {participant} | {session}")
    log.info(f"{'─' * 65}")

    # ── 1. Blocks, spans and the fast grid (all in EEG time) ──────────
    blocks_meta, meta_path = load_blocks_metadata(processed_root, sub_id, ses_id)
    if blocks_meta is None:
        log.warning(f"  No blocks_metadata.csv at {meta_path} — skipping")
        return [{"sub": sub_id, "ses": ses_id, "status": "error",
                 "reason": "missing blocks_metadata.csv"}]

    nback = nback_blocks_df(blocks_meta, time_offset=0.0)
    if nback.empty:
        log.warning("  No N-back blocks found — skipping")
        return [{"sub": sub_id, "ses": ses_id, "status": "error",
                 "reason": "no nback blocks"}]

    spans = block_spans(nback, trim_start=trim_start)
    grid = build_window_grid(nback, window_size=window_size,
                             overlap=overlap, trim_start=trim_start)
    if grid.empty:
        log.warning("  No windows fit inside any block — skipping")
        return [{"sub": sub_id, "ses": ses_id, "status": "error",
                 "reason": "no windows"}]

    stride = window_size * (1.0 - overlap)
    log.info(f"  {len(spans)} blocks, span {spans['duration'].min():.1f}"
             f"–{spans['duration'].max():.1f}s after {trim_start:.0f}s trim")
    log.info(f"  {len(grid)} fast windows ({window_size}s, stride {stride}s) — "
             f"{grid.groupby('block_idx').size().min()}–"
             f"{grid.groupby('block_idx').size().max()} per block")

    feat_dir = Path(output_root) / participant / session
    feat_dir.mkdir(parents=True, exist_ok=True)
    grid.to_csv(feat_dir / "window_grid.tsv", sep="\t", index=False,
                float_format="%.6f", na_rep="n/a")
    spans.to_csv(feat_dir / "block_spans.tsv", sep="\t", index=False,
                 float_format="%.6f", na_rep="n/a")

    fast_parts, slow_parts = [], []

    # ── 2. EEG (fast) ─────────────────────────────────────────────────
    if "eeg" in modalities:
        if participant in (EXCLUDE_ALL | EXCLUDE_EEG):
            log.info(f"  EEG: {participant} excluded")
        elif not has_eeg_data(processed_root, sub_id, ses_id):
            log.warning("  EEG: no preprocessed .fif found")
        else:
            try:
                log.info("  EEG: extracting fast features...")
                eeg = extract_eeg_features(
                    get_eeg_fif_path(processed_root, sub_id, ses_id),
                    grid, sub_id, ses_id)
                eeg.to_csv(feat_dir / f"{prefix}_eeg_features.tsv", sep="\t",
                           index=False, float_format="%.6f", na_rep="NaN")
                fast_parts.append(eeg)
                results.append({"modality": "eeg", "sub": sub_id, "ses": ses_id,
                                "status": "ok", "n_rows": len(eeg),
                                "scale": "window"})
            except Exception as e:
                log.error(f"  EEG FAILED: {e}")
                traceback.print_exc()
                results.append({"modality": "eeg", "sub": sub_id, "ses": ses_id,
                                "status": "error", "reason": str(e)})

    # ── 3. Eye-tracking (fast + slow) ─────────────────────────────────
    if "et" in modalities:
        if participant in (EXCLUDE_ALL | EXCLUDE_ET):
            log.info(f"  ET: {participant} excluded")
        elif not has_et_data(processed_root, sub_id, ses_id):
            log.warning("  ET: no processed data found")
        else:
            try:
                log.info("  ET: extracting fast + slow features...")
                fast, slow = extract_et_features(
                    _session_dir(processed_root, sub_id, ses_id, "eyetracking"),
                    prefix, grid, spans, sub_id, ses_id,
                    time_offset=get_et_start_time(processed_root, sub_id, ses_id))
                fast.to_csv(feat_dir / f"{prefix}_et_features.tsv", sep="\t",
                            index=False, float_format="%.6f", na_rep="NaN")
                slow.to_csv(feat_dir / f"{prefix}_et_block_features.tsv", sep="\t",
                            index=False, float_format="%.6f", na_rep="NaN")
                fast_parts.append(fast)
                slow_parts.append(slow)
                results.append({"modality": "et", "sub": sub_id, "ses": ses_id,
                                "status": "ok", "n_rows": len(fast),
                                "n_blocks": len(slow), "scale": "window+block"})
            except Exception as e:
                log.error(f"  ET FAILED: {e}")
                traceback.print_exc()
                results.append({"modality": "et", "sub": sub_id, "ses": ses_id,
                                "status": "error", "reason": str(e)})

    # ── 4. ECG (slow only) ────────────────────────────────────────────
    if "ecg" in modalities:
        if participant in (EXCLUDE_ALL | EXCLUDE_ECG):
            log.info(f"  ECG: {participant} excluded")
        elif not has_ecg_data(processed_root, sub_id, ses_id):
            log.warning("  ECG: no processed data found")
        else:
            try:
                log.info("  ECG: extracting slow features...")
                ecg, qc = extract_ecg_block_features(
                    _session_dir(processed_root, sub_id, ses_id, "ecg"),
                    prefix, spans, sub_id, ses_id,
                    time_offset=get_ecg_start_time(processed_root, sub_id, ses_id))
                ecg.to_csv(feat_dir / f"{prefix}_ecg_features.tsv", sep="\t",
                           index=False, float_format="%.6f", na_rep="NaN")
                qc.to_csv(feat_dir / f"{prefix}_ecg_qc.tsv", sep="\t",
                          index=False, float_format="%.6f", na_rep="NaN")
                slow_parts.append(ecg)
                results.append({"modality": "ecg", "sub": sub_id, "ses": ses_id,
                                "status": "ok", "n_blocks": len(ecg),
                                "scale": "block"})
            except Exception as e:
                log.error(f"  ECG FAILED: {e}")
                traceback.print_exc()
                results.append({"modality": "ecg", "sub": sub_id, "ses": ses_id,
                                "status": "error", "reason": str(e)})

    # ── 5. Merge: fast on window_id, slow broadcast on block_idx ──────
    if not fast_parts:
        log.warning("  No fast features — nothing to merge")
        return results

    merged = grid.copy()
    merged.insert(0, "ses", ses_id)
    merged.insert(0, "sub", sub_id)
    merged = merged[META_COLS]

    for part in fast_parts:
        cols = [c for c in part.columns if c not in META_COLS]
        merged = merged.merge(part[["window_id"] + cols], on="window_id", how="left")

    for part in slow_parts:
        b = broadcast_slow(part, grid, sub_id, ses_id)
        cols = [c for c in b.columns if c not in ("window_id", "block_idx")]
        merged = merged.merge(b[["window_id"] + cols], on="window_id", how="left")

    out_path = feat_dir / f"{prefix}_multimodal_features.tsv"
    merged.to_csv(out_path, sep="\t", index=False,
                  float_format="%.6f", na_rep="NaN")
    n_feat = len(merged.columns) - len(META_COLS)
    log.info(f"  Merged: {len(merged)} windows × {n_feat} features → {out_path.name}")

    return results


def _worker_session(args_tuple):
    """Top-level function for ProcessPoolExecutor (must be picklable)."""
    (sub_id, ses_id, processed_root, output_root, modalities,
     window_size, overlap, trim_start) = args_tuple
    return process_one_session(
        sub_id, ses_id, processed_root, output_root, modalities,
        window_size=window_size, overlap=overlap, trim_start=trim_start,
    )


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Step 03: multimodal feature extraction on two time scales")
    ap.add_argument("--processed-root", type=Path, required=True,
                    help="Root of processed data from Step 02")
    ap.add_argument("--output-root", type=Path, required=True,
                    help="Root for feature output")
    ap.add_argument("--sub", default=None)
    ap.add_argument("--ses", default=None)
    ap.add_argument("--modality", default=None,
                    help="Comma-separated: eeg,et,ecg (default: all)")
    ap.add_argument("--window-size", type=float, default=WINDOW_SIZE_S,
                    help=f"Fast window duration in seconds (default: {WINDOW_SIZE_S})")
    ap.add_argument("--overlap", type=float, default=OVERLAP_FRAC,
                    help=f"Fast window overlap fraction 0-1 (default: {OVERLAP_FRAC})")
    ap.add_argument("--trim-start", type=float, default=BLOCK_TRIM_START_S,
                    help=f"Seconds discarded at the start of every block "
                         f"(default: {BLOCK_TRIM_START_S})")
    ap.add_argument("--workers", type=int, default=1,
                    help="Parallel workers for session processing (default: 1)")
    args = ap.parse_args()

    modalities = ({m.strip().lower() for m in args.modality.split(",")}
                  if args.modality else {"eeg", "et", "ecg"})

    participants = PARTICIPANTS
    sessions = SESSIONS
    if args.sub:
        participants = [args.sub if args.sub.startswith("sub-") else f"sub-{args.sub}"]
    if args.ses:
        sessions = [args.ses if args.ses.startswith("ses-") else f"ses-{args.ses}"]

    stride = args.window_size * (1 - args.overlap)
    log.info("=" * 65)
    log.info(" Step 03 — Multimodal Feature Extraction (two time scales)")
    log.info("=" * 65)
    log.info(f"  Processed root: {args.processed_root}")
    log.info(f"  Output root:    {args.output_root}")
    log.info(f"  Modalities:     {', '.join(sorted(modalities))}")
    log.info(f"  Fast windows:   {args.window_size}s, stride {stride}s "
             f"({args.overlap*100:.0f}% overlap)")
    log.info(f"  Block trim:     {args.trim_start}s at block onset")
    log.info(f"  Slow features:  one row per block, broadcast to its windows")
    log.info(f"  Workers:        {args.workers}")

    jobs = [(p.replace("sub-", ""), s.replace("ses-", ""))
            for p in participants for s in sessions]
    all_results = []

    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        worker_args = [(sub, ses, args.processed_root, args.output_root,
                        modalities, args.window_size, args.overlap,
                        args.trim_start) for sub, ses in jobs]
        log.info(f"  Launching {len(jobs)} sessions across {args.workers} workers...")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(_worker_session, wa): wa[:2] for wa in worker_args}
            for future in as_completed(futures):
                sub_id, ses_id = futures[future]
                try:
                    all_results.extend(future.result())
                except Exception as e:
                    log.error(f"  Worker FAILED sub-{sub_id}/ses-{ses_id}: {e}")
                    all_results.append({"sub": sub_id, "ses": ses_id,
                                        "status": "error", "reason": str(e)})
    else:
        for sub_id, ses_id in jobs:
            all_results.extend(process_one_session(
                sub_id, ses_id, args.processed_root, args.output_root, modalities,
                window_size=args.window_size, overlap=args.overlap,
                trim_start=args.trim_start))

    # ── Consolidate ───────────────────────────────────────────────────
    args.output_root.mkdir(parents=True, exist_ok=True)
    for pattern, out_name in [("multimodal_features", "all_multimodal_features.tsv"),
                              ("ecg_qc", "all_ecg_qc.tsv")]:
        parts = []
        for participant in participants:
            for session in sessions:
                p = (Path(args.output_root) / participant / session
                     / f"{participant}_{session}_{TASK}_{pattern}.tsv")
                if p.exists():
                    parts.append(pd.read_csv(p, sep="\t"))
        if parts:
            cat = pd.concat(parts, ignore_index=True)
            path = args.output_root / out_name
            cat.to_csv(path, sep="\t", index=False,
                       float_format="%.6f", na_rep="NaN")
            log.info(f"\n  Consolidated: {path} "
                     f"({len(cat)} rows × {len(cat.columns)} columns)")

    log.info(f"\n{'=' * 65}")
    log.info(" SUMMARY")
    log.info(f"{'=' * 65}")
    df = pd.DataFrame(all_results)
    if not df.empty:
        df.to_csv(args.output_root / "feature_extraction_summary.csv", index=False)
        if "modality" in df.columns:
            for mod in sorted(df["modality"].dropna().unique()):
                sub = df[df["modality"] == mod]
                log.info(f"  {mod:5s}  ok={(sub['status'] == 'ok').sum()}  "
                         f"error={(sub['status'] == 'error').sum()}")


if __name__ == "__main__":
    main()
