"""
run_step02.py — Unified multimodal preprocessing (Step 02).
============================================================
For each (participant, session) pair:
  1. Extract canonical block metadata from _events.tsv  (shared)
  2. Preprocess EEG continuous signal                    (eeg.py)
  3. Preprocess eye-tracking signals + detect events     (eyetracking.py)
  4. Preprocess ECG + detect R-peaks                     (ecg.py)

Usage:
  python run_step02.py --bids-root ../data/raw_bids --output-root ../data/processed
  python run_step02.py --bids-root ../data/raw_bids --output-root ../data/processed --sub 01 --ses neutral
  python run_step02.py --bids-root ../data/raw_bids --output-root ../data/processed --modality eeg
  python run_step02.py --bids-root ../data/raw_bids --output-root ../data/processed --modality ecg
  python run_step02.py --bids-root ../data/raw_bids --output-root ../data/processed --no-charts

Outputs:
  data/processed/sub-XX/ses-YY/
      eeg/
          sub-XX_ses-YY_task-nback_desc-preproc_eeg.fif   (ocular ICA applied)
          sub-XX_ses-YY_task-nback_desc-preproc_eeg.json
          sub-XX_ses-YY_task-nback_desc-ocular_ica.fif
          sub-XX_ses-YY_task-nback_desc-ocular_components.tsv
      eyetracking/
          sub-XX_ses-YY_task-nback_pupil_clean.tsv
          sub-XX_ses-YY_task-nback_gaze_clean.tsv
          sub-XX_ses-YY_task-nback_events_blinks.tsv
          sub-XX_ses-YY_task-nback_events_fixations.tsv
          sub-XX_ses-YY_task-nback_events_saccades.tsv
      ecg/
          sub-XX_ses-YY_task-nback_desc-rawrecon_ecg.tsv.gz
          sub-XX_ses-YY_task-nback_desc-rawrecon_ecg.json
          sub-XX_ses-YY_task-nback_desc-preproc_ecg.tsv.gz
          sub-XX_ses-YY_task-nback_desc-preproc_ecg.json
          sub-XX_ses-YY_task-nback_desc-rpeaks_events.tsv
          sub-XX_ses-YY_task-nback_desc-rpeaks_events.json
      sub-XX_ses-YY_task-nback_blocks_metadata.csv   (shared)
  data/processed/processing_summary_step02.csv
  results/02_preprocessing/preprocessing_qa/*.png     (EEG spectral QA)
  results/02_preprocessing/ica_qa/*.png               (ICA component topographies)
"""

import argparse
import logging
import sys
import traceback
from pathlib import Path

# Ensure the project directory is in sys.path so that `config` and
# `preprocessing.*` are importable regardless of working directory.
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

import pandas as pd

from config import (
    TASK, PARTICIPANTS, SESSIONS, TRIM_MARKER,
    EXCLUDE_ALL, EXCLUDE_EEG, EXCLUDE_ET, EXCLUDE_ECG,
)
from preprocessing.blocks import extract_block_metadata, nback_blocks_for_et
from preprocessing.eeg import preprocess_eeg_session
from preprocessing.eyetracking import preprocess_et_session
from preprocessing.ecg import preprocess_ecg_session

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────

def get_et_start_time(bids_root, sub_id, ses_id):
    """Read the physio StartTime from the eye1 JSON sidecar."""
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    eeg_dir = Path(bids_root) / participant / session / "eeg"
    jsn = eeg_dir / f"{prefix}_recording-eye1_physio.json"
    if jsn.exists():
        import json
        with open(jsn) as f:
            meta = json.load(f)
        return float(meta.get("StartTime", 0.0))
    return 0.0


def has_et_data(bids_root, sub_id, ses_id):
    """Check whether eye-tracking physio files exist for this session."""
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    eeg_dir = Path(bids_root) / participant / session / "eeg"
    return bool(list(eeg_dir.glob(f"{prefix}_recording-eye1_physio*")))


def has_eeg_data(bids_root, sub_id, ses_id):
    """Check whether the raw EEG .vhdr file exists for this session."""
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    eeg_dir = Path(bids_root) / participant / session / "eeg"
    return (eeg_dir / f"{prefix}_eeg.vhdr").exists()


def has_ecg_data(bids_root, sub_id, ses_id):
    """Check whether the raw ECG physio file exists for this session."""
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    eeg_dir = Path(bids_root) / participant / session / "eeg"
    return (eeg_dir / f"{prefix}_recording-ecg_physio.tsv.gz").exists()


# ──────────────────────────────────────────────────────────────────────────
# Per-session processing
# ──────────────────────────────────────────────────────────────────────────

def process_one_session(sub_id, ses_id, bids_root, output_root, results_root,
                        modalities, no_charts):
    """Run all requested modalities for one (sub, ses) pair."""
    participant = f"sub-{sub_id}"
    session = f"ses-{ses_id}"
    prefix = f"{participant}_{session}_{TASK}"
    results = []

    log.info(f"\n{'─' * 65}")
    log.info(f" {participant} | {session}")
    log.info(f"{'─' * 65}")

    # ── 1. Shared block metadata ──────────────────────────────────────
    events_tsv = Path(bids_root) / participant / session / "eeg" / f"{prefix}_events.tsv"
    if not events_tsv.exists():
        log.warning(f"  No _events.tsv found — skipping session entirely")
        return [{"modality": "blocks", "sub": sub_id, "ses": ses_id,
                 "status": "error", "reason": "missing events.tsv"}]

    log.info("  Extracting shared block metadata...")
    block_meta = extract_block_metadata(events_tsv, participant, session)

    if not block_meta.empty:
        meta_dir = Path(output_root) / participant / session
        meta_dir.mkdir(parents=True, exist_ok=True)
        meta_path = meta_dir / f"{prefix}_blocks_metadata.csv"
        block_meta.to_csv(meta_path, index=False)
        log.info(f"  Blocks: {len(block_meta)} saved → {meta_path.name}")

        nback_count = block_meta["Condition"].str.contains("Back").sum()
        log.info(f"    N-back blocks: {nback_count}")
    else:
        log.warning("  No blocks extracted from events")

    results.append({
        "modality": "blocks", "sub": sub_id, "ses": ses_id,
        "status": "ok", "n_blocks": len(block_meta),
    })

    # ── 2. EEG ────────────────────────────────────────────────────────
    if "eeg" in modalities:
        exclude_eeg = EXCLUDE_ALL | EXCLUDE_EEG
        if participant in exclude_eeg:
            log.info(f"  EEG: {participant} excluded — skipped")
            results.append({"modality": "eeg", "sub": sub_id, "ses": ses_id,
                            "status": "excluded"})
        elif not has_eeg_data(bids_root, sub_id, ses_id):
            log.warning(f"  EEG: no .vhdr found — skipped")
            results.append({"modality": "eeg", "sub": sub_id, "ses": ses_id,
                            "status": "missing"})
        else:
            try:
                r = preprocess_eeg_session(
                    sub_id, ses_id, bids_root, output_root, results_root,
                )
                results.append(r if r else {
                    "modality": "eeg", "sub": sub_id, "ses": ses_id,
                    "status": "skipped",
                })
            except Exception as e:
                log.error(f"  EEG FAILED: {e}")
                traceback.print_exc()
                results.append({"modality": "eeg", "sub": sub_id, "ses": ses_id,
                                "status": "error", "reason": str(e)})

    # ── 3. Eye-tracking ───────────────────────────────────────────────
    if "et" in modalities:
        exclude_et = EXCLUDE_ALL | EXCLUDE_ET
        if participant in exclude_et:
            log.info(f"  ET: {participant} excluded — skipped")
            results.append({"modality": "eyetracking", "sub": sub_id, "ses": ses_id,
                            "status": "excluded"})
        elif not has_et_data(bids_root, sub_id, ses_id):
            log.warning(f"  ET: no physio files found — skipped")
            results.append({"modality": "eyetracking", "sub": sub_id, "ses": ses_id,
                            "status": "missing"})
        else:
            try:
                # Convert block metadata to ET time coordinates
                start_time = get_et_start_time(bids_root, sub_id, ses_id)
                block_events_et = nback_blocks_for_et(block_meta, start_time)

                r = preprocess_et_session(
                    sub_id, ses_id, bids_root, output_root, block_events_et,
                    generate_charts=not no_charts, trim_marker=TRIM_MARKER,
                )
                results.append(r)
            except Exception as e:
                log.error(f"  ET FAILED: {e}")
                traceback.print_exc()
                results.append({"modality": "eyetracking", "sub": sub_id, "ses": ses_id,
                                "status": "error", "reason": str(e)})

    # ── 4. ECG ─────────────────────────────────────────────────────────
    if "ecg" in modalities:
        exclude_ecg = EXCLUDE_ALL | EXCLUDE_ECG
        if participant in exclude_ecg:
            log.info(f"  ECG: {participant} excluded — skipped")
            results.append({"modality": "ecg", "sub": sub_id, "ses": ses_id,
                            "status": "excluded"})
        elif not has_ecg_data(bids_root, sub_id, ses_id):
            log.warning(f"  ECG: no physio file found — skipped")
            results.append({"modality": "ecg", "sub": sub_id, "ses": ses_id,
                            "status": "missing"})
        else:
            try:
                r = preprocess_ecg_session(
                    sub_id, ses_id, bids_root, output_root,
                )
                results.append(r if r else {
                    "modality": "ecg", "sub": sub_id, "ses": ses_id,
                    "status": "skipped",
                })
            except Exception as e:
                log.error(f"  ECG FAILED: {e}")
                traceback.print_exc()
                results.append({"modality": "ecg", "sub": sub_id, "ses": ses_id,
                                "status": "error", "reason": str(e)})

    return results


# ──────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Step 02: Unified multimodal preprocessing",
    )
    ap.add_argument("--bids-root", type=Path, required=True,
                    help="Path to raw BIDS dataset root")
    ap.add_argument("--output-root", type=Path, required=True,
                    help="Path to processed data output root")
    ap.add_argument("--results-root", type=Path, default=None,
                    help="Path for QA artefacts (default: output-root/../results/02_preprocessing)")
    ap.add_argument("--sub", default=None,
                    help="Process only this subject (e.g. '01')")
    ap.add_argument("--ses", default=None,
                    help="Process only this session (e.g. 'neutral')")
    ap.add_argument("--modality", default=None,
                    help="Comma-separated modalities to run: eeg,et,ecg (default: all)")
    ap.add_argument("--no-charts", action="store_true",
                    help="Skip validation chart generation (faster)")
    args = ap.parse_args()

    # Resolve results root
    if args.results_root is None:
        args.results_root = args.output_root.parent / "results" / "02_preprocessing"

    # Determine which modalities to run
    if args.modality:
        modalities = {m.strip().lower() for m in args.modality.split(",")}
    else:
        modalities = {"eeg", "et", "ecg"}

    # Filter participants / sessions
    participants = PARTICIPANTS
    sessions = SESSIONS
    if args.sub:
        participants = [f"sub-{args.sub}" if not args.sub.startswith("sub-")
                        else args.sub]
    if args.ses:
        sessions = [f"ses-{args.ses}" if not args.ses.startswith("ses-")
                    else args.ses]

    log.info("=" * 65)
    log.info(" Step 02 — Unified Multimodal Preprocessing")
    log.info("=" * 65)
    log.info(f"  BIDS root:    {args.bids_root}")
    log.info(f"  Output root:  {args.output_root}")
    log.info(f"  Results root: {args.results_root}")
    log.info(f"  Modalities:   {', '.join(sorted(modalities))}")
    log.info(f"  Subjects:     {len(participants)}")
    log.info(f"  Sessions:     {', '.join(sessions)}")

    all_results = []

    for participant in participants:
        sub_id = participant.replace("sub-", "")
        for session in sessions:
            ses_id = session.replace("ses-", "")
            session_results = process_one_session(
                sub_id, ses_id,
                args.bids_root, args.output_root, args.results_root,
                modalities, args.no_charts,
            )
            all_results.extend(session_results)

    # ── Summary ───────────────────────────────────────────────────────
    log.info(f"\n{'=' * 65}")
    log.info(" SUMMARY")
    log.info(f"{'=' * 65}")

    df = pd.DataFrame(all_results)
    args.output_root.mkdir(parents=True, exist_ok=True)
    summary_path = args.output_root / "processing_summary_step02.csv"
    df.to_csv(summary_path, index=False)

    for mod in sorted(df["modality"].unique()):
        subset = df[df["modality"] == mod]
        ok = (subset["status"] == "ok").sum()
        err = (subset["status"] == "error").sum()
        skip = len(subset) - ok - err
        log.info(f"  {mod:15s}  ok={ok}  error={err}  skipped/excluded={skip}")

    log.info(f"\n  Summary → {summary_path}")


if __name__ == "__main__":
    main()
