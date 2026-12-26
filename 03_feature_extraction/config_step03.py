"""
config_step03.py — Shared parameters for Step 03 (windowing + feature extraction).
===================================================================================
Two time scales, one rule:

    FAST features are computed per window.
    SLOW features are computed once per block and broadcast to its windows.

The split is not a convenience -- it is what the signals support.  EEG spectra
and pupil dynamics are stationary enough over a few seconds; HRV and ocular
event rates are not, because they are counting processes whose events are
sparse at that scale.  Computing them per window produced features that were
50% NaN (saccades, blinks) or numerically meaningless (frequency-domain HRV).
See AUDIT.md H9, H15.

Window grid
-----------
The n-back task presents one stimulus every 2.0 s (verified from the response
markers: inter-response intervals are integer multiples of 2.0 s).  Blocks are
60.0 s, i.e. 30 stimuli.  The grid is therefore locked to the stimulus rate:

    4 s window, 2 s stride  ->  each window spans exactly 2 stimuli and
                                advances by exactly 1 stimulus
    first 4 s of each block trimmed -> drops the onset transient and the two
                                trials that have no n-back history to answer
    56 s usable / 2 s stride -> 27 windows per block

Windows are generated inside blocks only and can never straddle a block
boundary, which is what block-level cross-validation requires.
"""

import sys
from pathlib import Path

# Ensure the Step 02 config is importable
_STEP02_DIR = Path(__file__).resolve().parent.parent / "02_process_raw_data"
if str(_STEP02_DIR) not in sys.path:
    sys.path.insert(0, str(_STEP02_DIR))

from config import (                     # noqa: E402  — re-export shared constants
    TASK, PARTICIPANTS, SESSIONS,
    EXCLUDE_ALL, EXCLUDE_EEG, EXCLUDE_ET, EXCLUDE_ECG,
    ECG_FS,
)

# ── Fast grid: EEG + pupil + fixations ───────────────────────────────────
# One n-back item every 2 s (verified from markers), see module docstring.
WINDOW_SIZE_S = 4.0        # 2 stimuli
OVERLAP_FRAC  = 0.50       # stride = 2 s = 1 stimulus

# Discard the first BLOCK_TRIM_START_S of every block before windowing.
BLOCK_TRIM_START_S = 4.0   # 2 stimuli

# ── Slow features: one value per block ───────────────────────────────────
# Computed over [block_onset + BLOCK_TRIM_START_S, block_offset] -- the same
# span the fast windows cover, ~56 s -- and broadcast to every window of that
# block.  Broadcasting is valid for MODELLING (it is the cardiac / oculomotor
# context of the window) but not for significance testing, which is why
# Step 04 de-duplicates to one row per block before scoring these.
SLOW_MIN_DURATION_S = 20.0   # below this a block yields NaN slow features

# ── Eye-tracking feature parameters ─────────────────────────────────────
ET_FS = 50.0                 # must match Step 02 output
ENTROPY_GRID_BINS = 8        # 8x8 grid for gaze entropy, over the block

# Fixed gaze-entropy bin edges, in degrees of visual angle.  Previously the
# edges were derived from each session's own gaze range, which made a
# per-window feature depend on data from every other block in that session
# (AUDIT.md I3).  Fixed edges make the feature comparable across sessions.
GAZE_ENTROPY_RANGE_DEG = (-20.0, 20.0)

# ── ECG / HRV feature parameters ────────────────────────────────────────
# ECG_FS is re-exported from Step 02 config (256 Hz, Bitbrain Versatile Bio)
#
# Frequency-domain HRV is NOT computed.  At a 56 s record the LF band
# (0.04-0.15 Hz) spans 2.2 cycles and VLF less than one, so neither can be
# resolved; total power was algebraically identical to the RR variance
# (r = 0.999996); and HF, at 8.4 cycles of its lowest frequency, correlated
# rho = +0.96 with RMSSD, which IS validated at this length.  DFA_alpha1
# needs >= 500 beats and was 100% NaN.  See AUDIT.md H9.
ECG_BEAT_WIN_S = 0.45            # Morphology half-window around R-peak (s).
                                 # 0.30 truncated the T-wave search to
                                 # 199-297 ms; 0.45 covers the documented
                                 # 200-400 ms (AUDIT.md I7).
ECG_TWAVE_WIN_S = (0.20, 0.40)   # T-wave search window after R (s)
ECG_RR_MIN_MS = 300              # physiological RR range
ECG_RR_MAX_MS = 1500
