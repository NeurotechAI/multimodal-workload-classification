"""
lsl_clock.py -- One clock for every stream of a session (BIDS conversion).
===========================================================================
The raw CSVs keep only the RECEPTION time of each sample (system clock of the
recording PC when the reader pulled it).  Samples arrive in chunks and with
stream-specific delays (median 0.01-0.7 s, bursts of tens of seconds), and the
wireless EEG/ExG amplifiers drop samples.  The previous conversion placed every
stream with those reception times and assumed the EEG had no lost samples, so
the eye tracking and the ECG were misaligned with the events and the EEG by up
to 48 s (06_paper_analyses/README.md).

lsl_stream.log keeps, for every sample of every stream, its LSL timestamp
(assigned by the sending application) next to the reception time.  This
module puts every stream of a session on ONE clock:

  1. Clock.  The EEG, ExG and eye-tracking outlets run on the recording PC
     and stamp their samples with that PC's LSL clock, so their LSL
     timestamps are compared directly.  Checked against physiology on the
     previous conversion: the frontal EEG blink artefact against the
     eye-tracker blinks, and the cardiac field artefact in the EEG against
     the ECG R-peaks, show the lags predicted by a shared clock (to ~0.05 s),
     not those predicted by one offset per stream (off by up to 1 s: the
     eye-tracker samples reach the reader 0.1-1 s later than the EEG samples,
     a transport delay, not a clock difference).  The PsychoPy markers carry
     another clock.  Both clocks are mapped to the reception clock at minimum
     transport latency, off = min(reception - LSL), taken over all the
     recording-PC streams together and over the marker stream;
     true_time = LSL + off.
  2. The CSV rows of a stream are a contiguous run of its log entries (same
     samples, same order; the reception times printed in both files differ by
     at most 1 ULP), so each row gets the LSL timestamp of its log entry
     (match_lsl; a keyed fallback exists but no session needs it).
  3. Uniformly sampled streams (EEG, ExG, 256 Hz) are placed on a uniform
     grid in true time (uniform_grid): the deficit u_i = t_i - i/fs grows by
     1/fs per lost sample; smoothed with a running median (timestamp jitter
     is +-50 ms) and made non-decreasing by isotonic regression, it gives the
     number of samples missing before each sample, and sample i goes to grid
     index i + missing_i.  Grid positions with no sample are the acquisition
     gaps.  Residuals t_i - grid time are a few ms; they exceed 0.1 s only
     during the few seconds in which the amplifier delivers a backlog of
     buffered samples with compressed timestamps.

The eye tracker is not uniformly sampled and keeps its own LSL timestamps.

Validation: 06_paper_analyses/sync_check_bids.py (blink and cardiac-artefact
lags on the converted dataset).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter
from scipy.optimize import isotonic_regression

LOG_FILE = "lsl_stream.log"

# canonical name -> lower-case stream names used in the logs (2025: eeg/exg,
# 2026: EEG/EXG; names are compared lower-case)
STREAMS = {
    "eeg": "eeg",
    "exg": "exg",
    "pupil": "pupil",
    "gaze2d": "gaze2d",
    "gaze3d": "gaze3d",
    "gazeorigin": "gazeorigin",
    "gazedirection": "gazedirection",
    "markers": "psychopymarkers",
}
_LOG_TO_CANON = {v: k for k, v in STREAMS.items()}

# Streams stamped with the recording PC's LSL clock (see module docstring)
SHARED_CLOCK = ("eeg", "exg", "pupil", "gaze2d", "gaze3d", "gazeorigin", "gazedirection")

DEJITTER_WINDOW_S = 2.0      # running-median window of the timing deficit


# ──────────────────────────────────────────────────────────────────────────
# Log parsing (cached)
# ──────────────────────────────────────────────────────────────────────────

def parse_lsl_log(log_path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {canonical stream: (lsl_timestamps, reception_times)} in log order.

    Log line format (lsl_reader):
      '... - DEBUG - <Stream> acquired: (<data>, <lsl_ts>) -- <reception_ts>'
    """
    acc = {k: ([], []) for k in STREAMS}
    with open(log_path, errors="ignore") as fh:
        for line in fh:
            i = line.find(" acquired: ")
            if i < 0:
                continue
            canon = _LOG_TO_CANON.get(line[line.rfind(" - ", 0, i) + 3:i].lower())
            if canon is None:
                continue
            head, sep, rec = line.rpartition(") -- ")
            if not sep:
                continue
            try:
                lsl = float(head[head.rfind(", ") + 2:])
                r = float(rec)
            except ValueError:
                continue
            acc[canon][0].append(lsl)
            acc[canon][1].append(r)
    return {k: (np.asarray(v[0], float), np.asarray(v[1], float)) for k, v in acc.items()}


def load_lsl_log(participant_dir: Path, cache_dir: Path | None = None):
    """parse_lsl_log with an .npz cache keyed by the log's path, size and mtime."""
    log_path = Path(participant_dir) / LOG_FILE
    if not log_path.exists():
        raise FileNotFoundError(f"{log_path} not found")
    if cache_dir is None:
        return parse_lsl_log(log_path)
    st = log_path.stat()
    key = hashlib.sha1(f"{log_path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:16]
    cache = Path(cache_dir) / f"{Path(participant_dir).parent.name}_{Path(participant_dir).name}_{key}.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: (z[f"{k}_lsl"], z[f"{k}_rec"]) for k in STREAMS}
    out = parse_lsl_log(log_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.stem + ".tmp.npz")
    np.savez(tmp, **{f"{k}_lsl": v[0] for k, v in out.items()},
             **{f"{k}_rec": v[1] for k, v in out.items()})
    tmp.replace(cache)
    return out


# ──────────────────────────────────────────────────────────────────────────
# Matching CSV rows to log entries
# ──────────────────────────────────────────────────────────────────────────

def _occurrence(x: np.ndarray) -> np.ndarray:
    """0, 1, 2, ... within each group of equal values (x in file order)."""
    s = pd.Series(x)
    return s.groupby(s).cumcount().to_numpy()


def match_lsl(csv_rec: np.ndarray, log_lsl: np.ndarray, log_rec: np.ndarray):
    """LSL timestamp of each CSV row (rows in FILE order).

    The CSV writer and the log see the same samples in the same order, so the
    CSV rows are a contiguous run of the log entries (in every session checked
    the run starts at the first log entry and ends up to 32 entries before the
    last; the two files print the reception time with up to 1 ULP difference).
    That run is located and verified to 10 us.  If the verification fails the
    rows are matched on (reception time rounded to 10 us, occurrence among
    equal values) and unmatched rows are interpolated by row index.

    Returns (lsl_per_row, n_matched, method).
    """
    csv_rec = np.asarray(csv_rec, float)
    n = len(csv_rec)
    tol = 1e-5
    if n and len(log_rec) >= n:
        head = np.flatnonzero(np.abs(log_rec[:len(log_rec) - n + 1] - csv_rec[0]) <= tol)
        for s in head[:50]:
            if np.all(np.abs(log_rec[s:s + n] - csv_rec) <= tol):
                return log_lsl[s:s + n].copy(), n, "contiguous"
    key_c = np.round(csv_rec / tol).astype(np.int64)
    key_l = np.round(log_rec / tol).astype(np.int64)
    left = pd.DataFrame({"key": key_c, "occ": _occurrence(key_c)})
    right = pd.DataFrame({"key": key_l, "occ": _occurrence(key_l), "lsl": log_lsl})
    right = right.drop_duplicates(["key", "occ"])
    m = left.merge(right, on=["key", "occ"], how="left")["lsl"].to_numpy()
    ok = ~np.isnan(m)
    n_ok = int(ok.sum())
    if n_ok == 0:
        raise ValueError("no CSV row could be matched to the LSL log")
    if n_ok < n:
        idx = np.arange(n)
        m = np.interp(idx, idx[ok], m[ok])   # linear in row index, flat at the ends
    return m, n_ok, "keyed"


# ──────────────────────────────────────────────────────────────────────────
# Uniform grid for regularly sampled streams
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class Grid:
    fs: float
    t0: float                 # true time of grid index 0 (s, common clock)
    k: np.ndarray             # grid index of every recorded sample
    n_grid: int
    qc: dict = field(default_factory=dict)

    @property
    def missing_mask(self) -> np.ndarray:
        m = np.ones(self.n_grid, bool)
        m[self.k] = False
        return m

    def gaps(self) -> list[tuple[int, int]]:
        """(first missing grid index, number of missing samples) per gap."""
        d = np.diff(self.k)
        j = np.flatnonzero(d > 1)
        return [(int(self.k[i] + 1), int(d[i] - 1)) for i in j]


def uniform_grid(t: np.ndarray, fs: float, window_s: float = DEJITTER_WINDOW_S) -> Grid:
    """Place samples with true times *t* (file order) on a uniform grid.

    u_i = t_i - i/fs grows by 1/fs for every lost sample.  It is smoothed
    with a running median (timestamp jitter is +-50 ms on the Bitbrain
    streams), converted to a count of missing samples, and made
    non-decreasing by isotonic regression -- a sample count cannot go back.
    Isotonic regression, unlike a running maximum, does not let a burst of
    bad timestamps at the start of a recording (seen in sub-06 neutral, first
    5 s) push every later sample off the grid.  Time zero of the grid is the
    median of t_i - k_i/fs, so residuals are centred on the bulk of the data.
    """
    t = np.asarray(t, float)
    n = len(t)
    i = np.arange(n)
    u = t - i / fs                                    # timing deficit (s)
    w = max(3, int(round(window_s * fs)) | 1)
    u_s = median_filter(u, size=w, mode="nearest")    # jitter removed, steps kept
    miss = isotonic_regression((u_s - u_s[0]) * fs).x
    miss = np.maximum.accumulate(np.round(miss - miss.min()).astype(np.int64))
    k = i + miss
    t0 = float(np.median(t - k / fs))
    resid = t - (t0 + k / fs)
    g = Grid(fs=fs, t0=t0, k=k, n_grid=int(k[-1]) + 1)
    gaps = g.gaps()
    sizes = np.array([s for _, s in gaps]) if gaps else np.zeros(0, int)
    big = np.flatnonzero(np.abs(resid) > 0.1)
    g.resid = resid
    g.qc = {
        "n_samples": n,
        "n_grid": g.n_grid,
        "missing_s": round((g.n_grid - n) / fs, 3),
        "n_gaps": len(gaps),
        "n_gaps_ge_100ms": int((sizes >= 0.1 * fs).sum()),
        "max_gap_s": round(float(sizes.max() / fs), 3) if len(sizes) else 0.0,
        "resid_med_abs_ms": round(float(np.median(np.abs(resid))) * 1000, 2),
        "resid_p99_abs_ms": round(float(np.percentile(np.abs(resid), 99)) * 1000, 2),
        "resid_max_abs_ms": round(float(np.max(np.abs(resid))) * 1000, 2),
        "resid_gt100ms_n": int(len(big)),
        "resid_gt100ms_last_s": round(float(k[big[-1]] / fs), 2) if len(big) else 0.0,
    }
    return g


def fill_on_grid(values: np.ndarray, grid: Grid, how: str = "nan") -> np.ndarray:
    """Spread (n_samples, n_cols) values onto (n_grid, n_cols).

    how="nan": missing grid samples are NaN.  how="linear": linearly
    interpolated per column from the recorded neighbours.
    """
    values = np.asarray(values, float)
    one_d = values.ndim == 1
    v = values[:, None] if one_d else values
    out = np.full((grid.n_grid, v.shape[1]), np.nan)
    out[grid.k] = v
    if how == "linear" and grid.n_grid > len(grid.k):
        miss = grid.missing_mask
        idx = np.arange(grid.n_grid)
        for c in range(out.shape[1]):
            out[miss, c] = np.interp(idx[miss], grid.k, v[:, c])
    return out[:, 0] if one_d else out


# ──────────────────────────────────────────────────────────────────────────
# Session-level clock
# ──────────────────────────────────────────────────────────────────────────

class SessionClock:
    """Common clock of one recording session (one participant x condition)."""

    def __init__(self, participant_dir: Path, cache_dir: Path | None = None):
        self.dir = Path(participant_dir)
        self.log = load_lsl_log(self.dir, cache_dir)
        # min(reception - LSL) per stream; shared clock for the recording-PC streams
        self.min_lag = {k: float(np.min(rec - lsl)) for k, (lsl, rec) in self.log.items() if len(lsl)}
        shared = [self.min_lag[k] for k in SHARED_CLOCK if k in self.min_lag]
        if not shared:
            raise ValueError(f"{self.dir}: no EEG/ExG/eye-tracking samples in the LSL log")
        self.offset = {k: (min(shared) if k in SHARED_CLOCK else v) for k, v in self.min_lag.items()}
        self.qc = {f"{k}_min_latency_excess_s": round(self.min_lag[k] - self.offset[k], 3)
                   for k in self.min_lag if k in SHARED_CLOCK}

    def has(self, stream: str) -> bool:
        return stream in self.offset

    def true_times(self, stream: str, csv_rec: np.ndarray) -> np.ndarray:
        """Common-clock time of each CSV row of *stream* (rows in file order)."""
        lsl, rec = self.log[stream]
        lsl_rows, n_ok, how = match_lsl(csv_rec, lsl, rec)
        self.qc[f"{stream}_matched_frac"] = round(n_ok / max(len(csv_rec), 1), 5)
        self.qc[f"{stream}_match"] = how
        return lsl_rows + self.offset[stream]

    def grid(self, stream: str, csv_rec: np.ndarray, fs: float) -> Grid:
        g = uniform_grid(self.true_times(stream, csv_rec), fs)
        self.qc.update({f"{stream}_{k}": v for k, v in g.qc.items()})
        return g

    def eeg_t0(self, eeg_csv: Path, fs: float) -> float:
        """True time of the first EEG grid sample = time zero of the BIDS events."""
        rec = pd.read_csv(eeg_csv, usecols=["timestamp"])["timestamp"].to_numpy(float)
        return self.grid("eeg", rec, fs).t0

    def marker_times(self, csv_rec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(true time, from_log) for each marker row of psychopymarkers_data.csv.

        Markers missing from the log (sub-17..20 have no marker stream there)
        keep their reception time, i.e. their latency (median <0.1 s) is not
        removed.
        """
        csv_rec = np.asarray(csv_rec, float)
        if not self.has("markers"):
            return csv_rec.copy(), np.zeros(len(csv_rec), bool)
        lsl, rec = self.log["markers"]
        order = np.argsort(rec, kind="stable")
        rs, ls = rec[order], lsl[order]
        j = np.clip(np.searchsorted(rs, csv_rec), 1, len(rs) - 1)
        j = np.where(np.abs(rs[j - 1] - csv_rec) <= np.abs(rs[j] - csv_rec), j - 1, j)
        ok = np.abs(rs[j] - csv_rec) <= 1e-5          # same reception time (<= 1 ULP apart)
        t = np.where(ok, ls[j] + self.offset["markers"], csv_rec)
        return t, ok
