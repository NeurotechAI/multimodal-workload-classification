"""sync_audit.py — Audit of multimodal synchronisation using the LSL timestamps
stored in data/raw/<cond>/participant_XX/lsl_stream.log.

The CSV files keep only the *reception* time (system clock of the recording PC when
the reader pulled the sample).  The log also keeps the LSL acquisition timestamp of
every sample, so we can check (i) sample loss, (ii) reception-latency spread and
(iii) how far the current alignment (nearest reception time, uniform 256 Hz in BIDS)
is from an alignment based on LSL timestamps.

Clock offsets: EEG, ExG and eye tracker are stamped with the recording PC's LSL clock
and share one offset, min(reception - LSL) over the three; the PsychoPy markers carry
another clock and get their own.  (Until 2026-10-20 each stream had its own offset; the
eye-tracker samples arrive 0.1-1 s later than the EEG samples, so that understated the
eye-tracking error by that much -- e.g. sub-18 neutral, -0.95 s, reported as ~0.  The
shared clock is confirmed by the blink and cardiac-artefact lags, sync_check_bids.py.)

This script audits the PREVIOUS conversion (reception times, contiguous EEG).  The
BIDS conversion now uses the LSL clock (00_transform_BIDS/lsl_clock.py); the
alignment of a converted dataset is checked with sync_check_bids.py.
Output: results/sync/sync_<cond>_participant_XX.tsv (one row per N-back block) and
results/sync/summary_<cond>_participant_XX.tsv.
Usage: python sync_audit.py <Neutral|Ecologico> <NN>
"""
import sys, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parent.parent
cond, nn = sys.argv[1], sys.argv[2]
p = ROOT/'data'/'raw'/cond/f'participant_{nn}'
out = Path(__file__).resolve().parent/'results'/'sync'
pat = re.compile(r' - DEBUG - (eeg|exg|Pupil|PsychoPyMarkers) acquired: \((.*), ([0-9.eE+-]+)\) -- ([0-9.]+)\s*$', re.IGNORECASE)
CANON = {'eeg': 'eeg', 'exg': 'exg', 'pupil': 'Pupil', 'psychopymarkers': 'PsychoPyMarkers'}  # 2026 logs use EEG/EXG
S = {k: ([], []) for k in ['eeg', 'exg', 'Pupil', 'PsychoPyMarkers']}
names = []
with open(p/'lsl_stream.log', errors='ignore') as fh:
    for line in fh:
        if ' acquired: ' not in line: continue
        m = pat.search(line)
        if not m: continue
        s = CANON[m.group(1).lower()]
        S[s][0].append(float(m.group(3))); S[s][1].append(float(m.group(4)))
        if s == 'PsychoPyMarkers':
            names.append(re.findall(r"'([^']*)'", m.group(2))[0] if "'" in m.group(2) else m.group(2))
A = {k: (np.array(v[0]), np.array(v[1])) for k, v in S.items()}
off = {k: (A[k][1]-A[k][0]).min() for k in A if len(A[k][0])}
shared = min(off[k] for k in ('eeg', 'exg', 'Pupil') if k in off)   # one clock on the recording PC
for k in ('eeg', 'exg', 'Pupil'):
    if k in off:
        off[k] = shared
summ = {'cond': cond, 'sub': nn}
for k, nom in [('eeg', 256), ('exg', 256), ('Pupil', 50)]:
    lt, rt = A[k]
    if not len(lt): continue
    dl = np.diff(lt); thr = 1.5/nom
    lat = (rt-lt)-off[k]
    summ.update({f'{k}_n': len(lt), f'{k}_span_s': round(lt[-1]-lt[0], 2),
                 f'{k}_lost_s': round(max(0, (lt[-1]-lt[0]) - (len(lt)-1)/nom), 2),
                 f'{k}_ngaps': int((dl > thr).sum()), f'{k}_nonmono': int((dl < 0).sum()),
                 f'{k}_lat_med_s': round(np.median(lat), 3), f'{k}_lat_p99_s': round(np.percentile(lat, 99), 3),
                 f'{k}_lat_max_s': round(lat.max(), 3)})
mlt, mrt = A['PsychoPyMarkers']; names = np.array(names)
if len(mlt):
    mlat = (mrt-mlt)-off['PsychoPyMarkers']
    summ.update({'mk_n': len(mlt), 'mk_lat_max_s': round(mlat.max(), 3), 'mk_source': 'log'})
else:
    # Some logs (sub-17..20) do not contain the marker stream: fall back to the CSV
    # reception times and assume zero marker latency (elsewhere max 0.2 s).
    mk = pd.read_csv(p/'psychopymarkers_data.csv').dropna(subset=['marker'])
    mrt = mk['timestamp'].to_numpy(float); mlt = mrt.copy(); names = mk['marker'].astype(str).to_numpy()
    off['PsychoPyMarkers'] = 0.0
    summ.update({'mk_n': len(mlt), 'mk_lat_max_s': np.nan, 'mk_source': 'csv'})
# common clock = reception clock at minimum latency: t_true = lsl + off
el, er = A['eeg']; et_l, et_r = A['Pupil']; xl, xr = A['exg']
rows = []
for i in np.where(np.char.find(names.astype(str), '_BACK_START') >= 0)[0]:
    t_true = mlt[i] + off['PsychoPyMarkers']
    k = int(np.argmin(np.abs(er - mrt[i])))            # current EEG sample (nearest reception time)
    eeg_err = (el[k] + off['eeg']) - t_true
    onset = k/256.0                                     # BIDS onset (uniform 256 Hz)
    r = {'marker': names[i], 'eeg_err_s': round(eeg_err, 3)}
    if len(et_l):
        st = et_r[0] - er[0]                            # ET StartTime w.r.t. EEG
        j = min(np.searchsorted(et_r - et_r[0], onset - st), len(et_l)-1)
        r['et_err_s'] = round((et_l[j] + off['Pupil']) - t_true, 3)
    if len(xl):
        st = xr[0] - er[0]
        j = int(np.clip(round((onset - st)*256), 0, len(xl)-1))
        r['ecg_err_s'] = round((xl[j] + off['exg']) - t_true, 3)
    rows.append(r)
df = pd.DataFrame(rows)
for c in ['eeg_err_s', 'et_err_s', 'ecg_err_s']:
    if c in df: summ[c.replace('_s', '_maxabs_s')] = round(df[c].abs().max(), 3); summ[c.replace('_s','_med_s')] = round(df[c].median(), 3)
df.to_csv(out/f'sync_{cond}_participant_{nn}.tsv', sep='\t', index=False)
pd.DataFrame([summ]).to_csv(out/f'summary_{cond}_participant_{nn}.tsv', sep='\t', index=False)
print(pd.DataFrame([summ]).T.to_string())
