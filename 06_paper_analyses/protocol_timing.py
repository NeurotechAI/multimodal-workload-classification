"""Protocol timing from raw PsychoPy/LSL markers (data/raw/<Session>/participant_XX/psychopymarkers_data.csv).

Outputs (results/protocol/):
  timing_per_participant.tsv  one row per participant x session
  timing_summary.tsv          mean/SD/min/max over analysed participants
  block_orders.tsv            N-back level sequence per participant x session
Used for the Experimental design subsection (session durations, inter-block
intervals, OpenMATB episode length, inter-session gap, acquisition dates).
"""
import glob, os, re
from datetime import datetime
import numpy as np, pandas as pd

ROOT = os.path.join(os.path.dirname(__file__), '..', 'data', 'raw')
OUT = os.path.join(os.path.dirname(__file__), 'results', 'protocol')
EXCLUDED = {'02', '16', '21'}

def first(m, ts, x):
    i = [k for k, v in enumerate(m) if v == x]
    return ts[i[0]] if i else np.nan

def last(m, ts, x):
    i = [k for k, v in enumerate(m) if v == x]
    return ts[i[-1]] if i else np.nan

rows, orders = [], []
for sess in ['Neutral', 'Ecologico']:
    for f in sorted(glob.glob(f'{ROOT}/{sess}/participant_*/psychopymarkers_data.csv')):
        p = re.search(r'participant_(\d+)', f).group(1)
        d = pd.read_csv(f)
        m, ts = d.marker.astype(str).tolist(), d.timestamp.tolist()
        blk, bed_lat, rest, post_bed, om, om_gap, seq = [], [], [], [], [], [], []
        for k, v in enumerate(m):
            g = re.match(r'^(\d)_BACK_START$', v)
            if g:
                seq.append(g.group(1))
                e = [j for j in range(k + 1, len(m)) if m[j] == f'{g.group(1)}_BACK_END']
                if e: blk.append(ts[e[0]] - ts[k])
            g = re.match(r'^REST_(\d)_START$', v)
            if g:
                e = [j for j in range(k + 1, len(m)) if m[j] == f'REST_{g.group(1)}_END']
                b = [j for j in range(k + 1, len(m)) if re.match(r'^\d_BEDFORD_\d+$', m[j])]
                if e: rest.append(ts[e[0]] - ts[k])
                if b and (not e or b[0] < e[0]):
                    bed_lat.append(ts[b[0]] - ts[k])
                    if e: post_bed.append(ts[e[0]] - ts[b[0]])
            if v == 'OPENMATB_START':
                e = [j for j in range(k + 1, len(m)) if m[j] == 'OPENMATB_END']
                if e:
                    om.append(ts[e[0]] - ts[k])
                    if e[0] + 1 < len(m): om_gap.append(ts[e[0] + 1] - ts[e[0]])
        cal0 = first(m, ts, 'eeg_calibration_started')
        cal1 = first(m, ts, 'eeg_calibration_end')
        rows.append(dict(
            session=sess, participant=p, excluded=p in EXCLUDED,
            date=datetime.fromtimestamp(cal1).strftime('%Y-%m-%d'),
            calib_s=cal1 - cal0,
            task_dur_s=last(m, ts, 'EXPERIMENT_END') - first(m, ts, 'EXPERIMENT_START'),
            total_dur_s=last(m, ts, 'EXPERIMENT_END') - (cal0 if not np.isnan(cal0) else cal1 - 120.5),
            n_blocks=len(seq), block_s=np.mean(blk),
            bedford_latency_median_s=np.median(bed_lat), bedford_latency_max_s=np.max(bed_lat),
            rest_after_bedford_median_s=np.median(post_bed) if post_bed else np.nan,
            rest_total_mean_s=np.mean(rest) if rest else np.nan,
            n_openmatb=len(om), openmatb_s=np.mean(om) if om else np.nan,
            openmatb_to_nback_s=np.mean(om_gap) if om_gap else np.nan,
            calib_start=cal0 if not np.isnan(cal0) else cal1 - 120.5,
            end=last(m, ts, 'EXPERIMENT_END')))
        orders.append(dict(session=sess, participant=p, order=''.join(seq)))

R = pd.DataFrame(rows)
n = R[R.session == 'Neutral'].set_index('participant')
e = R[R.session == 'Ecologico'].set_index('participant')
R['inter_session_gap_min'] = R.participant.map(((e.calib_start - n.end) / 60).to_dict())
R.loc[R.session == 'Neutral', 'inter_session_gap_min'] = np.nan
os.makedirs(OUT, exist_ok=True)
R.drop(columns=['calib_start', 'end']).to_csv(f'{OUT}/timing_per_participant.tsv', sep='\t', index=False, float_format='%.2f')
pd.DataFrame(orders).to_csv(f'{OUT}/block_orders.tsv', sep='\t', index=False)
A = R[~R.excluded]
cols = ['calib_s', 'task_dur_s', 'total_dur_s', 'block_s', 'bedford_latency_median_s', 'bedford_latency_max_s',
        'rest_after_bedford_median_s', 'rest_total_mean_s', 'openmatb_s', 'openmatb_to_nback_s', 'inter_session_gap_min']
S = A.groupby('session')[cols].agg(['mean', 'std', 'median', 'min', 'max']).T
S.to_csv(f'{OUT}/timing_summary.tsv', sep='\t', float_format='%.2f')
print(S.round(2).to_string())
print('\nAcquisition dates (analysed):', A.date.min(), '->', A.date.max())
print(A[A.session == 'Neutral'].groupby(A.date.str[:4]).participant.apply(list).to_string())
