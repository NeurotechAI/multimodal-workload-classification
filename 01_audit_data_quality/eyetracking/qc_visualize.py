#!/usr/bin/env python3
"""
QC Report Visualizer
====================
Reads qc_report.csv from eyetracking_qc_v2.py and generates an interactive
HTML dashboard for quick visual inspection and publication figures.

Usage:
    python qc_visualize.py [--csv qc_report.csv] [--out qc_dashboard.html]
"""

from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def _safe(v) -> str:
    if isinstance(v, float):
        if np.isnan(v):
            return '<span class="na">—</span>'
        if abs(v) >= 100:
            return f"{v:.1f}"
        return f"{v:.3f}"
    if isinstance(v, bool):
        return "Yes" if v else "No"
    return html.escape(str(v))


def _pct_bar(val: float, warn: float = 20, fail: float = 35) -> str:
    if isinstance(val, str) or (isinstance(val, float) and np.isnan(val)):
        return '<span class="na">—</span>'
    color = "#16a34a" if val < warn else "#d97706" if val < fail else "#dc2626"
    w = min(val, 100)
    return (
        f'<div class="pct-bar-wrap">'
        f'<div class="pct-bar" style="width:{w}%;background:{color}"></div>'
        f'<span class="pct-label">{val:.1f}%</span>'
        f'</div>'
    )


def generate_html(df: pd.DataFrame) -> str:
    n_sessions = len(df)
    n_flagged = int(df["flag_any"].sum()) if "flag_any" in df.columns else 0
    n_pass = n_sessions - n_flagged

    flag_cols = [c for c in df.columns if c.startswith("flag_") and c != "flag_any"]
    sessions = sorted(df["session"].dropna().unique())

    # ── Chart data builders (per session) ──
    def build_fs(sub):
        data = []
        if "fs_median_hz" in sub.columns:
            for _, r in sub.iterrows():
                if not np.isnan(r.get("fs_median_hz", np.nan)):
                    data.append({"label": r["subject"].replace("sub-", ""),
                                 "mean": round(r.get("fs_mean_hz", 0), 2),
                                 "median": round(r.get("fs_median_hz", 0), 2)})
        return data

    def build_ior(sub):
        data = []
        if "pupil_interocular_r" in sub.columns:
            for _, r in sub.iterrows():
                v = r.get("pupil_interocular_r", np.nan)
                if not np.isnan(v):
                    data.append({"label": r["subject"].replace("sub-", ""), "r": round(v, 4)})
        return data

    def build_loss(sub):
        data = []
        for _, r in sub.iterrows():
            data.append({
                "label": r["subject"].replace("sub-", ""),
                "noise":      round(r.get("loss_gaze_3d_bino_pct_noise",      0) or 0, 2),
                "blink":      round(r.get("loss_gaze_3d_bino_pct_blink",      0) or 0, 2),
                "track_loss": round(r.get("loss_gaze_3d_bino_pct_track_loss", 0) or 0, 2),
            })
        return data

    def build_blocks(sub):
        data = []
        if "block_dur_mean_s" in sub.columns:
            for _, r in sub.iterrows():
                v = r.get("block_dur_mean_s", np.nan)
                if not np.isnan(v):
                    data.append({"label": r["subject"].replace("sub-", ""),
                                 "mean": round(v, 1),
                                 "min": round(r.get("block_dur_min_s", 0), 1),
                                 "max": round(r.get("block_dur_max_s", 0), 1)})
        return data

    fs_by_ses = {s: build_fs(df[df["session"] == s]) for s in sessions}
    ior_by_ses = {s: build_ior(df[df["session"] == s]) for s in sessions}
    loss_by_ses = {s: build_loss(df[df["session"] == s]) for s in sessions}
    block_by_ses = {s: build_blocks(df[df["session"] == s]) for s in sessions}

    # ── Flag heatmap table ──
    flag_table_rows = ""
    for _, r in df.iterrows():
        cells = (f'<td class="sticky-col col-0">{r["subject"]}</td>'
                 f'<td class="sticky-col col-1">{r["session"]}</td>')
        for fc in flag_cols:
            v = r.get(fc, False)
            if fc == "flag_low_interocular_r":
                tier = r.get("pupil_interocular_tier", None)
                if pd.notna(tier):
                    t = str(tier).upper()
                    cls = {"GOOD": "tier-good", "FAIR": "tier-fair", "POOR": "tier-poor"}.get(t, "na")
                    cells += f'<td class="{cls}">{t}</td>'
                else:
                    cells += '<td class="na">—</td>'
            else:
                is_fail = (isinstance(v, bool) and v) or (isinstance(v, (int, float)) and not np.isnan(v) and v)
                cells += f'<td class="{"flag-fail" if is_fail else "flag-pass"}">{"FAIL" if is_fail else "OK"}</td>'
        any_v = r.get("flag_any", False)
        cells += f'<td class="{"flag-fail" if any_v else "flag-pass"}"><strong>{"FAIL" if any_v else "PASS"}</strong></td>'
        flag_table_rows += f"<tr>{cells}</tr>\n"

    flag_headers = ""
    for c in flag_cols:
        label = "Inter-ocular r" if c == "flag_low_interocular_r" else c.replace("flag_", "").replace("_", " ").title()
        flag_headers += f"<th>{label}</th>"

    # ── Detail table ──
    detail_cols = [
        ("recording_duration_s", "Duration (s)"),
        ("calib_trim_onset_s", "Calib trim (s)"),
        ("n_samples_analysed", "Samples analysed"),
        ("fs_median_hz", "Fs median (Hz)"),
        ("jitter_median_ms", "Jitter med. (ms)"),
        ("jitter_p95_ms", "Jitter P95 (ms)"),
        ("pct_dropped_frames", "Dropped %"),
        ("pupil_left_pct_physio_reject", "Pupil L reject %"),
        ("pupil_right_pct_physio_reject", "Pupil R reject %"),
        ("pupil_interocular_r", "Inter-ocular r"),
        ("pupil_interocular_tier", "r Tier"),
        ("loss_gaze_pos_bino_pct_missing", "Gaze2D loss %"),
        ("loss_gaze_pos_bino_pct_blink", "Blink %"),
        ("loss_gaze_pos_bino_pct_track_loss", "Track loss %"),
        ("gaze_pos_bino_pct_total_invalid", "Total invalid %"),
        ("n_paired_blocks", "Paired blocks"),
        ("expected_blocks", "Expected"),
        ("block_dur_mean_s", "Block dur (s)"),
    ]
    detail_cols = [(c, label) for c, label in detail_cols if c in df.columns]
    detail_headers = "".join(f"<th>{label}</th>" for _, label in detail_cols)

    def _render_row(r, is_mean=False):
        m = " mean-row" if is_mean else ""
        prefix = "Mean" if is_mean else r.get("subject", "")
        session = "" if is_mean else r.get("session", "")
        cells = (f'<td class="sticky-col col-0{m}">{prefix}</td>'
                 f'<td class="sticky-col col-1{m}">{session}</td>')
        for col, _ in detail_cols:
            v = r.get(col, np.nan)
            td = f' class="mean-row"' if is_mean else ""
            if col == "pupil_interocular_tier":
                if is_mean:
                    cells += f"<td{td}>—</td>"
                else:
                    tier = str(v) if pd.notna(v) else "—"
                    cls = {"good": "tier-good", "fair": "tier-fair", "poor": "tier-poor"}.get(tier, "na")
                    cells += f'<td class="{cls}">{tier.upper()}</td>'
            elif "pct" in col or "loss" in col or "reject" in col or "invalid" in col:
                cells += f"<td{td}>{_pct_bar(v if not isinstance(v, str) else np.nan)}</td>"
            else:
                cells += f"<td{td}>{_safe(v)}</td>"
        return cells

    detail_rows = ""
    for _, r in df.iterrows():
        detail_rows += f"<tr>{_render_row(r)}</tr>\n"

    # Mean row
    mean_data = {"subject": "Mean", "session": ""}
    for col, _ in detail_cols:
        if col == "pupil_interocular_tier":
            mean_data[col] = "—"
        else:
            vals = pd.to_numeric(df[col], errors="coerce")
            mean_data[col] = round(float(vals.mean()), 3) if vals.notna().any() else np.nan
    detail_rows += f"<tr>{_render_row(mean_data, is_mean=True)}</tr>\n"

    # ── Tier + flag summary cards ──
    tier_summary = ""
    if "pupil_interocular_tier" in df.columns:
        for tier, color in [("good", "#16a34a"), ("fair", "#d97706"), ("poor", "#dc2626")]:
            n = int((df["pupil_interocular_tier"] == tier).sum())
            tier_summary += (
                f'<div class="stat-card" style="border-left:3px solid {color}">'
                f'<div class="stat-num" style="color:{color}">{n}</div>'
                f'<div class="stat-label">r {tier.upper()}</div></div>\n')

    flag_summary_items = ""
    for fc in flag_cols:
        if fc in df.columns:
            n = int(df[fc].sum())
            flag_summary_items += (
                f'<div class="stat-card {"card-warn" if n > 0 else "card-ok"}">'
                f'<div class="stat-num">{n}</div>'
                f'<div class="stat-label">{fc.replace("flag_", "").replace("_", " ").title()}</div></div>\n')

    # ── Chart HTML sections ──
    chart_sections = ""
    for i, ses in enumerate(sessions):
        ses_label = ses.replace("ses-", "").capitalize()
        letter = chr(ord("a") + i)
        chart_sections += f"""
<h2>4{letter} · Distributions — {ses_label}</h2>
<div class="charts-grid">
  <div class="chart-card"><h3>Sampling Frequency (Hz)</h3><canvas id="chart-fs-{ses}"></canvas></div>
  <div class="chart-card"><h3>Inter-ocular Pupil Correlation</h3><canvas id="chart-ior-{ses}"></canvas></div>
  <div class="chart-card"><h3>Gaze Data Loss Breakdown (%)</h3><canvas id="chart-loss-{ses}"></canvas></div>
  <div class="chart-card"><h3>Block Duration (s)</h3><canvas id="chart-blocks-{ses}"></canvas></div>
</div>"""

    # ── Chart JS ──
    chart_js = ""
    for ses in sessions:
        chart_js += f"""
(function() {{
  const axX = {{ title:{{display:true,text:'Subject ID',color:'#000000',font:{{size:12}}}}, ticks:{{color:'#000000',font:{{size:11}},maxRotation:70}}, grid:{{color:C.gridColor}} }};
  const axY = (label) => ({{ ticks:{{color:'#000000'}}, grid:{{color:C.gridColor}}, title:{{display:true,text:label,color:'#000000',font:{{size:12}}}} }});

  const fsD = {json.dumps(fs_by_ses.get(ses, []))};
  if (fsD.length) new Chart(document.getElementById('chart-fs-{ses}'), {{
    type:'bar', data:{{ labels:fsD.map(d=>d.label), datasets:[
      {{label:'Median Fs',data:fsD.map(d=>d.median),backgroundColor:C.accent+'99',borderColor:C.accent,borderWidth:1}},
      {{label:'Mean Fs',data:fsD.map(d=>d.mean),backgroundColor:C.blue+'44',borderColor:C.blue,borderWidth:1}}
    ]}}, options:{{...baseOpts,scales:{{x:axX,y:axY('Sampling frequency (Hz)')}}}} }});

  const iorD = {json.dumps(ior_by_ses.get(ses, []))};
  if (iorD.length) new Chart(document.getElementById('chart-ior-{ses}'), {{
    type:'bar', data:{{ labels:iorD.map(d=>d.label), datasets:[{{
      label:'Inter-ocular r', data:iorD.map(d=>d.r),
      backgroundColor:iorD.map(d=>iorC(d.r)+'99'), borderColor:iorD.map(d=>iorC(d.r)), borderWidth:1
    }}]}}, options:{{...baseOpts,
      scales:{{x:axX,y:{{...axY('Pearson r'),min:0,max:1}}}},
      plugins:{{...baseOpts.plugins,subtitle:{{display:true,
        text:'Green ≥ 0.80 (good)  ·  Amber ≥ 0.60 (fair)  ·  Red < 0.60 (poor)',
        color:'#000000',font:{{size:12}},padding:{{bottom:8}}}}}}
    }} }});

  const lossD = {json.dumps(loss_by_ses.get(ses, []))};
  if (lossD.length) new Chart(document.getElementById('chart-loss-{ses}'), {{
    type:'bar', data:{{ labels:lossD.map(d=>d.label), datasets:[
      {{label:'Noise (<100 ms)',data:lossD.map(d=>d.noise),backgroundColor:C.amber+'99'}},
      {{label:'Blinks (100–500 ms)',data:lossD.map(d=>d.blink),backgroundColor:C.blue+'99'}},
      {{label:'Track loss (>500 ms)',data:lossD.map(d=>d.track_loss),backgroundColor:C.red+'99'}}
    ]}}, options:{{...baseOpts,scales:{{
      x:{{...axX,stacked:true}},y:{{...axY('Data loss (%)'),stacked:true}}
    }}}} }});

  const blkD = {json.dumps(block_by_ses.get(ses, []))};
  if (blkD.length) new Chart(document.getElementById('chart-blocks-{ses}'), {{
    type:'bar', data:{{ labels:blkD.map(d=>d.label), datasets:[
      {{label:'Mean duration',data:blkD.map(d=>d.mean),backgroundColor:C.purple+'99',borderColor:C.purple,borderWidth:1}}
    ]}}, options:{{...baseOpts,
      scales:{{x:axX,y:axY('Block duration (s)')}},
      plugins:{{...baseOpts.plugins,tooltip:{{callbacks:{{
        afterBody:function(it){{ const i=it[0].dataIndex; return 'Min: '+blkD[i].min+'s  Max: '+blkD[i].max+'s'; }}
      }}}}}}
    }} }});
}})();
"""

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Eye-tracking QC Dashboard</title>
<style>
:root {{
  --bg: #ffffff;
  --surface: #f8f9fa;
  --surface2: #f0f1f3;
  --border: #d1d5db;
  --text: #1f2937;
  --text-dim: #6b7280;
  --accent: #4f46e5;
  --green: #16a34a;
  --amber: #d97706;
  --red: #dc2626;
  --blue: #2563eb;
  --purple: #7c3aed;
  --font: 'SF Mono','Cascadia Code','JetBrains Mono','Fira Code',monospace;
  --font-body: -apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
}}
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ background:var(--bg); color:var(--text); font-family:var(--font-body);
       line-height:1.6; padding:2rem; max-width:1400px; margin:0 auto; }}
h1 {{ font-size:1.5rem; font-weight:700; margin-bottom:0.25rem; }}
h2 {{ font-size:1.1rem; font-weight:600; margin:2.5rem 0 1rem;
     padding-bottom:0.5rem; border-bottom:1px solid var(--border); color:var(--accent); }}
.subtitle {{ color:var(--text-dim); font-size:0.85rem; margin-bottom:2rem; }}
.summary-grid {{ display:flex; gap:1rem; flex-wrap:wrap; margin-bottom:1.5rem; }}
.stat-card {{ background:var(--surface); border:1px solid var(--border); border-radius:8px;
             padding:1rem 1.5rem; min-width:130px; text-align:center; }}
.stat-card.card-hero {{ border-color:var(--accent);
    background:linear-gradient(135deg,rgba(79,70,229,0.08),var(--surface)); }}
.stat-card.card-ok {{ border-left:3px solid var(--green); }}
.stat-card.card-warn {{ border-left:3px solid var(--red); }}
.stat-num {{ font-family:var(--font); font-size:2rem; font-weight:700; }}
.stat-label {{ font-size:0.7rem; color:var(--text-dim); text-transform:uppercase; letter-spacing:0.05em; }}
.table-wrap {{ overflow-x:auto; border:1px solid var(--border); border-radius:8px; background:var(--bg); }}
table {{ width:100%; border-collapse:collapse; font-size:0.8rem; white-space:nowrap; }}
th {{ background:var(--surface2); font-family:var(--font); font-size:0.7rem; font-weight:600;
     text-transform:uppercase; letter-spacing:0.04em; color:var(--text-dim);
     padding:0.6rem 0.8rem; text-align:left; position:sticky; top:0; z-index:2; }}
td {{ padding:0.5rem 0.8rem; border-top:1px solid var(--border); }}
tr:hover {{ background:rgba(79,70,229,0.04); }}
.sticky-col {{ position:sticky; background:var(--bg); z-index:1;
              font-family:var(--font); font-weight:600; color:var(--text); }}
.sticky-col.col-0 {{ left:0; min-width:70px; }}
.sticky-col.col-1 {{ left:70px; min-width:110px; border-right:2px solid var(--border); }}
th.sticky-col {{ background:var(--surface2); z-index:3; }}
.flag-pass {{ color:var(--green); }} .flag-fail {{ color:var(--red); font-weight:600; }}
.na {{ color:var(--text-dim); }}
.tier-good {{ color:var(--green); font-weight:600; }}
.tier-fair {{ color:var(--amber); font-weight:600; }}
.tier-poor {{ color:var(--red); font-weight:600; }}
.mean-row {{ background:var(--surface2) !important; font-weight:700; border-top:2px solid var(--accent) !important; }}
tr:has(.mean-row):hover {{ background:var(--surface2) !important; }}
.pct-bar-wrap {{ display:flex; align-items:center; gap:0.5rem; min-width:120px; }}
.pct-bar {{ height:6px; border-radius:3px; }}
.pct-label {{ font-family:var(--font); font-size:0.75rem; min-width:42px; }}
.charts-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:1.5rem; margin:1rem 0; }}
.chart-card {{ background:var(--surface); border:1px solid var(--border); border-radius:8px; padding:1.25rem; }}
.chart-card h3 {{ font-size:0.85rem; font-weight:600; margin-bottom:0.75rem; color:var(--text-dim); }}
canvas {{ width:100% !important; height:280px !important; }}
.notes {{ background:var(--surface); border:1px solid var(--border); border-radius:8px;
         padding:1.25rem; font-size:0.8rem; color:var(--text-dim); margin-top:1.5rem; line-height:1.8; }}
.notes strong {{ color:var(--text); }}
@media print {{ body {{ padding:0.5rem; }}
  .table-wrap {{ max-height:none !important; overflow:visible !important; }}
  .chart-card {{ break-inside:avoid; }} }}
</style>
</head>
<body>

<h1>Eye-tracking QC Dashboard</h1>
<p class="subtitle">Tobii Pro Glasses 3 · 50 Hz · BIDS v1.11 — Technical Validation</p>

<h2>1 · Executive Summary</h2>
<div class="summary-grid">
  <div class="stat-card card-hero"><div class="stat-num">{n_sessions}</div><div class="stat-label">Sessions</div></div>
  <div class="stat-card card-ok"><div class="stat-num" style="color:var(--green)">{n_pass}</div><div class="stat-label">Pass</div></div>
  <div class="stat-card {"card-warn" if n_flagged > 0 else "card-ok"}"><div class="stat-num" style="color:var(--red)">{n_flagged}</div><div class="stat-label">Flagged</div></div>
  {flag_summary_items}
  {tier_summary}
</div>

<h2>2 · Flag Heatmap</h2>
<div class="table-wrap">
<table><thead><tr>
  <th class="sticky-col col-0">Subject</th><th class="sticky-col col-1">Session</th>
  {flag_headers}<th>Overall</th>
</tr></thead><tbody>{flag_table_rows}</tbody></table>
</div>

<h2>3 · Key Metrics</h2>
<div class="table-wrap" style="max-height:700px; overflow-y:auto;">
<table><thead><tr>
  <th class="sticky-col col-0">Subject</th><th class="sticky-col col-1">Session</th>
  {detail_headers}
</tr></thead><tbody>{detail_rows}</tbody></table>
</div>

{chart_sections}

<h2>5 · Methodology</h2>
<div class="notes">
  <strong>Temporal integrity:</strong> Inter-sample intervals computed from raw LSL timestamps.
  Dropped frames defined as dt &gt; 50 ms. Flag if median fs &lt; 45 Hz.<br>
  <strong>Pupil sanity:</strong> Two-layer hybrid filter — Layer 1: hard physiological limits
  [1.5, 9.0] mm; Layer 2: P1–P99 percentile trim on surviving samples.
  Inter-ocular Pearson r reported in three tiers: GOOD (&ge; 0.80, lab-grade),
  FAIR (0.60&ndash;0.80, acceptable for mobile), POOR (&lt; 0.60, flagged).
  The canonical 0.80 threshold (Kret &amp; Sjak-Shie, 2019) was established for stationary
  pupilometry; lower values are expected with wearable trackers in ecological conditions.<br>
  <strong>Data loss:</strong> Gaps classified by duration — noise (&lt;100 ms),
  blink (100–500 ms), track loss (&gt;500 ms). Flag if (noise + track_loss) &gt; 35%.<br>
  <strong>Markers:</strong> BACK_START / BACK_END greedy pairing. Expected: neutral = 9,
  ecological = 15 blocks. Block durations reported to detect timing anomalies.<br>
  <strong>Sample consistency:</strong> eye1, eye2, eye3 from the same device should have
  identical sample counts; mismatches indicate BIDS conversion errors.
</div>

<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.4/dist/chart.umd.min.js"></script>
<script>
const C = {{
  accent:'#4f46e5', green:'#16a34a', amber:'#d97706', red:'#dc2626',
  blue:'#2563eb', purple:'#7c3aed',
  gridColor:'rgba(209,213,219,0.5)', textColor:'#1f2937', textDim:'#6b7280',
}};
Chart.defaults.color = C.textColor;
Chart.defaults.font.family = "-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif";
const baseOpts = {{
  responsive:true, maintainAspectRatio:false,
  plugins:{{ legend:{{ labels:{{ color:'#000000', font:{{size:13}} }} }} }},
  scales:{{
    x:{{ ticks:{{color:'#000000',font:{{size:11}},maxRotation:70}}, grid:{{color:C.gridColor}} }},
    y:{{ ticks:{{color:'#000000'}}, grid:{{color:C.gridColor}} }},
  }},
}};
function iorC(r) {{ return r>=0.8?C.green:r>=0.6?C.amber:C.red; }}

{chart_js}
</script>
</body>
</html>"""

    return html_doc


def main():
    parser = argparse.ArgumentParser(description="Generate QC HTML dashboard")
    parser.add_argument("--csv", type=Path,
        default=Path("01_audit_data_quality/eyetracking/qc_report.csv"))
    parser.add_argument("--out", type=Path,
        default=Path("01_audit_data_quality/eyetracking/qc_dashboard.html"))
    args = parser.parse_args()

    if not args.csv.exists():
        print(f"ERROR: {args.csv} not found", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(args.csv)
    html_content = generate_html(df)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html_content, encoding="utf-8")
    print(f"Dashboard written to {args.out}  ({len(df)} sessions)")


if __name__ == "__main__":
    main()