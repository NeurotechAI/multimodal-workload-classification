"""
generate_validation_chart.py
============================
Simple two-panel validation chart (pupil + gaze) with scrollbar.
Called by process_eyetracking.py after each session.
"""

import json, logging
from pathlib import Path
import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


def generate_chart(
    *,
    timestamps: np.ndarray,
    raw_pupil: np.ndarray,
    clean_pupil: np.ndarray,
    raw_gaze_x_deg: np.ndarray,
    clean_gaze_x_deg: np.ndarray,
    velocity: np.ndarray,
    blink_events: pd.DataFrame,
    fixation_events: pd.DataFrame,
    saccade_events: pd.DataFrame,
    block_events: list[tuple[float, float, int]],
    output_path: Path,
    title: str = "",
) -> Path:
    data = _pack(timestamps, raw_pupil, clean_pupil,
                 raw_gaze_x_deg, clean_gaze_x_deg,
                 blink_events, fixation_events, saccade_events,
                 block_events)
    html = HTML_BEFORE + data + HTML_AFTER.replace("{{TITLE}}", title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    log.info(f"  Chart → {output_path}")
    return output_path


def _c(arr, dec=3):
    out = []
    for x in arr:
        if np.isnan(x): out.append(None)
        else: out.append(round(float(x), dec))
    return out


def _pack(ts, raw_p, cln_p, raw_g, cln_g, blinks, fixs, saccs, blocks):
    t0 = float(ts[0])
    dt = float(ts[1] - ts[0]) if len(ts) > 1 else 0.02
    return json.dumps({
        "t0": round(t0, 4), "dt": round(dt, 6), "n": len(ts),
        "rawP": _c(raw_p), "clnP": _c(cln_p),
        "rawG": _c(raw_g, 2), "clnG": _c(cln_g, 2),
        "blinks": [[round(r.onset, 3), round(r.offset, 3)] for r in blinks.itertuples()],
        "fixs":   [[round(r.onset, 3), round(r.offset, 3)] for r in fixs.itertuples()],
        "saccs":  [[round(r.onset, 3), round(r.offset, 3)] for r in saccs.itertuples()],
        "blocks": [[round(b0, 3), round(b1, 3), lvl] for b0, b1, lvl in blocks],
    }, separators=(",", ":"))


# ── HTML ──

HTML_BEFORE = r"""<!DOCTYPE html><html><head><meta charset="UTF-8">
<style>
*{margin:0;padding:0;box-sizing:border-box}
body{background:#fff;font-family:-apple-system,system-ui,sans-serif;color:#222;overflow-x:hidden}
h2{font-size:13px;font-weight:600;padding:8px 0 4px 60px;color:#555}
.wrap{padding:12px 16px 0}
canvas{display:block;background:#fff;border:1px solid #ddd;border-radius:4px;margin-bottom:2px}
.scroll-row{padding:4px 16px 12px;display:flex;align-items:center;gap:10px}
input[type=range]{flex:1;cursor:pointer}
.lbl{font-size:12px;color:#888;font-family:monospace;min-width:100px}
.zoom-row{padding:0 16px 10px;display:flex;gap:6px}
.zbtn{background:#f5f5f5;border:1px solid #ddd;padding:4px 12px;border-radius:4px;font-size:12px;cursor:pointer}
.zbtn:hover{background:#eee}
.legend{padding:0 16px 12px;display:flex;gap:16px;flex-wrap:wrap;font-size:11px;color:#555}
.legend-item{display:flex;align-items:center;gap:4px}
.legend-swatch{width:14px;height:14px;border-radius:3px;border:1px solid rgba(0,0,0,0.15)}
.title{padding:10px 16px;font-size:14px;font-weight:600;border-bottom:1px solid #eee}
</style>
</head><body>
<script>const D="""

HTML_AFTER = r""";

// ── Data ──
const t0=D.t0, dt=D.dt, N=D.n;
const T=new Float64Array(N); for(let i=0;i<N;i++) T[i]=t0+i*dt;
const tMin=T[0], tMax=T[N-1], tDur=tMax-tMin;

function toF(a){const r=new Float64Array(a.length);for(let i=0;i<a.length;i++)r[i]=a[i]===null?NaN:a[i];return r}
const rawP=toF(D.rawP), clnP=toF(D.clnP), rawG=toF(D.rawG), clnG=toF(D.clnG);

// ── State ──
let winSec = 20;
let viewStart = tMin;
function viewEnd(){ return Math.min(viewStart + winSec, tMax); }

// ── DOM ──
document.body.innerHTML += `
<div class="title">{{TITLE}}</div>
<div class="wrap">
  <h2>Pupil (mm)</h2>
  <canvas id="cP" width="1200" height="280"></canvas>
  <h2>Gaze X (°)</h2>
  <canvas id="cG" width="1200" height="280"></canvas>
</div>
<div class="scroll-row">
  <span class="lbl" id="lblT"></span>
  <input type="range" id="slider" min="0" max="1000" value="0">
</div>
<div class="zoom-row">
  <button class="zbtn" onclick="setWin(5)">5s</button>
  <button class="zbtn" onclick="setWin(10)">10s</button>
  <button class="zbtn" onclick="setWin(20)">20s</button>
  <button class="zbtn" onclick="setWin(60)">60s</button>
  <button class="zbtn" onclick="setWin(tDur)">Full</button>
</div>
<div class="legend">
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(76,175,80,0.35)"></div>0-back</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(255,193,7,0.35)"></div>1-back</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(244,67,54,0.35)"></div>2-back</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(220,60,60,0.5)"></div>Raw</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(30,100,220,0.95)"></div>Clean</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(255,100,100,0.22)"></div>Blink</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(100,180,255,0.16);border-color:rgba(100,180,255,0.5)"></div>Fixation</div>
  <div class="legend-item"><div class="legend-swatch" style="background:rgba(255,160,50,0.18);border-color:rgba(255,160,50,0.5)"></div>Saccade</div>
</div>`;

const cP=document.getElementById('cP'), cG=document.getElementById('cG');
const slider=document.getElementById('slider'), lblT=document.getElementById('lblT');

function setWin(s){ winSec=Math.min(s,tDur); sliderToView(); draw(); }

// Make canvases fill width
function sizeCanvases(){
  const w=document.querySelector('.wrap').clientWidth;
  [cP,cG].forEach(c=>{ c.width=w*devicePixelRatio; c.style.width=w+'px';
    c.height=280*devicePixelRatio; c.style.height='280px'; });
}

// ── Slider ↔ View ──
slider.addEventListener('input', ()=>{ sliderToView(); draw(); });
function sliderToView(){
  const frac = slider.value / 1000;
  const maxStart = tMax - winSec;
  viewStart = tMin + frac * Math.max(0, maxStart - tMin);
  lblT.textContent = fmtT(viewStart) + ' – ' + fmtT(viewEnd());
}
function fmtT(t){ const m=Math.floor(t/60), s=(t%60).toFixed(1); return m+':'+s.padStart(4,'0'); }

// ── Drawing helpers ──
function idx(t){ return Math.round((t - t0)/dt); }
function tToX(t,w){ return ((t - viewStart)/(viewEnd()-viewStart))*w; }

function getRange(data, i0, i1, fallA, fallB){
  let mn=Infinity, mx=-Infinity;
  for(let i=i0;i<=i1;i++){const v=data[i]; if(v===v){if(v<mn)mn=v;if(v>mx)mx=v;}}
  if(!isFinite(mn)) return [fallA, fallB];
  const pad = (mx-mn)*0.12 || 0.5;
  return [mn-pad, mx+pad];
}

function drawLine(ctx, w, h, data, y0, y1, color, lineW, i0, i1, padT, padB){
  const hD = h - padT - padB;
  ctx.strokeStyle = color;
  ctx.lineWidth = lineW;
  ctx.lineJoin = 'round';
  ctx.beginPath();
  let on = false;
  for(let i=i0; i<=i1; i++){
    const v = data[i];
    if(v !== v){ on=false; continue; }
    const x = tToX(T[i], w);
    const y = padT + (1 - (v-y0)/(y1-y0)) * hD;
    if(!on){ ctx.moveTo(x,y); on=true; } else ctx.lineTo(x,y);
  }
  ctx.stroke();
}

function drawEvents(ctx, w, h, events, color, label, padT, padB){
  const hD = h - padT - padB;
  const vS = viewStart, vE = viewEnd();
  ctx.font = 'bold 10px -apple-system, system-ui, sans-serif';
  for(const ev of events){
    if(ev[1] < vS || ev[0] > vE) continue;
    const x1 = Math.max(0, tToX(ev[0], w));
    const x2 = Math.min(w, tToX(ev[1], w));
    const ew = Math.max(2, x2 - x1);
    // shading
    ctx.fillStyle = color;
    ctx.fillRect(x1, padT, ew, hD);
    // label centered in band if wide enough
    if(ew > 28){
      ctx.fillStyle = '#555';
      ctx.textAlign = 'center';
      ctx.fillText(label, x1 + ew/2, padT + 12);
      ctx.textAlign = 'left';
    }
  }
}

const BLOCK_COLORS = {
  0: {bg:'rgba(76,175,80,0.10)', border:'rgba(76,175,80,0.6)',  label:'#2e7d32'},
  1: {bg:'rgba(255,193,7,0.10)', border:'rgba(255,193,7,0.6)',  label:'#f57f17'},
  2: {bg:'rgba(244,67,54,0.10)', border:'rgba(244,67,54,0.6)',  label:'#c62828'},
};
function getBC(lvl){ return BLOCK_COLORS[lvl] || {bg:'rgba(150,150,150,0.08)', border:'rgba(150,150,150,0.5)', label:'#666'}; }

function drawBlocks(ctx, w, h, padT, padB){
  const hD = h - padT - padB;
  const vS = viewStart, vE = viewEnd();
  ctx.save();
  for(const b of D.blocks){
    const bs=b[0], be=b[1], lvl=b[2];
    if(be < vS || bs > vE) continue;
    const x1 = Math.max(0, tToX(bs, w));
    const x2 = Math.min(w, tToX(be, w));
    const c = getBC(lvl);
    // background shading
    ctx.fillStyle = c.bg;
    ctx.fillRect(x1, padT, x2-x1, hD);
    // start line
    if(bs >= vS && bs <= vE){
      ctx.strokeStyle = c.border;
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4,3]);
      ctx.beginPath(); ctx.moveTo(x1, padT); ctx.lineTo(x1, padT+hD); ctx.stroke();
      ctx.setLineDash([]);
      // label
      ctx.font = 'bold 11px -apple-system, system-ui, sans-serif';
      ctx.fillStyle = c.label;
      ctx.textAlign = 'left';
      ctx.fillText(lvl+'-back', x1+4, padT+hD-4);
    }
    // end line
    if(be >= vS && be <= vE){
      ctx.strokeStyle = c.border;
      ctx.lineWidth = 1;
      ctx.setLineDash([2,3]);
      ctx.beginPath(); ctx.moveTo(x2, padT); ctx.lineTo(x2, padT+hD); ctx.stroke();
      ctx.setLineDash([]);
    }
  }
  ctx.restore();
}

function drawYAxis(ctx, w, h, y0, y1, padT, padB){
  const hD = h - padT - padB;
  ctx.fillStyle = '#999';
  ctx.font = '11px monospace';
  ctx.strokeStyle = '#f0f0f0';
  ctx.lineWidth = 0.8;
  for(let i=0; i<=4; i++){
    const v = y0 + (y1-y0)*i/4;
    const y = padT + (1 - i/4)*hD;
    ctx.fillText(v.toFixed(1), 4, y+4);
    if(i>0 && i<4){ ctx.beginPath(); ctx.moveTo(50,y); ctx.lineTo(w,y); ctx.stroke(); }
  }
}

// ── Main draw ──
function draw(){
  sizeCanvases();
  const dpr = devicePixelRatio || 1;
  drawPanel(cP, dpr, rawP, clnP, 'Pupil', 1, 6, -1, 1);
  drawPanel(cG, dpr, rawG, clnG, 'Gaze X', -50, 50, -50, 50);
}

function drawPanel(canvas, dpr, rawData, clnData, name, fallRawA, fallRawB, fallClnA, fallClnB){
  const ctx = canvas.getContext('2d');
  const w = canvas.width / dpr, h = canvas.height / dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const padT = 20, padB = 12;
  const vS = viewStart, vE = viewEnd();
  const i0 = Math.max(0, idx(vS) - 1);
  const i1 = Math.min(N-1, idx(vE) + 1);

  // Y range from both signals combined
  let mn=Infinity, mx=-Infinity;
  for(const d of [rawData, clnData]){
    for(let i=i0;i<=i1;i++){const v=d[i]; if(v===v){if(v<mn)mn=v; if(v>mx)mx=v;}}
  }
  let y0, y1;
  if(!isFinite(mn)){ y0=fallRawA; y1=fallRawB; }
  else { const p=(mx-mn)*0.12||0.5; y0=mn-p; y1=mx+p; }

  // Block markers (behind everything)
  drawBlocks(ctx, w, h, padT, padB);

  // Events behind everything
  drawEvents(ctx, w, h, D.saccs, 'rgba(255, 160, 50, 0.18)', 'saccade', padT, padB);
  drawEvents(ctx, w, h, D.fixs,  'rgba(100, 180, 255, 0.16)', 'fixation', padT, padB);
  drawEvents(ctx, w, h, D.blinks,'rgba(255, 100, 100, 0.22)', 'blink', padT, padB);

  // Y axis
  drawYAxis(ctx, w, h, y0, y1, padT, padB);

  // Raw (red, behind)
  drawLine(ctx, w, h, rawData, y0, y1, 'rgba(220, 60, 60, 0.5)', 1.5, i0, i1, padT, padB);
  // Clean (blue, on top)
  drawLine(ctx, w, h, clnData, y0, y1, 'rgba(30, 100, 220, 0.95)', 2.2, i0, i1, padT, padB);
}

// ── Scroll wheel on canvases to move ──
[cP, cG].forEach(c => {
  c.addEventListener('wheel', e => {
    e.preventDefault();
    const step = winSec * 0.15;
    viewStart += e.deltaY > 0 ? step : -step;
    viewStart = Math.max(tMin, Math.min(tMax - winSec, viewStart));
    slider.value = Math.round(((viewStart - tMin) / Math.max(0.001, tMax - winSec - tMin)) * 1000);
    lblT.textContent = fmtT(viewStart) + ' – ' + fmtT(viewEnd());
    draw();
  }, {passive: false});
});

sliderToView();
draw();
window.addEventListener('resize', draw);
</script></body></html>"""