"""MachineSoundGuard demo: upload a machine recording -> anomaly score, alarm, and its false-alarm guarantee.

Runs locally only (127.0.0.1). Uses the detectors saved by scripts/build_detectors.py.
Shows the whole monitoring loop:
  1. judge a clip (score, conformal p-value, alarm at the chosen false-alarm rate, guarantee type)
  2. drift check on clips known to be healthy (one-sided Mann-Whitney vs calibration scores)
  3. recalibrate a site's threshold on those healthy clips when drift is flagged

Usage:
    python scripts/demo_app.py            # then open http://127.0.0.1:5057
"""

from __future__ import annotations

import io
import math
import random
import sys
from pathlib import Path

import numpy as np
from flask import Flask, jsonify, request
from scipy.io import wavfile
from scipy.stats import mannwhitneyu

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from msguard.conformal import conformal_threshold, min_calibration_size  # noqa: E402
from msguard.dcase import list_clips  # noqa: E402
from msguard.detector import MachineDetector  # noqa: E402
from msguard.features import SR, load_wav, melx_embedding  # noqa: E402

DET = {p.stem: MachineDetector.load(p) for p in sorted((ROOT / "results" / "detectors").glob("*.npz"))}
TEST = {m: [c for c in list_clips(ROOT / "data" / "raw", m) if c.split == "test"] for m in DET}
HEALTHY: dict[tuple[str, str], list[float]] = {}        # scores of clips known to be healthy, per site
RECAL: dict[tuple[str, str], np.ndarray] = {}            # recalibration scores per site (after drift)
USED: dict[tuple[str, str], set] = {}                    # example clips already shown per site

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


def wav_from_upload(data: bytes) -> np.ndarray:
    sr, x = wavfile.read(io.BytesIO(data))
    if sr != SR:
        raise ValueError(f"need a {SR} Hz WAV file (got {sr} Hz)")
    if x.ndim > 1:
        x = x[:, 0]
    if np.issubdtype(x.dtype, np.integer):
        x = x.astype(np.float32) / np.iinfo(x.dtype).max
    x = x.astype(np.float32)
    if len(x) < SR:
        raise ValueError("clip shorter than 1 second")
    return x


def verdict(machine: str, domain: str, alpha: float, borrow: bool, emb: np.ndarray) -> dict:
    det = DET[machine]
    site = (machine, domain)
    v = det.judge(emb, domain, alpha, borrow)
    out = {"score": v.score, "p_value": v.p_value, "threshold": v.threshold if math.isfinite(v.threshold) else None,
           "alarm": v.alarm, "certified": v.certified, "method": v.method, "n_cal": v.n_cal,
           "min_alpha": v.min_alpha, "recalibrated": False}
    if site in RECAL:                                     # threshold from fresh healthy clips after drift
        t = conformal_threshold(RECAL[site], alpha)
        if math.isfinite(t):
            out.update(threshold=t, alarm=bool(v.score > t), certified=True, n_cal=len(RECAL[site]),
                       min_alpha=1.0 / (len(RECAL[site]) + 1),
                       method=f"recalibrated on {len(RECAL[site])} recent healthy clips", recalibrated=True)
    cal = RECAL.get(site, det.cal[domain])
    hi = float(np.quantile(cal, 0.995))
    top = max(hi, v.score, out["threshold"] or 0) * 1.05
    hist, edges = np.histogram(np.clip(cal, None, top), bins=40, range=(0, top))
    out["hist"] = {"counts": hist.tolist(), "edges": edges.tolist()}
    return out


@app.post("/api/judge")
def judge():
    f = request.form
    machine, domain = f.get("machine", "fan"), f.get("domain", "source")
    if machine not in DET or domain not in ("source", "target"):
        return jsonify(error="unknown machine or domain"), 400
    alpha, borrow = float(f.get("alpha", 0.1)), f.get("borrow", "1") == "1"
    truth, name = None, None
    if "file" in request.files and request.files["file"].filename:
        try:
            x = wav_from_upload(request.files["file"].read())
        except Exception as e:                            # noqa: BLE001
            return jsonify(error=str(e)), 400
        name = request.files["file"].filename
        healthy = f.get("healthy") == "1"
    else:                                                 # random clip from the held-out test set
        kind = f.get("kind", "any")
        pool = [c for c in TEST[machine] if c.domain == domain
                and (kind == "any" or c.anomaly == (kind == "anomaly"))]
        used = USED.setdefault((machine, domain), set())
        fresh = [c for c in pool if c.path.name not in used] or pool    # no repeats until the pool runs out
        c = random.choice(fresh)
        used.add(c.path.name)
        x, truth, name = load_wav(c.path), ("anomalous" if c.anomaly else "healthy"), c.path.name
        healthy = c.anomaly == 0
    emb = melx_embedding(x)
    out = verdict(machine, domain, alpha, borrow, emb)
    out.update(clip=name, truth=truth)
    if healthy:
        HEALTHY.setdefault((machine, domain), []).append(out["score"])
    out["drift"] = drift_status(machine, domain, alpha)
    return jsonify(out)


def drift_status(machine: str, domain: str, alpha: float) -> dict:
    h = HEALTHY.get((machine, domain), [])
    need = min_calibration_size(alpha)
    res = {"n_healthy": len(h), "need_for_recal": need, "p": None, "flag": False}
    if len(h) >= 5:
        p = float(mannwhitneyu(h, DET[machine].cal[domain], alternative="greater").pvalue)
        res.update(p=p, flag=p < 0.05)
    return res


@app.post("/api/recalibrate")
def recalibrate():
    f = request.form
    site = (f.get("machine", "fan"), f.get("domain", "source"))
    alpha = float(f.get("alpha", 0.1))
    h = HEALTHY.get(site, [])
    if len(h) < min_calibration_size(alpha):
        return jsonify(error=f"need at least {min_calibration_size(alpha)} healthy clips, have {len(h)}"), 400
    RECAL[site] = np.array(h)
    return jsonify(ok=True, n=len(h))


@app.post("/api/reset")
def reset():
    site = (request.form.get("machine", "fan"), request.form.get("domain", "source"))
    HEALTHY.pop(site, None)
    RECAL.pop(site, None)
    USED.pop(site, None)
    return jsonify(ok=True)


@app.get("/")
def index():
    opts = "".join(f'<option value="{m}">{m}</option>' for m in DET)
    return PAGE.replace("{{OPTIONS}}", opts)


PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>MachineSoundGuard</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1f;--muted:#6b6b70;--line:#e3e3e0;--ok:#1f7a4d;--bad:#b42318;--warn:#a15c00;--acc:#2f5bd3}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--card:#1d1d20;--ink:#ececee;--muted:#9a9aa0;--line:#2e2e33;--ok:#4cc38a;--bad:#ff6b5e;--warn:#f0b04a;--acc:#7c9cff}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:980px;margin:0 auto;padding:24px 16px 60px}h1{font-size:22px;margin:0 0 4px}p.sub{color:var(--muted);margin:0 0 20px}
.grid{display:grid;grid-template-columns:320px 1fr;gap:16px}@media(max-width:760px){.grid{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px}
label{display:block;font-size:13px;color:var(--muted);margin:10px 0 4px}select,input[type=file]{width:100%;padding:7px;border:1px solid var(--line);border-radius:8px;background:var(--card);color:var(--ink)}
.row{display:flex;gap:8px;flex-wrap:wrap;margin-top:12px}button{border:1px solid var(--line);background:var(--card);color:var(--ink);padding:8px 12px;border-radius:8px;cursor:pointer;font:inherit}
button.primary{background:var(--acc);border-color:var(--acc);color:#fff}button:disabled{opacity:.5;cursor:default}
.big{font-size:28px;font-weight:650}.alarm{color:var(--bad)}.okc{color:var(--ok)}.warnc{color:var(--warn)}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 14px;margin-top:10px;font-size:14px}.kv b{font-weight:600}.muted{color:var(--muted)}
.badge{display:inline-block;padding:2px 8px;border-radius:999px;font-size:12px;border:1px solid currentColor}
svg{width:100%;height:150px;margin-top:10px}#log{font-size:13px;max-height:220px;overflow:auto;margin-top:8px}#log div{padding:3px 0;border-bottom:1px solid var(--line)}
</style></head><body><main>
<h1>MachineSoundGuard</h1><p class="sub">Listen to a machine, raise an alarm only when its sound is unusual, and know the guaranteed false-alarm rate for this exact machine and recording condition.</p>
<div class="grid"><div class="card">
<label>Machine type</label><select id="machine">{{OPTIONS}}</select>
<label>Recording condition (site)</label><select id="domain"><option value="source">source (990 normal clips)</option><option value="target">target (10 normal clips)</option></select>
<label>Target false-alarm rate: <b id="av">10%</b></label><input id="alpha" type="range" min="0.01" max="0.2" step="0.01" value="0.1" style="width:100%">
<label><input id="borrow" type="checkbox" checked> allow borrowing when too few clips (assumption-based)</label>
<label>Try a recording from the test set</label><div class="row" style="margin-top:0">
<button class="primary" data-kind="any">Random clip</button><button data-kind="healthy">Healthy</button><button data-kind="anomaly">Faulty</button></div>
<label>Or upload your own 16 kHz WAV</label><input id="file" type="file" accept=".wav">
<label><input id="healthy" type="checkbox"> this upload is known to be healthy</label><div class="row"><button id="up">Judge upload</button></div>
</div><div class="card" id="out"><div class="muted">Pick a clip to see the verdict.</div></div></div>
<div class="card" style="margin-top:16px"><b>Drift monitor</b> <span class="muted">— healthy clips at this site vs. its calibration clips</span>
<div id="drift" class="muted" style="margin-top:6px">No healthy clips yet.</div>
<div class="row"><button id="recal" disabled>Recalibrate on healthy clips</button><button id="reset">Reset site</button></div><div id="log"></div></div>
</main><script>
const $=s=>document.querySelector(s);const fmt=(x,d=3)=>x==null?'—':Number(x).toFixed(d);
$('#alpha').oninput=e=>$('#av').textContent=Math.round(e.target.value*100)+'%';
function form(extra){const f=new FormData();f.append('machine',$('#machine').value);f.append('domain',$('#domain').value);
f.append('alpha',$('#alpha').value);f.append('borrow',$('#borrow').checked?'1':'0');for(const k in extra)f.append(k,extra[k]);return f}
async function judge(extra){const r=await fetch('/api/judge',{method:'POST',body:form(extra)});const j=await r.json();
if(j.error){$('#out').innerHTML='<div class="alarm">'+j.error+'</div>';return}show(j)}
document.querySelectorAll('[data-kind]').forEach(b=>b.onclick=()=>judge({kind:b.dataset.kind}));
$('#up').onclick=()=>{const f=$('#file').files[0];if(!f){$('#out').innerHTML='<div class="warnc">Choose a WAV file first.</div>';return}judge({file:f,healthy:$('#healthy').checked?'1':'0'})};
function show(j){const g=j.certified?'<span class="badge okc">guaranteed</span>':(j.threshold==null?'<span class="badge warnc">no threshold</span>':'<span class="badge warnc">assumption-based</span>');
const verdict=j.threshold==null?'<span class="warnc">cannot set a threshold</span>':(j.alarm?'<span class="alarm">ALARM: unusual sound</span>':'<span class="okc">Normal</span>');
const truth=j.truth?`<b>Ground truth</b><span>${j.truth} ${j.truth==='anomalous'?(j.alarm?'✓ caught':'✗ missed'):(j.alarm?'✗ false alarm':'✓ correct')}</span>`:'';
$('#out').innerHTML=`<div class="big">${verdict}</div><div class="muted">${j.clip}</div><div class="kv">
<b>Anomaly score</b><span>${fmt(j.score)}</span><b>Alarm threshold</b><span>${fmt(j.threshold)} ${g}</span>
<b>p-value</b><span>${fmt(j.p_value)} <span class="muted">(share of normal clips at least this unusual)</span></span>
<b>How</b><span>${j.method}; ${j.n_cal} calibration clips (smallest certifiable rate ${fmt(j.min_alpha*100,1)}%)</span>${truth}</div>${hist(j)}`;
$('#log').insertAdjacentHTML('afterbegin',`<div>${j.alarm?'🔴':'🟢'} ${j.clip} — score ${fmt(j.score,2)}${j.truth?' — '+j.truth:''}</div>`);drift(j.drift)}
function hist(j){const c=j.hist.counts,e=j.hist.edges,W=600,H=130,mx=Math.max(...c,1),bw=W/c.length,top=e[e.length-1];
let s=`<svg viewBox="0 0 ${W} ${H+18}" role="img" aria-label="calibration score histogram">`;c.forEach((v,i)=>{const h=v/mx*H;s+=`<rect x="${i*bw+1}" y="${H-h}" width="${bw-2}" height="${h}" fill="var(--muted)" opacity=".45"/>`});
const X=v=>Math.min(W,v/top*W);if(j.threshold!=null)s+=`<line x1="${X(j.threshold)}" x2="${X(j.threshold)}" y1="0" y2="${H}" stroke="var(--warn)" stroke-width="2" stroke-dasharray="5 4"/><text x="${X(j.threshold)+4}" y="12" font-size="12" fill="var(--warn)">threshold</text>`;
s+=`<line x1="${X(j.score)}" x2="${X(j.score)}" y1="0" y2="${H}" stroke="${j.alarm?'var(--bad)':'var(--ok)'}" stroke-width="3"/><text x="${X(j.score)+4}" y="${H-4}" font-size="12" fill="${j.alarm?'var(--bad)':'var(--ok)'}">this clip</text>`;
return s+`<text x="0" y="${H+15}" font-size="11" fill="var(--muted)">normal calibration clips →</text></svg>`}
function drift(d){if(!d||!d.n_healthy){$('#drift').textContent='No healthy clips yet.';$('#recal').disabled=true;return}
$('#drift').innerHTML=`${d.n_healthy} healthy clips seen. `+(d.p==null?'Need 5 for a drift test.':(d.flag?`<span class="alarm">Drift detected</span> (p = ${d.p.toExponential(1)}): this site's healthy sound changed, so the old threshold is no longer guaranteed.`:`<span class="okc">No drift</span> (p = ${fmt(d.p)}).`))+
` Recalibration needs ≥ ${d.need_for_recal} healthy clips.`;$('#recal').disabled=d.n_healthy<d.need_for_recal}
$('#recal').onclick=async()=>{const r=await fetch('/api/recalibrate',{method:'POST',body:form({})});const j=await r.json();$('#drift').insertAdjacentHTML('beforeend',' <b>'+(j.error||('Recalibrated on '+j.n+' healthy clips: new verdicts use the fresh threshold.'))+'</b>')};
$('#reset').onclick=async()=>{await fetch('/api/reset',{method:'POST',body:form({})});$('#log').innerHTML='';drift(null)};
</script></body></html>"""

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5057, debug=False)
