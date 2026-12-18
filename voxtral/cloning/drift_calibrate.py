#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "tqdm", "numpy", "soundfile"]
# ///
"""Phone page to set longform_qc's speaker-drift gate by ear, asking the fewest questions.

Written with Claude Code.

Why this exists
---------------
`longform_qc.py` fails a take whose `drift` (CAM++ cosine between two 15 s windows of the
take) is under `GATES["drift"]`, a first guess of 0.45. Clean takes sit around 0.8, so the
guess may be far too lenient, and only an ear can say from which cosine on two windows
stop sounding like one speaker. This page plays exactly the two windows CAM++ compared
and asks one question: is it still the same voice, acceptably?

What is rated
-------------
Every scored take of the `LONG_<lang>` runs whose only failed gate, if any, is `drift`
(a take that loops or mumbles would mix two questions into one answer), in two kinds:

- `whole`: the first 15 s vs the last 15 s of the ~120 s take (`longform_qc.jsonl`);
- `60s`: the first 15 s vs the 15 s ending at 60 s (`longform_qc_60s.jsonl`, the prefix
  tier). Takes not longer than 60 s are skipped there, their prefix is the whole take.

Both kinds are gated by the same threshold, so both feed one estimate. The two windows are
cut from the take on the fly and brought to the same loudness (RMS), so a volume change
does not pass for a voice change.

Order: bisection on the threshold
---------------------------------
The answers define the threshold: "same voice" or "slight change, acceptable" say the gate
must sit below that pair's drift, "different voice" says above. With answers
[(0.72, accept), (0.41, reject), (0.55, accept)] every threshold in (0.41, 0.55] makes no
mistake, so the next pair asked is the unrated one closest to 0.48, the middle of that
interval. Each answer halves the interval, so about 6 answers take it from (-0.1, 0.95] to
0.02 wide. When answers contradict each other (ears and CAM++ are both noisy), the interval
is the span of thresholds with the fewest contradicted answers. Once no unrated pair is
left inside it, the page keeps asking the pairs nearest its middle, which is where more
answers still move the estimate. The page computes this itself after every tap.

Ratings go to `--ratings` (default `cache/cloning/LONG_drift_ratings.json`), keyed
`<run>/<voice>/<sid>/<kind>`, each with the pair's drift so the file stands alone.
"""

from __future__ import annotations

import io
import json
import sys
from http import HTTPStatus
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import click
import numpy as np
import soundfile
from loguru import logger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import longform_qc  # noqa: E402
import rate_server  # noqa: E402  (imports sweep with this run-agnostic setup)
import sweep  # noqa: E402

CLONING_DIR = sweep.REPO_ROOT / "cache" / "cloning"
# Both windows of a pair are played at this RMS level (dBFS), peaks capped at -1 dBFS.
TARGET_RMS_DB = -23.0


def bind_run(run: str) -> None:
    """Point the shared sweep module at one run (it holds a single STAGE_DIR global).

    longform_qc.read_scores and sweep.wav_for / read_ledger all read that global, so this
    is what lets one process walk several runs.
    """
    sweep.STAGE_DIR = CLONING_DIR / run


def build_pairs(runs: list[str]) -> list[dict]:
    """One item per (take, kind) whose only failed gate, if any, is drift.

    Returns
    -------
    list of dict
        e.g. `{"key": "LONG_fr/fr_male/p01/whole", "run": "LONG_fr", "voice": "fr_male",
        "sid": "p01", "kind": "whole", "drift": 0.71, "wer": 0.08, "wav": Path(...),
        "head": [0.0, 15.0], "tail": [110.7, 125.7]}`, sorted by drift.
    """
    span = longform_qc.DRIFT_SECONDS
    pairs = []
    for run in runs:
        bind_run(run)
        ledger = sweep.read_ledger()
        for kind, upto in (("whole", 0), ("60s", longform_qc.UPTO_SECONDS)):
            for row in longform_qc.read_scores(run, upto):
                drift = row.get("drift")
                if drift is None or drift != drift or not set(row["failed"]) <= {"drift"}:
                    continue
                if upto and not row["upto_words"]:  # not longer than upto: same as whole
                    continue
                entry = ledger.get((row["voice"], row["sid"]), {})
                wav = sweep.wav_for(row["voice"], row["sid"], entry.get("attempt", 0))
                if not wav.is_file():
                    continue
                info = soundfile.info(str(wav))
                end = min(info.duration, upto) if upto else info.duration
                pairs.append({
                    "key": f"{run}/{row['voice']}/{row['sid']}/{kind}",
                    "run": run, "lang": run.split("_", 1)[-1], "voice": row["voice"],
                    "sid": row["sid"], "kind": kind, "drift": drift,
                    "wer": row.get(row.get("metric", "wer")), "metric": row.get("metric", "wer"),
                    "failed": row["failed"], "wav": wav,
                    "head": [0.0, span], "tail": [round(end - span, 2), round(end, 2)],
                })
    return sorted(pairs, key=lambda pair: pair["drift"])


def excerpt_wav(wav: Path, start: float, stop: float) -> bytes:
    """The [start, stop] seconds of a take as 16-bit mono wav bytes at TARGET_RMS_DB."""
    rate = soundfile.info(str(wav)).samplerate
    samples, _ = soundfile.read(str(wav), start=int(start * rate), stop=int(stop * rate),
                                dtype="float64", always_2d=True)
    samples = samples.mean(axis=1)
    rms = float(np.sqrt(np.mean(samples ** 2))) if len(samples) else 0.0
    if rms > 0:
        gain = 10 ** (TARGET_RMS_DB / 20) / rms
        peak = float(np.max(np.abs(samples))) * gain
        gain *= min(1.0, 10 ** (-1 / 20) / peak) if peak > 0 else 1.0
        samples = samples * gain
    out = io.BytesIO()
    soundfile.write(out, samples, rate, format="WAV", subtype="PCM_16")
    return out.getvalue()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Drift cutoff</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;padding:12px;max-width:640px;margin:auto;background:#111;color:#eee;padding-bottom:20px}
 h1{font-size:1.05em;margin:.2em 0} .meta{color:#aaa;font-size:.85em}
 .badge{display:inline-block;padding:2px 8px;border-radius:10px;background:#333;margin:2px 4px 2px 0;font-size:.85em}
 .big{font-size:1.3em;padding:4px 12px;background:#2b6cb0}
 audio{width:100%;margin:4px 0 10px}
 h2{font-size:.95em;margin:10px 0 0;color:#9cf}
 button{font-size:1em;padding:12px;margin:4px 0;border-radius:8px;border:1px solid #555;background:#222;color:#eee;width:100%;text-align:left}
 button.on{background:#2b6cb0;border-color:#2b6cb0}
 .row{display:flex;gap:6px} .row button{text-align:center}
 .box{background:#1c1c1c;border-radius:8px;padding:8px;margin:8px 0}
 svg{width:100%;height:70px;display:block}
 label{font-size:.9em;color:#ccc;display:flex;align-items:center;gap:6px} label input{width:20px;height:20px}
 #saved{color:#6c6;font-size:.85em}
</style></head><body>
<div class="box">
 <div id="estimate"></div>
 <svg id="strip" viewBox="0 0 1000 70" preserveAspectRatio="none"></svg>
 <div class="meta">Dots: your answers at their drift (green = same voice, red = different). Blue band: where the cutoff can still be. Dashed: current gate 0.45. Ring: this pair.</div>
</div>
<h1 id="title"></h1>
<div id="badges"></div>
<label><input type="checkbox" id="autoplay"> Autoplay start then end</label>
<h2>Start of the take: <span id="headspan"></span></h2>
<audio id="head" controls preload="auto"></audio>
<h2>End compared: <span id="tailspan"></span></h2>
<audio id="tail" controls preload="auto"></audio>
<div id="answers"></div>
<div class="row"><button id="back">◀ Back</button><button id="skip">Skip ▶</button></div>
<span id="saved"></span>
<script>
const A = [
 ["same", "Same voice", 1],
 ["slight", "Slight change, still acceptable as the same voice", 1],
 ["different", "Different voice (reject the take)", 0],
 ["unsure", "Can't tell", null],
];
let items=[], ratings={}, gate=0.45, cur=null, history=[], skipped=new Set();
const $=id=>document.getElementById(id);
async function load(){
  const j=await (await fetch("api/items")).json(); items=j.items; ratings=j.ratings; gate=j.gate;
  const h=decodeURIComponent(location.hash.slice(1)); const k=items.findIndex(it=>it.key===h);
  show(k>=0 ? k : pick());
}
// Labelled answers as [drift, 1 = accept | 0 = reject].
function labels(){ const out=[]; for(const it of items){const r=ratings[it.key]; const a=r && A.find(x=>x[0]===r.verdict); if(a && a[2]!==null) out.push([it.drift,a[2]]);} return out; }
// Thresholds t (reject when drift < t) with the fewest contradicted answers: [lo, hi, errors].
function interval(){
  const L=labels(), d=items.map(it=>it.drift);
  const ts=[...new Set(d)].sort((a,b)=>a-b); ts.push(ts[ts.length-1]+1e-3);
  let best=Infinity, lo=ts[0], hi=ts[ts.length-1];
  for(const t of ts){
    const e=L.reduce((s,[x,y])=>s+((y===1&&x<t)||(y===0&&x>=t)?1:0),0);
    if(e<best){best=e; lo=t; hi=t;} else if(e===best) hi=t;
  }
  // [lo, hi] are the extreme thresholds achieving `best`; the cutoff lies in (lo_prev, hi].
  const below=ts.filter(t=>t<lo); return [below.length?below[below.length-1]:lo-1e-3, hi, best, L.length];
}
// Next pair: the unrated one closest to the middle of the interval (bisection), first among
// those inside it, else anywhere (confirmation answers near the boundary).
function pick(){
  const [lo,hi]=interval(), mid=(lo+hi)/2;
  let bestIn=-1, bestAny=-1;
  items.forEach((it,k)=>{ if(ratings[it.key] || skipped.has(it.key) || (cur!==null && k===cur)) return;
    const dist=Math.abs(it.drift-mid);
    if(it.drift>lo && it.drift<hi && (bestIn<0 || dist<Math.abs(items[bestIn].drift-mid))) bestIn=k;
    if(bestAny<0 || dist<Math.abs(items[bestAny].drift-mid)) bestAny=k; });
  return bestIn>=0 ? bestIn : bestAny;
}
function show(k){
  if(k<0){ $("title").textContent="Nothing left to rate"; return; }
  cur=k; const it=items[k], r=ratings[it.key]||{}; location.hash=encodeURIComponent(it.key);
  $("title").textContent=`${it.voice} (${it.lang}), passage ${it.sid}`;
  const below=items.filter(x=>x.drift<it.drift).length;
  $("badges").innerHTML=`<span class="badge big">drift ${it.drift.toFixed(3)}</span>`
    +`<span class="badge">${it.kind==="whole"?"whole ~120 s take":"first 60 s of the take"}</span>`
    +`<span class="badge">${(100*below/items.length).toFixed(0)}% of pairs drift lower</span>`
    +`<span class="badge">take ${it.metric.toUpperCase()} ${(100*it.wer).toFixed(1)}%</span>`
    +(it.failed.length?`<span class="badge" style="background:#8a1c1c">fails the gate today</span>`:"");
  $("headspan").textContent=`${it.head[0]}-${it.head[1]} s`; $("tailspan").textContent=`${it.tail[0].toFixed(0)}-${it.tail[1].toFixed(0)} s`;
  $("head").src=`audio/${k}/head`; $("tail").src=`audio/${k}/tail`;
  if($("autoplay").checked) $("head").play().catch(()=>{});
  const box=$("answers"); box.innerHTML="";
  for(const [id,label] of A){ const b=document.createElement("button"); b.textContent=label; b.className=r.verdict===id?"on":"";
    b.onclick=()=>answer(id); box.appendChild(b); }
  status();
}
async function answer(id){
  const it=items[cur]; ratings[it.key]={verdict:id};
  const res=await fetch("api/rate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({key:it.key,answers:{verdict:id}})});
  $("saved").textContent = res.ok ? "saved "+new Date().toLocaleTimeString() : "SAVE FAILED";
  history.push(cur); show(pick());
}
function status(){
  const [lo,hi,err,n]=interval(), x=v=>Math.max(0,Math.min(1000,(v+0.1)/1.1*1000));
  const lohi = n ? `cutoff between <b>${lo.toFixed(3)}</b> and <b>${hi.toFixed(3)}</b>, suggested <b>${((lo+hi)/2).toFixed(2)}</b>` : "no answer yet";
  const inside=items.filter(it=>!ratings[it.key] && it.drift>lo && it.drift<hi).length;
  $("estimate").innerHTML=`${n} answers · ${lohi} · ${err} contradicted · ${inside} unrated pairs still inside`;
  let s=`<rect x="${x(lo)}" y="0" width="${Math.max(2,x(hi)-x(lo))}" height="70" fill="#1e3a5f"/>`;
  s+=`<line x1="${x(gate)}" x2="${x(gate)}" y1="0" y2="70" stroke="#aaa" stroke-dasharray="4 4"/>`;
  for(const t of [0,0.2,0.4,0.6,0.8]) s+=`<text x="${x(t)}" y="68" fill="#777" font-size="12">${t}</text>`;
  labels().forEach(([d,y],k)=>{ s+=`<circle cx="${x(d)}" cy="${y?20:42}" r="6" fill="${y?"#3a3":"#c33"}" opacity=".8"/>`; });
  if(cur!==null) s+=`<circle cx="${x(items[cur].drift)}" cy="31" r="10" fill="none" stroke="#fff" stroke-width="2"/>`;
  $("strip").innerHTML=s;
}
$("head").onended=()=>{ if($("autoplay").checked) $("tail").play().catch(()=>{}); };
$("head").onplay=()=>$("tail").pause(); $("tail").onplay=()=>$("head").pause();
$("autoplay").checked = localStorage.getItem("drift_autoplay") !== "0";
$("autoplay").onchange=()=>localStorage.setItem("drift_autoplay", $("autoplay").checked ? "1" : "0");
$("back").onclick=()=>{ if(history.length) show(history.pop()); };
$("skip").onclick=()=>{ skipped.add(items[cur].key); history.push(cur); show(pick()); };
load();
</script></body></html>
"""


def make_handler(*, pairs: list[dict], store: rate_server.Store):
    """Handler serving the page, the pairs (without paths) and the two windows of each."""
    public = [{k: v for k, v in pair.items() if k != "wav"} for pair in pairs]
    by_key = {pair["key"]: pair for pair in pairs}

    class Handler(rate_server.AudioHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib name)
            path = unquote(self.path.split("?")[0])
            parts = path.strip("/").split("/")
            if path in ("/", "/index.html"):
                self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/api/items":
                body = {"items": public, "ratings": store.data, "gate": longform_qc.GATES["drift"]}
                self.send_bytes(json.dumps(body, ensure_ascii=False).encode(), "application/json")
            elif (len(parts) == 3 and parts[0] == "audio" and parts[1].isdigit()
                  and int(parts[1]) < len(pairs) and parts[2] in ("head", "tail")):
                pair = pairs[int(parts[1])]
                self.send_ranged(excerpt_wav(pair["wav"], *pair[parts[2]]), "audio/wav")
            else:
                self.send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802 (stdlib name)
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            pair = by_key.get(payload.get("key"))
            if self.path != "/api/rate" or pair is None:
                self.send_bytes(b"unknown pair", "text/plain", HTTPStatus.BAD_REQUEST)
                return
            store.save(pair["key"], {**payload.get("answers", {}), "drift": pair["drift"],
                                     "kind": pair["kind"]})
            self.send_bytes(b"ok", "text/plain")

    return Handler


@click.command()
@click.option("--run", "runs", multiple=True,
              help="Run under cache/cloning to draw pairs from (repeatable). Default: every LONG_* run.")
@click.option("--ratings", type=click.Path(dir_okay=False, path_type=Path),
              default=CLONING_DIR / "LONG_drift_ratings.json", show_default=True)
@click.option("--host", default="100.64.0.2", show_default=True,
              help="Bind address (default: the tailnet IP of attila.hsnet.olicorne.org).")
@click.option("--port", default=8793, show_default=True)
def main(*, runs: tuple[str, ...], ratings: Path, host: str, port: int) -> None:
    """Serve the drift-calibration page."""
    names = list(runs) or sorted(p.name for p in CLONING_DIR.glob("LONG_*")
                                 if (p / "longform_qc.jsonl").is_file())
    pairs = build_pairs(names)
    store = rate_server.Store(ratings)
    logger.info(f"{len(pairs)} pairs from {len(names)} runs, {len(store.data)} already rated -> {ratings}")
    server = ThreadingHTTPServer((host, port), make_handler(pairs=pairs, store=store))
    logger.success(f"serving on http://{host}:{port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
