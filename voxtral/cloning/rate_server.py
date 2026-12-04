#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru"]
# ///
"""Phone-friendly web page to rate a `phone_drop.py` audition set clip by clip.

Why this exists
---------------
Copying wavs to the drop box lets a listener HEAR the C1 outputs, but what they
heard came back as prose, if at all. ECAPA and CAM++ disagree on whether the
`gauss` conversions changed speaker (see the C1 Result in
PLAN_VOXTRALTTS_CLONING_TEST.md), and only an ear can settle it. So this page
asks, for every clip, the few questions whose answers decide what to do next,
one tap each, and saves every tap at once to a JSON file the analysis can read.

What is asked, and why each question earns its place
----------------------------------------------------
1. Intelligibility: a voice is useless for UltiMed if words get lost, whatever
   ECAPA says. Compared with ultra's CER, it also tells whether the ASR check
   alone can filter outputs in future stages (C2 searches thousands).
2. Sound quality and artifacts: "far from every known voice" is also what
   broken audio scores, so naturalness has to be judged apart from identity.
   The artifact checklist names the failure modes a decoder fed unusual codes
   tends to produce, so a fix can target the right one.
3. Who it sounds like (conversions and blends only): the disputed question.
   The source and target are one tap away, so the comparison is real A/B, not
   memory. "Someone new" is the answer Track C is hoping for.
4. Perceived gender: the dataset needs a balance and F0 alone is a poor proxy.
5. Would you accept this voice in UltiMed: the bottom line.
Plus a flag with free text for anything the questions did not anticipate.

The gain applied by `phone_drop.py` is shown in a badge on every clip (orange
above +12 dB), because hiss in a clip boosted by 20 dB may just be amplified
decoder noise. The text (ultra's transcript of the untouched source, i.e. what
the clip should say, and what ultra heard in this clip) stays hidden until asked
for, so intelligibility is judged by ear first.

Serving
-------
Plain stdlib `http.server`, bound by default to the tailnet address that
`attila.hsnet.olicorne.org` resolves to, so only the user's own devices reach
it and there is no login. Audio is served with HTTP Range support because
iOS Safari refuses to play media from a server without it.

Ratings live in one JSON file keyed by `<role>/<original stem>`, not by the
drop-box file name: that name carries a rank that changes whenever the set is
re-ordered, while the original stem does not.

Inputs: the `--set` directory written by `phone_drop.py` (its index.csv gives
role, group, gain, source path and meta such as utt, target, a, b, cer), the
transcript jsonl written by the ultra repo's `scripts/drug-rules/transcribe_onnx.py`.

Written with Claude Code.
"""

from __future__ import annotations

import csv
import json
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import click
from loguru import logger

# Voice name prefix -> language of the text that voice's minted utterances read.
# `casual`, `cheerful` and `neutral` are Voxtral's English voices.
LANGUAGES = {
    "fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "nl": "Dutch", "ar": "Arabic", "hi": "Hindi", "casual": "English", "cheerful": "English",
    "neutral": "English",
}
# The user's languages: fluent in French and English, reads German, maybe Spanish
# and Italian. Anything else gets a "you may not understand this" warning so the
# "can't judge" answer is the obvious one.
UNDERSTOOD = {"French", "English", "German", "Spanish", "Italian"}


def voice_of_minted(stem: str) -> str:
    """`m_fr_female_00037` -> `fr_female`."""
    return re.sub(r"^m_|_\d+$", "", stem)


def language_of(voice: str) -> str:
    """Language a voice's minted text is in, from its name prefix."""
    return LANGUAGES.get(voice.split("_")[0], "unknown")


def build_items(set_dir: Path, hyps: dict[str, str]) -> list[dict]:
    """Turn a phone_drop index into the list of clips the page walks through.

    Parameters
    ----------
    set_dir : Path
        phone_drop output directory (index.csv + wavs).
    hyps : dict
        Original wav path -> ultra transcript.

    Returns
    -------
    list of dict
        One entry per clip, in play order, with the comparison clips resolved.
    """
    with (set_dir / "index.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["stem"] = Path(row["source"]).stem
        row["key"] = f"{row['role']}/{row['stem']}"
    # Lookups for the comparison buttons: the untouched source decode of an
    # utterance, and one reference clip per shipped voice.
    src_by_utt = {r["stem"]: r for r in rows if r["role"] == "src"}
    ref_by_voice = {voice_of_minted(r["stem"]): r for r in rows if r["role"] == "ref"}

    def button(label: str, row: dict | None) -> list[dict]:
        return [{"label": label, "file": row["file"]}] if row else []

    items = []
    for row in rows:
        role, stem = row["role"], row["stem"]
        utt = row.get("utt") or (stem if role == "src" else stem.split("__")[0])
        compare: list[dict] = []
        who: list[str] = []
        if role == "conv":
            target = row.get("target") or stem.split("__")[1]
            source_voice = voice_of_minted(utt)
            compare = button(f"Untouched source ({source_voice}), same sentence", src_by_utt.get(utt))
            compare += button(f"Target voice: {target} (other sentence)", ref_by_voice.get(target))
            who = [f"Source ({source_voice})", f"Target ({target})", "In between", "Someone new", "Can't tell"]
            title = f"{source_voice} converted towards {target} ({stem.split('__')[-1]})"
        elif role == "novel":
            a, b, t = stem.split("__")
            compare = button(f"Untouched source ({voice_of_minted(utt)}), same sentence", src_by_utt.get(utt))
            compare += button(f"Voice A: {a}", ref_by_voice.get(a)) + button(f"Voice B: {b}", ref_by_voice.get(b))
            who = [f"Voice A ({a})", f"Voice B ({b})", "Blend of both", "Someone new", "Source voice", "Can't tell"]
            title = f"new voice between {a} and {b}, {t}"
        elif role == "src":
            compare = button("Another clip of the same voice", ref_by_voice.get(voice_of_minted(stem)))
            title = f"untouched source decode, {voice_of_minted(stem)}"
        else:
            title = f"shipped voice {voice_of_minted(stem)} (reference)"
        language = language_of(voice_of_minted(utt) if role != "ref" else voice_of_minted(stem))
        expected = hyps.get(src_by_utt[utt]["source"], "") if role in ("conv", "novel") and utt in src_by_utt else ""
        items.append(
            {
                "key": row["key"],
                "file": row["file"],
                "rank": int(row["rank"]),
                "group": int(row["group"]),
                "role": role,
                "title": title,
                "gain_db": float(row["gain_db"]),
                "lufs": float(row["lufs"]),
                "capped": row["capped"] == "True",
                "language": language,
                "understood": language in UNDERSTOOD,
                "expected": expected,
                "heard": hyps.get(row["source"], ""),
                "cer": float(row["cer"]) if row.get("cer") else None,
                "compare": compare,
                "who": who,
            }
        )
    return items


class Store:
    """Ratings file, rewritten atomically on every save (a few kB, a few taps a minute)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data: dict[str, dict] = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

    def save(self, key: str, answers: dict) -> None:
        with self.lock:
            self.data[key] = {**answers, "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data, indent=1, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path)


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Voxtral audition</title>
<style>
 body{font-family:system-ui,sans-serif;margin:0;padding:12px;max-width:640px;margin:auto;background:#111;color:#eee;padding-bottom:90px}
 h1{font-size:1.05em;margin:.2em 0} .meta{color:#aaa;font-size:.85em}
 .badge{display:inline-block;padding:2px 8px;border-radius:10px;background:#333;margin:2px 4px 2px 0;font-size:.85em}
 .warn{background:#a55a00} .bad{background:#8a1c1c}
 audio{width:100%;margin:8px 0}
 button{font-size:1em;padding:10px 12px;margin:3px 3px 3px 0;border-radius:8px;border:1px solid #555;background:#222;color:#eee}
 button.on{background:#2b6cb0;border-color:#2b6cb0} button.cmp{background:#2d3a2d}
 fieldset{border:1px solid #333;border-radius:8px;margin:10px 0;padding:6px 8px} legend{color:#9cf}
 textarea{display:block;width:100%;box-sizing:border-box;margin-top:6px;padding:10px;min-height:6em;resize:vertical;font:inherit;font-size:16px;line-height:1.4;background:#222;color:#eee;border:1px solid #555;border-radius:8px}
 textarea:focus{outline:none;border-color:#2b6cb0}
 .row{display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap}
 .row label{font-size:.9em;color:#ccc;display:flex;align-items:center;gap:6px} .row input{width:20px;height:20px}
 .nav{position:fixed;left:0;right:0;bottom:0;background:#111;padding:8px 12px;display:flex;gap:6px;max-width:640px;margin:auto;box-sizing:border-box;border-top:1px solid #333}
 .nav button{flex:1;white-space:nowrap;padding:12px 6px;margin:0}
 .text{background:#1c1c1c;border-radius:8px;padding:8px;margin:6px 0} .hidden{display:none}
 .progress{height:6px;background:#333;border-radius:3px} .progress div{height:6px;background:#2b6cb0;border-radius:3px}
 #saved{color:#6c6;font-size:.85em}
</style></head><body>
<div class="progress"><div id="bar"></div></div>
<div class="meta" id="count"></div>
<h1 id="title"></h1>
<div id="badges"></div>
<div class="row"><div class="meta">Now playing: <b id="playing">this clip</b></div><label><input type="checkbox" id="autoplay"> Autoplay on next</label></div>
<audio id="player" controls preload="auto"></audio>
<div id="compare"></div>
<button id="showtext">Show text</button>
<div id="text" class="text hidden"></div>
<div id="questions"></div>
<fieldset><legend>Flag / note</legend>
 <button id="flag">🚩 Flag this clip</button>
 <textarea id="note" rows="4" placeholder="Anything worth telling (free text)"></textarea>
</fieldset>
<span id="saved"></span>
<div class="nav"><button id="prev">◀ Prev</button><button id="nextun">Unrated ▶▶</button><button id="next">Next ▶</button></div>
<script>
const Q = [
 {id:"intel", label:"Intelligibility", opts:["Every word clear","A few words lost","Mostly lost","Unintelligible","Can't judge (language)"]},
 {id:"quality", label:"Sound quality", opts:["Natural","Slightly synthetic","Strong artifacts","Broken / noise"]},
 {id:"artifacts", label:"Artifacts heard (several allowed)", multi:true, opts:["Hiss / noise","Metallic / buzzy","Muffled","Clicks / glitches","Voice wobbles or changes mid-clip","Odd pitch","Odd speed / rhythm","Too quiet / too loud"]},
 {id:"who", label:"Who does it sound like?", opts:null},
 {id:"gender", label:"Perceived voice", opts:["Female","Male","Ambiguous"]},
 {id:"usable", label:"Accept this voice for UltiMed?", opts:["Yes","Maybe","No"]},
];
let items=[], ratings={}, i=0;
const $=id=>document.getElementById(id);
async function load(){
  const r=await fetch("api/items"); const j=await r.json(); items=j.items; ratings=j.ratings;
  const h=parseInt(location.hash.slice(1)); i = isNaN(h) ? firstUnrated(0) : Math.min(Math.max(h-1,0),items.length-1);
  show();
}
function rated(it){const r=ratings[it.key]; return r && (r.intel||r.usable||r.flag);}
function firstUnrated(from){for(let k=from;k<items.length;k++) if(!rated(items[k])) return k; for(let k=0;k<from;k++) if(!rated(items[k])) return k; return from;}
function cur(){return ratings[items[i].key] || (ratings[items[i].key]={});}
function save(){
  const it=items[i], body={key:it.key, file:it.file, answers:cur()};
  fetch("api/rate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
   .then(r=>{$("saved").textContent = r.ok ? "saved "+new Date().toLocaleTimeString() : "SAVE FAILED";});
  bar();
}
function bar(){const n=items.filter(rated).length; $("bar").style.width=(100*n/items.length)+"%"; $("count").textContent=`clip ${i+1} / ${items.length}  ·  ${n} rated  ·  group c${String(items[i].group).padStart(2,"0")}`;}
function show(){
  const it=items[i], r=cur(); location.hash=i+1;
  $("title").textContent=it.title;
  let b=`<span class="badge">${it.role}</span><span class="badge ${it.understood?"":"bad"}">${it.language}${it.understood?"":" (you may not understand it)"}</span>`;
  const g=it.gain_db; b+=`<span class="badge ${g>12?"warn":""}">gain ${g>=0?"+":""}${g.toFixed(1)} dB (was ${it.lufs.toFixed(0)} LUFS)</span>`;
  if(it.capped) b+=`<span class="badge">capped, plays quieter</span>`;
  $("badges").innerHTML=b;
  play(it.file, "this clip", $("autoplay").checked);
  $("compare").innerHTML=""; for(const c of it.compare){const x=document.createElement("button"); x.className="cmp"; x.textContent="▶ "+c.label; x.onclick=()=>play(c.file, c.label); $("compare").appendChild(x);}
  if(it.compare.length){const x=document.createElement("button"); x.className="cmp"; x.textContent="▶ back to this clip"; x.onclick=()=>play(it.file, "this clip"); $("compare").appendChild(x);}
  $("text").classList.add("hidden"); $("showtext").textContent="Show text";
  let t=""; if(it.expected) t+=`<div class="meta">Should say (ultra on the untouched source):</div><div>${esc(it.expected)}</div><br>`;
  t+=`<div class="meta">Ultra heard in this clip${it.cer!=null?` (CER ${(100*it.cer).toFixed(0)}%)`:""}:</div><div>${esc(it.heard||"(nothing)")}</div>`;
  $("text").innerHTML=t;
  const qs=$("questions"); qs.innerHTML="";
  for(const q of Q){
    const opts = q.id==="who" ? it.who : q.opts; if(!opts || !opts.length) continue;
    const f=document.createElement("fieldset"); f.innerHTML=`<legend>${q.label}</legend>`;
    for(const o of opts){
      const x=document.createElement("button"); x.textContent=o;
      const on=()=> q.multi ? (r[q.id]||[]).includes(o) : r[q.id]===o;
      x.className=on()?"on":"";
      x.onclick=()=>{ if(q.multi){const s=new Set(r[q.id]||[]); s.has(o)?s.delete(o):s.add(o); r[q.id]=[...s];} else {r[q.id]= r[q.id]===o?null:o;}
        for(const y of f.querySelectorAll("button")) y.className="";
        [...f.querySelectorAll("button")].forEach(y=>{ if(q.multi ? (r[q.id]||[]).includes(y.textContent) : r[q.id]===y.textContent) y.className="on";});
        save(); };
      f.appendChild(x);
    }
    qs.appendChild(f);
  }
  $("flag").className=r.flag?"on":""; $("note").value=r.note||""; $("saved").textContent=""; bar();
}
// One place switches the player, so the "Now playing" label can never disagree with the audio.
function play(file, label, start=true){$("player").src="audio/"+encodeURIComponent(file); $("playing").textContent=label; if(start) $("player").play().catch(()=>{});}
// Autoplay choice is remembered per device (localStorage), default on. Compare buttons always play: tapping one means "play this".
$("autoplay").checked = localStorage.getItem("autoplay") !== "0";
$("autoplay").onchange=()=>localStorage.setItem("autoplay", $("autoplay").checked ? "1" : "0");
// When the phone keyboard opens, bring the note above it instead of leaving it under the nav bar.
$("note").addEventListener("focus",()=>setTimeout(()=>$("note").scrollIntoView({block:"center",behavior:"smooth"}),300));
function esc(s){return s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));}
$("showtext").onclick=()=>{const h=$("text").classList.toggle("hidden"); $("showtext").textContent=h?"Show text":"Hide text";};
$("flag").onclick=()=>{const r=cur(); r.flag=!r.flag; $("flag").className=r.flag?"on":""; save();};
let noteTimer=null; $("note").oninput=()=>{clearTimeout(noteTimer); noteTimer=setTimeout(()=>{cur().note=$("note").value; save();},600);};
function go(k){ if(noteTimer){clearTimeout(noteTimer); noteTimer=null; const r=cur(); if((r.note||"")!==$("note").value){r.note=$("note").value; save();}} i=k; show(); window.scrollTo(0,0);}
$("prev").onclick=()=>go(Math.max(0,i-1));
$("next").onclick=()=>go(Math.min(items.length-1,i+1));
$("nextun").onclick=()=>go(firstUnrated(i+1));
load();
</script></body></html>
"""


def make_handler(*, set_dir: Path, items: list[dict], store: Store):
    """Build the request handler class bound to one set and one ratings file."""
    files = {item["file"] for item in items}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002 (stdlib signature)
            logger.debug(f"{self.address_string()} {format % args}")

        def send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 (stdlib name)
            path = unquote(self.path.split("?")[0])
            if path in ("/", "/index.html"):
                self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/api/items":
                body = json.dumps({"items": items, "ratings": store.data}, ensure_ascii=False).encode()
                self.send_bytes(body, "application/json")
            elif path.startswith("/audio/") and path[len("/audio/"):] in files:
                # Only names from the index are served, so no path can escape set_dir.
                self.send_audio(set_dir / path[len("/audio/"):])
            else:
                self.send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

        def send_audio(self, wav: Path) -> None:
            data = wav.read_bytes()
            match = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
            if not match:
                self.send_response(HTTPStatus.OK)
                self.send_header("Accept-Ranges", "bytes")
                start, end = 0, len(data) - 1
            else:
                first, last = match.groups()
                if first:
                    start, end = int(first), int(last) if last else len(data) - 1
                else:  # suffix range: the last N bytes
                    start, end = len(data) - int(last), len(data) - 1
                end = min(end, len(data) - 1)
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            self.wfile.write(data[start : end + 1])

        def do_POST(self) -> None:  # noqa: N802 (stdlib name)
            if self.path != "/api/rate":
                self.send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)
                return
            payload = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            known = {item["key"]: item for item in items}
            if payload.get("key") not in known:
                self.send_bytes(b"unknown clip", "text/plain", HTTPStatus.BAD_REQUEST)
                return
            store.save(payload["key"], {**payload.get("answers", {}), "file": payload.get("file")})
            self.send_bytes(b"ok", "text/plain")

    return Handler


@click.command()
@click.option("--set", "set_dir", required=True, type=click.Path(exists=True, file_okay=False, path_type=Path), help="phone_drop.py output directory.")
@click.option("--hyps", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Transcript jsonl ({audio, hyp}) from transcribe_onnx.py.")
@click.option("--ratings", required=True, type=click.Path(dir_okay=False, path_type=Path), help="JSON file the answers are saved to (created if missing).")
@click.option("--host", default="100.64.0.2", show_default=True, help="Bind address (default: the tailnet IP of attila.hsnet.olicorne.org).")
@click.option("--port", default=8792, show_default=True)
def main(*, set_dir: Path, hyps: Path, ratings: Path, host: str, port: int) -> None:
    """Serve the rating page for one audition set."""
    transcripts = {}
    for line in hyps.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        transcripts[str(Path(row["audio"]).resolve())] = row["hyp"]
    items = build_items(set_dir, transcripts)
    missing = sum(1 for item in items if not item["heard"])
    if missing:
        logger.warning(f"{missing} clips have no transcript in {hyps.name}")
    store = Store(ratings)
    logger.info(f"{len(items)} clips, {len(store.data)} already rated, answers -> {ratings}")
    server = ThreadingHTTPServer((host, port), make_handler(set_dir=set_dir, items=items, store=store))
    logger.success(f"serving on http://{host}:{port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
