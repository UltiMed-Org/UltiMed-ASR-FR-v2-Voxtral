#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "tqdm"]
# ///
"""Phone-friendly web page to rate audition sets clip by clip.

Two kinds of set are served, told apart by the `role` column of their index.csv:
the C1 conversions written by `phone_drop.py` (described first below) and the
Track D long-take shortlists written by `longform_qc.py --drop` (role
`listen_excerpts`, see "Track D long takes" at the end). Several `--set`
directories can be served on one page, e.g. one drop box per language.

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

Track D long takes
------------------
Each shortlisted voice read a ~120 s passage; the drop box holds its first and
last 25 s (`<voice>__p01__head.wav` / `__tail.wav`), loudness-equalized like C1.
The automatic gates (judge WER and CER, looping, pace, speaker drift) already
passed, so the page asks what only an ear can tell. Both ends of one take are
ONE item (key `<role>/<voice>__p01`), laid out top to bottom: the start with
its questions (intelligibility, naturalness, sound quality, problems heard),
then, scrolling down, the end with questions that compare it to the start
(same voice?, quality better or worse?, what changed?), then the verdict on
the voice (perceived gender, keep it?). Two separate items asking the same
questions about two excerpts of one voice proved confusing to rate. The text panel shows
the passage and the judge's transcript of the WHOLE take, read from the stage
ledger through `sweep.read_ledger` (so the merge rules live in one place); no
`--hyps` file is needed. Badges show the take WER and the start/end speaker
similarity (longform_qc's `drift`, a cosine: high = same voice).

With several sets, rating keys are `<set name>/<role>/<stem>` because one voice
can appear in two sets; a single set keeps `<role>/<stem>`, so the C1 ratings
file stays readable. Audio is addressed as `/audio/<set name>/<wav name>` and
only names listed in an index are served.

Written with Claude Code.
"""

from __future__ import annotations

import csv
import json
import re
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import click
from loguru import logger

# sweep.py owns the ledger format and its merge rules (last write wins, a higher
# `attempt` replaces the row). The long-take items reuse `sweep.read_ledger` for the
# judge transcript instead of re-implementing that merge here. Its import chain is
# light (stdlib + click/loguru/tqdm), hence tqdm in the dependencies above.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import sweep  # noqa: E402

# Voice name prefix -> language of the text that voice's minted utterances read.
# `casual`, `cheerful` and `neutral` are Voxtral's English voices.
LANGUAGES = {
    "fr": "French", "de": "German", "es": "Spanish", "it": "Italian", "pt": "Portuguese",
    "nl": "Dutch", "ar": "Arabic", "hi": "Hindi", "casual": "English", "cheerful": "English",
    "neutral": "English", "en": "English",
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
    # A Track D drop (longform_qc --drop) holds only `listen_excerpts` rows: the head
    # and tail of one ~120 s take per voice. Those need a different item builder
    # (no source/target voices, the expected text comes from the stage dir).
    if rows and all(row["role"] == "listen_excerpts" for row in rows):
        return build_long_items(set_dir=set_dir, rows=rows)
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


def build_long_items(*, set_dir: Path, rows: list[dict]) -> list[dict]:
    """Items for a Track D listening drop: ONE item per take, holding both its ends.

    Each take is a ~120 s reading of passage `p01`, and the drop box holds two 25 s
    excerpts of it, its head and its tail. They used to be two separate items asking
    the same questions, which read as "rate these two identical clips twice". So the
    head and tail of one voice are merged into one item: the page plays the head
    first and asks about the voice itself, then plays the tail further down and asks
    how it compares with the start, which is the question a long take exists to
    answer (does the voice hold up for two minutes?).

    The page also shows the whole passage and the judge transcript of the whole take,
    both read from the stage directory the excerpts came from
    (`<stage>/listen_excerpts/<wav>`, so the stage is the source's grandparent).

    Parameters
    ----------
    set_dir : Path
        The drop box, named `voxtral_LONG_<lang>` (the language code is read from it).
    rows : list of dict
        Its index.csv rows (all of role `listen_excerpts`, one per excerpt).

    Returns
    -------
    list of dict
        One entry per voice, in the drop's play order (the rank of its first excerpt).
        `file` is the head (or the only excerpt when one end is missing) and
        `end_file` the tail (None when missing).

    Examples
    --------
    Rows `.../LONG_fr/listen_excerpts/fr_male__p01__head.wav` and `...__tail.wav` give
    one item `{"key": "listen_excerpts/fr_male__p01", "voice": "fr_male",
    "file": "<head wav>", "end_file": "<tail wav>", "expected": "<p01 passage>",
    "heard": "<judge transcript of the whole take>", ...}`.
    """
    code = set_dir.name.rsplit("_", 1)[-1]
    language = LANGUAGES.get(code, "unknown")
    # Per stage dir: (p01 passage, merged ledger). Every row of one box normally shares
    # one stage dir, but nothing forces it, so cache by dir rather than assume.
    stage_cache: dict[Path, tuple[str, dict]] = {}

    def stage_info(stage_dir: Path) -> tuple[str, dict]:
        if stage_dir not in stage_cache:
            sentences = json.loads((stage_dir / "sentences.json").read_text(encoding="utf-8"))
            passage = next((s["text"] for s in sentences if s["sid"] == "p01"), "")
            # read_ledger reads the module global at call time, so point it at this
            # stage first (the server is single-threaded until serve_forever).
            sweep.STAGE_DIR = stage_dir
            stage_cache[stage_dir] = (passage, sweep.read_ledger())
        return stage_cache[stage_dir]

    # Group the excerpts by voice, keeping the drop order: dicts keep insertion order,
    # and rows are visited by rank, so a voice sits where its first excerpt was ranked.
    by_voice: dict[str, dict[str, dict]] = {}
    for row in sorted(rows, key=lambda r: int(r["rank"])):
        by_voice.setdefault(row["voice"], {})[row["part"]] = row

    items = []
    for voice, parts in by_voice.items():
        head, tail = parts.get("head"), parts.get("tail")
        first = head or tail  # a box always has at least one excerpt per listed voice
        passage, ledger = stage_info(Path(first["source"]).parent.parent)
        # The key drops the `__head` / `__tail` suffix: it names the take, not a clip.
        stem = re.sub(r"__(head|tail)$", "", Path(first["source"]).stem)
        items.append(
            {
                "key": f"{first['role']}/{stem}",
                "file": first["file"],
                "file_label": "Start of the take (first 25 s)" if head else "End of the take (last 25 s)",
                "end_file": tail["file"] if head and tail else None,
                "end_label": "End of the take (last 25 s)",
                "rank": int(first["rank"]),
                "group": int(first["group"]),
                "role": first["role"],
                "title": f"{voice}, one ~120 s take",
                "gain_db": float(first["gain_db"]),
                "lufs": float(first["lufs"]),
                "capped": first["capped"] == "True",
                "language": language,
                "understood": language in UNDERSTOOD,
                "expected": passage,
                "expected_label": "Passage the whole take reads (you hear its first and last 25 s):",
                "heard": ledger.get((voice, "p01"), {}).get("transcript", ""),
                "heard_label": "Judge transcript of the whole ~120 s take:",
                "cer": None,
                "compare": [],
                "who": [],
                "voice": voice,
                "wer": float(first["wer"]) if first.get("wer") else None,
                "drift": float(first["drift"]) if first.get("drift") else None,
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
 h2.part{font-size:1em;margin:18px 0 2px;padding-top:10px;border-top:2px solid #2b6cb0;color:#9cf}
</style></head><body>
<div class="progress"><div id="bar"></div></div>
<div class="meta" id="count"></div>
<h1 id="title"></h1>
<div id="badges"></div>
<h2 class="part hidden" id="part1"></h2>
<div class="row"><div class="meta">Now playing: <b id="playing">this clip</b></div><label><input type="checkbox" id="autoplay"> Autoplay on next</label></div>
<audio id="player" controls preload="auto"></audio>
<div id="compare"></div>
<button id="showtext">Show text</button>
<div id="text" class="text hidden"></div>
<div id="questions"></div>
<!-- Long takes only: the second end of the same take, below the first one's questions, so the
     page reads top to bottom as "listen to the start, judge it, scroll, listen to the end,
     say what changed, then decide on the voice". -->
<div id="endpart" class="hidden">
 <h2 class="part" id="part2"></h2>
 <audio id="player2" controls preload="none"></audio>
 <div id="q_end"></div>
</div>
<div id="overall" class="hidden"><h2 class="part">Overall verdict on this voice</h2><div id="q_overall"></div></div>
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
// Long takes (Track D) are one item per take: the start of the ~120 s take first (QL_START),
// then its end below (QL_END, asked as a comparison with the start, so the same questions are
// never asked twice about two excerpts of one voice), then the verdict on the voice (QL_ALL).
// The automatic gates already checked the words, so the ear is spent on naturalness and on
// whether the voice holds up over the take.
const QL_START = [
 {id:"intel", label:"Intelligibility", opts:["Every word clear","A few words lost","Mostly lost","Unintelligible","Can't judge (language)"]},
 {id:"natural", label:"Naturalness", opts:["Natural","Slightly synthetic","Clearly synthetic","Robotic / broken"]},
 {id:"quality", label:"Sound quality", opts:["Clean","Minor artifacts","Strong artifacts","Broken / noise"]},
 {id:"artifacts", label:"Problems heard (several allowed)", multi:true, opts:["Hiss / noise","Metallic / buzzy","Muffled","Clicks / glitches","Voice wobbles","Odd pitch","Odd speed / rhythm","Too quiet / too loud","Mumbling / skipped words","Looping / repeats","Mispronunciations","Accent off for the language"]},
];
const QL_END = [
 {id:"same_voice", label:"Still the same voice as at the start?", opts:["Same voice","Slight drift","Clearly changed"]},
 {id:"end_quality", label:"Quality compared with the start", opts:["Better","Same","Worse"]},
 {id:"changes", label:"What changed? (several allowed)", multi:true, opts:["Timbre","Pitch","Pace","Accent","Volume","More artifacts","Looping / repeats","Mumbling / skipped words","Nothing"]},
];
const QL_ALL = [
 {id:"gender", label:"Perceived voice", opts:["Female","Male","Ambiguous"]},
 {id:"keep", label:"Keep this voice for dataset generation?", opts:["Yes","Maybe","No"]},
];
let items=[], ratings={}, i=0;
const $=id=>document.getElementById(id);
async function load(){
  const r=await fetch("api/items"); const j=await r.json(); items=j.items; ratings=j.ratings;
  const h=parseInt(location.hash.slice(1)); i = isNaN(h) ? firstUnrated(0) : Math.min(Math.max(h-1,0),items.length-1);
  show();
}
function rated(it){const r=ratings[it.key]; return r && (r.intel||r.usable||r.keep||r.flag);}
function firstUnrated(from){for(let k=from;k<items.length;k++) if(!rated(items[k])) return k; for(let k=0;k<from;k++) if(!rated(items[k])) return k; return from;}
function cur(){return ratings[items[i].key] || (ratings[items[i].key]={});}
function save(){
  const it=items[i], body={key:it.key, file:it.file, answers:cur()};
  fetch("api/rate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)})
   .then(r=>{$("saved").textContent = r.ok ? "saved "+new Date().toLocaleTimeString() : "SAVE FAILED";});
  bar();
}
function bar(){const n=items.filter(rated).length; $("bar").style.width=(100*n/items.length)+"%"; $("count").textContent=`${items[i].role==="listen_excerpts"?"take":"clip"} ${i+1} / ${items.length}  ·  ${n} rated  ·  ${items[i].set ? items[i].set+" · " : ""}group c${String(items[i].group).padStart(2,"0")}`;}
function show(){
  const it=items[i], r=cur(); location.hash=i+1;
  $("title").textContent=it.title;
  let b=`<span class="badge">${it.role}</span><span class="badge ${it.understood?"":"bad"}">${it.language}${it.understood?"":" (you may not understand it)"}</span>`;
  const g=it.gain_db; b+=`<span class="badge ${g>12?"warn":""}">gain ${g>=0?"+":""}${g.toFixed(1)} dB (was ${it.lufs.toFixed(0)} LUFS)</span>`;
  if(it.capped) b+=`<span class="badge">capped, plays quieter</span>`;
  // Long-take badges: the take's judge WER (gate 0.2) and longform_qc's `drift`, which is the
  // CAM++ cosine SIMILARITY of the take's two ends: high = same speaker, orange below its gate
  // of 0.45 (a shortlisted take normally sits well above it).
  if(it.wer!=null) b+=`<span class="badge ${it.wer>0.2?"warn":""}">take WER ${(100*it.wer).toFixed(1)}%</span>`;
  if(it.drift!=null) b+=`<span class="badge ${it.drift<0.45?"warn":""}">start/end similarity ${it.drift.toFixed(2)}</span>`;
  $("badges").innerHTML=b;
  play(it.file, it.file_label||"this clip", $("autoplay").checked);
  $("compare").innerHTML=""; for(const c of it.compare){const x=document.createElement("button"); x.className="cmp"; x.textContent="▶ "+c.label; x.onclick=()=>play(c.file, c.label); $("compare").appendChild(x);}
  if(it.compare.length){const x=document.createElement("button"); x.className="cmp"; x.textContent="▶ back to this clip"; x.onclick=()=>play(it.file, "this clip"); $("compare").appendChild(x);}
  $("text").classList.add("hidden"); $("showtext").textContent="Show text";
  let t=""; if(it.expected) t+=`<div class="meta">${esc(it.expected_label||"Should say (ultra on the untouched source):")}</div><div>${esc(it.expected)}</div><br>`;
  t+=`<div class="meta">${esc(it.heard_label||"Ultra heard in this clip")}${it.cer!=null?` (CER ${(100*it.cer).toFixed(0)}%)`:""}:</div><div>${esc(it.heard||"(nothing)")}</div>`;
  $("text").innerHTML=t;
  const long = it.role==="listen_excerpts";
  $("part1").classList.toggle("hidden", !long); $("part1").textContent = long ? "1. "+(it.file_label||"Start of the take") : "";
  renderQs($("questions"), long ? QL_START : Q, it, r);
  const hasEnd = long && !!it.end_file;
  $("endpart").classList.toggle("hidden", !hasEnd); $("overall").classList.toggle("hidden", !long);
  $("player2").pause();
  if(hasEnd){ $("part2").textContent="2. "+(it.end_label||"End of the take")+", compare with the start"; $("player2").src="audio/"+encodeURIComponent(it.end_file); }
  else $("player2").removeAttribute("src");
  renderQs($("q_end"), hasEnd ? QL_END : [], it, r);
  renderQs($("q_overall"), long ? QL_ALL : [], it, r);
  $("flag").className=r.flag?"on":""; $("note").value=r.note||""; $("saved").textContent=""; bar();
}
// One fieldset of buttons per question; a multi question toggles a list, a single one a value
// (tapping the chosen answer again clears it). Shared by every question block of the page.
function renderQs(container, list, it, r){
  container.innerHTML="";
  for(const q of list){
    const opts = q.id==="who" ? it.who : q.opts; if(!opts || !opts.length) continue;
    const f=document.createElement("fieldset"); f.innerHTML=`<legend>${q.label}</legend>`;
    const paint=()=>[...f.querySelectorAll("button")].forEach(y=>{ y.className = (q.multi ? (r[q.id]||[]).includes(y.textContent) : r[q.id]===y.textContent) ? "on" : "";});
    for(const o of opts){
      const x=document.createElement("button"); x.textContent=o;
      x.onclick=()=>{ if(q.multi){const s=new Set(r[q.id]||[]); s.has(o)?s.delete(o):s.add(o); r[q.id]=[...s];} else {r[q.id]= r[q.id]===o?null:o;} paint(); save(); };
      f.appendChild(x);
    }
    paint(); container.appendChild(f);
  }
}
// Only one of the two players sounds at a time: starting one pauses the other.
$("player").onplay=()=>$("player2").pause();
$("player2").onplay=()=>$("player").pause();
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


class AudioHandler(BaseHTTPRequestHandler):
    """Request handler basics shared by the rating pages (this one and drift_calibrate.py)."""

    def log_message(self, format: str, *args) -> None:  # noqa: A002 (stdlib signature)
        logger.debug(f"{self.address_string()} {format % args}")

    def send_bytes(self, body: bytes, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def send_ranged(self, data: bytes, content_type: str) -> None:
        """Send `data` honouring an HTTP Range header (iOS Safari plays no media without it)."""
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
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self.wfile.write(data[start : end + 1])


def make_handler(*, set_by_name: dict[str, Path], items: list[dict], store: Store):
    """Build the request handler class bound to the served sets and one ratings file.

    Every item's `file` (and its compare buttons' and `end_file`) is `<set name>/<wav name>`,
    so `/audio/<set name>/<wav name>` resolves through `set_by_name` without ever
    putting an absolute path in the page.
    """
    files = (
        {item["file"] for item in items}
        | {c["file"] for item in items for c in item["compare"]}
        | {item["end_file"] for item in items if item.get("end_file")}
    )

    class Handler(AudioHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib name)
            path = unquote(self.path.split("?")[0])
            if path in ("/", "/index.html"):
                self.send_bytes(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/api/items":
                body = json.dumps({"items": items, "ratings": store.data}, ensure_ascii=False).encode()
                self.send_bytes(body, "application/json")
            elif path.startswith("/audio/") and path[len("/audio/"):] in files:
                # Only names from the indexes are served, so no path can escape a set dir.
                set_name, wav_name = path[len("/audio/"):].split("/", 1)
                self.send_ranged((set_by_name[set_name] / wav_name).read_bytes(), "audio/wav")
            else:
                self.send_bytes(b"not found", "text/plain", HTTPStatus.NOT_FOUND)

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
@click.option("--set", "set_dirs", required=True, multiple=True, type=click.Path(exists=True, file_okay=False, path_type=Path), help="Drop directory (phone_drop.py or longform_qc --drop output). Repeat to serve several sets on one page.")
@click.option("--hyps", default=None, type=click.Path(exists=True, dir_okay=False, path_type=Path), help="Transcript jsonl ({audio, hyp}) from transcribe_onnx.py. Needed for C1 sets; long-take sets read the judge transcript from their ledger.")
@click.option("--ratings", required=True, type=click.Path(dir_okay=False, path_type=Path), help="JSON file the answers are saved to (created if missing).")
@click.option("--host", default="100.64.0.2", show_default=True, help="Bind address (default: the tailnet IP of attila.hsnet.olicorne.org).")
@click.option("--port", default=8792, show_default=True)
def main(*, set_dirs: tuple[Path, ...], hyps: Path | None, ratings: Path, host: str, port: int) -> None:
    """Serve the rating page for one or several audition sets."""
    transcripts = {}
    if hyps is not None:
        for line in hyps.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            transcripts[str(Path(row["audio"]).resolve())] = row["hyp"]
    set_by_name = {set_dir.name: set_dir for set_dir in set_dirs}
    if len(set_by_name) != len(set_dirs):
        raise click.BadParameter("two --set directories share a name; the page addresses sets by name")
    items = []
    for set_name, set_dir in set_by_name.items():
        for item in build_items(set_dir, transcripts):
            # File names are namespaced by set so the audio route can find the dir.
            item["file"] = f"{set_name}/{item['file']}"
            for button in item["compare"]:
                button["file"] = f"{set_name}/{button['file']}"
            if item.get("end_file"):
                item["end_file"] = f"{set_name}/{item['end_file']}"
            # Keys stay `<role>/<stem>` for a single set, which keeps the C1 ratings
            # file readable; several sets could collide (same voice in two runs), so
            # those keys carry the set name.
            if len(set_by_name) > 1:
                item["key"] = f"{set_name}/{item['key']}"
            item["set"] = set_name
            items.append(item)
    missing = sum(1 for item in items if not item["heard"])
    if missing:
        logger.warning(f"{missing} clips have no transcript")
    store = Store(ratings)
    logger.info(f"{len(items)} clips from {len(set_by_name)} set(s), {len(store.data)} already rated, answers -> {ratings}")
    server = ThreadingHTTPServer((host, port), make_handler(set_by_name=set_by_name, items=items, store=store))
    logger.success(f"serving on http://{host}:{port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
