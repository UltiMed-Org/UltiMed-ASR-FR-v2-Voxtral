#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru"]
# ///
"""Phone-friendly page to listen to the release samples of the voices built on one donor.

Written with Claude Code. Use case: two hybrids sharing ar_male's acoustics (French
Julien `h_frf_arm`, Spanish Pablo `h_esf_arm`) sounded clearly less natural by ear, and
UTMOS22 puts the ar_male hybrids at the bottom of the release; this page lets the owner
check the others side by side with their neighbours before flagging them in
`listening_notes.json`.

For every language holding a voice built on ``--donor`` (its acoustic donor, the
``sounds_like`` field of voices.json), the page shows that voice first, then the Mistral
voices of the language and its best ranked other derived voices, each with its 3 sample
mp3s and the UTMOS22 of each sample. The donor's own samples come first as the reference.
Each voice has three verdict buttons (natural / so-so / unnatural) and a free note; the
verdicts go to ``--verdicts`` (a JSON file, voice release id -> {"verdict", "note"}) so the
next build can turn them into listening notes.

    uv run voxtral/release/listen_voices.py                 # ar_male, port 8791
    uv run voxtral/release/listen_voices.py --donor de_male --port 8792

The server binds 0.0.0.0 so the phone reaches it over the tailnet; it serves only the
generated page, the sample mp3s of the release folder and the verdict endpoint.
"""

from __future__ import annotations

import csv
import html
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import click
from loguru import logger

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
# Same location build_release.py writes to: next to this repo's checkout.
DEFAULT_RELEASE = REPO_ROOT.parent / "Voxtral-4B-TTS-2603-extra-voices"
DEFAULT_VERDICTS = REPO_ROOT / "cache" / "release_ignore_backups" / "listening_verdicts.json"
VERDICTS = ("natural", "so-so", "unnatural")
LANG_NAMES = {"fr": "Français", "en": "English", "de": "Deutsch", "es": "Español", "it": "Italiano",
              "nl": "Nederlands", "pt": "Português", "ar": "Arabic", "hi": "Hindi"}


def pick_groups(*, voices: dict, donor: str, others: int) -> list[tuple[str, list[str]]]:
    """Release ids to show, grouped by language, donor reference first.

    Parameters
    ----------
    voices : dict
        voices.json of the release, release id -> metadata.
    donor : str
        Mistral voice whose acoustics the suspect voices share, e.g. "ar_male".
    others : int
        Best ranked derived voices of the language shown next to the suspects, besides
        every Mistral voice of that language.

    Returns
    -------
    list[tuple[str, list[str]]]
        ``[("ar", ["ar_male"]), ("fr", ["fr_julien", "fr_female", "fr_male", "fr_claire", ...]), ...]``.
    """
    groups = [(voices[donor]["lang"], [donor])] if donor in voices else []
    by_lang: dict[str, list[str]] = {}
    for rid, meta in voices.items():
        by_lang.setdefault(meta["lang"], []).append(rid)
    for lang in LANG_NAMES:
        ids = by_lang.get(lang, [])
        suspects = [rid for rid in ids if not voices[rid]["shipped"] and voices[rid].get("sounds_like") == donor]
        if not suspects:
            continue
        shipped = [rid for rid in ids if voices[rid]["shipped"] and rid != donor]
        derived = sorted((rid for rid in ids if not voices[rid]["shipped"] and rid not in suspects),
                         key=lambda rid: voices[rid]["rank"] or 999)[:others]
        groups.append((lang, suspects + shipped + derived))
    return groups


def render_page(*, voices: dict, groups: list[tuple[str, list[str]]], utmos: dict[str, str],
                donor: str, verdicts: dict) -> str:
    """The whole page as one HTML string (no external assets, mp3s loaded on play only)."""
    def card(rid: str) -> str:
        meta = voices[rid]
        files = sorted(name for name in utmos if Path(name).name.startswith(f"{rid}_"))
        tag = ("Mistral" if meta["shipped"] else
               f"rank {meta['rank']} - reads like {meta.get('reads_like')}, sounds like {meta.get('sounds_like')}")
        suspect = (not meta["shipped"]) and meta.get("sounds_like") == donor
        players = "".join(
            f'<div class="s"><audio controls preload="none" src="/{html.escape(name)}"></audio>'
            f'<span>U {html.escape(utmos[name])}</span></div>' for name in files)
        saved = verdicts.get(rid, {})
        buttons = "".join(
            f'<button data-v="{v}" class="{"on" if saved.get("verdict") == v else ""}">{v}</button>' for v in VERDICTS)
        return (f'<div class="card{" sus" if suspect else ""}" data-id="{rid}">'
                f'<h3>{html.escape(meta["name"])} <code>{rid}</code></h3><p class="tag">{html.escape(tag)}</p>'
                f'{players}<div class="b">{buttons}</div>'
                f'<input placeholder="note" value="{html.escape(saved.get("note", ""))}"></div>')

    sections = "".join(f'<h2>{LANG_NAMES.get(lang, lang)}</h2>' + "".join(card(rid) for rid in ids)
                       for lang, ids in groups)
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Voix {donor}</title>
<style>
body{{background:#111;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:12px;max-width:700px;margin:auto}}
h2{{color:#9cf;margin:24px 0 8px}} h3{{margin:0 0 4px;font-size:16px}} code{{color:#999;font-size:12px}}
.card{{background:#1c1c1c;border-radius:10px;padding:10px;margin:8px 0;border-left:4px solid #333}}
.card.sus{{border-left-color:#e94}} .tag{{color:#999;font-size:12px;margin:0 0 6px}}
.s{{display:flex;align-items:center;gap:8px;margin:4px 0}} audio{{flex:1;height:36px}} .s span{{font-size:12px;color:#aaa;width:52px}}
.b{{display:flex;gap:6px;margin-top:6px}} button{{flex:1;padding:9px;border-radius:8px;border:1px solid #444;background:#222;color:#ddd}}
button.on{{background:#2a5;border-color:#2a5;color:#fff}} input{{width:100%;box-sizing:border-box;margin-top:6px;padding:8px;
background:#222;color:#ddd;border:1px solid #444;border-radius:8px}}
</style></head><body>
<h1 style="font-size:19px">Voix au timbre de {donor}</h1>
<p style="color:#aaa;font-size:13px">Bord orange = voix construite sur l'acoustique de {donor}, comparée aux voix Mistral et aux
meilleures autres voix de sa langue. U = score UTMOS22 du sample. Un audio en coupe un autre; à la fin d'un sample le suivant
de la même voix démarre.</p>
{sections}
<script>
const audios=[...document.querySelectorAll('audio')];
audios.forEach((a,i)=>{{
  a.addEventListener('play',()=>audios.forEach(o=>{{if(o!==a)o.pause()}}));
  a.addEventListener('ended',()=>{{const n=audios[i+1];if(n&&n.closest('.card')===a.closest('.card'))n.play()}});
}});
function save(card){{
  const on=card.querySelector('button.on');
  fetch('/verdict',{{method:'POST',headers:{{'Content-Type':'application/json'}},
    body:JSON.stringify({{id:card.dataset.id,verdict:on?on.dataset.v:'',note:card.querySelector('input').value}})}});
}}
document.querySelectorAll('.card').forEach(card=>{{
  card.querySelectorAll('button').forEach(b=>b.onclick=()=>{{
    const was=b.classList.contains('on');card.querySelectorAll('button').forEach(o=>o.classList.remove('on'));
    if(!was)b.classList.add('on');save(card)}});
  card.querySelector('input').addEventListener('change',()=>save(card));
}});
</script></body></html>"""


@click.command()
@click.option("--release-dir", type=click.Path(path_type=Path, exists=True, file_okay=False),
              default=str(DEFAULT_RELEASE), show_default=True, help="Release folder (voices.json, samples/).")
@click.option("--donor", default="ar_male", show_default=True, help="Acoustic donor whose hybrids are shown.")
@click.option("--others", default=3, show_default=True, help="Best ranked other derived voices shown per language.")
@click.option("--verdicts", "verdicts_path", type=click.Path(path_type=Path, dir_okay=False),
              default=str(DEFAULT_VERDICTS), show_default=True, help="Where the verdict buttons write.")
@click.option("--port", default=8791, show_default=True)
def main(release_dir: Path, donor: str, others: int, verdicts_path: Path, port: int) -> None:
    """Serve the listening page, see the module docstring."""
    voices = json.loads((release_dir / "voices.json").read_text())
    with open(release_dir / "samples" / "metadata.csv", encoding="utf-8") as f:
        utmos = {row["file_name"]: row["utmos"] for row in csv.DictReader(f)}
    groups = pick_groups(voices=voices, donor=donor, others=others)
    verdicts = json.loads(verdicts_path.read_text()) if verdicts_path.is_file() else {}
    lock = threading.Lock()
    samples_root = (release_dir / "samples").resolve()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                body = render_page(voices=voices, groups=groups, utmos=utmos, donor=donor,
                                   verdicts=verdicts).encode()
                return self.reply(body=body, kind="text/html; charset=utf-8")
            # Only mp3s under samples/ are served; resolve() then the prefix check blocks `..`.
            target = (release_dir / self.path.lstrip("/")).resolve()
            if target.suffix != ".mp3" or samples_root not in target.parents or not target.is_file():
                return self.send_error(404)
            self.reply(body=target.read_bytes(), kind="audio/mpeg")

        def do_POST(self) -> None:
            if self.path != "/verdict":
                return self.send_error(404)
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if data.get("id") not in voices:
                return self.send_error(400)
            with lock:
                verdicts[data["id"]] = {"verdict": data.get("verdict", ""), "note": data.get("note", "")}
                verdicts_path.parent.mkdir(parents=True, exist_ok=True)
                verdicts_path.write_text(json.dumps(verdicts, indent=1, ensure_ascii=False) + "\n")
            logger.info(f"{data['id']}: {verdicts[data['id']]}")
            self.reply(body=b"ok", kind="text/plain")

        def reply(self, *, body: bytes, kind: str) -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args) -> None:  # silence the per-request lines
            pass

    shown = sum(len(ids) for _, ids in groups)
    logger.info(f"{shown} voices in {len(groups)} groups, verdicts -> {verdicts_path}")
    logger.info(f"serving on http://0.0.0.0:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()
