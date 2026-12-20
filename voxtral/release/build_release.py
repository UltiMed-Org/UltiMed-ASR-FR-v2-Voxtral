#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "librosa", "soundfile", "numpy", "tqdm"]
# ///
"""Assemble the Hugging Face release folder of Voxtral-4B-TTS-2603 with the UltiMed voices.

Written with Claude Code. Run it from anywhere:

    uv run voxtral/release/build_release.py            # build or refresh the folder
    uv run voxtral/release/build_release.py --dry-run  # print the ranked tables only

What it reads (all produced by the Track D long-take QC, see `voxtral/cloning/longform_qc.py`):

- `cache/cloning/LONG_<lang>/tiers.json`: per voice, how many of the 13 long paragraphs
  passed the QC gates, judged on the whole take and on its first 60 s, e.g.
  `{"h_frf_arm": {"whole": [13, 13], "60s": [13, 13]}}`.
- `cache/cloning/LONG_<lang>/longform_qc.jsonl` and `longform_qc_60s.jsonl`: one row per
  take with its WER / CER, CAM++ head-vs-tail drift, failed gates, duration and word count.
- `cache/cloning/LONG_<lang>/wav/<voice>/pNN.wav`: the takes themselves (sample source).
- `cache/cloning/GRID/pool.json` and `GRID/pt/<voice>.pt`: recipe and embedding of every
  derived voice (hybrids `h_<semantic>_<acoustic>`, mixes `x_<a>_<b>_<c>`).
- `cache/cloning/backup/{params,tekken}.json`: the pristine configs of the HF snapshot,
  holding only the 20 voices Mistral shipped (plus `n_decoding_steps: 16`, see below).
- `voxtral/release/voice_names.json`: the display name of each kept derived voice.

What it writes, into `cache/release_ignore_backups/<repo name>/` (one folder ready for
`hf upload --private`):

    consolidated.safetensors   hardlink of the snapshot's weights (copy if cross-device)
    params.json, tekken.json   the shipped configs plus every kept voice registered
    voice_embedding/*.pt       the 20 shipped voices + the kept derived ones
    voices.json                per-voice metadata (language, rank, donors, pass rates, pace)
    samples/<lang>/<id>_<k>.mp3, samples/metadata.csv
    server/                    Dockerfile, entrypoint, fork patches, compose, client
    README.md                  the model card, rendered from MODEL_CARD.md
    .gitattributes             LFS rules

Selection rule (user decision): a derived voice is kept when ALL 13 of its long takes pass
the gates on their first 60 s. Ranking within a language: whole-take pass rate (how far
past 60 s the voice holds), then median WER of the 60 s prefixes. Arabic and Hindi keep
only Mistral's default voices, because the derivation technique did not produce usable
voices there (user decision).

`n_decoding_steps: 16` in params.json: upstream ships no such key and vllm-omni then falls
back to 7 Euler steps; this repo's entrypoint injects 16 and every QC take was made at 16
(with cfg_alpha 2.0), so the release keeps 16 to reproduce what was measured.
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing
import os
import shutil
import statistics
import subprocess
import sys
import unicodedata
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from pathlib import Path

import click
from loguru import logger
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
VOXTRAL_DIR = HERE.parent
REPO_ROOT = VOXTRAL_DIR.parent
CLONING_CACHE = REPO_ROOT / "cache" / "cloning"

# voices_tool owns the three-file voice registration rules (the .pt, params.json's
# {name: index}, tekken.json's {name: N}); importing it keeps those rules in one place.
sys.path.insert(0, str(VOXTRAL_DIR / "cloning"))
import voices_tool  # noqa: E402

DEFAULT_REPO_ID = "UltiMed-Org/Voxtral-4B-TTS-2603-UltiMed-voices"
# Order of the language sections in the card: French first (UltiMed's language), then
# by number of kept voices, then the two languages where only the defaults ship.
LANGS = ["fr", "en", "de", "es", "it", "nl", "pt", "ar", "hi"]
LANG_NAMES = {"fr": "French", "en": "English", "de": "German", "es": "Spanish",
              "it": "Italian", "nl": "Dutch", "pt": "Portuguese (Brazil)",
              "ar": "Arabic", "hi": "Hindi"}
DEFAULT_ONLY = {"ar", "hi"}
# Long paragraphs per voice in the QC; "all pass at 60 s" means this many of this many.
REQUIRED_PASSES = 13
SAMPLES_PER_VOICE = 3
SAMPLE_SECONDS = 60.0
FADE_SECONDS = 0.5
# Mono 64 kbps mp3: about 0.5 MB per 60 s sample, so 3 x ~90 voices stay near 140 MB,
# and every browser plays mp3 in an <audio> tag.
MP3_BITRATE = "64k"
# Pitch is measured on this many seconds of one clean take, enough for a stable median.
F0_SECONDS = 30.0


@dataclass
class Voice:
    """One voice of the release, kept or listed for comparison."""

    release_id: str
    internal_id: str
    lang: str
    name: str
    shipped: bool
    kept: bool
    rank: int = 0
    kind: str = "shipped"
    parents: list[str] = field(default_factory=list)
    weights: list[float] = field(default_factory=list)
    sounds_like: str = ""
    reads_like: str = ""
    pass_60s: list[int] = field(default_factory=list)
    pass_whole: list[int] = field(default_factory=list)
    metric: str = "wer"
    median_error_60s: float = float("nan")
    median_drift_60s: float = float("nan")
    words_per_second: float = float("nan")
    f0_hz: float = float("nan")
    sample_sids: list[str] = field(default_factory=list)


def shipped_lang(voice: str) -> str:
    """Language of a Mistral voice: its prefix, or English for neutral/casual/cheerful."""
    prefix = voice.split("_")[0]
    return prefix if prefix in LANG_NAMES else "en"


def slug(name: str) -> str:
    """Release-id form of a display name: `Élodie` -> `elodie`, `Lucía` -> `lucia`."""
    ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return "".join(char for char in ascii_name.lower() if char.isalnum())


def read_jsonl(path: Path) -> list[dict]:
    """Rows of a JSONL file (the QC files contain NaN, which json accepts)."""
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def error_of(row: dict) -> float:
    """The row's content error in its own metric (WER, or CER for ar / hi)."""
    return row[row.get("metric", "wer")]


def median_or_nan(values: list[float]) -> float:
    """Median ignoring NaN, NaN when nothing is left."""
    values = [value for value in values if value == value]
    return statistics.median(values) if values else float("nan")


def collect_language(*, lang: str, pool: dict, names: dict) -> list[Voice]:
    """Select, describe and rank the voices of one language from its LONG run.

    Parameters
    ----------
    lang : str
        Two-letter language code.
    pool : dict
        `GRID/pool.json` entries keyed by voice name.
    names : dict
        `voice_names.json`, internal id -> display name.

    Returns
    -------
    list[Voice]
        Kept voices first in rank order, then the shipped voices that did not pass the
        rule (shown in the card for comparison, never ranked).
    """
    from longform_qc import acoustic_donor, semantic_donor  # same donor rules as the QC

    run = CLONING_CACHE / f"LONG_{lang}"
    rates = json.loads((run / "tiers.json").read_text())["rates"]
    whole_rows: dict[str, list[dict]] = {}
    for row in read_jsonl(run / "longform_qc.jsonl"):
        whole_rows.setdefault(row["voice"], []).append(row)
    prefix_rows: dict[str, list[dict]] = {}
    for row in read_jsonl(run / "longform_qc_60s.jsonl"):
        prefix_rows.setdefault(row["voice"], []).append(row)

    voices = []
    for internal, rate in rates.items():
        shipped = internal not in pool
        passed, scored = rate["60s"]
        all_pass = scored >= REQUIRED_PASSES and passed == scored
        kept = shipped if lang in DEFAULT_ONLY else all_pass
        if not kept and not shipped:
            continue
        if shipped:
            name, release_id = internal, internal
        else:
            if internal not in names:
                raise SystemExit(f"{internal} ({lang}) is kept but has no name in voice_names.json")
            name, release_id = names[internal], f"{lang}_{slug(names[internal])}"
        entry = pool.get(internal)
        prefix = prefix_rows.get(internal, [])
        clean_whole = [row for row in whole_rows.get(internal, []) if not row["failed"]]
        voice = Voice(
            release_id=release_id, internal_id=internal, lang=lang, name=name,
            shipped=shipped, kept=kept,
            kind=entry["kind"] if entry else "shipped",
            parents=list(entry["parents"]) if entry else [],
            weights=list(entry.get("weights") or []) if entry else [],
            sounds_like=acoustic_donor(entry, internal), reads_like=semantic_donor(entry, internal),
            pass_60s=list(rate["60s"]), pass_whole=list(rate["whole"]),
            metric=prefix[0].get("metric", "wer") if prefix else "wer",
            median_error_60s=median_or_nan([error_of(row) for row in prefix]),
            median_drift_60s=median_or_nan([row["drift"] for row in prefix]),
            # Pace from the clean whole takes: the reroll client compares a take's length
            # to words / this rate, so it must be the voice's pace on long passages.
            words_per_second=median_or_nan([row["words"] / row["seconds"] for row in clean_whole
                                            if row["seconds"] > 0]),
        )
        # Samples: the cleanest 60 s prefixes, preferring takes that also held to the end,
        # e.g. p04 (passes whole, WER 0.6 pct) before p09 (passes only at 60 s, WER 0.3).
        failed_whole = {row["sid"]: bool(row["failed"]) for row in whole_rows.get(internal, [])}
        ordered = sorted(prefix, key=lambda row: (bool(row["failed"]), failed_whole.get(row["sid"], True),
                                                  error_of(row), row["sid"]))
        voice.sample_sids = [row["sid"] for row in ordered
                             if (run / "wav" / internal / f"{row['sid']}.wav").is_file()][:SAMPLES_PER_VOICE]
        voices.append(voice)

    def whole_rate(voice: Voice) -> float:
        passed, scored = voice.pass_whole
        return passed / scored if scored else 0.0

    kept = sorted((v for v in voices if v.kept),
                  key=lambda v: (-whole_rate(v), v.median_error_60s, v.internal_id))
    for rank, voice in enumerate(kept, start=1):
        voice.rank = rank
    others = sorted((v for v in voices if not v.kept), key=lambda v: v.internal_id)
    return kept + others


def f0_of(wav: str) -> float:
    """Median F0 in Hz of the voiced frames in the first F0_SECONDS of a take (pyin)."""
    import librosa
    import numpy as np

    audio, sr = librosa.load(wav, sr=16000, mono=True, duration=F0_SECONDS)
    f0, voiced, _ = librosa.pyin(audio, fmin=60, fmax=400, sr=sr, frame_length=1024)
    voiced_f0 = f0[voiced & ~np.isnan(f0)]
    return float(np.median(voiced_f0)) if voiced_f0.size else float("nan")


def fill_f0(*, voices: list[Voice], cache_path: Path) -> None:
    """Set every voice's median pitch, from a JSON cache keyed `<lang>/<voice>/<sid>`.

    pyin costs a few seconds per take, so it runs once per take ever, in parallel, and the
    cache survives rebuilds of the release folder (it sits next to it, not inside it).
    """
    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    todo = {}
    for voice in voices:
        if not voice.sample_sids:
            continue
        key = f"{voice.lang}/{voice.internal_id}/{voice.sample_sids[0]}"
        if key not in cache:
            todo[key] = str(CLONING_CACHE / f"LONG_{voice.lang}" / "wav" / voice.internal_id
                            / f"{voice.sample_sids[0]}.wav")
    if todo:
        logger.info(f"pitch of {len(todo)} takes (pyin, cached in {cache_path.name})")
        # "spawn", not Linux's default fork: forked workers died at once (BrokenProcessPool)
        # here while the same pool works in a bare script, so something imported earlier
        # (longform_qc and its dependencies) leaves state a fork cannot inherit safely.
        # Spawned workers start clean and import only what f0_of needs. 8 workers keep
        # numba's JIT warm-up (about 20 s each) and memory (about 400 MB each) modest.
        # The cache is saved after each result so a crash loses nothing already computed.
        with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 1),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(f0_of, wav): key for key, wav in todo.items()}
            for future in tqdm(as_completed(futures), total=len(futures), desc="pitch"):
                cache[futures[future]] = future.result()
                cache_path.write_text(json.dumps(cache, indent=1) + "\n")
    for voice in voices:
        if voice.sample_sids:
            voice.f0_hz = cache[f"{voice.lang}/{voice.internal_id}/{voice.sample_sids[0]}"]


def link_or_copy(*, source: Path, target: Path) -> None:
    """Hardlink `source` (symlinks resolved) to `target`, copying when across devices.

    A hardlink makes the 8 GB of weights free on disk and is safe because nothing ever
    writes to the blob; a symlink would not survive `hf upload` of the folder.
    """
    real = Path(os.path.realpath(source))
    if target.exists():
        if target.stat().st_ino == real.stat().st_ino or target.stat().st_size == real.stat().st_size:
            return
        target.unlink()
    try:
        os.link(real, target)
    except OSError:
        logger.warning(f"cannot hardlink {real.name}, copying it instead")
        shutil.copyfile(real, target)


def write_registry(*, out: Path, snapshot: Path, voices: list[Voice]) -> None:
    """Write the weights, voice embeddings, params.json and tekken.json of the release.

    Starts from the pristine configs (the 20 shipped voices only), so a voice dropped from
    the selection disappears from the release on the next build instead of lingering.
    """
    params = voices_tool._load_json(voices_tool.BACKUP_DIR / "params.json")
    tekken = voices_tool._load_json(voices_tool.BACKUP_DIR / "tekken.json")
    params_voices = params["multimodal"]["audio_tokenizer_args"]["voice"]
    tekken_voices = tekken["audio"]["voice_num_audio_tokens"]
    if len(params_voices) != 20 or set(params_voices) != set(tekken_voices):
        raise SystemExit(f"{voices_tool.BACKUP_DIR} is not the pristine 20-voice config")
    if params["multimodal"]["audio_model_args"]["acoustic_transformer_args"].get("n_decoding_steps") != 16:
        raise SystemExit("backup params.json lacks n_decoding_steps 16, see the module docstring")

    link_or_copy(source=snapshot / "consolidated.safetensors", target=out / "consolidated.safetensors")
    embedding_dir = out / "voice_embedding"
    if embedding_dir.exists():
        shutil.rmtree(embedding_dir)  # rebuilt from scratch, see the docstring
    embedding_dir.mkdir()
    for name in params_voices:
        shutil.copyfile(os.path.realpath(snapshot / "voice_embedding" / f"{name}.pt"),
                        embedding_dir / f"{name}.pt")
    for voice in voices:
        if voice.kept and not voice.shipped:
            voices_tool._install_one(
                name=voice.release_id, source=CLONING_CACHE / "GRID" / "pt" / f"{voice.internal_id}.pt",
                embedding_dir=embedding_dir, hidden_dim=params["dim"],
                params_voices=params_voices, tekken_voices=tekken_voices, force=False)
    (out / "params.json").write_text(json.dumps(params, indent=2) + "\n")
    with open(out / "tekken.json", "w") as handle:
        json.dump(tekken, handle)  # compact like the original: it is 10 MB of vocabulary
    logger.success(f"registry: {len(params_voices)} voices")


def make_sample(job: tuple[Path, Path]) -> None:
    """Cut the first 60 s of a take to mono mp3 with a short fade-out (skips existing)."""
    wav, mp3 = job
    if mp3.is_file():
        return
    seconds = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
        check=True, capture_output=True, text=True).stdout.strip())
    end = min(seconds, SAMPLE_SECONDS)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-t", f"{end:.3f}",
         "-af", f"afade=t=out:st={max(0.0, end - FADE_SECONDS):.3f}:d={FADE_SECONDS}",
         "-ac", "1", "-b:a", MP3_BITRATE, str(mp3)], check=True)


def write_samples(*, out: Path, voices: list[Voice]) -> None:
    """Write the mp3 samples and `samples/metadata.csv` (file, voice, passage text)."""
    jobs, rows = [], []
    for voice in voices:
        run = CLONING_CACHE / f"LONG_{voice.lang}"
        texts = {entry["sid"]: entry["text"] for entry in json.loads((run / "sentences.json").read_text())}
        (out / "samples" / voice.lang).mkdir(parents=True, exist_ok=True)
        for k, sid in enumerate(voice.sample_sids, start=1):
            rel = f"samples/{voice.lang}/{voice.release_id}_{k}.mp3"
            jobs.append((run / "wav" / voice.internal_id / f"{sid}.wav", out / rel))
            rows.append({"file_name": rel, "voice": voice.release_id, "language": voice.lang,
                         "passage": sid, "passage_text": texts[sid]})
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(make_sample, jobs))
    with open(out / "samples" / "metadata.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    logger.success(f"samples: {len(jobs)} mp3")


def recipe_of(voice: Voice) -> str:
    """How a voice was made, for the card: `fr_female + ar_male`, a weighted mix, or Mistral."""
    if voice.shipped:
        return "Mistral original"
    if voice.kind == "hybrid":
        return f"reads like {voice.parents[0]}, sounds like {voice.parents[1]}"
    return "mix " + ", ".join(f"{parent} {weight:g}" for parent, weight in zip(voice.parents, voice.weights))


def pct(pair: list[int]) -> str:
    """`[12, 13]` -> `12/13`."""
    return f"{pair[0]}/{pair[1]}"


def language_section(*, lang: str, voices: list[Voice], repo_id: str) -> str:
    """Markdown of one language: ranked table, then the shipped voices that did not pass."""
    base = f"https://huggingface.co/{repo_id}/resolve/main"

    def players(voice: Voice) -> str:
        return " ".join(f'<audio controls preload="none" src="{base}/samples/{voice.lang}/{voice.release_id}_{k}.mp3"></audio>'
                        for k in range(1, len(voice.sample_sids) + 1))

    metric = "CER" if lang in {"ar", "hi"} else "WER"
    header = (f"| Rank | Voice id | Name | How it was made | Pitch | 60 s pass | Whole pass | Median {metric} (60 s) | Samples (first 60 s) |\n"
              "|---:|---|---|---|---:|---:|---:|---:|---|\n")

    def row(voice: Voice, rank: str) -> str:
        return (f"| {rank} | `{voice.release_id}` | {voice.name} | {recipe_of(voice)} | {voice.f0_hz:.0f} Hz | "
                f"{pct(voice.pass_60s)} | {pct(voice.pass_whole)} | {100 * voice.median_error_60s:.1f}% | {players(voice)} |\n")

    kept = [v for v in voices if v.kept]
    others = [v for v in voices if not v.kept]
    speakers = sorted({v.sounds_like for v in kept})
    plural = lambda n, word: f"{n} {word}" + ("" if n == 1 else "s")
    text = f"### {LANG_NAMES[lang]} ({plural(len(kept), 'voice')}, {plural(len(speakers), 'distinct timbre')})\n\n"
    if lang in DEFAULT_ONLY:
        text += ("Only Mistral's own voices ship for this language: the derivation technique did not yield "
                 "voices that read it reliably. Their QC numbers are shown for reference, they are not ranked by the rule.\n\n")
    text += header + "".join(row(v, str(v.rank) if lang not in DEFAULT_ONLY else "-") for v in kept)
    if others:
        text += ("\nMistral voices of this language outside the ranking (still in the model under their original id). "
                 "The QC funnel gave voices 3, then 6, then 13 takes: a voice shown with fewer than 13 was not "
                 "given all 13 the rule needs, a voice shown with 13 failed at least one:\n\n" + header + "".join(row(v, "-") for v in others))
    return text + "\n"


def render_card(*, out: Path, voices: list[Voice], repo_id: str) -> None:
    """Fill MODEL_CARD.md's placeholders and write README.md."""
    kept = [v for v in voices if v.kept]
    derived = [v for v in kept if not v.shipped]
    sections = "".join(language_section(lang=lang, voices=[v for v in voices if v.lang == lang], repo_id=repo_id)
                       for lang in LANGS)
    summary = "\n".join(f"| {LANG_NAMES[lang]} | {sum(1 for v in kept if v.lang == lang)} | "
                        f"{sum(1 for v in derived if v.lang == lang)} | "
                        f"{sum(1 for v in voices if v.lang == lang and not v.kept)} | "
                        f"{len({v.sounds_like for v in kept if v.lang == lang})} |" for lang in LANGS)
    card = (HERE / "MODEL_CARD.md").read_text()
    for key, value in {"{{REPO_ID}}": repo_id, "{{N_DERIVED}}": str(len(derived)),
                       "{{N_TOTAL}}": str(20 + len(derived)), "{{SUMMARY_ROWS}}": summary,
                       "{{LANGUAGE_SECTIONS}}": sections}.items():
        card = card.replace(key, value)
    if "{{" in card:
        raise SystemExit("MODEL_CARD.md has a placeholder build_release.py does not fill")
    (out / "README.md").write_text(card)


def copy_server(*, out: Path) -> None:
    """Copy the serving files: the voxtral/ image recipe plus the release-only extras."""
    server = out / "server"
    if server.exists():
        shutil.rmtree(server)
    (server / "patches").mkdir(parents=True)
    for name in ("Dockerfile", "entrypoint.sh", ".dockerignore"):
        shutil.copy2(VOXTRAL_DIR / name, server / name)
    for patch in sorted((VOXTRAL_DIR / "patches").iterdir()):
        if patch.suffix == ".patch" or patch.name == "README.md":
            shutil.copy2(patch, server / "patches" / patch.name)
    # Only plain, non-hidden files: a tool-generated folder or dotfile that lands in
    # release/server/ (editor state, sandbox placeholders, __pycache__) must never ship.
    for extra in sorted((HERE / "server").iterdir()):
        if extra.is_file() and not extra.name.startswith("."):
            shutil.copy2(extra, server / extra.name)


@click.command()
@click.option("--repo-id", default=DEFAULT_REPO_ID, show_default=True, help="HF repo the card links samples to.")
@click.option("--out-root", default=REPO_ROOT / "cache" / "release_ignore_backups", show_default=True,
              type=click.Path(file_okay=False, path_type=Path))
@click.option("--dry-run", is_flag=True, help="Print the ranking and write nothing.")
def main(repo_id: str, out_root: Path, dry_run: bool) -> None:
    """Build the release folder, see the module docstring."""
    os.environ.setdefault("CLONING_POOL", "GRID")
    pool = {entry["name"]: entry for entry in json.loads((CLONING_CACHE / "GRID" / "pool.json").read_text())}
    names = {key: value for key, value in json.loads((HERE / "voice_names.json").read_text()).items()
             if not key.startswith("_")}
    voices = [voice for lang in LANGS for voice in collect_language(lang=lang, pool=pool, names=names)]

    release_ids = [v.release_id for v in voices]
    duplicates = {rid for rid in release_ids if release_ids.count(rid) > 1}
    if duplicates:
        raise SystemExit(f"release ids collide: {sorted(duplicates)}")
    unused = set(names) - {v.internal_id for v in voices if not v.shipped}
    if unused:
        logger.warning(f"names given to voices that are not kept: {sorted(unused)}")
    for lang in LANGS:
        kept = [v for v in voices if v.lang == lang and v.kept]
        click.echo(f"{lang}: " + ", ".join(f"{v.rank}.{v.release_id}" for v in kept))
    if dry_run:
        return

    out = out_root / repo_id.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    fill_f0(voices=voices, cache_path=out_root / "f0_cache.json")
    write_registry(out=out, snapshot=voices_tool.find_snapshot(), voices=voices)
    write_samples(out=out, voices=voices)
    copy_server(out=out)
    (out / "voices.json").write_text(json.dumps(
        # NaN (no measurement, e.g. a Mistral voice never long-take tested) becomes null:
        # json.dumps would write a bare NaN, which strict JSON parsers refuse.
        {v.release_id: {key: (None if isinstance(value, float) and math.isnan(value) else value)
                        for key, value in asdict(v).items() if key != "release_id"}
         for v in voices}, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    gitattributes = Path(os.path.realpath(voices_tool.find_snapshot() / ".gitattributes")).read_text()
    (out / ".gitattributes").write_text(gitattributes.rstrip("\n") + "\n*.mp3 filter=lfs diff=lfs merge=lfs -text\n")
    render_card(out=out, voices=voices, repo_id=repo_id)
    logger.success(f"release folder ready: {out}")


if __name__ == "__main__":
    main()
