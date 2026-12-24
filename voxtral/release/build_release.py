#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "librosa", "soundfile", "numpy", "scipy", "tqdm",
#                 "onnxruntime", "kaldi-native-fbank", "huggingface_hub", "pyloudnorm",
#                 "torch", "torchaudio"]
# ///
"""Assemble the Hugging Face release folder of Voxtral-4B-TTS-2603 with extra voices.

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
- `cache/cloning/SAMPLE_RETAKES/<lang>/<voice>/pNN.wav` and `.json`: a new take of a
  sample whose first take scored under the client's UTMOS threshold, made by
  `retake_samples.py` (see there). When the wav exists it replaces the long take as the
  source of that sample, and the json's `text` (the opening sentences of the passage it
  read) becomes the sample's `passage_text`.
- `voxtral/release/samples_utmos.json`: the UTMOS22 score of every sample mp3, keyed by
  file name with the mp3's sha256, so a rebuild only scores the mp3s that changed.
- `cache/cloning/GRID/pool.json` and `GRID/pt/<voice>.pt`: recipe and embedding of every
  derived voice (hybrids `h_<semantic>_<acoustic>`, mixes `x_<a>_<b>_<c>`).
- `cache/cloning/backup/{params,tekken}.json`: the pristine configs of the HF snapshot,
  holding only the 20 voices Mistral shipped (plus `n_decoding_steps: 16`, see below).
- `voxtral/release/voice_names.json`: the display name of each kept derived voice.
- `voxtral/release/listening_notes.json`: the owner's ear verdicts, internal id -> note
  (see Listening notes below).

What it writes, into `<ASR projects root>/<repo name>/`, i.e. next to this repo's
checkout (a git repo of its own, the local copy of the HF repo, ready for
`hf upload --private`). Caches that survive rebuilds (pitch, CAM++ embeddings) stay in
`cache/release_ignore_backups/`:

    consolidated.safetensors   symlink to the snapshot's weights (git-ignored, see link_weights)
    params.json, tekken.json   the shipped configs plus every kept voice registered
    voice_embedding/*.pt       the 20 shipped voices + the kept derived ones
    voices.json                per-voice metadata (language, rank, donors, pass rates, pace)
    samples/<lang>/<id>_<k>.mp3, samples/metadata.csv (with each sample's UTMOS)
    server/                    Dockerfile, entrypoint, fork patches, compose, client
    README.md                  the model card, rendered from MODEL_CARD.md
    .gitattributes             LFS rules

Selection rule (user decision): a derived voice is kept when ALL 13 of its long takes pass
the gates on their first 60 s. Ranking within a language: whole-take pass rate (how far
past 60 s the voice holds), then median WER of the 60 s prefixes. Arabic and Hindi keep
only Mistral's default voices, because the derivation technique did not produce usable
voices there (user decision).

Distinct timbres (user decision): within a language, a derived voice is dropped when it
sounds like the same speaker as a better-ranked derived voice, judged by the cosine
between their mean CAM++ speaker embeddings (SAME_TIMBRE). Mistral's own voices are never
dropped; when one shares its timbre with a derived voice both stay and the card says so.
The threshold is calibrated on the data itself, e.g. on the December 2026 build: the 20
shipped voices, distinct speakers by construction, are at most 0.61 apart, while voices
sharing an acoustic donor are at least 0.74 alike (median 0.93, as close as two takes of
one voice), so 0.65 sits in the gap.

Listening notes (user decision): the gates judge what a recogniser and a speaker model can
measure, not how natural a voice sounds. A kept voice that a listener finds clearly worse
than its neighbours, e.g. Spanish Pablo (`h_esf_arm`), gets a note in
`listening_notes.json`: it stays in the release but is ranked after every unnoted voice of
its language (before the same-timbre pass, so a noted voice also loses any tie against a
twin), and the note is printed under the language table and stored in voices.json.

`n_decoding_steps: 16` in params.json: upstream ships no such key and vllm-omni then falls
back to 7 Euler steps; this repo's entrypoint injects 16 and every QC take was made at 16
(with cfg_alpha 2.0), so the release keeps 16 to reproduce what was measured.
"""

from __future__ import annotations

import csv
import hashlib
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
# The release folder lives next to the other model repos of the ASR projects (the parent
# of this repo's checkout), the caches stay in this repo's ignored cache.
ASR_ROOT = REPO_ROOT.parent
CACHE_DIR = REPO_ROOT / "cache" / "release_ignore_backups"
# Retaken samples, written by retake_samples.py (see the module docstring).
SAMPLE_RETAKES = CLONING_CACHE / "SAMPLE_RETAKES"
# Committed, small, and the record of what the samples scored.
UTMOS_SCORES = HERE / "samples_utmos.json"

# voices_tool owns the three-file voice registration rules (the .pt, params.json's
# {name: index}, tekken.json's {name: N}); importing it keeps those rules in one place.
sys.path.insert(0, str(VOXTRAL_DIR / "cloning"))
import voices_tool  # noqa: E402

# The release client owns the UTMOS loading and scoring (it ships alone, so it cannot
# import from here); importing it keeps one scorer for the client's gate and the samples.
sys.path.insert(0, str(HERE / "server"))
import client  # noqa: E402

DEFAULT_REPO_ID = "Olicorne/Voxtral-4B-TTS-2603-extra-voices"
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
# CAM++ cosine at or above which two voices count as the same timbre (see the docstring).
SAME_TIMBRE = 0.65
# Span of each take fed to CAM++: skips the onset and stays inside the 60 s the rule checks.
TIMBRE_SPAN = (5.0, 55.0)
# CAM++ worker processes and onnxruntime threads each: 6 x 4 keeps the box usable.
TIMBRE_WORKERS, TIMBRE_THREADS = 6, 4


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
    # Release ids of the voices of the same language at or above SAME_TIMBRE, most alike first.
    same_timbre: list[str] = field(default_factory=list)
    # The owner's ear verdict from listening_notes.json, "" when none. A noted voice ranks
    # after the unnoted ones of its language (see collect_language).
    listening_note: str = ""
    # Unit-norm mean CAM++ embedding over the voice's takes (192 floats). Working data
    # only: left out of voices.json.
    timbre: list[float] = field(default_factory=list, repr=False)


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


def collect_language(*, lang: str, pool: dict, names: dict, notes: dict[str, str]) -> list[Voice]:
    """Select, describe and rank the voices of one language from its LONG run.

    Parameters
    ----------
    lang : str
        Two-letter language code.
    pool : dict
        `GRID/pool.json` entries keyed by voice name.
    names : dict
        `voice_names.json`, internal id -> display name.
    notes : dict[str, str]
        `listening_notes.json`, internal id -> the owner's ear verdict. A noted voice is
        ranked after every unnoted one, e.g. Spanish ranks `[marta, paula, ..., pablo]`.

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
            listening_note=notes.get(internal, ""),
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
                  key=lambda v: (bool(v.listening_note), -whole_rate(v), v.median_error_60s, v.internal_id))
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


# Each spawned CAM++ worker opens its onnxruntime session once, on its first take.
_CAMPPLUS_SESSION = None


def timbre_of(wav: str) -> list[float]:
    """Unit-norm CAM++ embedding (192 floats) of TIMBRE_SPAN of one take."""
    global _CAMPPLUS_SESSION
    import soundfile
    from campplus import campplus_embedding, load_campplus  # one CAM++ front-end for every script

    if _CAMPPLUS_SESSION is None:
        _CAMPPLUS_SESSION = load_campplus(None, threads=TIMBRE_THREADS)
    audio, rate = soundfile.read(wav, dtype="float32", always_2d=True)
    start, end = TIMBRE_SPAN
    return campplus_embedding(_CAMPPLUS_SESSION, audio.mean(axis=1)[int(start * rate):int(end * rate)], rate).tolist()


def fill_timbre(*, voices: list[Voice], cache_path: Path) -> dict[str, list[list[float]]]:
    """Set every voice's `timbre`: the normalized mean of its takes' CAM++ embeddings.

    Every long take of the voice counts (13 for a kept voice), so one odd take weighs
    1 / 13. The per-take embeddings are cached under `<lang>/<voice>/<sid>` like the pitch,
    so a rebuild after new takes (e.g. `longform.sh <lang> deepen`) embeds only those.

    Returns
    -------
    dict[str, list[list[float]]]
        Release id -> per-take embeddings, for the calibration numbers of the card.
    """
    import numpy as np

    cache = json.loads(cache_path.read_text()) if cache_path.is_file() else {}
    takes: dict[str, list[str]] = {}
    todo = {}
    for voice in voices:
        wav_dir = CLONING_CACHE / f"LONG_{voice.lang}" / "wav" / voice.internal_id
        keys = []
        for wav in sorted(wav_dir.glob("p*.wav")):
            key = f"{voice.lang}/{voice.internal_id}/{wav.stem}"
            keys.append(key)
            if key not in cache:
                todo[key] = str(wav)
        takes[voice.release_id] = keys
    if todo:
        logger.info(f"CAM++ of {len(todo)} takes (cached in {cache_path.name})")
        # spawn for the same reason as fill_f0; the cache is saved every 20 results.
        with ProcessPoolExecutor(max_workers=TIMBRE_WORKERS,
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(timbre_of, wav): key for key, wav in todo.items()}
            for done, future in enumerate(tqdm(as_completed(futures), total=len(futures), desc="CAM++"), start=1):
                cache[futures[future]] = future.result()
                if done % 20 == 0 or done == len(futures):
                    cache_path.write_text(json.dumps(cache) + "\n")
    for voice in voices:
        if not takes[voice.release_id]:
            raise SystemExit(f"{voice.release_id}: no long take to measure its timbre")
        mean = np.mean([cache[key] for key in takes[voice.release_id]], axis=0)
        voice.timbre = (mean / np.linalg.norm(mean)).tolist()
    return {release_id: [cache[key] for key in keys] for release_id, keys in takes.items()}


def timbre_calibration(*, voices: list[Voice], per_take: dict[str, list[list[float]]]) -> tuple[str, float]:
    """Card sentence backing SAME_TIMBRE with this build's numbers, and the take median.

    Three reference populations, all from the voices before any removal: Mistral's 20
    voices against each other (distinct speakers by construction), derived voices
    sharing an acoustic donor (the same speaker by construction, see the card's method),
    and two takes of one voice (the noise floor of the measure).
    """
    import itertools
    import numpy as np

    shipped = [v for v in voices if v.shipped]
    distinct = [similarity(a, b) for a, b in itertools.combinations(shipped, 2)]
    same_donor = [similarity(a, b) for a, b in itertools.combinations(voices, 2)
                  if a.sounds_like == b.sounds_like and a.sounds_like]
    within = [float(np.dot(x, y)) for takes in per_take.values()
              for x, y in itertools.combinations(takes, 2)]
    take_median = statistics.median(within)
    text = (f"Mistral's {len(shipped)} voices, all different speakers, are at most {100 * max(distinct):.0f}% alike "
            f"(median {100 * statistics.median(distinct):.0f}%), while two voices sharing an acoustic donor, the same "
            f"speaker by construction, are at least {100 * min(same_donor):.0f}% alike (median "
            f"{100 * statistics.median(same_donor):.0f}%, against {100 * take_median:.0f}% for two takes of one voice). "
            f"{100 * SAME_TIMBRE:.0f}% falls between the two.")
    if not max(distinct) < SAME_TIMBRE <= min(same_donor):
        logger.warning(f"SAME_TIMBRE {SAME_TIMBRE} no longer separates the populations: {text}")
    return text, take_median


def donor_evidence(voices: list[Voice]) -> str:
    """Card sentences on what each donor of a hybrid contributes to its timbre.

    Measured on the voices before any removal, so the same-timbre twins count. Each
    shipped voice is measured once, in its own language's run. On the December 2026
    build: two hybrids of one language with the same acoustic donor and different
    semantic donors are 95 to 100% alike (median 99%), two with different acoustic donors
    at most 48%, and a hybrid against its semantic donor scores a median 25%, about what
    two unrelated Mistral speakers score (20%). So the timbre is the acoustic donor's and
    the semantic donor adds nothing measurable to it, which is what the FAQ "are the
    voices really new" answer rests on.
    """
    import itertools

    shipped = {v.internal_id: v for v in voices if v.shipped}
    hybrids = [v for v in voices if v.kind == "hybrid"]
    same_acoustic, other_acoustic = [], []
    for a, b in itertools.combinations(hybrids, 2):
        if a.lang == b.lang and a.reads_like != b.reads_like:
            (same_acoustic if a.sounds_like == b.sounds_like else other_acoustic).append(similarity(a, b))
    to_acoustic = [similarity(v, shipped[v.sounds_like]) for v in hybrids if v.sounds_like in shipped]
    to_semantic = [similarity(v, shipped[v.reads_like]) for v in hybrids if v.reads_like in shipped]
    strangers = [similarity(a, b) for a, b in itertools.combinations(shipped.values(), 2)]
    pct_ = lambda value: f"{100 * value:.0f}%"
    return (f"two new voices of one language built on the same acoustic donor but different semantic donors are "
            f"{pct_(min(same_acoustic))} to {pct_(max(same_acoustic))} alike (median {pct_(statistics.median(same_acoustic))}, "
            f"{len(same_acoustic)} pairs), while two built on different acoustic donors are at most {pct_(max(other_acoustic))} alike "
            f"({len(other_acoustic)} pairs). A new voice scores a median {pct_(statistics.median(to_acoustic))} against its acoustic "
            f"donor and {pct_(statistics.median(to_semantic))} against its semantic donor, about what two unrelated Mistral "
            f"speakers score ({pct_(statistics.median(strangers))})")


def count_timbres(voices: list[Voice]) -> int:
    """Distinct timbres among `voices`: those not the same timbre as one counted before."""
    counted: list[Voice] = []
    for voice in voices:
        if all(similarity(voice, other) < SAME_TIMBRE for other in counted):
            counted.append(voice)
    return len(counted)


def similarity(a: Voice, b: Voice) -> float:
    """CAM++ cosine of two voices' timbres (both unit-norm, so a dot product)."""
    return float(sum(x * y for x, y in zip(a.timbre, b.timbre)))


def drop_same_timbre(*, voices: list[Voice]) -> list[Voice]:
    """Keep one derived voice per timbre within each language, re-rank, fill `same_timbre`.

    Walks a language's kept voices in rank order: a derived voice whose timbre is at or
    above SAME_TIMBRE to an already retained derived voice is dropped, since it adds no
    new speaker, e.g. French Sophie (0.99 to Claire, both sound like the same donor) goes
    and Claire, better ranked, stays. Mistral's voices are never dropped and never cause
    a drop (user decision): when one matches a derived voice both stay, and `same_timbre`
    (every other voice of the language at or above the threshold, most alike first) lets
    the card say so.

    Parameters
    ----------
    voices : list[Voice]
        Every voice, modified in place: ranks and `same_timbre` of the survivors.

    Returns
    -------
    list[Voice]
        The dropped voices, each with `same_timbre` = [the retained voice it duplicates].
        The caller removes them from the release.
    """
    dropped = []
    for lang in LANGS:
        retained: list[Voice] = []
        for voice in [v for v in voices if v.lang == lang and v.kept]:
            if voice.shipped:
                continue
            twin = max(retained, key=lambda other: similarity(voice, other), default=None)
            if twin is not None and similarity(voice, twin) >= SAME_TIMBRE:
                voice.kept, voice.rank, voice.same_timbre = False, 0, [twin.release_id]
                dropped.append(voice)
            else:
                retained.append(voice)
        survivors = [v for v in voices if v.lang == lang and v.kept]
        for rank, voice in enumerate(survivors, start=1):
            voice.rank = rank
        group = [v for v in voices if v.lang == lang and v not in dropped]
        for voice in group:
            peers = sorted(((similarity(voice, other), other.release_id) for other in group
                            if other is not voice), reverse=True)
            voice.same_timbre = [release_id for score, release_id in peers if score >= SAME_TIMBRE]
    return dropped


def link_weights(*, source: Path, target: Path) -> None:
    """Point `target` at the snapshot's weights with a symlink (symlinks in `source` resolved).

    A symlink, not a hardlink or a copy, because the release folder sits in a
    Syncthing-synced tree: a hardlink is a regular 8 GB file to Syncthing and would be
    synced to every device, a symlink is synced as a link. `hf upload` follows it (the
    folder walk uses `Path.is_file`, which follows symlinks) and uploads the real file.
    The release repo's .gitignore keeps the link out of its own git history.
    """
    real = Path(os.path.realpath(source))
    if target.is_symlink() and Path(os.path.realpath(target)) == real:
        return
    if target.exists() or target.is_symlink():
        target.unlink()
    target.symlink_to(real)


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

    link_weights(source=snapshot / "consolidated.safetensors", target=out / "consolidated.safetensors")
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


def sample_source(*, lang: str, internal_id: str, sid: str) -> tuple[Path, str | None]:
    """Where a sample is cut from: its retake when there is one, else the long QC take.

    Parameters
    ----------
    lang, internal_id, sid : str
        Language, internal voice id and passage, e.g. "fr", "h_frf_arm", "p06".

    Returns
    -------
    tuple[Path, str | None]
        The wav, and the text the retake read (None for a long take, which read the
        whole passage). E.g. (`SAMPLE_RETAKES/fr/h_frf_arm/p06.wav`, "Le patient ...").
    """
    retake = SAMPLE_RETAKES / lang / internal_id / f"{sid}.wav"
    if retake.is_file():
        return retake, json.loads(retake.with_suffix(".json").read_text())["text"]
    return CLONING_CACHE / f"LONG_{lang}" / "wav" / internal_id / f"{sid}.wav", None


def make_sample(job: tuple[Path, Path]) -> None:
    """Cut the first 60 s of a take to mono mp3 with a short fade-out.

    Skips an mp3 newer than its wav, like make: a retake written after the mp3 was cut
    makes the wav newer, so the sample is cut again from it.
    """
    wav, mp3 = job
    if mp3.is_file() and mp3.stat().st_mtime >= wav.stat().st_mtime:
        return
    seconds = float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
        check=True, capture_output=True, text=True).stdout.strip())
    end = min(seconds, SAMPLE_SECONDS)
    subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-t", f"{end:.3f}",
         "-af", f"afade=t=out:st={max(0.0, end - FADE_SECONDS):.3f}:d={FADE_SECONDS}",
         "-ac", "1", "-b:a", MP3_BITRATE, str(mp3)], check=True)


def passage_texts(*, lang: str) -> dict[str, str]:
    """The long QC passages of a language, `{"p01": "Le patient ...", ...}`."""
    entries = json.loads((CLONING_CACHE / f"LONG_{lang}" / "sentences.json").read_text())
    return {entry["sid"]: entry["text"] for entry in entries}


def score_samples(*, out: Path, file_names: list[str]) -> dict[str, float]:
    """UTMOS22 score of each sample mp3, through the `UTMOS_SCORES` cache.

    Parameters
    ----------
    out : Path
        The release folder.
    file_names : list[str]
        Every sample, relative to `out`, e.g. ["samples/fr/fr_julien_1.mp3", ...]. The
        cache is pruned to these names.

    Returns
    -------
    dict[str, float]
        File name -> score, e.g. {"samples/fr/fr_julien_1.mp3": 3.12}. Only mp3s whose
        sha256 changed since the cache was written are scored again, so the model (and
        torch) loads only when a sample is new or was cut again.
    """
    cache = json.loads(UTMOS_SCORES.read_text()) if UTMOS_SCORES.is_file() else {}
    # Whole mp3 (utmos_seconds=0), not the client's 10 s head: these 60 s scores fill the
    # card's utmos column and must stay comparable with the ones already published.
    gates = client.Gates(utmos_seconds=0)  # holds the model, loaded on the first score only
    for name in tqdm(file_names, desc="UTMOS", leave=False):
        digest = hashlib.sha256((out / name).read_bytes()).hexdigest()
        if cache.get(name, {}).get("sha256") == digest:
            continue
        import librosa  # only when scoring: librosa's import is slow

        # Native rate (24 kHz): the model resamples to 16 kHz itself.
        samples, rate = librosa.load(out / name, sr=None, mono=True)
        cache[name] = {"sha256": digest, "utmos": gates.utmos(samples=samples, rate=rate)}
    cache = {name: cache[name] for name in sorted(file_names)}
    UTMOS_SCORES.write_text(json.dumps(cache, indent=1) + "\n")
    return {name: cache[name]["utmos"] for name in file_names}


def write_samples(*, out: Path, voices: list[Voice]) -> None:
    """Write the mp3 samples and `samples/metadata.csv` (file, voice, passage, its text, UTMOS)."""
    jobs, rows = [], []
    for voice in voices:
        texts = passage_texts(lang=voice.lang)
        (out / "samples" / voice.lang).mkdir(parents=True, exist_ok=True)
        for k, sid in enumerate(voice.sample_sids, start=1):
            rel = f"samples/{voice.lang}/{voice.release_id}_{k}.mp3"
            wav, retake_text = sample_source(lang=voice.lang, internal_id=voice.internal_id, sid=sid)
            jobs.append((wav, out / rel))
            rows.append({"file_name": rel, "voice": voice.release_id, "language": voice.lang,
                         "passage": sid, "passage_text": retake_text or texts[sid]})
    # make_sample skips existing files, so mp3s of voices no longer in the release (or of
    # a sample whose take changed rank) are removed here instead of shipping stale.
    # A file name stays the same when a voice's sample k comes from another take after a
    # rebuild (new takes reorder the cleanest ones), so the previous metadata.csv tells
    # which mp3s now stand for a different passage and must be cut again.
    metadata = out / "samples" / "metadata.csv"
    if metadata.is_file():
        with open(metadata, newline="") as handle:
            before = {row["file_name"]: row["passage"] for row in csv.DictReader(handle)}
        for row in rows:
            if before.get(row["file_name"], row["passage"]) != row["passage"]:
                (out / row["file_name"]).unlink(missing_ok=True)
    wanted = {mp3 for _, mp3 in jobs}
    for stale in sorted(set((out / "samples").glob("*/*.mp3")) - wanted):
        stale.unlink()
        logger.info(f"removed stale sample {stale.relative_to(out)}")
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        list(pool.map(make_sample, jobs))
    scores = score_samples(out=out, file_names=[row["file_name"] for row in rows])
    for row in rows:
        row["utmos"] = f"{scores[row['file_name']]:.2f}"
    with open(metadata, "w", newline="") as handle:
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
    header = (f"| Rank | Voice id | Name | How it was made | Same timbre as | Pitch | 60 s pass | Whole pass | Median {metric} (60 s) | Samples (first 60 s) |\n"
              "|---:|---|---|---|---|---:|---:|---:|---:|---|\n")
    by_id = {v.release_id: v for v in voices}

    def twins(voice: Voice) -> str:
        return ", ".join(f"`{rid}` {100 * similarity(voice, by_id[rid]):.0f}%" for rid in voice.same_timbre) or "-"

    def row(voice: Voice, rank: str) -> str:
        return (f"| {rank} | `{voice.release_id}` | {voice.name} | {recipe_of(voice)} | {twins(voice)} | {voice.f0_hz:.0f} Hz | "
                f"{pct(voice.pass_60s)} | {pct(voice.pass_whole)} | {100 * voice.median_error_60s:.1f}% | {players(voice)} |\n")

    kept = [v for v in voices if v.kept]
    others = [v for v in voices if not v.kept]
    n_timbres = count_timbres(kept)
    plural = lambda n, word: f"{n} {word}" + ("" if n == 1 else "s")
    # Bare language name as heading so the Contents can link it (see render_card).
    text = f"### {LANG_NAMES[lang]}\n\n{plural(len(kept), 'voice')}, {plural(n_timbres, 'distinct timbre')}.\n\n"
    if lang in DEFAULT_ONLY:
        text += ("Only Mistral's own voices ship for this language: the derivation technique did not yield "
                 "voices that read it reliably. Their QC numbers are shown for reference, they are not ranked by the rule.\n\n")
    text += header + "".join(row(v, str(v.rank) if lang not in DEFAULT_ONLY else "-") for v in kept)
    noted = [v for v in voices if v.listening_note]
    if noted:
        text += "\n**Listening notes**:\n\n" + "".join(
            f"- {v.name} (`{v.release_id}`): {v.listening_note}\n" for v in noted)
    if others:
        text += ("\nMistral voices of this language outside the ranking (still in the model under their original id). "
                 "The QC funnel gave voices 3, then 6, then 13 takes: a voice shown with fewer than 13 was not "
                 "given all 13 the rule needs, a voice shown with 13 failed at least one:\n\n" + header + "".join(row(v, "-") for v in others))
    return text + "\n"


def heading_anchor(title: str) -> str:
    """GitHub-style anchor of a markdown heading, which the Hub uses too: `Portuguese (Brazil)` -> `portuguese-brazil`."""
    kept = "".join(char for char in title.lower() if char.isalnum() or char in " -")
    return kept.replace(" ", "-")


def similarity_matrix(voices: list[Voice], *, with_lang: bool) -> str:
    """Markdown table of the CAM++ similarity (percent) of every pair of `voices`.

    Columns are numbered and rows say who each number is, so an 80-voice table stays
    narrow enough to scroll; values at or above SAME_TIMBRE are bold.
    """
    def label(k: int, voice: Voice) -> str:
        return f"{k}. {voice.name}" + (f" ({voice.lang})" if with_lang else "")

    def cell(a: Voice, b: Voice) -> str:
        if a is b:
            return "-"
        value = similarity(a, b)
        return f"**{100 * value:.0f}**" if value >= SAME_TIMBRE else f"{100 * value:.0f}"

    text = "| | " + " | ".join(str(k) for k in range(1, len(voices) + 1)) + " |\n"
    text += "|---|" + "---:|" * len(voices) + "\n"
    for k, voice in enumerate(voices, start=1):
        text += f"| {label(k, voice)} | " + " | ".join(cell(voice, other) for other in voices) + " |\n"
    return text


def render_card(*, out: Path, voices: list[Voice], dropped: list[Voice], calibration: str,
                take_median: float, evidence: str, repo_id: str) -> None:
    """Fill MODEL_CARD.md's placeholders and write README.md."""
    kept = [v for v in voices if v.kept]
    derived = [v for v in kept if not v.shipped]
    by_id = {v.release_id: v for v in voices}
    sections = "".join(language_section(lang=lang, voices=[v for v in voices if v.lang == lang], repo_id=repo_id)
                       for lang in LANGS)
    # One row per language, then a totals row. The table answers "how many voices does this
    # repo add to Mistral's?", e.g. French: 2 shipped + 4 new = 6. `voices` holds every voice
    # the release serves (ranked ones plus Mistral's unranked ones; the derived voices dropped
    # as same timbre are already gone). Distinct timbres are counted over all of them, ranked
    # first, so a Mistral voice and a new voice with its timbre count once. In the totals row
    # the timbre count is taken over every language at once: a hybrid keeps the timbre of its
    # acoustic donor, so it stays near 20, which is the "new voices, not new people" point.
    def summary_row(*, label: str, group: list[Voice]) -> str:
        n_shipped = sum(1 for v in group if v.shipped)
        return (f"| {label} | {n_shipped} | {len(group) - n_shipped} | {len(group)} | "
                f"{sum(1 for v in group if v.kept)} | {count_timbres(group)} |")

    summary = "\n".join([summary_row(label=LANG_NAMES[lang], group=[v for v in voices if v.lang == lang])
                         for lang in LANGS]
                        + [summary_row(label="**All languages**", group=voices)])
    dropped_rows = "\n".join(
        f"- {LANG_NAMES[v.lang]}: {v.name} (`{v.internal_id}`), {100 * similarity(v, by_id[v.same_timbre[0]]):.0f}% "
        f"to {by_id[v.same_timbre[0]].name} (`{v.same_timbre[0]}`), which ranked higher"
        for v in dropped) or "- none"
    matrices = "".join(f"#### {LANG_NAMES[lang]}\n\n" + similarity_matrix([v for v in voices if v.lang == lang], with_lang=False) + "\n"
                       for lang in LANGS)
    matrices += "#### All languages\n\n" + similarity_matrix(voices, with_lang=True)
    # Contents entries of the language sections: their headings are the bare language name
    # (counts go on the line below), so the anchor is a stable slug, e.g. `#portuguese-brazil`.
    voices_toc = "\n".join(f"  - [{LANG_NAMES[lang]}](#{heading_anchor(LANG_NAMES[lang])})" for lang in LANGS)
    card = (HERE / "MODEL_CARD.md").read_text()
    for key, value in {"{{REPO_ID}}": repo_id, "{{N_DERIVED}}": str(len(derived)),
                       "{{N_TOTAL}}": str(20 + len(derived)), "{{SUMMARY_ROWS}}": summary,
                       "{{LANGUAGE_SECTIONS}}": sections, "{{SAME_TIMBRE}}": f"{SAME_TIMBRE:g}",
                       "{{SAME_TIMBRE_PCT}}": f"{100 * SAME_TIMBRE:.0f}", "{{TIMBRE_CALIBRATION}}": calibration,
                       "{{TAKE_MEDIAN_PCT}}": f"{100 * take_median:.0f}", "{{DROPPED_ROWS}}": dropped_rows,
                       "{{N_TIMBRES}}": str(count_timbres(kept)), "{{N_TIMBRES_ALL}}": str(count_timbres(voices)), "{{N_KEPT}}": str(len(kept)),
                       "{{SIMILARITY_MATRICES}}": matrices, "{{DONOR_EVIDENCE}}": evidence,
                       "{{VOICES_TOC}}": voices_toc}.items():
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
    # client.py imports these two from its own folder. Their single home is cloning/, where
    # the QC and the selection use them, so the client judges takes with the exact code
    # the voices were selected with instead of a copy that could drift from it.
    for module in ("campplus.py", "code_loops.py"):
        shutil.copy2(VOXTRAL_DIR / "cloning" / module, server / module)


@click.command()
@click.option("--repo-id", default=DEFAULT_REPO_ID, show_default=True, help="HF repo the card links samples to.")
@click.option("--out-root", default=ASR_ROOT, show_default=True, type=click.Path(file_okay=False, path_type=Path),
              help="Parent of the release folder (the folder is named after the repo).")
@click.option("--dry-run", is_flag=True, help="Print the ranking and write nothing.")
def main(repo_id: str, out_root: Path, dry_run: bool) -> None:
    """Build the release folder, see the module docstring."""
    os.environ.setdefault("CLONING_POOL", "GRID")
    pool = {entry["name"]: entry for entry in json.loads((CLONING_CACHE / "GRID" / "pool.json").read_text())}
    names = {key: value for key, value in json.loads((HERE / "voice_names.json").read_text()).items()
             if not key.startswith("_")}
    notes = {key: value for key, value in json.loads((HERE / "listening_notes.json").read_text()).items()
             if not key.startswith("_")}
    voices = [voice for lang in LANGS
              for voice in collect_language(lang=lang, pool=pool, names=names, notes=notes)]

    release_ids = [v.release_id for v in voices]
    duplicates = {rid for rid in release_ids if release_ids.count(rid) > 1}
    if duplicates:
        raise SystemExit(f"release ids collide: {sorted(duplicates)}")
    unused = set(names) - {v.internal_id for v in voices if not v.shipped}
    if unused:
        logger.warning(f"names given to voices that are not kept: {sorted(unused)}")
    stale_notes = set(notes) - {v.internal_id for v in voices}
    if stale_notes:
        logger.warning(f"listening notes on voices that are not in the release: {sorted(stale_notes)}")
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    per_take = fill_timbre(voices=voices, cache_path=CACHE_DIR / "campplus_cache.json")
    calibration, take_median = timbre_calibration(voices=voices, per_take=per_take)
    logger.info(calibration)
    evidence = donor_evidence(voices)  # before drop_same_timbre: the twins are the evidence
    logger.info(evidence)
    dropped = drop_same_timbre(voices=voices)
    voices = [v for v in voices if v not in dropped]
    for lang in LANGS:
        kept = [v for v in voices if v.lang == lang and v.kept]
        click.echo(f"{lang}: " + ", ".join(f"{v.rank}.{v.release_id}" for v in kept))
    click.echo("dropped, same timbre: " + ", ".join(f"{v.release_id}~{v.same_timbre[0]}" for v in dropped))
    if dry_run:
        return

    out = out_root / repo_id.split("/")[-1]
    out.mkdir(parents=True, exist_ok=True)
    fill_f0(voices=voices, cache_path=CACHE_DIR / "f0_cache.json")
    write_registry(out=out, snapshot=voices_tool.find_snapshot(), voices=voices)
    write_samples(out=out, voices=voices)
    copy_server(out=out)
    (out / "voices.json").write_text(json.dumps(
        # NaN (no measurement, e.g. a Mistral voice never long-take tested) becomes null:
        # json.dumps would write a bare NaN, which strict JSON parsers refuse.
        {v.release_id: {key: (None if isinstance(value, float) and math.isnan(value) else value)
                        for key, value in asdict(v).items() if key not in ("release_id", "timbre")}
         for v in voices}, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    gitattributes = Path(os.path.realpath(voices_tool.find_snapshot() / ".gitattributes")).read_text()
    (out / ".gitattributes").write_text(gitattributes.rstrip("\n") + "\n*.mp3 filter=lfs diff=lfs merge=lfs -text\n")
    render_card(out=out, voices=voices, dropped=dropped, calibration=calibration,
                take_median=take_median, evidence=evidence, repo_id=repo_id)
    logger.success(f"release folder ready: {out}")


if __name__ == "__main__":
    main()
