#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "librosa", "soundfile", "numpy", "scipy", "tqdm",
#                 "onnxruntime", "kaldi-native-fbank", "huggingface_hub", "pyloudnorm",
#                 "torch", "torchaudio"]
# ///
"""Score the release samples with UTMOS22 and draw again the ones under the threshold.

Written with Claude Code.

Why: the user heard a faint static or an unnatural delivery on some samples of the
release card. UTMOS22 matched their ear on 675 French clips, so the release client now
rerolls any take under 3.3 (see `server/client.py`), and the card's samples should meet
the same bar. A sample is the first 60 s of one long QC take (about 2 minutes); this
script replaces the low ones with a fresh take drawn through the client.

Two steps, both resumable:

    uv run voxtral/release/retake_samples.py score    # GPU or CPU, no server needed
    uv run voxtral/release/retake_samples.py retake   # needs the TTS server on :8003

`score` scores every mp3 listed in the release folder's `samples/metadata.csv` (cached in
`samples_utmos.json` by mp3 sha256, the same cache `build_release.py` uses) and prints
the mean per language and per voice and the samples under the threshold.

`retake` draws each sample under the threshold again, with the same (internal) voice and
the opening sentences of the same passage: whole sentences until the voice's pace
predicts `RETAKE_SECONDS` (75 s), so the 60 s cut ends inside speech yet the take stays
near the 60 s the voices were selected on, instead of the whole 2 minute passage. Every
gate of the client runs (length, codes, drift, UTMOS), with up to 6 takes; when none
passes the client returns the best one. The new take is kept, as
`cache/cloning/SAMPLE_RETAKES/<lang>/<voice>/<sid>.wav` plus a `.json` with its text and
scores, only when its first 60 s score above the sample it replaces; otherwise only the
`.json` is written (`kept: false`) so a rerun skips it. Example: fr_julien_2 (voice
h_frf_arm, passage p08) scored 3.03; the retake reads the opening sentences of p08 up to
about 200 words (75 s at 2.66 words/s); say take 1 scores 3.18 and is rerolled, take 2
scores 3.41 and passes: its first 60 s score, say 3.39, beats 3.03, so it is kept. Then `build_release.py`
cuts the mp3 from it, scores it and writes its text into `samples/metadata.csv`.

The server is this repo's root `docker-compose.yml` service `voxtral-tts` (it registers
the internal voice ids, e.g. `h_frf_arm` for fr_julien); `retake_samples.sh` starts it,
runs `retake` and stops it.
"""

from __future__ import annotations

import csv
import json
import re
import statistics
import sys
from pathlib import Path

import click
import numpy as np
from loguru import logger

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_release  # noqa: E402  (also puts server/ on sys.path for the client)
from build_release import client  # noqa: E402

RELEASE_DIR = build_release.ASR_ROOT / build_release.DEFAULT_REPO_ID.split("/")[-1]
# Length the retake text is cut to, from the voice's pace: past the 60 s sample so the
# cut and its fade fall inside speech.
RETAKE_SECONDS = 1.25 * build_release.SAMPLE_SECONDS
RETAKE_ATTEMPTS = 6
# Sentence ends of the 9 languages: Latin punctuation, Arabic question mark and full
# stop (؟ ۔), Devanagari danda (।), each optionally followed by a closing quote.
SENTENCE_END = re.compile(r"(?<=[.!?…؟۔।])[\"»”)]*\s+")
# The root compose file mounts ./cache as /cache with VOXTRAL_CODE_DUMP_DIR=/cache/cloning/dumps.
CODE_DUMP_DIR = build_release.CLONING_CACHE / "dumps"


def read_metadata(*, release_dir: Path) -> list[dict]:
    """Rows of the release's `samples/metadata.csv`, e.g. {"file_name": ..., "voice": "fr_julien", ...}."""
    with open(release_dir / "samples" / "metadata.csv", newline="") as handle:
        return list(csv.DictReader(handle))


def opening_sentences(*, text: str, words_per_second: float, seconds: float) -> str:
    """Whole sentences from the start of `text` until they are expected to last `seconds`.

    Parameters
    ----------
    text : str
        A long passage, e.g. 330 words of p08.
    words_per_second : float
        The voice's pace on long passages (voices.json).
    seconds : float
        Target length.

    Returns
    -------
    str
        The prefix, at least one sentence. Example at 2.66 words/s and 75 s: sentences
        are added until 200 words are reached, so the result holds about 200 to 230 words.
    """
    sentences = [part for part in SENTENCE_END.split(text.strip()) if part]
    kept: list[str] = []
    for sentence in sentences:
        kept.append(sentence)
        if len(" ".join(kept).split()) / words_per_second >= seconds:
            break
    return " ".join(kept)


@click.group()
def main() -> None:
    """Score the release samples with UTMOS22 and retake the low ones."""


@main.command()
@click.option("--release-dir", type=click.Path(file_okay=False, path_type=Path), default=RELEASE_DIR,
              show_default=True, help="The built release folder.")
@click.option("--threshold", default=client.UTMOS_THRESHOLD, show_default=True)
def score(release_dir: Path, threshold: float) -> None:
    """Score every sample mp3 and print the distribution and the samples under THRESHOLD."""
    rows = read_metadata(release_dir=release_dir)
    scores = build_release.score_samples(out=release_dir, file_names=[row["file_name"] for row in rows])

    def summary(label: str, values: list[float]) -> str:
        low = sum(value < threshold for value in values)
        return (f"| {label} | {len(values)} | {statistics.mean(values):.2f} | {statistics.median(values):.2f} "
                f"| {min(values):.2f} | {max(values):.2f} | {low} |")

    header = f"| {{}} | n | mean | median | min | max | < {threshold} |\n|---|---:|---:|---:|---:|---:|---:|"
    by_lang: dict[str, list[float]] = {}
    by_voice: dict[str, list[float]] = {}
    for row in rows:
        by_lang.setdefault(row["language"], []).append(scores[row["file_name"]])
        by_voice.setdefault(row["voice"], []).append(scores[row["file_name"]])
    click.echo(header.format("language"))
    for lang in build_release.LANGS:
        if lang in by_lang:
            click.echo(summary(lang, by_lang[lang]))
    click.echo(summary("all", list(scores.values())))
    click.echo("\n" + header.format("voice"))
    for voice, values in sorted(by_voice.items(), key=lambda item: statistics.mean(item[1])):
        click.echo(summary(voice, values))
    low = sorted((name for name in scores if scores[name] < threshold), key=scores.get)
    click.echo(f"\n{len(low)} samples under {threshold}:")
    for name in low:
        click.echo(f"  {scores[name]:.2f}  {name}")


@main.command()
@click.option("--release-dir", type=click.Path(file_okay=False, path_type=Path), default=RELEASE_DIR,
              show_default=True, help="The built release folder.")
@click.option("--url", default="http://127.0.0.1:8003", show_default=True, help="TTS server.")
@click.option("--threshold", default=client.UTMOS_THRESHOLD, show_default=True)
@click.option("--attempts", default=RETAKE_ATTEMPTS, show_default=True, type=click.IntRange(min=1))
@click.option("--seed", default=20261222, show_default=True,
              help="Seed of the first take of every sample (reproducible retakes).")
@click.option("--force", is_flag=True, help="Draw again samples that already have a retake.")
def retake(release_dir: Path, url: str, threshold: float, attempts: int, seed: int, force: bool) -> None:
    """Draw again every sample whose UTMOS (from `score`) is under THRESHOLD."""
    rows = read_metadata(release_dir=release_dir)
    scores = build_release.score_samples(out=release_dir, file_names=[row["file_name"] for row in rows])
    voices = json.loads((release_dir / "voices.json").read_text())
    CODE_DUMP_DIR.mkdir(parents=True, exist_ok=True)  # the server writes there, never creates it
    gates = client.Gates(code_dump_dir=CODE_DUMP_DIR, drift_min_seconds=2 * client.DRIFT_SECONDS,
                         utmos_threshold=threshold)
    todo = [row for row in rows if scores[row["file_name"]] < threshold]
    logger.info(f"{len(todo)} of {len(rows)} samples under {threshold}")
    texts_by_lang: dict[str, dict[str, str]] = {}
    kept_count = 0
    for index, row in enumerate(todo, start=1):
        meta = voices[row["voice"]]
        lang, internal, sid = row["language"], meta["internal_id"], row["passage"]
        wav = build_release.SAMPLE_RETAKES / lang / internal / f"{sid}.wav"
        sidecar = wav.with_suffix(".json")
        if sidecar.is_file() and not force:
            logger.info(f"[{index}/{len(todo)}] {row['file_name']}: already retaken, skipped")
            continue
        texts = texts_by_lang.setdefault(lang, build_release.passage_texts(lang=lang))
        rate = meta["words_per_second"] or client.DEFAULT_WORDS_PER_SECOND
        text = client.clean_text(text=opening_sentences(text=texts[sid], words_per_second=rate,
                                                        seconds=RETAKE_SECONDS))
        logger.info(f"[{index}/{len(todo)}] {row['file_name']} ({internal}, {sid}, was "
                    f"{scores[row['file_name']]:.2f}): {len(text.split())} words")
        take, passed = client.reroll(url=url, text=text, voice=internal, words_per_second=rate,
                                     attempts=attempts, seed=seed, cfg_alpha=2.0, euler_steps=16,
                                     timeout=600.0, gates=gates)
        # Judge the part that ships: the sample is the first 60 s of the take.
        samples, sample_rate = client.decode_wav(payload=take.payload)
        head = samples[:int(build_release.SAMPLE_SECONDS * sample_rate)]
        head_utmos = gates.utmos(samples=head.astype(np.float32), rate=sample_rate)
        kept = head_utmos > scores[row["file_name"]]
        wav.parent.mkdir(parents=True, exist_ok=True)
        if kept:
            wav.write_bytes(take.payload)
            kept_count += 1
        else:
            wav.unlink(missing_ok=True)
        sidecar.write_text(json.dumps({
            "file_name": row["file_name"], "voice": row["voice"], "text": text, "seed": take.seed,
            "passed": passed, "failures": take.failures, "take_seconds": round(take.seconds, 2),
            "take_utmos": take.utmos, "first_60s_utmos": head_utmos,
            "original_utmos": scores[row["file_name"]], "kept": kept,
        }, indent=1, ensure_ascii=False) + "\n")
        logger.info(f"  first 60 s {head_utmos:.2f} vs {scores[row['file_name']]:.2f}: "
                    + ("kept" if kept else "original kept"))
    logger.success(f"retakes kept: {kept_count} this run; rebuild with build_release.py to cut the mp3s")


if __name__ == "__main__":
    main()
