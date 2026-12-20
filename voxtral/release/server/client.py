#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru"]
# ///
"""Synthesize one text with a Voxtral voice, rerolling takes that ran away.

Voxtral sometimes stops reading the text and loops or babbles until it runs out of
tokens, and the server answers 200 either way. The longer the text, the likelier it is:
the derived voices of this repo were selected as reliable up to about 30 s, okay up to
60 s, and a gamble beyond. This client catches the failure from the waveform alone (no
ASR needed) and asks again with a different noise seed, which is the only random draw in
the whole pipeline, so a new seed is a genuinely new take.

A take is rejected when either holds:

- it ran at least `RUNAWAY_FACTOR` (3x) longer than the voice's own speaking rate
  predicts for this text (`expected = words / words_per_second`, the rate measured for
  that voice during selection and stored in `voices.json`);
- it hit its token budget, i.e. it never ended by itself and was cut off. The budget is
  set to that same 3x so a runaway costs at most three times a good take instead of the
  full 327 s the server allows.

Example: `fr_julien` reads about 2.6 words/s, so a 40-word text should last about 15 s;
a take of 46 s or more is a runaway and gets rerolled, up to `--attempts` times. A take
that passes this check can still contain a misread word, which only an ASR pass would
catch (the selection pipeline used Whisper for that).

The request carries the settings every voice was selected under: cfg_alpha 2.0 and 16
Euler steps, through `extra_params`, which needs the patched server of this folder
(stock vllm-omni ignores the seed, so every reroll would come out identical).

Usage
-----
    uv run client.py --voice fr_julien --text "Bonjour, je suis le docteur Martin." -o out.wav
    uv run client.py --voice en_emma --text-file note.txt -o note.wav --attempts 8
"""
from __future__ import annotations

import io
import json
import math
import random
import sys
import urllib.error
import urllib.request
import wave
from pathlib import Path

import click
from loguru import logger

# Voxtral emits one audio frame per generated token at 12.5 Hz, so tokens / 12.5 = seconds.
FRAME_RATE_HZ = 12.5
# Same threshold as the selection pipeline's runaway check (voxtral/cloning/sweep.py
# in the source repo): three times the voice's own expected duration.
RUNAWAY_FACTOR = 3.0
# The server-side ceiling for one request (vllm-omni caps max_new_tokens at 4096).
SERVER_MAX_TOKENS = 4096
# Fallback pace for a voice missing from voices.json, roughly the median of all voices.
DEFAULT_WORDS_PER_SECOND = 2.5
# Unicode spaces French typography puts before ; : ! ? and inside guillemets. Voxtral
# degenerates on them (measured: median WER 47.7% -> 10.5% once they are plain spaces),
# so they are replaced before sending. Nothing else in the text is changed.
UNICODE_SPACES = "\u00a0\u2009\u202f\u2007\u2008\u205f\u3000"
# voices.json sits at the repo root, one level above this server/ folder.
DEFAULT_VOICES_JSON = Path(__file__).resolve().parent.parent / "voices.json"


def load_rate(*, voices_json: Path, voice: str) -> float:
    """Return the voice's measured words per second, or the fallback.

    Parameters
    ----------
    voices_json : Path
        The repo's voices.json (release id -> metadata with `words_per_second`).
    voice : str
        Release id of the voice, e.g. "fr_julien".

    Returns
    -------
    float
        Words per second used to predict a take's duration.
    """
    try:
        meta = json.loads(voices_json.read_text()).get(voice, {})
    except OSError:
        logger.warning(f"{voices_json} not found, using {DEFAULT_WORDS_PER_SECOND} words/s")
        return DEFAULT_WORDS_PER_SECOND
    rate = meta.get("words_per_second")
    # Mistral's voices that were not long-take tested have no measured rate (null).
    if not isinstance(rate, (int, float)) or not math.isfinite(rate) or rate <= 0:
        logger.info(f"no measured pace for {voice}, using {DEFAULT_WORDS_PER_SECOND} words/s")
        return DEFAULT_WORDS_PER_SECOND
    return float(rate)


def wav_seconds(*, payload: bytes) -> float:
    """Duration of a 16-bit PCM wav payload, in seconds.

    Parameters
    ----------
    payload : bytes
        The response body of a `response_format: wav` request.

    Returns
    -------
    float
        Duration in seconds.
    """
    with wave.open(io.BytesIO(payload)) as w:
        return w.getnframes() / w.getframerate()


def synthesize(*, url: str, text: str, voice: str, seed: int, cfg_alpha: float,
               euler_steps: int, max_new_tokens: int, timeout: float) -> bytes:
    """POST one speech request and return the wav bytes.

    Parameters
    ----------
    url : str
        Base URL of the server, e.g. "http://127.0.0.1:8003".
    text, voice : str
        What to say and with which voice (release id).
    seed : int
        Noise seed of this take; a different seed gives a different take.
    cfg_alpha : float
        Classifier-free guidance scale (2.0 = the selection setting).
    euler_steps : int
        Flow-matching steps per frame (16 = the selection setting).
    max_new_tokens : int
        Token budget, 12.5 per second of audio.
    timeout : float
        HTTP timeout in seconds.

    Returns
    -------
    bytes
        The wav file.
    """
    body = {
        "input": text,
        "voice": voice,
        "response_format": "wav",
        "max_new_tokens": max_new_tokens,
        # The patched server reads these three per request; see patches/.
        "extra_params": {"cfg_alpha": cfg_alpha, "voxtral_noise_seed": seed,
                         "voxtral_euler_steps": euler_steps},
    }
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/audio/speech", data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise click.ClickException(
            f"server answered {error.code}: {error.read()[:500].decode('utf-8', 'replace')}")


@click.command()
@click.option("--voice", required=True, help="Release id of the voice, e.g. fr_julien (see voices.json).")
@click.option("--text", default=None, help="Text to read.")
@click.option("--text-file", type=click.Path(exists=True, dir_okay=False, path_type=Path),
              default=None, help="Read the text from this file instead of --text.")
@click.option("-o", "--output", type=click.Path(dir_okay=False, path_type=Path), required=True,
              help="Where to write the wav.")
@click.option("--url", default="http://127.0.0.1:8003", show_default=True, help="Server base URL.")
@click.option("--attempts", default=5, show_default=True,
              help="Takes to try before giving up (the best one is kept anyway).")
@click.option("--seed", default=None, type=int,
              help="Seed of the first take; later takes add 1, 2, ... Random when unset.")
@click.option("--cfg-alpha", default=2.0, show_default=True,
              help="Guidance scale; the voices were selected at 2.0, usable 1.5 to 2.0.")
@click.option("--euler-steps", default=16, show_default=True,
              help="Flow-matching steps per frame; the voices were selected at 16.")
@click.option("--voices-json", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_VOICES_JSON, show_default=True, help="Per-voice metadata.")
@click.option("--timeout", default=600.0, show_default=True, help="HTTP timeout per take, seconds.")
def main(voice: str, text: str | None, text_file: Path | None, output: Path, url: str,
         attempts: int, seed: int | None, cfg_alpha: float, euler_steps: int,
         voices_json: Path, timeout: float) -> None:
    """Synthesize TEXT with VOICE, rerolling runaway takes with a new seed."""
    if (text is None) == (text_file is None):
        raise click.UsageError("give exactly one of --text and --text-file")
    text = text if text is not None else text_file.read_text()
    for space in UNICODE_SPACES:
        text = text.replace(space, " ")
    text = " ".join(text.split())
    words = len(text.split())
    if not words:
        raise click.UsageError("the text is empty")

    rate = load_rate(voices_json=voices_json, voice=voice)
    expected = words / rate
    budget = min(SERVER_MAX_TOKENS, math.ceil(expected * RUNAWAY_FACTOR * FRAME_RATE_HZ) + 25)
    if expected > 60:
        logger.warning(f"about {expected:.0f} s of speech expected: past 60 s takes get unreliable, "
                       f"splitting the text into shorter requests is safer")
    seed = seed if seed is not None else random.randrange(2**31)

    # Keep the least bad take in case every attempt fails, so the caller still gets audio
    # (shortest stretch first: a take cut at the budget is the worst kind).
    best: tuple[float, bytes] | None = None
    for attempt in range(attempts):
        take_seed = seed + attempt
        payload = synthesize(url=url, text=text, voice=voice, seed=take_seed, cfg_alpha=cfg_alpha,
                             euler_steps=euler_steps, max_new_tokens=budget, timeout=timeout)
        seconds = wav_seconds(payload=payload)
        stretch = seconds / expected
        # One frame of slack: the budget counts tokens, the wav counts samples.
        at_ceiling = seconds * FRAME_RATE_HZ >= budget - 1
        runaway = at_ceiling or stretch >= RUNAWAY_FACTOR
        logger.info(f"take {attempt + 1}/{attempts} seed {take_seed}: {seconds:.1f} s for "
                    f"{words} words (expected {expected:.1f} s, x{stretch:.2f})"
                    + (" -> runaway, rerolling" if runaway else ""))
        if not runaway:
            output.write_bytes(payload)
            logger.success(f"wrote {output}")
            return
        if best is None or stretch < best[0]:
            best = (stretch, payload)
    output.write_bytes(best[1])
    logger.error(f"every take ran away; wrote the least bad one (x{best[0]:.2f}) to {output}")
    sys.exit(1)


if __name__ == "__main__":
    main()
