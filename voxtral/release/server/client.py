#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "numpy", "scipy", "onnxruntime", "kaldi-native-fbank", "huggingface_hub"]
# ///
"""Synthesize one text with a Voxtral voice, rerolling takes that went wrong.

Voxtral sometimes stops reading the text and loops, drones or babbles until it runs out
of tokens, and the derived voices can also slide toward another speaker over a long
take. The server answers 200 either way. The longer the text, the likelier it is: the
derived voices of this repo were selected as reliable up to about 30 s, okay up to 60 s,
and a gamble beyond. This client checks every take without any ASR and asks again with
a different noise seed, which is the only random draw in the whole pipeline, so a new
seed is a genuinely new take.

Gates (a take fails when any of them trips)
-------------------------------------------
Every take, always:

- `runaway`: the take lasted at least `RUNAWAY_FACTOR` (3x) what the voice's own
  speaking rate predicts for this text (`expected = words / words_per_second`, the rate
  measured for that voice during selection and stored in `voices.json`), or it hit its
  token budget, i.e. it never ended by itself. The budget is set to that same 3x so a
  runaway costs at most three times a good take instead of the full 327 s the server
  allows.
- `too_long` / `too_short`: on texts expected to last at least `PACE_MIN_SECONDS`, a
  take outside `PACE_LOW` to `PACE_HIGH` times the expected length. Too long means
  pauses, stalls or extra babble; too short means part of the text was skipped. Short
  texts are exempt because the silence at both ends alone moves a 3 s take by 20%.

When the server writes code dumps (`--check-codes`, on by default):

- `codes:<verdict>`: the semantic codes the model emitted, read back from the dump the
  patched server writes per request (`VOXTRAL_CODE_DUMP_DIR`, set in
  docker-compose.yml), judged by `code_loops.py`, the same detector the voice selection
  used: `collapse` (the model fell onto a handful of codes and drones), `monotonous`,
  `held` (one code held more than 1.6 s), `loop` (a repeating unit), `truncated` (cut by
  the token budget). This sees a derailment of plausible length that the duration
  gates miss. When the dump directory is not where the client looks (server on another
  machine, stock server), this gate gives no verdict and a warning, never a failure.

With `--check-drift` (off by default, since it loads a 28 MB speaker model on CPU):

- `drift`: on takes of at least `--drift-min-seconds` (default 30 s), the CAM++ speaker
  cosine between the first and the last 15 s is under `--drift-threshold` (default
  0.45, the selection gate). Same model and same measure as the selection
  (`campplus.py`). For scale: every kept voice scored at least 0.75 on all 13 of its
  60 s selection takes, two takes of one voice score about 0.92, two different voices
  about 0.20.

Example: `fr_julien` reads about 2.6 words/s, so a 100-word text should last about 38 s.
A take of 115 s or more is a `runaway`; one of 80 s is `too_long`; one of 15 s is
`too_short`; a 40 s take whose last 15 s sound like another speaker (cosine 0.30 vs the
first 15 s) is `drift`. Each of these is rerolled, up to `--attempts` takes in all.

The first take that passes every gate is written. When none does, the least bad one is
written and the exit status is 1: fewest failed gates other than drift first, then the
highest head-vs-tail similarity, then the length closest to the expected one. A take
that passes can still contain a misread word, which only an ASR pass would catch (the
selection pipeline used Whisper for that); this client does not run one.

The request carries the settings every voice was selected under: cfg_alpha 2.0 and 16
Euler steps, through `extra_params`, which needs the patched server of this folder
(stock vllm-omni ignores the seed, so every reroll would come out identical).

`campplus.py` and `code_loops.py` are copied next to this file by the release build
(their home is `voxtral/cloning/` of the UltiMed-ASR-FR-v2-Voxtral repo); in that
source repo they are found through the fallback path below.

Usage
-----
    uv run client.py --voice fr_julien --text "Bonjour, je suis le docteur Martin." -o out.wav
    uv run client.py --voice en_emma --text-file note.txt -o note.wav --check-drift --attempts 8

Written with Claude Code.
"""
from __future__ import annotations

import io
import json
import math
import os
import random
import secrets
import sys
import urllib.error
import urllib.request
import wave
from dataclasses import dataclass, field
from pathlib import Path

import click
import numpy as np
from loguru import logger

HERE = Path(__file__).resolve().parent
# In the release, campplus.py and code_loops.py sit next to this file (sys.path[0]). In
# the source repo (voxtral/release/server/) they live in voxtral/cloning/.
if (HERE.parent.parent / "cloning" / "code_loops.py").is_file():
    sys.path.append(str(HERE.parent.parent / "cloning"))

import code_loops  # noqa: E402
from campplus import DRIFT_GATE, DRIFT_SECONDS, head_tail_similarity, load_campplus  # noqa: E402

# Voxtral emits one audio frame per generated token at 12.5 Hz, so tokens / 12.5 = seconds.
FRAME_RATE_HZ = code_loops.FRAME_RATE_HZ
# Same threshold as the selection pipeline's runaway check (voxtral/cloning/sweep.py
# in the source repo): three times the voice's own expected duration.
RUNAWAY_FACTOR = 3.0
# Pace window, as a multiple of the expected length. Looser than the selection's
# 0.6 to 1.5, which compared takes of one known passage against each other: here the
# expectation comes from a word count, and a text full of numbers or acronyms
# ("HbA1c 7,2 %" is 2 words but about 8 spoken) legitimately runs long.
PACE_HIGH = 2.0
PACE_LOW = 0.5
# Texts expected shorter than this skip the pace gates (edge silence dominates them).
PACE_MIN_SECONDS = 10.0
# The server-side ceiling for one request (vllm-omni caps max_new_tokens at 4096).
SERVER_MAX_TOKENS = 4096
# Fallback pace for a voice missing from voices.json, roughly the median of all voices.
DEFAULT_WORDS_PER_SECOND = 2.5
# Unicode spaces French typography puts before ; : ! ? and inside guillemets. Voxtral
# degenerates on them (measured: median WER 47.7% -> 10.5% once they are plain spaces),
# so they are replaced before sending. Nothing else in the text is changed.
UNICODE_SPACES = "\u00a0\u2009\u202f\u2007\u2008\u205f\u3000"
# voices.json sits at the repo root, one level above this server/ folder.
DEFAULT_VOICES_JSON = HERE.parent / "voices.json"
# docker-compose.yml mounts ./cache as /cache and sets VOXTRAL_CODE_DUMP_DIR to
# /cache/code_dumps, so the dumps of a local server land here.
DEFAULT_CODE_DUMP_DIR = HERE / "cache" / "code_dumps"


@dataclass
class Take:
    """One synthesized take and what the gates said about it.

    Attributes
    ----------
    seed : int
        Noise seed it was drawn with.
    payload : bytes
        The wav file as the server sent it.
    seconds : float
        Its duration.
    stretch : float
        `seconds / expected`: 1.0 is exactly the voice's usual pace for this text.
    drift : float
        CAM++ cosine of its first vs last 15 s, NaN when not measured (drift check off,
        or take shorter than `--drift-min-seconds`).
    failures : list[str]
        Gates it tripped, e.g. ["too_long", "codes:collapse"]; empty when it passes.
    """

    seed: int
    payload: bytes
    seconds: float
    stretch: float
    drift: float = float("nan")
    failures: list[str] = field(default_factory=list)

    def badness(self) -> tuple[int, float, float]:
        """Sort key, smaller is better, used only when every take failed.

        Returns
        -------
        tuple[int, float, float]
            (failed gates other than drift, minus the drift similarity, distance of the
            length from the expected one in log space). An unmeasured drift counts as
            1.0, i.e. no evidence of drift. Example: a take failing only `drift` at 0.40
            beats one failing `too_long` with drift 0.90, and between two drifted takes
            the 0.40 one beats the 0.30 one.
        """
        hard = sum(1 for failure in self.failures if failure != "drift")
        drift = self.drift if math.isfinite(self.drift) else 1.0
        return hard, -drift, abs(math.log(max(self.stretch, 1e-6)))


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


def decode_wav(*, payload: bytes) -> tuple[np.ndarray, int]:
    """Decode a PCM wav payload to mono float samples.

    Parameters
    ----------
    payload : bytes
        The response body of a `response_format: wav` request (16-bit PCM, 24 kHz).

    Returns
    -------
    tuple[np.ndarray, int]
        Samples in [-1, 1], shape (n,), and the sample rate.
    """
    with wave.open(io.BytesIO(payload)) as w:
        width, channels, rate = w.getsampwidth(), w.getnchannels(), w.getframerate()
        frames = w.readframes(w.getnframes())
    if width != 2:
        raise click.ClickException(f"expected 16-bit PCM from the server, got {8 * width}-bit")
    samples = np.frombuffer(frames, dtype="<i2").astype(np.float64) / 32768.0
    return samples.reshape(-1, channels).mean(axis=1), rate


def duration_gates(*, seconds: float, expected: float, budget: int) -> tuple[float, list[str]]:
    """The gates that need only the take's length.

    Parameters
    ----------
    seconds : float
        Length of the take.
    expected : float
        Length the voice's pace predicts for the text.
    budget : int
        Token budget the take was requested with.

    Returns
    -------
    tuple[float, list[str]]
        The stretch (`seconds / expected`) and the tripped gates among `runaway`,
        `too_long`, `too_short`. Example: expected 38 s, a 120 s take that hit its budget
        gives (3.16, ["runaway", "too_long"]).
    """
    stretch = seconds / expected
    failures = []
    # One frame of slack: the budget counts tokens, the wav counts samples.
    at_ceiling = seconds * FRAME_RATE_HZ >= budget - 1
    if at_ceiling or stretch >= RUNAWAY_FACTOR:
        failures.append("runaway")
    if expected >= PACE_MIN_SECONDS:
        if stretch > PACE_HIGH:
            failures.append("too_long")
        elif stretch < PACE_LOW:
            failures.append("too_short")
    return stretch, failures


def code_gates(*, dump: Path) -> list[str] | None:
    """Judge a take on the codes the server dumped for it, then delete the dump.

    Parameters
    ----------
    dump : Path
        `<dump dir>/<tag>.i16`.

    Returns
    -------
    list[str] | None
        Tripped verdicts prefixed with "codes:", e.g. ["codes:collapse", "codes:held"];
        None when there was no dump to judge (no verdict, not a failure).
    """
    verdict = code_loops.inspect_dump(dump)
    # The server appends to <tag>.i16, so the file must go once read; the tag is unique
    # per take anyway, this only keeps the folder from filling up.
    dump.unlink(missing_ok=True)
    if verdict.frames == 0:
        return None
    return [f"codes:{name}" for name in verdict.verdicts]


def synthesize(*, url: str, text: str, voice: str, seed: int, cfg_alpha: float,
               euler_steps: int, max_new_tokens: int, timeout: float,
               dump_tag: str | None) -> bytes:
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
    dump_tag : str | None
        Ask the server to dump this take's codes to `<VOXTRAL_CODE_DUMP_DIR>/<tag>.i16`;
        None for no dump.

    Returns
    -------
    bytes
        The wav file.
    """
    # The patched server reads these per request; see patches/.
    extra = {"cfg_alpha": cfg_alpha, "voxtral_noise_seed": seed, "voxtral_euler_steps": euler_steps}
    if dump_tag is not None:
        extra["voxtral_dump_codes"] = dump_tag
    body = {
        "input": text,
        "voice": voice,
        "response_format": "wav",
        "max_new_tokens": max_new_tokens,
        "extra_params": extra,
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
@click.option("--attempts", default=5, show_default=True, type=click.IntRange(min=1),
              help="Takes to try at most, the first included (the least bad one is kept anyway).")
@click.option("--seed", default=None, type=int,
              help="Seed of the first take; later takes add 1, 2, ... Random when unset.")
@click.option("--cfg-alpha", default=2.0, show_default=True,
              help="Guidance scale; the voices were selected at 2.0, usable 1.5 to 2.0.")
@click.option("--euler-steps", default=16, show_default=True,
              help="Flow-matching steps per frame; the voices were selected at 16.")
@click.option("--check-codes/--no-check-codes", default=True, show_default=True,
              help="Judge each take on its dumped semantic codes (loops, drones, stalls).")
@click.option("--code-dump-dir", type=click.Path(file_okay=False, path_type=Path),
              default=DEFAULT_CODE_DUMP_DIR, show_default=True,
              help="Host path of the server's VOXTRAL_CODE_DUMP_DIR.")
@click.option("--check-drift", is_flag=True,
              help="Reroll long takes whose voice drifted (CAM++ head vs tail similarity).")
@click.option("--drift-min-seconds", default=2 * DRIFT_SECONDS, show_default=True,
              type=click.FloatRange(min=2 * DRIFT_SECONDS),
              help="Only takes at least this long are checked for drift.")
@click.option("--drift-threshold", default=DRIFT_GATE, show_default=True,
              help="Head vs tail similarity under which a take counts as drifted.")
@click.option("--voices-json", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_VOICES_JSON, show_default=True, help="Per-voice metadata.")
@click.option("--timeout", default=600.0, show_default=True, help="HTTP timeout per take, seconds.")
def main(voice: str, text: str | None, text_file: Path | None, output: Path, url: str,
         attempts: int, seed: int | None, cfg_alpha: float, euler_steps: int,
         check_codes: bool, code_dump_dir: Path, check_drift: bool, drift_min_seconds: float,
         drift_threshold: float, voices_json: Path, timeout: float) -> None:
    """Synthesize TEXT with VOICE, rerolling takes that fail a gate with a new seed."""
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

    if check_codes:
        try:
            # The patched server writes into this folder but does not create it.
            code_dump_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.warning(f"cannot use {code_dump_dir} for code dumps ({error}), code gate off")
            check_codes = False
    session = None  # CAM++ is loaded on the first take long enough to be judged
    warned_no_dump = False

    takes: list[Take] = []
    for attempt in range(attempts):
        take_seed = seed + attempt
        # Unique per take so concurrent clients and rerolls never append to one file.
        tag = f"client_{os.getpid()}_{take_seed}_{secrets.token_hex(4)}" if check_codes else None
        payload = synthesize(url=url, text=text, voice=voice, seed=take_seed, cfg_alpha=cfg_alpha,
                             euler_steps=euler_steps, max_new_tokens=budget, timeout=timeout,
                             dump_tag=tag)
        samples, sample_rate = decode_wav(payload=payload)
        seconds = len(samples) / sample_rate
        stretch, failures = duration_gates(seconds=seconds, expected=expected, budget=budget)
        take = Take(seed=take_seed, payload=payload, seconds=seconds, stretch=stretch, failures=failures)

        if tag is not None:
            verdicts = code_gates(dump=code_dump_dir / f"{tag}.i16")
            if verdicts is None and not warned_no_dump:
                warned_no_dump = True
                logger.warning(f"no code dump in {code_dump_dir}: is the server local, patched, and "
                               f"started with VOXTRAL_CODE_DUMP_DIR? Code gate gives no verdict")
            take.failures += verdicts or []

        if check_drift and seconds >= drift_min_seconds:
            if session is None:
                session = load_campplus(None)
            take.drift = head_tail_similarity(session=session, samples=samples, rate=sample_rate)
            if take.drift < drift_threshold:
                take.failures.append("drift")

        takes.append(take)
        drift_note = f", drift {take.drift:.2f}" if math.isfinite(take.drift) else ""
        logger.info(f"take {attempt + 1}/{attempts} seed {take_seed}: {seconds:.1f} s for {words} words "
                    f"(expected {expected:.1f} s, x{stretch:.2f}{drift_note})"
                    + (f" -> {', '.join(take.failures)}, rerolling" if take.failures else ""))
        if not take.failures:
            output.write_bytes(payload)
            logger.success(f"wrote {output}")
            return

    best = min(takes, key=Take.badness)
    output.write_bytes(best.payload)
    logger.error(f"every take failed; wrote the least bad one (seed {best.seed}, "
                 f"{', '.join(best.failures)}) to {output}")
    sys.exit(1)


if __name__ == "__main__":
    main()
