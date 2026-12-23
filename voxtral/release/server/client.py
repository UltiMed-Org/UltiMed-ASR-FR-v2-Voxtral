#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "numpy", "scipy", "onnxruntime", "kaldi-native-fbank", "huggingface_hub",
#                 "torch", "torchaudio"]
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

With `--check-utmos` (on by default; `--no-check-utmos` skips it, e.g. on a box where
the torch download or a slow CPU is not worth it):

- `utmos`: the take's naturalness, as UTMOS22 strong predicts it, is under
  `--utmos-threshold` (default 3.3). UTMOS is a mean opinion score from 1 to 5 learned
  from listener ratings of synthetic speech; it needs no reference text. Some takes
  come out with a faint static or a less natural delivery, and two takes of one voice
  can differ, which neither the duration nor the code gates see. The threshold was set
  by ear: on 675 French Voxtral clips UTMOS ranked the takes the way a listener did
  (the DNSMOS scores tried alongside did not), and 3.3 is where the bad ones started.
  UTMOS was trained on English listening tests, so in the other languages its scale is
  less certain: a language can sit lower or higher as a whole. The score also falls
  as the scored clip grows: one 60 s French take scored 3.23 in 5 s windows, 3.11 in
  10 s, 2.83 in 30 s and 2.68 whole. The threshold was set on clips of 2 to 7 s
  (median 3 s), so only the first `--utmos-seconds` (default 10 s) of a take are
  scored and stand for the whole take, in windows of `UTMOS_WINDOW_SECONDS` (5 s)
  averaged by duration (10 s = two 5 s windows). `--utmos-seconds 0` scores the whole
  take in those windows instead: fairer to a take whose static starts late, but a
  long take then fails more often (75 s takes that sounded fine still scored under
  3.3), and the rest of a take is the job of the other gates. Example: a 38 s take
  whose first 10 s score 3.5 passes with the default, whatever its last 28 s score. Cost: the model (103 M parameters, a
  392 MB download into `$TORCH_HOME` on first use) loads once, on the first take. On
  an RTX 3090 Ti it runs about 220x realtime in 0.55 GB of VRAM, so a 60 s take costs
  about 0.3 s and fits next to the server's 17 GB; on CPU about 28x realtime with 8
  threads (`--utmos-threads`: more threads oversubscribe, 36 of them ran at 1x).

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
first 15 s) is `drift`; a 38 s take that passes all of those but scores UTMOS 2.9 (it
sounds buzzy) is `utmos`. Each of these is rerolled, up to `--attempts` takes in all.

The first take that passes every gate is written. When none does, the least bad one is
written and the exit status is 1: fewest failed gates other than drift and utmos first
(the take says the whole text), then a take that did not drift, then the highest UTMOS,
then the highest head-vs-tail similarity, then the length closest to the expected one.
E.g. six takes of a voice that all score under 3.3 but pass everything else: the one
with the best UTMOS is written. A take
that passes can still contain a misread word, which only an ASR pass would catch (the
selection pipeline used Whisper for that); this client does not run one.

The request carries the settings every voice was selected under: cfg_alpha 2.0 and 16
Euler steps, through `extra_params`, which needs the patched server of this folder
(stock vllm-omni ignores the seed, so every reroll would come out identical).

`campplus.py` and `code_loops.py` are copied next to this file by the release build
(their home is `voxtral/cloning/` of the UltiMed-ASR-FR-v2-Voxtral repo); in that
source repo they are found through the fallback path below. The UTMOS loading and
scoring below (`load_utmos`, `utmos_score`) follow `05_generate_audio/05_qc_mos_scores.py`
of the UltiMed-ASR-FR-v1-scripts repo, copied rather than imported because this file
ships alone; `voxtral/release/build_release.py` reuses them from here to score the
release samples, so the two always agree.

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
# UTMOS gate. 3.3 was set by ear on French Voxtral takes (see the module docstring).
UTMOS_THRESHOLD = 3.3
# Longest window scored in one pass; longer clips are split (see utmos_windows). The
# 3.3 threshold was set on 2 to 7 s clips and the score falls as the scored clip grows
# (about 0.4 lower whole than in 5 s windows on a 60 s take), so the windows stay that short.
UTMOS_WINDOW_SECONDS = 5.0
# Only the head of a take is scored (see the module docstring); 0 scores the whole take.
UTMOS_SECONDS = 10.0
UTMOS_THREADS = 8
# Pinned tag of tarepan/SpeechMOS, the packaging of UTMOS22 strong (SaruLab, VoiceMOS 2022).
UTMOS_HUB_REPO = "tarepan/SpeechMOS:v1.2.0"
# Gates that judge how a take sounds rather than whether it says the text, ranked after
# the others when every take failed (see Take.badness).
SOFT_GATES = ("drift", "utmos")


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
    utmos : float
        UTMOS22 naturalness score, 1 (bad) to 5 (excellent), NaN when not measured
        (`--no-check-utmos`).
    failures : list[str]
        Gates it tripped, e.g. ["too_long", "codes:collapse"]; empty when it passes.
    """

    seed: int
    payload: bytes
    seconds: float
    stretch: float
    drift: float = float("nan")
    utmos: float = float("nan")
    failures: list[str] = field(default_factory=list)

    def badness(self) -> tuple[int, bool, float, float, float]:
        """Sort key, smaller is better, used only when every take failed.

        Returns
        -------
        tuple[int, bool, float, float, float]
            (failed gates other than the soft ones `drift` and `utmos`, whether it
            drifted, minus the UTMOS, minus the drift similarity, distance of the length
            from the expected one in log space). The soft gates judge how a take sounds,
            the others whether it says the text at all, hence the order. An unmeasured
            UTMOS counts as 0 (all takes tie when the gate is off) and an unmeasured
            drift as 1.0, i.e. no evidence of drift. Examples: a take failing only
            `drift` at 0.40 beats one failing `too_long` with drift 0.90; a take failing
            only `utmos` at 3.1 beats one failing `drift`; two takes failing only
            `utmos`, at 2.9 and 3.2, rank the 3.2 one first.
        """
        hard = sum(1 for failure in self.failures if failure not in SOFT_GATES)
        utmos = self.utmos if math.isfinite(self.utmos) else 0.0
        drift = self.drift if math.isfinite(self.drift) else 1.0
        return hard, "drift" in self.failures, -utmos, -drift, abs(math.log(max(self.stretch, 1e-6)))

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


def load_utmos(*, device: str, threads: int) -> tuple[object, str]:
    """Load UTMOS22 strong through torch hub (downloaded into `$TORCH_HOME` once).

    Parameters
    ----------
    device : str
        "auto" (CUDA when available, else CPU), "cuda" or "cpu".
    threads : int
        CPU threads torch may use. More than about 8 oversubscribes and runs slower:
        on a 36-thread box a 60 s take went from 28x realtime at 8 threads to 1x at 36.

    Returns
    -------
    tuple[object, str]
        The model in eval mode on its device, and the device actually used.
    """
    # Imported here, not at the top, so a run with --no-check-utmos never pays the
    # torch import (about 2 s) and the build scripts can import this module cheaply.
    import torch

    torch.set_num_threads(threads)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"loading UTMOS22 strong on {device} ({UTMOS_HUB_REPO})")
    model = torch.hub.load(UTMOS_HUB_REPO, "utmos22_strong", trust_repo=True)
    return model.eval().to(device), device


def utmos_windows(*, n_samples: int, rate: int) -> list[tuple[int, int]]:
    """Split a clip into equal windows of at most `UTMOS_WINDOW_SECONDS`.

    Parameters
    ----------
    n_samples : int
        Length of the clip in samples.
    rate : int
        Its sample rate.

    Returns
    -------
    list[tuple[int, int]]
        (start, stop) sample indices. Example at 24 kHz with 5 s windows: a 12 s clip
        (288,000 samples) gives 3 windows of 4 s, [(0, 96000), (96000, 192000),
        (192000, 288000)], rather than 5 + 5 + 2, so no window is a scrap scored on
        little context.
    """
    window = int(UTMOS_WINDOW_SECONDS * rate)
    count = max(1, math.ceil(n_samples / window))
    edges = np.linspace(0, n_samples, count + 1).round().astype(int)
    return list(zip(edges[:-1].tolist(), edges[1:].tolist()))


def utmos_score(*, model: object, device: str, samples: np.ndarray, rate: int) -> float:
    """Score one mono clip with UTMOS22 strong.

    Parameters
    ----------
    model : object
        From `load_utmos`.
    device : str
        Its device.
    samples : np.ndarray
        Mono samples in [-1, 1], shape (n,).
    rate : int
        Their sample rate; the model resamples to 16 kHz itself.

    Returns
    -------
    float
        The duration-weighted mean of the window scores, rounded to 3 decimals. Short
        windows put a long take on the scale the threshold was set on (see
        `UTMOS_WINDOW_SECONDS`), and keep the attention matrix small (its memory grows
        with the square of the length).
    """
    import torch

    # No seed needed: UTMOS22 in eval mode is deterministic (one clip scored 3 times
    # gives identical scores, on cuda and on cpu; cuda and cpu differ by about 1e-4),
    # so a take keeps its score across runs and machines.
    scores, weights = [], []
    with torch.no_grad():
        for start, stop in utmos_windows(n_samples=len(samples), rate=rate):
            wave = torch.from_numpy(np.ascontiguousarray(samples[start:stop], dtype=np.float32))
            scores.append(float(model(wave.unsqueeze(0).to(device), rate).item()))
            weights.append(stop - start)
    return round(float(np.average(scores, weights=weights)), 3)


def clean_text(*, text: str) -> str:
    """Normalize the spaces of a text the way the server needs it.

    Parameters
    ----------
    text : str
        Text as written, e.g. "Tension : 12/8 ; pouls 80 !" with French narrow spaces.

    Returns
    -------
    str
        The same words separated by single plain spaces ("Tension : 12/8 ; pouls 80 !").
    """
    for space in UNICODE_SPACES:
        text = text.replace(space, " ")
    return " ".join(text.split())


@dataclass
class Gates:
    """Which optional gates run, their settings, and the models they load once.

    The duration gates always run. The models (CAM++ for drift, UTMOS for naturalness)
    are loaded on the first take that needs them and then reused for every later take
    and every later call of `reroll` with the same Gates.

    Attributes
    ----------
    code_dump_dir : Path | None
        Host path of the server's VOXTRAL_CODE_DUMP_DIR; None turns the code gate off.
    drift_min_seconds : float | None
        Takes at least this long are checked for drift; None turns the drift gate off.
    drift_threshold : float
        Head vs tail similarity under which a take counts as drifted.
    utmos_threshold : float | None
        UTMOS under which a take is rerolled; None turns the UTMOS gate off.
    utmos_device : str
        "auto", "cuda" or "cpu".
    utmos_threads : int
        CPU threads for UTMOS.
    utmos_seconds : float
        Only the first this many seconds are scored and stand for the whole clip; 0
        scores the whole clip. Example at 24 kHz with 10: a 38 s take (912,000
        samples) is scored on its first 240,000 samples, as two 5 s windows.
    """

    code_dump_dir: Path | None = None
    drift_min_seconds: float | None = None
    drift_threshold: float = DRIFT_GATE
    utmos_threshold: float | None = UTMOS_THRESHOLD
    utmos_device: str = "auto"
    utmos_threads: int = UTMOS_THREADS
    utmos_seconds: float = UTMOS_SECONDS
    _campplus: object = field(default=None, repr=False)
    _utmos: tuple[object, str] | None = field(default=None, repr=False)
    _warned_no_dump: bool = field(default=False, repr=False)

    def utmos(self, *, samples: np.ndarray, rate: int) -> float:
        """UTMOS of a clip's first `utmos_seconds`, loading the model on first use."""
        if self._utmos is None:
            self._utmos = load_utmos(device=self.utmos_device, threads=self.utmos_threads)
        model, device = self._utmos
        if self.utmos_seconds > 0:
            samples = samples[:int(self.utmos_seconds * rate)]
        return utmos_score(model=model, device=device, samples=samples, rate=rate)

    def judge(self, *, take: Take, samples: np.ndarray, rate: int, tag: str | None) -> None:
        """Run the optional gates on a take, filling its scores and failures in place."""
        if tag is not None and self.code_dump_dir is not None:
            verdicts = code_gates(dump=self.code_dump_dir / f"{tag}.i16")
            if verdicts is None and not self._warned_no_dump:
                self._warned_no_dump = True
                logger.warning(f"no code dump in {self.code_dump_dir}: is the server local, patched, "
                               f"and started with VOXTRAL_CODE_DUMP_DIR? Code gate gives no verdict")
            take.failures += verdicts or []

        if self.drift_min_seconds is not None and take.seconds >= self.drift_min_seconds:
            if self._campplus is None:
                self._campplus = load_campplus(None)
            take.drift = head_tail_similarity(session=self._campplus, samples=samples, rate=rate)
            if take.drift < self.drift_threshold:
                take.failures.append("drift")

        # Scored even on takes that already failed: when every take fails, the least bad
        # one is picked partly on this score.
        if self.utmos_threshold is not None:
            take.utmos = self.utmos(samples=samples, rate=rate)
            if take.utmos < self.utmos_threshold:
                take.failures.append("utmos")


def reroll(*, url: str, text: str, voice: str, words_per_second: float, attempts: int, seed: int,
           cfg_alpha: float, euler_steps: int, timeout: float, gates: Gates) -> tuple[Take, bool]:
    """Synthesize a text, rerolling takes that fail a gate with the next seed.

    Parameters
    ----------
    url : str
        Base URL of the server.
    text : str
        Text to read, already through `clean_text`.
    voice : str
        Voice id the server knows.
    words_per_second : float
        The voice's pace, from `load_rate`; predicts the take's length.
    attempts : int
        Takes to try at most, the first included.
    seed : int
        Seed of the first take; take k uses seed + k.
    cfg_alpha, euler_steps : float, int
        Sampling settings, see `synthesize`.
    timeout : float
        HTTP timeout per take.
    gates : Gates
        Optional gates and their loaded models.

    Returns
    -------
    tuple[Take, bool]
        The first take that passed and True, or the least bad take (`Take.badness`)
        and False when all `attempts` failed.
    """
    words = len(text.split())
    expected = words / words_per_second
    budget = min(SERVER_MAX_TOKENS, math.ceil(expected * RUNAWAY_FACTOR * FRAME_RATE_HZ) + 25)
    if expected > 60:
        logger.warning(f"about {expected:.0f} s of speech expected: past 60 s takes get unreliable, "
                       f"splitting the text into shorter requests is safer")

    takes: list[Take] = []
    for attempt in range(attempts):
        take_seed = seed + attempt
        # Unique per take so concurrent clients and rerolls never append to one file.
        tag = (f"client_{os.getpid()}_{take_seed}_{secrets.token_hex(4)}"
               if gates.code_dump_dir is not None else None)
        payload = synthesize(url=url, text=text, voice=voice, seed=take_seed, cfg_alpha=cfg_alpha,
                             euler_steps=euler_steps, max_new_tokens=budget, timeout=timeout,
                             dump_tag=tag)
        samples, sample_rate = decode_wav(payload=payload)
        seconds = len(samples) / sample_rate
        stretch, failures = duration_gates(seconds=seconds, expected=expected, budget=budget)
        take = Take(seed=take_seed, payload=payload, seconds=seconds, stretch=stretch, failures=failures)
        gates.judge(take=take, samples=samples, rate=sample_rate, tag=tag)

        takes.append(take)
        notes = "".join([f", drift {take.drift:.2f}" if math.isfinite(take.drift) else "",
                         f", utmos {take.utmos:.2f}" if math.isfinite(take.utmos) else ""])
        logger.info(f"take {attempt + 1}/{attempts} seed {take_seed}: {seconds:.1f} s for {words} words "
                    f"(expected {expected:.1f} s, x{stretch:.2f}{notes})"
                    + (f" -> {', '.join(take.failures)}, rerolling" if take.failures else ""))
        if not take.failures:
            return take, True
    return min(takes, key=Take.badness), False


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
@click.option("--check-utmos/--no-check-utmos", default=True, show_default=True,
              help="Reroll takes that sound unnatural (UTMOS22 under --utmos-threshold).")
@click.option("--utmos-threshold", default=UTMOS_THRESHOLD, show_default=True,
              help="UTMOS under which a take is rerolled (set by ear on French takes).")
@click.option("--utmos-seconds", default=UTMOS_SECONDS, show_default=True,
              type=click.FloatRange(min=0),
              help="Score only the first N seconds of a take, standing for the whole take; "
                   "0 scores the whole take (in 5 s windows).")
@click.option("--utmos-device", type=click.Choice(["auto", "cuda", "cpu"]), default="auto",
              show_default=True, help="Where UTMOS runs; auto = CUDA when available.")
@click.option("--utmos-threads", default=UTMOS_THREADS, show_default=True, type=click.IntRange(min=1),
              help="CPU threads for UTMOS (more than about 8 runs slower).")
@click.option("--voices-json", type=click.Path(dir_okay=False, path_type=Path),
              default=DEFAULT_VOICES_JSON, show_default=True, help="Per-voice metadata.")
@click.option("--timeout", default=600.0, show_default=True, help="HTTP timeout per take, seconds.")
def main(voice: str, text: str | None, text_file: Path | None, output: Path, url: str,
         attempts: int, seed: int | None, cfg_alpha: float, euler_steps: int,
         check_codes: bool, code_dump_dir: Path, check_drift: bool, drift_min_seconds: float,
         drift_threshold: float, check_utmos: bool, utmos_threshold: float, utmos_device: str,
         utmos_seconds: float, utmos_threads: int, voices_json: Path, timeout: float) -> None:
    """Synthesize TEXT with VOICE, rerolling takes that fail a gate with a new seed."""
    if (text is None) == (text_file is None):
        raise click.UsageError("give exactly one of --text and --text-file")
    text = clean_text(text=text if text is not None else text_file.read_text())
    if not text:
        raise click.UsageError("the text is empty")

    if check_codes:
        try:
            # The patched server writes into this folder but does not create it.
            code_dump_dir.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.warning(f"cannot use {code_dump_dir} for code dumps ({error}), code gate off")
            check_codes = False
    gates = Gates(code_dump_dir=code_dump_dir if check_codes else None,
                  drift_min_seconds=drift_min_seconds if check_drift else None,
                  drift_threshold=drift_threshold,
                  utmos_threshold=utmos_threshold if check_utmos else None,
                  utmos_device=utmos_device, utmos_threads=utmos_threads,
                  utmos_seconds=utmos_seconds)
    take, passed = reroll(url=url, text=text, voice=voice,
                          words_per_second=load_rate(voices_json=voices_json, voice=voice),
                          attempts=attempts, seed=seed if seed is not None else random.randrange(2**31),
                          cfg_alpha=cfg_alpha, euler_steps=euler_steps, timeout=timeout, gates=gates)
    output.write_bytes(take.payload)
    if passed:
        logger.success(f"wrote {output}")
        return
    logger.error(f"every take failed; wrote the least bad one (seed {take.seed}, "
                 f"{', '.join(take.failures)}) to {output}")
    sys.exit(1)


if __name__ == "__main__":
    main()
