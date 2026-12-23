#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "numpy", "scipy", "onnxruntime", "kaldi-native-fbank", "huggingface_hub",
#                 "torch", "torchaudio"]
# ///
"""Offline tests for release/server/client.py: the gates that decide a reroll.

Run: `uv run voxtral/release/tests/check_client.py` (same dependency list as the
client, so this also proves the client and the two modules it imports from
voxtral/cloning/ load in the client's own environment). No server, no GPU, no model
download: the drift gate's CAM++ call is covered by the QC's own tests, only its
"too short to judge" rule is checked here, and UTMOS is replaced by a stub that returns
scripted scores (the real model is a 392 MB download).

Pinned properties, each with the concrete numbers of the client docstring's example
(fr_julien, about 2.6 words/s, 100 words, expected about 38 s):

1. Duration gates: 38 s passes, 80 s is `too_long`, 15 s is `too_short`, 120 s is a
   `runaway`, and a take cut at its token budget is a `runaway` whatever its length.
   A 2-word text is exempt from the pace gates (edge silence dominates it).
2. Code gate: a dump where the model droned on one code for 16 s fails with
   `codes:collapse` and `codes:held`, a varied dump that ended passes, and a missing
   dump gives None (no verdict, never a failure). The dump is deleted once read.
3. Least-bad choice when every take failed: fewest hard failures first, then a take
   that did not drift, then the highest UTMOS, then the highest drift similarity.
4. Wav decoding round-trips 16-bit PCM, and drift is NaN under 2 x 15 s.
5. UTMOS gate through `reroll` with a fake server: a 2.9 take is rerolled and the 3.5
   one kept; when all takes score under 3.3 the best scored one is returned with
   passed=False; with the gate off the model is never loaded; the model is loaded
   once for many takes; a 12 s clip is scored in 3 windows of 4 s.

Written with Claude Code.
"""
import array
import io
import math
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import client  # noqa: E402

# 1. Duration gates.
expected = 100 / 2.6  # 38.5 s
budget = math.ceil(expected * client.RUNAWAY_FACTOR * client.FRAME_RATE_HZ) + 25
assert client.duration_gates(seconds=38.0, expected=expected, budget=budget)[1] == []
assert client.duration_gates(seconds=80.0, expected=expected, budget=budget)[1] == ["too_long"]
assert client.duration_gates(seconds=15.0, expected=expected, budget=budget)[1] == ["too_short"]
assert client.duration_gates(seconds=120.0, expected=expected, budget=budget)[1] == ["runaway", "too_long"]
# Cut at the budget: never ended, so a runaway even with a small budget and a plausible length.
assert "runaway" in client.duration_gates(seconds=40.0, expected=expected, budget=500)[1]
# 2 words, expected 0.8 s: a 2.0 s take is x2.5 but short texts skip the pace gates.
assert client.duration_gates(seconds=2.0, expected=0.8, budget=100)[1] == []

# 2. Code gate on hand-made dumps: one row of 37 int16 per 12.5 Hz frame, column 0 is
# the semantic code, 1 = END_AUDIO.
def write_dump(path: Path, semantic: list[int]) -> None:
    rows = array.array("h")
    for code in semantic:
        rows.extend([code] + [0] * (code_loops_n - 1))
    path.write_bytes(rows.tobytes())


code_loops_n = client.code_loops.N_CODEBOOKS
rng = np.random.default_rng(0)
with tempfile.TemporaryDirectory() as tmp:
    drone = Path(tmp) / "drone.i16"
    # 4 s of varied speech, then 16 s on a single code, then the end marker.
    write_dump(drone, [int(c) for c in rng.integers(100, 8000, 50)] + [42] * 200 + [1])
    verdicts = client.code_gates(dump=drone)
    assert "codes:collapse" in verdicts and "codes:held" in verdicts, verdicts
    assert not drone.exists(), "the dump must be deleted once read"

    clean = Path(tmp) / "clean.i16"
    write_dump(clean, [int(c) for c in rng.integers(100, 8000, 250)] + [1])
    assert client.code_gates(dump=clean) == []

    assert client.code_gates(dump=Path(tmp) / "never_written.i16") is None

# 3. Least-bad take.
drifted = client.Take(seed=1, payload=b"", seconds=40, stretch=1.0, drift=0.40, failures=["drift"])
worse_drift = client.Take(seed=2, payload=b"", seconds=40, stretch=1.0, drift=0.30, failures=["drift"])
too_long = client.Take(seed=3, payload=b"", seconds=80, stretch=2.1, drift=0.90, failures=["too_long"])
unmeasured_long = client.Take(seed=4, payload=b"", seconds=80, stretch=2.1, failures=["too_long"])
assert min([too_long, worse_drift, drifted], key=client.Take.badness) is drifted
assert min([unmeasured_long, too_long], key=client.Take.badness) is unmeasured_long

# 4. Wav decoding and the drift length rule.
rate = 24000


def make_wav(*, seconds: float) -> bytes:
    """A 220 Hz tone at half scale as a 16-bit mono wav, like the server's answers."""
    n = int(seconds * rate)
    tone = (0.5 * np.sin(2 * np.pi * 220 * np.arange(n) / rate) * 32767).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(tone.tobytes())
    return buffer.getvalue()


samples, decoded_rate = client.decode_wav(payload=make_wav(seconds=1.0))
assert decoded_rate == rate and samples.shape == (rate,) and abs(samples.max() - 0.5) < 1e-3
# 29 s < 2 x 15 s: NaN before any model is touched (session=None would fail otherwise).
assert math.isnan(client.head_tail_similarity(session=None, samples=np.zeros(29 * rate), rate=rate))

# 5. UTMOS gate. The fake server answers 38 s tones (100 words at 2.6 w/s: no duration
# gate trips) and the stub scorer returns the scripted scores in order.
loads = []


def fake_load_utmos(*, device: str, threads: int) -> tuple[object, str]:
    loads.append(device)
    return "stub model", "cpu"


def scripted(scores: list[float]):
    remaining = iter(scores)
    return lambda *, model, device, samples, rate: next(remaining)


client.load_utmos = fake_load_utmos
client.synthesize = lambda **kwargs: make_wav(seconds=38.0)
words = " ".join(["mot"] * 100)
reroll_args = dict(url="unused", text=words, voice="fr_julien", words_per_second=2.6, attempts=6,
                   seed=10, cfg_alpha=2.0, euler_steps=16, timeout=1.0)

client.utmos_score = scripted([2.9, 3.5, 4.0])
gates = client.Gates()
take, passed = client.reroll(**reroll_args, gates=gates)
assert passed and take.seed == 11 and take.utmos == 3.5 and take.failures == [], take
assert loads == ["auto"], "the model loads once, on the first take"

# Every take under 3.3: the best scored one comes back, flagged as failed.
client.utmos_score = scripted([2.9, 3.2, 3.0, 2.5, 3.1, 2.8])
take, passed = client.reroll(**reroll_args, gates=gates)
assert not passed and take.seed == 11 and take.utmos == 3.2 and take.failures == ["utmos"], take
assert loads == ["auto"], "a second reroll with the same Gates reuses the loaded model"

# Gate off: the first take passes and nothing is loaded or scored.
loads.clear()
client.utmos_score = scripted([])  # would raise StopIteration if called
take, passed = client.reroll(**reroll_args, gates=client.Gates(utmos_threshold=None))
assert passed and take.seed == 10 and math.isnan(take.utmos) and loads == []

# Ranking: a sound take that only failed utmos beats a drifted one, and the higher UTMOS wins.
buzzy = client.Take(seed=5, payload=b"", seconds=40, stretch=1.0, utmos=2.9, failures=["utmos"])
less_buzzy = client.Take(seed=6, payload=b"", seconds=40, stretch=1.0, utmos=3.2, failures=["utmos"])
drifted_clean = client.Take(seed=7, payload=b"", seconds=40, stretch=1.0, drift=0.40, utmos=4.0,
                            failures=["drift"])
assert min([drifted_clean, buzzy, less_buzzy], key=client.Take.badness) is less_buzzy
assert min([too_long, buzzy], key=client.Take.badness) is buzzy

# Windows of 5 s: 12 s splits into 3 equal windows of 4 s; 3 s stays whole.
assert client.UTMOS_WINDOW_SECONDS == 5.0
assert client.utmos_windows(n_samples=12 * rate, rate=rate) == [
    (0, 4 * rate), (4 * rate, 8 * rate), (8 * rate, 12 * rate)]
assert client.utmos_windows(n_samples=3 * rate, rate=rate) == [(0, 3 * rate)]

# Head only: by default the scorer sees the first 10 s of the 38 s take, which stand for
# the whole take; utmos_seconds=0 hands it all 38 s.
assert client.UTMOS_SECONDS == 10.0 and client.Gates().utmos_seconds == 10.0
scored = []


def recording(*, model, device, samples, rate):
    scored.append(len(samples) / rate)
    return 3.5


client.utmos_score = recording
client.reroll(**reroll_args, gates=client.Gates())
client.reroll(**reroll_args, gates=client.Gates(utmos_seconds=0))
client.reroll(**reroll_args, gates=client.Gates(utmos_seconds=60))  # longer than the take
assert scored == [10.0, 38.0, 38.0], scored

print("client checks passed")
