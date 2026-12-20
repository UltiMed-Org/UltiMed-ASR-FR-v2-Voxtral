#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "numpy", "scipy", "onnxruntime", "kaldi-native-fbank", "huggingface_hub"]
# ///
"""Offline tests for release/server/client.py: the gates that decide a reroll.

Run: `uv run voxtral/release/tests/check_client.py` (same dependency list as the
client, so this also proves the client and the two modules it imports from
voxtral/cloning/ load in the client's own environment). No server, no GPU, no model
download: the drift gate's CAM++ call is covered by the QC's own tests, only its
"too short to judge" rule is checked here.

Pinned properties, each with the concrete numbers of the client docstring's example
(fr_julien, about 2.6 words/s, 100 words, expected about 38 s):

1. Duration gates: 38 s passes, 80 s is `too_long`, 15 s is `too_short`, 120 s is a
   `runaway`, and a take cut at its token budget is a `runaway` whatever its length.
   A 2-word text is exempt from the pace gates (edge silence dominates it).
2. Code gate: a dump where the model droned on one code for 16 s fails with
   `codes:collapse` and `codes:held`, a varied dump that ended passes, and a missing
   dump gives None (no verdict, never a failure). The dump is deleted once read.
3. Least-bad choice when every take failed: fewest non-drift failures first, then the
   highest drift similarity.
4. Wav decoding round-trips 16-bit PCM, and drift is NaN under 2 x 15 s.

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
tone = (0.5 * np.sin(2 * np.pi * 220 * np.arange(rate) / rate) * 32767).astype("<i2")
buffer = io.BytesIO()
with wave.open(buffer, "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(tone.tobytes())
samples, decoded_rate = client.decode_wav(payload=buffer.getvalue())
assert decoded_rate == rate and samples.shape == (rate,) and abs(samples.max() - 0.5) < 1e-3
# 29 s < 2 x 15 s: NaN before any model is touched (session=None would fail otherwise).
assert math.isnan(client.head_tail_similarity(session=None, samples=np.zeros(29 * rate), rate=rate))

print("client checks passed")
