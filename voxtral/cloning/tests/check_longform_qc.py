#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "tqdm", "numpy"]
# ///
"""Check that longform_qc.py flags the failures it exists for, on made-up transcripts.

Run it directly: `uv run voxtral/cloning/tests/check_longform_qc.py`. Written with Claude Code.

No audio and no server: `score_text` works on the passage and the transcript alone. Each
case is a transcript a 120 s take could produce, built from one 200-word passage:

- clean: the passage with 3 misheard words, must pass;
- loop: the passage cut at word 150, then a 4-word phrase said 12 times, must trip the
  error-run and the repeated 4-gram gates (it aligns as substitutions, not insertions);
- gibberish tail: the last 40 words replaced by unrelated words, must trip the window
  gate while the whole-take WER (20 pct) sits right at its own gate;
- stall: 30 words in the middle never said, must trip the error run too;
- near spellings (the ar/hi case): one letter wrong in every third word, fails on WER
  (33 pct) but passes once judged on characters (`metric="cer"`), while the loop and
  the gibberish tail still fail under cer.

Last, phone_drop.py (whose CAM++ helpers longform_qc imports) must import with
longform_qc's own dependency list; that part runs `uv` and needs its cache or network.
"""
import doctest
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import longform_qc  # noqa: E402

failures, _ = doctest.testmod(longform_qc)
assert not failures, "doctests failed"

words = [f"mot{k}" for k in range(200)]
passage = " ".join(words)


def failed(transcript: str, metric: str = "wer") -> list[str]:
    take = longform_qc.score_text(voice="v", sid="p01", reference=passage,
                                  transcript=transcript, seconds=120.0, budget_seconds=327.68,
                                  metric=metric)
    return longform_qc.gate(take)


clean = words.copy()
for k in (10, 90, 170):
    clean[k] = "autre"
assert failed(" ".join(clean)) == [], failed(" ".join(clean))

loop = words[:150] + ["de", "la", "peau", "rouge"] * 12
assert {"max_bad_run", "repeat_excess", "window_wer"} <= set(failed(" ".join(loop))), failed(" ".join(loop))

gibberish = words[:160] + [f"zz{k}" for k in range(40)]
assert "window_wer" in failed(" ".join(gibberish)), failed(" ".join(gibberish))

stall = words[:80] + words[110:]
assert "max_bad_run" in failed(" ".join(stall)), failed(" ".join(stall))

# Whisper's own spelling of a Hindi word (पर्यावरन for पर्यावरण) is one character off:
# every third word here gets one letter wrong, `mot12` -> `mpt12`.
near = [word.replace("o", "p") if k % 3 == 0 else word for k, word in enumerate(words)]
assert "wer" in failed(" ".join(near)), failed(" ".join(near))
assert failed(" ".join(near), metric="cer") == [], failed(" ".join(near), metric="cer")
assert {"max_bad_run", "repeat_excess"} <= set(failed(" ".join(loop), metric="cer"))
# Twenty near spellings IN A ROW: a word-level run under WER, but no run at all under CER
# (a clean Arabic take failed `max_bad_run` this way at 9 pct CER).
near_run = [word.replace("o", "p") if 50 <= k < 70 else word for k, word in enumerate(words)]
assert "max_bad_run" in failed(" ".join(near_run)), failed(" ".join(near_run))
assert failed(" ".join(near_run), metric="cer") == [], failed(" ".join(near_run), metric="cer")
assert "window_cer" in failed(" ".join(gibberish), metric="cer"), failed(" ".join(gibberish), metric="cer")

truncated = longform_qc.score_text(voice="v", sid="p01", reference=passage, transcript=passage,
                                   seconds=327.68, budget_seconds=327.68)
assert longform_qc.gate(truncated) == ["truncated"]

# longform_qc imports phone_drop's CAM++ helpers inside its own PEP 723 env, so phone_drop
# must import with longform_qc's dependency list alone. It once imported pyloudnorm at the
# top and `longform.sh fr screen` died after the whole tts + stt pass. Import it for real in
# that env (uv builds it from the header, cached after the first run).
import re  # noqa: E402
import subprocess  # noqa: E402

header = (HERE := Path(longform_qc.__file__).resolve().parent / "longform_qc.py").read_text()
deps = re.findall(r'"([^"]+)"', re.search(r"# dependencies = \[(.*)\]", header).group(1))
probe = f"import sys; sys.path.insert(0, {str(HERE.parent)!r}); import phone_drop"
subprocess.run(["uv", "run", "--no-project", "--isolated", *[a for d in deps for a in ("--with", d)],
                "python", "-I", "-c", probe], check=True)
print("longform_qc checks passed")
