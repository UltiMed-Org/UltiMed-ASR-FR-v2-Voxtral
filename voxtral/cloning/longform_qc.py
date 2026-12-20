#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["click", "loguru", "tqdm", "numpy", "scipy", "soundfile", "onnxruntime", "kaldi-native-fbank", "huggingface_hub"]
# ///
"""Machine checks on ~120 s takes, so only the survivors need a human ear (Track D).

Written with Claude Code.

Why this exists
---------------
A Voxtral voice that reads ten short sentences cleanly can still fall apart a minute in:
it loops a syllable or a phrase, mumbles, drifts to another speaker or never stops. That is
what got h_frm_chf dropped from the French roster after it had passed two listening rounds
(14 of 180 production clips derailed). Listening to 120 s takes of every candidate in every
language is hours of a human's time; synthesizing them is only GPU time. So the funnel is:
`sweep.py passages` writes ~120 s passages, `driver.sh` synthesizes and transcribes them
(the usual tts + stt passes, run by `longform.sh`), and this script reads the result and
decides which voices go on, so the human only listens to the short list.

Subcommands
-----------
candidates  The voices worth trying for one language: the shipped native voices, the
            hybrids whose SEMANTIC donor (first parent, which sets articulation and
            stability) is native, and the x_ mixes whose heaviest parent is native.
score       One row of metrics per take, written to `<run>/longform_qc.jsonl`, plus a
            per-voice table in `<run>/longform_qc.md`. With `--upto 60` (the default)
            every take is ALSO judged on its first 60 s only, into
            `<run>/longform_qc_60s.jsonl` / `.md` (see "Prefix tier" below).
select      The voices with at most N failed takes so far (0 by default), ranked by
            failures then median WER, optionally capped per acoustic donor, written as
            the next step's ONLY_FILE. `--upto 60` ranks on the prefix scores instead.
tiers       Per voice, the share of takes that pass whole and that pass on their first
            60 s, and the two tiers that follow (`<run>/tiers.json`).
listen      Head and tail excerpts of the selected voices, handed to `phone_drop.py`
            (loudness-matched, CAM++-ordered) for the phone.

What one take is checked for
----------------------------
The transcript (whisper, through the stt pass) is aligned word by word to the passage,
and the alignment rather than the bare WER carries most of the signal, because the
failures are LOCAL: a take that is perfect for 100 s and loops for the last 20 has a
whole-take WER of maybe 15 pct, which a clean take with a few misheard names also has.
Concretely, for a 300-word passage the alignment is a list like

    [("ok", 0), ("ok", 1), ("sub", 2), ..., ("ins", 287), ("ins", 287), ...]

where the number is the passage word the operation sits at (an insertion sits at the next
passage word). From it:

- `wer`: the usual whole-take rate.
- `window_wer`: the worst rate over consecutive windows of 40 passage words, i.e. about
  15 s of speech. Gibberish or a skipped stretch shows up as one window near 1.0.
- `cer` / `window_cer`: the same two on characters, for the languages in CER_LANGUAGES
  (ar, hi), where they REPLACE `wer` / `window_wer` in the gates (`metric_for_run`).
  Whisper writes those languages with spelling variants of its own (Hindi पर्यावरन for
  पर्यावरण), so one wrong vowel sign costs a whole word under WER and the clean takes
  sit at 25 to 40 pct WER. The characters come from the word alignment (`char_costs`:
  a substitution costs the edit distance between the two words, a deletion or an
  insertion the word's length), not from a second alignment, so the windows still sit
  on passage words.
- `max_bad_run`: the longest run of consecutive alignment errors of any kind, the gated
  one (under CER, a substitution at most half the word's characters away is a spelling
  variant and does not count). A misheard name costs 1 to 3 in a row; a loop, gibberish or a stall costs dozens.
  The kind is not reliable enough to gate on separately, since a loop that REPLACES the
  rest of the passage aligns as substitutions while one that adds to it aligns as
  insertions, so `max_ins_run` / `max_del_run` are only recorded, to say which it was.
- `repeat_excess`: how many more times the transcript's repeated 4-grams occur than the
  passage's. "de la peau de la peau de la peau" gives a large excess, a passage that
  says "de la" twenty times legitimately gives none.
- `pace_ratio`: seconds per passage word, divided by the median of the CLEAN takes of
  the SAME passage in this run (see `reference_paces`). A runaway is slow (it keeps
  going), a skipper fast. Relative to the run rather than absolute because languages and
  passages differ.
- `truncated`: the take hit the token budget (it never ended by itself).
- `drift`: CAM++ cosine between the first and last 15 s (DRIFT_SECONDS). A voice that
  slides into a different speaker mid-take is unusable for a dataset that labels takes
  by voice.
- `head_tail_gap` / `tail_gap`: the last window's error rate minus the first's, and that
  gap minus the median gap of the clean takes of the same passage (`set_tail_gaps`).
  The raw gap depends on the passage (a tail full of names reads +0.28 on every clean
  take, another passage -0.15), so only the relative one is gated, as `degrades`: a take
  whose articulation slides late without looping (mumbled endings) trips it while its
  whole-take rates stay under their gates.
- `codes`: when the take was made with DUMP_CODES=1, the stage-0 semantic track is read
  by `code_loops.py` (next to this file), which catches a collapse or a loop
  without trusting the ASR at all. Missing dumps give no verdict, never a failure.

Two limits worth knowing. Whisper can itself hallucinate on long audio (repeating a line
over silence), which would charge the voice for the judge's loop; the code check and the
listen step are the cross-checks. And every threshold below is a first guess: the French
run carries known references (fr_female and fr_male should pass, h_frm_chf is the known
derailer), and the thresholds are to be calibrated on them before trusting other
languages. The CER gates were calibrated on the WER-gated takes of the Latin-script runs:
on takes passing the WER gates, take CER p95 is 0.04 to 0.07 (en, de, es, it, nl, pt) and
0.165 in fr, and the worst-window CER reaches 0.33 to 0.51, so 0.15 / 0.40 is about as
strict as the WER gates are there, while still rejecting nearly every take those runs
fail on content (e.g. 123 / 123 in fr, 228 / 234 in en).

Prefix tier
-----------
UltiMed clips are at most about 45 s, so a voice that holds for 60 s and derails at 90 s
is still usable there, while a 120 s take judged whole would reject it. `score --upto 60`
re-judges every take on its first 60 s, without new audio:

- the text: the passage words a reading reaches in 60 s are estimated from the clean
  pace of that passage and that voice (`prefix_score`), e.g. 60 s / 0.42 s per word = 143
  words, and the alignment is cut there (`score_text(upto_words=143)`), so only what was
  said by then counts;
- the codes: `code_loops.inspect_dump(max_frames=750)` (60 s x 12.5 Hz), its
  "truncated" verdict dropped since a cut take has no end by construction;
- the drift: CAM++ on the first 15 s vs the 15 s ending at 60 s.

A take shorter than 60 s is its own prefix. `tiers` then counts per voice: a voice
whose whole takes pass at least `--min-rate` (0.7) of the time is `tier_whole`, one that
only reaches it on prefixes is `tier_60s` (fine for clips up to 60 s). With 5 attempts
per clip, a pass rate of 0.7 leaves 0.3^5 = 0.2 pct of clips without a good take.
"""

from __future__ import annotations

import itertools
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import click
import numpy as np
from loguru import logger
from tqdm import tqdm

HERE = Path(__file__).resolve().parent

# Words per alignment window: about 15 s of speech at the 2 to 3 words/s Voxtral reads at,
# short enough that a 15 s loop dominates its window, long enough that one misheard drug
# name does not (1 error in 40 words is 2.5 pct).
WINDOW_WORDS = 40
# Seconds of audio at each end compared for speaker drift, and the cosine under which a
# take counts as drifted: both live in campplus.py, which the release client shares.
from campplus import DRIFT_GATE, DRIFT_SECONDS  # noqa: E402
# The prefix tier's cut: UltiMed clips are at most about 45 s, so a voice stable for its
# first 60 s is usable for them even if it derails later (see "Prefix tier").
UPTO_SECONDS = 60.0
# Frames per second of stage 0, to turn the ledger's token budget into seconds.
FRAME_RATE_HZ = 12.5
# The server's own ceiling, used when a take was made with max_tokens 0 ("server default").
SERVER_MAX_TOKENS = 4096

# The gates. A take fails when ANY of these trips. First guesses, see the module docstring.
GATES = {
    "wer": 0.20,            # whole take
    "window_wer": 0.50,     # worst 40-word window
    "max_bad_run": 12,      # consecutive alignment errors of any kind
    "repeat_excess": 6,     # extra occurrences of repeated 4-grams
    "pace_high": 1.5,       # x the run's median seconds per word on this passage
    "pace_low": 0.6,
    "drift": DRIFT_GATE,    # CAM++ cosine head vs tail, below = drifted
    "cer": 0.15,            # whole take, CER languages only (see CER_LANGUAGES)
    "window_cer": 0.40,     # worst 40-word window, CER languages only
    "tail_gap": 0.15,       # last minus first window rate, over the passage's clean median
}

# Languages gated on character rather than word error rate. On Arabic and Hindi the judge
# (whisper) writes many correct words in a spelling that differs from the passage's by one
# character, e.g. Hindi पर्यावरन for पर्यावरण or Arabic hamza / ta marbuta variants. Each
# of those is a full word error, so a clean take reads WER 25 to 40 and every voice fails
# the 0.20 gate. Charged by character, the same take costs 1 / 8 of a word per such
# variant, while a loop or gibberish stays expensive (whole words inserted or replaced).
# The run name `LONG_<lang>` decides, see `metric_for_run`.
CER_LANGUAGES = {"ar", "hi"}


@dataclass
class TakeScore:
    """Every metric of one take, and the gates it tripped (empty = passed)."""

    voice: str
    sid: str
    seconds: float
    words: int
    wer: float
    window_wer: float
    head_wer: float
    tail_wer: float
    max_bad_run: int
    max_ins_run: int
    max_del_run: int
    repeat_excess: int
    truncated: bool
    cer: float = float("nan")
    window_cer: float = float("nan")
    # Which of wer / cer (and their window_ twin) the content gates read, see CER_LANGUAGES.
    metric: str = "wer"
    pace_ratio: float = float("nan")
    drift: float = float("nan")
    # Last window's rate minus the first's (CER windows when metric is cer), and the same
    # minus the median of the clean takes of this passage, set by `set_tail_gaps`.
    head_tail_gap: float = float("nan")
    tail_gap: float = float("nan")
    # Passage words judged when the take was cut to a prefix, 0 = judged whole.
    upto_words: int = 0
    codes: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)


def sweep_for(run: str):
    """Import sweep.py bound to one run.

    sweep.py fixes its stage directory from `CLONING_RUN` at import time, so the variable
    has to be set first. Importing it (rather than re-reading ledger.jsonl here) keeps one
    owner for the ledger's merge rules, the wav naming and the pool format.

    Parameters
    ----------
    run : str
        Run directory under cache/cloning, e.g. "LONG_fr".

    Returns
    -------
    module
        The imported sweep module.
    """
    os.environ["CLONING_RUN"] = run
    sys.path.insert(0, str(HERE))
    import sweep

    return sweep


def import_code_loops():
    """Import `code_loops.py`, which sits next to this file.

    Imported by name with this directory on `sys.path` rather than loaded by path:
    `code_loops` defines dataclasses, and `@dataclass` needs the module registered in
    `sys.modules` to resolve its own annotations.
    """
    sys.path.insert(0, str(HERE))
    import code_loops

    return code_loops


def align(ref: list[str], hyp: list[str]) -> list[tuple[str, int]]:
    """Word alignment by Levenshtein with a backtrace.

    `voice_survey._levenshtein` only returns the distance; the positional checks need to
    know WHERE the errors are, hence this. Ties prefer a match/substitution over an
    insertion or deletion, which keeps a misheard word a substitution instead of an
    insertion plus a deletion.

    Parameters
    ----------
    ref, hyp : list of str
        Normalised words (`voice_survey.normalise`).

    Returns
    -------
    list of (op, ref_index)
        op is "ok", "sub", "del" or "ins". An insertion carries the index of the passage
        word it precedes (len(ref) at the very end).

    Examples
    --------
    >>> align(["a", "b", "c"], ["a", "x", "c", "d"])
    [('ok', 0), ('sub', 1), ('ok', 2), ('ins', 3)]
    """
    n, m = len(ref), len(hyp)
    # Full table: a 400 x 600 one is under 1 MB in int32, and the backtrace needs it all.
    cost = np.zeros((n + 1, m + 1), dtype=np.int32)
    cost[:, 0] = np.arange(n + 1)
    cost[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        row, above = cost[i], cost[i - 1]
        word = ref[i - 1]
        for j in range(1, m + 1):
            row[j] = min(above[j - 1] + (word != hyp[j - 1]), above[j] + 1, row[j - 1] + 1)
    ops: list[tuple[str, int]] = []
    i, j = n, m
    while i or j:
        if i and j and cost[i, j] == cost[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(("ok" if ref[i - 1] == hyp[j - 1] else "sub", i - 1))
            i, j = i - 1, j - 1
        elif i and cost[i, j] == cost[i - 1, j] + 1:
            ops.append(("del", i - 1))
            i -= 1
        else:
            ops.append(("ins", i))
            j -= 1
    return ops[::-1]


def longest_run(ops: list[tuple[str, int]], kinds: tuple[str, ...]) -> int:
    """Length of the longest stretch of consecutive operations whose op is in `kinds`."""
    best = current = 0
    for op, _ in ops:
        current = current + 1 if op in kinds else 0
        best = max(best, current)
    return best


def char_costs(*, ref: list[str], hyp: list[str], ops: list[tuple[str, int]]) -> list[int]:
    """Character edits each word operation costs, for CER on top of the word alignment.

    Re-aligning by character would be a pure-Python O(chars^2) table, about 2000 x 2000
    for a 120 s passage, per take. Pricing the word alignment's operations instead is
    linear: a substitution costs the character distance between the two words, a deletion
    the deleted word's length, an insertion the inserted word's, a match nothing. The sum
    can exceed a true character alignment's (it never moves a character across a word
    boundary), which only matters for glued or split words, rare in these transcripts.

    Examples
    --------
    >>> ref, hyp = ["abc", "defg", "h"], ["abc", "dxfg", "zz"]
    >>> ops = align(ref, hyp)
    >>> ops, char_costs(ref=ref, hyp=hyp, ops=ops)
    ([('ok', 0), ('sub', 1), ('sub', 2)], [0, 1, 2])
    >>> char_costs(ref=["ab"], hyp=["ab", "cde"], ops=align(["ab"], ["ab", "cde"]))
    [0, 3]
    """
    from voice_survey import _levenshtein

    costs, j = [], 0  # j walks the transcript in step with the alignment
    for op, index in ops:
        if op == "ok":
            costs.append(0)
            j += 1
        elif op == "sub":
            costs.append(_levenshtein(ref[index], hyp[j]))
            j += 1
        elif op == "del":
            costs.append(len(ref[index]))
        else:  # ins
            costs.append(len(hyp[j]))
            j += 1
    return costs


def window_rates(ops: list[tuple[str, int]], n_ref: int, *, costs: list[int] | None = None,
                 sizes: list[int] | None = None) -> list[float]:
    """Error rate per window of WINDOW_WORDS passage words.

    A trailing window shorter than half a window is merged into the previous one, so the
    last 5 words of a passage cannot make a 1-error window read as 20 pct.

    Word mode by default (every non-ok operation costs 1, a window weighs its word count).
    For CER pass `costs` (one per operation, `char_costs`) and `sizes` (characters per
    passage word): the windows are still cut on WORDS, so both rates look at the same 15 s
    stretches, only what is counted changes.
    """
    if n_ref == 0:
        return []
    costs = costs if costs is not None else [int(op != "ok") for op, _ in ops]
    sizes = sizes if sizes is not None else [1] * n_ref
    count = max(1, round(n_ref / WINDOW_WORDS))
    edges = [round(k * n_ref / count) for k in range(count + 1)]
    errors = [0] * count
    for (op, index), cost in zip(ops, costs):
        if op == "ok":
            continue
        # Insertions at the very end belong to the last window.
        position = min(index, n_ref - 1)
        window = next(k for k in range(count) if position < edges[k + 1])
        errors[window] += cost
    return [errors[k] / max(1, sum(sizes[edges[k]:edges[k + 1]])) for k in range(count)]


def metric_for_run(run: str) -> str:
    """"cer" for a `LONG_<lang>` run of a CER_LANGUAGES language, "wer" otherwise.

    >>> metric_for_run("LONG_hi"), metric_for_run("LONG_fr"), metric_for_run("GRID")
    ('cer', 'wer', 'wer')
    """
    return "cer" if run.rsplit("_", 1)[-1] in CER_LANGUAGES else "wer"


def repeat_excess(ref: list[str], hyp: list[str], n: int = 4) -> int:
    """Extra occurrences of the transcript's repeated n-grams over the passage's.

    Only n-grams seen at least 3 times in the transcript count, so a single doubled word
    (common ASR noise) costs nothing while a loop of a phrase costs one per repetition.

    Examples
    --------
    >>> repeat_excess("a b c d e".split(), "a b c d a b c d a b c d e".split())
    2
    """
    grams = lambda words: Counter(tuple(words[k:k + n]) for k in range(len(words) - n + 1))
    hyp_counts, ref_counts = grams(hyp), grams(ref)
    return sum(max(0, count - ref_counts.get(gram, 0))
               for gram, count in hyp_counts.items() if count >= 3)


def score_text(*, voice: str, sid: str, reference: str, transcript: str, seconds: float,
               budget_seconds: float, metric: str = "wer",
               upto_words: int | None = None) -> TakeScore:
    """Every transcript-based metric of one take (no audio needed).

    Parameters
    ----------
    voice, sid : str
        The take.
    reference, transcript : str
        Passage and what the judge heard.
    seconds : float
        Take duration.
    budget_seconds : float
        The token budget in seconds; a take within 1 s of it never ended by itself.
    metric : str
        "wer" or "cer": which rate the content gates read. Both are always computed.
    upto_words : int, optional
        Judge only the first `upto_words` passage words (the prefix tier). The WHOLE
        transcript is aligned first and the alignment is cut afterwards, so a wrong
        guess of where the cut falls costs nothing: the words said after it align to
        passage words after it and are dropped with them, instead of being charged as
        insertions.

    Returns
    -------
    TakeScore
        Without `pace_ratio`, `drift`, `codes` or `failed`, which need the whole run or
        the audio and are filled by `cmd_score`.
    """
    from voice_survey import normalise

    ref, hyp = normalise(reference), normalise(transcript)
    ops = align(ref, hyp)
    cut = upto_words is not None and upto_words < len(ref)
    if cut:
        # The ops come in passage order, so this keeps a prefix of them. An insertion
        # carries the index of the word it precedes, so the ones right before the cut
        # word stay. Every op but a deletion consumed one transcript word, which gives
        # how much of the transcript the kept ops cover (char_costs walks both lists).
        ops = [(op, index) for op, index in ops if index < upto_words]
        hyp = hyp[:sum(op != "del" for op, _ in ops)]
        ref = ref[:upto_words]
    errors = sum(op != "ok" for op, _ in ops)
    rates = window_rates(ops, len(ref)) or [float("nan")]
    costs, sizes = char_costs(ref=ref, hyp=hyp, ops=ops), [len(word) for word in ref]
    char_rates = window_rates(ops, len(ref), costs=costs, sizes=sizes) or [float("nan")]
    # Under CER a substitution at most half a word's characters away is a spelling
    # variant (Hindi पर्यावरन for पर्यावरण), not an error, so it breaks a bad run
    # instead of extending it. Without this, a clean Arabic take whose transcript
    # spells twelve words in a row its own way failed `max_bad_run` at 9 pct CER.
    bad_ops = ops if metric == "wer" else [
        ("near", index) if op == "sub" and 2 * cost <= sizes[index] else (op, index)
        for (op, index), cost in zip(ops, costs)]
    # The head/tail gap is read on the gated metric's windows, so a Hindi take is not
    # charged for whisper's spelling variants happening to pile up at one end.
    gated = char_rates if metric == "cer" else rates
    return TakeScore(voice=voice, sid=sid, seconds=seconds, words=len(ref),
                     wer=errors / max(1, len(ref)), window_wer=max(rates),
                     cer=sum(costs) / max(1, sum(sizes)), window_cer=max(char_rates),
                     metric=metric,
                     head_wer=rates[0], tail_wer=rates[-1],
                     head_tail_gap=gated[-1] - gated[0],
                     upto_words=upto_words if cut else 0,
                     max_bad_run=longest_run(bad_ops, ("sub", "ins", "del")),
                     max_ins_run=longest_run(ops, ("ins",)), max_del_run=longest_run(ops, ("del",)),
                     repeat_excess=repeat_excess(ref, hyp),
                     truncated=seconds >= budget_seconds - 1.0)


def content_keys(take: TakeScore) -> tuple[str, ...]:
    """The text gates of a take, the error rates being WER or CER per `take.metric`."""
    return ("max_bad_run", "repeat_excess", f"window_{take.metric}", take.metric)


def content_ok(take: TakeScore) -> bool:
    """Whether a take said the passage: not truncated and inside every text gate."""
    return not take.truncated and all(getattr(take, key) <= GATES[key] for key in content_keys(take))


def reference_paces(takes: list[TakeScore]) -> dict[str, float]:
    """Seconds per passage word of a normal reading, per passage.

    The median over the CLEAN takes only (`content_ok`). The median over every take broke
    on the French screen, where most candidates are hybrids that derail: on passage p02,
    23 of 50 takes ran to the 327 s cap, so the median was a runaway's pace and the 14
    clean readings, fr_female's at WER 7.6 among them, came out at 0.37 to 0.4 of it and
    were failed as `fast`. A passage with no clean take falls back to the clean takes of
    the whole run (scaled per word, so passage density mostly cancels), then to all takes.

    >>> def take(sid, seconds, wer):
    ...     return TakeScore(voice="v", sid=sid, words=100, seconds=seconds, wer=wer, window_wer=wer,
    ...                      head_wer=wer, tail_wer=wer, max_bad_run=0, max_ins_run=0,
    ...                      max_del_run=0, repeat_excess=0, truncated=seconds > 300)
    >>> takes = [take("p02", 40.0, 0.05), take("p02", 44.0, 0.08)] + [take("p02", 327.68, 1.7)] * 3
    >>> round(reference_paces(takes)["p02"], 4)  # the median of all five would be 3.2768
    0.42
    >>> round(reference_paces([take("p03", 327.68, 1.7)] + takes)["p03"], 4)  # no clean p03 take
    0.42

    Parameters
    ----------
    takes : list of TakeScore
        Every scored take of the run, `pace_ratio` not set yet.

    Returns
    -------
    dict
        Passage id -> reference seconds per word.
    """
    return sid_medians(takes, value=lambda take: take.seconds / max(1, take.words))


def sid_medians(takes: list[TakeScore], *, value) -> dict[str, float]:
    """Per passage, the median of `value(take)` over the clean takes (`content_ok`).

    A passage with no clean take falls back to the median over the clean takes of the
    whole run, then over every take. NaN values are ignored, and a run where every value
    is NaN gives NaN everywhere.

    >>> def take(sid, gap, wer=0.05):
    ...     return TakeScore(voice="v", sid=sid, words=100, seconds=40.0, wer=wer, window_wer=wer,
    ...                      head_wer=wer, tail_wer=wer, max_bad_run=0, max_ins_run=0,
    ...                      max_del_run=0, repeat_excess=0, truncated=False, head_tail_gap=gap)
    >>> takes = [take("p01", 0.2), take("p01", 0.3), take("p02", -0.1), take("p03", 0.9, wer=0.8)]
    >>> medians = sid_medians(takes, value=lambda t: t.head_tail_gap)
    >>> {sid: round(medians[sid], 2) for sid in sorted(medians)}  # p03 has no clean take
    {'p01': 0.25, 'p02': -0.1, 'p03': 0.2}

    Parameters
    ----------
    takes : list of TakeScore
        Every scored take of the run (or of its prefixes).
    value : callable
        TakeScore -> float, the quantity to take the median of.

    Returns
    -------
    dict
        Passage id -> median.
    """
    def values(group: list[TakeScore]) -> list[float]:
        return [v for v in map(value, group) if v == v]  # v == v drops NaN

    clean = [take for take in takes if content_ok(take)]
    pooled = values(clean) or values(takes)
    fallback = statistics.median(pooled) if pooled else float("nan")
    medians = {}
    for sid in {take.sid for take in takes}:
        own = values([take for take in clean if take.sid == sid])
        medians[sid] = statistics.median(own) if own else fallback
    return medians


def set_tail_gaps(takes: list[TakeScore]) -> None:
    """Fill `tail_gap`: each take's head/tail gap over the clean median of its passage.

    In place. Whole takes and prefixes must be passed SEPARATELY, since a prefix's last
    window is a different stretch of the passage than a whole take's.
    """
    medians = sid_medians(takes, value=lambda take: take.head_tail_gap)
    for take in takes:
        take.tail_gap = take.head_tail_gap - medians[take.sid]


def voice_pace_factors(takes: list[TakeScore]) -> dict[str, float]:
    """Per voice, how much slower than the run it reads: its median clean `pace_ratio`.

    1.0 for a voice with no clean take (no better guess). Used to place a voice's 60 s
    cut on the passage: a voice reading 20 pct slower than the median reaches 20 pct
    fewer words by then.
    """
    factors = {}
    for voice in {take.voice for take in takes}:
        ratios = [take.pace_ratio for take in takes
                  if take.voice == voice and content_ok(take) and take.pace_ratio == take.pace_ratio]
        factors[voice] = statistics.median(ratios) if ratios else 1.0
    return factors


def prefix_score(whole: TakeScore, *, reference: str, transcript: str, upto: float,
                 seconds_per_word: float) -> TakeScore:
    """The take judged on its first `upto` seconds only (the prefix tier).

    Parameters
    ----------
    whole : TakeScore
        The take judged whole, `pace_ratio` already set.
    reference, transcript : str
        Passage and what the judge heard, as for `score_text`.
    upto : float
        Seconds kept.
    seconds_per_word : float
        This voice's clean pace on this passage, `reference_paces()[sid]` times its
        `voice_pace_factors()`: 60 s at 0.42 s per word cuts after 143 words.

    Returns
    -------
    TakeScore
        A copy of `whole` (codes and drift included) when the take is not longer than
        `upto` or the cut would fall past the passage end; otherwise a fresh text score
        with `upto_words` set, `pace_ratio` NaN (a cut take has no duration of its own)
        and `truncated` False, its codes and drift left for `cmd_score` to fill.
    """
    words = round(upto / seconds_per_word)
    if whole.seconds <= upto or words >= whole.words:
        return TakeScore(**{**asdict(whole), "failed": []})
    return score_text(voice=whole.voice, sid=whole.sid, reference=reference,
                      transcript=transcript, seconds=upto, budget_seconds=float("inf"),
                      metric=whole.metric, upto_words=words)


def gate(take: TakeScore) -> list[str]:
    """Names of the gates this take trips, worst-sounding first."""
    failed = []
    if take.truncated:
        failed.append("truncated")
    for key in content_keys(take):
        if getattr(take, key) > GATES[key]:
            failed.append(key)
    if take.pace_ratio > GATES["pace_high"]:
        failed.append("slow")
    if take.pace_ratio < GATES["pace_low"]:
        failed.append("fast")
    if take.drift < GATES["drift"]:  # NaN compares False, so a missing value never fails
        failed.append("drift")
    if take.tail_gap > GATES["tail_gap"]:
        failed.append("degrades")
    failed += [f"codes:{verdict}" for verdict in take.codes]
    return failed


def acoustic_donor(entry: dict | None, voice: str) -> str:
    """The parent a listener hears as the voice's identity.

    For a hybrid `h_<sem>_<ac>` it is the acoustic (second) parent; for an x_ mix the
    heaviest parent; a shipped voice is its own donor.
    """
    if not entry:
        return voice
    if entry["kind"] == "hybrid":
        return entry["parents"][1]
    weights = entry.get("weights") or [1.0] * len(entry["parents"])
    return entry["parents"][int(np.argmax(weights))]


def semantic_donor(entry: dict | None, voice: str) -> str:
    """The parent that sets articulation: first parent of a hybrid, heaviest of a mix."""
    if not entry:
        return voice
    if entry["kind"] == "hybrid":
        return entry["parents"][0]
    return acoustic_donor(entry, voice)


@click.group()
def cli() -> None:
    """Long-take QC for Track D (see the module docstring)."""


@cli.command("candidates")
@click.option("--lang", required=True, help="Two-letter language: en, fr, de, es, it, nl, pt, ar, hi.")
@click.option("--pool", default="GRID", show_default=True, help="Pool directory under cache/cloning.")
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def cmd_candidates(lang: str, pool: str, out: Path) -> None:
    """Write the candidate voices of one language, one per line.

    English has no `en_` voices: its natives are the five neutral/casual/cheerful ones.
    For example with `--lang de` the natives are de_female and de_male, and a hybrid
    `h_def_frf` (German articulation, French-female identity) is a candidate while
    `h_frf_def` (French articulation) is not.
    """
    os.environ["CLONING_POOL"] = pool
    sweep = sweep_for(os.environ.get("CLONING_RUN", "A6"))
    import tts

    if lang == "en":
        natives = {v for v in tts.VOXTRAL_VOICES if v.split("_")[0] in ("neutral", "casual", "cheerful")}
    else:
        natives = {v for v in tts.VOXTRAL_VOICES if v.startswith(f"{lang}_")}
    if not natives:
        raise click.BadParameter(f"no shipped voice for {lang!r}")
    pool_entries = sweep.load_pool()
    chosen = sorted(natives) + sorted(
        name for name, entry in pool_entries.items() if semantic_donor(entry, name) in natives)
    out.write_text("".join(f"{name}\n" for name in chosen))
    logger.success(f"{lang}: {len(chosen)} candidates ({len(natives)} shipped) -> {out}")


@cli.command("score")
@click.option("--run", required=True, help="Run directory under cache/cloning, e.g. LONG_fr.")
@click.option("--pool", default="GRID", show_default=True)
@click.option("--drift/--no-drift", default=True, show_default=True,
              help="Compute the CAM++ head/tail similarity (downloads the model once, CPU).")
@click.option("--upto", type=float, default=UPTO_SECONDS, show_default=True,
              help="Also judge every take on its first N seconds (prefix tier), 0 = off.")
def cmd_score(run: str, pool: str, drift: bool, upto: float) -> None:
    """Score every transcribed take of a run and write the per-take and per-voice reports."""
    os.environ["CLONING_POOL"] = pool
    sweep = sweep_for(run)
    references = {entry["sid"]: entry["text"]
                  for entry in json.loads((sweep.STAGE_DIR / "sentences.json").read_text())}
    rows = [row for row in sweep.read_ledger().values()
            if row.get("transcript") is not None and row["sid"] in references]
    if not rows:
        raise click.ClickException(f"{run}: no transcribed take yet (did the stt pass run?)")

    # ar/hi are judged on characters, see CER_LANGUAGES.
    metric = metric_for_run(run)
    takes: list[TakeScore] = []
    for row in rows:
        budget = (row.get("max_tokens") or SERVER_MAX_TOKENS) / FRAME_RATE_HZ
        takes.append(score_text(voice=row["voice"], sid=row["sid"],
                                reference=references[row["sid"]],
                                transcript=row["transcript"], seconds=row["seconds"],
                                budget_seconds=budget, metric=metric))

    references_pace = reference_paces(takes)
    for take in takes:
        take.pace_ratio = (take.seconds / max(1, take.words)) / references_pace[take.sid]
    set_tail_gaps(takes)

    # The prefixes are scored from the whole takes' paces, so after the loop above. A
    # take not longer than `upto` comes back as a copy of itself, already holding its
    # codes and drift once the audio loop below has run, hence `cut` to tell them apart.
    rows_by_key = {(row["voice"], row["sid"]): row for row in rows}
    prefixes: list[TakeScore] = []
    if upto > 0:
        factors = voice_pace_factors(takes)
        for take in takes:
            row = rows_by_key[(take.voice, take.sid)]
            prefixes.append(prefix_score(
                take, reference=references[take.sid], transcript=row["transcript"], upto=upto,
                seconds_per_word=references_pace[take.sid] * factors[take.voice]))
        set_tail_gaps(prefixes)

    code_loops = import_code_loops()
    session = None
    if drift:
        from campplus import load_campplus

        session = load_campplus(None)
    for take, prefix in tqdm(itertools.zip_longest(takes, prefixes), total=len(takes),
                             desc=f"audio checks {run}"):
        row = rows_by_key[(take.voice, take.sid)]
        wav = sweep.wav_for(take.voice, take.sid, row.get("attempt", 0))
        cut = prefix is not None and prefix.upto_words > 0
        if row.get("codes"):
            dump = sweep.REPO_ROOT / row["codes"]
            take.codes = list(code_loops.inspect_dump(dump).verdicts)
            if cut:
                # A cut take never reaches its END frame, so "truncated" is a given.
                frames = round(upto * FRAME_RATE_HZ)
                prefix.codes = [verdict for verdict in
                                code_loops.inspect_dump(dump, max_frames=frames).verdicts
                                if verdict != "truncated"]
        if session is not None:
            take.drift = head_tail_similarity(session=session, wav=wav)
            if cut:
                prefix.drift = head_tail_similarity(session=session, wav=wav, upto=upto)
        take.failed = gate(take)
        if prefix is not None:
            if not cut:
                prefix.codes, prefix.drift = list(take.codes), take.drift
            prefix.failed = gate(prefix)

    write_scores(sweep=sweep, run=run, takes=takes, upto=0)
    if prefixes:
        write_scores(sweep=sweep, run=run, takes=prefixes, upto=upto)


def qc_stem(upto: float) -> str:
    """File stem of a run's scores: whole takes, or their first `upto` seconds.

    >>> qc_stem(0), qc_stem(60.0), qc_stem(45.5)
    ('longform_qc', 'longform_qc_60s', 'longform_qc_45.5s')
    """
    return "longform_qc" if not upto else f"longform_qc_{upto:g}s"


def write_scores(*, sweep, run: str, takes: list[TakeScore], upto: float) -> None:
    """Write `<run>/<qc_stem>.jsonl` (one row per take) and its per-voice `.md` table."""
    stem = qc_stem(upto)
    out = sweep.STAGE_DIR / f"{stem}.jsonl"
    out.write_text("".join(json.dumps(asdict(take), ensure_ascii=False) + "\n"
                           for take in sorted(takes, key=lambda t: (t.voice, t.sid))))
    report = sweep.STAGE_DIR / f"{stem}.md"
    title = run if not upto else f"{run}, first {upto:g} s"
    report.write_text(voice_table(takes=takes, pool=sweep.load_pool(), run=title))
    logger.success(f"{len(takes)} takes scored -> {out} and {report}")


def head_tail_similarity(*, session, wav: Path, upto: float | None = None) -> float:
    """CAM++ cosine between the first and the last DRIFT_SECONDS of a take.

    With `upto`, the take is first cut to its first `upto` seconds, so the tail is the
    DRIFT_SECONDS ending there. NaN for audio shorter than twice DRIFT_SECONDS, where the
    two ends would overlap. The measure itself is `campplus.head_tail_similarity`, the
    same function the release client rerolls drifted takes with.
    """
    from campplus import head_tail_similarity as similarity
    from phone_drop import mono

    samples, rate = mono(wav)
    if upto is not None:
        samples = samples[:int(upto * rate)]
    return similarity(session=session, samples=samples, rate=rate, span_seconds=DRIFT_SECONDS)


def voice_table(*, takes: list[TakeScore], pool: dict, run: str) -> str:
    """Markdown table, one line per voice, passing voices first and best first."""
    per_voice: dict[str, list[TakeScore]] = {}
    for take in takes:
        per_voice.setdefault(take.voice, []).append(take)
    # Every take of a run shares one metric (metric_for_run), so the first take's
    # names the columns: `wer` for most languages, `cer` for CER_LANGUAGES.
    metric = takes[0].metric
    lines = [f"# Long-take QC, {run}", "",
             f"Gates: {json.dumps(GATES)}. Content judged on {metric.upper()}. "
             "Written by longform_qc.py (Claude Code).", "",
             f"| voice | identity | takes | passed | mean {metric.upper()} | worst window "
             "| min drift | failures |",
             "|---|---|---|---|---|---|---|---|"]
    order = sorted(per_voice, key=lambda v: (any(t.failed for t in per_voice[v]),
                                             statistics.mean(getattr(t, metric)
                                                             for t in per_voice[v])))
    for voice in order:
        group = per_voice[voice]
        reasons = Counter(reason for take in group for reason in take.failed)
        drifts = [t.drift for t in group if t.drift == t.drift]  # x == x drops NaN
        drift_cell = f"{min(drifts):.2f}" if drifts else "-"
        failures = ", ".join(f"{name} x{count}" for name, count in reasons.most_common())
        lines.append(
            f"| {voice} | {acoustic_donor(pool.get(voice), voice)} | {len(group)} "
            f"| {sum(not t.failed for t in group)} "
            f"| {100 * statistics.mean(getattr(t, metric) for t in group):.1f} "
            f"| {100 * max(getattr(t, f'window_{metric}') for t in group):.0f} "
            f"| {drift_cell} | {failures} |")
    return "\n".join(lines) + "\n"


def read_scores(run: str, upto: float = 0) -> list[dict]:
    """The per-take rows `score` wrote for a run, whole takes or `upto`-second prefixes."""
    sweep = sweep_for(run)
    path = sweep.STAGE_DIR / f"{qc_stem(upto)}.jsonl"
    if not path.is_file():
        raise click.ClickException(f"{path} missing: run `score` first")
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def rank_voices(rows: list[dict], *, min_takes: int, max_failures: int) -> list[str]:
    """Order the voices that qualify, most reliable first.

    A voice qualifies with at least `min_takes` scored takes of which at most
    `max_failures` failed. Requiring every take to pass made one unlucky draw fatal:
    fr_male, a shipped voice that reads fine, was dropped at the 1-take screen by a single
    runaway (WER 176, truncated). With several takes per step a voice that fails 1 of 3
    goes on and has to prove itself again, while one that fails 2 of 3 does not.

    Ranking is by failure count first, then by MEDIAN error rate over all takes (the
    take's own `metric`, WER unless the language is in CER_LANGUAGES): the median,
    because a failed take's WER can be over 100 pct and would bury an otherwise excellent
    voice under a mean, and the failures are already counted by the first key.

    >>> rows = [{"voice": "a", "wer": 0.05, "failed": False}, {"voice": "a", "wer": 1.7, "failed": True},
    ...         {"voice": "a", "wer": 0.04, "failed": False}, {"voice": "b", "wer": 0.09, "failed": False},
    ...         {"voice": "b", "wer": 0.08, "failed": False}, {"voice": "b", "wer": 0.10, "failed": False},
    ...         {"voice": "c", "wer": 0.02, "failed": False}]
    >>> rank_voices(rows, min_takes=3, max_failures=1)
    ['b', 'a']
    >>> rank_voices(rows, min_takes=3, max_failures=0)
    ['b']

    Parameters
    ----------
    rows : list of dict
        Per-take rows from `score` (keys `voice`, `wer`, `failed`).
    min_takes : int
        Takes a voice must have been scored on; fewer means it was not run deep enough
        yet (`c` above), which is not the same as passing.
    max_failures : int
        Failed takes tolerated.

    Returns
    -------
    list of str
        Qualifying voices, best first.
    """
    per_voice: dict[str, list[dict]] = {}
    for row in rows:
        per_voice.setdefault(row["voice"], []).append(row)
    ranked = []
    for voice, takes in per_voice.items():
        failures = sum(bool(take["failed"]) for take in takes)
        if len(takes) >= min_takes and failures <= max_failures:
            ranked.append((failures,
                           statistics.median(take[take.get("metric", "wer")] for take in takes),
                           voice))
    return [voice for _, _, voice in sorted(ranked)]


@cli.command("select")
@click.option("--run", required=True)
@click.option("--pool", default="GRID", show_default=True)
@click.option("--min-takes", default=1, show_default=True,
              help="Takes a voice must have been scored on to be selected.")
@click.option("--max-failures", default=0, show_default=True,
              help="Failed takes a selected voice may have (0 = every take must pass).")
@click.option("--top", default=0, show_default=True, help="Keep only the N best (0 = all).")
@click.option("--per-identity", default=0, show_default=True,
              help="At most N voices per acoustic donor (0 = no cap).")
@click.option("--header", default="", help="A comment line written first in --out (without the '#').")
@click.option("--upto", type=float, default=0, show_default=True,
              help="Rank on the scores of the first N seconds (`score --upto N`), 0 = whole takes.")
@click.option("--out", required=True, type=click.Path(dir_okay=False, path_type=Path))
def cmd_select(run: str, pool: str, min_takes: int, max_failures: int, top: int,
               per_identity: int, header: str, upto: float, out: Path) -> None:
    """Write the voices that qualify (see `rank_voices`), most reliable first.

    The identity cap is what keeps the short list diverse: without it the top 12 German
    voices could be eight variants of de_female with different articulation donors, which
    is one voice to a listener and to a dataset.

    `--header` lets longform.sh stamp the list with the rule that produced it, so a rerun
    can tell a list made under an older rule (e.g. 1 take, no failure allowed) from a
    current one and redo the step. Readers skip `#` lines (sweep.restrict, longform.sh).
    """
    os.environ["CLONING_POOL"] = pool
    sweep = sweep_for(run)
    pool_entries = sweep.load_pool()
    rows = read_scores(run, upto)
    chosen: list[str] = []
    identities: Counter = Counter()
    for voice in rank_voices(rows, min_takes=min_takes, max_failures=max_failures):
        identity = acoustic_donor(pool_entries.get(voice), voice)
        if per_identity and identities[identity] >= per_identity:
            continue
        identities[identity] += 1
        chosen.append(voice)
        if top and len(chosen) == top:
            break
    lines = ([f"# {header}"] if header else []) + chosen
    out.write_text("".join(f"{line}\n" for line in lines))
    logger.success(f"{len(chosen)} of {len({r['voice'] for r in rows})} voices selected -> {out}")


@cli.command("tiers")
@click.option("--run", required=True)
@click.option("--pool", default="GRID", show_default=True)
@click.option("--upto", type=float, default=UPTO_SECONDS, show_default=True,
              help="The prefix length `score --upto` was run with.")
@click.option("--min-takes", default=6, show_default=True,
              help="Takes a voice needs before its rate means anything.")
@click.option("--min-rate", default=0.7, show_default=True,
              help="Share of passing takes a voice needs to make a tier.")
def cmd_tiers(run: str, pool: str, upto: float, min_takes: int, min_rate: float) -> None:
    """Sort the voices into tiers by how often their takes pass, whole or cut to `upto` s.

    `tier_whole`: at least `min_rate` of the whole takes pass, usable at any length.
    `tier_<upto>s`: only the prefixes reach that rate, usable for clips up to `upto` s
    (UltiMed's are at most about 45 s). Written to `<run>/tiers.json` as

        {"upto": 60.0, "min_rate": 0.7, "min_takes": 6,
         "tier_whole": ["fr_female", ...], "tier_60s": ["h_frm_chf", ...],
         "rates": {"fr_female": {"whole": [12, 13], "60s": [13, 13]}, ...}}

    where each rate is [passed, scored]. Within a tier, voices go by rate then by takes.
    """
    os.environ["CLONING_POOL"] = pool
    sweep = sweep_for(run)
    label = f"{upto:g}s"
    rates: dict[str, dict[str, list[int]]] = {}
    for key, rows in (("whole", read_scores(run)), (label, read_scores(run, upto))):
        for row in rows:
            counts = rates.setdefault(row["voice"], {"whole": [0, 0], label: [0, 0]})[key]
            counts[0] += not row["failed"]
            counts[1] += 1

    def rate(voice: str, key: str) -> float:
        passed, scored = rates[voice][key]
        return passed / scored if scored >= min_takes else 0.0

    def ranked(key: str, voices) -> list[str]:
        return sorted(voices, key=lambda v: (-rate(v, key), -rates[v][key][1], v))

    whole = ranked("whole", [v for v in rates if rate(v, "whole") >= min_rate])
    short = ranked(label, [v for v in rates if v not in whole and rate(v, label) >= min_rate])
    out = sweep.STAGE_DIR / "tiers.json"
    out.write_text(json.dumps({"upto": upto, "min_rate": min_rate, "min_takes": min_takes,
                               "tier_whole": whole, f"tier_{label}": short,
                               "rates": rates}, indent=1) + "\n")
    pool_entries = sweep.load_pool()
    for name, voices in (("whole", whole), (label, short)):
        click.echo(f"tier {name}: {len(voices)} voices")
        for voice in voices:
            cells = "  ".join(f"{key} {p}/{n}" for key, (p, n) in rates[voice].items())
            click.echo(f"  {voice:<28} {acoustic_donor(pool_entries.get(voice), voice):<16} {cells}")
    logger.success(f"-> {out}")


@cli.command("listen")
@click.option("--run", required=True)
@click.option("--voices", "voice_file", required=True, type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option("--sid", default="p01", show_default=True, help="Which passage to excerpt.")
@click.option("--excerpt", default=25.0, show_default=True, help="Seconds kept at each end.")
@click.option("--dest", required=True, type=click.Path(file_okay=False, path_type=Path))
def cmd_listen(run: str, voice_file: Path, sid: str, excerpt: float, dest: Path) -> None:
    """Cut the first and last seconds of each voice's take and send them to the phone.

    The ear's job here is what the machine cannot judge: naturalness, accent, and whether
    the voice is pleasant enough to listen to for 100 hours of dataset. The head says how
    the voice starts, the tail whether it still sounds like itself after two minutes, and
    50 s per voice instead of 120 is what makes 8 voices x 9 languages listenable.
    """
    import soundfile

    from phone_drop import mono

    sweep = sweep_for(run)
    state = sweep.read_ledger()
    scores = {(r["voice"], r["sid"]): r for r in read_scores(run)}
    work = sweep.STAGE_DIR / "listen_excerpts"
    work.mkdir(exist_ok=True)
    meta = []
    # `#` lines are the rule stamp `select --header` writes, not voices.
    for voice in [line.strip() for line in voice_file.read_text().splitlines()
                  if line.strip() and not line.startswith("#")]:
        row = state.get((voice, sid))
        if not row or not row.get("wav"):
            logger.warning(f"{voice}: no {sid} take, skipped")
            continue
        samples, rate = mono(sweep.wav_for(voice, sid, row.get("attempt", 0)))
        span = int(excerpt * rate)
        score = scores.get((voice, sid), {})
        for part, piece in (("head", samples[:span]), ("tail", samples[-span:])):
            path = work / f"{voice}__{sid}__{part}.wav"
            soundfile.write(path, piece, rate)
            meta.append({"wav": str(path), "voice": voice, "part": part,
                         "wer": score.get("wer"), "drift": score.get("drift")})
    meta_path = work / "meta.jsonl"
    meta_path.write_text("".join(json.dumps(m) + "\n" for m in meta))
    # phone_drop owns loudness matching, ordering and the index; calling it keeps one copy.
    subprocess.run(["uv", "run", str(HERE / "phone_drop.py"), *[m["wav"] for m in meta],
                    "--dest", str(dest), "--meta", str(meta_path), "--replace",
                    "--title", f"Long-take listen, {run}"], check=True)


if __name__ == "__main__":
    cli()
