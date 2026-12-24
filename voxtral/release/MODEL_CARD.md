---
library_name: vllm
language:
- en
- fr
- es
- pt
- it
- nl
- de
- ar
- hi
license: cc-by-nc-4.0
inference: false
base_model:
- mistralai/Voxtral-4B-TTS-2603
pipeline_tag: text-to-speech
tags:
- mistral-common
- voxtral
- tts
- ultimed
---

# Voxtral-4B-TTS-2603, extra voices

> [!NOTE]
> **This is part of the UltiMed effort**, open French medical speech recognition:
> - the **dataset**: [Olicorne/UltiMed-ASR-FR-v2](https://huggingface.co/datasets/Olicorne/UltiMed-ASR-FR-v2), 3,300+ hours of French medical dictation voiced by Voxtral;
> - the **finetuned model**: [Olicorne/parakeet-tdt-0.6b-v3-ultra-UltiMed-v2.1-onnx](https://huggingface.co/Olicorne/parakeet-tdt-0.6b-v3-ultra-UltiMed-v2.1-onnx);
> - the **regex fixes**: [UltiMed-ASR-FR-v2-regex-fixes](https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-regex-fixes);
> - the **TTS harness** these voices were made and tested with: [UltiMed-ASR-FR-v2-Voxtral](https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-Voxtral).
>
> Every UltiMed repository, dataset and model is listed on [UltiMed-Org](https://github.com/UltiMed-Org).

*Mistral's Voxtral TTS with {{N_DERIVED}} more voices across 7 languages, each one checked on long passages, plus a client that rerolls takes that loop, drift or sound unnatural.*

## Contents

- [What is it](#what-is-it)
- [Why I made it](#why-i-made-it)
- [Who made it](#who-made-it)
- [Quick start](#quick-start)
- [Reliability: how long a take can be](#reliability-how-long-a-take-can-be)
- [Voices](#voices)
{{VOICES_TOC}}
- [How the voices were made](#how-the-voices-were-made)
- [Usage](#usage)
- [FAQ](#faq)
- [License and attribution](#license-and-attribution)
- [Contact](#contact)

## What is it

[Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) is Mistral AI's open-weight, high-quality text-to-speech model. It ships 20 voices over 9 languages (English, French, German, Spanish, Italian, Dutch, Portuguese, Arabic, Hindi), but unevenly: French, for example, gets only 2. Voxtral can clone any voice from a short recording, but the part that does it (the audio encoder that turns a recording into a voice) was never released with the open weights.

This repo uses a few tricks on the 20 shipped voices to get more timbres per language. A voice is a short sequence of audio codes, and those codes can be recombined: for example `fr_julien` speaks French with the timbre of Mistral's Arabic male voice, a speaker that never spoke French in the original set. That gives **{{N_DERIVED}} extra voices** ({{N_TOTAL}} in total), useful wherever more speaker diversity helps, typically when generating a whole synthetic speech dataset like [UltiMed](https://huggingface.co/datasets/Olicorne/UltiMed-ASR-FR-v2).

The **weights are unchanged**: the extra voices are new entries in the voice table only, so any vllm-omni setup that serves Voxtral serves this repo. They are new voices, not new people: each one has the timbre of one of the 20 shipped speakers (see the [FAQ](#faq)).

| | |
|---|---|
| Base model | [mistralai/Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603), unchanged |
| New voices | {{N_DERIVED}}, in French, English, German, Spanish, Italian, Dutch and Portuguese |
| Selection | every new voice read 13 long passages without a single failure on their first 60 s, and within a language each new voice has its own timbre |
| Samples | 3 x 60 s per voice, playable in this page (`samples/`) |
| Serving | the docker setup the voices were measured with, and a client that rerolls bad takes (`server/`) |
| License | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), the base model's |

## Why I made it

[UltiMed](https://huggingface.co/datasets/Olicorne/UltiMed-ASR-FR-v2) trains speech recognition on French medical dictation voiced by Voxtral, which ships only 2 French voices. Models trained on it write drug names right about 75% of the time on synthetic test audio but only about 50% on a real doctor's voice: the gap is between synthetic and real speech, not in the text. More speakers and accents in the training audio is the cheapest lever on that gap, and accented French is common among doctors. Voxtral's open checkpoint cannot clone a speaker from a recording (no audio encoder is released), so these voices are recombinations of the 20 it ships, kept only when they hold up on long passages.

## Who made it

Made by **Olivier Cornelis** ([olicorne.org](https://olicorne.org), Hugging Face [@Olicorne](https://huggingface.co/Olicorne)), French resident psychiatrist and developer, as part of UltiMed, with [Claude Code](https://claude.com/claude-code). Fully self-funded, no conflicts of interest to declare. Weights and original voices: Mistral AI.

## Quick start

Listen first: every voice has three 60 s samples under [Voices](#voices). Then, on a Linux box with a 24 GB NVIDIA GPU and docker:

```bash
cd server
./setup.sh                        # clones vllm-omni v0.22.0 and applies patches/
cp env.example .env               # set HF_TOKEN while the repo is private
sudo docker compose up -d --build
uv run client.py --voice fr_julien --text "Prescription de venlafaxine 75 milligrammes le matin." -o out.wav
```

Keep each request under about 30 s of speech for reliable takes (see [Reliability](#reliability-how-long-a-take-can-be)).

## Reliability: how long a take can be

- **Up to 30 s**: reliable.
- **Up to 60 s**: okay, this is what every kept voice was checked on (13 of 13 long passages clean on their first 60 s).
- **Beyond 60 s**: a gamble. Long takes can start looping or drift away from the voice. Split long text into sentences or short paragraphs.

The model has no built-in protection against a take that loops or drifts: the server returns it with a 200. `server/client.py` adds it, without any ASR, and asks again with a new noise seed (up to `--attempts`, default 5) when a take fails one of these gates:

- **Length**: 3 times longer than the voice's own pace predicts for the text (a runaway), cut at its token budget, or, for texts of 10 s and more, outside 0.5x to 2x the predicted length (skipped words, stalls).
- **Codes** (on by default): the semantic codes the model emitted, which the patched server dumps per request, are checked with the same detector the selection used, which catches a take that drones on a few codes or repeats itself even at a plausible length.
- **Drift** (`--check-drift`, off by default): on takes of 30 s and more, the CAM++ similarity between the first and last 15 s must stay above 0.45, the selection gate (`--drift-min-seconds`, `--drift-threshold`).
- **Naturalness** (on by default, `--no-check-utmos` to skip): [UTMOS22 strong](https://github.com/tarepan/SpeechMOS), a predicted listener score from 1 to 5, must reach 3.3 (`--utmos-threshold`). Some takes come out with a faint static or a flat delivery that no other gate sees. The threshold was set by ear on 675 short French Voxtral clips, where UTMOS ranked the takes as a listener did. UTMOS was trained on English listening tests, so in other languages a whole language can sit a bit higher or lower. The score also drops as the scored clip grows (one 60 s French take: 3.23 in 5 s windows, 2.68 whole), so only the first 10 s of a take are scored and stand for the whole take (`--utmos-seconds`, `0` scores the whole take), cut in 5 s windows averaged by length, close to the 2 to 7 s clips the threshold was set on. Example: a 38 s take whose first 10 s score 3.5 passes, whatever its last 28 s score. UTMOS22 is deterministic (the same clip scored 3 times gives the same score), so no seed is needed. The model (103 M parameters, a 392 MB download through `torch.hub` on first use) runs at about 220x realtime in 0.55 GB of VRAM on an RTX 3090 Ti, or about 28x realtime on 8 CPU threads (`--utmos-device`, `--utmos-threads`); it makes the client depend on torch.

The first take that passes is kept. If none does, the client keeps the least bad one (fewest failed length or code gates, then one that did not drift, then the highest UTMOS, then the least drift) and exits with status 1. Example: 5 takes that all pass the length and code gates but score UTMOS 2.9, 3.2, 3.0, 2.5 and 3.1: the 3.2 one is written. A take that passes can still misread a word; only an ASR pass would catch that.

All measurements below used `cfg_alpha` 2.0 and 16 Euler steps (`n_decoding_steps: 16` is set in `params.json`; upstream falls back to 7 without it).

## Voices

| Language | Mistral's voices | New voices (this repo) | Total | Ranked | Distinct timbres |
|---|---:|---:|---:|---:|---:|
{{SUMMARY_ROWS}}

"Mistral's voices" are the ones Voxtral ships, "New voices" the ones this repo adds. "Ranked" counts the voices that passed every long-form test (see [How the voices were made](#how-the-voices-were-made)); a Mistral voice that did not stays available, listed after the ranked ones. "Distinct timbres" counts voices that sound like different people (CAM++ similarity under {{SAME_TIMBRE_PCT}}%): within a language almost every new voice brings a timbre that language did not have, but over all languages the count stays at Mistral's {{N_TIMBRES_ALL}} speakers, because each new voice borrows the timbre of one of them.

Each language section below lists its ranked voices first (best first), then Mistral's voices that are outside the ranking. The columns are explained under [Column meanings](#how-the-voices-were-made).

{{LANGUAGE_SECTIONS}}

<details>
<summary>Timbre similarity matrices (CAM++ cosine, percent)</summary>

Every voice of the release against every other, per language, then all languages together. In bold: {{SAME_TIMBRE_PCT}} and above, the same timbre. As a scale, two takes of one voice score {{TAKE_MEDIAN_PCT}} at the median.

{{SIMILARITY_MATRICES}}

</details>

## How the voices were made

<details>
<summary>Method, in short</summary>

A Voxtral voice is a short prefix of audio codes (37 per 12.5 Hz frame: 1 semantic + 36 acoustic) embedded in front of the text. The open checkpoint ships no audio encoder, so new speakers cannot be cloned from a recording. The new voices are recombinations of the 20 shipped prefixes:

- **Hybrid `h_<a>_<b>`**: semantic codes of voice *a*, acoustic codes of voice *b*. The speaker identity lives in the acoustic codes, so the hybrid **sounds like *b*** while it inherits *a*'s articulation and language. For example `fr_julien` is fr_female's codes with ar_male's acoustic codes: a male voice that reads French like fr_female.
- **Mix `x_<a>_<b>_<c>`**: a weighted mix (0.6 / 0.3 / 0.1) of three voices, dominated by the first.

Because the identity follows the acoustic donor, two voices sharing it (for example `fr_julien` and `fr_mathieu`, both ar_male acoustics) sound like the same speaker. The next section measures this and keeps one of them.

</details>

<details>
<summary>Distinct timbres: one new voice per speaker</summary>

Each voice's timbre is the mean [CAM++](https://huggingface.co/csukuangfj/speaker-embedding-models) speaker embedding of its long takes (seconds 5 to 55 of each). Two voices count as the **same timbre** when the cosine similarity of those embeddings is at least {{SAME_TIMBRE}}. The threshold comes from the data: {{TIMBRE_CALIBRATION}}

Within a language, a new voice that has the same timbre as a better-ranked new voice is removed, since it adds no new speaker. Mistral's voices always stay; when one of them shares its timbre with a new voice, both stay and the "Same timbre as" column says so. Removed:

{{DROPPED_ROWS}}

Across languages, timbres repeat on purpose: a hybrid gives one shipped speaker a new language, so `fr_julien` (French) and the English, Spanish or Dutch voices built on ar_male's acoustics sound like one person. The release has {{N_TIMBRES}} distinct timbres over its {{N_KEPT}} ranked voices.

</details>

<details>
<summary>Selection funnel</summary>

1. **Grid** (short sentences): about 480 derived voices per run, each read sentences in its target language, judged by Whisper (WER) and dropped when it produced runaways or high error.
2. **Long passages**: each candidate read 13 paragraphs of about 2 minutes (in French: dense medical text with drug names, doses and units), in steps of 3, then 6, then all 13 takes, cheapest rejection first.
3. **Gates** on every take, whole and cut to its first 60 s: WER under 20%, worst 40-word window under 50%, no run of more than 12 alignment errors, no more than 6 extra repeats of a 4-gram (loops), no error rate rising toward the end, speaking pace within 0.6x to 1.5x of the passage's median, and speaker drift (CAM++ cosine similarity between the first and last 15 s) above 0.45. Arabic and Hindi are judged on CER instead of WER because the judge spells many correct words differently.
4. **Rule**: a voice is kept only if all 13 of its takes pass on their first 60 s. Ranking within a language: the share of whole takes (about 2 minutes) that also pass, then the median WER of the 60 s prefixes. A voice that passes everything but sounds clearly worse to a human listener keeps its place in the release, ranked last in its language, with a listening note under the table.
5. **Names**: each kept voice got a plausible first name matching its perceived gender (from the acoustic donor, checked against median pitch). A few voices built on nl_male's acoustics sit between the usual male and female pitch ranges and got unisex names.

Arabic and Hindi: no derived voice was good enough, so only Mistral's voices ship for them.

</details>

<details>
<summary>Column meanings</summary>

- **60 s pass**: takes whose first 60 s pass every gate, out of 13 (the rule).
- **Whole pass**: the same for the complete take (about 2 minutes): higher means the voice holds longer.
- **Median WER (60 s)**: Whisper large-v3 turbo against the text read, on the 60 s prefixes. Part of it is the judge, not the voice (numbers written as words, proper names).
- **Pitch**: median F0 over 30 s of one clean take.
- **Same timbre as**: the other voices of the language whose CAM++ similarity is at least {{SAME_TIMBRE}}, with it in percent.
- **Samples**: the first 60 s of the 3 cleanest takes. Their texts and UTMOS scores are in `samples/metadata.csv`. A sample whose UTMOS was under 3.3 was drawn again with `client.py` (same voice, the opening sentences of the same passage, up to 6 takes, then up to 20 more for the ones whose first 60 s were still under 3.3) and replaced when the new take's first 60 s scored higher. The scores in `metadata.csv` are those of the mp3s, which can sit a little under their wav (e.g. 3.29 for a wav at 3.30).

</details>

## Usage

Any `vllm serve {{REPO_ID}} --omni` with vllm-omni works: the voices are ordinary entries of `params.json`, `tekken.json` and `voice_embedding/`. Pick one with the `voice` field of `POST /v1/audio/speech`.

The `server/` folder holds the setup the voices were measured with: the docker image (vllm-omni 0.22.0 plus a small fork that honours per-request `cfg_alpha`, noise seed and Euler steps, which stock vllm-omni silently ignores), its compose file, and `client.py` (the rerolling client described under reliability; `campplus.py` and `code_loops.py` next to it are its speaker-drift and loop detectors, the same code the voices were selected with; UTMOS comes from `torch.hub`):

Start it as in the [Quick start](#quick-start). A longer text, with the drift check on and more rerolls:

```bash
uv run client.py --voice en_emma --text-file note.txt -o note.wav --check-drift --attempts 8
```

`voices.json` lists every voice with its language, rank, donors, pass rates and pace.

## FAQ

<details>
<summary><b>How did you make new voices if Voxtral cannot clone?</b></summary>

A Voxtral voice is a short prefix of audio codes the model reads before the text. Each frame has 1 semantic code (what is said, and how it is articulated) and 36 acoustic codes (how it sounds). A new voice takes the semantic codes of one shipped voice and the acoustic codes of another (a hybrid), or mixes three voices with weights. About 480 candidates per language were tried on short sentences, judged by Whisper, and the survivors read 13 paragraphs of about 2 minutes each, every take checked for errors, loops, pace and speaker drift. Only voices with 13 clean takes out of 13 on their first 60 s were kept, then one per timbre. Details in [How the voices were made](#how-the-voices-were-made), code in [UltiMed-ASR-FR-v2-Voxtral](https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-Voxtral).

</details>

<details>
<summary><b>Why?</b></summary>

To give UltiMed, and anyone else voicing text with Voxtral, more speakers and accents per language than the 20 shipped voices allow, see [Why I made it](#why-i-made-it). French goes from Mistral's 2 voices to the count in the [Voices](#voices) table.

</details>

<details>
<summary><b>Are the voices really new?</b></summary>

New voices, not new people. Measured with the CAM++ speaker embeddings used for the timbre check: {{DONOR_EVIDENCE}}. So a new voice has the timbre of its acoustic donor, and the other voice contributes the language and the way of reading it. For example `fr_julien` sounds like Mistral's Arabic male voice reading French the way Mistral's French female voice does: that speaker never spoke French in Mistral's set, and that accent did not exist in it.

The practical limit follows: hybrids can bring each of Mistral's 20 speakers to every language, but cannot create a 21st speaker. Landing between speakers was tried before this release and did not give usable voices:

- **Even blends of two whole voices** (`0.5 * A + 0.5 * B`, also 0.25 and 0.75): the voice does move (a French female / male blend sits at 150 Hz, a pitch no shipped voice has), but a blend of prefixes falls between valid codes and the model hesitates: some takes switch speaker mid-sentence, garble the first word, or come out at a third of the normal level. At 0.25 the second voice is not heard at all.
- **Blending or transforming only the acoustic codes** while keeping one voice's semantic codes: 24 interpolated voices (t = 0.5 and 1.5 between two voices) were all rejected or heard as one of their parents, and 76 conversions toward another speaker were mostly rejected (50 no, 22 maybe, 4 yes, with clicks, metallic sound and wobble), sounding like "nobody in particular" and recognised as their target once.
- **Weighted mixes** (0.6 / 0.3 / 0.1, as listed above) stay close to their heaviest parent: the one that passed the checks scores 91% to it.

Without the audio encoder, this checkpoint stays at 20 speakers.

</details>

<details>
<summary><b>Are they really useful?</b></summary>

For picking a voice: yes, every voice here read 13 long passages cleanly on their first 60 s, which several of Mistral's own voices did not (see each language's "outside the ranking" table), and most languages now have several timbres and accents to choose from.

For training speech recognition, the use they were made for: not measured yet. Whether more synthetic speakers narrow the gap to real voices is what the next UltiMed version tests. Two limits are known: every speaker is still one of Mistral's 20, and synthetic speech, however varied, is not real speech.

</details>

<details>
<summary><b>Does anything protect against a take that loops, drifts or sounds bad?</b></summary>

Not in the model or the server: a looping take comes back with a 200. `server/client.py` checks every take (length against the voice's pace, loops in the emitted codes, naturalness with UTMOS22, and optionally speaker drift between the first and last 15 s) and asks again with a new seed, up to `--attempts` times, returning the best take. See [Reliability](#reliability-how-long-a-take-can-be).

</details>

<details>
<summary><b>Why do Arabic and Hindi only have Mistral's voices?</b></summary>

No recombined voice read them reliably enough to pass the checks, so only the shipped voices are listed there.

</details>

<details>
<summary><b>Why does a new voice have "the same timbre" as one of Mistral's?</b></summary>

When a hybrid takes its acoustic codes from a Mistral voice of the same language, it sounds like that voice with another way of reading. Mistral's voices are never removed, so both stay and the "Same timbre as" column says so. Between two new voices of one language, only the better ranked is kept.

</details>

<details>
<summary><b>Can I add a voice cloned from a recording?</b></summary>

Not with this checkpoint: Mistral did not release the audio encoder that turns a recording into a voice prefix. The tools in [UltiMed-ASR-FR-v2-Voxtral](https://github.com/UltiMed-Org/UltiMed-ASR-FR-v2-Voxtral) can make more recombinations of the shipped voices, which change language and accent but not the speaker (see [Are the voices really new?](#faq)).

</details>

<details>
<summary><b>Can I use it commercially?</b></summary>

No. The base model is CC BY-NC 4.0 and the voices derive from Mistral's reference voices, so the same license applies.

</details>

## License and attribution

Same license as the base model, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): Mistral states that its reference voices come from datasets such as EARS, CML-TTS, IndicVoices-R and Arabic Natural Audio, and the new voices are recombinations of those references. Weights and original voices: Mistral AI. Serving fork: patches over [vllm-omni](https://github.com/vllm-project/vllm-omni) (Apache-2.0).

You must not use this model in a manner that infringes, misappropriates, or otherwise violates any third party's rights.

## Contact

Open a discussion on this page, or reach out via [olicorne.org](https://olicorne.org).
