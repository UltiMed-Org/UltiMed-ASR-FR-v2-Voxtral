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

[Voxtral-4B-TTS-2603](https://huggingface.co/mistralai/Voxtral-4B-TTS-2603) by Mistral AI, unchanged weights, with **{{N_DERIVED}} extra voices** ({{N_TOTAL}} in total). They were made to add speaker diversity to the synthetic speech of [UltiMed](https://huggingface.co/datasets/Olicorne/UltiMed-ASR-FR-v2), a French medical ASR dataset, Every voice kept here passed a strict automatic reliability check on long passages, and within a language each new voice has its own timbre.

The extra voices are new entries in the voice table only: no weight of the model was trained or changed. Built with Claude Code.

| Language | Ranked voices | of which new | Mistral voices outside the ranking | Distinct timbres (ranked) |
|---|---:|---:|---:|---:|
{{SUMMARY_ROWS}}

## Reliability: how long a take can be

- **Up to 30 s**: reliable.
- **Up to 60 s**: okay, this is what every kept voice was checked on (13 of 13 long passages clean on their first 60 s).
- **Beyond 60 s**: a gamble. Long takes can start looping or drift away from the voice. Split long text into sentences or short paragraphs.

The model has no built-in protection against a take that loops or drifts: the server returns it with a 200. `server/client.py` adds it, without any ASR, and asks again with a new noise seed (up to `--attempts`, default 5) when a take fails one of these gates:

- **Length**: 3 times longer than the voice's own pace predicts for the text (a runaway), cut at its token budget, or, for texts of 10 s and more, outside 0.5x to 2x the predicted length (skipped words, stalls).
- **Codes** (on by default): the semantic codes the model emitted, which the patched server dumps per request, are checked with the same detector the selection used, which catches a take that drones on a few codes or repeats itself even at a plausible length.
- **Drift** (`--check-drift`, off by default): on takes of 30 s and more, the CAM++ similarity between the first and last 15 s must stay above 0.45, the selection gate (`--drift-min-seconds`, `--drift-threshold`).

The first take that passes is kept. If none does, the client keeps the least bad one (fewest failed gates, then the least drift) and exits with status 1. A take that passes can still misread a word; only an ASR pass would catch that.

All measurements below used `cfg_alpha` 2.0 and 16 Euler steps (`n_decoding_steps: 16` is set in `params.json`; upstream falls back to 7 without it).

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
4. **Rule**: a voice is kept only if all 13 of its takes pass on their first 60 s. Ranking within a language: the share of whole takes (about 2 minutes) that also pass, then the median WER of the 60 s prefixes.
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
- **Samples**: the first 60 s of the 3 cleanest takes. Their texts are in `samples/metadata.csv`.

</details>

## Voices

{{LANGUAGE_SECTIONS}}

<details>
<summary>Timbre similarity matrices (CAM++ cosine, percent)</summary>

Every voice of the release against every other, per language, then all languages together. In bold: {{SAME_TIMBRE_PCT}} and above, the same timbre. As a scale, two takes of one voice score {{TAKE_MEDIAN_PCT}} at the median.

{{SIMILARITY_MATRICES}}

</details>

## Usage

Any `vllm serve {{REPO_ID}} --omni` with vllm-omni works: the voices are ordinary entries of `params.json`, `tekken.json` and `voice_embedding/`. Pick one with the `voice` field of `POST /v1/audio/speech`.

The `server/` folder holds the setup the voices were measured with: the docker image (vllm-omni 0.22.0 plus a small fork that honours per-request `cfg_alpha`, noise seed and Euler steps, which stock vllm-omni silently ignores), its compose file, and `client.py` (the rerolling client described under reliability; `campplus.py` and `code_loops.py` next to it are its speaker-drift and loop detectors, the same code the voices were selected with):

```bash
cd server
./setup.sh                        # clones vllm-omni v0.22.0 and applies patches/
cp env.example .env               # set HF_TOKEN while the repo is private
sudo docker compose up -d --build
uv run client.py --voice fr_julien --text "Prescription de venlafaxine 75 milligrammes le matin." -o out.wav
uv run client.py --voice en_emma --text-file note.txt -o note.wav --check-drift --attempts 8
```

`voices.json` lists every voice with its language, rank, donors, pass rates and pace.

## License and attribution

Same license as the base model, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): Mistral states that its reference voices come from datasets such as EARS, CML-TTS, IndicVoices-R and Arabic Natural Audio, and the new voices are recombinations of those references. Weights and original voices: Mistral AI. Serving fork: patches over [vllm-omni](https://github.com/vllm-project/vllm-omni) (Apache-2.0).

You must not use this model in a manner that infringes, misappropriates, or otherwise violates any third party's rights.
