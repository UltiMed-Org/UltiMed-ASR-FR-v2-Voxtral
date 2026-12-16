# Voxtral TTS: adding voices (plan and running log)

**STATUS:** Track D (2026-12-15, current): qualify at least 4 voices per language on ~120 s takes, machines reject, the user only hears a short list. D1 tooling written and committed (`sweep.py passages`, `--dump-codes`, `longform_qc.py` with its check, `longform.sh`); nothing generated yet, gates not calibrated. Older: Track C (2026-12-04) tried to move speaker identity through the 36 acoustic codes only, with a global transform instead of a per-frame search. C1 closed 2026-12-15, acceptance not met: the covariance-aware `gauss` map doubles ECAPA similarity to the target (0.17 -> 0.34), but by ear the target was heard in 1 of 76 conversions, 50 of 76 were rejected for UltiMed (clicks, metallic, wobble), and no `novel` blend gave a usable new voice. Only same-gender, mildly moved conversions are sometimes acceptable (4 Yes, 22 Maybe). Earlier status: Track A answered its French question (A6, A7) and is now being generalised. A7 established that 39 voices are 20 speakers and that identity lives entirely in the 36 acoustic codes, which is what makes A8 worth running: the acoustic donor picks who a voice is, the semantic donor picks how well it reads a language, and only the second half varies by language. A8 (branch `hybrid_voices`) builds the full grid, 380 hybrids plus 100 sparse mixes in three arity tiers, and benchmarks all 500 voices on 30 FLEURS sentences in each of 8 languages. Pool is minted and registered; the sweep has not started and needs the GPU for days. End goal is a HuggingFace push of the serving setup plus the voices and their metrics.

**NEXT ACTION:** (Track D) `./voxtral/cloning/longform_all.sh` is running every language (fr en de es it nl pt ar hi) through screen (3 passages, at most 1 failed take), confirm (6, at most 1) and stress (13, at most 2), then frees the GPU; progress in `cache/cloning/longform_all.log`. When it ends: listen to the excerpts in `<drop box>/voxtral_LONG_<lang>`, and calibrate `GATES` in `longform_qc.py` on each `cache/cloning/LONG_<lang>/longform_qc.md` against the controls (the shipped voices should pass, h_frm_chf is the known derailer). (Track C) the user decides between closing Track C (v3 voice diversity then comes from the 20 shipped voices, pitch / vocal-tract-length augmentation and a second zero-shot TTS engine, all in the v3 plan's phase 3) and a small last try: C3 on the 4 accepted C1 conversions, and/or a partial same-gender transform `y = x + lambda * (gauss(x) - x)` with lambda 0.3 to 0.7. C2 as written is not recommended (see the C1 verdict). (Track A, older) run the grid: `sudo -E ./voxtral/cloning/grid.sh` under tmux. It is 8 languages x 500 voices x 30 sentences, about 120,000 takes and 89 h of GPU, resumable at any point (stop the language in flight with `RUN=GRID_<lang> ./voxtral/cloning/stop_all.sh` and re-launch the same command later; `./voxtral/cloning/grid.sh --list` says where each language got to). Reports with `./voxtral/cloning/grid_report.sh`, which is safe to run while the sweep is still going. Still open from A7 and not blocking: nobody has listened to the 29 kept French voices, whose audition copy is at `<drop box>/voxtral_29_voix` (regenerate with `uv run voxtral/cloning/audition.py --dest DIR`).

Everything below is unchanged from before the benchmark.

**Previous next action, kept for the resume instructions:** run the FLEURS benchmark (stage A7): `sudo -E ./voxtral/cloning/fleurs.sh` under tmux. It is resumable, so stop it whenever the GPU is needed with `RUN=FLEURS ./voxtral/cloning/stop_all.sh` and start it again with the same command. Results land in `cache/cloning/FLEURS/stats.md` (per voice: min, p25, median, mean, p75, max, stdev of WER and CER) and `per_sentence.csv`. Then fill in A7's Result. The production set remains `cache/cloning/A6/keepers.md`: 20 voices, one per identity, each measured on 12 sentences, callable as `./tts.py -t "..." --voice <name>`. Two optional follow-ups if wanted. (1) Generalise the recipe to another language: pick a base that reads language L at 0 pct as the semantic donor, cross it with all 20 acoustic identities, sweep with L sentences (`sweep.py sentences --corpus cache/cloning/corpus/<L>.txt`, everything else unchanged). (2) Prune the registered pool: 420 candidates are registered in the checkpoint and only 20 are keepers, so `derive_voices.py clean` followed by re-registering just the keepers would cut model init and make `--voice` completions readable.

**Agent:** written with Claude Code. Any agent picking this up: read "How to use this file" first, do the next unchecked step only, then update STATUS / NEXT ACTION / the session log and commit.

## Goal

More **acoustic diversity** when generating an audio dataset with the `voxtral-tts` service. Not identity cloning of a specific person, not a product feature.

Consequences of that framing, which relax the problem a lot:

- Any new voice that sounds natural, distinct and stable is a win. It does not have to match the source clip closely.
- The LLM side stays untouched. `fr_female` output quality is already the bar, and nothing here changes generation, sampling, cfg or euler steps.
- A voice that sounds like "a French man in his fifties, slightly hoarse" is useful even if it sounds nothing like the person in the reference clip.
- Failure is cheap. A bad voice is deleted, no server change, no rebuild.

Non-goals: natural-language voice description (ruled out, the model has no text conditioning path for style), changing the acoustic decoder, retraining anything large, publishing weights.

## How to use this file

Sessions are days apart, so this file is the only memory. Rules:

1. Start by reading the STATUS and NEXT ACTION lines at the top, then the last row of the session log at the bottom.
2. Do **one stage** per session. Stages are sized to fit one sitting.
3. Every stage has an **acceptance test**. If it fails, write what happened in the Result field and stop. Do not improvise the next stage on top of a failed one.
4. End every session by updating: the stage checkbox, the stage Result field, the STATUS line, the NEXT ACTION line, and a new session log row. Then commit (one commit per session, message `plan: <stage> <outcome>`).
5. Keep code in `voxtral/cloning/`, artifacts in `cache/cloning/` (already gitignored, so `.pt` and intermediate files stay out of git).
6. Scripts follow the repo convention: standalone `uv` scripts with PEP 723 inline deps, no venv, no shared package.
7. **The agent cannot run `sudo docker`** (no password, no TTY), so anything server-side goes into `voxtral/cloning/step.sh`. The agent updates `stage_<x>()` and the `CURRENT_STAGE` variable, the user runs `./voxtral/cloning/step.sh`, and the run is teed to `cache/cloning/logs/<stage>-<timestamp>.log`. The agent reads that log next session instead of asking for pasted output.

Checkbox legend: `[ ]` todo, `[x]` done and accepted, `[!]` attempted and failed (see Result), `[-]` skipped deliberately.

## Environment notes

- GPU is a 3090 Ti, 24 GB. The `voxtral-tts` service takes `VOXTRAL_GPU_MEM_UTIL=0.7` of it, so **stop the service before any local torch work**: `sudo docker compose stop voxtral-tts`. Both at once will OOM.
- Ampere (sm_86) does bf16 natively. The decoder is small (roughly 100 M params), so all of Track B fits in a couple of GB. No flash-attn needed for offline work.
- Model files are already downloaded at `cache/huggingface/hub/models--mistralai--Voxtral-4B-TTS-2603/snapshots/<sha>/`. Referred to below as `$SNAP`.
- Source clips: `voxtral/audios/` currently holds test output, not references. **TODO:** decide which clips are the reference material (`voices/` is the TADA reference source and is probably the right pool). Pick 3 to 5 clean, single-speaker, 8 to 20 s clips before Stage B4.
- Reminder from `CLAUDE.md`: HF snapshot files are symlinks into `blobs/`, which are content-addressed and can be read-only. `voxtral/entrypoint.sh:246` already patches `params.json` in place via `os.path.realpath()` plus `os.chmod(0o644)`, and re-applies it idempotently at every boot. Follow that same pattern, and expect an HF refresh to undo edits.

## Background (so no session has to re-derive it)

A "voice" in Voxtral is **not** a speaker vector. It is a pre-encoded reference clip, 5 to 17 s of real audio, frozen as a prefix in the LLM's embedding space.

- `$SNAP/voice_embedding/<name>.pt` is a bfloat16 `[N, 3072]` tensor. N is frames at 12.5 Hz, so `fr_male` is 97 frames (7.76 s), `neutral_female` is 218 (17.44 s).
- `$SNAP/tekken.json` -> `audio.voice_num_audio_tokens` maps name to N. mistral_common emits exactly N placeholder tokens (id 24) for that voice.
- `$SNAP/params.json` -> `multimodal.audio_tokenizer_args.voice` is the name list that becomes `supported_speakers` server side.
- At request time the server sends only the **name**. `voxtral_tts.py:209-218` (`tts_preprocess`) looks up the tensor and scatters it into the id-24 positions.
- Each frame of that tensor is the **sum of 37 codebook lookups** in a shared `[9088, 3072]` table (`mm_audio_embeddings.audio_codebook_embeddings`): 1 semantic code (VQ, 8192 entries, 256 latent dims) plus 36 acoustic codes (FSQ, 21 levels, 36 latent dims). See `voxtral_tts_audio_tokenizer.py:968` (`encode_tokens`) and `:349` (`MistralAudioCodebook.encode`).
- The **encoder is missing** from the open weights (`voxtral_tts_audio_tokenizer.py:983` raises on `encode_waveforms`). The **decoder ships in full** (`audio_tokenizer.decoder_blocks.*`, 112 tensors, plus `output_proj`). That asymmetry is the whole reason for Track B.

## Track A: free diversity from the 20 shipped voices

No training, no decoder, no GPU beyond the running server. This may already satisfy the goal, so it runs first.

### [x] A1. Inventory and registration mechanics

Write `voxtral/cloning/voices_tool.py` with three subcommands:

- `list`: read `$SNAP/voice_embedding/*.pt`, print name, N, duration, dtype, plus the matching `tekken.json` entry, and flag any mismatch.
- `add --name X --from <file.pt>`: write the tensor, add `X` to `params.json`'s voice dict and to `tekken.json`'s `voice_num_audio_tokens`, both idempotent, both handling the symlink-into-blobs case (resolve realpath, chmod 0644, never write through a symlink you did not resolve).
- `remove --name X`: the inverse.

Acceptance: `list` prints 20 voices with N matching `tekken.json` exactly. Then `add` a copy of `fr_female` under the name `zz_test`, restart the service, and `./tts.py -t "Bonjour, ceci est un test." --voice zz_test -o /tmp/zz.wav` produces audio identical in character to `fr_female`.

Estimated: 1 to 2 h. Notes: the server reads voices once at model init, so every registration needs `sudo docker compose up -d voxtral-tts` (not `restart`). (Superseded, kept for the record: this line originally guessed `HF_HUB_OFFLINE=1` as the fix for `hf_hub_download` clobbering the edits. It is not, see the Result addendum below.)

**Result:** 2026-09-09, Claude Code. `voxtral/cloning/voices_tool.py` written (click + loguru, PEP 723, no torch: it only copies a file and patches two JSON dicts). Subcommands `paths`, `list`, `add`, `remove`, `restore`.

Host-side acceptance PASSED:

- `list` shows all 20 shipped voices with `.pt` frame counts matching `tekken.json` exactly, 0 problems. Frame counts are derived from the tensor's byte size rather than trusted, so drift cannot go unnoticed.
- `add --name zz_test --from-voice fr_female` registered a 97-frame copy, byte-identical to the source.
- `add` then `remove` of a throwaway voice round-tripped cleanly, leaving 21 voices.
- `remove --name fr_male` correctly refuses shipped voices (their `.pt` is still a `blobs/` symlink).
- `params.json` and `tekken.json` stayed valid, kept every other key, and `n_decoding_steps` is still 16, so entrypoint.sh's own patch survives this tool.
- Pristine copies of both configs saved to `cache/cloning/backup/`, restorable with `voices_tool.py restore`.

Container-side acceptance NOT run yet: `sudo` needs a password and the agent has no TTY. `zz_test` is left registered. Run:

```
./voxtral/cloning/step.sh
```

It handles the :8003 clash with `crispasr-tts`, brings up `voxtral-tts` with `up -d` (not `restart`), waits for `tts.py --check` to pass, prints the container's own "Available voice embeddings" line, then synthesizes the same sentence twice with `--noise-seed 7`, once with `fr_female` and once with `zz_test`.

Acceptance is sharper than "sounds similar": with the seed pinned the fork's per-frame noise is reproducible and the rest of the pipeline is deterministic, so the two wavs should be **byte identical**. `cmp` decides it. Output lands in `cache/cloning/out/`, the whole run in `cache/cloning/logs/a1-*.log`, which the agent reads next session. Then clean up with `./voxtral/cloning/voices_tool.py remove --name zz_test`.

**Result addendum, same day, two failed boots before the working fix:**

Registering a local voice **bricked the server** rather than being politely ignored. Root cause at `voxtral_tts.py:134`: stock vllm_omni loads voice embeddings with `hf_hub_download(repo_id, f"voice_embedding/{sid}.pt")` for **every** name in `params.json`. Since the model is named by repo id, that goes to the REMOTE repo, so `zz_test.pt` (which exists only on disk) 404s, `StageEngineCoreProc` exits 1, and `restart: unless-stopped` turns it into a silent boot loop that looks exactly like a slow first boot. That cost the first 30-minute run.

**First fix was wrong.** `HF_HUB_OFFLINE=1` in the service environment makes those lookups resolve from `/cache`, but it also breaks vLLM's own config resolution for a repo-id model: `Invalid repository ID or local directory specified: 'mistralai/Voxtral-4B-TTS-2603'`, then `Could not determine model_type` and `Could not detect config format for no config file found`. Note the asymmetry that made this misleading: the entrypoint's own `hf_hub_download(model, "params.json")` works fine offline, so the flag looks harmless right up until vLLM starts. Reverted, with a comment in `docker-compose.yml` so nobody re-adds it.

**Actual fix: fork patch 0005**, `_resolve_voice_embedding()` in the `perso` branch. It tries `local_files_only=True` first, falls back to a real download, and returns `None` (caller skips the voice, logging a warning) instead of raising. So locally-added voices work, shipped voices still download on a cold cache, and a typo degrades to one missing voice rather than a dead server. This reaches the container **only through a rebuild**, since the Dockerfile installs `vllm_omni` from the local clone, hence `step.sh` now uses `up -d --build`.

Guards added so this cannot silently repeat: `step.sh` refuses to start when the fork source lacks `_resolve_voice_embedding`, and `voices_tool.py` warns on `add` for the same reason.

**Container-side acceptance PASSED**, 2026-09-09, Claude Code, third run:

- The container's own log lists `zz_test` among `Available voice embeddings`, so the snapshot edit reached model init through patch 0005.
- `fr_female` and `zz_test` both synthesized "Bonjour, ceci est un test de voix." at `--noise-seed 7`: 115244 bytes each, **byte identical** under `cmp`. The registration path is faithful, and per-request noise seeding is confirmed reproducible across voices as a bonus.
- Boot to healthy took **1147 s** (~19 min) including the image rebuild, so the 1800 s budget is right and 900 s was never going to work.

One client bug found and fixed on the way: `tts.py --check` sent no `voice`, which TADA tolerates (it uses whatever reference it was started with) but vllm-omni refuses with a 400 on every request. So `--check` reported a perfectly healthy Voxtral server as down, and `step.sh` sat in its wait loop watching 400s go by for 1147 s. `cmd_check` now passes `--voice` when given and, on that specific 400, retries once with `VOXTRAL_CHECK_VOICE`. Also fixed a false "no Available voice embeddings line" warning caused by `pipefail` plus `grep -m1` (SIGPIPE on the upstream `docker compose logs`).

`zz_test` removed after the test.
### [ ] A2. Derived voices: truncation, cross-lingual, interpolation

Cheap manipulations of existing prefixes, each producing a new registered voice:

- **Truncate**: first k frames of a voice (k = 40, 60, 97). Shorter prefix, different prosody anchor.
- **Cross-lingual**: use `es_male`, `it_female`, `pt_male`, `nl_male` with French text. Accented French is legitimate diversity for a dataset, and costs nothing but a request.
- **Interpolate**: `alpha * A + (1 - alpha) * B` at alpha in {0.25, 0.5, 0.75}. Lengths differ, so truncate both to `min(N_A, N_B)` first.
- **Concatenate**: first half of A followed by second half of B.

For each, synthesize the same French sentence and keep a labelled wav. Build a contact sheet directory `cache/cloning/A2/` with one wav per variant plus a `notes.md` of subjective judgements (natural / robotic / unstable / distinct-from-parents).

Acceptance: at least **4 new voices** that are clearly distinct from the 20 originals and sound as natural as `fr_female`. If interpolation gives mush, truncation and cross-lingual alone probably still clear the bar.

Estimated: 2 to 3 h, mostly listening.

**Result:** 2026-09-09, Claude Code, host side. `voxtral/cloning/derive_voices.py` written (click + loguru + CPU-only torch via a pinned PEP 723 index, so ~200 MB instead of ~2.5 GB of CUDA and no contention with the running server). It does tensor surgery only and shells out to `voices_tool.py add` for registration, so the three-files-must-agree logic is not duplicated. Ops: `head`, `tail`, `mix` (alpha blend, both cut to the shorter), `cat`. Math runs in float32 and is cast back to bfloat16 on save, so a derived file is format-identical to a shipped one.

8 variants built and registered, all `d_*` so `clean` can remove exactly what was created. `voices_tool.py list` reports 28 voices, 0 problems:

| voice | recipe | frames |
|---|---|---|
| d_frf_head40 | fr_female[:40] | 40 |
| d_frf_head60 | fr_female[:60] | 60 |
| d_frf_tail60 | fr_female[-60:] | 60 |
| d_frf_itf_50 | 0.5 fr_female + 0.5 it_female | 97 |
| d_frf_esf_50 | 0.5 fr_female + 0.5 es_female | 97 |
| d_frf_frm_50 | 0.5 fr_female + 0.5 fr_male | 97 |
| d_frf_frm_25 | 0.75 fr_female + 0.25 fr_male | 97 |
| d_frf_itf_cat | fr_female[:48] + it_female[48:] | 172 |

Cross-lingual needs no registration at all (shipped voices, French text), so `stage_a2()` just adds `es_male`, `it_female`, `pt_male`, `nl_male` to the sweep. 13 takes total, same text and same `--noise-seed 7` throughout so every difference is attributable to the prefix, plus `fr_female` as the anchor the acceptance bar is set against. Container side pending: one boot, then listening.

**Sweep done**, 2026-09-09, Claude Code, `cache/cloning/logs/a2-20260909-212024.log`. All 13 takes returned 200, and `cmp` confirms all 13 are pairwise distinct, so no variant silently collapsed onto a parent. `wav_stats.py` (added this session, stdlib-only triage: duration, autocorrelation F0, rms) says:

| voice | sec | F0 Hz | rms |
|---|---|---|---|
| fr_female (anchor) | 7.04 | 188 | 1321 |
| d_frf_esf_50 | 6.40 | 207 | 412 |
| d_frf_frm_25 | 6.96 | 188 | 890 |
| d_frf_frm_50 | 8.24 | 150 | 946 |
| d_frf_head40 | 6.32 | 207 | 1623 |
| d_frf_head60 | 7.28 | 188 | 1546 |
| d_frf_itf_50 | 8.16 | 214 | 559 |
| d_frf_itf_cat | 8.72 | 194 | 1177 |
| d_frf_tail60 | 7.68 | 190 | 1111 |
| es_male | 9.76 | 118 | 1540 |
| it_female | 8.72 | 194 | 1240 |
| nl_male | 9.68 | 182 | 1601 |
| pt_male | 8.88 | 128 | 1777 |

Reading, to be confirmed by ear:

- **Blending moves the voice, it does not just average it.** `d_frf_frm_50` lands at 150 Hz, between its 188 Hz and 150-ish parents, a register no shipped voice occupies. If it sounds natural, interpolation is a real axis and A3 should expand it (more pairs, more alphas), not drop it.
- **The two cross-language blends look like the predicted mush**: rms 412 and 559 against the anchor's 1321, i.e. a third of the level, which is what a decoder hedging on an off-manifold prefix produces. Same-language `frm` blends sit at 890 to 946, much closer.
- **Truncation is safe**: all three at or above the anchor's level. `head40` also shifts pitch up to 207 Hz, so shortening is not neutral, it is its own axis.
- **Cross-lingual is the cheapest diversity of all**: 118 and 128 Hz, 25 to 40 percent slower, zero registration, zero risk.

Note the seed makes takes comparable but not neutral: all 13 share `--noise-seed 7`, so a single unlucky draw affects them all equally. Worth a second sweep at another seed before rejecting a variant on one bad take.
### [x] A3. Decision point

If A2 produced enough usable voices for the dataset, **stop here** and mark Track B as skipped. Write down how many voices exist and how diverse they actually are. Track B is only worth it if A2 falls short or if the diversity is too obviously "the same 20 speakers, blended".

**Result:** 2026-09-09, Claude Code. Two separate findings.

**1. A2 cleared its bar.** The user's listening table (`cache/cloning/A2/notes.md`) marks 6 keepers: `d_frf_head40`, `d_frf_head60`, `d_frf_tail60`, `d_frf_itf_50`, `d_frf_itf_cat`, plus `fr_female` itself. Judgements worth carrying forward:

- Truncation is reliable and mild. `tail60` was called indistinguishable from the parent, the two `head` cuts only slightly different, so the axis works but its range is narrow.
- `d_frf_itf_50` and `d_frf_itf_cat` were both heard as genuinely different voices, the splice with "a bit of an accent". Cross-language blending is therefore NOT uniformly mush.
- The failure mode is a **seam**, not a smear: `d_frf_esf_50` switches voice mid-utterance ("before 'le vieux chêne' it uses a different voice than after") and `d_frf_frm_50` garbles "bonjour" before settling into a good male voice. Both are the frame-by-frame average being coherent in places and not others, which matches the low rms flagged in triage. So a blend is worth keeping only if it holds ONE identity across the whole utterance.
- `d_frf_frm_25` was indistinguishable from the parent: at 25 percent the partner barely registers.
- Cross-lingual works but costs intelligibility: `nl_male` was rejected for a strong accent, `it_female` and `pt_male` kept with reservations, and `es_male` "fails during 75 and after", i.e. on the number, which is where a non-French speaker prefix hurts most.

**2. A claim I got wrong, corrected the same day by A4.** I read `serving_speech.py::_build_voxtral_prompt` and `_validate_voxtral_tts_request` and concluded that `ref_audio` cloning worked without the missing encoder, on the reasoning that `multi_modal_data: {"audio": [...]}` meant the AR LLM's own audio-understanding tower. That reasoning stopped one frame too early. The real chain is `embed_multimodal` (`voxtral_tts_audio_generation.py:1022`) -> `audio_tokenizer.encode_waveforms` (`voxtral_tts_audio_tokenizer.py:985`), which raises *"requires encoder weights which are not available in the open-source checkpoint"*. **The multimodal audio input IS the codec encoder.** Cloning hits exactly the piece that is missing, and the Background section was right all along.

Two things from A3 survive and matter. First, the request path is complete right up to the encoder call, so a checkpoint shipping encoder weights would clone with no code change. Second, `encode_tokens` (same file, just above `encode_waveforms`) turns codes into the `[N, 3072]` prefix by summing the 37 codebook lookups: that is B1's premise confirmed in shipped code, so recovering codes is sufficient and no encoder is needed for the second half of Track B.

**Decision: Track B is the route.** There is no shortcut past the missing encoder, so cloning `olivier 2.ogg` and `alicia2.ogg` means decoder inversion. Track A's 6 derived voices stay useful meanwhile, but they are blends of other people's voices, not the two targets.

Stage A4 below carried the actual goal, and is where this fell over.

### [!] A4. Clone the target voices via ref_audio: FAILED, mechanism unavailable

The user's own success criterion: `voices/olivier 2.ogg` and `voices/alicia2.ogg` must come out sounding like those people. Longer takes of the same two speakers exist (`voices/olivier.ogg`, `voices/alicia.ogg`), so the sweep does both lengths per speaker to see whether more reference audio clones better.

`step.sh a3` runs it: rebuild (soxr), boot, one anchor take with `fr_female` to prove the server is fine independently of cloning, then four clones at one fixed text and `--noise-seed 7`. Output in `cache/cloning/A3/wav/`.

Acceptance: both short clips produce a recognisable imitation of their speaker. Failure modes to watch for and what each would mean:

- Right speaker, wrong prosody or a wobbly identity: usable, tune with a longer or cleaner reference clip.
- Generic voice unrelated to the clip: the audio reached the model but carried no identity, so check the clip's sample rate and length against what `encode_speech_request` produced.
- Another `soxr` 400: the image did not actually rebuild (`up -d --build --force-recreate` is what `start_voxtral` does, check the log).

**Result:** 2026-09-09, Claude Code. Failed, and structurally, not as a bug we can fix.

Run 1 (`cache/cloning/logs/a3-20260909-222246.log`): `soxr` fixed, so the request reached the model. The anchor take with `fr_female` succeeded, then the first clone returned `500 EngineCore encountered an issue` and every request after it got `Broken pipe` / `Connection reset`: the engine process was dead.

Run 2 (`diag`) recovered the traceback:

```
embed_multimodal (voxtral_tts.py:286)
  -> embed_multimodal (voxtral_tts_audio_generation.py:1022)
    -> audio_tokenizer.encode_waveforms (voxtral_tts_audio_tokenizer.py:985)
RuntimeError: encode_waveforms requires encoder weights which are not
available in the open-source checkpoint.
```

Two lessons:

1. **`ref_audio` is not a way around the missing encoder, it is the way INTO it.** See the A3 correction above.
2. **One clone request killed the whole engine.** The raise happens inside `execute_model`, which vLLM treats as fatal, so it took down concurrent traffic too, from an unauthenticated request. Fork patch 0006 refuses `ref_audio` in `_validate_voxtral_tts_request`, turning an outage into one 400 that explains itself. Remove that guard if a checkpoint ever ships the encoder: everything else on the path already works.

`tts.py --ref-audio` and the `soxr` layer are kept. They cost nothing, they are correct, and they are exactly what a working checkpoint would need.

### [ ] A5. How many usable, distinct French voices do the 20 bases actually yield?

Track B is blocked (B8), so the goal reverts to what it always was: acoustic diversity for dataset generation. The honest answer to "how many voices can we get" has never been measured, only extrapolated from A2's **13 auditioned takes**, and **5 of the 20 shipped voices have never been tried on French at all** (`neutral_male`, `neutral_female`, `casual_male`, `casual_female`, `cheerful_female`).

My estimate before measuring, recorded so the sweep can prove it wrong: 8 to 12 genuinely distinct French-clear voices, plus 8 to 10 marginal ones acceptable for a dataset but not a demo. The binding constraint is distinctness, not intelligibility: truncation was heard as "indistinguishable from the parent", so it makes variants, not voices.

`stage_a5()` in `step.sh` synthesizes all 20 bases on two French texts at one fixed seed, then scores them with `voice_survey.py`. What is measured rather than judged:

- **Intelligibility**, as word error rate between the transcript and the text the voice was asked to read. Anything above 30 pct is garbled rather than accented and is rejected before anyone listens. Two texts because A2 measured that accented prefixes stay fluent on easy material and break on numbers and liaisons; neither text contains digits, since "75" against "soixante-quinze" would score as an error no listener would hear.
- **Pitch neighbours**, as median F0. Two survivors within 10 Hz get flagged to be heard back to back, because the cheap way to end up with 20 voices that are really 8 is to never check.

Naturalness and identity stay with the listener; the point is to spend those ears on the survivors. The two GPU phases never overlap: `voxtral-tts` is stopped before the ASR stack comes up.

Acceptance: a defensible count of French-clear bases, and a keep/drop decision per voice. Estimated: 15 to 45 min of machine time depending on boot, plus a listening pass.

**Result:** the machine half is done, `cache/cloning/A5/survey_hard.md` and `survey_easy.md` hold the ranked tables, the wavs are in `cache/cloning/A5/{hard,easy}/`. The listening pass is the remaining half and it is the user's.

**All 20 bases are intelligible in French on both texts.** Hard text: worst is `nl_female` at 26 pct WER, then `hi_male` 21, then `de_male` and `es_female` at 16; eight voices sit at 5 pct, which is one word out of nineteen. Easy text: **every single voice scores 0 pct**. So the intelligibility filter I designed A5 around rejected nobody, and my pre-registered estimate of 8 to 12 French-clear voices was too pessimistic about clarity.

That is a weaker result than it looks, and the reason matters. The scorer is whisper-large-v3-turbo, which is trained to be robust to accent, so WER measures *garbling*, not *accentedness*: a voice can read the sentence perfectly and still sound Dutch. A2's ears found `es_male` mangling numbers, and this sweep put `es_male` at 11 pct on a text whose numbers are spelled out. **WER is a floor test, and the floor turned out to be low.** The binding constraint is exactly where the stage text predicted: distinctness and accent, both of which need the listener.

Two things the sweep measured that were not in the design:

- **Speaking rate spreads 3x**, from 4.5 words/s (`fr_female`, `fr_male`) down to 1.4 (`cheerful_female`), and it splits cleanly by voice family: the five English-styled voices (`neutral_*`, `casual_*`, `cheerful_female`) are all under 2 words/s on the hard text while the language-named ones are above 2. Same text, same seed, so this is the prefix, not the sampler. Interpreted two ways and only ears can pick: either a real prosodic axis worth keeping, or those voices drawling their way through a language they were not recorded in. A silence check ruled out the boring explanation: leading and trailing silence is under 0.5 s everywhere, and the long takes are genuinely slow speech, not padding. `w/s` is now a column in the survey.
- **F0 moves with the text**, by up to 30 Hz for the same voice (`fr_female` 176 Hz on the hard text, 207 on the easy one), so the two pitch-neighbour lists disagree. Median F0 is a prosody statistic, not a speaker statistic. The neighbour list is still worth using as a listening shortlist, but a pair being 0.0 Hz apart on one text is not evidence of anything on its own.

Kept honest: `w/s` divides by total take duration, so it understates rate by whatever silence is present (about 0.2 s per take).

Delivery bug found and fixed on the way (commit `4ede227`): `voice_survey.py` handed `asr.py` the full `/v1/audio/transcriptions` route as its `--url`, but `asr.py` takes a base url and appends that route itself, so the first scoring pass 404'd on all 20 takes and scored every one at 100 pct WER. No test ships with the fix because the repo has no test suite; a live call catches it immediately.

### [x] A6. Expand the survivors, on-manifold if possible

Only worth building once A5 gives a base count. Two axes, and they are not equally promising.

The existing derivation ops (`derive_voices.py`) work in the LLM's embedding space: `head k` and `tail k` truncate, `mix a b alpha` is an elementwise weighted average truncated to the shorter prefix, `cat a b split` splices frame-wise. **Generalising `mix` to N voices is one line and I expect it to make things worse**, for a reason B6 already measured in a different guise: a prefix is a sum of 37 codebook lookups, an average of prefixes is not, and averaging N of them shrinks the distance from the global centroid by roughly sqrt(N). Three-way mixes should sound *more* average and *less* distinct, which is the opposite of the goal. Sparse weights (0.6 / 0.3 / 0.1) keep one identity dominant and are the version worth trying.

The better axis is **code-level recombination**, which B1 and B2 made possible and nobody has used. B1 recovered the exact codes of 18 of the 20 voices, and `encode_tokens` builds a prefix by summing 37 codebook lookups, so a hybrid built by taking the semantic code row from voice A and the 36 acoustic scalars from voice B **is a valid code tuple by construction**. That is a genuinely different object from an embedding average: the mush failure mode A2 measured comes from landing between codebook rows, and this cannot land between them. 18 x 18 gives 324 candidates, free, no training. Whether the LLM finds an unseen semantic/acoustic pairing natural is the open question, and it is exactly the kind of thing one sweep answers.

**Result:** built and run. 420 candidates (380 hybrids over the full ordered grid, 40 sparse three-way mixes), 440 voices swept including the 20 bases as controls, 880 takes, 40 minutes of GPU. Tooling: `derive_voices.py pool`, `sweep.py`, `driver.sh`, `stop_all.sh`, `voice_distance.py`.

**Speaker identity lives in the 36 acoustic codes, and the semantic code carries what is said.** Two independent measurements agree. Pitch: a hybrid's F0 correlates +0.97 with its acoustic donor and -0.05 with its semantic donor. Speaker embedding (ECAPA-TDNN on VoxCeleb): a hybrid sits at 0.86 cosine similarity to its acoustic donor and 0.20 to its semantic one, where two *different* shipped voices sit at most 0.53 apart. This answers a question open since B1 and it was free, in the sense that the grid was going to be swept anyway.

**So the hybrids do not add speakers, they repair them.** 380 hybrids are 20 identities x 19 ways of articulating. That is a real and useful gain, just not the one I expected: six identities that could not read French now can. `es_male` scores 53 pct WER on its own and 0 pct as `h_def_esm`; `casual_male` 42 to 0; `neutral_female` 42 to 3; `casual_female`, `neutral_male`, `pt_male` likewise. `keepers.md` holds the production set, **one usable French voice for all 20 identities**, up from the 14 that pass unaided.

**The sparse mixes were wrong in an interesting direction.** I predicted they would land between codebook rows and come out bland. They are not bland: several sit 0.39 to 0.47 from the nearest shipped voice, below the 0.53 that separates two real recordings, which would make them speakers who do not exist in the checkpoint. But they buy that distance with intelligibility: correlation between distance-from-nearest-base and WER is **-0.58**, and every mix that clears the WER gate is back at 0.63 or more. Far from the bases and readable do not co-occur. The distance was degradation wearing a costume, which is exactly the confound a speaker-embedding metric cannot see on its own and ears can.

**The deeper re-sweep ran, and the caveat was justified.** 60 finalists x 12 sentences, 21 minutes. **11 of the 20 keeper picks changed**, and the depth-2 estimate of a voice's median WER was off by 5.9 points on average and 48 points at worst. Two sentences was measuring luck.

It also exposed two flaws in how the winner was chosen, both now fixed (`759da5e`). Raw WER mostly ranked which sentences a voice happened to get: the median voice scores 0 pct on one screen sentence and 33 pct on the one containing "Idiothele" and "mygalomorphes", where even `fr_female` loses a third of the sentence. Scores are now the mean excess over each sentence's own median, so 0 is typical and negative is better, and the mean rather than the median because `h_nem_def` read 11 of 12 sentences as well as `fr_female` and the twelfth at 89 pct, which a median hides and a dataset would not survive. Separately, candidates measured on 2 sentences were beating ones measured on 12 by never having been asked the hard ones, so only the deepest-measured members of an identity group now compete.

**With the noise removed, the picks show a pattern that the shallow pass had buried.** 18 of the 20 keepers are hybrids, and the semantic donor is `fr_male` (8), `fr_female` (7) or `de_female` (3). All three are voices that read French at 0 pct themselves. So the rule is not "the semantic donor must be French", it is **the semantic donor must be a voice that already reads the target language cleanly**, and it then lends that to any acoustic identity. That is a recipe, and it should generalise to other languages with no new machinery: pick a clean reader of language L as the semantic donor, cross it with all 20 acoustic identities.

Two identities stay marginal even at their best: `hi_male` (+20.0 excess) and `neutral_male` (+13.9). The other 18 land between -2.6 and +6.1.

**A5's verdict needed correcting.** On harder prose only 14 of 20 bases pass, against A5's "all 20 intelligible". The failures are real, not scoring noise: `es_male` renders "Ce site geologique" as "C'est-ce que j'ai l'hopital". A5's two hand-written sentences were too forgiving; 12 Wikipedia sentences discriminate.

The user listened to a 9-voice shortlist spread across pitch and confirmed all nine are distinct voices, which is consistent with the metric: those nine had nine different acoustic donors.

**Answer to the question that started this stage:** the checkpoint yields **20 distinct French-clear voices**, one per shipped identity, and that is a ceiling rather than a sample. Nothing in either operation creates a new intelligible speaker. More identities would need the encoder (Track B, blocked) or a different engine (TADA on `crispasr-tts`).

### [x] A7. Benchmark the keepers on the whole of French FLEURS

A6 settled *how many* usable voices exist by screening them on 12 sentences picked out of Wikipedia. That corpus has one structural problem for anything beyond a screen: it was chosen by the same process that built the voices, filtered to be easy on purpose (no digits, at most one interior capital, French letters only), and it is 12 sentences long. It answers "is this voice broken". It cannot answer "how well does this voice read French", and that second number is the one that matters now, because the point of the track is to generate an audio dataset and a voice that fails on 5 pct of arbitrary prose will put broken audio in it.

FLEURS is the right corpus for that: 332 unique sentences in the fr_fr test split (8520 words, 9 to 65 words each, median 24), nothing to do with how the voices were built, unfiltered, and the benchmark everyone else reports ASR numbers on. Both error rates are recorded per sentence, because they separate two different failures: WER counts a mispronounced ending as a whole word lost, CER counts it as a character, so a large gap between them means mangled morphology while the two moving together means the voice read different words.

The run is the same machinery as A6 with the run directory as a parameter (`CLONING_RUN`, default A6), not a second copy of it. `fleurs.sh` is the entry point, `driver.sh` remains the engine, `RUN=FLEURS ./stop_all.sh` parks it, and restarting repeats nothing.

**Caching, since an 11-hour run invites the question.** The ledger is the cache and it is the only one available. A take with a wav is never re-synthesized, a take with a transcript is never re-transcribed, so rerunning a finished benchmark costs seconds and adding voices costs only the new rows. Server-side prefix caching was investigated and rejected: a named voice reaches stage 0 as out-of-band `additional_information`, and its prefix occupies a run of *identical* placeholder token ids (`voxtral_tts.py:255` selects them with `input_ids == self._audio_token_id`), so two voices reading the same sentence produce byte-identical `prompt_token_ids`. Enabling `enable_prefix_caching` would hand one voice's KV cache to another and return the wrong speaker with no error, which is why upstream ships it off. It would also be worth almost nothing here: a couple of hundred prefix tokens against several seconds of autoregressive decoding per take.

**One measurement taken before the run, because it could have invalidated it.** whisper works in 30 s windows, FLEURS reaches 65 words, and the slowest keeper reads at 1 word per second, so takes past a minute are expected. A 48.5 s wav (12 A6 takes concatenated, 136 words) sent as a single request came back complete, last sentence included, at 4.9 pct WER and 1.4 pct CER. The backend chunks rather than truncating, so long sentences are not a scoring artifact. `stats.md` reports the longest take anyway.

**Result:** Ran to convergence on 2026-09-14, 9.6 hours of GPU time: 39 voices (20 shipped, 18 hybrids, 1 sparse mix) x 332 sentences = 12948 takes, 50.8 hours of generated audio, every one transcribed. Full report in `cache/cloning/FLEURS/RESULTS.md`, regenerated by `./voxtral/cloning/fleurs_report.sh`, with the written analysis in the tracked `voxtral/cloning/fleurs_analysis.md`.

**The benchmark overturns A6's headline.** A6 concluded 20 distinct voices; on 332 sentences the pool is **20 speakers under 39 names**. Every derived voice sits at 0.84 to 0.98 cosine similarity to the shipped voice it took its acoustic codes from (19 of 19 have that donor as nearest neighbour out of 38 candidates), while the 20 shipped voices sit at mean 0.22 and max 0.58 against each other, and a hybrid sits at 0.26 from its *semantic* donor. The pair similarities are empty between 0.58 and 0.84, so the clustering does not depend on where the threshold is put: at anything in that band the 39 collapse to exactly 20 clusters, one per shipped voice. A6's claim that "six identities that could not read French now can" was measuring the right thing and calling it the wrong thing: those six can now READ, but they were never new speakers. The hybrid recipe re-articulates an existing speaker, it does not invent one.

**What the hybrids are actually good for.** With degenerate takes removed they read the typical sentence better than the shipped voices (median 4.2 pct vs 5.3 pct WER) and at a different speaking rate, and the gains on foreign-accented bases are large (`h_frm_esm` 1.8 pct where `es_male` is 9.1 pct). 12 of 19 beat their donor's median. So they are delivery variants of a speaker already in the pool, worth having for prosodic variety, worth nothing for acoustic diversity.

**Degeneration, the failure mode A6 could not see.** 144 takes (1.1 pct) ran at least 3x longer than the voice's own speaking rate predicts, 65 of them pinned at the 327.68 s token ceiling: the model starts the sentence correctly then loops nonsense syllables until it runs out of tokens. It is almost entirely a hybrid problem (142 in 5976 hybrid takes, 1 in 6640 base takes) and it is what produces the 1614 pct WER maxima. Grouped by semantic donor, the 3 voices built on `de_female` never ran away in 996 takes while the 16 built on `fr_female`/`fr_male` ran away 2.6 to 2.8 pct of the time, so the semantic column controls stability. It is also driven by the text: a sentence containing a non-breaking or thin space degenerates 25x more often (5.1 pct vs 0.2 pct) and reads three times worse, and guillemets track it almost exactly. Those two cannot be separated observationally (French typography puts a thin space inside every guillemet pair), which is what the `probe` 2x2 is for, and that run has not been done.

**The retry rounds ran too, and they answer the degeneration question.** 145 takes were retried with a fresh noise seed each time, up to three attempts. 108 converged (90 on the second seed, 18 on the third), so degeneration is a property of the sampled noise rather than of the (voice, sentence) pair, and a retry loop is the right response to it. Quoting the best attempt instead of the first would halve the fragile hybrids' mean WER (`h_frf_cam` 34.0 to 19.4 pct, maximum 773 to 248 pct) while barely moving any median, which is exactly the signature of a fix that touches only the 1 pct that broke. All tables still quote the first attempt. **The 37 takes that never converged land on 15 sentences, and all 15 contain a non-breaking or thin space against 18 pct of the corpus**, while only 11 contain guillemets: the space is the suspect, the guillemets most likely along for the ride since French typography puts one inside every pair. Report: `cache/cloning/FLEURS/retries.md`.

**The probe then settled it causally, and the answer is a one-character fix.** 8 of those sentences read by 6 voices at a pinned seed, four times each with one thing changed: `raw` 47.7 pct median WER and 16 of 48 takes unusable; `nbsp` (spaces normalised, guillemets kept) **10.5 pct and 3 of 48**; `quotes` (guillemets removed, spaces kept) 57.6 pct and 15 of 48, i.e. no effect at all; `clean` (both) 18.2 pct and 4 of 48, no better than fixing the spaces alone. **The non-breaking and thin spaces are the trigger and the guillemets are innocent**, implicated only because French typography puts a thin space inside every pair. The median take also shortened from 18.2 s to 13.8 s, the same degeneration seen from the waveform. So any text sent to this model should have U+00A0, U+2009 and U+202F replaced with an ordinary space first, and that preprocessing pass is worth more than the choice of voice. Caveat: 48 takes per variant, so the direction is solid and the multiplier is not. Report: `cache/cloning/PROBE/probe.md`, spliced into `RESULTS.md`.

**Yield is what decides the dataset, and it reorders the voices.** Quantiles say how wrong a take is; a generator needs to know how many takes it keeps. `fr_female` and `fr_male` transcribe exactly on 57.8 and 53.9 pct of sentences with zero junk takes (past 50 pct WER) in 332; `ar_male` is the best of the rest at 49.7 pct perfect and 0.9 pct junk. The hybrids land far more clean takes than the voices they copied (`h_frm_nlf` 49.7 pct against `nl_female`'s 26.5, `h_frm_esm` 49.4 against `es_male`'s 20.8) and produce three to five times the junk. So **a hybrid is the better producer with a QC pass and the worse one without**: with the retry loop, its junk column is work to redo; without it, it is what ships.

**The text fix is now in the client.** `tts.py` replaces U+00A0 / U+2009 / U+202F and siblings with an ordinary space by default (`normalise_spaces`, in `build_speech_body`, so both single and batch modes get it), with `--raw-spaces` to opt out. `sweep.py` sets `raw_spaces=True`: an instrument must send its corpus verbatim, starting with the probe's own `raw` variant. Documented in the repo `CLAUDE.md` under the request-vs-startup contract, since it is the one place a client rewrites the caller's text.

**Production set.** The 20 shipped voices, `fr_female` and `fr_male` weighted heavily (0.0 pct median, 3.7 pct mean WER, in a class of their own), with the 9 hybrids that beat their donor's median while degenerating under 3 pct as optional delivery variants. `cache/cloning/FLEURS/distinct.md` lists them most-different-first, so taking the first N rows gives the N most spread-out speakers available.

## Track B: new voices from real clips, by inverting the decoder

**THE route, since 2026-09-09, see A4.** `ref_audio` cloning turned out to call the missing encoder, so there is no shortcut. B1 is next and needs no server: CPU tensor work against the shipped decoder and codebooks.

Only start after A3 says Track A is insufficient. Each stage is a gate for the next.


### [ ] A8. Build every hybrid and benchmark the grid in 8 languages

A7 answered the French question and, in answering it, made a wider one cheap. Identity lives entirely in the 36 acoustic codes and delivery in the semantic one, so a hybrid `h_<semantic>_<acoustic>` sounds like its acoustic donor and reads like its semantic one. A6 saw the consequence on 12 sentences (18 of 20 keepers had `fr_male`, `fr_female` or `de_female` as their semantic donor, all voices that read French at 0 pct themselves) but could only see it in French. The generalisation it implies is that a voice which reads language L cleanly lends its articulation to all 20 identities at once, and the only way to know is to build the whole grid and read every language with it.

So: the full ordered grid, 380 hybrids over the 20 shipped voices, plus 100 sparse mixes in three arity tiers (A6's exact 40 three-way, plus 30 four-way and 30 five-way). 480 candidates plus the 20 shipped, each reading 30 FLEURS sentences in each of fr, de, es, it, nl, pt, ar and hi. About 120,000 takes. A7's rate of 1350 takes/hour predicted 89 hours of GPU; the live run measures 786 takes/hour, so the honest figure is 153 hours uncapped and about 118 hours (4.9 days) with the runaway cap below.

**What has to be true for the numbers to mean anything**, and was not before this stage:

- A run had to be able to choose its pool. `POOL_PATH` was hardcoded to A6's manifest and read by every run, so minting a 480-voice pool in place would have handed the finished A6 and A7 runs 60 voices they never benchmarked. Neither would have errored: both would have reported themselves unconverged and started synthesizing again. `CLONING_POOL` now names the pool directory, default A6.
- The ASR had to be told what language it is hearing. `driver.sh` never passed `--language`, so every pass defaulted to French. Pointed at Italian audio under a French hint, whisper scores catastrophic WER, which looks exactly like a degenerate take and is not one: the grid would have reported eight languages of junk and blamed the voices.
- One run directory per language, not one shared one. A run owns its sentence list and FLEURS sentence ids would collide across languages inside a ledger keyed by (voice, sid). That is not repairable after the fact.

**Why whisper and not the fp32 ONNX parakeet.** The original ask was to score with `Olicorne/parakeet-tdt-0.6b-v3-optimized-onnx` at fp32, served by `parakeet_web/scripts/openai-like-server/`, which speaks the same OpenAI transcription route `sweep.py stt` already uses. parakeet-tdt-0.6b-v3 covers 25 European languages and neither Arabic nor Hindi, so it cannot put all eight languages on one scale. User decided whisper-large-v3-turbo, which also keeps the numbers comparable to A7's. Nothing is lost: `sweep.py stt` takes `--url` and `--model`, so pointing it at the ONNX server for the six European languages later needs no new code.

**Deliverable.** `cache/cloning/GRID/cross.md` and `voices.csv`: for each shipped speaker and each language, the name that reads it best, plus which semantic donor wins each language, whether a longer mix tail buys distance or blandness, and the voices that hold up everywhere. Per language, `cache/cloning/GRID_<lang>/` gets the usual error tables, failure modes, N x N similarity matrix and speaker roster. The eight matrices are expected to agree: identity is a property of the prefix and the text does not touch it, so near-identical matrices are the evidence that a voice is the same speaker in Hindi as in Dutch, which is what someone shipping a multilingual dataset cannot assume.

**Scripts** (all resumable, all launched by the user, `voxtral/cloning/`): `grid.sh` (sweep, `--list` shows where each language got to), `grid_report.sh` (reports, safe to run mid-sweep), `grid_report.py cross` (the cross-language tables), `derive_voices.py pool` (mint the pool).

**Running since 2026-09-22.** Pool minted (480 candidates, 337 MB, registered: 508 voices total). French is the first language; the sweep visits every voice at each sentence in turn, so after 7000 takes all 500 voices have about 12 of their 30 sentences and the early picture is already wide rather than deep.

**What the first 7000 takes changed**, all three found by reading the ledger rather than the logs:

- **The candidate pool runs away 3.4x more often than A7's survivors did.** 6.1 pct of takes exceed 2 MB against A7's 1.8 pct, and they carry 43 pct of the bytes. That is the expected shape (A7 benchmarked the voices that had already survived A6; the grid benchmarks the ones it discarded) but it moves every estimate: the mean take is 1163 KB, not the 743 KB A7 measured, so the grid is 133 GB of wav uncapped rather than 85 GB.
- **A runaway was being generated to its full 327.7 s.** It is discarded whatever its length, so that was pure waste: 22.9 pct of all GPU time and disk, about 35 hours across the eight languages. The sweep now asks for `max_new_tokens=1125` (90 s), which is clear of the longest honest take (41 words, 21.8 s median across 500 voices) and clear of the 3x runaway threshold that condemns it anyway.
- **The apparent slowdown was not one.** The progress bar drifts from 2.2 s/take to 5.0 s/take within a run, which reads like a leak. Dividing request time by generated audio shows it flat at 0.50 to 0.58 compute-seconds per audio-second across every fifth of the run: the bar was tracking how long the audio happened to be, not how fast the server was. Worth remembering before anyone restarts the stack to fix a phantom.

**The retry-and-abandon decision, 2026-09-22.** A runaway leaves a hole where a WER should be, so the run now retries it up to 5 times (was 3) and keeps every attempt, which is what makes the junk rate and the WER two separate numbers rather than one confounded one. A7's own retry history is the evidence that this is worth the GPU: of the takes that started as a runaway, 63 pct were rescued by the first retry and 12 pct more by the second, so about three in four end with a real score.

The budget is only affordable next to a gate, because five attempts are spent hardest on the voices that fail most. So the tts pass abandons a voice whose first-attempt junk rate reaches 25 pct, judged at 12 of 30 sentences. On the live French ledger that condemns 22 of 500: 16 are 4-way or 5-way sparse mixes, and none of the 20 shipped voices, which is the safety property that matters. Ten of the 22 sit within one take of the bar, so this is noise-sensitive by construction and both numbers are knobs (`JUNK_THRESHOLD`, `JUNK_AFTER`).

Two traps found while building it, both silent. The runaway test measures against the voice's own **median** speaking rate, and a runaway lowers that median, so a voice past 50 pct junk makes itself look healthy; the rate is now a trimmed median. And capping takes at 90 s broke the runaway test for slow voices, whose 3x threshold can exceed the cap: a cut-off take would have measured as fine. Junk is therefore runaway **or** pinned at the token ceiling, in one definition.

**Disk, and why `cache/cloning/GRID_<lang>` is a symlink.** Measured on the finished A7 run: 13,148 takes occupy 10.0 GB, so a take averages 743 KB (24 kHz 16-bit mono = 48 KB/s). The median is only 529 KB; the mean sits above it because 1.8 pct of takes run away and carry 24 pct of the bytes, one runaway being up to 15.4 MB at the 4096-frame ceiling. 120,000 takes looked like about 85 GB on that basis. The live run says otherwise, and its own numbers are the ones to trust: the candidates run away 3.4x more often than A7's survivors, the mean take is 1163 KB, and the grid is **133 GB uncapped, about 103 GB with the 90 s runaway cap**. Retries cost nothing extra: a re-synthesis overwrites `wav/<voice>/<sid>.wav` in place. Everything non-audio is rounding error (pool 337 MB, ledgers ~50 MB, per-sentence CSVs ~40 MB).

That does not belong on the pool the repo lives on (79 pct full before the run, ~88 pct after), so each of the eight `cache/cloning/GRID_<lang>` directories is a **symlink onto an external drive**, which needs no code change at all: `STAGE_DIR` is `REPO_ROOT/cache/cloning/<RUN>` and every script works relative to it, symlink or not. Recreate them on a fresh machine before starting the sweep, with `BULK` pointing anywhere with ~150 GB free:

```bash
for lang in fr_fr de_de es_419 it_it nl_nl pt_br ar_eg hi_in; do
    mkdir -p "${BULK}/GRID_${lang}"
    ln -sfn "${BULK}/GRID_${lang}" "cache/cloning/GRID_${lang}"
done
```

The one caveat is that a symlink inside `cache/` dangles when the container sees that bind mount as `/cache`. It is harmless here because the wavs are written host-side by `sweep.py`; the only path the container reads under `/cache` is `VOXTRAL_CODE_DUMP_DIR`, which stays a real directory.

**Result (French only; the other seven languages are still unscored).** The grid ran
fr_fr to completion: 15,000 distinct (voice, sentence) pairs over 480 candidates plus the
20 shipped voices, 31,331 ledger rows including the retry budget. End-to-end throughput
measured on the final resume was **636 takes/h** (7,796 takes in 12.25 h), ASR included.

The screening metrics did their job, and then a listening pass moved the answer twice, so
both are recorded here.

**Cosine 0.70 is the edge of the code manifold, not a speaker boundary.** Binning all 480
candidates by ECAPA cosine to their nearest shipped voice:

| cos to nearest shipped | n | median WER | junk rate |
|---|---|---|---|
| 0.00 to 0.50 | 33 | 100 % | 33 % |
| 0.50 to 0.70 | 10 | 100 % | 40 % |
| 0.70 to 0.80 | 14 | 8 % | 0 % |
| 0.80 to 0.90 | 60 | 8 % | 10 % |
| 0.90 to 1.01 | 363 | 8 % | 1 % |

A two-way hybrid escapes below 0.70 once in 380; a mix3 11/40, a mix4 12/30, a mix5 19/30
at median cosine 0.51. This is B1's "a blend of two code sums is not itself a code sum"
showing up at scale, and it settles the sparse-mix question: **the N-way mixes buy no new
speaker.** The ones that stay on the manifold are near a shipped voice anyway, and the ones
that leave it are unusable. Two mix5 voices that passed the WER gate were auditioned and
judged "unreliable and sometimes incomprehensible", which also shows the gate does not
predict how a mix is received, only how a hybrid is.

So every usable voice is a **two-way hybrid standing in for one of the 20 shipped
identities**, and the perceived speaker is always the **second** parent (the acoustic
donor): verified on all 380 hybrids, whose ECAPA-nearest shipped voice is the second parent
every time, median cosine 0.96. The first parent (semantic donor) moves pronunciation and
stability but not accent. That asymmetry is what makes the French yield possible at all:
an identity that cannot read French can be given a French semantic donor and keep its own
voice.

**The ranking metric had to be chosen per purpose.** `keepers` ranks by mean excess WER
against each sentence's own difficulty, which is right for comparing across languages, but
a listening session happens in one language where raw median WER is what matters. The two
disagree badly: the keeper was its identity's lowest-raw-French-WER member for only **4 of
20** identities, and three identities kept their shipped voice and so were auditioned with
no hybrid heard at all. Hence `voice_distance.py alternates`, which rosters the unheard
variants by raw WER for a second pass costing no GPU (the takes already exist). That second
pass rescued three rejected identities and upgraded four kept ones.

**The French production set: 12 voices, 7F/5M.** WER is the median over 30 FLEURS
sentences.

| identity heard | voice | WER | came from |
|---|---|---|---|
| ar_male | `h_itf_arm` | 0 % | round 2 upgrade |
| de_female | `h_itf_def` | 3 % | round 1 |
| es_female | `h_ptf_esf` | 4 % | round 1 |
| es_male | `h_frf_esm` | 0 % | round 2 rescue |
| fr_female | `fr_female` | 0 % | shipped, good in French by ear |
| fr_male | `fr_male` | 0 % | shipped, good in French by ear |
| hi_female | `h_frf_hif` | 3 % | round 1 |
| it_female | `h_frm_itf` | 2 % | round 2 rescue, off a sparse mix |
| it_male | `h_frf_itm` | 4 % | round 2 rescue |
| nl_female | `h_frm_nlf` | 0 % | round 2 upgrade |
| nl_male | `h_ptm_nlm` | 3 % | round 1 |
| pt_female | `h_frm_ptf` | 5 % | round 1 |

The two French identities use the **shipped** voices rather than a hybrid: both read French
well by ear, so there is nothing for a semantic donor to fix. `keepers` had picked sparse
mixes for them (`x_frf_nlf_nem`, `x_frm_itf_itm_cam`) because excess WER saw no difference
between a 0 pct mix and a 0 pct shipped voice; the mixes are dropped on the manifold
argument above. `h_frm_frf` and `h_frf_frm` are equally clean at 0 pct (the latter
confirmed by ear) if more French variety is ever wanted from the same two identities.

Marginal, usable if a dataset needs more range: `h_frf_him` (hi_male), `h_frf_ptm`
(pt_male, "too accented but almost ok"), `h_frm_chf` (cheerful_female, 0 % WER and clean
but reads as strongly Canadian), `h_frm_def` (de_female, strong accent but usable).

Eight identities yield nothing in French. `casual_male`, `casual_female`, `neutral_male`,
`neutral_female` fail on **accent**, which no hybrid can fix because accent is locked to
the acoustic donor, and for two of them the alternates scored worse than the keeper as
well. `de_male` and `pt_male` fail on quality at every variant tried. The remaining
rejections were the sparse mixes.

The practical lesson for the other seven languages: WER screening plus `keepers` plus
`alternates` narrows 500 voices to about 40 clips worth hearing, and the ear then decides,
mostly on accent, which no metric here predicts.

### [x] A9. Re-audition the French set on medical text

A8 cleared 12 French voices on FLEURS sentences, which is the wrong text to clear them on.
UltiMed v2 speaks drug brand names, dosage strings, acronyms and suture gauges, and a
voice that reads encyclopedia prose cleanly can still derail on "Epidyolex solution
buvable a 100 milligrammes par millilitre". A8's own rejections were decided mostly on
accent, which no metric predicted; the same is true of pronunciation under load, so the
only way to know was to hear all 16 candidates on the real thing.

`voxtral/cloning/corpus_medical_fr.txt` is the test: the ten highest-whisper-CER rows of
the finished v1 run (CER 0.08 to 0.12), spread over its four categories, plus two
sentences written for this file at 63 and 64 words. Those two are about 30 s at the grid's
measured 2.15 words/s and test a different failure: Voxtral degenerates by looping
syllables, and a voice can read three short sentences perfectly and lose the plot halfway
through a long one, which matters because v2's rows average 18.6 s. Their length is pinned
by the junk test, not chosen for roundness: at 64 words the runaway threshold
(3.0 x words / rate) is 89.3 s, just inside the sweep's 90 s token cap, so both the
runaway and the ceiling test still bite. At 73 words it is 102 s, past the cap, and a
degenerate take would be truncated at 90 s and measure as healthy.

Run by `voxtral/cloning/medical_audition.sh` on 2026-10-08: 16 voices x 12 sentences = 192
takes, about 45 minutes of audio, roughly 10 minutes of wall clock, no ASR pass. Three
tools needed a mode for this, each because they were built for the FLEURS screen and
silently did the wrong thing on a curated corpus. `sweep.py sentences` rejects any line
containing a digit (the ASR writes "75" where the text says "soixante-quinze"), which kept
2 of these 10 and those 2 were the only ones with no dose or brand name: hence
`--curated`. `audition.py` picks the clearest sentences in a 12-26 word window, which
would have dropped the 4 longest of 10 and both long ones: hence `--sentences 0`. And
scoring was unnecessary, since the ear is the judge here: hence `driver.sh SCORE=0`, which
keeps the duration-based junk net (the tts pass records each take's `seconds` itself,
expressly so the gate needs no ASR) and gives up only WER.

**Result: 10 voices, and the second round was worth running.** The medical corpus disagrees
with the FLEURS verdict about **6 of the 16** candidates: it drops 4 of A8's 12 keepers and
promotes 2 of its 4 marginals.

| voice | identity (acoustic donor) | A8, on FLEURS | A9, on medical text |
|---|---|---|---|
| `fr_female` | fr_female | keeper | go |
| `fr_male` | fr_male | keeper | go |
| `h_itf_arm` | ar_male | keeper | go |
| `h_frf_esm` | es_male | keeper | go |
| `h_frm_nlf` | nl_female | keeper | go |
| `h_itf_def` | de_female | keeper | go |
| `h_frf_itm` | it_male | keeper | go |
| `h_frm_ptf` | pt_female | keeper | go |
| `h_frf_ptm` | pt_male | marginal, "too accented but almost ok" | **go** |
| `h_frm_chf` | cheerful_female | marginal, "strongly Canadian" | **go** |
| `h_frm_itf` | it_female | keeper | **bof, out** |
| `h_frf_hif` | hi_female | keeper | **bad, out** |
| `h_ptm_nlm` | nl_male | keeper | **bad, out** |
| `h_ptf_esf` | es_female | keeper | **bad, out** |
| `h_frf_him` | hi_male | marginal | bof, out |
| `h_frm_def` | de_female | marginal, "strong accent but usable" | bof, out |

The ten survivors are ten **distinct** identities, five female and five male, which was not
designed for and is worth keeping: the dataset gets ten speakers rather than ten variants
of three. Every hybrid among them draws its semantic donor from `fr_female`, `fr_male` or
`it_female`, consistent with A6 and A8 finding that the semantic donor must itself read
the target language cleanly.

Two findings beyond the roster. First, the two `de_female` variants **split**: `h_itf_def`
passes and `h_frm_def` does not, same identity, different semantic donor. On FLEURS A8 had
already ranked them in that order, so hard text widened an existing gap rather than
inverting it, which is direct evidence that the semantic donor governs stability under
load and not just articulation. Second, the 4 drops cross language and gender with no
pattern (it_female, hi_female, nl_male, es_female, while it_male, nl_female and es_male
all pass), so there is no shortcut: a voice that must speak medical French has to be heard
speaking medical French.

**Deliverable:** `voxtral/cloning/voices_fr_production.txt`, the ten names, which is what
`--only-file` and the v2 generator read. Listening tree kept at
`exports/audition_medical/`. Harness: Claude Code.

### [x] A10. Does cfg_alpha change how many voices are valid?

Every verdict in A5, A8 and A9 was taken at a single cfg_alpha, **1.3** (compose carried
that from 2026-07-06, commit `79960e4`; the packaged default is 1.2), because the whole grid
was generated that way. So "valid" has only ever been measured as a
property of the pair (voice, cfg_alpha) and then reported as a property of the voice. That
is worth questioning rather than assuming, because cfg_alpha is the classifier-free-guidance
scale of stage 0's flow-matching acoustic transformer, i.e. how hard the decoder is pushed
to follow the text, which is precisely the axis A9's rejections were about: the six voices
dropped there failed on articulation under dense dosage text, not on timbre. If a reject
holds together at 2.5 the roster is short by that voice; if a keeper only holds at 1.2 the
roster is fragile in a way nothing has measured.

The question is cheap to ask because the knob is per request on the fork
(`_extract_cfg_alpha`, see CLAUDE.md), so a sweep needs no restart and no `up -d` between
values. Two consequences if it does move verdicts: v2 can carry a **per-voice** cfg_alpha at
zero cost (each row's request sets its own), and the A8/A9 rankings have to be read as
"at 1.2" rather than as absolute.

First evidence: `voxtral/cloning/cfg_sweep.sh`, run 2026-10-13. One medical sentence, all 16
A9 candidates, 10 values from 0.1 to 5.0, `--noise-seed` pinned so cfg_alpha is the only
thing that varies between takes (otherwise each take also draws a fresh ODE noise vector and
the comparison is confounded). 160 takes in one flat directory, named
`<voice>__cfg<D.DD>.wav` so a plain name sort groups them by voice with cfg ascending.
Expect 1.0 to sound broken: disabling CFG makes the decoder emit phonetically plausible but
wrong audio, which is why `entrypoint.sh` refuses that value at startup. It is in the grid
as the known-bad anchor, so the ear has a floor to compare against.

**First result, duration only (2026-10-13).** 160 takes, none failed, 108.5 minutes of
audio for a sentence that reads in 11.2 s, which is itself the headline: the wings of the
range do not just sound worse, they stop terminating. Counting takes over 1.5x the expected
length (16.7 s at the grid's 2.15 words/s), out of 16 voices per value:

| cfg_alpha | median | max | over-long |
|---|---|---|---|
| 0.10 | 30.4 s | 30.4 s | 16/16 |
| 0.50 | 30.4 s | 36.3 s | 16/16 |
| 1.00 | 13.5 s | 32.6 s | 4/16 |
| **1.20** | 12.8 s | 16.6 s | **0/16** |
| 1.50 | 12.9 s | 18.9 s | 2/16 |
| 2.00 | 13.4 s | 22.0 s | 3/16 |
| 2.50 | 14.0 s | 22.3 s | 3/16 |
| 3.00 | 13.2 s | 327.7 s | 2/16 |
| 4.00 | 13.0 s | 327.7 s | 6/16 |
| 5.00 | 30.1 s | 327.7 s | 12/16 |

Three things worth keeping. First, 1.2 is the only value where all 16 voices produce a
correctly-terminating take, including all six that A9 rejected, so by this measure there is
no free lunch at a neighbouring value. Note 1.3, the value actually in use, falls between
two grid points (1.20 and 1.50) and was not sampled.
Second, the failure modes at the two ends are different: below 1.0 every take is about 30 s,
a stable 2.7x overrun that sounds like the decoder padding without guidance, while at 3.0
and above the maxima are exactly **327.7 s**, i.e. 4096 frames at 12.5 Hz, which is the
`VOXTRAL_MAX_TOKENS` ceiling compose sets. Those takes did not run long, they never stopped,
and only the cap ended them. Third, over-long counts rise monotonically from 1.5 upward
(2, 3, 3, then 6 and 12), so pushing guidance past the default to buy articulation trades
against termination, which is the opposite of the intuition that more guidance means tighter
text adherence.

Duration cannot answer the question the stage asks, though: it cannot tell a
well-articulated take from a badly-articulated one of the right length, and A9's rejects were
rejected on articulation. Values 1.2 through 2.5 all terminate for most voices, so the band
had to be heard.

**Result of the listening pass (2026-10-13): the roster is unchanged at ten, and the server
default moves from 1.3 to 2.0.** The user's verdict, in full:

- **2.0 is where to start**, and **1.5 is as low as it is worth going** when a take has to be
  retried. So the default now sits at the *top* of the usable band rather than in the middle:
  there is somewhere to go down to, and little to gain going up.
- Usable band **1.2 to 2.0 for the shipped voices, 1.5 to 2.0 for the hybrids**. The hybrids
  needing more guidance than their donors is consistent with A6 and A9: a hybrid's
  articulation is borrowed, and guidance is what holds it together.
- **Below the band degrades much faster than above it.** The duration table shows the
  mechanism on the low side (at 0.5 and under, 16 of 16 voices ramble to ~2.7x the natural
  length), and by ear the degradation sets in well before that.
- **From 3.0 up it distorts, more the higher you go, and the risk of a run that never
  finishes rises with it.** That matches the maxima of exactly 327.68 s, i.e. takes stopped
  only by `VOXTRAL_MAX_TOKENS`, which matters for a 600k-clip dataset run where a
  non-terminating take costs 26 s of GPU instead of 4.
- **Neither rejected voice is recoverable.** `h_ptm_nlm` and `h_ptf_esf` do get better as
  cfg_alpha rises, which is evidence the mechanism is real, but their accent is still far too
  strong where they are usable, "not worth it". So the answer to the stage's question is
  **no: cfg_alpha moves quality within a voice, it does not move the roster.** A9's ten stand.

The practical consequence for v2 is a retry ladder rather than a single value: generate at
2.0, and retry a junk take at 1.5 before giving up on it, which costs nothing because the
knob is per request. A per-voice cfg_alpha remains available if one of the ten turns out to
need it, but nothing so far says any of them does.

**Deliverables:** `voxtral/cloning/cfg_sweep.sh` (the sweep, re-runnable and resumable), the
160 takes in the drop box at `cfg_sweep/`, and `VOXTRAL_CFG_ALPHA=2.0` in compose with the
measured band documented there, in `voxtral/entrypoint.sh`, in CLAUDE.md and in `tts.py
--cfg-alpha --help`. Harness: Claude Code.

### [x] B1. Recover the true codes of the shipped voices (CPU, no decoder)

Each `[N, 3072]` embedding is a sum of 37 rows from the known `[9088, 3072]` table, one row from each codebook's known offset range (offsets are `cumsum` of codebook sizes: 8194 for semantic, then 36 x 23 for acoustic, per `MultiVocabEmbeddings`). Recover the indices by coordinate descent: initialize by picking each codebook's nearest row to the residual, then repeatedly hold 36 fixed and re-solve the 37th exactly by nearest-row lookup on the residual.

Write `voxtral/cloning/recover_codes.py`, dump `cache/cloning/codes/<voice>.npy` of shape `[N, 37]`.

Acceptance: for all 20 voices, the reconstruction residual `||sum(rows) - embedding||` is at or near bf16 rounding noise, semantic codes land in `[0, 8193]`, acoustic codes in `[0, 22]`, and the recovered codes re-embed to the original tensor within tolerance.

Bonus output: the marginal statistics of real code streams (semantic histogram, transition structure, acoustic level distribution). Save them, they become the prior for B3 and B4.

Estimated: 2 to 3 h. Pure numpy or torch on CPU, seconds of compute.

**Result:** 2026-09-09, Claude Code. `voxtral/cloning/recover_codes.py` (`run` + `verify`). **Passed**, with one documented anomaly.

**Layout confirmed against the source, not guessed.** `MultiVocabEmbeddings` + `MultimodalAudioModelArgs.get_codebook_sizes` give sizes `[8194] + [23] * 36` (each codebook gets +2 special ids, `AudioSpecialTokens` has exactly two members), summing to 9022 real rows, and `nn.Embedding` allocates up to the next multiple of 128, which is the table's 9088. The plan's guess was right and the padding explains the rest. Sizes are re-derived from params.json at runtime rather than hardcoded.

**Results:** 18 of the 20 shipped voices recover **bit for bit**: re-embedding the codes and rounding to bfloat16 reproduces the stored tensor exactly, every element of every frame. Derived voices behave exactly as their construction predicts: the four truncations and the splice are bit-exact too (they are slices of real frames), while all four blends fail hard (0 to 1 percent of frames). **A blend of two code sums is not itself a code sum**, which is the A2 seam-vs-smear story confirmed arithmetically: the user heard `esf_50` switch voice mid-utterance, and here it is the only prefix that no set of codes can explain at all (0.26 percent).

That gives Track B a free on-manifold detector: any candidate prefix can be checked for "is this a thing the codebooks can actually represent" before spending a second of GPU on it.

**Two anomalies, both recorded rather than smoothed over:**

1. `cheerful_female` and `neutral_male` reach a residual of 0.0126 mean (relative ~9e-3, within bf16 rounding, so they pass the acceptance criterion as written) but **0 percent of frames are bit-exact**, against 0.0075 and 100 percent for the other 18. The gap is systematic, not a few stuck frames: every frame is slightly wrong by a similar amount, and the residual is not a constant offset (its per-frame mean vector is small next to its spread). 120 restarts and 25 sweeps did not move it. Something about those two prefixes differs; unresolved.
2. **Excluding the special-token rows makes recovery worse, not better.** Real audio codes are shifted past `[EMPTY_AUDIO]` / `[END_AUDIO]`, so forbidding ids 0 and 1 looks principled. Measured: it makes the worst frame 150x worse. Real voices genuinely contain frames built from those rows. The flag survives as `--no-special` purely to reproduce that measurement.

**Method note for B3/B4.** Plain block coordinate descent leaves ~5 percent of frames in a local minimum (95 percent bit-exact). Frames are independent, so the fix is to keep the solved ones and restart only the stragglers from random codes: 24 restarts take 18 of 20 voices to 100 percent. Expect the same shape of problem when inverting the decoder, and budget for restarts there too.

Outputs: `cache/cloning/codes/<voice>.npy` (`[N, 37]` int16) plus `stats.json` with the semantic-code usage and acoustic level histogram, the prior B3/B4 asked for.

### [x] B2. Load the decoder standalone and hear the reference clips

Instantiate `VoxtralTTSAudioTokenizer` in plain torch, load only `audio_tokenizer.decoder_blocks.*` and `output_proj` from `consolidated.safetensors`, feed it the B1 codes, write wavs. The class only reads `vllm_config.model_config.hf_config`, so a small namespace shim is enough. Watch for weight-norm parameterisation, the causal conv padding, and bf16 autocast.

Write `voxtral/cloning/decoder.py` (loader plus `decode(codes) -> waveform`) and `voxtral/cloning/decode_voices.py`.

Acceptance: `cache/cloning/B2/fr_female.wav` is intelligible speech that plainly matches the voice the server produces under `--voice fr_female`. This is the single most informative artifact in the whole plan: it is Mistral's actual reference recording, reconstructed.

Estimated: 3 to 5 h. This is the most engineering-heavy stage. If it stalls on plumbing, that is normal, log where and stop.

**Result: passed, and more cleanly than hoped.** All 20 shipped voices decode to fluent, intelligible speech in the language their name claims. `cache/cloning/B2/fr_female.wav` is 7.68 s of Madame Bovary read by a French woman ("Ce discours s'adressait plus particulierement a Emma, qui ne s'en etonna pas..."), transcribed back by the ASR service at :8002 to prove it rather than by ear. Same F0 as the server's own synthesis under `--voice fr_female` (181.8 Hz vs 187.5 Hz). So a voice prefix is literally a reference recording, and the whole encode side is now the only missing piece.

Notes worth carrying forward:

- The class instantiates outside vLLM through a meta-path finder that fabricates stub modules for the `vllm`, `mistral_common`, `transformers` and `aenum` roots plus every `vllm_omni.*` outside the voxtral_tts package. Two traps: import torch **before** installing the stubs (torch.library calls `inspect.getsourcefile` on whatever it finds), and do **not** stub `flash_attn` or `apex`, which the model imports under `try/except ImportError` and replaces with real fallbacks when absent. Stubbing them makes the import succeed and the stub then reaches `forward`.
- `load_state_dict(strict=False)` legitimately misses 115 tensors: the encoder half (`input_proj.`, `encoder_blocks.`) and `audio_token_embedding.`, which only `encode_tokens` reads. None is on the decode path.
- The B1 on-manifold test reproduces perfectly at the audio level. Every real voice has exactly one special-token frame, its last (the end-of-audio marker). The pure cut/concat derived voices have zero or one and decode to clean excerpts of the same recording (`d_frf_head60` is the first 4.8 s of the fr_female sentence, `d_frf_tail60` the tail). The 50/50 blends have 96 or 97 of 97 frames off-manifold and decode to 0.08 s of nothing. `d_frf_frm_25` loses 14 interior frames and decodes to French with words missing, which is exactly the "seam" A2 heard.
- The two voices B1 could not invert bit-exactly, `cheerful_female` and `neutral_male`, still decode to perfectly intelligible English. Their residual is below perceptual relevance, so it stops being a blocker for B3/B4. Still unexplained, still not worth chasing.
- Unrelated find: the ASR service now rejects a request without a `model` field, and `asr.py` has no `--model` flag, so `./asr.py file.wav` fails with 422. The transcriptions above went through curl with `model=deepdml/faster-whisper-large-v3-turbo-ct2`. Worth a separate fix.

### [!] B3. The paired test: does analysis by synthesis land on real codes

The decisive experiment for the "off-distribution prefix" risk. B1 and B2 together give a paired example: a waveform **and** its ground-truth codes.

Take the B2 waveform for one voice, forget its codes, and re-derive them by optimizing through the frozen decoder: continuous latents `[N, 292]` as the only parameters, straight-through rounding for the 36 FSQ dims, softmax-over-negative-distances with annealed temperature for the semantic dim, loss = multi-resolution STFT plus mel against the target. Because the decoder is causal with a small sliding window, prefer a frame-by-frame sequential search (CELP style) over a joint optimization if the joint version gets stuck.

Write `voxtral/cloning/invert.py`.

Acceptance, in order of importance:

1. Reconstruction is perceptually close to the target.
2. Recovered acoustic codes are mostly within one or two levels of the truth.
3. Recovered semantic codes match the truth on a **large fraction of frames** (report the number, do not eyeball it).

If 1 and 2 pass but 3 fails badly, the off-distribution risk is real: continue only with the mitigation of adding a prior term from B1's statistics, and re-test once.

Estimated: 4 to 6 h across possibly two sessions. Split into "get it converging" and "measure against truth" if needed.

**Result: the codes are identifiable, the optimizer cannot find them, and the reason is now pinned down exactly.** Written as `voxtral/cloning/invert.py` with four subcommands: `run` (gradient analysis by synthesis), `solve` (causal exhaustive search), `brute` (score all 8192 semantic codes for one frame) and `sensitivity` (how much does the audio depend on each code group). All numbers below are fr_female, the first 32 frames, on CPU.

Against the acceptance criteria, in the order the plan set:

1. Reconstruction perceptually close to target: **no**. Best loss 2.2 against 0.0 at the truth, which is worse than randomising a whole frame's 36 acoustic codes (1.65).
2. Acoustic codes within one or two levels: **partially**. 70.9 percent within 1 and 81.4 percent within 2, against 13.8 percent and roughly 27 percent by chance. Real signal, not "mostly".
3. Semantic codes on a large fraction of frames: **no**. 0 to 3 percent, i.e. chance (0.012 percent).

So this is not the branch the plan anticipated (1 and 2 passing, 3 failing). What the diagnostics found instead:

- **The waveform determines the codes exactly.** `brute` scores all 8192 semantic codes for one frame with everything else at the truth: the true code is the unique global minimum at loss 5.3e-5, the runner-up is at 0.021 and the median at 0.078. A factor of 400. True at frame 7 with seven frames of history, and equally true at frame 0 with none. Identifiability is not the problem.
- **The objective is a needle, not a slope.** 8192 sharp isolated minima in a 256-dimensional space is not something a continuous relaxation can descend into, which is why every gradient variant lands at chance on the semantic half.
- **The two halves of a frame are mutually blocking, and this is the actual wall.** Move only the probed frame's 36 acoustic dims from the truth to the mid level a search would start from, and the true semantic code falls from rank 1 to **rank 241 of 8192**, with the best impostor at half its loss (3.11 against 6.30). You need the acoustics to identify the semantic code and the semantic code to fit the acoustics. The causal frame-by-frame solver confirms it end to end: alternating the two, it got 0 of the first 4 frames right.
- **The semantic code is 14x less audible than the acoustic ones.** `sensitivity`: a random semantic substitution in one frame moves the loss by 0.118, randomising that frame's 36 acoustic codes moves it by 1.65. And this despite the semantic half being 256 of the 292 dims and carrying 47x the magnitude (per-frame norm 145 against 3.1). The decoder projects most of it away.
- **Two implementation findings worth keeping.** The plan's annealed softmax over negative distances is strictly worse than a VQ-VAE straight-through estimator: at a soft temperature the backward mixture describes nothing the forward pass did, and measured, it took a run holding 65 percent of the semantic codes down to 0 percent. The acoustic half wants a small rate (its grid step is 0.1 in [-1, 1]); the semantic half, despite its codebook rows sitting ~107 apart, wants a small one too. A first reading of that geometry said the opposite and the GPU follow-up below disproves it: a large semantic rate walks a good starting point straight out of its basin. The straight-through phase is off by default now: snapping the converged continuous solution is strictly better, and a control started at the truth plus 5 percent per-dimension noise recovers 100 percent of the semantic codes and 99.9 percent of the acoustic within 1, which is what proves the machinery and the gradient path are correct.

**Where that leaves Track B.** A prior term from B1's marginal statistics, the mitigation the plan named, does not address a deadlock between two halves of the same frame. Two things would, in rough order of promise:

1. **Fit the acoustics per candidate before ranking.** The rank-241 result says the true code loses only because its acoustics were not fitted; the rank-1 result says it wins by 400x once they are. So shortlist semantic candidates, fit each one's 36 acoustic dims properly, then re-rank. That is roughly 8192 small optimizations per frame, which is hours per frame on CPU and ordinary on the GPU this machine has. No learned prior needed.
2. **Do not recover the semantic codes at all: supply them.** They are the content stream and are largely speaker independent, which is why the acoustic half is the one that carries timbre. With the semantic sequence fixed, the per-frame problem is 36 dims on a 21-level grid, and the control above already recovers that at 94 percent within 1 by gradient alone. Where a plausible semantic sequence for the reference text comes from is the open question, and stage 0 of the server generates exactly such sequences.

Stopping here rather than burning more CPU: the measurement the stage existed to make is made, and both continuations want the GPU.

**GPU follow-up, same day.** Ran continuation 1 on the RTX 3090 Ti. `decoder.py` gained a `device` argument and now drops `encoder_blocks`, `input_proj` and `audio_token_embedding` after loading: they hold no checkpoint weights and 709 MB of the 1.3 GB parameter budget, which matters because the ASR replicas hold 19+ GB of the card and leave about 2.4 GB free. That cap on batch size is the reason everything below ran at chunk 16-64 rather than 512.

- **One default was wrong and it mattered.** Setting the semantic learning rate from the codebook geometry (rows ~107 apart, so a large rate) is exactly backwards: it walks a good initialisation out of its basin. At 1.0 a run seeded 5 percent from the truth recovers 12.5 percent of semantic codes; at 0.05 the same run recovers 100 percent.
- **The basin is far wider than the CPU session suggested, once that is fixed.** Seeded at the truth plus per-dimension Gaussian noise, semantic recovery is 100 percent at 0.3 sigma, 75 percent at 0.6, 50 percent at 1.0, 12.5 percent at 2.0 and 0 at 4.0. Acoustic recovery is 100 percent within one level out to 0.3 sigma.
- **But every cold start still fails, and now for a reason with a shape.** A random codebook row start gives 0 percent even though a row sits ~107 from the truth while 1.0 sigma of noise sits ~146 away, i.e. *further*, and recovers half the codes. A valid code is the bottom of its own basin, so descent has no reason to leave it; isotropic noise is not. Starting from the codebook's centre instead, which is no code at all and ~76 from any row, also gives 0 percent, at every noise level tried.
- **Continuation 1 fails on the fit, not on the ranking.** Judging 8192 candidates needs each one's acoustics fitted, and nothing fits them: against a floor of 0.0048 (true code, true acoustics), Adam reaches 1.92 at 400 steps and 1.88 at 3000, and exact coordinate descent over the 21 levels of each of the 36 dims reaches only 5.0, worse, because the dims turn out to be strongly coupled. At that distance from the floor the comparison between candidates is noise, and indeed an impostor beats the truth 1.51 to 1.62.
- **Parallel restarts do not rescue it either.** 256 independent continuous descents on one frame, 600 steps each, best loss 1.35 against the same 0.0048 floor, and the wrong code.

**What this actually establishes.** Decoder inversion works whenever it starts within about one sigma of the answer and never otherwise. Generic optimization cannot supply that starting point. What can is an approximate audio -> codes map, which is precisely the encoder the open checkpoint does not ship, so Track B as originally framed (invert the decoder *instead of* having an encoder) does not stand.

**The way through, and it is a good one: train the missing encoder.** The decoder generates unlimited labelled data for free. Decode code sequences to audio, keep the pair, and fit a small audio -> codes network on it; nothing has to be scraped or licensed and the labels are exact by construction. Off-distribution risk is controllable too, because the training codes can come from the server's own stage 0, which emits exactly the distribution the LLM later has to be prefixed with. Such a network does not even need to be good: getting within one sigma is enough, and the inversion machinery already built here finishes the job exactly. That is the next stage, it needs the GPU free rather than at 2.4 GB, and it replaces continuation 1.

### [!] B6. Train the missing encoder on decoder-generated pairs

`voxtral/cloning/train_encoder.py`. B3 left one job: an approximate audio -> codes map to seed the inversion with. The decoder is a deterministic function we hold in full, so pairs are free (choose codes, decode them, keep the pair) and the labels are *chosen rather than discovered*, which makes this ordinary supervised learning rather than the needle hunt B3 failed at. A per-frame conv encoder: six strided layers collapsing each frame's 1920 samples (1920 = 4x4x4x5x3x2), four dilation-free context layers so a frame can be read with its neighbours (the decoder had a 16-frame attention span when it produced the audio), then an 8192-way softmax for the semantic code and 36 21-way softmaxes for the acoustic levels. One voice held out.

Estimated: 3 to 4 h. Actual: 4 h, four dead ends, one hard limit.

**Result: the encoder trains, and the data to train it on does not exist yet.** Four things were measured, in this order, each one killing the previous plan.

- **Regress the decoder's continuous 292-dim input: 0.54 sigma from the truth on the held-out voice, and 0 pct of codes recovered.** Comfortably inside the band where B3 says descent recovers 75 to 100 pct, and useless anyway, because a squared-error fit predicts the mean of everything plausible and the mean of several codes is not a code. It lands between rows, which is exactly where B3 found descent helpless (a start at the codebook's centre also recovers zero from every distance tried). Hence classification heads: their answer is always a real row.
- **Uniform random codes teach nothing at all.** The obvious way to exploit a free decoder is to sample its whole domain. Logging accuracy on the *training* batch settled what the flat curve meant: **0.2 pct semantic top-1 on the batch just trained on**. Not a transfer failure, no learning. It is not capacity either: the same network fits 32 fixed frames to 100 pct on both heads in 3000 steps. Uniform codes put 37 independent dimensions of noise in every frame and inverting dense noise generalises about as well as inverting a hash. Real speech codes lie on a thin manifold where the mapping is smooth, and that manifold is the only place the encoder is ever asked to work.
- **A codebook-geometry semantic head is worse than a free one**, 4 pct top-16 after 1200 steps against 30 pct after 200. Emitting a 256-dim point and scoring it by distance to each real row should help, since neighbouring rows sound alike. It does not, because standardised rows sit ~22 apart, so the distance difference between two candidates maps to logits of order one, the softmax stays near uniform and so does the gradient. A free layer sets its own scale from the first step.
- **Train on the real frames and it memorises them, and this is the hard limit.** With jittered real runs as the data (real frames whose acoustic levels move a step or two, which stay speech-like and are unlimited), training loss collapses 12 -> 2.6 and train semantic top-1 reaches **94 pct**, while the held-out voice stays at **2 pct top-1, 14 pct top-16**. The reason is countable: the 20 shipped voices are **2823 frames, about 4 minutes of speech, and they contain only 1071 distinct semantic codes, 13 pct of the 8192**. A map whose output space the training set covers an eighth of cannot be learned, only memorised. (Jitter cannot fix it, because the semantic code is a choice among 8192 unordered rows, so "nudge it" is not defined: any change is a jump to unrelated audio.)

**What this establishes.** The pipeline is right and the data is the whole problem. It is also fixable, and cheaply, because the thing that emits real on-manifold code sequences is the server itself: stage 0 is an AR LLM that produces exactly these codes from arbitrary text in any of the 20 voices, and one 163 s request is 2048 frames, i.e. **most of a shipped voice per call**. A hundred calls is 70x the entire current training set, on distribution by construction rather than by argument. Getting it out needs a few lines in the fork (dump stage 0's codes alongside the audio in `make_omni_output`), the container back up, and an hour of generation.

**TODO:** the fork patch to dump stage 0 codes does not exist yet.

### [!] B7. Mint real code sequences from stage 0, then retrain B6

B6's wall was data, and the generator was the server all along: stage 0 is an AR LLM whose whole job is text -> on-manifold codes in any of the 20 voices, and what it emits is the same table-space ids a voice prefix carries. Fork patch **0007** (`voxtral_tts.py::_dump_frame_codes`) makes it append those codes to `<VOXTRAL_CODE_DUMP_DIR>/<tag>.i16` for any request carrying `voxtral_dump_codes`, riding the same per-row `sampling_extra_args` route as the noise seed, so it is per request and stays correct under concurrency. Nothing is written unless a request asks and the audio is byte-identical either way. `tts.py --dump-codes TAG` is the client end; compose sets the dir to `/cache/cloning/dumps`.

`voxtral/cloning/mint_codes.py` drives it: `corpus` fetches random Wikipedia article intros in the language each voice actually speaks (random topics on purpose, since semantic-code coverage follows phonetic variety and an encyclopedia wanders further than a novel), `mint` sends them across all 19 non-holdout voices and collects the dumps into `cache/cloning/codes/m_<voice>_<n>.npy`, which `train_encoder.py` already reads. The audio is deliberately not kept: the trainer decodes the codes locally to get exactly the audio they stand for. `load_pool` now treats the holdout as a voice rather than a filename, so minted utterances of it cannot quietly make the honest test dishonest.

Written and statically checked; **not yet run against a live server**, since `sudo docker` needs a password this agent does not have. The build is required, not optional: `voxtral/Dockerfile` COPYs the fork in, so an image built before patch 0007 accepts `voxtral_dump_codes` and writes nothing.

Steps: (1) `sudo docker compose up -d --build voxtral-tts`; (2) `./voxtral/cloning/mint_codes.py mint --minutes 240`; (3) retrain and compare held-out top-1/top-16 against B6's 2 pct / 14 pct; (4) if the encoder ranks the truth usefully, `invert.py run --init encoder` on `fr_female` and read the recovery.

Acceptance: held-out semantic top-16 well clear of B6's 14 pct, and `--init encoder` recovering a materially larger fraction of codes than any cold start (which is 0 pct). Note the target may be lower than it looks: B3 found the true semantic code is a unique, sharp argmin **once the acoustics are right**, so a good acoustic prediction plus a per-frame search over the 8192 rows is a second route that does not need the semantic head to win outright.

Estimated: 1 h of generation plus 2 to 3 h of training.

**Result: the pipeline works, the encoder still does not generalise, and that turned out not to matter (see B8).**

Everything server-side ran clean. Patch 0007 dumps were verified two independent ways: frame count against wav duration (52 frames vs 50 s of audio), and a full round trip through the local decoder (correlation 0.999976, relative RMS error 0.69 pct, the residual being the server's flash-attn/bf16 against the local SDPA/fp32). Generation produced **689 utterances, 0 failed, 259,585 frames**. The training pool went from 20 voices / 2823 frames / 13.1 pct semantic coverage to **709 files / 262,408 frames / 5.8 h of speech / 46.4 pct coverage** (3798 of 8192 codes). The held-out set stopped being a 96-frame prefix holding 64 distinct codes and became **40 minted `fr_female` utterances, 9364 frames**.

The retrain (40000 steps, batch 64, 32-frame windows, about 45 min on the 24 GB card) beat B6 and then flatlined:

| | B6 (2823 frames) | B7 (262,408 frames) |
|---|---|---|
| held-out semantic top-1 | 2 pct | **4.8 pct** |
| held-out semantic top-16 | 14 pct | **23.6 pct** |
| held-out acoustic exact | - | 16.5 pct |
| held-out acoustic within-1 | - | 43.9 pct |
| training-batch semantic top-1 | 94 pct | 96 to 99 pct |

Held-out top-1 did not move after step 3200 while the training batch climbed to 99 pct, so this is memorisation, not a data shortage that another 93x would fix. 93x the data bought 9 points of top-16.

`--init encoder` was run against the retrained checkpoint for the record, on 32 frames of the held-out `fr_female`, both ways:

```
encoder seed: semantic top1 3.1%  top16 18.8%  median rank 111  acoustic exact 16.2% within1 41.4%
semantic free:   semantic exact 0.00%  (the search deletes even a weak seed)
semantic frozen: semantic exact 3.12%  acoustic within1 92.97%  (up from 41.4%)
```

The keeper is **median rank 111**: the true code sits in the top 111 of 8192 half the time, a 74x pruning of the discrete search, even though the encoder is useless as a predictor. That is the job it should be given, and it needs no acoustic head to do it.

Acceptance therefore **fails as written** (top-16 is clear of 14 pct, but `--init encoder` cannot recover materially more than a cold start from a 4.8 pct seed). The note in the acceptance criterion turned out to be the important sentence: the second route, per-frame search over the 8192 rows with the acoustics right, is the one that works. B8.

### [!] B8. The search was miscoupled: freeze the semantic half, and it still cannot find a seed

Not a planned stage. It came out of asking why the B7 encoder's acoustic head could not fit even its own training batch (about 50 pct within-1 on frames it had just seen), while the semantic head memorised them at 99 pct.

First hypothesis, that the decoder is many-to-one in the 36 FSQ dims so those codes are unrecoverable by construction: **measured and killed.** `invert.py sensitivity --per-dim` perturbs one code row by one step and reports how far the waveform moves relative to its own RMS. No dead dimensions: the weakest single-step effect is 1.28 pct of RMS, the median 2.24 pct, against 0.83 pct for replacing a semantic code with an unrelated row. Every acoustic dimension is audible, so inversion is well posed.

Second, `invert.py run --init degraded` was added, which corrupts the truth to a chosen accuracy instead of asking a real encoder for a guess (semantic errors uniform over the codebook, since a wrong row in an unordered table is an unrelated row; acoustic errors as near misses on the ordered grid). Sweeping the seed quality, all at 200 warmup steps on 16 frames of `fr_female`:

| seed semantic | seed acoustic | search result (semantic exact) |
|---|---|---|
| 100 pct | exact | 100 pct |
| 100 pct | within-1 | 43.75 pct |
| 87.5 pct | within-1 | 31.25 pct |
| 68.8 pct | within-1 | 25.0 pct |
| 25.0 pct | within-1 | 18.75 pct |
| truth + 0.1 sigma noise | - | 31.25 pct |

The second row is the finding. A seed whose semantic codes were **entirely correct**, with acoustic codes off by at most one grid step, came out at 43.75 pct: the search converted acoustic error into semantic error. It sheds the most from the best seed (a 25 pct seed loses 6 points, a 100 pct seed loses 56).

Then the same seed with `--lr-semantic 0`:

| | semantic free | semantic frozen |
|---|---|---|
| semantic exact | 43.75 pct | **100 pct** |
| acoustic exact | not recovered | **100 pct** (mean abs error 0.0) |

Same seed, same steps, everything else identical. With the 256-dim semantic embeddings held still, the 36 acoustic dims descended from 35.4 pct exact to bit-exact on every dim of every frame. With them free, the gradient spends itself dragging correct semantic codes off their codebook rows, and once one crosses into a neighbouring cell nothing pulls it back.

The halves separate cleanly, which is what makes the alternating scheme viable:

| frozen semantic accuracy | acoustic recovered exactly |
|---|---|
| 100 pct | 100.0 pct |
| 87.5 pct | 99.65 pct |
| 25 pct | 89.6 pct |

Consequences: B3's "identifiable but not findable" was measuring an optimizer that unfreezes the one half that must be held still, so that conclusion is superseded rather than merely refined. The encoder needs **no acoustic head**, so more than half of what B6 and B7 trained was never needed. And the remaining problem is discrete, not continuous.

**The alternating solver was then built (`invert.py alternate`) and it works, but only inside a basin narrower than the diagnosis suggested.**

Each round freezes the semantic codes and descends the acoustic dims, then freezes those and scores all 8192 semantic rows per frame (via `frame_context`, so only a 16-frame prefix is decoded and only the last two frames of audio are judged), left to right, and stops at a fixed point. From a seed 62.5 pct semantically correct with acoustics within one grid step, on 8 frames of `fr_female`:

```
round 0: acoustic solve -> acoustic exact 100.0%; rescore -> semantic 100.0%
         (true code is the argmin on 100 pct of frames, median rank 0), 3 codes changed
round 1: nothing changes, fixed point
final:   semantic exact 100.00%  acoustic exact 100.00%
```

Bit exact on all 37 rows. That also answers the question B3 left open: after an acoustic solve the true semantic code is the argmin on **100 pct** of frames, against rank 1 with *true* acoustics and rank 241 with a search's starting values. The good end, not the bad one.

Then the probes that bound it. A cold start (`--init random`, acoustics at mid level) does not converge at all: ranks oscillate around the middle of the table (4786, 6835, 2967, 4515, 4678) with no trend across five rounds, acoustic exact stuck near 10 pct. Four more, 8 frames, 4 rounds, 200 warmup steps per round:

| seed | acoustic solve reaches | semantic after rescore | final semantic |
|---|---|---|---|
| encoder (semantic 0 pct, median rank 167) | 74.3 pct exact | 0 pct | 0 pct |
| semantic **100 pct**, acoustics +-10 | 16.7 pct exact | **0 pct** | 12.5 pct |
| semantic 62.5 pct, acoustics +-10 | 66.3 pct exact | 0 pct | 37.5 pct |
| semantic 25 pct, acoustics +-1 | 84.4 pct exact | 0 pct | 0 pct |

Row two is the damaging one: handed **perfectly correct** semantic codes, the rescore threw all eight away. Wrong rows genuinely score better than the true one when the acoustics are not near exact, so this is not an acceptance rule that can be patched (the current code is always in the candidate set, so the argmin can only lower the loss). The dependency is circular: the rescore needs near-exact acoustics, and the acoustic solve needs correct semantics to reach them.

**Correction to the earlier claim in this stage.** "The acoustic half is free once the semantic half is held still" was measured with `--init degraded`, which always starts the acoustic codes **within one grid step of the truth**. That measured recovery from an already-near start, not from cold. Cold, the same solve reaches 10 pct. The 89.6 pct-from-a-25-pct-seed number in the table above is real but describes a much smaller basin than the wording implied, and the bit-exact run cleared both bars at once rather than demonstrating that either half is free.

So the encoder is **not** demoted after all: it is back on the critical path, because something has to put both halves inside the basin simultaneously.

**Step budget was indeed the limit, and fixing it was not enough.** Four runs on 8 frames, 6 rounds, cold acoustics (`--degrade-acoustic 10`) except the last:

| seed | warmup/round | final semantic | final acoustic |
|---|---|---|---|
| semantic 100 pct | 200 | 12.5 pct | 58.7 pct |
| semantic 100 pct | 1000 | **87.5 pct** | 87.2 pct |
| semantic 100 pct | 2000 | 62.5 pct | 86.1 pct |
| semantic 62.5 pct | 2000 | 37.5 pct | 87.9 pct |
| encoder (semantic 0 pct, median rank 167) | 2000 | **0 pct** | 76.0 pct |

The 1000-step run is the informative one: 12.5 -> 25 -> 62.5 -> 87.5 pct across rounds, with the true code's median rank falling to 0, then a genuine fixed point (0 codes changed). Below roughly 80 pct acoustic exact the semantic rescore is destructive; above it the rescore is reliable and the halves pull each other up. 200 steps never crossed that line, 1000 crosses it by round 1. So the circularity does break, at the acoustic end, exactly where the monotone trend pointed.

Two things it did not fix. More steps is not monotonically better (2000 ends worse than 1000 from the same seed, though at 8 frames each frame is 12.5 points, so that gap is two frames and should not be over-read). And **the encoder seed fails outright**: 0 pct semantic on every round, acoustics parked at 76 pct, the true code never once the argmin.

The consistent shape across every cold-acoustic run: the acoustic solve converges to 66 to 89 pct exact whatever semantic does, and semantic settles at a fixed point at or below its seed. Acoustics reached 100 pct only in the run where the semantic codes were fully correct at the time. The two halves only lock onto the exact answer together, and nothing in the search creates semantic accuracy that was not seeded.

**So the solver is a refiner, not a finder.** It converts a roughly-right answer into a nearly-right one and cannot find the answer from audio alone. That is the same wall as B3 and B6, now located precisely: everything hinges on a semantic seed that no available component can produce, since B7 showed the encoder plateaus at 4.8 pct top-1 and its 0 pct on this clip is within that expectation.

**The shortlist was tried and it fails too.** `--shortlist K` restricts the rescore to the encoder's top K rows per frame, and reports coverage (how often the truth is in the list at all) as the ceiling. All three runs seeded by the encoder itself, 8 frames, 6 rounds, 1000 warmup steps, no truth used anywhere:

| K | truth in shortlist | final semantic | final acoustic |
|---|---|---|---|
| 16 | 0 pct of frames | 0 pct | 62.2 pct |
| 64 | 25 pct | 0 pct (touched 12.5 pct at round 2) | 80.9 pct |
| 256 | 62 pct | 0 pct (touched 12.5 pct twice) | 61.1 pct |

K=16 was dead on arrival, which the seed line already said (`top16 0.0 pct`). The informative one is K=64: on the frames where the true row **was** among only 64 candidates, wrong rows still outscored it. At K=256 the truth is in the list 62 pct of the time and its median rank *within the list* is 41 to 86, so it is not even near the top of a pruned set.

So the candidate set was never the problem. The scoring is unreliable when the surrounding context is wrong: the rescore judges each frame on two frames of audio decoded from a prefix built out of incorrect codes, and with 0 pct of the prefix correct that context misleads it however few candidates it chooses between. This is the same chicken-and-egg one level down, and it is intrinsic rather than incidental: a left-to-right rescore needs a mostly-correct prefix to score correctly, and only a correct rescore produces one.

**Why the encoder cannot be fixed by more data, which is the structural finding.** B7 added 93x the frames and moved held-out top-1 from 2 to 4.8 pct. What it added was *phonetic* coverage (13.1 to 46.4 pct of the semantic codes). What it could not add is *speaker* coverage: every minted utterance comes from one of the 20 shipped voices, because those are the only voices stage 0 can speak in. The encoder's job on a real clip is to generalise to a speaker it has never heard, and there are exactly 20 speakers in existence to learn that from, permanently. No amount of generation time changes that number. That is the wall, and it is a property of the open checkpoint rather than of the method.

**Conclusion for the track.** Analysis by synthesis needs a seed; the seed needs an encoder; the encoder needs speakers that the open weights do not contain. A4 already established that the `ref_audio` route is dead because `encode_waveforms` has no weights. Track B is therefore blocked by the same missing component in three different disguises, and the kill criteria apply.

### [ ] B4. A real clip becomes a voice

Pick one clean French reference clip (8 to 20 s, single speaker, no music, no clipping, resampled to 24 kHz mono). Run `invert.py` on it, embed the codes with the B1 machinery, register with `voices_tool.py add`, restart, synthesize.

Acceptance: the new voice produces natural, stable French speech at roughly `fr_female` quality. Speaker resemblance is a **bonus, not a requirement**, per the goal.

Estimated: 2 to 3 h.

**Result:**

### [ ] B5. Scale to a voice set and generate

Repeat B4 for the remaining clips. Keep a table of voice name, source clip, duration, subjective quality, and whether it is dataset-approved. Then run the actual dataset generation with the approved set.

Acceptance: N usable voices with enough acoustic spread for the dataset, and a note on which ones are unstable so they can be excluded.

Estimated: 1 h per voice once the pipeline works.

**Result:**

## Track C: new speakers by re-styling the acoustic codes (no encoder needed)

Added 2026-12-04 (Claude Code). Track B died on the semantic half: 8192 unordered rows per frame, no encoder to seed the search, and no way to train one from only 20 speakers (B6, B7, B8). A7 found the way around it: identity lives in the 36 acoustic (FSQ) codes, the semantic code only decides how well a voice reads a language (hybrid 0.86 ECAPA similarity to its acoustic donor, 0.20 to its semantic donor). So Track C never searches the semantic stream: it borrows it from a clean French reader and only moves the acoustic stream, through a global transform with tens of parameters instead of 36 codes per frame.

Goal, in order of value: (1) speakers that are none of the 20 shipped ones, for acoustic diversity in the UltiMed dataset; (2) resemblance to a chosen real voice, a bonus. Speaker identity is judged by ECAPA (`speechbrain/spkrec-ecapa-voxceleb`, `voice_distance.SAME_SPEAKER` 0.50; shipped voices sit at most 0.53 from each other, A6), intelligibility by CrispASR CER.

Concretely, a voice prefix is `[N, 37]` table-space codes: column 0 semantic (0..8191), columns 1..36 acoustic levels (0..20). For a source utterance `x` of shape `[T, 36]` and the statistics of a target voice (mean `[36]`, covariance `[36, 36]`, pooled over its shipped prefix and its ~36 minted B7 utterances), the transforms tested are:

```python
y = x - mu_s + mu_t                                   # offset, 36 params
y = (x - mu_s) / sd_s * sd_t + mu_t                   # affine, 72 params
y[:, d] = quantile(tgt[:, d], cdf_src_d(x[:, d]))     # quantile, per dim
y = mu_t + (x - mu_s) @ A.T                           # gauss: optimal transport between Gaussians
# A = S^-1/2 (S^1/2 T S^1/2)^1/2 S^-1/2, also moves the cross-dim correlations
y = clip(rint(y), 0, 20)                              # every frame stays a valid code tuple
```

Code: `voxtral/cloning/restyle.py` (CPU only, decodes with `decoder.py`, scores with `voice_distance.py`). Artifacts: `cache/cloning/C1/`.

### [x] C1. Offline conversion test (CPU, no server)

Convert real minted utterances of `fr_female` and `fr_male` (2 each, cut to 150 frames = 12 s) towards each of the other 19 voices with the 4 transforms, decode, and score each result against every voice's reference embedding (mean ECAPA of 3 of its own decoded minted utterances, never the converted one). Then `restyle.py novel`: interpolate (t = 0.5) and extrapolate (t = 1.5) between two random voices' Gaussians and apply the `gauss` map.

Acceptance: at least one transform moves identity, i.e. the converted utterance's nearest voice is the target in most pairs and its similarity to the target clearly exceeds the untouched utterance's (e.g. 0.2 -> above 0.5), while the speech stays intelligible by ear. For `novel`, at least some outputs sit below 0.5 from every shipped voice and still sound like speech.

**Result:** (2026-12-04, partial: identity measured, intelligibility not yet) 2 source utterances each of `fr_female` and `fr_male` x 19 targets x 4 transforms = 304 conversions, 12 s each, CPU decode about 3 s per take, the whole grid 25 min. References: mean ECAPA embedding of 3 decoded minted utterances per voice. An untouched utterance scores 0.894 against its own voice (the ceiling) and 0.170 against a different one (the floor).

| method | mean sim to source | mean sim to target | nearest = target | sim to target > 0.5 |
|---|---|---|---|---|
| offset | 0.546 | 0.213 | 0% | 0% |
| affine | 0.513 | 0.226 | 5% | 0% |
| quantile | 0.500 | 0.235 | 7% | 3% |
| gauss | 0.366 | 0.338 | 42% | 8% |

Per-dim transforms (mean, spread, marginal distribution) barely move identity: the output stays nearest the source voice in over 90% of cases. Only the full-covariance optimal transport map moves it, which fits B8's finding that the acoustic dims are strongly coupled: identity sits in how the 36 dims co-vary, not in their individual levels. Even `gauss` stops halfway: similarity to the target 0.34 against a 0.89 ceiling, and the misses stay nearest the source (39 of 44 misses are nearest `fr_female` or `fr_male`). Targets differ a lot: `pt_male` 0.48 and `ar_male` 0.45 (4 of 4 hits), `hi_male` 0.19 and `casual_female` 0.25 (0 of 4). F0 follows: 91 to 231 Hz over the `gauss` outputs.

`novel` (`fr_female` content, 12 random voice pairs, interpolation t = 0.5 and extrapolation t = 1.5 of the pair's Gaussians): 13 of 24 outputs sit below 0.5 from every shipped voice, but pairs that include `fr_female` collapse back onto it (0.81 to 0.87), and several "novel" ones score 0.25 or less against everything, which ECAPA would also give to broken audio. So the "far from every voice" criterion is met on paper and means nothing until intelligibility is measured. The conversion outputs show the same thing: median similarity to the nearest shipped voice 0.42, i.e. a `gauss` output is usually nobody in particular.

Second opinion from a different speaker model (2026-12-04, `voxtral/cloning/phone_drop.py`, which orders the phone audition copy by CAM++ embeddings, the 3D-Speaker model parakeet_web uses for diarization): CAM++ mostly disagrees with ECAPA. Of the 76 `gauss` conversions, CAM++'s clustering (average linkage, cut at cosine 0.5) puts 22 in the same group as their SOURCE voice's reference and only 6 with their TARGET's, while ECAPA called the target nearest in 32. The largest CAM++ group (34 clips) is the `fr_female` source, its reference, 16 of its conversions to 19 different targets and 15 of the 24 `novel` outputs. So the ECAPA gain may be partly an ECAPA artifact: the transform moves whatever ECAPA keys on more than the identity CAM++ hears. The ear decides, and if it sides with CAM++ the C1 acceptance is not met.

Phone audition copy: `<drop box>/voxtral_C1_restyle/` (124 files: 4 sources, one reference per shipped voice, 24 `novel`, 76 `gauss`), loudness-matched to -23 LUFS with the original loudness and gain in each name, ordered by CAM++ similarity, index in its README.md / index.csv.

Intelligibility (2026-12-04, parakeet ultra int8 on CPU through the ultra repo's `scripts/drug-rules/transcribe_onnx.py`, then `restyle.py listen --hyps`; reference = ultra's transcript of the untouched source decode, since the minted texts were not saved): the transforms do not cost intelligibility. Median CER is 0.00 for all four conversion methods (76 each, 100% under 0.2, mean 0.011 over the 304; worst 0.12 for `fr_male_00027 -> hi_male` and `fr_female_00000 -> pt_male`, both `gauss`). `novel` at t=0.5: median 0.00, 12/12 under 0.2. At t=1.5 (extrapolation past voice B): median 0.01 but one clip breaks, `nl_female__neutral_male__t1.5` at CER 0.40 ("Fusia, ni le 5 janvier 1951, process vers le Missoubon..."), and `neutral_male__hi_male__t1.5` reaches 0.13. So ultra cannot be the filter that settles C1: everything readable is not the same as everything usable, and the identity question stays with the ear. The 120 s stability test the user proposed does not fit C1 (borrowed semantic codes, one global transform per frame, so nothing drifts with length); it belongs in C3's acceptance, where long takes are generated: reject a voice whose CER rises along the take.

Rating page: `voxtral/cloning/rate_server.py --set <drop box>/voxtral_C1_restyle --hyps <C1 cache>/asr_ultra_int8.jsonl --ratings <C1 cache>/ratings.json`, served on the tailnet at `http://attila.hsnet.olicorne.org:8792`. Per clip it asks intelligibility, sound quality, artifacts, who it sounds like (one-tap A/B against source and target), perceived gender and "accept for UltiMed", plus a flag and a note; the text is behind a button.

Ratings (2026-12-15, Claude Code; the user rated all 124 clips on the page). The answers are fuzzy by nature (the user found it hard to put the issues into words), so they are read as ordinal scores (intelligibility and quality 3/2/1/0, accept Yes 2 / Maybe 1 / No 0) and only group contrasts are trusted; per target there are 4 clips, too few to rank targets. Reproduce with `uv run voxtral/cloning/rate_summary.py --cache <C1 cache> --set <drop box>/voxtral_C1_restyle`.

| role | n | accept No / Maybe / Yes |
|---|---|---|
| shipped voice reference | 20 | 0 / 6 / 14 |
| untouched source | 4 | 0 / 1 / 3 |
| `gauss` conversion | 76 | 50 / 22 / 4 |
| `novel` | 24 | 20 / 4 / 0 |

The scale is calibrated (no reference or source was rejected), so the conversions are genuinely worse, not judged harshly. Who the 76 conversions sound like: "in between" 20, "someone new" 19, unanswered 17, "can't tell" 14, the source 5, the target 1 (`pt_female`). So the ear sides with neither speaker model (ECAPA: target nearest in 32; CAM++: 22 grouped with the source): the outputs are nobody in particular, and degraded. Artifacts on the conversions: clicks 54, metallic 49, voice wobble 40, hiss 17, muffled 12, odd pitch 8 (references: almost none). Hiss partly comes from the loudness boost of quiet clips (15% of clips boosted 5 dB or less, 32% above 12 dB), metallic does not (61 to 68% in every gain bin), so it is in the render. The 4 `novel` "Maybe" are all `*__fr_female` pairs heard as `fr_female` itself, so `novel` produced no usable new voice.

What does predict acceptance is how little the clip moved: ECAPA similarity to the source vs accept, Spearman +0.43 (p < 0.001), and CAM++ "still grouped with the source" gives a mean accept score of 0.68 (n 22) vs 0.28 (n 54); similarity to the target barely matters (+0.17, n.s.). Gender matters too: mean accept score female -> female 0.67, male -> male 0.56, male -> female 0.35, female -> male 0.05; Yes or Maybe in 50% of same-gender conversions (bootstrap 95% CI 33 to 67, n 36) vs 20% of cross-gender ones (7 to 33, n 40), Mann-Whitney p 0.004. Ultra CER does not track the ear (Spearman with ear intelligibility -0.10, n.s.), confirming it cannot be the filter. The 4 conversions accepted outright: `fr_female_00001` -> `cheerful_female` and -> `neutral_female` (heard as someone new), `fr_male_00027` -> `it_male` and -> `neutral_male` (heard in between), i.e. all same gender.

Side findings from the notes on the references: the Spanish voices are broken (`es_male` "unstable, misses words and is stuck on repeats", `es_female` "sounds like Spanish gibberish"), worth remembering for the v3.x Spanish plans; `casual_male` and `neutral_male` references end mid-word (the 150-frame cut, not the voices).

**Verdict: C1 closed, acceptance not met.** No transform moves identity by ear (the target was heard in 1 of 76 conversions) and no `novel` output is a usable new voice. The only positive is weak: same-gender, mildly moved conversions sometimes give an acceptable "someone new / in between" voice. C2 as written (search far from all 20 voices) would push into exactly the region that sounds worst, so it is not run as written.

### [ ] C2. Search for new speakers in transform space

Parametrise a speaker as the target Gaussian (or a low-rank perturbation of one, e.g. the top 8 principal directions of the 20 voices' means and covariances), and search it with CMA-ES or random search under an ECAPA objective: far from all 20 references, stable across 3 sentences (the same new speaker every time, similarity between its own takes above 0.6), and not degenerate (F0 in a human range, the decoded audio passes a CrispASR CER check). Cross-check every keeper with a second speaker-verification model (e.g. WavLM-SV) so the search is not just fooling ECAPA.

Acceptance: 5 or more candidate speakers, pairwise below 0.5 and below 0.5 from every shipped voice by both models, intelligible on the offline decode.

**Result:**

### [ ] C3. Does stage 0 keep the new speaker?

The real test: C1 and C2 only decode codes, but in production stage 0 generates fresh codes conditioned on a prefix. Build a prefix per C2 keeper (the transformed acoustic stream over `fr_female`'s or `fr_male`'s semantic stream, 8 to 15 s), register it with `voices_tool.py add`, restart through `step.sh`, synthesize the A9 medical sentences, and measure ECAPA similarity of the generated speech to the prefix's own decode and to the 20 voices, plus CER.

Acceptance: generated speech stays nearer its prefix than any shipped voice (stage 0 does not snap back to a known speaker) with CER within a few points of `fr_female`. Main risk, and the reason for a 1 in 3 prior: stage 0 may treat an off-manifold prefix as a known voice, or lose intelligibility, as the A2 embedding blends did.

**Result:**

## Track D: at least 4 production voices per language, qualified on 120 s takes

Goal (user, 2026-12-15): publish this repo ready to generate dataset audio in every language Voxtral speaks (en, fr, de, es, it, nl, pt, ar, hi), with at least 4 voices per language that sound natural, are high quality and stay stable over long generations. The user's listening time is the scarce resource, GPU and CPU time are not, so machines reject everything they can and the user only hears a short list per language.

Why 120 s takes: every failure seen so far is a long-take failure. h_frm_chf passed the A8 grid and A9 audition on short sentences and still derailed on 14 of 180 production clips (dropped 2026-10-15); A10 showed takes at the edge of the cfg band ramble or never stop; the PROBE run showed a loop running to the token ceiling. A 120 s take gives a degenerate voice many chances to fail at once, and the failure modes are mechanically visible: a loop repeats words that are not in the text, gibberish makes the transcript stop matching, a drift changes the speaker embedding between the start and the end, a collapse shows in the codes.

Candidates per language, all already registered on the server (no new voices are minted): the shipped voices of that language, the hybrids `h_<sem>_<ac>` whose SEMANTIC donor is a native of that language (A7: the semantic half decides how well a language is read, the acoustic half decides who it is), and the sparse `x_` mixes whose heaviest parent is a native. For example de: `de_female`, `de_male`, `h_def_*` and `h_dem_*` (2 x 19 = 38), plus `x_def_*` / `x_dem_*`. English has 5 native donors (neutral_*, casual_*, cheerful_female), so about 100 candidates; Arabic has 1 (ar_male), so about 20. French re-qualifies its 9 production voices plus the 31,331-row A8 grid's next best, since the roster was chosen on short sentences.

Texts: passages of about 120 s built by `sweep.py passages`, concatenating shuffled FLEURS test sentences of the language until the estimated duration is reached (chars / chars-per-second, 15 by default). One passage per take, the same passage and noise seed for every voice of a language, so takes differ only by the voice. For French the medical corpus (`corpus_medical_fr.txt`) also feeds passages, since UltiMed is the user of this.

Funnel, one driver run per step (`voxtral/cloning/longform.sh LANG STEP`), `MAX_ATTEMPTS=1` because first-attempt failure rates are what is being measured, junk gate off (it needs 12 takes per voice to judge):

1. `screen`: every candidate reads passage 1. QC rejects the obviously broken (most of the pool, if the A8 French grid is a guide).
2. `confirm`: survivors read passages 2 and 3. A voice must pass all 3.
3. `stress`: the best 12 per language (by QC score, at most 3 per acoustic donor so the list stays diverse) read 10 more passages, so a 1-in-10 failure rate like h_frm_chf's has a fair chance to show (13 takes: 75% chance of catching at least one failure at 10%).
4. `listen`: the best 8 per language go to the drop box as head 25 s + tail 25 s excerpts, loudness matched and ordered by CAM++ (`phone_drop.py`), for the user to keep 4 or more. Languages the user cannot judge (ar, hi, nl, pt) ship as "machine-verified only".

Automated gates per take (`voxtral/cloning/longform_qc.py`), all thresholds first guesses to calibrate on the screen step, raw numbers kept so a re-decision costs no GPU:

- Truncation: the take hit the token ceiling (a passage that needs 300 s is a runaway).
- Whole-take WER (whisper judge, in the language).
- Positional WER: the transcript is aligned to the reference word by word (jiwer), errors are counted in windows of 40 reference words (own Levenshtein backtrace, no jiwer dependency), and the worst window and the head-vs-tail difference are kept. A take that degrades after 60 s shows here even when its overall WER looks fine.
- Loop signals: the longest run of consecutive errors of any kind (a loop that replaces the rest of the passage aligns as substitutions, not insertions, so an insertion-only run misses it; the insertion and deletion runs are kept as numbers only), and the share of transcript 4-grams repeated 3 or more times beyond what the reference repeats.
- Speaker drift: CAM++ cosine between the first 20 s and the last 20 s of the take.
- Code collapse, when the take's stage-0 codes were dumped (`DUMP_CODES=1`): `code_loops.inspect_dump` verdicts (`voxtral/cloning/code_loops.py`, moved here from the UltiMed scripts repo, which now loads it from this repo).

Acceptance: 4 or more voices per language pass every gate on all 13 takes and are kept by ear (or machine-verified only, for languages the user does not speak), and the per-language roster files `voxtral/cloning/voices_<lang>_production.txt` exist.

Cost estimate: about 550 candidates x 120 s for the screen, then about 3 x 120 s per survivor and 10 x 120 s for 12 voices per language, about 70 h of audio, at A7's 3.75 s of audio per GPU second about 20 h of GPU plus the whisper passes.

TODO before publishing: check the licence terms of the Voxtral voice embeddings and whether derived voices (hybrids, mixes) may be redistributed.

### [ ] D1. Tooling and the screen step for one language

Build `sweep.py passages`, `--dump-codes` in `sweep.py tts`, `longform_qc.py`, `longform.sh`; run `screen` on one language and calibrate the thresholds by listening to a handful of takes the gates call good and bad.

**Result:** (partial, 2026-12-15, Claude Code) tooling done: 52eced5 (plan), 097ee24 (`passages`, `--dump-codes`), the driver `DUMP_CODES` knob, `longform_qc.py` + `tests/check_longform_qc.py` (made-up loop, gibberish tail, stall and truncation cases all caught, clean take passes), 396bf22 (`longform.sh`). Smoke test of `score --no-drift` on the old PROBE run: it flags the known loopers (h_frf_cam p4: longest insertion run 96 words, 103 excess repeated 4-grams; p0 and p2 truncated at 327.68 s), but 127 of 192 PROBE takes fail mostly on WER over 0.2 on short exotic-space sentences, so PROBE says nothing about thresholds. Candidate counts: en 127, fr 50, de 48, es 49, it 47, nl 49, pt 51, ar 28, hi 51. Left: the fr screen run and calibration.

### [ ] D2. Every language through confirm, stress and listen

**Result:**

## Kill criteria and fallbacks

Stop Track B and fall back if:

- **B2 fails** (decoder cannot be loaded or produces noise): the entire inversion route is dead. Fall back to Track A plus a wider search for a different TTS engine for voice variety.
- **B3 fails criterion 3 even with the prior term**: inversion produces codes the LLM has probably never seen. Do not spend time on B4. The remaining option is the donor-encoder route (Qwen3-TTS ships a Mimi encoder at exactly 24 kHz and 12.5 Hz in `vllm_omni/model_executor/models/qwen3_tts/tokenizer_12hz/`, frame-aligned with Voxtral, so an adapter has no resampling to learn), which is a much bigger project and needs its own plan.
- **B4 gives audio that is natural but always the same voice regardless of the clip**: the prefix is being ignored or washed out. Log it and stop, it means acoustic identity is not carried the way this plan assumes.

Prior estimate before starting, for later calibration: roughly one in three that Track B yields good quality end to end, with almost all of the uncertainty concentrated in B3. Track A is high confidence but limited ceiling.

## Open questions and TODOs

- Open: A10 settled the cfg_alpha band on **one** sentence read by 16 voices. The two rejects it re-tested stayed rejected, so the roster is not at stake, but the band itself (1.2-2.0, 1.5-2.0 for hybrids) rests on one text. If v2's junk rate at 2.0 comes out worse than v1's at 1.3, re-run `cfg_sweep.sh` with `SENTENCE=11` (one of the ~30 s stability sentences) before blaming the voices: length is the axis the sweep did not vary.
- **TODO:** choose the reference clip pool (`voices/` vs new recordings) before B4.
- **TODO:** confirm whether editing the HF snapshot is stable across restarts, or whether `HF_HUB_OFFLINE=1` or a local model dir via `VOXTRAL_TTS_MODEL` is needed. If the local dir wins, `voxtral/entrypoint.sh:246` needs to stop assuming a repo id.
- **TODO:** decide whether new voices live in the HF cache (fragile, re-applied at boot) or in a materialised local model dir (clean, needs the entrypoint change).
- Open: is there an upper bound on N for a registered voice, given the prefix shares stage 0's `max_model_len` (compose runs 6144) with the generated frames? A 20 s prefix is 250 tokens, so this is not tight, but confirm before using very long references.
- Open: does `VOXTRAL_CFG_ALPHA` interact with prefix adherence? If a new voice drifts, try nudging cfg before blaming the prefix. A10 makes this likelier: the hybrids, whose articulation is borrowed from a semantic donor, need a higher floor (1.5) than the shipped voices (1.2), which is prefix adherence by another name.

## Session log

Newest at the bottom. One row per working session.

| date | stage | what happened | next |
|---|---|---|---|
| 2026-09-21 | A8 built | Branch `hybrid_voices`. Minted the full pool (380 hybrids + 100 sparse mixes in three arity tiers: A6's exact 40 three-way, plus 30 four-way and 30 five-way; 480 candidates, 337 MB, 508 voices registered) and built the multi-language sweep on top of the unchanged driver: `grid.sh` (one run per language, stops with the language in flight rather than marching through the rest), `grid_report.sh`, `grid_report.py cross`. Fixed two things that would have made the grid lie rather than fail: the pool manifest was hardcoded to A6's, so a bigger pool would have silently reopened the finished A6 and A7 runs, and `driver.sh` never passed `--language`, so every pass scored under a French hint and eight languages of correct audio would have read as junk. `sweep.py stats` now writes `summary.json` so the cross-language tables recompute nothing, and `declared_identity` / `speaker_components` moved to sweep.py so a markdown reporter does not pull in torch. Verified behaviour-preserving on the finished FLEURS run: RESULTS.md, distinct.md and similarity.md all regenerate byte for byte. | run the sweep |
| 2026-09-15 | A7 audition | Froze the kept set as data rather than prose: `voxtral/cloning/kept_voices.txt` lists the 29 voices (20 speakers, one shipped name each, plus the 9 hybrids that read better than the shipped name in their own cluster at under 2 pct runaway) with the header recording why the other 10 candidates were dropped, so nobody re-adds `h_frf_cam` from the WER table without seeing its 14.5 pct junk rate. Added `voxtral/cloning/audition.py`, which copies the same 8 clean FLEURS sentences read by every kept voice, first attempt only, into one directory per voice prefixed by speaker cluster so a hybrid sorts next to its shipped twin, plus a `00_meme_phrase` directory for the A/B. 261 wavs, 104 MB, delivered to the user's drop box. Nothing in A7's verdict has been heard yet; this is the step that fixes that. | the user's listening pass |
| 2026-09-15 | A7 close-out | Wired the probe's finding into `tts.py` (`normalise_spaces`, on by default, `--raw-spaces` to opt out; `sweep.py` opts out so the instrument stays verbatim) and documented it in the repo `CLAUDE.md`. Added the yield table (perfect / usable / junk per voice), which reorders the voices against the WER tables and states the hybrid trade properly: better producer with a QC pass, worse without. Fixed a real reporting hazard the retry rounds introduced: `diagnose` and the roster had silently switched to the surviving attempt (144 runaways reading as 37) while `stats` stayed on the first, so `pick_attempt` is now shared, `diagnose` takes `--attempt`, and every document prints which attempt it means. `embed` reuses its cache so the report reruns without a GPU. | Track A closed |
| 2026-09-15 | A7 probe | Ran the 2x2 causal probe (8 sentences x 4 variants x 6 voices, 192 takes). Normalising non-breaking and thin spaces takes the affected sentences from 47.7 pct median WER and 16 of 48 unusable takes to 10.5 pct and 3 of 48; removing the guillemets instead changes nothing (57.6 pct, 15 of 48); doing both is no better than the spaces alone. **The thin space is the trigger, the guillemets are innocent.** Added a computed verdict section to `probe-report` so reading a 2x2 is not a judgement call, and made the two "unusable" counts in that report agree. Track A is complete. | apply the text fix in the dataset pipeline |
| 2026-09-15 | A7 retries | Ran the retry rounds to convergence. 108 of 145 retried takes came good on a different seed (90 on the second, 18 on the third), so degeneration is sampled noise, not a cursed voice or sentence, and best-attempt reporting would halve the fragile hybrids' mean WER while barely moving a median. The 37 that never converged land on 15 sentences and **all 15 carry a non-breaking or thin space** (18 pct of the corpus) against 11 carrying guillemets, which points the probe at the space. Added `sweep.py retry-report` (grades the loop from the full attempt history, so the loop cannot grade itself) and fixed `probe`, whose documented driver command named a `voices.txt` the command never wrote: it now mints that list from the voices that actually hit the token ceiling plus a control. | run the probe |
| 2026-09-14 | A7 run | Ran the FLEURS benchmark to convergence: 39 voices x 332 sentences = 12948 takes, 50.8 h of audio, 9.6 h of GPU time, every take transcribed and scored. The result overturns A6's headline: the 39 voices are **20 speakers**, every derived voice sitting at 0.84 to 0.98 cosine from the shipped voice it copied, with nothing between 0.58 and 0.84 to make the threshold matter. Found the failure mode the 12-sentence screen could not see: 144 runaway takes (1.1 pct) where the model loops nonsense until the 327.68 s token ceiling, 142 of them from hybrids and none from the shipped voices, driven by the semantic donor (`de_female` 0.0 pct, `fr_*` 2.6 to 2.8 pct) and by the text (non-breaking space 5.1 pct vs 0.2 pct). Built the retry loop (waveform-triggered, every attempt kept, `stats --attempt first` stays honest), the donor-comparison and construction tables, the speaker matrix and the roster. | optional: retry rounds, then the guillemet/NBSP probe |
| 2026-09-08 | plan | Plan written (Claude Code). Established that voices are pre-encoded audio prefixes, the encoder is missing from the open weights, the decoder is not. | A1 |
| 2026-09-09 | A1 | voices_tool.py written and verified host side: 20 voices consistent, add/remove/restore round trip clean, configs intact. Added step.sh so all server-side work is one command the user runs, logged for the agent to read back. | user runs step.sh, then A2 |
| 2026-09-09 | A1 | Two failed container boots. A locally-added voice bricks stock vllm_omni (remote hf_hub_download per voice, 404, boot loop); HF_HUB_OFFLINE=1 fixed that but broke vLLM's repo-id config resolution, so it was reverted. Real fix is fork patch 0005 (local-first voice lookup, None instead of raise). step.sh now builds and preflights the fork. | re-run step.sh a1 |
| 2026-09-09 | A1 | **A1 accepted.** zz_test loaded by the container and produced audio byte identical to fr_female at seed 7. Fixed tts.py --check (sent no voice, so it read a healthy Voxtral server as down) and a pipefail false warning in step.sh. zz_test removed. | A2 |
| 2026-09-09 | A2 | derive_voices.py written; 8 derived voices (truncations, blends, splice) built and registered, 28 voices consistent. step.sh stage_a2 sweeps them plus 4 cross-lingual at one fixed seed. | user runs step.sh a2, then listens |
| 2026-09-09 | A2 | Sweep run: 13 takes, all 200, all distinct. wav_stats.py added for triage. Blends shift pitch for real (frm_50 at 150 Hz); cross-language blends show the low-rms mush signature; truncation and cross-lingual look safe. | user listens, then A3 |
| 2026-09-09 | A3 | A2 accepted, 6 keepers, with the seam-vs-smear failure mode understood. Found that Voxtral clones from a raw clip per request via ref_audio (LLM multimodal input, not the missing codec encoder); verified live, blocked only by soxr missing from the image. Track B put on hold. | user runs step.sh a3 |
| 2026-09-09 | A4 | ref_audio cloning FAILED: embed_multimodal calls encode_waveforms, whose weights are absent, and the raise killed EngineCore. Fork patch 0006 refuses it with a 400 instead. My A3 claim that cloning sidesteps the encoder was wrong, corrected in place. Track B is the route. | B1 |
| 2026-09-09 | B1 | Codes recovered: 18/20 shipped voices bit-exact, 2 at bf16 noise but never bit-exact (unresolved). Blends provably unrepresentable, giving a free on-manifold test. Special-token rows are used by real voices, excluding them hurts. | B2 |
| 2026-09-10 | B2 | Codec decoder runs standalone on CPU via an import shim. All 20 voices decode to fluent speech in their advertised language, ASR-verified; fr_female is Madame Bovary at 181.8 Hz. B1's on-manifold test reproduces exactly at the audio level. The 2 non-bit-exact voices still sound fine. | B3 |
| 2026-09-10 | B3 | Codes are identifiable (true semantic code is the unique argmin by 400x, with or without history) but not findable: the semantic and acoustic halves of a frame block each other, rank 1 -> rank 241 when one frame's acoustics move to a search's starting value. Gradient AbS at chance on semantic, 70.9 pct within 1 on acoustic. Two GPU-shaped continuations proposed. | user picks a continuation |
| 2026-09-10 | B3 GPU | Fixed a wrong semantic learning rate (1.0 -> 0.05), which widened the measured basin to 100 pct at 0.3 sigma and 50 pct at 1.0 sigma. Cold starts still fail everywhere: random codebook row, codebook centre, 256 restarts, shortlist-then-fit (no fitter gets within 400x of the floor). Conclusion: inversion needs an approximate encoder to seed it, and one can be distilled from the decoder. | train that encoder |
| 2026-09-10 | B6 | Encoder trains, data does not exist. Four dead ends: regression to 0.54 sigma recovers 0 pct (the mean of codes is not a code); uniform random codes give 0.2 pct on the training batch itself (inverting dense noise generalises like inverting a hash); a codebook-geometry head is worse than a free one (flat logits, flat gradient); real data gives 94 pct train and 2 pct held out because 20 voices are 2823 frames covering 13 pct of the 8192 semantic codes. | mint real codes from stage 0 |
| 2026-09-10 | B7 built | Fork patch 0007 dumps stage-0 codes per request (tag in extra_params, same route as the noise seed, correct under concurrency); tts.py --dump-codes, VOXTRAL_CODE_DUMP_DIR in compose, mint_codes.py to drive it, unit tests for the dump. Not yet run: needs `sudo docker compose up -d --build voxtral-tts`, which needs a password. | generate and retrain |
| 2026-09-10 | B7 run | Minted 689 utterances / 259,585 frames from stage 0 (0 failed), taking the pool from 2823 frames at 13.1 pct semantic coverage to 262,408 at 46.4 pct, with a real 40-utterance held-out set. Retrain beat B6 (top-16 14 -> 23.6 pct, top-1 2 -> 4.8 pct) then flatlined from step 3200 while the training batch hit 99 pct. 93x the data bought 9 points. | why the acoustic head cannot fit |
| 2026-09-10 | B8 | **The search was destroying its seed.** Killed the many-to-one-decoder hypothesis by measurement (no dead dims, weakest single-step effect 1.28 pct of RMS). Added --init degraded and found a 100 pct-correct semantic seed comes out at 43.75 pct; frozen (--lr-semantic 0) the same seed recovers 100 pct semantic and 100 pct acoustic bit-exact. The acoustic half is free once semantic is held still, even at 25 pct frozen accuracy (89.6 pct exact). B3's conclusion is superseded; the encoder needs no acoustic head. | build the alternating solver |
| 2026-09-10 | B8 solver | Built `invert.py alternate` (freeze semantic, descend acoustic, rescore all 8192 rows per frame, repeat). Bit exact from a 62.5 pct seed with acoustics within one step, and it answers B3's open question: after an acoustic solve the true code is the argmin on 100 pct of frames. But cold starts still fail, and given perfect semantic codes with acoustics off by 10 levels the rescore discards all of them, so the two halves are circular. Corrected my earlier over-claim that the acoustic half is free: `--init degraded` always starts acoustics within one step, so that measured a near start, not a cold one. | step-budget test on the acoustic solve |
| 2026-09-10 | B8 budget | Step budget was the limit: at 1000 warmup steps per round a perfect semantic seed with cold acoustics climbs 12.5 -> 25 -> 62.5 -> 87.5 pct and reaches a fixed point, because above ~80 pct acoustic exact the rescore flips from destructive to reliable. But the encoder seed still gives 0 pct on every round, and no run creates semantic accuracy it was not given. The solver refines, it does not find. | shortlist the rescore, or invoke the kill criteria |
| 2026-09-10 | B8 shortlist | Shortlisting the rescore to the encoder's top-K fails at every size: 0 pct semantic at K=16 (0 pct coverage), 64 (25 pct) and 256 (62 pct), and at K=256 the truth's median rank *within the list* is 41 to 86. The candidate set was never the problem; the scoring misleads whenever the prefix is wrong. Structural finding: minted data adds phonetic coverage but cannot add speaker coverage, since all 20 voices are all that exist, so the encoder can never learn to generalise to an unseen speaker. Track B blocked, kill criteria apply. | user decides: Track A keepers, or TADA cloning on crispasr-tts |
| 2026-09-11 | A5 | Swept all 20 bases x 2 French texts at one seed and scored them. Every voice is intelligible: worst 26 pct WER on the hard text, 0 pct for all 20 on the easy one, so my pre-registered 8 to 12 estimate was too pessimistic about clarity and the real constraint is accent and distinctness, which WER cannot see (the scorer is accent-robust on purpose). Two unplanned findings: speaking rate spreads 3x and splits by voice family (the English-styled voices are all under 2 words/s, with no silence padding to explain it), and median F0 shifts up to 30 Hz for one voice between texts, so it ranks prosody more than speakers. Fixed a doubled ASR path that had 404'd the first scoring pass. | the user's listening pass |
| 2026-09-14 | A6 | Built the pool (380 code hybrids + 40 sparse mixes), the resumable sweep, the alternating driver and stop_all, and an ECAPA speaker-distance metric. 440 voices x 2 sentences in 40 min. Found that identity lives in the acoustic codes (+0.97 F0 correlation, 0.86 embedding similarity to the acoustic donor vs 0.20 to the semantic one), so hybrids repair French rather than inventing speakers: 6 identities that failed the gate now pass, 14 usable voices become 20. Sparse mixes do reach genuinely new embedding positions but only by degrading (corr -0.58 between distance-from-base and WER). User confirmed by ear that the 9-voice pitch-spread shortlist are all distinct. | deeper re-sweep of the 60 finalists |
| 2026-09-14 | A7 built | Generalised the A6 machinery to named runs (`CLONING_RUN`) instead of copying it, and built the FLEURS benchmark on top: `sweep.py fleurs` fetches and caches the 332-sentence fr_fr test split, the stt pass records CER next to WER, `sweep.py stats` emits per-voice min/p25/median/mean/p75/max/stdev for both rates plus a per-sentence CSV, and both passes now carry a tqdm bar. `fleurs.sh` is the single entry point over the unchanged driver. Established that server-side prefix caching must stay off (two voices produce identical prompt_token_ids, so it would silently serve the wrong speaker) and that the ledger is the only cache that matters. Measured that whisper does not truncate at 30 s, which the 65-word sentences needed. | run it |
| 2026-09-14 | A6 deep | Re-swept the 60 finalists at 12 sentences (21 min). 11 of 20 keeper picks changed, and a depth-2 median was off by 5.9 points on average, 48 at worst: the shallow pass was measuring luck. Fixed two scoring flaws it exposed (rank by mean excess over each sentence's own difficulty, and only let equally-deeply-measured candidates compete). The clean picks show the recipe: 18 of 20 keepers are hybrids whose semantic donor is fr_male, fr_female or de_female, all voices that read French at 0 pct themselves, so a clean reader of a language lends its articulation to any acoustic identity. | none, stage complete |
| 2026-10-13 | A10 | Asked whether the voice verdicts were really about voices: every one of them (A5, A8, A9) had been taken at a single cfg_alpha, 1.3, and nothing had varied it. Built `cfg_sweep.sh` (160 takes: 16 voices x 10 values x one medical sentence, noise seed pinned, one flat directory) after teaching `tts.py --batch` per-row knob overrides, so the sweep is one invocation instead of 160 processes. Duration alone already showed the shape: 1.2 the only value where all 16 terminate, ~30 s rambling at 0.5 and below, and maxima of exactly 327.68 s (the token cap) at 3.0 and above, i.e. takes that never stop. The listening pass set the default to 2.0 with a usable band of 1.2-2.0, or 1.5-2.0 for hybrids, and 1.5 as the retry floor. Answer to the stage: cfg_alpha moves quality within a voice but not the roster, since both re-tested rejects improve and are still too accented to use. | v2: the voice column in the dataset repo, once the text edits are done |
| 2026-12-04 | C1 | Track C added (Claude Code): identity through the 36 acoustic codes only, by global transforms. `restyle.py` (convert, novel, listen) built. 304 CPU conversions: only the full-covariance `gauss` map moves identity (target similarity 0.17 -> 0.34, nearest = target 42%), per-dim maps do not; outputs mostly land between voices. Intelligibility unmeasured (CrispASR down while v2.1 trains), C1 left open. | listen + ear check, then C2 |
| 2026-12-04 | C1 ultra + ratings | (Claude Code) ultra int8 transcribed the 392 C1 clips: median CER 0.00 for every method, only `nl_female__neutral_male__t1.5` breaks (0.40), so intelligibility does not separate the methods. Built `rate_server.py`, a phone rating page on the tailnet (port 8792), and launched it on the 124-file audition copy. C1 waits for the user's ratings. |
| 2026-12-15 | C1 ratings | (Claude Code) The user rated all 124 audition clips; `rate_summary.py` reads them as ordinal scores against ECAPA, CAM++ and ultra. References 14 Yes / 6 Maybe / 0 No, conversions 4 / 22 / 50, `novel` 0 / 4 / 20. By ear the target was heard in 1 of 76 conversions; acceptance follows how little the clip moved (ECAPA sim to source rho +0.43) and same gender (50% vs 20% Yes or Maybe, p 0.004), not similarity to the target. C1 closed, acceptance not met; C2 as written not recommended. | user: close Track C, or C3 on the 4 accepted conversions / partial same-gender transform |
| 2026-12-15 | D1 tooling | (Claude Code) Track D written: `sweep.py passages` (13 passages of ~120 s per language, FLEURS test + the medical corpus for fr), `--dump-codes` / `DUMP_CODES`, `longform_qc.py` (aligned WER, worst 40-word window, longest error run, repeated 4-grams, pace, code loops, CAM++ drift; candidates / score / select / listen) and `longform.sh LANG screen|confirm|stress|listen|all`. Not run on the GPU yet. | user: `./voxtral/cloning/longform.sh fr screen`, then calibrate gates |
| 2026-12-15 | D2 multi-take funnel | (Claude Code) The fr screen at 1 take dropped fr_male on one runaway (WER 176, truncated) while 7 voices passed, so one draw was deciding. Every step now runs several passages per voice and tolerates failures: screen 3 (max 1 failed), confirm 6 (max 1), stress 13 (max 2); `select --max-failures` ranks by failures then median WER. Lists carry a rule stamp so `all` redoes steps made under an older rule. | `longform_all.sh` over 9 languages, about 22 h |
