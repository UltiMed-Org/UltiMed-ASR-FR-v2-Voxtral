#!/usr/bin/env bash
# Qualify Voxtral voices for one language on ~120 s takes, so only a short list ever
# reaches human ears. Written with Claude Code (plan Track D).
#
#   ./voxtral/cloning/longform.sh fr screen    # every candidate, 3 passages
#   ./voxtral/cloning/longform.sh fr confirm   # screen survivors, 6 passages
#   ./voxtral/cloning/longform.sh fr stress    # best 12, 13 passages
#   ./voxtral/cloning/longform.sh fr listen    # best 8, head + tail excerpts to the phone
#   ./voxtral/cloning/longform.sh fr deepen    # the voices of deepen_voices.txt, 13 passages
#   ./voxtral/cloning/longform.sh fr all       # screen, confirm, stress, listen in a row,
#                                              # skipping steps already done
#   ./voxtral/cloning/longform_all.sh          # `all` for every language, then free the GPU
#
# Why 120 s: Voxtral's failure mode is not a bad sentence, it is a take that starts fine
# and then loops syllables, drifts into gibberish, stalls or changes voice after a minute.
# A 12 s FLEURS sentence never shows that, a 120 s passage does. longform_qc.py turns each
# take into numbers (aligned WER, worst 40-word window, longest run of consecutive errors,
# repeated 4-grams, pace vs the other voices, a code-level loop check, CAM++ drift between
# the first and last 20 s) and a pass/fail, so the funnel below is fully automatic:
#
#   screen   every candidate of the language (hybrids + mixes whose acoustic donor speaks
#            it, plus the shipped voices as controls), p01..p03, at most 1 failed take
#                                                                          -> screen_pass.txt
#   confirm  survivors on p01..p06, at most 1 failed take in all six      -> confirm_pass.txt
#   stress   best 12 (fewest failures, then median WER; at most 3 per acoustic donor, so
#            one good identity cannot fill the list), p01..p13 = about 26 min of audio
#            each, at most 2 failed takes in 13                          -> listen_voices.txt
#            (best 8, at most 2 per donor)
#   listen   the first and last 25 s of p01 for each of those 8, in the drop box
#
# Several takes at every step, and a failure tolerated, because Voxtral's failures are
# partly luck of the draw: fr_male, a shipped voice that reads fine, once died at a 1-take
# screen on a single runaway (WER 176, truncated). A voice that fails 1 take in 3 gets to
# prove itself on 3 more; one that fails 2 in 3 does not. The takes are different passages
# rather than reseeds of one, so a passage that is hard for everyone cannot sink a voice.
#
# Each step reuses the previous step's takes: the ledger is shared (one run per language,
# LONG_<lang>) and driver.sh skips takes already done, so confirm only pays for p04..p06.
#
# Generation is single-shot on purpose (MAX_ATTEMPTS=1, junk gate off): a voice that needs
# a reroll to get through a passage is exactly what this test must catch, whereas a
# production run would hide it by retrying. MAX_TOKENS=0 lets a take run to the server's
# 4096-frame ceiling (327.68 s), so a runaway shows as a truncated take instead of being
# cut at 90 s where it would look merely long.
#
# Only the driver.sh line runs under sudo (container swaps); everything else runs as you,
# so the files stay yours. sudo resets the environment, so of driver.sh's knobs only
# EULER_STEPS is forwarded; add others to `synthesize` if needed.
#
# Environment:
#   LONG_STORE           where the heavy run directories live (default: next to the
#                        GRID_fr_fr run, i.e. the dirname of its symlink target, so the
#                        external drive is found without writing its path here). The run
#                        dir cache/cloning/LONG_<lang> is created there and symlinked in.
#   BOITE_DE_DEPOT_DIR   phone drop box, required by the listen step only.
#   POOL                 pool directory under cache/cloning (default GRID).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
cd "${REPO_ROOT}"

usage() {
    echo "usage: $0 {en|fr|de|es|it|nl|pt|ar|hi} {screen|confirm|stress|listen|deepen|all}" >&2
    exit 2
}
[[ $# -eq 2 ]] || usage
LANG_CODE="$1"
STEP="$2"

# The one language table. FLEURS directory (text source), whisper language hint, and the
# reading rate used to size a passage to ~120 s. 15 chars/s is the rate measured on the
# French grid; Arabic and Hindi script carry more sound per character, so the same
# character count would run long.
# TODO: calibrate chars/s for ar and hi on the screen step's measured durations.
CORPUS_ARG=""
case "${LANG_CODE}" in
    en) FLEURS=en_us;  CPS=15 ;;
    fr) FLEURS=fr_fr;  CPS=15; CORPUS_ARG="--corpus ${HERE}/corpus_medical_fr.txt" ;;
    de) FLEURS=de_de;  CPS=15 ;;
    es) FLEURS=es_419; CPS=15 ;;
    it) FLEURS=it_it;  CPS=15 ;;
    nl) FLEURS=nl_nl;  CPS=15 ;;
    pt) FLEURS=pt_br;  CPS=15 ;;
    ar) FLEURS=ar_eg;  CPS=11 ;;
    hi) FLEURS=hi_in;  CPS=13 ;;
    *) usage ;;
esac

RUN="LONG_${LANG_CODE}"
POOL="${POOL:-GRID}"
CLONING_DIR="${REPO_ROOT}/cache/cloning"
STAGE_DIR="${CLONING_DIR}/${RUN}"
QC=(uv run "${HERE}/longform_qc.py")
export CLONING_RUN="${RUN}" CLONING_POOL="${POOL}"

# Put the run on the big drive. Derived, never written out: the drive's mount path
# contains the username, which must not land in a tracked file.
if [[ ! -e "${STAGE_DIR}" ]]; then
    if [[ -z "${LONG_STORE:-}" ]]; then
        grid_target="$(readlink "${CLONING_DIR}/GRID_fr_fr" || true)"
        [[ -n "${grid_target}" ]] || {
            echo "longform: set LONG_STORE (no GRID_fr_fr symlink to derive it from)" >&2
            exit 1
        }
        LONG_STORE="$(dirname "${grid_target}")"
    fi
    mkdir -p "${LONG_STORE}/${RUN}"
    ln -s "${LONG_STORE}/${RUN}" "${STAGE_DIR}"
    echo "== ${RUN} stored in ${LONG_STORE}/${RUN}"
fi

# Run driver.sh on a voice list for a given number of passages. PREPARE mints the 13
# passages once (driver.sh skips it when sentences.json exists), so every step reads the
# same texts and the depth only decides how many of them a voice gets.
synthesize() {
    local voices="$1" depth="$2"
    echo "== ${RUN}: $(grep -vc '^#\|^$' "${voices}") voices x ${depth} passage(s)"
    # INCLUDE_BASES=1 keeps the shipped voices in the candidate set: ONLY_FILE intersects
    # with it, so 0 would silently drop fr_female / fr_male, the controls.
    sudo RUN="${RUN}" POOL="${POOL}" DEPTH="${depth}" ONLY_FILE="${voices}" \
         INCLUDE_BASES=1 MAX_TOKENS=0 MAX_ATTEMPTS=1 JUNK_THRESHOLD=1.0 DUMP_CODES=1 \
         SCORE=1 STT_LANGUAGE="${LANG_CODE}" TARGET_USER="$(id -un)" \
         PREPARE="passages --lang ${FLEURS} --chars-per-second ${CPS} ${CORPUS_ARG}" \
         ${EULER_STEPS:+EULER_STEPS="${EULER_STEPS}"} \
         "${HERE}/driver.sh"
    "${QC[@]}" score --run "${RUN}" --pool "${POOL}"
    # tiers.json holds the pass counts build_release.py ranks voices by. It is derived from
    # the scores, so it is refreshed after every scoring pass: otherwise new takes (e.g. a
    # deepen from 6 to 13 passages) are scored but the release keeps the old counts.
    "${QC[@]}" tiers --run "${RUN}" --pool "${POOL}" >/dev/null
}

# Stop a step whose input list came out empty: driver.sh would otherwise sweep nothing
# and the next step would select from nothing, which reads like success.
need_voices() {
    local file="$1"
    if [[ ! -s "${file}" ]] || ! grep -qv '^#\|^$' "${file}"; then
        echo "longform: ${file} is empty, nothing to run (see ${STAGE_DIR}/longform_qc.md)" >&2
        exit 1
    fi
}

# Depth (passages per voice) and the selection rule of each step. One place, because the
# rule is also stamped as the first line of each step's output list (`select --header`),
# and `all` redoes a step whose list carries another stamp, e.g. a list made under an
# older, stricter rule. Takes already in the ledger are reused either way.
SCREEN_DEPTH=3
CONFIRM_DEPTH=6
STRESS_DEPTH=13
SCREEN_RULE=(--min-takes "${SCREEN_DEPTH}" --max-failures 1)
CONFIRM_RULE=(--min-takes "${CONFIRM_DEPTH}" --max-failures 1)
STRESS_IN_RULE=(--min-takes "${CONFIRM_DEPTH}" --max-failures 1 --top 12 --per-identity 3)
STRESS_RULE=(--min-takes "${STRESS_DEPTH}" --max-failures 2 --top 8 --per-identity 2)

# select_to <out list> <rule...>: run `select` and stamp the list with the rule.
select_to() {
    local out="$1"; shift
    "${QC[@]}" select --run "${RUN}" --pool "${POOL}" "$@" --header "rule: $*" \
        --out "${STAGE_DIR}/${out}"
}

step_screen() {
    "${QC[@]}" candidates --lang "${LANG_CODE}" --pool "${POOL}" --out "${STAGE_DIR}/candidates.txt"
    need_voices "${STAGE_DIR}/candidates.txt"
    synthesize "${STAGE_DIR}/candidates.txt" "${SCREEN_DEPTH}"
    select_to screen_pass.txt "${SCREEN_RULE[@]}"
}

step_confirm() {
    need_voices "${STAGE_DIR}/screen_pass.txt"
    synthesize "${STAGE_DIR}/screen_pass.txt" "${CONFIRM_DEPTH}"
    select_to confirm_pass.txt "${CONFIRM_RULE[@]}"
}

step_stress() {
    need_voices "${STAGE_DIR}/confirm_pass.txt"
    select_to stress_voices.txt "${STRESS_IN_RULE[@]}"
    synthesize "${STAGE_DIR}/stress_voices.txt" "${STRESS_DEPTH}"
    select_to listen_voices.txt "${STRESS_RULE[@]}"
}

step_listen() {
    need_voices "${STAGE_DIR}/listen_voices.txt"
    [[ -n "${BOITE_DE_DEPOT_DIR:-}" ]] || {
        echo "longform: set BOITE_DE_DEPOT_DIR to the phone drop box" >&2
        exit 1
    }
    "${QC[@]}" listen --run "${RUN}" --voices "${STAGE_DIR}/listen_voices.txt" \
        --dest "${BOITE_DE_DEPOT_DIR}/voxtral_${RUN}"
    echo "== listen: ${BOITE_DE_DEPOT_DIR}/voxtral_${RUN} (report: ${STAGE_DIR}/longform_qc.md)"
}

# Hand-picked voices taken to the full 13 passages, outside the funnel's caps. The stress
# step keeps the best 12 and at most 3 per acoustic donor, so a voice that never failed a
# take can still stop at 6 passages because 12 others ranked higher. When such a voice
# brings a timbre the language has not got yet, it is worth its 7 missing takes: list it
# (one name per line, `#` lines ignored) in <run>/deepen_voices.txt. Takes already in the
# ledger are skipped, so only the missing passages are synthesized.
step_deepen() {
    need_voices "${STAGE_DIR}/deepen_voices.txt"
    synthesize "${STAGE_DIR}/deepen_voices.txt" "${STRESS_DEPTH}"
}

case "${STEP}" in
    screen)  step_screen ;;
    deepen)  step_deepen ;;
    confirm) step_confirm ;;
    stress)  step_stress ;;
    listen)  step_listen ;;
    # `all` resumes: a step whose output list exists AND carries the current rule stamp is
    # skipped, so a batch over every language (longform_all.sh) can be rerun after a crash
    # or a manual step without paying the container swaps again, while a list made under
    # another rule is redone. Explicit steps always run. Delete the list (e.g.
    # screen_pass.txt) to force a step; listen is CPU-only and always reruns.
    all)
        done_or() {
            local list="${STAGE_DIR}/$1" stamp="# rule: $3"
            if [[ -e "${list}" && "$(head -n 1 "${list}")" == "${stamp}" ]]; then
                echo "== ${RUN}: $1 is up to date, skipping"
            else
                "$2"
            fi
        }
        done_or screen_pass.txt step_screen "${SCREEN_RULE[*]}"
        done_or confirm_pass.txt step_confirm "${CONFIRM_RULE[*]}"
        done_or listen_voices.txt step_stress "${STRESS_RULE[*]}"
        step_listen ;;
    *) usage ;;
esac
