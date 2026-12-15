#!/usr/bin/env bash
# Run the Track D long-take funnel (`longform.sh <lang> all`) for several languages in a
# row, unattended, then give the GPU back. Written with Claude Code.
#
#   ./voxtral/cloning/longform_all.sh               # fr en de es it nl pt ar hi
#   ./voxtral/cloning/longform_all.sh de es it      # only these, in this order
#
# What it adds over calling longform.sh by hand:
#
# - One language failing does not stop the batch. A language whose screen passes nobody
#   makes longform.sh exit non-zero (need_voices), which is a result, not a crash; it is
#   logged and the next language starts.
# - Resumable: `all` skips the steps whose output list exists, so rerunning this after an
#   interruption only pays for what is missing.
# - The GPU is freed on the way out, whatever the way out is (end of the list, an error,
#   Ctrl-C): an EXIT trap runs stop_all.sh for the language in progress, which parks its
#   sweep pass cleanly and stops every model container, so the next GPU job can start.
# - sudo stays alive. longform.sh calls sudo once per driver.sh run, i.e. every few
#   minutes for hours; sudo's credential cache is per terminal and expires after 15 min,
#   so without a refresher the second language would sit at a password prompt all night.
#   The password is asked once, up front, and refreshed every 60 s in the background.
#
# The summary (one line per language, with the step lists it produced) goes to
# cache/cloning/longform_all.log; the per-step detail is in each LONG_<lang>/logs/.
#
# Environment: BOITE_DE_DEPOT_DIR is required (the listen step of every language writes
# there), plus whatever longform.sh reads (LONG_STORE, POOL, EULER_STEPS).
set -uo pipefail   # no -e: a failed language must not end the batch

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
CLONING_DIR="${REPO_ROOT}/cache/cloning"
LOG="${CLONING_DIR}/longform_all.log"

# fr first: it is the language the gates were calibrated on, so a regression shows there
# before hours are spent elsewhere. ar and hi last: their chars/s is still a guess.
LANGS=("$@")
(( ${#LANGS[@]} )) || LANGS=(fr en de es it nl pt ar hi)

# Fail now rather than after the first language's hour of GPU time.
[[ -n "${BOITE_DE_DEPOT_DIR:-}" ]] || { echo "longform_all: set BOITE_DE_DEPOT_DIR" >&2; exit 1; }

sudo -v || exit 1
( while true; do sudo -n true 2>/dev/null; sleep 60; done ) &
KEEPALIVE=$!

CURRENT=""
cleanup() {
    kill "${KEEPALIVE}" 2>/dev/null
    echo "== longform_all: freeing the GPU"
    # RUN names the run whose sweep pass should park; with no language started yet any
    # run will do, the flag is cleared by driver.sh on its next start anyway.
    RUN="LONG_${CURRENT:-${LANGS[0]}}" "${HERE}/stop_all.sh"
}
trap cleanup EXIT
trap 'exit 130' INT TERM   # route signals through EXIT so cleanup runs once

log() { echo "$(date '+%F %T') $*" | tee -a "${LOG}"; }

# Count the voices in a step list (comments and blank lines excluded), "-" if absent.
# grep -c exits 1 when it counts 0, hence the `|| true`.
count() { [[ -e "$1" ]] || { echo "-"; return; }; grep -vc '^#\|^$' "$1" || true; }

log "start: ${LANGS[*]}"
for lang in "${LANGS[@]}"; do
    CURRENT="${lang}"
    log "${lang}: start"
    "${HERE}/longform.sh" "${lang}" all
    status=$?
    stage="${CLONING_DIR}/LONG_${lang}"
    log "${lang}: exit ${status}, voices screen/confirm/listen = $(count "${stage}/screen_pass.txt")/$(count "${stage}/confirm_pass.txt")/$(count "${stage}/listen_voices.txt")"
    (( status == 130 )) && exit 130   # Ctrl-C inside longform.sh: stop the batch too
done
log "done: ${LANGS[*]}"
