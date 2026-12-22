#!/usr/bin/env bash
# Regenerate the release samples that score under the UTMOS threshold, unattended.
#
# Starts the local voxtral-tts server (docker, needs sudo), waits until it is healthy,
# runs `retake_samples.py retake` (as you, so the new wavs are not root-owned), then
# stops the server whatever happened. Run it WITHOUT sudo; it asks for the sudo password
# once at the start and keeps the ticket alive.
#
#   bash voxtral/release/retake_samples.sh
#
# The log is `cache/cloning/SAMPLE_RETAKES/retake.log` (gitignored, next to the takes);
# its last line is RETAKES_DONE or RETAKES_FAILED, so a watcher can poll for either.
# Afterwards rebuild the release with `uv run voxtral/release/build_release.py`.
#
# Knobs (env): HEALTH_TIMEOUT seconds to wait for the server (default 900),
# RETAKE_ARGS extra arguments for `retake` (e.g. "--force" or "--attempts 4").
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${HERE}/../.." && pwd)"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-900}"
RETAKE_ARGS="${RETAKE_ARGS:-}"

if [[ "$(id -u)" -eq 0 ]]; then
    echo "retake_samples.sh: run it as yourself, not with sudo (the takes must stay yours)" >&2
    exit 1
fi

LOG_DIR="${REPO_ROOT}/cache/cloning/SAMPLE_RETAKES"
mkdir -p "${LOG_DIR}"
LOG="${LOG_DIR}/retake.log"
# Everything from here on goes to the terminal and the log alike.
exec > >(tee -a "${LOG}") 2>&1
TEE_PID=$!

DC=(sudo docker compose -f "${REPO_ROOT}/docker-compose.yml")
KEEPALIVE_PID=""

on_err() {
    echo "retake_samples.sh: line $1 failed: $2"
}

on_exit() {
    local rc=$?
    # Stop the server even on failure: it holds about 17 GB of the GPU.
    echo "--- $(date '+%F %T') stopping voxtral-tts"
    "${DC[@]}" stop voxtral-tts || echo "retake_samples.sh: could not stop voxtral-tts"
    if [[ -n "${KEEPALIVE_PID}" ]]; then kill "${KEEPALIVE_PID}" 2>/dev/null || true; fi
    if [[ "${rc}" -eq 0 ]]; then echo RETAKES_DONE; else echo RETAKES_FAILED; fi
    # Close our side of the pipe and let tee flush, so the marker really is the last line.
    exec >&- 2>&-
    wait "${TEE_PID}" 2>/dev/null || true
}
trap 'on_err "${LINENO}" "${BASH_COMMAND}"' ERR
trap on_exit EXIT

echo "=== $(date '+%F %T') retake_samples.sh start (log ${LOG})"
sudo -v
# A run can outlast the sudo ticket; refresh it so the final `stop` does not hang on a
# password prompt nobody is there to answer.
( while true; do sudo -n true; sleep 60; done ) >/dev/null 2>&1 &
KEEPALIVE_PID=$!

# crispasr-tts publishes the same port 8003, so it must be down first; a bare `up` would
# start it too, hence the explicit service name.
"${DC[@]}" stop crispasr-tts >/dev/null 2>&1 || true
echo "--- $(date '+%F %T') starting voxtral-tts"
"${DC[@]}" up -d voxtral-tts

# The compose healthcheck only turns healthy once the 8 GB of weights are loaded.
deadline=$(( SECONDS + HEALTH_TIMEOUT ))
until [[ "$(sudo docker inspect -f '{{.State.Health.Status}}' voxtral-tts 2>/dev/null)" == healthy ]]; do
    if (( SECONDS > deadline )); then
        echo "retake_samples.sh: voxtral-tts not healthy after ${HEALTH_TIMEOUT}s"
        exit 69
    fi
    sleep 10
done
echo "--- $(date '+%F %T') voxtral-tts healthy"

cd "${REPO_ROOT}"
# shellcheck disable=SC2086 # RETAKE_ARGS is meant to split into separate arguments
uv run voxtral/release/retake_samples.py retake ${RETAKE_ARGS}
echo "=== $(date '+%F %T') retakes finished"
