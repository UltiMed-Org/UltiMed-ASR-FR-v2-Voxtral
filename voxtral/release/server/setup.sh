#!/usr/bin/env bash
# Clone vllm-omni v0.22.0 into ./vllm-omni and apply the fork patches (patches/*.patch).
# The image build copies that clone (docker-compose.yml: additional_contexts) and its
# Dockerfile refuses to finish if the patched functions are missing, so a stock clone
# cannot slip through. Run once, before the first `docker compose up --build`.
set -euo pipefail
cd "$(dirname "$0")"

if [ -d vllm-omni ]; then
  echo "setup: ./vllm-omni already exists, leaving it as is (delete it to start over)"
  exit 0
fi
git clone --branch v0.22.0 --depth 1 https://github.com/vllm-project/vllm-omni.git vllm-omni
cd vllm-omni
git checkout -b perso
# git am needs an identity to record the commits; a local one keeps the user's global
# git config untouched.
git -c user.name=setup -c user.email=setup@localhost am ../patches/*.patch
echo "setup: vllm-omni patched ($(git rev-list --count v0.22.0..HEAD) commits on top of v0.22.0)"
