#!/usr/bin/env bash
# Milestone 0.4 (T0.10) on Linux x86-64 CPU: run `make smoke-policy` with the selected policy
# inside a clean Ubuntu 22.04 container. On Apple Silicon the container is emulated, so the
# environment build takes a while (tens of minutes); the smoke itself is short.
#
# Usage, from the repository root with Docker running:  scripts/linux_smoke/run.sh
#
# The container sees the checkout read-only. It builds the environment from the lock files in
# its own clone of the committed code (a git bundle of HEAD), copies in only what the smoke needs (data, the selected
# pretraining run, the selection record), and writes the run record back to outputs/smoke/.
set -euo pipefail

repo=$(git rev-parse --show-toplevel)
selection=outputs/eval/can-nominal/selected-policy.json
if [ ! -f "$repo/$selection" ]; then
  echo "No policy selected: run make select-policy first (docs/run-cards.md)." >&2
  exit 1
fi
if [ -n "$(git -C "$repo" status --porcelain --untracked-files=no)" ]; then
  echo "The checkout has uncommitted changes; the container uses the committed code only." >&2
  exit 1
fi
mkdir -p "$repo/outputs/smoke"
# The committed code travels as a git bundle, which works for any checkout (worktrees too).
bundle_dir=$(mktemp -d)
trap 'rm -rf "$bundle_dir"' EXIT
git -C "$repo" bundle create -q "$bundle_dir/code.bundle" HEAD
docker run --rm --platform linux/amd64 \
  -v "$repo:/host:ro" \
  -v "$bundle_dir:/bundle:ro" \
  -v "$repo/outputs/smoke:/results" \
  -e COMMIT="$(git -C "$repo" rev-parse HEAD)" \
  ubuntu:22.04 bash /host/scripts/linux_smoke/inside.sh
