#!/usr/bin/env bash
# Runs inside the container started by run.sh; not meant to be run directly.
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive

echo "== System libraries (docs/setup.md §6.2)"
apt-get update -qq
apt-get install -y -qq git curl ca-certificates build-essential cmake \
  libosmesa6-dev libgl1 libglib2.0-0 >/dev/null

echo "== Tools: Miniforge, uv, conda-lock"
curl -fsSL -o /tmp/miniforge.sh \
  https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash /tmp/miniforge.sh -b -p /opt/conda >/dev/null
export PATH=/opt/conda/bin:$HOME/.local/bin:$PATH
curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null
uv tool install -q conda-lock

echo "== Code: a clone of the committed checkout"
git config --global --add safe.directory '*'
git clone -q /bundle/code.bundle /work
cd /work
git checkout -q --detach "$COMMIT"
git submodule update --init -q

echo "== Inputs: data, the selected pretraining run, the selection record"
selection=outputs/eval/can-nominal/selected-policy.json
run=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run"])' "/host/$selection")
mkdir -p "$(dirname "$selection")" "$(dirname "$run")" outputs/reinflow
cp "/host/$selection" "$selection"
cp -R /host/outputs/reinflow/data outputs/reinflow/
cp -R "/host/$run" "$run"

echo "== Environment from the lock files"
make setup

echo "== Smoke check"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
status=0
make smoke-policy || status=$?
bash /host/scripts/linux_smoke/copy_back.sh outputs/smoke /results || status=1
exit $status
