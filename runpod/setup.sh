#!/usr/bin/env bash
# One-time setup of a RunPod PyTorch Pod for the vocabulary expansion arms. Safe to run again, and again after a restart.
# Start the watchdog first, so that a failed or forgotten setup does not leave the Pod billing.
set -euo pipefail
cd "$(dirname "$0")/.."

if ! pgrep -f runpod/watchdog.sh >/dev/null; then
    nohup bash runpod/watchdog.sh >>/workspace/watchdog.log 2>&1 &
fi
runpodctl pod get "$RUNPOD_POD_ID" >/dev/null 2>&1 ||
    echo "WARNING: runpodctl cannot see this Pod, so auto-stop may fail. Stop it by hand when done." >&2

command -v tmux >/dev/null && command -v rsync >/dev/null || { apt-get update -qq && apt-get install -qq -y tmux rsync; }

# reuse the image's CUDA build of torch
[ -d /workspace/venv ] || python3 -m venv --system-site-packages /workspace/venv
# shellcheck disable=SC1091
source /workspace/venv/bin/activate
pip install -q -r requirements.txt safetensors numpy
python -c 'import torch; assert torch.cuda.is_available(), "no CUDA"; print(torch.__version__, torch.cuda.get_device_name(0))'
export HF_HOME=/workspace/hf

if [ ! -d data/flores/flores200_dataset/devtest ]; then
    mkdir -p data/flores
    curl -fL https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz | tar -xz -C data/flores
fi
python tools/expand_tok.py

mkdir -p data/pool
if [ ! -f data/pool/train.parquet ] && [ -n "${GCS_URI:-}" ]; then
    gcloud storage cp "$GCS_URI/train.parquet" data/pool/train.parquet
fi
if [ -f data/pool/train.parquet ]; then
    echo "ready: tmux new -s arms 'bash runpod/run_arms.sh'"
else
    echo "data/pool/train.parquet is missing: copy it here (docs/runpod.md), then tmux new -s arms 'bash runpod/run_arms.sh'"
fi
