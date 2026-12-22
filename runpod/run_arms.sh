#!/usr/bin/env bash
# The three arms and the comparison, then stop the Pod, also after a failure. Run again to resume: finished arms are
# skipped and an interrupted one continues from its checkpoint. KEEP_POD=1 leaves the Pod up (the watchdog still applies).
set -euo pipefail
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source /workspace/venv/bin/activate
export HF_HOME=/workspace/hf

[ -f data/pool/train.parquet ] || { echo "data/pool/train.parquet is missing, see docs/runpod.md" >&2; exit 1; }

backup() {
    [ -n "${GCS_URI:-}" ] || return 0
    gcloud storage rsync -r results/expand "$GCS_URI/results" || echo "WARNING: backup to $GCS_URI failed" >&2
}

finish() {
    status=$?
    backup
    echo "run_arms finished with status $status"
    [ -n "${KEEP_POD:-}" ] || bash runpod/stop.sh
}
trap finish EXIT

mkdir -p results/expand
for arm in native mean distill; do
    [ -f "results/expand/$arm.json" ] && continue
    python -u tools/expand.py "$arm" --tokens "${TOKENS:-20000000}" --eval-every "${EVAL_EVERY:-2000000}" 2>&1 |
        tee -a "results/expand_$arm.log"
    # the result is written, and the checkpoint is a few GB of billed disk
    rm -f "data/expand/ckpt/$arm.pt"
    backup
done
python tools/compare_arms.py | tee results/expand/compare.txt
