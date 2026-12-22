#!/usr/bin/env bash
# Stops the Pod after IDLE_MINUTES with nothing running, or MAX_HOURS after this started, whichever comes first.
# `touch /workspace/keep-pod` disables both until the file is removed.
IDLE_MINUTES=${IDLE_MINUTES:-30}
MAX_HOURS=${MAX_HOURS:-16}
here=$(cd "$(dirname "$0")" && pwd)

busy() {
    pgrep -f 'tools/expand|tools/compare_arms|runpod/setup.sh|pip install|rsync|gcloud|curl ' >/dev/null && return 0
    [ "$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | sort -n | tail -1)" -gt 5 ]
}

warn() {
    echo "$(date -u +%FT%TZ) $1"
    echo "$1" | wall 2>/dev/null
}

start=$SECONDS
last_busy=$SECONDS
while sleep 60; do
    busy && last_busy=$SECONDS
    [ -e /workspace/keep-pod ] && continue
    idle=$(((SECONDS - last_busy) / 60))
    if [ $((SECONDS - start)) -ge $((MAX_HOURS * 3600)) ]; then
        reason="reached MAX_HOURS=$MAX_HOURS"
    elif [ "$idle" -ge "$IDLE_MINUTES" ]; then
        reason="idle for $idle minutes"
    else
        [ "$idle" -eq $((IDLE_MINUTES - 5)) ] && warn "Pod idle: stopping in 5 minutes. touch /workspace/keep-pod to prevent it."
        continue
    fi
    warn "Stopping the Pod: $reason"
    bash "$here/stop.sh" && exit 0
done
