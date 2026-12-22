#!/usr/bin/env bash
# Stops this Pod so the GPU stops billing. /workspace (the volume disk) is kept and still billed, nothing is deleted.
# The second form is the syntax of older runpodctl releases.
runpodctl pod stop "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID" || {
    echo "COULD NOT STOP THE POD. IT IS STILL BILLING: stop it in the RunPod console." | tee /dev/stderr | wall 2>/dev/null
    exit 1
}
