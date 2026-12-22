# Vocabulary expansion arms on a RunPod Pod

The `native`, `mean` and `distill` arms of `PC_PROMPT.md` section 6. The scripts have not run on a live Pod yet.

## GPU and cost

**RTX 3090** (24 GB, $0.50/h listed): the card these runs were planned for, and the 0.6B base needs far less than 24 GB. An RTX 4090 ($0.89/h) if none is free.

| | hours (guess) | at $0.50/h |
| --- | --- | --- |
| setup, download, `native` and `mean` | 1 to 3 | $0.50 to 1.50 |
| `distill`: distillation, then training | 2 to 8 | $1 to 4 |
| total | 3 to 11 | $1.50 to 5.50 |

**These hours are not measured.** Distillation is the unknown: 68,230 new tokens with up to 100 snippets of 50 tokens each, 16 to a step. It prints its sample and step counts when it starts. The watchdog caps a session at 16 h ($8). Disk adds little while running, but see "Afterwards".

## Before you start

- `data/pool/train.parquet` (1 GB) on the machine you will copy from.
- Your SSH public key added in the RunPod console (Settings), **before** creating the Pod.

## Create the Pod

**This starts billing.** Console, Pods, Deploy:

- GPU: RTX 3090, On-Demand, Secure Cloud.
- Template: Runpod PyTorch, the latest.
- Volume disk 40 GB at `/workspace`, container disk 30 GB. **Not a network volume**: the auto-stop relies on stopping, which keeps the volume disk.
- Expose TCP port 22.

## On the Pod

    cd /workspace
    git clone -b feat/runpod-pod https://github.com/GranthaLLM/tokenizer.git
    cd tokenizer
    bash runpod/setup.sh

## Copy the data

From the machine that has it, with the address and port from the Pod's Connect tab:

    rsync -avP -e "ssh -p <port> -i ~/.ssh/id_ed25519" data/pool/train.parquet root@<ip>:/workspace/tokenizer/data/pool/

`--partial` (in `-P`) resumes a broken copy.

## Run

    tmux new -s arms 'bash runpod/run_arms.sh'

Detach with Ctrl-b d. Follow with `tail -f results/expand_<arm>.log`. The Pod stops itself when the script ends, also if it fails; read the logs after restarting it.

To stay up afterwards: `KEEP_POD=1`. A short trial of the whole pipeline: `TOKENS=200000 EVAL_EVERY=100000`, then delete `results/expand/` and `data/expand/ckpt/` before the real run, since finished arms are skipped.

## Auto-stop

`setup.sh` starts `runpod/watchdog.sh`, which warns and then stops the Pod:

- after 30 minutes with no training, setup or copy running (`IDLE_MINUTES`);
- 16 hours after it started (`MAX_HOURS`), even mid-run.

`touch /workspace/keep-pod` suspends it. It does not survive a restart: **run `bash runpod/setup.sh` again after every restart.**

Check once that stopping works: `bash runpod/stop.sh` right after setup, then start the Pod again. If it prints COULD NOT STOP, stop Pods by hand. Do not rely on the watchdog alone: look at the console when you expect the run to be over.

## Resume

Each arm checkpoints to `data/expand/ckpt/<arm>.pt` every 10 minutes, during distillation and training. After a stop or a crash, restart the Pod, then:

    bash runpod/setup.sh
    tmux new -s arms 'bash runpod/run_arms.sh'

A checkpoint made with other settings is refused. Distillation repeats its snippet collection (CPU) before it continues.

A stopped Pod may restart without a free GPU. To move to a new Pod, set it up, then copy `data/expand/ckpt/` and `results/expand/` from the old one.

## Results

After the run, restart the Pod and, from your machine:

    rsync -avP -e "ssh -p <port>" root@<ip>:/workspace/tokenizer/results/expand/ results/expand/

The port and address change on restart. Commit `results/expand/*.json`. No model weights are saved: the arms only report bits per byte.

## Optional: Google Cloud Storage

Avoids restarting the Pod to fetch results. It puts a Google credential on a rented machine, so use a service account that can write to one bucket only.

    gcloud storage cp data/pool/train.parquet gs://<bucket>/expand/    # from your machine

    # on the Pod
    curl -sSL https://sdk.cloud.google.com | bash -s -- --disable-prompts --install-dir=/workspace
    export PATH=/workspace/google-cloud-sdk/bin:$PATH
    gcloud auth activate-service-account --key-file=<key.json>
    export GCS_URI=gs://<bucket>/expand

`setup.sh` then fetches `train.parquet`, and `run_arms.sh` copies `results/expand/` to the bucket after each arm and on exit. Set `GCS_URI` and `PATH` in the shell that starts tmux. Bucket storage and egress are billed by Google.

## Afterwards

A stopped Pod's volume disk is billed at $0.20/GB/month, about $8 a month for 40 GB. **Delete the Pod once the results are copied.** Deleting removes `/workspace` for good.

## Sources

Read on 2026-12-23: [pricing](https://www.runpod.io/pricing), [manage Pods](https://docs.runpod.io/pods/manage-pods), [Pod storage](https://docs.runpod.io/pods/storage/types), [file transfer](https://docs.runpod.io/pods/storage/transfer-files), [environment variables](https://docs.runpod.io/pods/templates/environment-variables).
