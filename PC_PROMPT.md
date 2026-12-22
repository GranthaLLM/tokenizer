# Tasks for the 3090 machine

You are working on the Grantha Sanskrit tokenizer repo, branch `pc`. This machine has an NVIDIA RTX 3090 (24 GB). Two GPU jobs are queued. Do them in the order below, and report results back.

Rules: commits are authored as the repo owner (use the repo's git identity, do not set an author), no co-author lines, conventional commit subjects of at most 50 characters, no em dashes anywhere in code, comments or messages. Do not change the training or evaluation logic. Only fix bugs that stop the scripts from running, and say what you changed.

## 0. Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-pc.txt     # use the CUDA build of torch for this GPU
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

If CUDA is not available, stop and tell the user.

## 1. Proxy-model test (decisive result, run first)

Goal: see if better compound boundaries help a language model. Three tokenizers are compared by training the same small GPT (about 90M parameters) on the same text, then measuring bits per byte on held-out text. Bits per byte is comparable across tokenizers, token-level perplexity is not.

The token files are NOT in git. The user copies them from the Mac into `data/proxy/` (about 570 MB). Check these exist before starting:

```
data/proxy/meta.json
data/proxy/{current,akshara,tagged}_train.npy
data/proxy/{current,akshara,tagged}_val_{dcs,gretil,corpus,english}.npy
```

If they are missing, stop and ask the user to run, on the Mac: `rsync -av data/proxy/ <pc>:<repo path>/data/proxy/`

Run, one after another (each takes roughly 30 to 60 minutes, watch the tok/s line):

```bash
python tools/proxy_lm.py current
python tools/proxy_lm.py akshara
python tools/proxy_lm.py tagged
```

If you hit out-of-memory, add `--bs 32` to all three runs (keep it identical across them). Do not change any other setting between runs. Each run writes `results/proxy_<name>.json`.

What the names mean: `current` is the current Grantha 128k tokenizer, `akshara` keeps vowel signs attached to their letters, `tagged` adds the compound boundary tagger.

When all three finish, print a table with one row per tokenizer and one column per validation set (dcs, gretil, corpus, english) of bits per byte, plus training tokens and steps. Lower is better. Then commit `results/proxy_*.json` and push the branch:

```bash
git add results/proxy_*.json && git commit -m "results: proxy model bits per byte" && git push
```

If the push fails because of credentials, just show the table and tell the user.

## 2. Sandhi-resolution labeling (long job, run after step 1, can run overnight)

This labels about 2.8M Sanskrit words (the most frequent corpus words, 73% of corpus word occurrences) with the ByT5-Sanskrit segmenter. The labels are the sandhi-resolved words that the new tokenizer trains on. It downloads a 2.3 GB model from Hugging Face on first run. The script is resumable.

```bash
gunzip -k data/resolve_words.txt.gz
tmux new -s teacher      # or screen, or nohup
python tools/teacher_gpu.py data/resolve_words.txt data/resolve_labels.pkl --chunk 20000 --max-bytes 200000
```

After the first chunk prints a words per second line, report that number to the user. Expect hundreds of words per second or better on this GPU. If you hit out-of-memory, lower `--max-bytes` (default 40000). If it is under 100 words per second, raise it.

When it finishes, tell the user the output is `data/resolve_labels.pkl` (do not commit it, it is large) and that it should be copied back to the Mac:

```bash
rsync -av <pc>:<repo path>/data/resolve_labels.pkl data/
```

## 3. Base-model bits per byte (quick, run any time, about 10 minutes)

Goal: which base model starts closest to Sanskrit, with no training. Forward pass only, on held-out DCS text in `benchmark/heldout_text.parquet` (already in git). Decides the pretraining base for Prathosh.

```bash
for m in google/gemma-4-12B Qwen/Qwen3.5-9B-Base google/gemma-4-E4B Qwen/Qwen3.5-4B-Base; do
  python tools/model_bpb.py $m
done
```

Each run writes `results/model_bpb/<model>.json`. If a 12B or 9B model runs out of memory, add `--ctx 1024` for all four, identically. The 31B and 26B-A4B models do not fit in 24 GB at bf16, skip them. Commit `results/model_bpb/*.json` and push.

## 4. Tokenizer transplant (embedding-only, decisive for the tokenizer question)

Goal: does the Grantha 128k vocabulary work inside a pretrained model? `tools/transplant.py` swaps the tokenizer into Qwen3-0.6B-Base, trains only the embedding matrix, and tracks DCS bits per byte. `native` is the control with the original tokenizer, same data and steps. The Mac was too slow and out of memory (about 380 tok/s), so only a 40,960 token smoke run exists: grantha 1.5211 before training, 1.4734 after.

Needs `data/pool/train.parquet` (1 GB, not in git). Check it exists, else ask the user to run on the Mac: `rsync -av data/pool/train.parquet <pc>:<repo path>/data/pool/`

```bash
python tools/transplant.py native --tokens 20000000 --eval-every 2000000
python tools/transplant.py grantha --tokens 20000000 --eval-every 2000000
```

Run native first, then grantha, same settings. Writes `results/transplant/{native,grantha}.json` with the bits per byte curve. Commit and push those. Do not change the learning rate or batch settings; if out of memory, only lower BATCH and raise ACC so the effective batch stays 8 sequences.

## 5. Serve MITRA-Qwen 9B (so the Mac can run the translation eval against it)

Goal: score `buddhist-nlp/mitra-qwen35-translate` (Apache-2.0, Qwen3.5-9B fine-tuned by Dharmamitra, top of their Sanskrit leaderboard) on our verses. The eval harness runs on the Mac and calls an OpenAI-compatible API, so this machine only serves the model. Weights are about 18 GB at bf16, which fits the 3090.

```bash
pip install -U vllm      # Qwen3.5 needs a recent vllm; if loading fails, upgrade vllm and transformers
vllm serve buddhist-nlp/mitra-qwen35-translate --dtype bfloat16 --max-model-len 4096 --port 8000
```

Keep it running (tmux). Tell the user when it prints that the server is up. The user then tunnels from the Mac with `ssh -L 8000:localhost:8000 <pc>` and runs the eval there. Do not run the eval on this machine.

## 6. Vocabulary expansion, mean vs distilled initialisation

Goal: keep the base vocabulary and its embedding rows, and append Grantha's Devanagari pieces, instead of replacing the tokenizer as step 4 does. Runs on the 3090 or an Apple Silicon Mac. Needs `data/pool/train.parquet` as in step 4, and FLORES-200 (CC-BY-SA 4.0) for the English guard:

```bash
mkdir -p data/flores
curl -L https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz | tar -xz -C data/flores
```

Pass criterion, fixed before any run (the thresholds live in `tools/compare_arms.py`, do not change them after seeing results). Final bits per byte after equal training tokens:

1. An expanded arm whose English is more than 0.01 above the untrained base is out.
2. Expansion passes if a remaining arm is no worse on held-out DCS than `native` (original tokenizer, whole embedding matrix trained).
3. Distillation replaces the mean only if it is at least 0.01 better on DCS.

```bash
python tools/expand_tok.py        # builds data/expand/tokenizer and checks it, must exit 0
python tools/expand.py native  --tokens 20000000 --eval-every 2000000
python tools/expand.py mean    --tokens 20000000 --eval-every 2000000
python tools/expand.py distill --tokens 20000000 --eval-every 2000000
python tools/compare_arms.py
```

Commit `results/expand/*.json`. On another base, pass `--base` to the first four commands and use a separate `--out` directory.

## What to report

1. GPU name and whether the three proxy runs finished.
2. The bits per byte table.
3. The labeling speed and whether it finished.
4. Base-model bits per byte table (step 3) and the transplant curves for native vs grantha (step 4).
5. Whether the MITRA server is up (step 5).
6. Anything you had to change to make the scripts run.
