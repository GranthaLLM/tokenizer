"""Token distillation: fit a new token's input embedding so the model's last hidden state after it matches the one
it has after the token's original base-token spelling.

Method from Dobler et al., "Token Distillation: Attention-aware Input Embeddings for New Tokens" (arXiv 2505.20133) and
their code, https://github.com/konstantinjdobler/token-distillation at 35702b5 (MIT). Reimplemented here, nothing copied.
Kept from their defaults: MSE on last hidden states, 50-token snippets, lr 1e-4, one epoch, AdamW without decay.
Differences: batched; runs on MPS; tokens with too few corpus snippets keep their initial row instead of being dropped.
"""
import random
from collections import defaultdict

import pyarrow.parquet as pq
import torch

SNIPPET = 50


def collect(base_tok, patterns, corpus, per_token, max_lines):
    """new id -> up to per_token base-id windows of the corpus that contain its base spelling, with its offset."""
    by_pattern = {tuple(p): tid for tid, p in patterns.items()}
    lengths = defaultdict(set)
    for p in by_pattern:
        lengths[p[0]].add(len(p))
    found = defaultdict(list)
    seen = 0
    for batch in pq.ParquetFile(corpus).iter_batches(batch_size=1000, columns=["text"]):
        texts = batch.column("text").to_pylist()[: max_lines - seen]
        seen += len(texts)
        for ids in base_tok(texts, add_special_tokens=False)["input_ids"]:
            for i, first in enumerate(ids):
                for n in lengths.get(first, ()):
                    tid = by_pattern.get(tuple(ids[i : i + n]))
                    if tid is None or len(found[tid]) >= per_token or n > SNIPPET:
                        continue
                    start = max(0, i - (SNIPPET - n) // 2)
                    found[tid].append((ids[start : start + SNIPPET], i - start))
        if seen >= max_lines:
            break
    return found


def pair(snippet, offset, pattern, tid):
    """Student sequence, teacher sequence, and which teacher positions line up with a student position."""
    end = offset + len(pattern)
    merged = snippet[:offset] + [tid] + snippet[end:]
    keep = [True] * len(snippet)
    keep[offset : end - 1] = [False] * (len(pattern) - 1)
    return merged, snippet, keep


def pad(rows, value, device):
    width = max(map(len, rows))
    return torch.tensor([r + [value] * (width - len(r)) for r in rows], device=device)


def distill(model, base_tok, patterns, corpus, device, per_token=100, max_lines=1_000_000, batch=16, lr=1e-4, max_steps=None,
            start=0, opt_state=None, on_step=None):
    """Trains only the rows of model's embeddings listed in patterns (new id -> base ids). Returns coverage counts and the
    ids that had snippets.

    The gradient mask on those rows stays registered afterwards. To resume, put the saved weights in model and pass the
    start and opt_state last given to on_step(step, opt)."""
    found = collect(base_tok, patterns, corpus, per_token, max_lines)
    samples = [pair(s, o, patterns[tid], tid) for tid, snippets in found.items() for s, o in snippets]
    random.Random(0).shuffle(samples)
    print(f"distill: {len(found)} of {len(patterns)} new tokens have snippets, {len(samples)} samples", flush=True)
    if not samples:
        raise SystemExit("distill: no new token occurs in the corpus")

    model.eval()
    model.requires_grad_(False)
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    tied = head is emb
    mask = torch.zeros(len(emb), 1, device=device)
    mask[list(found)] = 1
    weights = [emb] if tied else [emb, head]
    for w in weights:
        w.requires_grad = True
        w.register_hook(lambda g: g * mask)
    opt = torch.optim.AdamW(weights, lr=lr, weight_decay=0.0)
    if opt_state:
        opt.load_state_dict(opt_state)

    starts = range(0, len(samples), batch)[:max_steps]
    for step, at in enumerate(starts[start:], start + 1):
        merged, original, keep = zip(*samples[at : at + batch])
        merged_ids = pad(merged, 0, device)
        real = pad([[True] * len(m) for m in merged], False, device)
        with torch.no_grad():
            teacher = model.base_model(pad(original, 0, device)).last_hidden_state[pad(keep, False, device)]
        student = model.base_model(merged_ids).last_hidden_state
        loss = torch.nn.functional.mse_loss(student[real].float(), teacher.float())
        if not tied:
            # An untied output row gets no signal from hidden states; fit it by next-token loss without moving the input row.
            logits = model.get_output_embeddings()(student[:, :-1].detach())
            targets = merged_ids[:, 1:].masked_fill(~real[:, 1:], -100)
            loss = loss + torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), targets.flatten())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if on_step:
            on_step(step, opt)
        if step % 50 == 0 or step == len(starts):
            print(f"distill step {step}/{len(starts)} loss {loss.item():.4f}", flush=True)
    for w in weights:
        w.requires_grad = False
    coverage = {"tokens_with_snippets": len(found), "new_tokens": len(patterns), "samples": len(samples), "steps": len(starts)}
    return coverage, sorted(found)
