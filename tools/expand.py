"""One arm of the vocabulary expansion comparison: build the embeddings, train, and track bits per byte.

usage: python tools/expand.py native|mean|distill --tokens 20000000 --eval-every 2000000
native is the unchanged base with its whole embedding matrix trained (the control, as in transplant.py). mean and distill
use the tokenizer from expand_tok.py, keep every base row, and train only the appended rows (arXiv 2607.15232, stage 1).
They differ in how appended rows start: mean of the source sub-tokens, or that followed by token distillation.
compare_arms.py holds the pass criterion and reads results/expand/<arm>.json.
"""
import argparse
import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from distill import distill
from expand_tok import FLORES, lines_of
from model_bpb import documents, score
from transplant import ACC, BASE, BATCH, SEQ, batches


def expand(model, size, parts):
    """Appends rows as the mean of their source rows, in the input matrix and, when untied, the output one."""
    model.resize_token_embeddings(max(size, model.get_input_embeddings().num_embeddings))
    for module in {model.get_input_embeddings(), model.get_output_embeddings()}:
        rows = module.weight.data
        for tid, source in parts.items():
            rows[tid] = rows[source].mean(0)


def english_documents(chars=1000, count=50):
    text = "\n".join(lines_of(FLORES / "eng_Latn.devtest"))
    return [text[i : i + chars] for i in range(0, chars * count, chars)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("arm", choices=["native", "mean", "distill"])
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--tokenizer", default="data/expand/tokenizer")
    ap.add_argument("--corpus", default="data/pool/train.parquet")
    ap.add_argument("--out", default="results/expand")
    ap.add_argument("--tokens", type=int, default=20_000_000, help="0 evaluates the initial embeddings only")
    ap.add_argument("--eval-every", type=int, default=2_000_000)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--snippets", type=int, default=100)
    ap.add_argument("--distill-lines", type=int, default=1_000_000)
    ap.add_argument("--distill-batch", type=int, default=16)
    ap.add_argument("--distill-steps", type=int, help="stop distillation early, for smoke tests")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    base_tok = AutoTokenizer.from_pretrained(a.base)
    model = AutoModelForCausalLM.from_pretrained(a.base, dtype=torch.float32)
    tok, parts, coverage = base_tok, {}, None
    if a.arm != "native":
        tok = AutoTokenizer.from_pretrained(a.tokenizer)
        parts = {int(k): v for k, v in json.loads((Path(a.tokenizer) / "parts.json").read_text()).items()}
        expand(model, len(tok), parts)
    model.to(device)
    if a.arm == "distill":
        # Intermediate tokens can end mid-character; they have no surface to search for and keep the mean.
        surfaces = {t: tok.decode([t]) for t in parts}
        surfaces = {t: s for t, s in surfaces.items() if "\ufffd" not in s}
        spelled = base_tok(list(surfaces.values()), add_special_tokens=False)["input_ids"]
        patterns = {t: ids for t, ids in zip(surfaces, spelled) if len(ids) > 1}
        coverage = distill(
            model, base_tok, patterns, a.corpus, device,
            per_token=a.snippets, max_lines=a.distill_lines, batch=a.distill_batch, max_steps=a.distill_steps,
        )

    model.requires_grad_(False)
    weights = list({model.get_input_embeddings().weight, model.get_output_embeddings().weight})
    trainable = torch.zeros(len(weights[0]), 1, device=device)
    trainable[list(parts) or slice(None)] = 1
    for w in weights:
        w.requires_grad = True
        w.register_hook(lambda g: g * trainable)
    opt = torch.optim.AdamW(weights, lr=a.lr, weight_decay=0.0)

    docs = {"dcs": documents(4, 1000)["dcs"], "english": english_documents()}
    curve = []

    def evaluate(seen, nbytes):
        model.eval()
        point = {"tokens": seen, "bytes_seen": nbytes}
        for name, texts in docs.items():
            point[name + "_bpb"] = round(score(model, tok, texts, device, 2048)[0], 4)
        model.train()
        curve.append(point)
        print(a.arm, point, flush=True)

    evaluate(0, 0)
    seen = nbytes = step = 0
    next_eval = a.eval_every
    steps = a.tokens // (SEQ * BATCH * ACC)
    for micro, x in enumerate(batches(tok, 0, a.corpus) if steps else (), 1):
        x = x.to(device)
        (model(x, labels=x).loss / ACC).backward()
        seen += x.numel()
        nbytes += len(tok.decode(x.flatten().tolist()).encode())
        if micro % ACC:
            continue
        step += 1
        for g in opt.param_groups:
            g["lr"] = a.lr * min(step / 50, 1.0) * 0.5 * (1 + math.cos(math.pi * step / steps))
        opt.step()
        opt.zero_grad(set_to_none=True)
        if seen >= next_eval:
            evaluate(seen, nbytes)
            next_eval += a.eval_every
        if step >= steps:
            break
    if curve[-1]["tokens"] != seen:
        evaluate(seen, nbytes)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = {"base": a.base, "tokens": a.tokens, "lr": a.lr, "vocab": len(tok), "new_rows": len(parts)}
    (out / f"{a.arm}.json").write_text(json.dumps({"arm": a.arm, "settings": settings, "distill": coverage, "curve": curve}, indent=1))


if __name__ == "__main__":
    main()
