import random
import sys
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from deva2iast import to_iast
from iast_codec import IastTokenizer
from measure import HF, flores

MODEL = "release/grantha-128k.model"
N = 3000
OTHERS = ["gemma4", "gemma3", "llama4", "qwen3.5", "mistral-large-4", "sarvam1", "param2"]
SETS = ["FLORES", "DCS", "GRETIL"]


def load_sets():
    random.seed(7)
    t = pq.read_table("data/pool/classical_test.parquet").to_pydict()
    by = defaultdict(list)
    for x, s in zip(t["text"], t["source"]):
        by[s].append(x)
    deva = {"FLORES": flores["san_Deva"]}
    for name in ("DCS", "GRETIL"):
        lines = by[name.lower()]
        deva[name] = random.sample(lines, min(N, len(lines)))
    return {k: [x for x in v if x.strip()] for k, v in deva.items()}


def hf_counts(name):
    tk = AutoTokenizer.from_pretrained(HF[name], trust_remote_code=False)
    return lambda xs: [len(i) for i in tk(xs, add_special_tokens=False)["input_ids"]]


def per_word(count, lines):
    return sum(count(lines)) / sum(len(x.split()) for x in lines)


def main():
    deva = load_sets()
    iast = {k: [to_iast(x) for x in v] for k, v in deva.items()}
    sp = spm.SentencePieceProcessor(model_file=MODEL)
    codec = IastTokenizer(MODEL)
    sp_count = lambda xs: [len(i) for i in sp.encode(xs)]
    codec_count = lambda xs: [len(codec.encode(x)) for x in xs]
    rows = [("Grantha 128k + IAST normalizer", codec_count, sp_count), ("Grantha 128k, raw IAST", sp_count, sp_count)]
    for n in OTHERS:
        try:
            c = hf_counts(n)
        except Exception as e:
            print("skip", n, str(e)[:80], file=sys.stderr)
            continue
        rows.append((n, c, c))
    out = ["| tokenizer | " + " | ".join(f"{s} IAST" for s in SETS) + " | IAST / Devanagari |", "|---|" + "---|" * (len(SETS) + 1)]
    for name, on_iast, on_deva in rows:
        i = {s: per_word(on_iast, iast[s]) for s in SETS}
        d = {s: per_word(on_deva, deva[s]) for s in SETS}
        ratio = sum(i[s] / d[s] for s in SETS) / len(SETS)
        out.append(f"| {name} | " + " | ".join(f"{i[s]:.2f}" for s in SETS) + f" | {ratio:.2f}x |")
        print(out[-1], flush=True)
    Path("results/iast_eval.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
