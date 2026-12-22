"""Append Grantha's Devanagari pieces to the base tokenizer, keeping every base id, and verify the result.

usage: python tools/expand_tok.py [--max-pieces N] [--base Qwen/Qwen3-0.6B-Base] [--out data/expand/tokenizer]
Writes the tokenizer and parts.json (new id -> base ids it decomposes into) to --out. Exits non-zero if a check fails.

The construction follows continued BPE (arXiv 2607.15232, section 2): base merges keep their rank and new merges are appended
below them, so a new merge only combines what the base tokenizer left apart. Unlike the paper, the new pieces come from a
separately trained tokenizer instead of from continuing the merge training, so some need intermediate tokens to be reachable.
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

import pyarrow.parquet as pq
import sentencepiece as spm
from tokenizers import Regex, Tokenizer, pre_tokenizers
from transformers import AutoTokenizer, PreTrainedTokenizerFast

FLORES = Path("data/flores/flores200_dataset/devtest")
DEVANAGARI = re.compile("[\u0900-\u097f]")
DEVANAGARI_PIECE = re.compile(" ?[\u0900-\u097f]+")
# Without these in the letter run, the base regex cuts a word at every vowel sign and no multi-akshara token can form.
# Only Devanagari marks are added, so text without them splits exactly as before.
MARKS = r"\x{0900}-\x{0903}\x{093A}-\x{093C}\x{093E}-\x{094F}\x{0951}-\x{0957}\x{0962}\x{0963}"
CODE = 'def f(x: int) -> str:\n\treturn f"{x:>4}"  # caf\u00e9\n\n    if x != 0 and x <= 10:\n        pass\r\n'


def byte_alphabet():
    """GPT-2's printable stand-in for each byte, which byte-level BPE vocabularies are written in."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in printable]
    table = {b: chr(b) for b in printable} | {b: chr(256 + i) for i, b in enumerate(rest)}
    return [table[b] for b in range(256)]


ALPHABET = byte_alphabet()
BYTE_OF = {c: b for b, c in enumerate(ALPHABET)}


def symbols(surface):
    return [ALPHABET[b] for b in surface.encode("utf-8")]


def raw(token):
    return bytes(BYTE_OF[c] for c in token)


def bpe(word, ranks):
    word = list(word)
    while len(word) > 1:
        rank, pair = min(((ranks.get(p, float("inf")), p) for p in zip(word, word[1:])), key=lambda x: x[0])
        if rank == float("inf"):
            break
        merged, i = [], 0
        while i < len(word):
            if tuple(word[i : i + 2]) == pair:
                merged.append(word[i] + word[i + 1])
                i += 2
            else:
                merged.append(word[i])
                i += 1
        word = merged
    return word


def devanagari_pieces(model_file):
    """Surface strings of Grantha's Devanagari pieces, in id order (which is merge order, so parts come before wholes)."""
    sp = spm.SentencePieceProcessor(model_file=model_file)
    surfaces = (sp.id_to_piece(i).replace("▁", " ") for i in range(sp.get_piece_size()) if not sp.is_control(i))
    return [s for s in surfaces if DEVANAGARI_PIECE.fullmatch(s) and unicodedata.normalize("NFC", s) == s]


def pick_pair(word, known):
    """The adjacent pair to merge next. Only pairs holding a Devanagari lead byte: no other script's UTF-8 contains one."""
    pairs = [p for p in zip(word, word[1:]) if re.search(rb"\xe0[\xa4\xa5]", raw(p[0] + p[1]))]
    return next((p for p in pairs if p[0] + p[1] in known), pairs[0])


def patch_regex(spec):
    split = spec["pre_tokenizer"]["pretokenizers"][0]
    pattern = split["pattern"]["Regex"]
    patched = pattern.replace(r"?\p{L}+", r"?[\p{L}" + MARKS + "]+")
    if patched == pattern:
        raise SystemExit("unexpected pre-tokenizer regex: " + pattern)
    split["pattern"]["Regex"] = patched
    return patched


def extend(spec, first_id, surfaces):
    """Add merges (and vocab entries) to spec until each surface is one token. Returns new id -> base ids."""
    vocab = spec["model"]["vocab"]
    merges = [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in spec["model"]["merges"]]
    ranks = {pair: i for i, pair in enumerate(merges)}
    targets = {"".join(symbols(s)) for s in surfaces}
    known = targets | vocab.keys()
    parts = {}

    def leaves(token):
        return parts.get(vocab[token], [vocab[token]])

    next_id = first_id
    for surface in surfaces:
        word = bpe(symbols(surface), ranks)
        while len(word) > 1:
            a, b = pick_pair(word, known)
            ranks[a, b] = len(merges)
            merges.append((a, b))
            if a + b not in vocab:
                decomposition = leaves(a) + leaves(b)
                vocab[a + b] = next_id
                parts[next_id] = decomposition
                known.add(a + b)
                next_id += 1
            word = bpe(word, ranks)
    spec["model"]["merges"] = [list(m) for m in merges]
    return parts


def lines_of(path):
    return path.read_text(encoding="utf-8").splitlines()


def verify(base, new, surfaces, parts):
    def ids(tok, text):
        return tok(text, add_special_tokens=False)["input_ids"]

    failures = []
    moved = [t for t, i in base.get_vocab().items() if new.convert_tokens_to_ids(t) != i]
    if moved:
        failures.append(f"{len(moved)} base tokens changed id, e.g. {moved[:5]}")
    missed = [s for s in surfaces if len(ids(new, s)) != 1]
    if missed:
        failures.append(f"{len(missed)} appended pieces do not encode to one token, e.g. {missed[:5]!r}")

    other = [CODE] + [line for f in sorted(FLORES.iterdir()) for line in lines_of(f) if not DEVANAGARI.search(line)]
    changed = [a for a, x, y in zip(other, base(other, add_special_tokens=False)["input_ids"], new(other, add_special_tokens=False)["input_ids"]) if x != y]
    if changed:
        failures.append(f"{len(changed)} non-Devanagari lines tokenize differently, e.g. {changed[0]!r}")
    print(f"non-Devanagari lines identical: {len(other) - len(changed)} of {len(other)}")

    held = pq.read_table("benchmark/heldout_text.parquet", columns=["text"]).column("text").to_pylist()[:5000]
    for name, texts in [("flores san", lines_of(FLORES / "san_Deva.devtest")), ("flores hin", lines_of(FLORES / "hin_Deva.devtest")), ("heldout dcs", held)]:
        before = after = fired = nbytes = lossy = 0
        for text in texts:
            a, b = ids(base, text), ids(new, text)
            before, after = before + len(a), after + len(b)
            fired += sum(i in parts for i in b)
            nbytes += len(text.encode())
            lossy += new.decode(b) != unicodedata.normalize("NFC", text)
        print(f"{name}: tokens {before} -> {after} ({before / after:.2f}x), new tokens {fired / after:.1%}, bytes/token {nbytes / after:.2f}")
        if lossy:
            failures.append(f"{name}: {lossy} lines do not round-trip")
        if not fired:
            failures.append(f"{name}: no new token fired")
    return failures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--grantha", default="release/grantha-128k.model")
    ap.add_argument("--out", default="data/expand/tokenizer")
    ap.add_argument("--max-pieces", type=int, help="keep only the earliest-merged N pieces")
    a = ap.parse_args()
    if not FLORES.is_dir():
        raise SystemExit(f"missing {FLORES}, see PC_PROMPT.md section 6")

    base = AutoTokenizer.from_pretrained(a.base)
    spec = json.loads(base.backend_tokenizer.to_str())
    split = pre_tokenizers.Split(Regex(patch_regex(spec)), "isolated")

    taken = spec["model"]["vocab"].keys() | {"".join(symbols(t)) for t in base.get_added_vocab()}
    candidates = [s for s in devanagari_pieces(a.grantha) if "".join(symbols(s)) not in taken]
    # A piece the pre-tokenizer still cuts (digits, danda next to letters) could never be produced.
    reachable = [s for s in candidates if len(split.pre_tokenize_str(s)) == 1]
    surfaces = reachable[: a.max_pieces]
    # Added tokens sit above the BPE vocab; unless listed in it too, loading renumbers them past the appended tokens.
    spec["model"]["vocab"] |= {t["content"]: t["id"] for t in spec["added_tokens"]}
    parts = extend(spec, len(base), surfaces)

    out = Path(a.out)
    # The generic class: the Qwen class rebuilds its own pre-tokenizer on load and would drop the patched regex.
    PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer.from_str(json.dumps(spec)), eos_token=base.eos_token, pad_token=base.pad_token
    ).save_pretrained(out)
    (out / "parts.json").write_text(json.dumps(parts))
    print(
        f"pieces: {len(candidates)} not in base, {len(candidates) - len(reachable)} unreachable, {len(surfaces)} appended, "
        f"{len(parts) - len(surfaces)} intermediate tokens; vocab {len(base)} -> {len(base) + len(parts)}"
    )

    failures = verify(base, AutoTokenizer.from_pretrained(out), surfaces, parts)
    for f in failures:
        print("FAIL:", f)
    raise SystemExit(bool(failures))


if __name__ == "__main__":
    main()
