import re
import unicodedata

import sentencepiece as spm

from deva2iast import convert_map as deva_to_iast_map
from iast import IAST_CHARS, to_devanagari

DIACRITICS = set("āīūṛṝḷḹṃṁḥśṣṭḍṇṅ")
LINE_THRESHOLD = 0.5


def _letters(word):
    return [c for c in word.lower() if c.isalpha()]


def _is_iast_word(word):
    letters = _letters(word)
    return bool(letters) and all(c in IAST_CHARS for c in letters)


def _has_diacritic(word):
    return _is_iast_word(word) and any(c in DIACRITICS for c in word.lower())


def _convert_line(line):
    parts = re.split(r"(\s+)", line)
    words = [p for p in parts[::2] if p]
    if not words:
        return line
    marked = sum(_has_diacritic(w) for w in words) / len(words)
    if marked == 0:
        return line
    line_mode = marked >= LINE_THRESHOLD

    def convert(w):
        if _has_diacritic(w) or (line_mode and (_is_iast_word(w) or not _letters(w))):
            return to_devanagari(w)
        return w

    return "".join(p if i % 2 else convert(p) for i, p in enumerate(parts))


def to_devanagari_text(text):
    text = unicodedata.normalize("NFC", text)
    return "\n".join(_convert_line(line) for line in text.split("\n"))


class IastTokenizer:
    """Grantha tokenizer that accepts IAST and returns IAST.

    Words with IAST diacritics are converted to Devanagari before encoding. On
    lines where at least half the words have diacritics, diacritic-free IAST
    words and bare punctuation are converted too. Diacritic-free IAST in other
    lines is indistinguishable from English and is left alone. decode() renders
    every Devanagari character as IAST, lowercase.
    """

    def __init__(self, model_file):
        self.sp = spm.SentencePieceProcessor(model_file=model_file)

    def encode(self, text):
        return self.sp.encode(to_devanagari_text(text))

    def decode(self, ids):
        return deva_to_iast_map(self.sp.decode(ids))[0]

    def pieces(self, text):
        deva = to_devanagari_text(text)
        iast, starts = deva_to_iast_map(deva)
        char_at_byte, b = {}, 0
        for ci, c in enumerate(deva):
            char_at_byte[b] = ci
            b += len(c.encode())
        char_at_byte[b] = len(deva)
        proto = self.sp.encode(deva, return_type="proto")
        return [iast[starts[char_at_byte[p.begin]]:starts[char_at_byte[p.end]]] for p in proto.pieces]


if __name__ == "__main__":
    tok = IastTokenizer("release/grantha-128k.model")
    cases = [
        "karmaṇyevādhikāraste mā phaleṣu kadācana |",
        "sarvajñamacyutamapetasamastadoṣam ||",
        "The word ātman (self) and brahman, dharma, ślokaḥ.",
        "kṛṣṇaḥ saṃskāra",
    ]
    for t in cases:
        ids = tok.encode(t)
        print(len(ids), "|".join(tok.pieces(t)))
        print("  ", tok.decode(ids))
