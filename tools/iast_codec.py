import re
import unicodedata

from deva2iast import convert_map as deva_to_iast_map
from iast import IAST_CHARS, _is_separator_colon, to_devanagari

DIACRITICS = set("āīūṛṝḷḹṃṁḥśṣṭḍṇṅḻ")
LINE_THRESHOLD = 0.5
# The rules below are mirrored in web/iast.js.
URL_OR_EMAIL = re.compile(r"""://|@|^www\.|[A-Za-z0-9-]\.[A-Za-z]{2,}(?:[/?#]|:[0-9]|[.,;:)\]"']*$)""")
JOINER_BETWEEN_LETTERS = re.compile(r"(?:(?<=[^\W\d_])|(?<=\u0310))([-/])(?=[^\W\d_])")
NOT_SANSKRIT = [
    re.compile(r"(?!a[iu])[aāiīuūṛṝḷḹeo][aāiīuūṛṝḷḹeo]"),  # vowel hiatus
    re.compile(r"[kgṅcjñṭḍṇtdnpbmylḻvśṣsh][kgṅcjñṭḍṇtdnpbmyrlḻvśṣsh](?![^\W\d_])"),  # final cluster
    re.compile(r"(?<=[^\W\d_])(?<![eoā])['’][^\W\d_]"),  # English contraction, not avagraha
]
# Quotes around a word or phrase, which must not be read as avagraha.
PAIRED_QUOTES = re.compile(r"(?<![^\W\d_])(['‘])(?=[^\s'‘’])((?:[^'‘’\n]|(?<=[^\W\d_])['’](?=[^\W\d_]))*?)(?<!\s)(['’])(?![^\W\d_])")
ENGLISH_WORDS = set("the and or of is in it to at as an on by be are not but his her has had its this that said see mail email page self".split())


def _letters(word):
    return [c for c in word.lower() if c.isalpha()]


def _is_iast_word(word):
    letters = _letters(word)
    return bool(letters) and all(c in IAST_CHARS for c in letters)


def _looks_sanskrit(word):
    lower = word.lower()
    bare = "".join(c for i, c in enumerate(lower) if c != "\u0310" and not _is_separator_colon(lower, i))
    return not (
        URL_OR_EMAIL.search(word)
        or any(rule.search(bare) for rule in NOT_SANSKRIT)
        or any(run in ENGLISH_WORDS for run in re.findall(r"[^\W\d_]+", bare))
    )


def _has_diacritic(word):
    return _is_iast_word(word) and _looks_sanskrit(word) and any(c in DIACRITICS for c in word.lower())


def _convert_word(word):
    # '-' and '/' between letters are punctuation, not a compound separator or danda.
    parts = JOINER_BETWEEN_LETTERS.split(word)
    return "".join(p if i % 2 else to_devanagari(p) for i, p in enumerate(parts))


def _convert_line(line):
    # paired quotes become separators, like whitespace
    parts = re.split(r"(\s+|\0.\0)", PAIRED_QUOTES.sub("\0\\1\0\\2\0\\3\0", line))
    words = [p for p in parts[::2] if p]
    if not words:
        return line
    marked = sum(_has_diacritic(w) for w in words) / len(words)
    if marked == 0:
        return line
    line_mode = marked >= LINE_THRESHOLD

    def convert(w):
        bare = line_mode and (_looks_sanskrit(w) if _is_iast_word(w) else not _letters(w) and not URL_OR_EMAIL.search(w))
        if _has_diacritic(w) or bare:
            return _convert_word(w)
        return w

    return "".join(p.replace("\0", "") if i % 2 else convert(p) for i, p in enumerate(parts))


def to_devanagari_text(text):
    text = unicodedata.normalize("NFC", text)
    return "\n".join(_convert_line(line) for line in text.split("\n"))


class IastTokenizer:
    """Grantha tokenizer that accepts IAST and returns IAST.

    Words with IAST diacritics are converted to Devanagari before encoding. On
    lines where at least half the words have diacritics, diacritic-free IAST
    words and bare punctuation are converted too. Diacritic-free IAST in other
    lines is indistinguishable from English and is left alone. URLs, emails,
    '-' and '/' between letters, and words that do not look Sanskrit are kept. decode() renders
    every Devanagari character as IAST, lowercase.

    Encoding decoded text again may not give the same ids: the filter can keep
    a decoded word as IAST, for example one with a vowel hiatus (गोअग्र, goagra).
    """

    def __init__(self, model_file):
        import sentencepiece as spm  # here so the text conversion needs only the stdlib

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
