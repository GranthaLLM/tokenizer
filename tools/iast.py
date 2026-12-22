import re
import unicodedata

VOW = {"a": "अ", "ā": "आ", "i": "इ", "ī": "ई", "u": "उ", "ū": "ऊ", "ṛ": "ऋ", "ṝ": "ॠ", "ḷ": "ऌ", "ḹ": "ॡ", "e": "ए", "ai": "ऐ", "o": "ओ", "au": "औ"}
MAT = {"a": "", "ā": "ा", "i": "ि", "ī": "ी", "u": "ु", "ū": "ू", "ṛ": "ृ", "ṝ": "ॄ", "ḷ": "ॢ", "ḹ": "ॣ", "e": "े", "ai": "ै", "o": "ो", "au": "ौ"}
CON = {
    "kh": "ख", "gh": "घ", "ch": "छ", "jh": "झ", "ṭh": "ठ", "ḍh": "ढ", "th": "थ", "dh": "ध", "ph": "फ", "bh": "भ",
    "k": "क", "g": "ग", "ṅ": "ङ", "c": "च", "j": "ज", "ñ": "ञ", "ṭ": "ट", "ḍ": "ड", "ṇ": "ण",
    "t": "त", "d": "द", "n": "न", "p": "प", "b": "ब", "m": "म", "y": "य", "r": "र", "l": "ल", "v": "व",
    "ś": "श", "ṣ": "ष", "s": "स", "h": "ह",
    # ISO 15919 uses ḷ for ळ, but ḷ is vocalic ऌ here (IAST), so ळ is written ḻ.
    "ḻ": "ळ",
}
MISC = {"ṃ": "ं", "ṁ": "ं", "ḥ": "ः", "m̐": "ँ", "'": "ऽ", "’": "ऽ", "ʼ": "ऽ", "|": "।", "||": "॥"}
DIG = dict(zip("0123456789", "०१२३४५६७८९"))
VIRAMA = "्"
IAST_CHARS = set("aāiīuūṛṝḷḹeoṃṁḥkgṅcjñṭḍṇtdnpbmyrlḻvśṣsh")
ALLOWED = IAST_CHARS | set(" \t|/-'’ʼ.,;:!?()[]0123456789\"“”‘")
UNASPIRATED_STOPS = set("kgcjṭḍtdpb")

_con_keys = sorted(CON, key=len, reverse=True)
_vow_keys = sorted(VOW, key=len, reverse=True)


def _is_separator_colon(s, i):
    """ISO 15919 colon that only keeps two letters apart: a:i is अइ (ai is ऐ), k:h is क्ह (kh is ख), |:| is ।। (|| is ॥)."""
    prev, nxt = s[i - 1 : i], s[i + 1 : i + 2]
    return s[i] == ":" and ((prev == "a" and nxt in ("i", "u")) or (prev in UNASPIRATED_STOPS and nxt == "h") or prev == nxt == "|")


def convert_map(s):
    s = unicodedata.normalize("NFC", s).lower()
    out, starts, pos, i, n = [], [0] * len(s), 0, 0, len(s)
    prev_con = False

    def emit(x):
        nonlocal pos
        out.append(x)
        pos += len(x)

    while i < n:
        c = s[i]
        if c in "|/":
            j = i
            while j < n and s[j] in "|/":
                j += 1
            if prev_con:
                emit(VIRAMA)
            for k in range(i, j):
                starts[k] = pos
            emit("॥" if j - i >= 2 else "।")
            prev_con = False
            i = j
            continue
        if c == "-":
            starts[i] = pos
            i += 1
            continue
        if _is_separator_colon(s, i):
            starts[i] = pos
            i += 1
            continue
        # m̐ must win over the consonant m
        hit = None if s.startswith("m̐", i) else next((k for k in _con_keys if s.startswith(k, i)), None)
        if hit:
            for k in range(i, i + len(hit)):
                starts[k] = pos
            if prev_con:
                emit(VIRAMA)
            emit(CON[hit])
            prev_con = True
            i += len(hit)
            continue
        vh = next((k for k in _vow_keys if s.startswith(k, i)), None)
        if vh:
            for k in range(i, i + len(vh)):
                starts[k] = pos
            emit(MAT[vh] if prev_con else VOW[vh])
            prev_con = False
            i += len(vh)
            continue
        starts[i] = pos
        if prev_con:
            emit(VIRAMA)
            prev_con = False
        mark = "m̐" if s.startswith("m̐", i) else c
        if mark in MISC:
            for k in range(i, i + len(mark)):
                starts[k] = pos
            emit(MISC[mark])
            i += len(mark)
            continue
        if c in DIG:
            emit(DIG[c])
        else:
            emit(c)
        i += 1
    if prev_con:
        emit(VIRAMA)
    return "".join(out), starts, s


def to_devanagari(s):
    return convert_map(s)[0]


def iast_ratio(s):
    s = unicodedata.normalize("NFC", s).lower()
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    return sum(c in IAST_CHARS for c in letters) / len(letters)


if __name__ == "__main__":
    tests = {
        "athāgnipurāṇānukramaṇikā |": "अथाग्निपुराणानुक्रमणिका ।",
        "dharmakṣetre kurukṣetre samavetā yuyutsavaḥ ||": "धर्मक्षेत्रे कुरुक्षेत्रे समवेता युयुत्सवः ॥",
        "tat-tvam asi": "तत्त्वम् असि".replace("तत्त्वम्", "तत्त्वम्"),
        "sa 'bravīt": "स ऽब्रवीत्",
        "kṛṣṇaḥ": "कृष्णः",
        "saṃskāra": "संस्कार",
        "ṝ": "ॠ",
    }
    for k, v in tests.items():
        got = to_devanagari(k)
        print("OK " if got == v else "BAD", k, "->", got, "" if got == v else f"(want {v})")
