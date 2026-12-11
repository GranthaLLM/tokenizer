import unicodedata

CONS = {"क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ṅ", "च": "c", "छ": "ch", "ज": "j", "झ": "jh", "ञ": "ñ", "ट": "ṭ", "ठ": "ṭh", "ड": "ḍ", "ढ": "ḍh", "ण": "ṇ", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n", "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m", "य": "y", "र": "r", "ल": "l", "व": "v", "श": "ś", "ष": "ṣ", "स": "s", "ह": "h", "ळ": "ḷ"}
IV = {"अ": "a", "आ": "ā", "इ": "i", "ई": "ī", "उ": "u", "ऊ": "ū", "ऋ": "ṛ", "ॠ": "ṝ", "ऌ": "ḷ", "ॡ": "ḹ", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au"}
MAT = {"ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "ṛ", "ॄ": "ṝ", "ॢ": "ḷ", "ॣ": "ḹ", "े": "e", "ै": "ai", "ो": "o", "ौ": "au"}
MISC = {"ं": "ṃ", "ः": "ḥ", "ँ": "m̐", "ऽ": "'", "।": "|", "॥": "||", "्": ""}
DIG = dict(zip("०१२३४५६७८९", "0123456789"))


OTHER = {**IV, **MAT, **MISC, **DIG}


def convert_map(s):
    s = unicodedata.normalize("NFC", s)
    out, starts, pos, n = [], [], 0, len(s)
    for i, c in enumerate(s):
        starts.append(pos)
        if c in CONS:
            nxt = s[i + 1] if i + 1 < n else ""
            x = CONS[c] + ("" if nxt == "्" or nxt in MAT else "a")
        else:
            x = OTHER.get(c, c)
        out.append(x)
        pos += len(x)
    starts.append(pos)
    return "".join(out), starts


def to_iast(s):
    return convert_map(s)[0]


if __name__ == "__main__":
    for t in ["सृष्टिस्थित्यप्ययेहानियतिदृशितमोबन्धमोक्षाश्च", "कर्मण्येवाधिकारस्ते ॥"]:
        print(to_iast(t))
