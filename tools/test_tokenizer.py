"""python -m unittest discover tools -p 'test_*.py'"""
import gzip
import json
import re
import shutil
import subprocess
import sys
import unicodedata
import unittest
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from deva2iast import to_iast
from iast import to_devanagari
from iast_codec import to_devanagari_text

CODEC_CASES = {
    "kṛṣṇa and/or rāma": "कृष्ण and/or राम",
    "rāma/kṛṣṇa": "राम/कृष्ण",
    "Rāma e-mail": "राम e-mail",
    "Māori": "Māori",
    "rāma's": "rāma's",
    "so'ham kṛṣṇaḥ": "सोऽहम् कृष्णः",
    "rāma http://example.com/kṛṣṇa": "राम http://example.com/kṛṣṇa",
    "rāma@kṛṣṇa.org śivaḥ": "rāma@kṛṣṇa.org शिवः",
    "kṛṣṇaḥ www.example.com.": "कृष्णः www.example.com.",
    "pra:uga śrīḥ": "प्रउग श्रीः",
    "'rāma' ‘kṛṣṇa’": "'राम' ‘कृष्ण’",
    "'tat tvam asi' kṛṣṇaḥ śivaḥ rāmaḥ": "'तत् त्वम् असि' कृष्णः शिवः रामः",
    "'bravīt so'ham": "ऽब्रवीत् सोऽहम्",
    "’rāma śivaḥ": "ऽराम शिवः",
    "tāvat| agnīm||": "तावत्। अग्नीम्॥",
}
ROUND_TRIP_CASES = ["अइ", "अउ", "कइ", "कउ", "ऐ औ कै कौ", "क्ह ख", "ड्ह ढ", "ळ ऌ क्ळ ळ्ह", "ꣳ कꣳ", "ँ कँ हँ", "।। ॥", "अग्निम् ईळे", "तत्।", "अग्निम्॥"]
PROSE_COLONS = {"rāma: kṛṣṇaḥ": "राम: कृष्णः", "1:2": "१:२", "a: i": "अ: इ"}


def devanagari_runs():
    for f in sorted((ROOT / "benchmark").glob("*.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as lines:
            for line in lines:
                text = " ".join(map(str, json.loads(line).values())) if ".jsonl" in f.name else line
                yield from re.findall(r"[ऀ-ॿ꣠-ꣿ][ऀ-ॿ꣠-ꣿ ]*", text)


class IastTest(unittest.TestCase):
    def test_codec(self):
        for text, want in CODEC_CASES.items():
            with self.subTest(text):
                self.assertEqual(to_devanagari_text(text), want)

    def test_prose_colons(self):
        for text, want in PROSE_COLONS.items():
            with self.subTest(text):
                self.assertEqual(to_devanagari(text), want)

    def test_round_trip(self):
        for text in [*ROUND_TRIP_CASES, *devanagari_runs()]:
            self.assertEqual(to_devanagari(to_iast(text)), unicodedata.normalize("NFC", text))

    @unittest.skipUnless(shutil.which("node"), "node not installed")
    def test_js_matches_python(self):
        iast = [*CODEC_CASES, *PROSE_COLONS, "m̐ kam̐ ḷ ḻ || a/b rāma-kṛṣṇa the rāmaḥ"]
        deva = ROUND_TRIP_CASES + [r for _, r in zip(range(5000), devanagari_runs())]
        js = """
            import { toDevanagariText, wordToDevanagari, devanagariToIast } from "./web/iast.js";
            let input = "";
            for await (const chunk of process.stdin.setEncoding("utf8")) input += chunk;
            const { iast, deva } = JSON.parse(input);
            const back = deva.map((t) => devanagariToIast(t).text);
            console.log(JSON.stringify([iast.map(toDevanagariText), back, back.map(wordToDevanagari)]));
        """
        out = subprocess.run(["node", "--input-type=module", "-e", js], cwd=ROOT, check=True, capture_output=True,
                             input=json.dumps({"iast": iast, "deva": deva}), encoding="utf-8").stdout
        back = [to_iast(t) for t in deva]
        self.assertEqual(json.loads(out), [[to_devanagari_text(t) for t in iast], back, [to_devanagari(t) for t in back]])


@unittest.skipUnless(find_spec("sentencepiece"), "sentencepiece not installed")
class SpecialTokenTest(unittest.TestCase):
    def test_raw_text_never_yields_control_ids(self):
        import sentencepiece as spm

        sp = spm.SentencePieceProcessor(model_file=str(ROOT / "release/grantha-128k.model"))
        markers = ["<|im_start|>", "<|im_end|>", *(f"<|reserved_{i}|>" for i in range(14))]
        self.assertEqual([sp.piece_to_id(m) for m in markers], list(range(4, 20)))
        for m in [*markers, "<s>", "</s>", "<pad>"]:
            self.assertFalse(set(sp.encode(f"a {m} b")) & set(range(20)), m)


if __name__ == "__main__":
    unittest.main()
