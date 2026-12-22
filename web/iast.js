const VOW = { a: "अ", ā: "आ", i: "इ", ī: "ई", u: "उ", ū: "ऊ", ṛ: "ऋ", ṝ: "ॠ", ḷ: "ऌ", ḹ: "ॡ", e: "ए", ai: "ऐ", o: "ओ", au: "औ" };
const MAT = { a: "", ā: "ा", i: "ि", ī: "ी", u: "ु", ū: "ू", ṛ: "ृ", ṝ: "ॄ", ḷ: "ॢ", ḹ: "ॣ", e: "े", ai: "ै", o: "ो", au: "ौ" };
const CON = {
  kh: "ख", gh: "घ", ch: "छ", jh: "झ", ṭh: "ठ", ḍh: "ढ", th: "थ", dh: "ध", ph: "फ", bh: "भ",
  k: "क", g: "ग", ṅ: "ङ", c: "च", j: "ज", ñ: "ञ", ṭ: "ट", ḍ: "ड", ṇ: "ण",
  t: "त", d: "द", n: "न", p: "प", b: "ब", m: "म", y: "य", r: "र", l: "ल", v: "व",
  ś: "श", ṣ: "ष", s: "स", h: "ह",
  // ISO 15919 uses ḷ for ळ, but ḷ is vocalic ऌ here (IAST), so ळ is written ḻ.
  ḻ: "ळ",
};
const MISC = { ṃ: "ं", ṁ: "ं", ḥ: "ः", "m̐": "ँ", "'": "ऽ", "’": "ऽ", ʼ: "ऽ" };
const DIG = Object.fromEntries([..."0123456789"].map((d, i) => [d, "०१२३४५६७८९"[i]]));
const VIRAMA = "्";
const IAST_CHARS = new Set("aāiīuūṛṝḷḹeoṃṁḥkgṅcjñṭḍṇtdnpbmyrlḻvśṣsh");
const DIACRITICS = new Set("āīūṛṝḷḹṃṁḥśṣṭḍṇṅḻ");
const LINE_THRESHOLD = 0.5;
const UNASPIRATED_STOPS = new Set("kgcjṭḍtdpb");
// The next five rules mirror tools/iast_codec.py.
const URL_OR_EMAIL = /:\/\/|@|^www\.|[A-Za-z0-9-]\.[A-Za-z]{2,}(?:[/?#]|:\d|[.,;:)\]"']*$)/;
const JOINER_BETWEEN_LETTERS = /(?<=[\p{L}\u0310])([-/])(?=\p{L})/u;
const NOT_SANSKRIT = [
  /[aāiīuūṛṝḷḹeo](?=[aāiīuūṛṝḷḹeo])(?<!a(?=[iu]))/u, // vowel hiatus
  /[kgṅcjñṭḍṇtdnpbmylḻvśṣsh][kgṅcjñṭḍṇtdnpbmyrlḻvśṣsh](?!\p{L})/u, // final cluster
  /(?<=\p{L})(?<![eoā])['’]\p{L}/u, // English contraction, not avagraha
];
// Quotes around a word or phrase, which must not be read as avagraha.
const PAIRED_QUOTES = /(?<!\p{L})(['‘])(?=[^\s'‘’])((?:[^'‘’\n]|(?<=\p{L})['’](?=\p{L}))*?)(?<!\s)(['’])(?!\p{L})/gu;
const ENGLISH_WORDS = new Set("the and or of is in it to at as an on by be are not but his her has had its this that said see mail email page self".split(" "));

const CON_KEYS = Object.keys(CON).sort((a, b) => b.length - a.length);
const VOW_KEYS = Object.keys(VOW).sort((a, b) => b.length - a.length);

// ISO 15919 colon that only keeps two letters apart: a:i is अइ (ai is ऐ), k:h is क्ह (kh is ख), |:| is ।। (|| is ॥).
function isSeparatorColon(s, i) {
  const prev = s[i - 1], next = s[i + 1];
  return s[i] === ":" && ((prev === "a" && (next === "i" || next === "u")) || (UNASPIRATED_STOPS.has(prev) && next === "h") || (prev === "|" && next === "|"));
}

export function wordToDevanagari(word) {
  const s = word.normalize("NFC").toLowerCase();
  const out = [];
  let i = 0, prevCon = false;
  while (i < s.length) {
    const c = s[i];
    if (c === "|" || c === "/") {
      let j = i;
      while (j < s.length && (s[j] === "|" || s[j] === "/")) j++;
      if (prevCon) out.push(VIRAMA);
      out.push(j - i >= 2 ? "॥" : "।");
      prevCon = false; i = j; continue;
    }
    if (c === "-") { i++; continue; }
    if (isSeparatorColon(s, i)) { i++; continue; }
    // m̐ must win over the consonant m
    const con = s.startsWith("m̐", i) ? undefined : CON_KEYS.find((k) => s.startsWith(k, i));
    if (con) {
      if (prevCon) out.push(VIRAMA);
      out.push(CON[con]); prevCon = true; i += con.length; continue;
    }
    const vow = VOW_KEYS.find((k) => s.startsWith(k, i));
    if (vow) { out.push(prevCon ? MAT[vow] : VOW[vow]); prevCon = false; i += vow.length; continue; }
    if (prevCon) { out.push(VIRAMA); prevCon = false; }
    const mark = s.startsWith("m̐", i) ? "m̐" : c;
    out.push(MISC[mark] ?? DIG[c] ?? c);
    i += mark.length;
  }
  if (prevCon) out.push(VIRAMA);
  return out.join("");
}

const letters = (w) => [...w.toLowerCase()].filter((c) => /\p{L}/u.test(c));
const isIastWord = (w) => { const l = letters(w); return l.length > 0 && l.every((c) => IAST_CHARS.has(c)); };

function looksSanskrit(word) {
  const lower = word.toLowerCase();
  const bare = [...lower].filter((c, i) => c !== "\u0310" && !isSeparatorColon(lower, i)).join("");
  return !URL_OR_EMAIL.test(word)
    && !NOT_SANSKRIT.some((rule) => rule.test(bare))
    && !(bare.match(/\p{L}+/gu) ?? []).some((run) => ENGLISH_WORDS.has(run));
}

const hasDiacritic = (w) => isIastWord(w) && looksSanskrit(w) && [...w.toLowerCase()].some((c) => DIACRITICS.has(c));

// '-' and '/' between letters are punctuation, not a compound separator or danda.
const convertWord = (w) => w.split(JOINER_BETWEEN_LETTERS).map((p, i) => (i % 2 ? p : wordToDevanagari(p))).join("");

function convertLine(line) {
  // paired quotes become separators, like whitespace
  const parts = line.replace(PAIRED_QUOTES, "\0$1\0$2\0$3\0").split(/(\s+|\0.\0)/);
  const words = parts.filter((p, i) => i % 2 === 0 && p);
  if (!words.length) return line;
  const marked = words.filter(hasDiacritic).length / words.length;
  if (marked === 0) return line;
  const lineMode = marked >= LINE_THRESHOLD;
  return parts.map((p, i) => {
    if (i % 2) return p.replaceAll("\0", "");
    const bare = lineMode && (isIastWord(p) ? looksSanskrit(p) : !letters(p).length && !URL_OR_EMAIL.test(p));
    return hasDiacritic(p) || bare ? convertWord(p) : p;
  }).join("");
}

export function toDevanagariText(text) {
  return text.normalize("NFC").split("\n").map(convertLine).join("\n");
}

const CONS = { क: "k", ख: "kh", ग: "g", घ: "gh", ङ: "ṅ", च: "c", छ: "ch", ज: "j", झ: "jh", ञ: "ñ", ट: "ṭ", ठ: "ṭh", ड: "ḍ", ढ: "ḍh", ण: "ṇ", त: "t", थ: "th", द: "d", ध: "dh", न: "n", प: "p", फ: "ph", ब: "b", भ: "bh", म: "m", य: "y", र: "r", ल: "l", व: "v", श: "ś", ष: "ṣ", स: "s", ह: "h", ळ: "ḻ" };
const IV = { अ: "a", आ: "ā", इ: "i", ई: "ī", उ: "u", ऊ: "ū", ऋ: "ṛ", ॠ: "ṝ", ऌ: "ḷ", ॡ: "ḹ", ए: "e", ऐ: "ai", ओ: "o", औ: "au" };
const MATRA = { "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "ṛ", "ॄ": "ṝ", "ॢ": "ḷ", "ॣ": "ḹ", "े": "e", "ै": "ai", "ो": "o", "ौ": "au" };
const OTHER = { ...IV, ...MATRA, "ं": "ṃ", "ः": "ḥ", "ँ": "m̐", "ऽ": "'", "।": "|", "॥": "||", [VIRAMA]: "" };
const DEVA_DIG = Object.fromEntries([..."०१२३४५६७८९"].map((d, i) => [d, String(i)]));

const UNASPIRATED = new Set("कगचजटडतदपब");

// Whether IAST needs a colon before s[i] so it is not read as ऐ, औ, an aspirate or ॥ (ISO 15919).
function needsColon(s, i) {
  const c = s[i], prev = s[i - 1] ?? "";
  // the vowel before is अ or a consonant's inherent a
  if (c === "इ" || c === "उ") return prev === "अ" || prev in CONS;
  if (c === "।") return prev === "।";
  return c === "ह" && prev === "्" && UNASPIRATED.has(s[i - 2]);
}

export function devanagariToIast(text) {
  const s = text.normalize("NFC");
  const out = [], starts = [];
  let pos = 0;
  for (let i = 0; i < s.length; i++) {
    const c = s[i];
    starts.push(pos);
    let x;
    if (c in CONS) {
      const nxt = s[i + 1] ?? "";
      x = CONS[c] + (nxt === VIRAMA || nxt in MATRA ? "" : "a");
    } else x = OTHER[c] ?? DEVA_DIG[c] ?? c;
    if (needsColon(s, i)) x = ":" + x;
    out.push(x);
    pos += x.length;
  }
  starts.push(pos);
  return { text: out.join(""), starts };
}

export function iastPieces(devaPieces) {
  const { text, starts } = devanagariToIast(devaPieces.join(""));
  let at = 0;
  return devaPieces.map((p) => { const a = starts[at]; at += p.length; return text.slice(a, starts[at]); });
}
