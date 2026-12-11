const VOW = { a: "अ", ā: "आ", i: "इ", ī: "ई", u: "उ", ū: "ऊ", ṛ: "ऋ", ṝ: "ॠ", ḷ: "ऌ", ḹ: "ॡ", e: "ए", ai: "ऐ", o: "ओ", au: "औ" };
const MAT = { a: "", ā: "ा", i: "ि", ī: "ी", u: "ु", ū: "ू", ṛ: "ृ", ṝ: "ॄ", ḷ: "ॢ", ḹ: "ॣ", e: "े", ai: "ै", o: "ो", au: "ौ" };
const CON = {
  kh: "ख", gh: "घ", ch: "छ", jh: "झ", ṭh: "ठ", ḍh: "ढ", th: "थ", dh: "ध", ph: "फ", bh: "भ",
  k: "क", g: "ग", ṅ: "ङ", c: "च", j: "ज", ñ: "ञ", ṭ: "ट", ḍ: "ड", ṇ: "ण",
  t: "त", d: "द", n: "न", p: "प", b: "ब", m: "म", y: "य", r: "र", l: "ल", v: "व",
  ś: "श", ṣ: "ष", s: "स", h: "ह",
};
const MISC = { ṃ: "ं", ṁ: "ं", ḥ: "ः", "'": "ऽ", "’": "ऽ", ʼ: "ऽ" };
const DIG = Object.fromEntries([..."0123456789"].map((d, i) => [d, "०१२३४५६७८९"[i]]));
const VIRAMA = "्";
const IAST_CHARS = new Set("aāiīuūṛṝḷḹeoṃṁḥkgṅcjñṭḍṇtdnpbmyrlvśṣsh");
const DIACRITICS = new Set("āīūṛṝḷḹṃṁḥśṣṭḍṇṅ");
const LINE_THRESHOLD = 0.5;

const CON_KEYS = Object.keys(CON).sort((a, b) => b.length - a.length);
const VOW_KEYS = Object.keys(VOW).sort((a, b) => b.length - a.length);

export function wordToDevanagari(word) {
  const s = word.normalize("NFC").toLowerCase();
  const out = [];
  let i = 0, prevCon = false;
  while (i < s.length) {
    const c = s[i];
    if (c === "|" || c === "/") {
      let j = i;
      while (j < s.length && (s[j] === "|" || s[j] === "/")) j++;
      out.push(j - i >= 2 ? "॥" : "।");
      prevCon = false; i = j; continue;
    }
    if (c === "-") { i++; continue; }
    const con = CON_KEYS.find((k) => s.startsWith(k, i));
    if (con) {
      if (prevCon) out.push(VIRAMA);
      out.push(CON[con]); prevCon = true; i += con.length; continue;
    }
    const vow = VOW_KEYS.find((k) => s.startsWith(k, i));
    if (vow) { out.push(prevCon ? MAT[vow] : VOW[vow]); prevCon = false; i += vow.length; continue; }
    if (prevCon) { out.push(VIRAMA); prevCon = false; }
    out.push(MISC[c] ?? DIG[c] ?? c);
    i++;
  }
  if (prevCon) out.push(VIRAMA);
  return out.join("");
}

const letters = (w) => [...w.toLowerCase()].filter((c) => /\p{L}/u.test(c));
const isIastWord = (w) => { const l = letters(w); return l.length > 0 && l.every((c) => IAST_CHARS.has(c)); };
const hasDiacritic = (w) => isIastWord(w) && [...w.toLowerCase()].some((c) => DIACRITICS.has(c));

function convertLine(line) {
  const parts = line.split(/(\s+)/);
  const words = parts.filter((p, i) => i % 2 === 0 && p);
  if (!words.length) return line;
  const marked = words.filter(hasDiacritic).length / words.length;
  if (marked === 0) return line;
  const lineMode = marked >= LINE_THRESHOLD;
  return parts.map((p, i) => {
    if (i % 2) return p;
    return hasDiacritic(p) || (lineMode && (isIastWord(p) || !letters(p).length)) ? wordToDevanagari(p) : p;
  }).join("");
}

export function toDevanagariText(text) {
  return text.normalize("NFC").split("\n").map(convertLine).join("\n");
}

const CONS = { क: "k", ख: "kh", ग: "g", घ: "gh", ङ: "ṅ", च: "c", छ: "ch", ज: "j", झ: "jh", ञ: "ñ", ट: "ṭ", ठ: "ṭh", ड: "ḍ", ढ: "ḍh", ण: "ṇ", त: "t", थ: "th", द: "d", ध: "dh", न: "n", प: "p", फ: "ph", ब: "b", भ: "bh", म: "m", य: "y", र: "r", ल: "l", व: "v", श: "ś", ष: "ṣ", स: "s", ह: "h", ळ: "ḷ" };
const IV = { अ: "a", आ: "ā", इ: "i", ई: "ī", उ: "u", ऊ: "ū", ऋ: "ṛ", ॠ: "ṝ", ऌ: "ḷ", ॡ: "ḹ", ए: "e", ऐ: "ai", ओ: "o", औ: "au" };
const MATRA = { "ा": "ā", "ि": "i", "ी": "ī", "ु": "u", "ू": "ū", "ृ": "ṛ", "ॄ": "ṝ", "ॢ": "ḷ", "ॣ": "ḹ", "े": "e", "ै": "ai", "ो": "o", "ौ": "au" };
const OTHER = { ...IV, ...MATRA, "ं": "ṃ", "ः": "ḥ", "ँ": "m̐", "ऽ": "'", "।": "|", "॥": "||", [VIRAMA]: "" };
const DEVA_DIG = Object.fromEntries([..."०१२३४५६७८९"].map((d, i) => [d, String(i)]));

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
