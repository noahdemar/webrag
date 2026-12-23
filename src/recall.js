// Second look for names the model already found elsewhere. It scores each mention
// on its own, so the same company can pass in one sentence and just miss in the
// next. A name seen once is then looked up everywhere, by the linker's own key
// (case, punctuation, spacing and legal form ignored).
import { analyse } from "./link.js";

const WORD = /[\p{L}\p{N}]+(?:['’][\p{L}]+)?/gu, MAX_WORDS = 7;
const LEGAL = /^[,\s]*(?:Inc|Corp|Co|LLC|LLP|Ltd|Limited|PLC|GmbH|AG|S\.?A|N\.?V|B\.?V)\b\.?/i;
const ABBREV = /\b(?:Inc|Corp|Co|Ltd)$/i;

export class NameBook {
  constructor() { this.keys = new Map(); this.heads = new Set(); }        // key -> {label, n}; first letters, to skip fast
  /** Remember a confident name. Short or lower-case ones are too ambiguous to look up. */
  add(text, label, score = 1) {
    if (score < 0.5 || !/^\P{L}*\p{Lu}/u.test(text)) return;
    const { key } = analyse(text, label);
    if (key.length < 5) return;
    const e = this.keys.get(key);
    this.heads.add(key.slice(0, 3));
    if (!e) this.keys.set(key, { label, n: 1 });
    else if (e.label === label) e.n++;
    else if (--e.n <= 0) this.keys.set(key, { label, n: 1 });      // majority label wins
  }
  /** Known names in `text` outside the `taken` [start,end) spans. */
  find(text, taken = []) {
    const w = [...text.matchAll(WORD)].map((m) => [m[0], m.index, m.index + m[0].length]), out = [];
    for (let i = 0; i < w.length; i++) {
      if (!/^[\p{Lu}\p{N}]/u.test(w[i][0])) continue;
      if (w[i][0].length > 2 && /^[A-Za-z0-9]{3}/.test(w[i][0]) && !this.heads.has(w[i][0].slice(0, 3).toLowerCase())) continue;
      for (let k = Math.min(MAX_WORDS, w.length - i); k > 0; k--) {
        const a = w[i][1]; let b = w[i + k - 1][2];
        if (b - a > 80 || /[.;:!?]\s|\n/.test(text.slice(a, b))) continue;      // not across sentences
        const hit = this.keys.get(analyse(text.slice(a, b), "").key);
        if (!hit) continue;
        if (hit.label === "organization") {
          b += text.slice(b, b + 20).match(LEGAL)?.[0].length || 0;
          if (text[b] === "." && ABBREV.test(text.slice(a, b))) b++;
        }
        if (!taken.some(([s, e]) => s < b && a < e)) out.push({ start: a, end: b, label: hit.label, score: 0.5, how: "known name" });
        while (i + 1 < w.length && w[i + 1][1] < b) i++;
        break;
      }
    }
    return out;
  }
}
