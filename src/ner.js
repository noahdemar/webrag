// Zero-shot entity recognition (GLiNER, token-level): text + label names in,
// character spans out. Pure input-building and decoding; ner.worker.js owns the
// ONNX session. Matches the reference Python implementation (see test/).
const ENT = 50368, SEP_TOK = 50369, CLS = 50281, SEP = 50282, PAD = 50283;
const WORD = /[\p{L}\p{N}_]+(?:[-_][\p{L}\p{N}_]+)*|\S/gu;

export function splitWords(text) {
  const out = [];
  for (const m of text.matchAll(WORD)) out.push([m[0], m.index, m.index + m[0].length]);
  return out;
}

/** Word -> token ids, memoised: documents repeat themselves a lot. */
export class WordTokenizer {
  constructor(tokenizer, max = 60000) { this.tk = tokenizer; this.max = max; this.cache = new Map(); }
  ids(word) {
    let v = this.cache.get(word);
    if (!v) {
      v = this.tk.encode(" " + word, { add_special_tokens: false }).ids;
      if (this.cache.size >= this.max) this.cache.clear();
      this.cache.set(word, v);
    }
    return v;
  }
}

/** One model row: [CLS] <<ENT>> label … <<SEP>> words… [SEP]. */
export function encodeRow(wt, text, labels) {
  const ids = [CLS], mask = [0];
  const put = (id, w = 0) => { ids.push(id); mask.push(w); };
  for (const l of labels) { put(ENT); for (const t of wt.ids(l)) put(t); }
  put(SEP_TOK);
  const words = splitWords(text);
  words.forEach(([w], i) => wt.ids(w).forEach((t, k) => put(t, k === 0 ? i + 1 : 0)));
  put(SEP);
  return { ids, mask, words };
}

/** Same, but positions rather than masks: where each label and word starts. */
const starts = (r) => {
  const w = [], l = [];
  r.ids.forEach((id, j) => { if (r.mask[j]) w.push(j); else if (id === ENT && w.length === 0) l.push(j); });
  return { w, l };
};

/** Pad rows into int64 tensors. Lengths are rounded up so WebGPU sees few
 *  distinct shapes (each new one costs some set-up). Word and label positions
 *  index the batch as one long token list. */
export function collate(rows, step = 1) {
  const up = (n) => Math.ceil(n / step) * step, n = rows.length;
  const L = up(Math.max(...rows.map((r) => r.ids.length))), W = up(Math.max(...rows.map((r) => r.words.length)));
  const at = rows.map(starts), C = at[0].l.length;
  const ids = new BigInt64Array(n * L).fill(BigInt(PAD)), att = new BigInt64Array(n * L);
  const wi = new BigInt64Array(n * W), li = new BigInt64Array(n * C);
  rows.forEach((r, i) => {
    r.ids.forEach((id, j) => { ids[i * L + j] = BigInt(id); att[i * L + j] = 1n; });
    at[i].w.forEach((j, k) => (wi[i * W + k] = BigInt(i * L + j)));
    at[i].l.forEach((j, k) => (li[i * C + k] = BigInt(i * L + j)));
  });
  return { ids, att, wi, li, lens: rows.map((r) => r.words.length), n, L, W, C };
}

const logit = (p) => Math.log(p / (1 - p));
const sigmoid = (x) => 1 / (1 + Math.exp(-x));

/** logits [B, W, C, 3] (start, end, inside) -> per row [{start,end,label,score}],
 *  best-scoring spans first claim, no overlaps. */
export function decodeSpans(logits, dims, rows, labels, threshold = 0.5) {
  const [, W, C] = dims, th = logit(threshold);
  return rows.map((row, b) => {
    const at = (w, c, k) => logits[((b * W + w) * C + c) * 3 + k];
    const cand = [], nw = row.words.length;
    for (let c = 0; c < labels.length; c++) {
      for (let s = 0; s < nw; s++) {
        const ls = at(s, c, 0);
        if (ls <= th) continue;
        let inside = Infinity;
        for (let e = s; e < nw; e++) {
          inside = Math.min(inside, at(e, c, 2));
          if (inside < th) break;           // spans can't cross a gap
          const le = at(e, c, 1);
          if (le > th) cand.push([s, e, c, Math.min(ls, le, inside)]);
        }
      }
    }
    cand.sort((a, b2) => b2[3] - a[3]);
    const used = new Uint8Array(nw), out = [];
    for (const [s, e, c, v] of cand) {
      let free = true;
      for (let i = s; i <= e && free; i++) free = !used[i];
      if (!free) continue;
      used.fill(1, s, e + 1);
      out.push({ start: row.words[s][1], end: row.words[e][2], label: labels[c], score: sigmoid(v) });
    }
    return out.sort((a, b2) => a.start - b2.start);
  });
}
