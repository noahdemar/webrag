// Page -> the parts of its insights that need no model: paragraphs, typed
// patterns, rules/formulas. Runs inside the page workers.
import { buildPassages, toLineRanges } from "./passages.js";
import { findPatterns } from "./patterns.js";
import { findDense } from "./dense.js";
import { outline } from "./depend.js";

/** Drop blank lines (keeping block line counts right) so line numbers here match
 *  the ones the store uses. blocks: [{label, n, table?}] */
export function compact(lines, blocks) {
  const outL = [], outB = [];
  let li = 0;
  for (const b of blocks?.length ? blocks : [{ label: "Text", n: lines.length }]) {
    let n = 0; const at = [];
    for (let k = 0; k < b.n && li < lines.length; k++, li++) if (lines[li].text?.trim()) { outL.push(lines[li]); at[k] = n++; }
    const table = b.table && (n === b.n ? b.table : { ...b.table, rows: b.table.rows.map((r) => r.map(([t, span, ls]) => [t, span, ls.map((k) => at[k]).filter((k) => k !== undefined)])) });
    if (n) outB.push({ label: b.label, n, ...(table ? { table } : {}) });
  }
  for (; li < lines.length; li++) if (lines[li].text?.trim()) { outL.push(lines[li]); outB.push({ label: "Text", n: 1 }); }
  return { lines: outL, blocks: outB };
}

export function analysePage(lines, blocks) {
  const passages = buildPassages(lines, blocks);
  const patterns = passages.flatMap((p, pi) => findPatterns(p.text).map((e) => ({
    label: e.label, value: e.value, score: 1, text: p.text.slice(e.start, e.end), passage: pi, start: e.start, end: e.end, ranges: toLineRanges(p, e.start, e.end),
  })));
  const found = findDense(passages), place = ({ passage, start, end, ...d }) => ({ ...d, ranges: toLineRanges(passages[passage], start, end) });
  const sections = outline(passages, found).map(place);
  return { passages, patterns, dense: found.map(place), sections };
}

const words = (s) => s.split(/\s+/).length;

/** Group consecutive passages into model-sized chunks: context helps accuracy,
 *  and fewer, fuller rows waste less time re-reading the label prompt.
 *  -> [{text, parts:[[chunkStart, passageIdx, passageStart, length]]}] */
export function chunkPassages(passages, max = 180) {
  const out = [];
  let cur = null, n = 0;
  const flush = () => { if (cur) out.push(cur); cur = null; n = 0; };
  const add = (pi, a, text) => {
    const w = words(text);
    if (cur && n + w > max) flush();
    cur ||= { text: "", parts: [] };
    if (cur.text) cur.text += "\n";
    cur.parts.push([cur.text.length, pi, a, text.length]);
    cur.text += text; n += w;
  };
  passages.forEach((p, pi) => {
    if (!/\p{L}{2}/u.test(p.text)) return;             // bare numbers: patterns.js has those
    if (words(p.text) <= max) return add(pi, 0, p.text);
    // oversized paragraph: cut at the last sentence end (or space) that fits
    let a = 0;
    while (a < p.text.length) {
      const m = p.text.slice(a).match(new RegExp(`^\\s*(?:\\S+\\s*){1,${max}}`));
      if (!m) break;
      let b = a + m[0].length;
      if (b < p.text.length) { const s = p.text.slice(a, b).search(/[.!?;]\s+(?!.*[.!?;]\s)/s); if (s > (b - a) / 2) b = a + s + 2; }
      add(pi, a, p.text.slice(a, b));
      a = b;
    }
  });
  flush();
  return out;
}

/** Model spans on a chunk -> spans on passages; anything straddling two is dropped. */
export function unchunk(chunk, spans) {
  const out = [];
  for (const s of spans) {
    const part = chunk.parts.find(([c0, , , len]) => s.start >= c0 && s.end <= c0 + len);
    if (part) out.push({ ...s, passage: part[1], start: s.start - part[0] + part[2], end: s.end - part[0] + part[2] });
  }
  return out;
}
