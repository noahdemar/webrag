// Tables found on pages: rows and columns (worked out by the page worker, see
// tableGrid in order_layout.js), shown as real tables, copied and saved as CSV.
//   grid = {rows: [[[text, columns it spans, [line, …]], …], …], title?}, lines counted within the block
import { gridByPlace } from "./order_layout.js";

const NUMBER = /^[^\p{L}\d]{0,3}\d[\d.,\s]*(?:[%*†‡°]|[kKmMbB]n?|\([^)]*\)|±.*)?[^\p{L}]{0,3}$|^[-–—]$/u;

/** How many leading rows are headings: those above the first row of figures. */
export function headRows(rows) {
  const figures = (r) => { const t = r.filter((c) => c[0]); return t.filter((c) => NUMBER.test(c[0])).length >= Math.max(1, t.length * 0.3); };
  const k = rows.slice(0, 4).findIndex(figures);
  return Math.min(rows.length - 1, k > 0 ? k : 1);
}

/** Columns that are mostly figures line up on the right. */
export function figureColumns(rows, head = headRows(rows)) {
  const seen = [], num = [];
  for (const r of rows.slice(head)) { let c = 0; for (const [t, span] of r) { if (t) { seen[c] = (seen[c] || 0) + 1; if (NUMBER.test(t)) num[c] = (num[c] || 0) + 1; } c += span; } }
  return seen.map((n, c) => (num[c] || 0) >= 0.6 * n);
}

/** Spanning cells keep their text in the first column they cover. */
const flat = (rows) => rows.map((r) => r.flatMap(([t, span]) => [t, ...Array(span - 1).fill("")]));
export const toCsv = ({ rows }) => flat(rows).map((r) => r.map((t) => (/[",\n\r]/.test(t) ? `"${t.replace(/"/g, '""')}"` : t)).join(",")).join("\r\n") + "\r\n";
export const toTsv = ({ rows }) => flat(rows).map((r) => r.map((t) => t.replace(/\s+/g, " ")).join("\t")).join("\n");

const TITLE = /^\W*(?:table|tab\.|exhibit|schedule)\s*[\dIVXA-Z]/i, FIGURE = /^\W*fig(?:ure|\.)/i;

/** Layout sometimes calls a diagram, an author list or specks a table: those aren't worth showing. */
function worthShowing({ rows }) {
  const cells = rows.flat().map((c) => c[0]).filter(Boolean), good = cells.filter((t) => /[\p{L}\d]/u.test(t));
  const columns = new Set(rows.flatMap((r) => { let c = 0; return r.map(([t, span]) => { const at = c; c += span; return t ? at : -1; }).filter((x) => x >= 0); }));
  return rows.length > 1 && columns.size > 1 && good.length >= 4 && good.length >= 0.7 * cells.length && cells.filter((t) => /@/.test(t)).length < 2;
}

/** The caption beside block i: the one that names a table, whichever side it is on. */
function captionOf(texts, blocks, i) {
  const run = (step) => {                                  // a caption can be cut into several blocks
    const parts = [];
    for (let k = i + step; k >= 0 && k < blocks.length && parts.length < 4 && (blocks[k].label === "Caption" || !parts.length); k += step) { step < 0 ? parts.unshift(texts[k]) : parts.push(texts[k]); if (TITLE.test(texts[k]) && step < 0) break; if (blocks[k].label !== "Caption") break; }
    return parts.join(" ");
  };
  const near = [run(-1), run(1)];
  return { title: near.find((t) => TITLE.test(t)) || "", figure: near.some((t) => FIGURE.test(t)) };
}

export class Tables {
  constructor(store) { this.store = store; this.byPage = new WeakMap(); }

  /** Tables of a page: [{fileId, page, rows, title, from, n}], their lines being from … from+n-1. */
  of(fileId, page) {
    const blocks = this.store.pageBlocks.get(`${fileId}:${page}`);
    if (!blocks) return [];
    let out = this.byPage.get(blocks);
    if (out) return out;
    out = [];
    const line = this.store.pageDocIdxs(fileId, page).map((d) => this.store.docs[d]);
    let from = 0;
    const texts = blocks.map((b) => { const t = line.slice(from, from + b.n).map((l) => l.text).join(" "); from += b.n; return t; });
    from = 0;
    blocks.forEach((b, i) => {
      if (b.label === "Table" && b.n > 1) {
        // documents read before grids were kept: work it out from positions
        const ls = line.slice(from, from + b.n), g = b.table || (ls.length && ls.every((l) => l.box) ? gridByPlace(Float32Array.from(ls.flatMap((l) => l.box)), ls.map((l) => l.text)) : null);
        const cap = captionOf(texts, blocks, i), own = g?.title && (TITLE.test(g.title) || g.title.length < 60 && !/=/.test(g.title)) ? g.title : "";
        if (g && worthShowing(g) && (cap.title || own || !cap.figure)) out.push({ fileId, page, rows: g.rows, title: cap.title || own, from, n: b.n });
      }
      from += b.n;
    });
    this.byPage.set(blocks, out);
    return out;
  }

  /** The table a stored line is part of, if any. */
  at(doc) { return this.of(doc.fileId, doc.page).find((t) => doc.lineIdx >= t.from && doc.lineIdx < t.from + t.n) || null; }

  *all() {
    for (const f of this.store.files.values()) for (let p = 0; p < (f.pageCount || 0); p++) yield* this.of(f.id, p);
  }
}

/** Text with [[from, to], …] marked. */
export function marked(text, ranges) {
  const out = []; let at = 0;
  for (const [a, b] of [...ranges].sort((x, y) => x[0] - y[0])) {
    if (b <= a || a < at) continue;
    const m = document.createElement("mark"); m.textContent = text.slice(a, b);
    out.push(text.slice(at, a), m); at = b;
  }
  return [...out, text.slice(at)];
}

/** A table as DOM. rows: which to show below the headings (all by default); mark(line, text) -> ranges to mark. */
export function tableView(t, { rows = null, mark = null, lineText = null } = {}) {
  const head = headRows(t.rows), right = figureColumns(t.rows, head);
  const box = document.createElement("div"), el = document.createElement("table"), top = document.createElement("thead"), body = document.createElement("tbody");
  box.className = "tbl"; box.tabIndex = 0; box.setAttribute("role", "region"); box.setAttribute("aria-label", t.title || "Table");
  const row = (r, tag) => {
    const tr = document.createElement("tr"); let c = 0;
    for (const [text, span, lines] of r) {
      const td = document.createElement(tag);
      if (span > 1) td.colSpan = span;
      if (right[c]) td.className = "fig";
      if (span > 1 && tag === "th") td.className = "over";
      const ranges = [];
      if (mark && lines) {
        let at = 0;                                      // a cell is several lines, one line, or part of one
        for (const k of lines) {
          const lt = lineText(t.from + k), whole = text.startsWith(lt, at), shift = whole ? -at : lt.indexOf(text);
          if (whole || shift >= 0) for (const [a, b] of mark(t.from + k)) { const x = Math.max(0, a - shift), y = Math.min(text.length, b - shift); if (y > x) ranges.push([x, y]); }
          if (whole) at += lt.length + 1;
        }
      }
      td.append(...marked(text, ranges)); tr.append(td); c += span;
    }
    return tr;
  };
  t.rows.slice(0, head).forEach((r) => top.append(row(r, "th")));
  (rows || t.rows.slice(head)).forEach((r) => body.append(row(r, "td")));
  el.append(top, body); box.append(el);
  return box;
}

/** Copy so it pastes as cells into a spreadsheet or document. */
export async function copyTable(t) {
  const el = tableView(t).firstChild;
  el.querySelectorAll("[class]").forEach((x) => x.removeAttribute("class"));
  const text = toTsv(t);
  try {
    await navigator.clipboard.write([new ClipboardItem({ "text/plain": new Blob([text], { type: "text/plain" }), "text/html": new Blob([el.outerHTML], { type: "text/html" }) })]);
  } catch { await navigator.clipboard.writeText(text); }
}
