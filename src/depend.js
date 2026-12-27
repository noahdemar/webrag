// Which rules and formulas rely on which others. Two steps:
//   outline()  per page, in the page workers: section numbers, equation numbers, "where"
//              clauses, sentences that carry on from the rule before them
//   connect()  per document, when someone looks: joins those with citations ("subject to
//              Section 4.2", "using Eq. 3"), defined terms, formula variables and named
//              results ("the Late Fee is calculated as …")
// Like dense.js it only reads what is written, so every link can say why it is there.

// ---------- per page ----------
const KEYWORD = String.raw`(?:Article|Section|Clause|Part|Rule|Sec\.|§)`;
const NUMBER = new RegExp(String.raw`^\W{0,2}(${KEYWORD}\s*)?(\d{1,3}(?:\.\d{1,3})*|(?<=${KEYWORD}\s*)[IVXLC]+)(?:[.):]|(?=\s)|$)(?=\s*(\S?))`, "i");
const SUB = /^\W{0,2}\(([a-z]{1,4}|\d{1,2})\)\s/i;
const EQ_AFTER = /^\s*[.,;]?\s*\((\d{1,3}(?:\.\d{1,3})*[a-z]?)\)(?=\s|[.,;]|$)/;
const CARRIES_ON = /^\W*(?:Such\b|The foregoing\b|Th(?:is|at|ese|ose) (?:amounts?|fees?|limits?|obligations?|requirements?|rules?|restrictions?|periods?|rates?|payments?|notices?|rights?|provisions?|exceptions?|conditions?)\b|Otherwise\b|In (?:that|such|either|each) (?:case|event)\b|If (?:not|so)\b|Failing (?:this|that|which)\b|Failure to do so\b|Any such\b|Thereafter\b)/;
const WHERE = /^[\s,;.]*(?:\(\d[\d.]*[a-z]?\)[\s,;.]*)?(?:where|here|in which|with)\b[\s,:]*/i;
const SYM = String.raw`\\?[\p{L}∆∇][\p{L}\p{M}\d]{0,11}(?:[_^][{(]?[\p{L}\d,+\-]+[)}]?|['′*])*`;
const THING = String.raw`${SYM}|\p{Lu}[\p{L} ]{2,40}?`;
const MEANING = new RegExp(String.raw`(?:^|[,;]\s*(?:and\s+)?|\band\s+)(${THING})\s+(?:is|are|denotes?|represents?|stands for|refers to)\s+((?:(?!\s+and\s+(?:${THING})\s+(?:is|are|denotes?|represents?)\s)[^,;.]){3,120})`, "gu");

/** passages, findDense() items (which it annotates: sub, eq, where, follows)
 *  -> sections [{at: items before it, id, sure, passage, start, end, title}] */
export function outline(passages, items) {
  const sections = [], first = passages.map(() => 0); let k = 0;
  passages.forEach((p, pi) => { while (k < items.length && items[k].passage < pi) k++; first[pi] = k; });
  passages.forEach((p, pi) => {
    if (p.label === "Table" || p.label === "Page-Header" || p.label === "Page-Footer" || p.label === "Table-Of-Contents" || p.label === "Footnote") return;
    const m = p.text.match(NUMBER);
    if (!m || (!m[1] && !/[\p{L}"“]/u.test(m[3]))) return;             // "3.5 %", a bare number
    const header = p.label === "Section-Header" || p.label === "Title", dotted = m[2].includes(".");
    if (!header && !m[1] && !dotted && !/[.):]/.test(p.text[m.index + m[0].length - 1] || "")) return;      // "45 days after …"
    if (m[1] && !header && /^\s*(?:of|and|or|to|above|below|shall|is|are|does|applies)\b/.test(p.text.slice(m[0].length))) return;    // a sentence about a section
    const title = p.text.slice(0, 90).split(/(?<=\p{L}{3})[.:]\s/u)[0];
    sections.push({ at: first[pi], id: m[2].toUpperCase(), sure: header || !!m[1] || dotted, passage: pi, start: 0, end: title.length, title });
  });
  items.forEach((d, i) => {
    const text = passages[d.passage].text, next = passages[d.passage + 1]?.text || "", prev = items[i - 1];
    const sub = d.kind === "rule" && d.text.match(SUB); if (sub) d.sub = sub[1].toLowerCase();
    if (d.kind === "formula") {
      const after = text.slice(d.end, d.end + 400), rest = after.trim() ? after : next.slice(0, 400), before = text.slice(Math.max(0, d.start - 12), d.start);
      const eq = d.text.match(/\s\((\d{1,3}(?:\.\d{1,3})*[a-z]?)\)[.,;]?$/)?.[1] || (d.type === "display" || !after.trim() ? after.match(EQ_AFTER)?.[1] || (after.trim() ? null : next.match(EQ_AFTER)?.[1]) : null) || (d.type === "display" ? before.match(/^\s*\((\d{1,3}(?:\.\d{1,3})*)\)\s*$/)?.[1] : null);
      if (eq) d.eq = eq;
      const w = rest.match(WHERE) || (EQ_AFTER.test(rest) && next.match(WHERE));
      if (w) {
        const from = rest.match(WHERE) ? rest.slice(w[0].length) : next.slice(w[0].length, 400), said = from.split(/\.\s+(?=\p{Lu})/u)[0];
        const list = [...said.matchAll(MEANING)].map((x) => [x[1].trim(), x[2].trim()]);
        if (list.length) d.where = list;
      } else {                                                   // "…, where D is the demand and S the cost:" just above it
        const lead = (text.slice(0, d.start).trim() ? text.slice(0, d.start) : passages[d.passage - 1]?.text || "").slice(-400).match(/\bwhere\s+([^.;]*):\s*$/i);
        const list = lead ? [...lead[1].matchAll(MEANING)].map((x) => [x[1].trim(), x[2].trim()]) : [];
        if (list.length) d.where = list;
      }
    } else if (d.kind === "rule" && prev?.kind === "rule" && CARRIES_ON.test(d.text)
      && (prev.passage === d.passage ? !text.slice(prev.end, d.start).trim() : prev.passage === d.passage - 1 && !passages[prev.passage].text.slice(prev.end).trim())) d.follows = true;
  });
  return sections;
}

// ---------- per document ----------
const IDS = String.raw`(?:\d{1,3}(?:\.\d{1,3})*[a-z]?|\(\d{1,3}(?:\.\d{1,3})*[a-z]?\)|[IVXLC]+\b|\([a-z]{1,4}\))(?:\([a-z0-9]{1,4}\))*`;
const CITE = new RegExp(String.raw`(\b(?:Sections?|Secs?\.|Clauses?|Articles?|Paragraphs?|Subsections?|Subparagraphs?|Eqs?\.|Equations?|Formulas?|Formulae)|§§?)\s*(${IDS}(?:\s*(?:,|and|or|to|through|[–-]|&|,\s*(?:and|or))\s*${IDS})*)`, "g");
const OUTSIDE_AFTER = /^\s*(?:,?\s*(?:of|under|in)\s+(?:the\s+|that\s+)?(?:(?:[\p{Lu}\d][\p{L}\d.&'’-]*|of|and|for)\s+){0,8}(?:Act|Code|Regulations?|Directive|Constitution|Statutes?|Treaty|Convention|Law|Rules|Ordinance)\b|,?\s*of\s+(?:the\s+)?(?:\p{Lu}[\p{L}-]+\s+){1,5}Agreement\b|\s*(?:U\.?S\.?C|C\.?F\.?R)\b)/u;
const OUTSIDE_BEFORE = /(?:U\.?\s?S\.?\s?C\.?(?:\s?A\.?)?|C\.?\s?F\.?\s?R\.?|Code|Act|Stat\.|Regulations?)[\s,]*(?:Ann\.\s*)?$/;
const HOW = [[/notwithstanding(?:\W+\w+){0,6}\W*$/i, "overrides"], [/(?:except|other than|unless|excluding)(?:\W+\w+){0,7}\W*$/i, "exception in"], [/subject to(?:\W+\w+){0,5}\W*$/i, "subject to"],
  [/(?:defined|definition|meaning)(?:\W+\w+){0,4}\W*$/i, "defined in"], [/(?:calculated|computed|determined|derived|obtained|using|combining|substituting|given by|from)(?:\W+\w+){0,5}\W*$/i, "calculated with"],
  [/(?:accordance with|pursuant to|under|set forth in|provided (?:in|for in|by)|specified in|described in|required by|comply with)(?:\W+\w+){0,4}\W*$/i, "follows"]];
const DEFINES = /^(?:\\?:?=|:=|≡|←|≈|\\(?:approx|equiv|leftarrow))$/;
const REL = /:=|<=|>=|[=≤≥≈∝≡≠∈←]|\\(?:leq?|geq?|approx|propto|equiv|neq?|in|sim|leftarrow)(?![a-z])/;
const SYMS = new RegExp(SYM, "gu");
const NOT_SYM = /^(?:e|i|j|k|t|d|sqrt|max|min|exp|log|ln|sin|cos|tan|sum|prod|softmax|sigmoid|abs|floor|ceil|argmax|argmin|var|std|mean|avg|round|if|and|or|for|where|the|of|is|frac|cdot|times|left|right|text|mathrm|otherwise)$/i;
const NAMED = /^\W*(?:(?:The|Each|Any|An?)\s+)?(\p{L}[\p{L} -]{2,50}?)\s+(?:is|are|shall be|will be)\s+(?:calculated|computed|determined|given)\s+(?:as|by|using|from)\b/u;
const IN_BRACKETS = /\((?:(?:the|each|an?|any|collectively|hereinafter|together|individually|such)\b[^"“”()]{0,40})?["“]([^"”]{2,50})["”]\s*\)/g;

const symbol = (s) => s.normalize("NFC").replace(/[\\{}() ]/g, "").replace(/[*]$/, "");
const stem = (w) => { w = w.toLowerCase().replace(/['’]s$/, ""); return w.length > 4 && /ies$/.test(w) ? w.slice(0, -3) + "y" : w.length > 3 && /[^s]s$/.test(w) ? w.slice(0, -1) : w; };
const wordsOf = (s) => [...s.matchAll(/[\p{L}\d][\p{L}\d]*(?:['’]s\b)?/gu)].map((m) => ({ w: stem(m[0]), cap: /^\p{Lu}/u.test(m[0]), at: m.index }));

/** PDF text often comes with subscripts and accents set apart: "m ̂ t" is m̂t. */
const tidy = (s) => s.replace(/\s+(?=\p{M})/gu, "").replace(/(?<![\p{L}\p{M}\d\\])(\p{L}\p{M}*) (?=(?!x)[\p{L}\d](?![\p{L}\p{M}\d]))/gu, "$1");

/** What one item gives a name to and what it mentions; kept, as text never changes. */
const read = new WeakMap();
function facts(d) {
  let f = read.get(d); if (f) return f;
  f = { gives: [], syms: [], words: wordsOf(d.text), cites: [] };
  if (d.kind === "formula") {
    const text = tidy(d.text).replace(/\s\(\d{1,3}(?:\.\d{1,3})*[a-z]?\)[.,;]?$/, ""), rel = text.match(REL), own = new Set();
    const lhs = rel ? text.slice(0, rel.index).trim().replace(/^(?:where|with|let|and|set|here|then|so)\s+/i, "") : "", rhs = rel ? text.slice(rel.index + rel[0].length) : text;
    if (rel && DEFINES.test(rel[0])) {
      const one = lhs.match(new RegExp(String.raw`^\W{0,2}(${SYM})\s?(?:\(([^)]*)\)?)?\W{0,2}$`, "u"));
      if (one && !NOT_SYM.test(one[1])) {
        f.gives.push({ sym: symbol(one[1]) }); own.add(symbol(one[1]));
        for (const m of (one[2] || "").matchAll(SYMS)) own.add(symbol(m[0]));                // f(x): x is a stand-in
        if (/^\p{Lu}\p{L}{3,}$/u.test(one[1])) f.gives.push({ term: one[1], how: "calculated with" });
      } else if (/^\p{L}[\p{L}-]*(?: [\p{L}-]+){1,5}$/u.test(lhs) && /\p{L}{3}/u.test(lhs)) f.gives.push({ term: lhs, any: true, how: "calculated with" });
    }
    for (const m of rhs.matchAll(SYMS)) { const s = symbol(m[0]); if (!NOT_SYM.test(s) && !own.has(s)) f.syms.push(s); }
  } else if (d.kind === "rule") {
    if (d.type === "definition" && d.subject) for (const t of d.subject.split(/["”]?\s+(?:or|and)\s+["“]/)) f.gives.push({ term: t.trim(), any: !/\p{Lu}/u.test(t), how: "uses the term" });
    const n = d.text.match(NAMED); if (n && d.type !== "definition") f.gives.push({ term: n[1], any: /\s/.test(n[1]), how: "calculated with" });
    for (const m of d.text.matchAll(IN_BRACKETS)) f.gives.push({ term: m[1], label: true, how: "uses the term" });
  }
  if (d.kind === "rule" || d.kind === "formula") for (const m of (d.context || d.text).matchAll(CITE)) {
    const s = d.context || d.text, before = s.slice(Math.max(0, m.index - 70), m.index), after = s.slice(m.index + m[0].length, m.index + m[0].length + 90);
    if (OUTSIDE_AFTER.test(after) || (/§|^Sec/i.test(m[1]) && OUTSIDE_BEFORE.test(before))) continue;
    if (!before.trim().replace(/\W/g, "") && NUMBER.test(s) && /^(?:§|Sec|Art|Cl)/i.test(m[1])) continue;     // its own number
    const eq = /^(?:Eq|Form)/i.test(m[1]), how = HOW.find(([re]) => re.test(before))?.[1] || "refers to";
    const parts = [...m[2].matchAll(new RegExp(String.raw`(${IDS})(\s*(?:to|through|[–-])\s*(?=[\d(]))?`, "g"))]; let from = null;
    for (const p of parts) {
      const x = p[1].match(/^\(?([\dA-Za-z.]+)\)?((?:\([a-z0-9]{1,4}\))*)$/i); if (!x) continue;
      const onlySub = /^\([a-z]{1,4}\)/.test(p[1]) && !eq, id = x[1], sub = onlySub ? id.toLowerCase() : x[2].match(/\(([a-z0-9]+)\)/i)?.[1].toLowerCase();
      if (from !== null && /^\d+$/.test(id)) for (let v = from + 1; v < +id && v < from + 12; v++) f.cites.push({ eq, id: String(v), how });
      f.cites.push(onlySub ? { sub, how } : { eq, id: eq ? id : id.toUpperCase(), sub, how });
      from = p[2] && /^\d+$/.test(id) ? +id : null;
    }
  }
  read.set(d, f);
  return f;
}

const JUST_A_VALUE = /[=←≈]\s*[-–−]?[\d.,\s]+$/;       // "x = 0.2" further on is an example, not a definition
const REACH = 5;             // pages back a one-off symbol like "x" may have been given its meaning
/**
 * pages: [{page, dense, sections}] of one document.
 * -> {items: [{page, i, d, sec}], needs: [[{how, via, to: [item], at?: section, missing?}]], usedBy: [[{from, how, via}]]}
 */
export function connect(pages) {
  const items = [], sections = new Map(), syms = new Map(), terms = new Map(), eqs = new Map(), bySec = new Map();
  const put = (map, k, v) => { const l = map.get(k); l ? l.push(v) : map.set(k, [v]); };
  // sections run on across pages; a bare "5." only counts as the next section after 4
  let sec = null, top = 0;
  for (const p of [...pages].sort((a, b) => a.page - b.page)) {
    let s = 0; const list = p.sections || [];
    const enter = (upTo) => { for (; s < list.length && list[s].at <= upTo; s++) {
      const x = list[s], n = /^\d+$/.test(x.id) ? +x.id : null;
      if (!x.sure && sec !== null && n !== top + 1) continue;
      sec = x.id; if (/^\d/.test(x.id)) top = parseInt(x.id, 10);
      if (!sections.has(sec)) sections.set(sec, { ...x, page: p.page });
    } };
    p.dense.forEach((d, i) => { enter(i); items.push({ page: p.page, i, d, sec }); });
    enter(Infinity);
  }
  items.forEach((x, n) => {
    if (x.d.kind !== "rule" && x.d.kind !== "formula") return;
    if (x.sec) for (let id = x.sec; id; id = id.includes(".") ? id.slice(0, id.lastIndexOf(".")) : "") put(bySec, id, n);
    if (x.d.eq && !eqs.has(x.d.eq)) eqs.set(x.d.eq, n);
    for (const g of facts(x.d).gives) {
      if (g.sym) { put(syms, g.sym, n); continue; }
      const ws = wordsOf(g.term); if (!ws.length || ws.length > 7) continue;
      put(terms, ws[0].w, { ws: ws.map((w) => w.w), n, any: g.any, how: g.how, label: g.label, name: g.term, users: new Set() });
    }
  });
  // the definition in force: the closest one before, else the first after
  const inForce = (list, n, near) => { let best = null; for (const k of list) { if (k === n) continue; if (k < n) best = k; else { if (best === null && !(near && JUST_A_VALUE.test(items[k].d.text))) best = k; break; } }
    if (best === null || (near && (items[best].page > items[n].page || items[n].page - items[best].page > REACH) && !(best > n && items[best].page === items[n].page))) return null; return best; };

  const needs = items.map(() => []), found = [];
  const add = (n, e) => { const same = needs[n].find((x) => x.via === e.via && x.how === e.how); if (!same) needs[n].push(e); };
  items.forEach(({ d, sec: here }, n) => {
    if (d.kind !== "rule" && d.kind !== "formula") return;
    const f = facts(d);
    for (const c of f.cites) {
      if (c.eq) {
        const to = eqs.get(c.id);
        if (to !== undefined ? to !== n : true) add(n, { how: c.how, via: `Eq. ${c.id}`, to: to === undefined ? [] : [to], ...(to === undefined ? { missing: true } : {}) });
        continue;
      }
      const id = c.id || here; if (!id) continue;
      const all = (bySec.get(id) || []).filter((k) => k !== n), exact = c.sub ? all.filter((k) => items[k].d.sub === c.sub) : [], at = sections.get(id);
      const via = c.id ? `Section ${id}${exact.length ? `(${c.sub})` : ""}` : `(${c.sub})`;
      if (!c.id && !exact.length) continue;                      // "paragraph (b)" that can't be placed
      if (id === here && !exact.length) continue;                 // its own section
      if (!at && !all.length && sections.size < 2) continue;      // nothing here is numbered: "§ 141" is some other text's
      add(n, { how: c.how, via, to: exact.length ? exact : all, ...(at ? { at } : {}), ...(at || all.length ? {} : { missing: true }) });
    }
    if (d.follows) add(n, { how: "carries on from", via: "the rule before it", to: [n - 1] });
    for (const s of new Set(f.syms)) { const l = syms.get(s), to = l && inForce(l, n, s.length < 4); if (to !== undefined && to !== null) add(n, { how: "uses", via: s, to: [to] }); }
    // terms: the longest one starting at each word
    const ws = f.words;
    for (let i = 0; i < ws.length;) {
      const list = terms.get(ws[i].w); let hit = [];
      for (const t of list || []) {
        if (t.ws.length < (hit[0]?.ws.length || 0) || !t.ws.every((w, k) => ws[i + k]?.w === w)) continue;
        if (!t.any && !(t.ws.length > 1 ? ws[i].cap : ws[i].cap && i > 0)) continue;       // "Product" is the defined one, "product" is not
        hit = t.ws.length > (hit[0]?.ws.length || 0) ? [t] : [...hit, t];
      }
      if (hit.length) {
        const to = inForce(hit.map((t) => t.n), n, false), t = hit.find((x) => x.n === to);
        if (t && !hit.some((x) => x.n === n)) found.push([n, t]);
        i += hit[0].ws.length;
      } else i++;
    }
  });
  // "Buyer" is defined in brackets once and then used by every rule: that says nothing
  for (const [n, t] of found) t.users.add(n);
  const rules = items.filter((x) => x.d.kind === "rule").length;
  for (const [n, t] of found) if (!t.label || t.users.size <= Math.max(3, rules * 0.15)) add(n, { how: t.how, via: t.name, to: [t.n] });

  const usedBy = items.map(() => []);
  needs.forEach((l, n) => l.forEach((e) => e.to.forEach((k) => usedBy[k].push({ from: n, how: e.how, via: e.via }))));
  return { items, needs, usedBy };
}
