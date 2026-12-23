// Finds the text worth reading first: rules, formulas and fact-heavy sentences.
// Purely linguistic cues over sentences, so it costs well under a millisecond a
// page and every hit can say why it was picked.
import { findPatterns } from "./patterns.js";

// ---------- sentences ----------
const ABBR = /(?:^|[\s("'“])(?:mr|mrs|ms|dr|prof|st|no|nos|sec|secs|art|fig|figs|eq|eqs|vs|etc|al|e\.g|i\.e|w\.r\.t|cf|ca|approx|vol|pp?|ch|dept|est|jan|feb|mar|apr|jun|jul|aug|sept?|oct|nov|dec|u\.s|u\.k|[A-Z])\.$/i;
const CO = /(?:^|\s)(?:inc|corp|co|ltd|llc|plc|jr|sr)\.$/i;
const STARTER = /^["“(]?(?:The|This|That|These|Those|It|If|In|On|At|A|An|Any|All|Each|Either|Neither|No|We|They|He|She|For|When|Where|Such|Buyer|Seller|Supplier|Notices?|As|By|To|Upon)\b/;

/** Passage text -> [[start, end], ...]. Tables split per line. */
export function sentences(text) {
  const out = [];
  let s = 0;
  const push = (e) => {
    let a = s, b = e;
    while (a < b && /\s/.test(text[a])) a++;
    while (b > a && /\s/.test(text[b - 1])) b--;
    if (b > a) out.push([a, b]);
    s = e;
  };
  for (const m of text.matchAll(/[.!?;][)"'”’\]]*\s+(?=[\p{Lu}\d"“(\[\\])|\n/gu)) {
    const e = m.index + m[0].length;
    if (m[0] !== "\n") {
      const head = text.slice(Math.max(s, m.index - 14), m.index + 1);
      if (ABBR.test(head)) continue;
      if (CO.test(head) && !STARTER.test(text.slice(e, e + 14))) continue;
      if (/^\s*\(?[\dA-Za-z]{1,3}\.$/.test(text.slice(s, m.index + 1))) continue;   // "1. Payment"
    }
    push(e);
  }
  push(text.length);
  return out;
}

// ---------- formulas ----------
const REL = /(?:[=≤≥≈∝≡≠∈←]|:=|<=|>=|\\(?:leq?|geq?|approx|propto|equiv|neq?|in|sim|leftarrow)(?![a-z]))/;
const FN = "sqrt|max|min|exp|log|ln|sin|cos|tan|sum|prod|softmax|sigmoid|abs|floor|ceil|argmax|argmin|var|std|mean|avg|round|if";
const MATHY = new RegExp(String.raw`^[("[{]*(?:-?[\d][\d.,]*%?|[$€£][\d.,]+|\p{L}|\p{L}{1,2}[\d_^'′][\w{}^,+\-']*|[^\s]*[\\_^√∑∏∫∂∇∞][^\s]*|[+\-–−*/×·÷=<>≤≥≈∝≡≠±∈←|^(){}\[\],]+|(?:${FN})\(?[^\s]*|\p{L}\([^\s]*)[)"\]}.,;:]*$`, "iu");
const OPS = /[+×·÷*/^√∑∏∫−–]|\s-\s|\\(?:frac|dfrac|cdot|times|sum|prod|int|sqrt|div|pm|exp|log)|_\{?\w|\b(?:sqrt|max|min|exp|log|softmax)\s?\(/g;
const NOT_MATH = /https?:|www\.|@|[?&]\w+=/;
const plainWords = (s) => (s.replace(/\\[a-zA-Z]+/g, " ").match(/\p{L}{3,}/gu) || []).filter((w) => !new RegExp(`^(?:${FN})$`, "i").test(w)).length;

/** Unbalanced brackets mean the recogniser lost its way: rank those lower. */
const garbled = (s) => (["()", "{}", "[]"].some(([a, b]) => s.split(a).length !== s.split(b).length) ? 0.25 : 0);

/** Formula spans inside one sentence/line: [{start,end,score,display}]. */
export function findFormulas(s) {
  const rel = s.match(REL);
  if (!rel || NOT_MATH.test(s)) return [];
  const words = plainWords(s), ops = (s.match(OPS) || []).length;
  // whole line is the formula: "Late Fee = Balance × 0.015 × (Days Late / 30)"
  const [lhs] = s.split(REL);
  if (ops >= 1 && words <= 9 && plainWords(lhs) <= 4 && !/[.!?]\s+\p{Lu}/u.test(s) && words / (ops + 1) <= 3)
    return [{ start: 0, end: s.length, score: Math.min(1, 0.7 + 0.08 * ops) - garbled(s), display: true }];
  // inline: grow outwards from each relation over math-looking tokens
  const toks = [...s.matchAll(/\S+/g)].map((m) => [m[0], m.index, m.index + m[0].length]);
  const out = [];
  for (let i = 0; i < toks.length; i++) {
    if (!REL.test(toks[i][0]) || (out.length && toks[i][1] < out[out.length - 1].end)) continue;
    let a = i, b = i;
    while (a > 0 && MATHY.test(toks[a - 1][0]) && !/[.;:]$/.test(toks[a - 1][0]) && !/^(?:a|i)$/i.test(toks[a - 1][0])) a--;
    while (b + 1 < toks.length && MATHY.test(toks[b + 1][0]) && !/^(?:a|i)$/i.test(toks[b + 1][0])) b++;
    const start = toks[a][1], end = toks[b][1] + toks[b][0].replace(/[.,;:]+$/, "").length;
    const t = s.slice(start, end), [l, ...r] = t.split(REL);
    if (!/[\p{L}\d]/u.test(l) || !/[\p{L}\d]/u.test(r.join(""))) continue;
    out.push({ start, end, score: Math.min(0.75, 0.5 + 0.08 * (t.match(OPS) || []).length) - garbled(t), display: false });
  }
  return out;
}

// ---------- rules ----------
const LIMIT = /\b(?:at (?:least|most)|no (?:more|less|fewer|later|earlier|greater) than|not (?:to )?exceed(?:ing)?|(?:less|greater|more|fewer) than(?: or equal to)?|exceeds?|in excess of|up to|(?:a )?(?:maximum|minimum) of|within|below|above|prior to|not? (?:later|sooner) than)\b(?=[^.;]{0,60}\d)/i;
const COND = /\b(?:if|unless|provided that|only (?:if|when)|in the event|subject to|except (?:when|where|that|as)|so long as|as long as|upon|until|whenever)\b/i;
const NEG = /\b(?:(?:shall|must|may|will|should|can) not|cannot|can't|mustn't|(?:is|are) (?:prohibited|forbidden|not (?:permitted|allowed))|(?:is|are) prohibited from|under no circumstances)\b|\bno \p{L}+ (?:shall|may|must)\b/iu;
const MUST = /\b(?:shall|must|(?:is|are) (?:required|obligated|obliged) to|agrees? to|undertakes? to|(?:is|are) responsible for|has to|have to|needs? to be)\b/i;
const MAY = /\b(?:may(?! (?:be|have|seem|appear|also|well|or|\d))(?= \p{Ll})|(?:is|are) (?:entitled|permitted|allowed) to|reserves? the right to|has the right to)\b/u;
const DEF = /^\W*(?:["“][^"”]{2,60}["”]|the term\b.{2,60}?|\p{Lu}[\p{L} -]{2,50}?)\s*(?:\([^)]*\)\s*)?(?:shall mean|means|refers to|is defined as|are defined as)\b/u;
const CALC = /\b(?:is|are) (?:calculated|computed|determined|given) (?:as|by|using|from)\b/i;
const HEDGE = /^\W*(?:we|i|our|it|this|one|you)\b/i;       // exposition, not a rule
const TYPE_BASE = { prohibition: 0.8, obligation: 0.75, definition: 0.85, permission: 0.6, condition: 0.6, limit: 0.6 };

/** One sentence -> null | {type, score, why:[...], subject, condition, limits:[...]} */
export function classifyRule(s, patterns = findPatterns(s)) {
  const words = s.split(/\s+/).length;
  if (words < 5 || words > 130) return null;
  const why = [];
  const neg = s.match(NEG), must = s.match(MUST), may = s.match(MAY), def = s.match(DEF), cond = s.match(COND), lim = s.match(LIMIT);
  let type = null, cue = null;
  if (def) { type = "definition"; cue = def; }
  else if (neg) { type = "prohibition"; cue = neg; }
  else if (must) { type = "obligation"; cue = must; }
  else if (may) { type = "permission"; cue = may; }
  else if (cond && (lim || patterns.length)) { type = "condition"; cue = cond; }
  else if (lim && patterns.some((p) => p.label !== "date")) { type = "limit"; cue = lim; }
  if (!type) return null;
  if (type === "definition") why.push("defines a term"); else why.push(`“${cue[0].toLowerCase().trim()}”`);
  let score = TYPE_BASE[type];
  if (HEDGE.test(s) && type !== "definition") score -= 0.35;
  if (/\?$/.test(s)) score -= 0.4;
  if (cond && type !== "condition") { score += 0.08; why.push(`condition: “${cond[0].toLowerCase()}”`); }
  if (lim && type !== "limit") { score += 0.08; why.push(`limit: “${lim[0].toLowerCase()}”`); }
  if (patterns.length) score += Math.min(0.09, 0.03 * patterns.length);
  if (score < 0.5) return null;
  const subject = type === "definition"
    ? (s.match(/["“]([^"”]+)["”]/)?.[1] || cue[0].replace(/\s*(?:shall mean|means|refers to|(?:is|are) defined as)$/i, ""))
    : s.slice(0, cue.index).split(/[,;:]\s/).pop().trim().slice(-80);
  let condition = null;
  if (cond) {
    const from = cond.index, rest = s.slice(from);
    condition = rest.split(from < 3 ? /,\s| then\b/ : /;\s|\.$/)[0].trim().slice(0, 200);
  }
  return {
    type, why, subject, condition, score: Math.min(1, +score.toFixed(2)),
    limits: patterns.filter((p) => ["money", "percent", "duration", "quantity", "date"].includes(p.label)).map((p) => p.value),
  };
}

// ---------- information density ----------
const COMMON = new Set(`the of and to a in is that for it as was with be by on not he i this are or his from at which but have an had they you were their one all we can her has there been if more when will would who so no what up out about into them then she him some could these two may first than do like any my now such make over our even most me state after also made many did must before back see through way where get much go well your know should down work year because come people just say each those take day good how long mr own too little use very great still men here old life both between under last never same us another think while house new used off right again world part might against place high every found came those hand always home however give number once water during away took united war until less put small does enough almost let few far head set better side four find present thing nothing got told light end going look asked later knew public early toward give group often important things feel seem felt second course within large nature being need given system several usually generally relationship friendly teams forward seeing other held enjoy party parties annual weather cold coffee meetings`.split(/\s+/));

/** 0–100: how much hard information a sentence packs per word. */
export function density(s, patterns, nEntities = 0) {
  const ws = s.match(/[\p{L}\p{N}][\p{L}\p{N}'’-]*/gu) || [];
  if (ws.length < 4) return 0;
  let rare = 0, names = 0, nums = 0;
  ws.forEach((w, i) => {
    if (/\d/.test(w)) nums++;
    else if (!COMMON.has(w.toLowerCase())) { rare++; if (i > 0 && /^\p{Lu}/u.test(w)) names++; }
  });
  const v = (0.45 * rare + 0.7 * names + 1.8 * nums + 1.6 * patterns.length + 1.2 * nEntities) / Math.pow(ws.length, 0.85);
  return Math.round(100 * (1 - Math.exp(-1.1 * v)));
}

/**
 * Passages -> dense items [{kind, type, passage, start, end, text, score, …}].
 *   kind: 'formula' | 'rule' | 'table' | 'fact'
 */
export function findDense(passages, { factMin = 68 } = {}) {
  const out = [];
  passages.forEach((p, pi) => {
    if (p.label === "Page-Header" || p.label === "Page-Footer" || p.label === "Table-Of-Contents") return;
    if (p.label === "Table") {
      const cells = p.text.split("\n");
      if (cells.length >= 4 && cells.filter((c) => /\d/.test(c)).length >= 2)
        out.push({ kind: "table", type: "table", passage: pi, start: 0, end: p.text.length, text: cells.join(" | "), score: 0.8, density: density(p.text, findPatterns(p.text)), why: [`${cells.length} cells`] });
      return;
    }
    for (const [a, b] of sentences(p.text)) {
      const s = p.text.slice(a, b), pats = findPatterns(s), d = density(s, pats);
      const fs = findFormulas(s);
      for (const f of fs) out.push({ kind: "formula", type: f.display ? "display" : "inline", passage: pi, start: a + f.start, end: a + f.end, text: s.slice(f.start, f.end), score: f.score, density: d, why: [f.display ? "standalone formula" : "inline formula"], context: f.display ? null : s });
      if (fs.some((f) => f.display)) continue;
      if (p.label === "Section-Header") continue;
      const r = classifyRule(s, pats);
      if (r) out.push({ kind: "rule", passage: pi, start: a, end: b, text: s, density: d, ...(CALC.test(s) ? { calc: true } : {}), ...r });
      else if (d >= factMin && !fs.length && s.split(/\s+/).length >= 6) out.push({ kind: "fact", type: "fact", passage: pi, start: a, end: b, text: s, score: d / 100, density: d, why: [`information density ${d}`] });
    }
  });
  return out;
}
