// Entity linking: decides which names, across every document, are the same thing.
//   Toys "R" Us, Inc. = ToysRUs = Toys are Us        (spelling, legal form, sound)
//   Consumer Product Safety Commission = CPSC        (acronym)
//   Geoffrey Whitman = Mr. Whitman                   (short form, same document)
//   Hasbro = Hasbr0                                  (OCR slip)
// Deterministic and explainable: each alias records why it was linked. Meant to
// be cautious — "Windows 11/12", "North/South Carolina" and two different
// Whitmans must stay apart — because a wrong merge is worse than a missed one.

const LEGAL = new Set("inc incorporated corp corporation co company companies llc llp lp ltd limited plc gmbh ag sa sas srl spa nv bv ab oy as kk pty pte".split(" "));
const TITLES = new Set("mr mrs ms miss mx dr prof professor sir dame lord lady rev hon judge justice president senator governor chairman ceo cfo capt captain col gen lt sgt".split(" "));
const GENERIC = new Set("the a an of and for in on at university college institute school department ministry office bank first national american united state states general international global royal new north south east west city county board committee council commission agency federal department group section party buyer seller supplier company agreement contract customer client vendor tenant landlord employee employer contractor".split(" "));
// roles and pronouns the model sometimes tags; never linked by short form
const SMALL = new Set(["of", "the", "and", "for", "in", "on", "at", "de", "la", "du", "von", "van", "&"]);
// words that sound like letters or digits: "toys are us" -> "toys r us"
const SOUND = { are: "r", you: "u", and: "n", see: "c", sea: "c", why: "y", bee: "b", tea: "t", ex: "x", to: "2", too: "2", two: "2", for: "4", four: "4", ate: "8", eight: "8", one: "1", three: "3", zero: "0" };

const fold = (s) => s.normalize("NFKD").replace(/\p{M}+/gu, "").replace(/ß/g, "ss").replace(/ł/gi, "l").replace(/ø/gi, "o").replace(/æ/gi, "ae").toLowerCase();

/** Everything we compare a name by. */
export function analyse(text, label) {
  let t = fold(text).replace(/[’‘`]/g, "'").replace(/'s\b/g, "").replace(/&/g, " and ").replace(/(?<=\b\p{L})\.(?=\p{L}\b|\s|$)/gu, "");
  t = t.replace(/[^\p{L}\p{N}]+/gu, " ").trim();
  let toks = t.split(" ").filter(Boolean);
  if (toks[0] === "the" && toks.length > 1) toks = toks.slice(1);
  if (label === "person") while (toks.length > 1 && TITLES.has(toks[0])) toks = toks.slice(1);
  let core = toks;
  if (label !== "person") while (core.length > 1 && LEGAL.has(core[core.length - 1])) core = core.slice(0, -1);
  const key = core.join("");
  const hasSound = core.length > 1 && core.some((w) => w.length === 1 || SOUND[w]);
  return {
    text, label, toks: core, key,
    // only names that actually contain a spoken letter get a sound key
    sound: core.length > 1 ? core.map((w) => SOUND[w] || w).join("") : key,
    hasSound,
    ocr: key.replace(/0/g, "o").replace(/[1|i]/g, "l").replace(/5/g, "s").replace(/8/g, "b").replace(/rn/g, "m").replace(/vv/g, "w").replace(/cl/g, "d"),
    digits: (key.match(/\d+/g) || []).join(","),
    acronym: /^[\p{Lu}\d&.]{2,8}$/u.test(text.trim()) && /\p{Lu}.*\p{Lu}/u.test(text) ? key : null,
    initials: core.length > 1 ? core.filter((w) => !SMALL.has(w)).map((w) => w[0]).join("") : null,
  };
}

// Names come back on every relink (each new page triggers one), so what is worked
// out about a name is kept: label -> text -> analyse()
const known = new Map(); let nKnown = 0;
function form(text, label) {
  let m = known.get(label); if (!m) known.set(label, (m = new Map()));
  let f = m.get(text);
  if (!f) {
    if (++nKnown > 300000) { known.clear(); known.set(label, (m = new Map())); nKnown = 1; }
    m.set(text, (f = analyse(text, label)));
  }
  return f;
}

let rows = [0, 1, 2].map(() => new Uint16Array(128));
/** Damerau–Levenshtein, giving up once it passes `max`. Only cells within `max`
 *  of the diagonal can matter, so only those are filled in. */
export function editDistance(a, b, max = 3) {
  if (a === b) return 0;
  const n = a.length, m = b.length, over = max + 1;
  if (Math.abs(n - m) > max) return over;
  if (m + 2 > rows[0].length) rows = rows.map(() => new Uint16Array(2 * m + 2));
  let [p2, p, c] = rows;
  for (let j = 0; j <= m; j++) p[j] = j;
  for (let i = 1; i <= n; i++) {
    const from = Math.max(1, i - max), to = Math.min(m, i + max), x = a.charCodeAt(i - 1), px = i > 1 ? a.charCodeAt(i - 2) : -1;
    c[from - 1] = from === 1 ? i : over; let lo = c[from - 1];
    if (i + max <= m) p[i + max] = Math.min(p[i + max], over);        // just outside the last row's band
    for (let j = from; j <= to; j++) {
      const y = b.charCodeAt(j - 1);
      let v = p[j - 1] + (x === y ? 0 : 1);
      if (j < i + max && p[j] + 1 < v) v = p[j] + 1;
      if (c[j - 1] + 1 < v) v = c[j - 1] + 1;
      if (px === y && j > 1 && x === b.charCodeAt(j - 2) && p2[j - 2] + 1 < v) v = p2[j - 2] + 1;
      c[j] = v; if (v < lo) lo = v;
    }
    if (lo > max) return over;
    [p2, p, c] = [p, c, p2];
  }
  return Math.min(p[m], over);
}

/** Same name with a typo? Every word must itself be a near match, so a long
 *  shared part can't hide a different one ("North"/"South" Carolina). */
function typo(a, b) {
  if (a.digits !== b.digits) return a.ocr === b.ocr && a.ocr.length >= 5;
  if (Math.min(a.key.length, b.key.length) < 5) return false;
  if (a.ocr === b.ocr) return true;
  const d = editDistance(a.key, b.key, 2);
  if (d > (Math.min(a.key.length, b.key.length) >= 10 ? 2 : 1)) return false;
  if (a.toks.length !== b.toks.length) return d <= 1 && a.key.length >= 8;
  return a.toks.every((w, i) => {
    const v = b.toks[i];
    if (w === v) return true;
    const n = Math.min(w.length, v.length);
    // short words and first letters carry identity: Liu/Lin, Morgan/Jorgan
    return n >= 5 && w[0] === v[0] && editDistance(w, v, 2) <= (n >= 9 ? 2 : 1);
  });
}

/** person: M. Delgado-Reyes / Mr. Whitman / Maria Reyes  vs a fuller name. */
function shortPerson(s, f) {
  if (s.key === f.key || s.toks.length > f.toks.length) return false;
  const sl = s.toks[s.toks.length - 1], fl = f.toks[f.toks.length - 1];
  if (s.toks.length === 1) return f.toks.length > 1 && sl.length > 2 && sl === fl;
  if (sl !== fl) return false;
  let i = 0;                                            // rest: in order, initials allowed
  for (const w of s.toks.slice(0, -1)) {
    while (i < f.toks.length - 1 && !(f.toks[i] === w || (w.length === 1 && f.toks[i][0] === w) || (f.toks[i].length === 1 && w[0] === f.toks[i]))) i++;
    if (i++ >= f.toks.length - 1) return false;
  }
  return true;
}

/** organisation: "Duke" for "Duke Energy" — leading words, and not a generic one. */
const shortOrg = (s, f) => s.toks.length < f.toks.length && f.toks.length - s.toks.length <= 2 && !GENERIC.has(s.toks[0]) && s.key.length > 2 && s.toks.every((w, i) => w === f.toks[i]);

class Union {
  constructor(n) { this.p = Int32Array.from({ length: n }, (_, i) => i); }
  find(i) { while (this.p[i] !== i) i = this.p[i] = this.p[this.p[i]]; return i; }
  join(a, b) { a = this.find(a); b = this.find(b); if (a === b) return false; this.p[b] = a; return true; }
}

/** Within one document a name nearly always means one thing, so its mentions
 *  share the label most of them got ("AdaGrad" product 22x, person 18x). People
 *  really do share names with places and firms (Washington, Ford): a close vote
 *  between those is left alone. */
const NAMESAKE = new Set(["location", "organization"]);
function oneSense(mentions, forms) {
  // only names that got more than one label anywhere need a vote
  const seen = new Map(), split = new Set(), votes = new Map();
  for (const f of new Set(forms)) if (f) { const l = seen.get(f.key); if (l === undefined) seen.set(f.key, f.label); else if (l !== f.label) split.add(f.key); }
  if (!split.size) return;
  const at = (i) => mentions[i].doc + "\u0000" + forms[i].key, voting = [];
  forms.forEach((f, i) => { if (f && split.has(f.key)) voting.push(i); });
  for (const i of voting) {
    const k = at(i), m = mentions[i], v = votes.get(k) || votes.set(k, {}).get(k);
    v[m.label] = (v[m.label] || 0) + (m.score ?? 1);
  }
  for (const i of voting) {
    const m = mentions[i], v = votes.get(at(i));
    let top = m.label;
    for (const l in v) if (v[l] > v[top]) top = l;
    const pair = (m.label === "person" && NAMESAKE.has(top)) || (top === "person" && NAMESAKE.has(m.label));
    if (top !== m.label && !(pair && v[m.label] > 0.5 * v[top])) forms[i] = form(m.text, top);
  }
}

const byName = new Intl.Collator().compare;
const LINKABLE = (l) => l !== "email" && l !== "url" && l !== "phone";

/**
 * mentions: [{text, label, doc, value?, score?, ...}]   (anything else is kept)
 * -> [{id, label, name, count, docs, aliases:[{text,count,why}], mentions:[index]}]
 *    most-mentioned first
 */
export function linkEntities(mentions) {
  const forms = mentions.map((m) => (m.value ? null : form(m.text, m.label)));
  oneSense(mentions, forms);
  // 1. collapse to distinct surface forms
  const types = [], byForm = new Map(), typed = new Map();
  mentions.forEach((m, i) => {
    if (m.value) {                                       // normalised value *is* the identity
      const k = m.label + "\u0000" + m.value;
      let t = typed.get(k);
      if (!t) typed.set(k, (t = { label: m.label, value: m.value, m: [] }));
      t.m.push(i);
      return;
    }
    const f = forms[i];
    let t = byForm.get(f);
    if (!t) {
      if (!f.key) return;
      byForm.set(f, (t = { ...f, form: f, docs: new Set(), m: [], w: 0 })); types.push(t);
    }
    if (t.last !== m.doc) t.docs.add((t.last = m.doc));
    t.m.push(i); t.w += m.score ?? 1;
  });

  // 2. one label per spelling: a stray "Hasbro/person" follows the majority
  const byKey = new Map();
  for (const t of types) (byKey.get(t.key) || byKey.set(t.key, []).get(t.key)).push(t);
  for (const ts of byKey.values()) {
    const w = {};
    if (ts.length < 2) continue;
    for (const t of ts) w[t.label] = (w[t.label] || 0) + t.w;
    const [top, ...rest] = Object.entries(w).sort((a, b) => b[1] - a[1]);
    for (const [l, v] of rest) if (v <= 0.5 * top[1]) for (const t of ts) if (t.label === l) t.label = top[0];
  }

  const U = new Union(types.length), why = new Array(types.length).fill(null);
  const link = (a, b, reason) => { if (U.join(a, b)) why[b] ||= reason; };
  const group = (keyOf) => {
    const g = new Map();
    types.forEach((t, i) => { const k = keyOf(t); if (k) { const K = t.label + "|" + k; (g.get(K) || g.set(K, []).get(K)).push(i); } });
    return g;
  };
  // prefer the fullest, most frequent form as the anchor of each group
  const rank = (a, b) => types[b].m.length - types[a].m.length || types[b].text.length - types[a].text.length;

  // 3. same letters, ignoring case, punctuation, spacing and legal form
  for (const g of group((t) => t.key).values()) { g.sort(rank); g.slice(1).forEach((i) => link(g[0], i, "same name")); }
  // 4. sounds the same when read aloud
  for (const g of group((t) => (t.sound.length >= 4 ? t.sound : null)).values()) {
    if (g.length < 2 || !g.some((i) => types[i].hasSound)) continue;
    g.sort(rank); g.slice(1).forEach((i) => link(g[0], i, "sounds the same"));
  }

  // 5. typos and OCR slips. Candidates share a deletion signature or OCR key, so
  //    this stays near-linear instead of comparing every pair.
  const sigs = new Map();                                // label -> signature -> types
  types.forEach((t, i) => {
    if (t.key.length < 5 || t.key.length > 60 || !LINKABLE(t.label)) return;
    const sig = sigs.get(t.label) || sigs.set(t.label, new Map()).get(t.label);
    t.form.sigs ||= [...new Set([t.ocr, t.key.slice(0, 5), t.key.slice(-5), t.key.slice(0, 2) + t.key.slice(-3), t.key[0] + t.key.slice(2, 6)])];
    for (const k of t.form.sigs) { const c = sig.get(k); if (c) c.push(i); else sig.set(k, [i]); }
  });
  for (const sig of sigs.values()) for (const c of sig.values()) {
    if (c.length < 2) continue;
    const roots = [...new Map(c.map((i) => [types[i].key, i])).values()];
    if (roots.length > 400) continue;                    // useless bucket ("unive…")
    for (let x = 0; x < roots.length; x++) for (let y = x + 1; y < roots.length; y++) {
      let [a, b] = [roots[x], roots[y]];
      if (U.find(a) === U.find(b) || !typo(types[a], types[b])) continue;
      // two spellings that are each well established are probably two names
      const na = types[a].m.length, nb = types[b].m.length;
      if (Math.min(na, nb) >= 3 && Math.max(na, nb) < 8 * Math.min(na, nb) && types[a].ocr !== types[b].ocr) continue;
      if (na < nb) [a, b] = [b, a];
      link(a, b, "likely typo or OCR slip");
    }
  }

  // 6. acronyms: same document first, or a single possible expansion anywhere
  const full = new Map();
  types.forEach((t, i) => { if (t.initials?.length >= 2) { const K = t.label + "|" + t.initials; (full.get(K) || full.set(K, []).get(K)).push(i); } });
  types.forEach((t, i) => {
    if (!t.acronym) return;
    const c = full.get(t.label + "|" + t.acronym) || [];
    const shares = c.filter((j) => [...t.docs].some((d) => types[j].docs.has(d)));
    const roots = new Set((shares.length ? shares : c).map((j) => U.find(j)));
    if (roots.size === 1 && (shares.length || t.acronym.length >= 3)) link([...roots][0], i, "acronym");
  });

  // 7. short forms — only within a document, and only if exactly one name fits
  const perDoc = new Map();
  types.forEach((t, i) => { if (t.label === "person" || t.label === "organization") for (const d of t.docs) (perDoc.get(d) || perDoc.set(d, []).get(d)).push(i); });
  const votes = new Map();                               // short form -> Set(roots) over its docs
  for (const ids of perDoc.values()) {
    const first = new Map();
    for (const i of ids) {
      const t = types[i];
      if (t.toks.length < 2) continue;
      const k = t.label === "person" ? t.toks[t.toks.length - 1] : t.toks[0];
      const K = t.label + "|" + k; (first.get(K) || first.set(K, []).get(K)).push(i);
    }
    for (const i of ids) {
      const t = types[i], person = t.label === "person";
      const c = first.get(t.label + "|" + (person ? t.toks[t.toks.length - 1] : t.toks[0])) || [];
      for (const j of c) if (i !== j && (person ? shortPerson(t, types[j]) : shortOrg(t, types[j])))
        (votes.get(i) || votes.set(i, new Set()).get(i)).add(j);
    }
  }
  for (const [i, js] of [...votes].sort((a, b) => types[b[0]].toks.length - types[a[0]].toks.length)) {
    const roots = new Set([...js].map((j) => U.find(j)));
    if (roots.size === 1) link([...roots][0], i, types[i].label === "person" ? "short form of the name" : "shortened name");
  }

  // 8. assemble
  const clusters = new Map();
  types.forEach((t, i) => { const r = U.find(i); (clusters.get(r) || clusters.set(r, []).get(r)).push(i); });
  const out = [];
  for (const ids of clusters.values()) {
    const forms = ids.map((i) => ({ i, t: types[i], n: types[i].m.length }));
    const name = pickName(forms);
    const best = form(name, forms[0].t.label);
    const ms = ids.flatMap((i) => types[i].m).sort((a, b) => a - b);
    out.push({
      label: forms[0].t.label, name, count: ms.length, docs: new Set(ms.map((i) => mentions[i].doc)).size, mentions: ms,
      aliases: forms.filter((f) => f.t.text !== name).sort((a, b) => b.n - a.n)
        .map((f) => ({ text: f.t.text, count: f.n, why: f.t.key === best.key ? "same name" : f.t.sound === best.sound ? "sounds the same" : why[f.i] || reason(f.t, best) })),
    });
  }
  for (const t of typed.values()) {
    const forms = new Map();
    for (const i of t.m) forms.set(mentions[i].text, (forms.get(mentions[i].text) || 0) + 1);
    out.push({
      label: t.label, name: t.value, value: t.value, count: t.m.length, docs: new Set(t.m.map((i) => mentions[i].doc)).size, mentions: t.m,
      aliases: [...forms].filter(([f]) => f !== t.value).map(([text, count]) => ({ text, count, why: "same value" })),
    });
  }
  out.sort((a, b) => b.count - a.count || byName(a.name, b.name));
  out.forEach((c, id) => (c.id = id));
  return out;
}

const reason = (t, best) => (t.acronym && best.initials === t.acronym ? "acronym" : best.acronym && best.acronym === t.initials ? "acronym" : typo(t, best) ? "likely typo or OCR slip" : t.label === "person" ? "short form of the name" : "shortened name");

/** Display name: frequent and complete, never an acronym or bare surname if a
 *  fuller form exists. */
function pickName(forms) {
  const words = Math.max(...forms.map((f) => f.t.toks.length));
  const score = (f) => {
    const t = f.t.text;
    let s = Math.log2(1 + f.n);
    if (f.t.acronym && words > 1) s -= 6;
    if (f.t.label === "person") s += 2 * Math.min(f.t.toks.length, 3) - (f.t.toks.some((w) => w.length === 1) ? 1 : 0) - (/^(?:mr|mrs|ms|dr|prof)\b/i.test(t) ? 1.5 : 0);
    else if (f.t.toks.length === words) s += 0.5;
    if (t === t.toUpperCase() && t.length > 5) s -= 1;
    if (t === t.toLowerCase()) s -= 1;
    return s;
  };
  return forms.reduce((a, b) => (score(b) > score(a) + 1e-9 ? b : a)).t.text;
}
