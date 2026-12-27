// Insights engine: feeds pages through the entity model in batches, merges in
// typed patterns, stores per-page results and links entities across documents.
import { analysePage, chunkPassages, unchunk } from "./analyse.js";
import { toLineRanges } from "./passages.js";
import { linkEntities } from "./link.js";
import { connect } from "./depend.js";
import { NameBook } from "./recall.js";

export const DEFAULT_LABELS = ["person", "organization", "location", "product", "law or standard"];
const BATCH_CHUNKS = 48, IN_FLIGHT = 3;      // passages per request; the worker pools the requests it has
const DROP = /^(?:buyer|seller|supplier|party|parties|company|customer|agreement|he|she|it|they|we|you|i|section \d+|table \d+|figure \d+)$/i;

export class Insights extends EventTarget {
  constructor(store) {
    super();
    this.store = store;
    this.pages = new Map();        // "file:page" -> {ents, dense, sections, nerKey}
    this.webs = new Map();         // fileId -> how its rules and formulas connect, until a page changes
    this.queue = [];               // pages waiting for the model
    this.labels = DEFAULT_LABELS.slice(); this.threshold = 0.5;
    try { const l = JSON.parse(localStorage.getItem("ls-labels") || "null"); if (Array.isArray(l) && l.length) this.labels = l; } catch { /* no storage */ }
    this.state = "idle"; this.error = null; this.eps = null; this.loaded = 0;   // share of the model downloaded
    this.words = 0; this.ms = 0;
    this.clusters = []; this.mentions = []; this.ofPage = new WeakMap();
    this.names = new NameBook();   // names found so far, to catch mentions the model missed
    this.seen = new Map();         // chunk text -> spans; boilerplate repeats
  }
  get nerKey() { return this.labels.join("|"); }
  emit() { this.dispatchEvent(new Event("change")); }

  /** Load the model; safe to call repeatedly. */
  start(base) {
    return (this.starting ||= new Promise((res, rej) => {
      this.state = "loading"; this.emit();
      this.w = new Worker(new URL("./ner.worker.js", import.meta.url), { type: "module" });
      this.pending = new Map(); this.seq = 0;
      this.w.onmessage = ({ data: d }) => { if (d.progress) { this.loaded = d.progress; this.emit(); return; } const p = this.pending.get(d.id); this.pending.delete(d.id); d.ok ? p?.res(d) : p?.rej(new Error(d.error)); };
      this.w.onerror = (e) => { e.preventDefault?.(); for (const p of this.pending.values()) p.rej(new Error(e.message || "entity worker crashed")); this.pending.clear(); };
      this.call("init", { base, webgpu: true }).then((r) => { this.eps = r.eps; this.state = "ready"; this.emit(); res(); this.drain(); }, (e) => {
        this.state = "error"; this.error = String(e.message || e).slice(0, 200); this.starting = null; this.emit(); rej(e);
      });
    }));
  }
  call(cmd, a) { return new Promise((res, rej) => { const id = ++this.seq; this.pending.set(id, { res, rej }); this.w.postMessage({ cmd, id, ...a }); }); }

  /** Bring back saved results; analyse any stored page that has none. */
  async restore() {
    for (const r of await this.store.loadInsights()) {
      if (!r.sections) {                                      // saved before rules were connected
        const key = `${r.fileId}:${r.page}`, a = analysePage((this.store.pageLines.get(key) || []).map((d) => this.store.docs[d]), this.store.pageBlocks.get(key));
        r.dense = a.dense; r.sections = a.sections; this.store.saveInsights(r);
      }
      this.pages.set(`${r.fileId}:${r.page}`, r);
    }
    for (const [key, idxs] of this.store.pageLines) {
      const r = this.pages.get(key), cut = key.lastIndexOf(":");
      if (r && r.nerKey === this.nerKey) { for (const e of r.ents) if (!e.value) this.names.add(e.text, e.label, e.score); continue; }
      const lines = idxs.map((d) => this.store.docs[d]);
      this.addPage(key.slice(0, cut), +key.slice(cut + 1), lines, this.store.pageBlocks.get(key), null, false);
    }
    this.relink();
  }

  /** `pre` is analysePage()'s result when a page worker already did it. */
  addPage(fileId, page, lines, blocks, pre = null, save = true) {
    const { passages, patterns, dense, sections } = pre || analysePage(lines, blocks);
    const rec = { fileId, page, ents: patterns, dense, sections, nerKey: null };
    this.webs.delete(fileId);
    this.pages.set(`${fileId}:${page}`, rec);
    if (save) this.store.saveInsights(strip(rec));
    this.queue.push({ rec, passages });
    this.scheduleLink();
    this.drain();
  }

  async drain() {
    if (this.draining || this.state !== "ready") return;
    this.draining = true;
    const sent = [];
    while (this.queue.length || sent.length) {
      while (this.queue.length && sent.length < IN_FLIGHT) sent.push(this.ask());
      const t = performance.now(), answer = await sent.shift();
      this.ms += performance.now() - t;                      // requests overlap: count the waiting, not their sum
      this.settle(answer);                                   // in the order they were asked
    }
    this.draining = false;
    this.emit();
  }

  /** Take the next pages off the queue and ask the model about them. */
  async ask() {
    const jobs = [], chunks = [];
    while (this.queue.length && chunks.length < BATCH_CHUNKS) {
      const q = this.queue.shift();
      if (this.pages.get(`${q.rec.fileId}:${q.rec.page}`) !== q.rec) continue;     // deleted or redone
      const cs = chunkPassages(q.passages).map((c) => ({ c, spans: this.seen.get(c.text) || null }));
      jobs.push({ q, cs });
      for (const x of cs) if (!x.spans) chunks.push(x);
    }
    const key = this.nerKey;
    try {
      if (chunks.length) {
        const r = await this.call("ner", { texts: chunks.map((x) => x.c.text), labels: this.labels, threshold: this.threshold });
        chunks.forEach((x, i) => {
          x.spans = r.spans[i]; this.words += x.c.text.split(/\s+/).length;
          if (this.seen.size > 20000) this.seen.clear();
          this.seen.set(x.c.text, x.spans);
        });
      }
    } catch (e) { console.error("entity batch failed", e); this.error = String(e.message || e).slice(0, 200); chunks.forEach((x) => (x.spans = [])); }
    return { jobs, key };
  }

  /** Turn the model's answers for some pages into saved entities. */
  settle({ jobs, key }) {
    jobs = jobs.filter(({ q: { rec } }) => this.pages.get(`${rec.fileId}:${rec.page}`) === rec);     // deleted or redone meanwhile
    if (key !== this.nerKey) return void this.queue.unshift(...jobs.map((j) => j.q));                // labels changed mid-batch
    for (const j of jobs) {
      const pats = j.q.rec.ents.filter((e) => e.value);
      j.spans = j.cs.flatMap(({ c, spans }) => unchunk(c, spans || [])).filter((s) => !pats.some((p) => p.passage === s.passage && p.start < s.end && s.start < p.end));
      j.pats = pats;
      for (const s of j.spans) this.names.add(j.q.passages[s.passage].text.slice(s.start, s.end), s.label, s.score);
    }
    for (const { q, spans: found, pats } of jobs) {
      const more = q.passages.flatMap((p, passage) => this.names.find(p.text, [...pats, ...found].filter((s) => s.passage === passage).map((s) => [s.start, s.end])).map((s) => ({ ...s, passage })));
      const spans = [...found, ...more]
        .map((s) => { const p = q.passages[s.passage]; return { ...s, text: p.text.slice(s.start, s.end), ranges: toLineRanges(p, s.start, s.end) }; })
        .filter((s) => /\p{L}/u.test(s.text) && s.text.length > 1 && !DROP.test(s.text));
      q.rec.ents = [...pats, ...spans].sort((a, b) => a.passage - b.passage || a.start - b.start);
      q.rec.nerKey = key;
      this.store.saveInsights(strip(q.rec));
    }
    this.scheduleLink();
  }

  /** Relinking costs about 100 ms at 200k mentions, so back off as it grows. */
  scheduleLink() {
    if (this.linkTimer) return;
    this.linkTimer = setTimeout(() => { this.linkTimer = null; this.relink(); }, Math.max(400, 10 * (this.linkMs || 0)));
  }
  relink() {
    const t = performance.now(), ms = [];
    for (const r of this.pages.values()) {
      let own = this.ofPage.get(r.ents);                   // a page's list is replaced, never edited
      if (!own) this.ofPage.set(r.ents, (own = r.ents.map((e) => ({ text: e.text.replace(/\s+/g, " "), label: e.label, value: e.value, score: e.score, doc: r.fileId, page: r.page, ranges: e.ranges }))));
      for (const m of own) ms.push(m);
    }
    this.mentions = ms;
    this.clusters = linkEntities(ms);
    this.linkMs = performance.now() - t;
    this.emit();
  }

  /** Change what the model looks for; every page is re-read with the new labels. */
  setLabels(labels) {
    this.webs.clear();
    this.labels = labels; this.seen.clear(); this.names = new NameBook();
    try { localStorage.setItem("ls-labels", JSON.stringify(labels)); } catch { /* no storage */ }
    this.queue = [];
    for (const [key, r] of this.pages) {
      const lines = (this.store.pageLines.get(key) || []).map((d) => this.store.docs[d]);
      const a = analysePage(lines, this.store.pageBlocks.get(key));
      const rec = { fileId: r.fileId, page: r.page, ents: a.patterns, dense: a.dense, sections: a.sections, nerKey: null };
      this.pages.set(key, rec); this.queue.push({ rec, passages: a.passages });
    }
    this.scheduleLink(); this.drain();
  }

  *dense() { for (const r of this.pages.values()) for (let i = 0; i < r.dense.length; i++) yield { ...r.dense[i], fileId: r.fileId, page: r.page, i }; }

  /** What a dense() item relies on and what relies on it. Worked out when asked for.
   *  -> {needs: [{how, via, to: [item], at?, missing?}], usedBy: [{how, via, from: item}]} */
  linksOf({ fileId, page, i }) {
    let web = this.webs.get(fileId);
    if (!web) {
      const pages = []; for (const r of this.pages.values()) if (r.fileId === fileId) pages.push(r);
      web = connect(pages); web.at = new Map(web.items.map((x, n) => [`${x.page}:${x.i}`, n]));
      this.webs.set(fileId, web);
    }
    const n = web.at.get(`${page}:${i}`), item = (k) => { const x = web.items[k]; return { ...x.d, fileId, page: x.page, i: x.i }; };
    return n === undefined ? { needs: [], usedBy: [] } : { needs: web.needs[n].map((e) => ({ ...e, to: e.to.map(item) })), usedBy: web.usedBy[n].map((e) => ({ ...e, from: item(e.from) })) };
  }
  forget(fileId) { fileId ? this.webs.delete(fileId) : this.webs.clear(); for (const k of [...this.pages.keys()]) if (!fileId || k.startsWith(fileId + ":")) this.pages.delete(k); this.relink(); }
}

const strip = (r) => ({ ...r, ents: r.ents.map(({ text, label, value, score, ranges, passage, start, end }) => ({ text, label, value, score: +score.toFixed(3), ranges, passage, start, end })) });
