// Insights tab: linked entities, and rules / formulas / facts, across the library.
import { DEFAULT_LABELS } from "./insights.js";
import { tableView, copyTable, toCsv, headRows } from "./tables.js";

const h = (tag, props = {}, ...kids) => {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (v == null || v === false) continue;
    if (k === "class") el.className = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "data") Object.assign(el.dataset, v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  el.append(...kids.flat().filter((k) => k != null && k !== false));
  return el;
};
const n = (x, one, many = one + "s") => `${x.toLocaleString()} ${x === 1 ? one : many}`;
const PAGE = 60;
const DENSE_TYPES = [
  ["obligation", "Must"], ["prohibition", "Must not"], ["permission", "May"], ["condition", "Condition"],
  ["limit", "Limit"], ["definition", "Definition"], ["formula", "Formula"], ["fact", "Dense fact"], ["linked", "Connected"],
];
const TYPE_NAME = Object.fromEntries(DENSE_TYPES);

export class InsightsView {
  constructor(root, ctx) {
    Object.assign(this, ctx, { root, tab: "entities", filter: null, q: "", shown: PAGE, open: new Set(), visible: false });
    this.build();
    this.insights.addEventListener("change", () => this.schedule());
    this.crops = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { this.crops.unobserve(e.target); this.queueCrop(e.target.crop); } }), { rootMargin: "300px" });
  }

  build() {
    this.tabs = h("div", { class: "modes", role: "tablist", "aria-label": "Insight type" },
      h("button", { data: { t: "entities" }, onclick: () => this.go("entities") }, "Entities"),
      h("button", { data: { t: "dense" }, onclick: () => this.go("dense") }, "Rules & formulas"),
      h("button", { data: { t: "tables" }, onclick: () => this.go("tables") }, "Tables"));
    this.search = h("input", { type: "search", class: "ins-q", placeholder: "Filter by name or text", "aria-label": "Filter insights", spellcheck: "false", oninput: () => { this.q = this.search.value.trim().toLowerCase(); this.shown = PAGE; this.render(); } });
    this.status = h("div", { class: "qstatus", role: "status" });
    this.chips = h("div", { class: "chips" });
    this.list = h("div", { class: "ins-list" });
    this.labelBox = h("form", { class: "label-form hidden", onsubmit: (e) => { e.preventDefault(); this.applyLabels(); } });
    this.root.replaceChildren(
      h("div", { class: "lib-head" },
        h("div", {}, h("h2", {}, "Insights")),
        h("div", { class: "lib-actions" },
          h("button", { class: "btn", onclick: () => this.toggleLabels() }, "What to find"),
          h("button", { class: "btn", onclick: () => this.export() }, "Export JSON"))),
      this.labelBox,
      h("div", { class: "ins-bar" }, this.tabs, this.search),
      this.status, this.chips, this.list);
  }

  show(on) { this.visible = on; if (on) this.render(); }
  schedule() { if (this.visible && !this.raf) this.raf = setTimeout(() => { this.raf = 0; this.render(); }, 250); }
  go(t) { this.tab = t; this.filter = null; this.shown = PAGE; this.render(); }

  // ---------- what to find ----------
  toggleLabels() {
    const hide = this.labelBox.classList.toggle("hidden");
    if (hide) return;
    this.labelInput = h("input", { type: "text", id: "ins-labels", value: this.insights.labels.join(", "), spellcheck: "false" });
    this.labelBox.replaceChildren(
      h("label", { for: "ins-labels" }, "Kinds of names to look for"),
      this.labelInput,
      h("p", {}, "Separate with commas. Changing this re-reads every document."),
      h("div", {}, h("button", { class: "btn primary", type: "submit" }, "Find these"),
        h("button", { class: "btn", type: "button", onclick: () => (this.labelInput.value = DEFAULT_LABELS.join(", ")) }, "Reset")));
    this.labelInput.focus();
  }
  applyLabels() {
    const ls = [...new Set(this.labelInput.value.split(",").map((s) => s.trim().toLowerCase()).filter(Boolean))].slice(0, 24);
    if (!ls.length) return;
    this.labelBox.classList.add("hidden");
    this.filter = null;
    this.insights.setLabels(ls);
  }

  // ---------- rendering ----------
  render() {
    const I = this.insights;
    this.tabs.querySelectorAll("button").forEach((b) => { b.classList.toggle("active", b.dataset.t === this.tab); b.setAttribute("aria-selected", b.dataset.t === this.tab); });
    const waiting = I.queue.length;
    this.status.textContent = I.state === "error" ? `The entity model could not load (${I.error}). Dates, money, rules and formulas still work.`
      : I.state === "loading" || I.state === "idle" ? (I.loaded > 0 && I.loaded < 1 ? `Downloading name finder… ${Math.floor(I.loaded * 100)}%` : "Starting name finder…")
      : I.draining ? `Finding names… ${waiting ? n(waiting, "page") + " waiting" : ""}` : "";
    if (!I.pages.size) {
      this.chips.replaceChildren(); this.list.replaceChildren(h("div", { class: "empty card" }, "No documents yet"));
      return;
    }
    ({ entities: () => this.renderEntities(), dense: () => this.renderDense(), tables: () => this.renderTables() })[this.tab]();
  }

  drawChips(counts, name = (k) => k) {
    const total = [...counts.values()].reduce((a, b) => a + b, 0);
    const chip = (k, label, c) => h("button", { class: "chip" + (this.filter === k ? " active" : ""), "aria-pressed": String(this.filter === k), onclick: () => { this.filter = k; this.shown = PAGE; this.render(); } }, label, h("span", {}, c.toLocaleString()));
    this.chips.replaceChildren(chip(null, "All", total), ...[...counts].map(([k, c]) => chip(k, name(k), c)));
  }
  more(total) {
    return total > this.shown && h("button", { class: "btn more", onclick: () => { this.shown += PAGE * 3; this.render(); } }, `Show more (${(total - this.shown).toLocaleString()} left)`);
  }

  renderEntities() {
    const I = this.insights, q = this.q;
    const hit = (c) => !q || c.name.toLowerCase().includes(q) || c.aliases.some((a) => a.text.toLowerCase().includes(q));
    const pool = I.clusters.filter(hit), counts = new Map();
    for (const c of pool) counts.set(c.label, (counts.get(c.label) || 0) + 1);
    this.drawChips(new Map([...counts].sort((a, b) => b[1] - a[1])));
    const rows = pool.filter((c) => !this.filter || c.label === this.filter);
    this.list.replaceChildren(...rows.slice(0, this.shown).map((c) => this.entityRow(c)),
      ...[this.more(rows.length) || (!rows.length && h("div", { class: "nores" }, "No matches"))].filter(Boolean));
  }

  entityRow(c) {
    const key = c.label + "|" + c.name, open = this.open.has(key);
    const row = h("div", { class: "ent" },
      h("button", { class: "ent-head", "aria-expanded": String(open), onclick: () => { open ? this.open.delete(key) : this.open.add(key); row.replaceWith(this.entityRow(c)); } },
        h("span", { class: "ent-name" }, c.name),
        h("span", { class: "tag" }, c.label),
        h("span", { class: "ent-n" }, n(c.count, "mention") + (c.docs > 1 ? ` in ${c.docs} documents` : ""))),
      c.aliases.length > 0 && h("div", { class: "aliases" }, h("span", { class: "muted" }, "Also written "),
        c.aliases.slice(0, open ? 100 : 6).map((a) => h("span", { class: "alias", title: `Linked: ${a.why}` }, a.text, open && h("i", {}, a.why))),
        !open && c.aliases.length > 6 && h("span", { class: "muted" }, `+${c.aliases.length - 6} more`)));
    if (open) row.append(h("div", { class: "mentions" }, c.mentions.slice(0, 40).map((mi) => this.mention(this.insights.mentions[mi], c)),
      c.mentions.length > 40 && h("div", { class: "muted" }, `and ${(c.mentions.length - 40).toLocaleString()} more`)));
    return row;
  }

  lineOf(fileId, page, line) { const d = this.store.pageDocIdxs(fileId, page)[line]; return d === undefined ? null : this.store.docs[d]; }
  fileName(id) { return this.store.files.get(id)?.name || "?"; }

  mention(m, c) {
    if (!m) return null;
    const [line, a, b] = m.ranges[0] || [0, 0, 0], t = this.lineOf(m.doc, m.page, line)?.text || m.text;
    const from = Math.max(0, a - 60);
    return h("button", { class: "mention", onclick: () => this.openCluster(c, m) },
      h("span", { class: "where" }, `${this.fileName(m.doc)} · p${m.page + 1}`),
      h("span", { class: "snip" }, from ? "…" : "", t.slice(from, a), h("mark", {}, t.slice(a, b)), t.slice(b, b + 80)));
  }
  openCluster(c, m) {
    const marks = new Map();
    for (const i of c.mentions) { const x = this.insights.mentions[i], k = `${x.doc}:${x.page}`; if (!marks.has(k)) marks.set(k, []); marks.get(k).push(...x.ranges); }
    this.openMarks(marks, `${m.doc}:${m.page}`);
  }

  renderDense() {
    const typeOf = (d) => (d.kind === "rule" ? d.type : d.kind), q = this.q, counts = new Map(), all = [];
    for (const d of this.insights.dense()) {
      if (d.kind === "table" || q && !d.text.toLowerCase().includes(q)) continue;
      const t = typeOf(d);
      counts.set(t, (counts.get(t) || 0) + 1);
      if (d.kind === "rule" || d.kind === "formula") { d.links = this.insights.linksOf(d); d.linked = d.links.needs.length + d.links.usedBy.length; }
      if (d.linked) counts.set("linked", (counts.get("linked") || 0) + 1);
      if (!this.filter || this.filter === t || (this.filter === "linked" && d.linked)) all.push(d);
    }
    this.drawChips(new Map(DENSE_TYPES.map(([k]) => [k, counts.get(k)]).filter(([, c]) => c)), (k) => TYPE_NAME[k]);
    // rules and formulas first; plain dense facts only after them
    all.sort((a, b) => (this.filter === "linked" ? b.linked - a.linked : 0) || (a.kind === "fact") - (b.kind === "fact") || b.score - a.score || b.density - a.density);
    this.crops.disconnect();
    this.list.replaceChildren(...all.slice(0, this.shown).map((d) => this.denseRow(d, typeOf(d))),
      ...[this.more(all.length) || (!all.length && h("div", { class: "nores" }, "No matches"))].filter(Boolean));
  }

  renderTables() {
    const q = this.q, all = [...this.tables.all()].filter((t) => !q || t.title.toLowerCase().includes(q) || t.rows.some((r) => r.some((c) => c[0].toLowerCase().includes(q))));
    this.chips.replaceChildren();
    this.status.textContent = all.length ? n(all.length, "table") : "";
    this.list.replaceChildren(...all.slice(0, this.shown).map((t) => this.tableRow(t)),
      ...[this.more(all.length) || (!all.length && h("div", { class: "nores" }, q ? "No matches" : "No tables found"))].filter(Boolean));
  }

  tableRow(t) {
    const key = `${t.fileId}:${t.page}:${t.from}`, FEW = 8, head = headRows(t.rows), body = t.rows.slice(head), all = this.open.has(key) || body.length <= FEW + 2, from = `${this.fileName(t.fileId)} · p${t.page + 1}`;
    const row = h("div", { class: "table-card-row" },
      h("div", { class: "table-top" },
        h("div", {}, t.title && h("div", { class: "tbl-title" }, t.title), h("button", { class: "where", title: "Open the page", onclick: () => this.openItems([{ ...t, ranges: this.linesOf(t) }]) }, from)),
        h("div", { class: "table-acts" },
          h("button", { class: "btn small", onclick: () => copyTable(t).then(() => this.notify("Table copied"), () => this.notify("Couldn't copy the table")) }, "Copy"),
          h("button", { class: "btn small", onclick: () => this.download(new Blob(["\ufeff" + toCsv(t)], { type: "text/csv" }), `${this.fileName(t.fileId).replace(/\.\w+$/, "")}-p${t.page + 1}-table.csv`) }, "CSV"))),
      tableView(t, { rows: all ? null : body.slice(0, FEW) }),
      !all && h("button", { class: "tbl-more", onclick: () => { this.open.add(key); row.replaceWith(this.tableRow(t)); } }, `Show all ${body.length.toLocaleString()} rows`));
    return row;
  }
  linesOf(t) { return Array.from({ length: t.n }, (_, k) => [t.from + k, 0, this.lineOf(t.fileId, t.page, t.from + k)?.text.length || 0]); }

  denseRow(d, type) {
    const facts = [d.kind === "rule" && d.type !== "definition" && d.subject && ["Who or what", d.subject], d.type === "definition" && ["Term", d.subject],
      d.condition && ["Condition", d.condition], d.limits?.length && ["Values", d.limits.join(", ")]].filter(Boolean);
    if (d.where?.length) facts.push(["Where", d.where.map(([s, m]) => `${s}: ${m}`).join("; ")]);
    const main = h("button", { class: "dense-open", onclick: () => this.openItems([d]) },
      h("span", { class: "dense-top" }, h("span", { class: `tag t-${type}` }, TYPE_NAME[type] || type), h("span", { class: "where" }, `${this.fileName(d.fileId)} · p${d.page + 1}`),
        h("span", { class: "why" }, d.why.join(" · "))),
      // formulas show the page itself: line OCR can garble stacked maths
      d.kind === "formula" && h("canvas", { class: "crop", "aria-label": "Formula as printed" }),
      h("span", { class: d.kind === "formula" ? "dense-text formula" : "dense-text" }, d.text.length > 600 ? d.text.slice(0, 600) + "…" : d.text),
      facts.length > 0 && h("span", { class: "facts" }, facts.map(([k, v]) => h("span", {}, h("b", {}, k), v))));
    const row = h("div", { class: "dense" }, main, d.linked > 0 && this.linkRows(d));
    if (d.kind === "formula") { row.crop = row.querySelector("canvas"); row.crop.item = d; this.crops.observe(row); }
    return row;
  }

  /** Show items on the page, starting at the first. */
  openItems(list) {
    const marks = new Map(), at = (x) => `${x.fileId}:${x.page}`;
    for (const x of list) { if (!marks.has(at(x))) marks.set(at(x), []); marks.get(at(x)).push(...x.ranges); }
    this.openMarks(marks, at(list[0]));
  }

  /** "Relies on" and "Used by": every link says how, and opens the text it points to. */
  linkRows(d) {
    const cut = (t) => (t.length > 90 ? t.slice(0, 88).trimEnd() + "…" : t), MOST = 6;
    const link = (how, via, to, note) => h(to.length ? "button" : "span", { class: "link", ...(to.length ? { title: to.slice(0, 5).map((x) => x.text).join("\n"), onclick: () => this.openItems(to) } : {}) },
      h("i", {}, how), via && h("b", {}, via), h("span", {}, note ?? cut(to[0].text) + (to.length > 1 ? ` +${to.length - 1} more` : "")));
    const needs = d.links.needs.map((e) => (e.to.length ? link(e.how, e.via, e.to)
      : e.missing ? link(e.how, e.via, [], "not found in this document") : link(e.how, e.via, [{ ...e.at, fileId: d.fileId, text: e.at.title }])));
    const used = d.links.usedBy.map((e) => link(e.how === "carries on from" ? "carried on by" : e.how, null, [e.from]));
    const group = (name, list) => list.length > 0 && h("div", { class: "links" }, h("span", { class: "links-name" }, name), h("div", {}, list.slice(0, MOST), list.length > MOST && h("span", { class: "muted" }, `and ${list.length - MOST} more`)));
    return [group("Relies on", needs), group("Used by", used)];
  }

  queueCrop(cv) { this.cropping = (this.cropping || Promise.resolve()).then(() => cv.isConnected && this.crop(cv)).catch((e) => { console.warn("formula preview failed", e); cv.remove(); }); }
  async crop(cv) {
    const { fileId, page, ranges } = cv.item;
    const boxes = [...new Set(ranges.map((r) => r[0]))].map((l) => this.lineOf(fileId, page, l)?.box).filter(Boolean);
    const file = boxes.length && await this.sourceFile(fileId);
    if (!file) return cv.remove();
    const pad = 14, x0 = Math.min(...boxes.map((b) => b[0])) - pad, y0 = Math.min(...boxes.map((b) => b[1])) - pad;
    const w = Math.max(...boxes.map((b) => b[2])) + pad - x0, ht = Math.max(...boxes.map((b) => b[3])) + pad - y0;
    const cssH = Math.min(120, ht * 0.5), k = (cssH / ht) * (devicePixelRatio || 1);
    cv.width = Math.round(w * k); cv.height = Math.round(ht * k);
    cv.style.width = `${(w * cssH) / ht}px`;
    const cx = cv.getContext("2d");
    if (/\.pdf$/i.test(file.name) || file.type === "application/pdf") {
      const pg = await (await this.pdfFor(fileId, file)).getPage(page + 1);
      await pg.render({ canvasContext: cx, viewport: pg.getViewport({ scale: (this.dpi / 72) * k, offsetX: -x0 * k, offsetY: -y0 * k }), background: "#fff" }).promise;
    } else {
      const bmp = await createImageBitmap(file);
      cx.drawImage(bmp, x0, y0, w, ht, 0, 0, cv.width, cv.height); bmp.close();
    }
    cv.classList.add("ready");
  }

  export() {
    const I = this.insights, at = (m) => ({ file: this.fileName(m.doc ?? m.fileId), page: m.page + 1 });
    const data = {
      created: new Date().toISOString(), labels: I.labels,
      entities: I.clusters.map((c) => ({ name: c.name, type: c.label, count: c.count, documents: c.docs, aliases: c.aliases, mentions: c.mentions.map((i) => ({ text: I.mentions[i].text, ...at(I.mentions[i]), confidence: I.mentions[i].score })) })),
      tables: [...this.tables.all()].map((t) => ({ ...at(t), title: t.title, heading_rows: headRows(t.rows), rows: t.rows.map((r) => r.map(([text, span]) => (span > 1 ? { text, columns: span } : text))) })),
      highlights: [...I.dense()].map(({ fileId, page, i, ranges, follows, ...d }) => {
        const id = (x) => `${this.fileName(x.fileId)}#p${x.page + 1}.${x.i + 1}`, { needs } = I.linksOf({ fileId, page, i });
        return { id: id({ fileId, page, i }), ...at({ fileId, page }), ...d, ...(needs.length ? { relies_on: needs.map((e) => ({ how: e.how, via: e.via, to: e.to.map(id), ...(e.missing ? { not_found: true } : {}) })) } : {}) };
      }),
    };
    this.download(new Blob([JSON.stringify(data, null, 1)], { type: "application/json" }), `insights-${this.stamp()}.json`);
  }
}
