// Every document being searched, each with its own grid of pages (one cell a page).
// A document is a tile in the DOM; its cells are a canvas, drawn only while on screen,
// so libraries with thousands of documents stay light.
const CELL_W = 12, CELL_H = 15, GAP = 3, TILE = 230, TILE_GAP = 10, PAD = 12, WIDE = 150;
const n = (x, one, many = one + "s") => `${x.toLocaleString()} ${x === 1 ? one : many}`;
const put = (el, t) => { if (el.textContent !== t) el.textContent = t; };

export class DocGrid {
  /** hits: Map("file:page" -> [line, …]); fileHits: Map(file -> matches), or null when nothing is searched for. */
  constructor(root, { store, tip, hits, fileHits, open }) {
    Object.assign(this, { root, store, tip, hits, fileHits, open });
    this.tiles = new Map(); this.order = ""; this.last = 0; this.timer = 0;
    root.innerHTML = `<div class="docs-head"><h2></h2><span class="legend"><span class="lg-m"><i class="lg-hit"></i>match</span><span><i class="lg-parsed"></i>read</span><span><i class="lg-pending"></i>not read</span></span></div><div class="docs-grid"></div>`;
    this.head = root.querySelector("h2"); this.grid = root.querySelector(".docs-grid");
    this.seen = new IntersectionObserver((es) => { for (const e of es) { const t = e.target.tile; t.on = e.isIntersecting; t.on ? this.paint(t) : (t.cv.width = 0); } }, { rootMargin: "200px" });
    new ResizeObserver(() => this.schedule()).observe(this.grid);
    this.grid.addEventListener("mousemove", (e) => this.hover(e));
    this.grid.addEventListener("mouseleave", () => tip.classList.add("hidden"));
    this.grid.addEventListener("click", (e) => {
      const t = e.target.closest(".doc")?.tile;
      if (!t) return;
      const page = e.target === t.cv ? this.pageAt(t, e) : e.target.closest("button") ? this.firstPage(t) : -1;
      if (page < 0) return;
      tip.classList.add("hidden");
      open(`${t.f.id}:${page}`);
    });
  }

  /** At most ten redraws a second, however fast pages come in. */
  schedule() {
    this.timer ||= setTimeout(() => requestAnimationFrame(() => { this.timer = 0; this.last = performance.now(); this.render(); }), Math.max(0, 100 - (performance.now() - this.last)));
  }

  firstPage({ f }) {
    for (let p = 0; p < f.pageCount; p++) if (this.hits.has(`${f.id}:${p}`)) return p;
    return f.pageCount ? 0 : -1;
  }

  add(f) {
    const el = document.createElement("div");
    el.className = "doc";
    el.innerHTML = `<button class="doc-name"></button><div class="doc-meta"></div><canvas role="img"></canvas>`;
    const t = el.tile = { f, el, name: el.firstChild, meta: el.children[1], cv: el.lastChild, on: false, cols: 1 };
    put(t.name, f.name); t.name.title = f.name;
    this.tiles.set(f.id, t); this.seen.observe(el);
    return t;
  }

  render() {
    const { store } = this, found = this.fileHits(), files = [...store.files.values()].sort((a, b) => a.addedAt - b.addedAt);
    this.root.classList.toggle("hidden", !files.length);
    for (const [id, t] of this.tiles) if (!store.files.has(id)) { this.seen.unobserve(t.el); t.el.remove(); this.tiles.delete(id); }
    if (!files.length) return;

    const pages = files.reduce((s, f) => s + (f.pageCount || 0), 0);
    put(this.head, found ? `${found.size.toLocaleString()} of ${n(files.length, "document")} ${files.length === 1 ? "matches" : "match"}` : n(files.length, "document") + (pages ? ` · ${n(pages, "page")}` : ""));
    this.root.querySelector(".lg-m").classList.toggle("hidden", !found);

    // while searching, documents with matches come first
    if (found) files.sort((a, b) => found.has(b.id) - found.has(a.id));
    const tiles = files.map((f) => Object.assign(this.tiles.get(f.id) || this.add(f), { f }));
    const order = files.map((f) => f.id).join();
    if (order !== this.order) { this.order = order; const had = document.activeElement; this.grid.append(...tiles.map((t) => t.el)); if (this.grid.contains(had)) had.focus({ preventScroll: true }); }

    const W = this.grid.clientWidth;
    if (!W) return;                                      // another tab is showing
    const across = Math.max(1, Math.floor((W + TILE_GAP) / (TILE + TILE_GAP))), one = (W - (across - 1) * TILE_GAP) / across;
    this.grid.style.gridTemplateColumns = `repeat(${across}, minmax(0, 1fr))`;
    for (const t of tiles) {
      const { f } = t, count = f.pageCount || 0, wide = count > WIDE, m = found?.get(f.id) || 0;
      t.el.classList.toggle("wide", wide);
      t.el.classList.toggle("dim", !!found && !m);
      t.el.classList.toggle("err", f.status === "error");
      put(t.meta, this.describe(f, found && m));
      t.meta.title = f.note || "";
      t.cv.setAttribute("aria-label", `${n(count, "page")} of ${f.name}`);
      t.cols = Math.max(1, Math.floor(((wide ? W : one) - 2 * PAD - 2 + GAP) / (CELL_W + GAP)));
      const rows = Math.ceil(count / t.cols);
      t.w = Math.min(count, t.cols) * (CELL_W + GAP) - GAP; t.h = rows * (CELL_H + GAP) - GAP;
      t.cv.style.display = count ? "" : "none";
      t.cv.style.width = `${t.w}px`; t.cv.style.height = `${t.h}px`;
      if (t.on) this.paint(t);
    }
  }

  /** `m`: matches, or null when nothing is searched for. */
  describe(f, m) {
    if (f.status === "error") return "Couldn't be read";
    const found = m == null ? "" : m ? n(m, "match", "matches") : "No matches";
    if (f.status !== "parsing") return [found || n(f.pageCount || 0, "page"), f.note].filter(Boolean).join(" · ");
    if (!f.pageCount) return "Waiting";
    let read = 0;
    for (let p = 0; p < f.pageCount; p++) if (this.store.pageLines.has(`${f.id}:${p}`)) read++;
    return [m ? found : "", `${read.toLocaleString()} of ${n(f.pageCount, "page")} read`].filter(Boolean).join(" · ");
  }

  paint(t) {
    const { f, cv, cols } = t, count = f.pageCount || 0;
    if (!count || !t.w) return;
    const dpr = devicePixelRatio || 1, cs = (this.colors ||= getComputedStyle(document.documentElement)), color = (v) => cs.getPropertyValue(v).trim();
    const hit = color("--map-hit"), read = color("--map-parsed"), pending = color("--map-pending"), edge = color("--border-strong");
    cv.width = Math.round(t.w * dpr); cv.height = Math.round(t.h * dpr);
    const c = cv.getContext("2d");
    c.setTransform(dpr, 0, 0, dpr, 0, 0);
    for (let p = 0; p < count; p++) {
      const x = (p % cols) * (CELL_W + GAP), y = Math.floor(p / cols) * (CELL_H + GAP), key = `${f.id}:${p}`;
      const state = this.hits.has(key) ? hit : this.store.pageLines.has(key) ? read : pending;
      c.fillStyle = state; c.beginPath(); c.roundRect(x, y, CELL_W, CELL_H, 2.5); c.fill();
      if (state === pending) { c.strokeStyle = edge; c.lineWidth = 1; c.beginPath(); c.roundRect(x + .5, y + .5, CELL_W - 1, CELL_H - 1, 2); c.stroke(); }
    }
  }

  pageAt(t, e) {
    const r = t.cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    if (x < 0 || y < 0 || x % (CELL_W + GAP) > CELL_W || y % (CELL_H + GAP) > CELL_H) return -1;     // between cells
    const p = Math.floor(y / (CELL_H + GAP)) * t.cols + Math.floor(x / (CELL_W + GAP));
    return p < (t.f.pageCount || 0) ? p : -1;
  }

  hover(e) {
    const { tip, store } = this, t = e.target.closest(".doc")?.tile, p = t && e.target === t.cv ? this.pageAt(t, e) : -1;
    if (t) t.cv.style.cursor = p < 0 ? "" : "pointer";
    if (p < 0) { tip.classList.add("hidden"); return; }
    const key = `${t.f.id}:${p}`, hits = this.hits.get(key);
    const lines = hits?.length ? [store.docs[hits[0]].text.slice(0, 120), hits.length > 1 && `+${n(hits.length - 1, "more line")}`]
      : [!store.pageLines.has(key) ? (t.f.status === "parsing" ? "Not read yet" : "Couldn't be read") : this.fileHits() ? "No matches" : ""];
    tip.replaceChildren(...[`${t.f.name}, page ${p + 1}`, ...lines].filter(Boolean).map((text, i) => {
      const d = document.createElement("div"); d.className = i ? "tip-line" : "tip-head"; d.textContent = text; return d;
    }));
    tip.classList.remove("hidden");
    tip.style.left = `${Math.min(e.clientX + 14, innerWidth - tip.offsetWidth - 12)}px`;
    tip.style.top = `${Math.min(e.clientY + 16, innerHeight - tip.offsetHeight - 12)}px`;
  }
}
