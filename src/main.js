// App orchestration: files -> page-worker pool (pdf.js + OCR + layout, pool.js)
// -> incremental doc store + entity/rule insights (insights.js), live search (regex / fuzzy on WebGPU or JS, semantic
// via an embedding worker), source-page viewer with precise highlights,
// library + dumps (.jsonl, .parquet).
import { openPdf } from "./pdf-extract.js";
import { PagePool } from "./pool.js";
import { Insights } from "./insights.js";
import { InsightsView } from "./insights-ui.js";
import { Store } from "./store.js";
import { compilePattern, literalize } from "./regex.js";
import { searchAll, CAP } from "./search.js";
import { GpuSearch } from "./gpu-search.js";
import { compileFuzzy, fuzzyAll } from "./fuzzy.js";
import { pageRuns, lineRangeRects } from "./highlight.js";
import { Semantic } from "./semantic.js";
import { DocGrid } from "./doc-grid.js";
import { Setup } from "./setup.js";
import { Tables, tableView, headRows, marked } from "./tables.js";

const $ = (s) => document.querySelector(s);
const els = {
  q: $("#q"), ci: $("#opt-ci"), ciWrap: $("#ci-wrap"), qstatus: $("#qstatus"),
  modes: $("#modes"), semPanel: $("#sem-panel"),
  advBtn: $("#adv-btn"), advPop: $("#adv-pop"), optSemantic: $("#opt-semantic"),
  queue: $("#queue"), results: $("#results"),
  dropzone: $("#dropzone"), fileInput: $("#file-input"),
  libTable: $("#lib-table tbody"), libUsage: $("#lib-usage"),
  exportBtn: $("#btn-export"), parquetBtn: $("#btn-parquet"), importBtn: $("#btn-import"), clearBtn: $("#btn-clear"),
  importFile: $("#import-file"),
  viewer: $("#viewer"), vTitle: $("#v-title"), vSub: $("#v-sub"), vBody: $("#v-body"),
  vPage: $("#v-page"), vCanvas: $("#v-canvas"), vHl: $("#v-hl"),
  vPrev: $("#v-prev"), vNext: $("#v-next"), vClose: $("#v-close"),
};

const DPI = 200;

// ---------- app state ----------

const store = new Store();
const BASE = new URL("./", location.href).href;
const pool = new PagePool({ base: BASE });
const insights = new Insights(store);
const semantic = new Semantic(store);
const tables = new Tables(store);
let gpu = null;
const fileHandles = new Map();   // fileId -> File (this session; OPFS otherwise)
const processing = new Map();    // fileId -> true while parsing
let mode = "regex";              // regex | fuzzy | semantic
let pattern = null, patternSrc = null, patternFlags = null;
let searching = false, searchQueued = false;
let lastSearchT = 0, searchTimer = null;
let last = { res: null, order: [], scores: null };   // current results

let semanticAllowed = false;     // advanced option; off by default
try {
  mode = localStorage.getItem("ls-mode") || "regex";
  semanticAllowed = localStorage.getItem("ls-adv-semantic") === "1";
} catch { /* no storage */ }
if (mode === "semantic" && !semanticAllowed) mode = "regex";

// ---------- search ----------

function currentPattern(src, flags) {
  if (pattern && patternSrc === src && patternFlags === flags) return pattern;
  let { tables, error } = compilePattern(src, flags);
  let usedLiteral = false;
  if (error) {
    // plain-word convenience: retry as escaped literal
    const lit = literalize(src);
    const r2 = compilePattern(lit, flags);
    if (!r2.error) { tables = r2.tables; error = null; usedLiteral = true; }
  }
  pattern = { tables, error, usedLiteral };
  patternSrc = src; patternFlags = flags;
  return pattern;
}

function scheduleSearch() {
  if (searching) { searchQueued = true; return; }
  // throttle: during ingestion, docs events fire per page — cap at ~4 runs/sec
  const wait = 250 - (performance.now() - lastSearchT);
  if (wait > 0) {
    if (!searchTimer)
      searchTimer = setTimeout(() => { searchTimer = null; scheduleSearch(); }, wait);
    return;
  }
  searching = true;
  lastSearchT = performance.now();
  runSearch().catch((e) => { console.error(e); setStatus(String(e).slice(0, 140)); searching = false; if (searchQueued) { searchQueued = false; scheduleSearch(); } });
}

function gpuFailed(e) {
  console.warn("gpu search failed, falling back to js", e);
  gpu = null;
}

async function runRegex(src, flags) {
  const p = currentPattern(src, flags);
  if (p.error) return { error: p.error };
  let res;
  if (gpu) {
    try {
      if (gpu.tab !== p.tables) gpu.setPattern(p.tables);
      store.dirty = false;
      await gpu.sync(store.docs, store.epoch);
      res = await gpu.run();
    } catch (e) { gpuFailed(e); }
  }
  if (!res) { store.dirty = false; res = searchAll(p.tables, store.docs); }
  const order = [];
  res.forEach((s, d) => { if (s) order.push(d); });
  return { res, order, note: p.usedLiteral ? "literal" : "" };
}

async function runFuzzy(src) {
  const f = compileFuzzy(src);
  if (f.error) return { error: f.error };
  let res;
  if (gpu) {
    try { store.dirty = false; await gpu.sync(store.docs, store.epoch); res = await gpu.runFuzzy(f); } catch (e) { if (gpu.fuzzyPipeline) gpuFailed(e); }
  }
  if (!res) { store.dirty = false; res = fuzzyAll(f, store.docs); }
  // rank: fewest edits first, then document order
  const best = new Map();
  res.forEach((s, d) => { if (s) best.set(d, Math.min(...s.map((x) => x[2]))); });
  const pageBest = new Map();
  for (const [d, e] of best) {
    const k = pageKey(store.docs[d]);
    pageBest.set(k, Math.min(pageBest.get(k) ?? 99, e));
  }
  const order = [...best.keys()].sort((a, b) =>
    (pageBest.get(pageKey(store.docs[a])) - pageBest.get(pageKey(store.docs[b]))) || a - b);
  return { res, order, note: `≤${f.k} edit${f.k === 1 ? "" : "s"}` };
}

async function runSemantic(src) {
  if (semantic.state !== "ready") { renderSemPanel(); return { res: [], order: [], silent: true }; }
  const hits = await semantic.search(src, 20);
  const res = new Array(store.docs.length).fill(null);
  const order = [], scores = new Map();
  for (const h of hits) {
    for (const d of h.docs) {
      if (res[d]) continue;
      res[d] = [[0, Math.min(store.docs[d].fullLen, CAP)]];
      order.push(d); scores.set(d, h.score);
    }
  }
  return { res, order, scores, passages: hits, note: `${hits.length} closest passages` };
}

async function runSearch() {
  const src = els.q.value.trim();
  const flags = els.ci.checked ? "i" : "";
  renderSemPanel();
  if (!src) {
    els.results.replaceChildren();
    els.qstatus.textContent = "";
    last = { res: null, order: [], scores: null };
    pageHitMap.clear(); fileHits = null; docGrid.schedule();
    document.body.classList.remove("searching");
    searching = false;
    return;
  }
  const { epoch } = store;
  const r = mode === "fuzzy" ? await runFuzzy(src)
    : mode === "semantic" ? await runSemantic(src)
    : await runRegex(src, flags);
  if (epoch !== store.epoch) { searching = searchQueued = false; scheduleSearch(); return; }   // a file was deleted meanwhile: results point at old lines
  if (r.error) {
    els.qstatus.textContent = r.error;
    searching = false;
    return;
  }
  last = { res: r.res, order: r.order, scores: r.scores || null };
  renderResults(r);
  searching = false;
  if (searchQueued || (store.dirty && mode !== "semantic")) { searchQueued = false; scheduleSearch(); }
}

function cpToStrIdx(text) {
  // cell index (code point) -> string index, for the doc's first CAP cps
  const map = new Uint32Array(CAP + 1);
  let ci = 0, si = 0;
  for (const ch of text) {
    if (ci >= CAP) break;
    map[ci] = si; si += ch.length; ci++;
  }
  for (let k = ci; k <= CAP; k++) map[k] = si;
  return map;
}

/** Match spans of doc d as string ranges [a,b,errors?]. */
function strRanges(d) {
  const doc = store.docs[d], spans = last.res && last.res[d];
  if (!spans) return [];
  const map = cpToStrIdx(doc.text);
  return spans.map(([s, e, err]) => [map[Math.min(s, CAP)], map[Math.min(e, CAP)], err]);
}

const pageKey = (doc) => doc.fileId + ":" + doc.page;

/** The rows of a table that match, under its headings. */
function tableHit(t, hits, titled) {
  const lines = new Set(hits.map((d) => store.docs[d].lineIdx)), head = headRows(t.rows), MOST = 6;
  const rows = t.rows.slice(head).filter((r) => r.some(([, , ls]) => ls?.some((k) => lines.has(t.from + k))));
  const idxs = store.pageDocIdxs(t.fileId, t.page);
  const view = tableView(t, { rows: rows.length ? rows.slice(0, MOST) : t.rows.slice(head, head + 3), lineText: (l) => store.docs[idxs[l]]?.text || "", mark: (l) => (lines.has(l) ? strRanges(idxs[l]) : []) });
  view.removeAttribute("tabindex");
  const out = [view];
  if (t.title && !titled) { const c = document.createElement("div"); c.className = "tbl-title"; c.textContent = t.title; out.unshift(c); }
  if (rows.length > MOST) { const x = document.createElement("div"); x.className = "ctx"; x.textContent = `${rows.length - MOST} more rows match`; out.push(x); }
  return out;
}

function renderResults(r) {
  const R = els.results;
  const { order } = r;
  let total = 0;
  const on = new Set();
  for (const d of order) { total += last.res[d].length; on.add(pageKey(store.docs[d])); }
  els.qstatus.textContent = (mode === "semantic" ? r.note
    : `${total.toLocaleString()} match${total === 1 ? "" : "es"}${total ? ` on ${on.size.toLocaleString()} page${on.size === 1 ? "" : "s"}` : ""}`) + (processing.size ? " · still reading" : "");
  const LIMIT = 400;
  const frag = document.createDocumentFragment();
  let lastKey = "";
  if (r.passages) {
    for (const h of r.passages) {
      if (!h.docs.length) continue;
      const doc = store.docs[h.docs[0]];
      const row = document.createElement("div");
      row.className = "res passage";
      row.dataset.doc = h.docs[0]; row.tabIndex = 0; row.setAttribute("role", "button");
      const head = document.createElement("div");
      head.className = "p-head";
      head.innerHTML = `<span class="p-file"></span><span class="where">p${doc.page + 1} </span><span class="score">${Math.round(h.score * 100)}%</span>`;
      head.querySelector(".p-file").textContent = doc.fileName;
      const body = document.createElement("div");
      body.className = "p-text";
      body.textContent = h.docs.map((d) => store.docs[d].text).join(" ").replace(/(\w)- (\w)/g, "$1$2");
      row.append(head, body);
      frag.appendChild(row);
    }
  }
  const lineOrder = r.passages ? [] : order.slice(0, LIMIT);   // passages render above instead
  const inTable = new Map();       // matches in one table show together, as rows of it
  const rowOf = (d) => { const { lineIdx } = store.docs[d], t = tables.at(store.docs[d]); return t?.rows.some((r) => r.some(([, , ls]) => ls?.includes(lineIdx - t.from))) ? t : null; };
  for (const d of lineOrder) { const t = rowOf(d); if (t) inTable.get(t)?.push(d) || inTable.set(t, [d]); }
  const row = (d) => {
    const el = document.createElement("div");
    el.className = "res"; el.dataset.doc = d; el.tabIndex = 0; el.setAttribute("role", "button");
    return el;
  };
  lineOrder.forEach((d) => {
    const doc = store.docs[d], t = rowOf(d), hits = t && inTable.get(t);
    if (hits && hits[0] !== d) return;
    const key = pageKey(doc);
    if (key !== lastKey) {
      lastKey = key;
      const h = document.createElement("div");
      h.className = "res-head";
      h.textContent = `${doc.fileName} · page ${doc.page + 1}`;
      frag.appendChild(h);
    }
    const el = row(d);
    if (t) el.append(...tableHit(t, hits, lineOrder.some((x) => pageKey(store.docs[x]) === key && t.title.includes(store.docs[x].text))));
    else {
      const { before, after } = store.context(d, 1), near = (x) => { const c = document.createElement("div"); c.className = "ctx"; c.textContent = x.text; return c; };
      const line = document.createElement("div");
      line.className = "line";
      line.append(...marked(doc.text, strRanges(d)), doc.fullLen > CAP ? " …" : "");
      el.append(...before.map(near), line, ...after.map(near));
    }
    frag.appendChild(el);
  });
  if (order.length > LIMIT && !r.passages) {
    const more = document.createElement("div");
    more.className = "nores";
    more.textContent = `${(order.length - LIMIT).toLocaleString()} more. Narrow the search to see them.`;
    frag.appendChild(more);
  }
  if (!order.length && !r.silent && !r.passages?.length) {
    const none = document.createElement("div");
    none.className = "nores";
    none.textContent = processing.size ? "No matches yet" : "No matches";
    if (mode === "regex") {
      const b = document.createElement("button");
      b.className = "btn"; b.textContent = "Allow typos"; b.onclick = () => { setMode("fuzzy"); els.q.focus(); };
      none.append(b);
    }
    frag.appendChild(none);
  }
  R.replaceChildren(frag);

  // aggregate hits per page and document (grid + viewer), in result order
  document.body.classList.toggle("searching", !r.silent);
  pageHitMap.clear(); fileHits = r.silent ? null : new Map();
  for (const d of order) {
    const k = pageKey(store.docs[d]), id = store.docs[d].fileId;
    fileHits?.set(id, (fileHits.get(id) || 0) + last.res[d].length);
    const arr = pageHitMap.get(k);
    if (arr) { if (arr.length < 64) arr.push(d); } else pageHitMap.set(k, [d]);
  }
  docGrid.schedule();
}

// ---------- semantic panel ----------

function renderSemPanel() {
  const P = els.semPanel;
  if (mode !== "semantic") { P.classList.add("hidden"); return; }
  const s = semantic;
  const ready = s.state === "ready" && !s.indexing;
  P.classList.toggle("hidden", ready);
  if (ready) return;
  const btn = (label, fn) => {
    const b = document.createElement("button");
    b.className = "btn primary"; b.textContent = label; b.onclick = fn;
    return b;
  };
  const head = document.createElement("div");
  head.className = "sem-title";
  const body = document.createElement("div");
  body.className = "sem-body";
  const parts = [head, body];
  if (s.state === "off" || s.state === "error") {
    head.textContent = "Search by meaning";
    body.textContent = `Downloads ${s.modelName} (${s.modelSize}) from Hugging Face once. Your documents stay in this browser.`;
    if (s.state === "error") {
      const e = document.createElement("div");
      e.className = "sem-err"; e.textContent = s.error;
      parts.push(e);
    }
    parts.push(btn(s.state === "error" ? "Try again" : "Enable semantic search", () => semantic.enable()));
  } else {
    head.textContent = s.state === "loading" ? "Loading model…" : "Indexing passages…";
    body.textContent = s.progressText || "";
    const bar = document.createElement("div");
    bar.className = "bar";
    const i = document.createElement("i");
    i.style.width = `${Math.round(100 * (s.progress || 0))}%`;
    bar.appendChild(i);
    parts.push(bar);
  }
  P.replaceChildren(...parts);
}

semantic.addEventListener("change", () => {
  renderSemPanel();
  if (mode === "semantic" && semantic.state === "ready" && !semantic.indexing && els.q.value.trim()) scheduleSearch();
});

// ---------- source-page viewer ----------

// `marks` (set when opened from Insights) replaces search hits: key -> [{line, ranges}]
const viewer = { pages: [], idx: 0, focus: -1, marks: null, pdf: null, pdfFileId: null, token: 0 };

async function sourceFile(fileId) {
  let f = fileHandles.get(fileId);
  if (!f) {
    const raw = await store.getOriginal(fileId);
    const rec = store.files.get(fileId);
    if (raw && rec) {
      // OPFS names entries by id; restore the real name/type for sniffing
      const type = /\.pdf$/i.test(rec.name) ? "application/pdf" : raw.type;
      f = new File([raw], rec.name, { type });
      fileHandles.set(fileId, f);
    }
  }
  return f;
}

async function pdfFor(fileId, file) {
  if (viewer.pdfFileId === fileId && viewer.pdf) return viewer.pdf;
  if (viewer.pdf) viewer.pdf.destroy();
  viewer.pdf = await openPdf(await file.arrayBuffer());
  viewer.pdfFileId = fileId;
  return viewer.pdf;
}

/** Open the viewer on a page key; `focusDoc` is scrolled to and emphasised. */
function openViewer(key, focusDoc = -1) {
  viewer.marks = null;
  // step through the matching pages, or through the document when this page isn't one of them
  const id = key.slice(0, key.lastIndexOf(":"));
  viewer.pages = pageHitMap.has(key) ? [...pageHitMap.keys()] : Array.from({ length: store.files.get(id)?.pageCount || 1 }, (_, p) => `${id}:${p}`);
  viewer.idx = Math.max(0, viewer.pages.indexOf(key));
  viewer.focus = focusDoc;
  showViewer();
}

/** Open the viewer on insight spans: marks = Map(pageKey -> [[lineIdx,a,b], …]). */
function openMarks(marks, key) {
  viewer.marks = marks;
  viewer.pages = [...marks.keys()]; viewer.idx = Math.max(0, viewer.pages.indexOf(key)); viewer.focus = -1;
  showViewer();
}

function showViewer() {
  if (els.viewer.classList.contains("hidden")) viewer.from = document.activeElement;      // where to go back to
  els.viewer.classList.remove("hidden");
  document.body.classList.add("noscroll");
  els.vClose.focus({ preventScroll: true });
  showViewerPage();
}
const insightsView = new InsightsView($("#view-insights"), { store, tables, notify: (t) => notify(t), openPage: (key) => openViewer(key), insights, openMarks, sourceFile, pdfFor: (id, f) => pdfFor(id, f), download, stamp: () => stamp(), dpi: DPI });

function closeViewer() {
  els.viewer.classList.add("hidden");
  document.body.classList.remove("noscroll");
  viewer.token++;
  viewer.from?.focus?.({ preventScroll: true });
}

function stepViewer(dir) {
  if (viewer.pages.length < 2) return;
  viewer.idx = (viewer.idx + dir + viewer.pages.length) % viewer.pages.length;
  viewer.focus = -1;
  showViewerPage();
}

async function showViewerPage() {
  const token = ++viewer.token;
  const key = viewer.pages[viewer.idx];
  const [fileId, pageStr] = [key.slice(0, key.lastIndexOf(":")), key.slice(key.lastIndexOf(":") + 1)];
  const pageNo = +pageStr;
  const f = store.files.get(fileId);
  const marks = viewer.marks?.get(key);
  const idxs = marks && store.pageDocIdxs(fileId, pageNo);
  const byDoc = new Map();
  for (const [l, a, b] of marks || []) if (idxs[l] !== undefined) (byDoc.get(idxs[l]) || byDoc.set(idxs[l], []).get(idxs[l])).push([a, b]);
  const hits = marks ? [...byDoc.keys()] : pageHitMap.get(key) || [];
  els.vTitle.textContent = f ? f.name : "?";
  const nHits = hits.reduce((s, d) => s + (last.res?.[d]?.length || 0), 0);
  els.vSub.textContent = `Page ${pageNo + 1}${f?.pageCount ? ` of ${f.pageCount}` : ""}` +
    (hits.length && !marks ? ` · ${nHits} ${mode === "semantic" ? "line" : "match"}${nHits === 1 ? "" : mode === "semantic" ? "s" : "es"}` : "") +
    (viewer.pages.length > 1 && (marks || hits.length) ? ` · result ${viewer.idx + 1} of ${viewer.pages.length}` : "");
  els.vPrev.disabled = els.vNext.disabled = viewer.pages.length < 2;
  els.vPage.classList.add("loading");

  const file = await sourceFile(fileId);
  if (token !== viewer.token) return;
  if (!file) {
    els.vHl.replaceChildren();
    els.vCanvas.width = els.vCanvas.height = 0;
    els.vPage.classList.remove("loading");
    els.vPage.dataset.missing = "The original file isn't stored in this browser (imported from a dump). Drop it in again to see pages.";
    return;
  }
  delete els.vPage.dataset.missing;

  const dpr = devicePixelRatio || 1;
  const cssW = Math.min(920, els.vBody.clientWidth - 48);
  let W200, H200, runs = null;
  const cv = els.vCanvas, ctx = cv.getContext("2d");
  try {
    if (/\.pdf$/i.test(file.name) || file.type === "application/pdf") {
      const pdf = await pdfFor(fileId, file);
      const page = await pdf.getPage(pageNo + 1);
      const vp200 = page.getViewport({ scale: DPI / 72 });
      W200 = vp200.width; H200 = vp200.height;
      const scale = (cssW * dpr) / page.getViewport({ scale: 1 }).width;
      const vp = page.getViewport({ scale });
      const off = document.createElement("canvas");
      off.width = Math.ceil(vp.width); off.height = Math.ceil(vp.height);
      const octx = off.getContext("2d");
      octx.fillStyle = "#fff"; octx.fillRect(0, 0, off.width, off.height);
      const [, r] = await Promise.all([
        page.render({ canvasContext: octx, viewport: vp }).promise,
        hits.length ? pageRuns(page, vp200) : null,
      ]);
      runs = r;
      if (token !== viewer.token) return;
      cv.width = off.width; cv.height = off.height;
      ctx.drawImage(off, 0, 0);
    } else {
      const bmp = await createImageBitmap(file);
      W200 = bmp.width; H200 = bmp.height;   // OCR boxes are in image px
      cv.width = Math.round(cssW * dpr); cv.height = Math.round(cv.width * bmp.height / bmp.width);
      ctx.drawImage(bmp, 0, 0, cv.width, cv.height);
    }
  } catch (e) {
    console.warn("viewer render failed", e);
    els.vPage.classList.remove("loading");
    return;
  }
  cv.style.width = cssW + "px";
  cv.style.height = (cssW * cv.height / cv.width) + "px";

  // highlights as % of the page so they track the canvas size
  const frag = document.createDocumentFragment();
  let focusEl = null;
  for (const d of hits) {
    const doc = store.docs[d];
    const ranges = marks ? byDoc.get(d) : mode === "semantic" ? [[0, doc.text.length]] : strRanges(d);
    const rects = lineRangeRects(runs, doc, ranges);
    for (const { rect, exact } of rects) {
      const el = document.createElement("div");
      el.className = "hl" + (exact ? "" : " approx") + (mode === "semantic" && !marks ? " passage" : "") + (d === viewer.focus ? " active" : "");
      const pad = 0.12 * (rect[3] - rect[1]);
      el.style.left = (100 * (rect[0] - pad / 2) / W200) + "%";
      el.style.top = (100 * (rect[1] - pad / 2) / H200) + "%";
      el.style.width = (100 * (rect[2] - rect[0] + pad) / W200) + "%";
      el.style.height = (100 * (rect[3] - rect[1] + pad) / H200) + "%";
      el.title = doc.text;
      frag.appendChild(el);
      if (!focusEl && (d === viewer.focus || viewer.focus < 0)) focusEl = el;
    }
  }
  els.vHl.replaceChildren(frag);
  els.vPage.classList.remove("loading");
  if (focusEl) requestAnimationFrame(() => focusEl.scrollIntoView({ block: "center", behavior: "smooth" }));
  else els.vBody.scrollTop = 0;
}

els.vPrev.onclick = () => stepViewer(-1);
els.vNext.onclick = () => stepViewer(1);
els.vClose.onclick = closeViewer;
els.viewer.addEventListener("click", (e) => { if (e.target === els.viewer || e.target === els.vBody) closeViewer(); });

// ---------- documents and their pages ----------

const pageHitMap = new Map();   // "fileId:page" -> [docIdx, ...] in result order
let fileHits = null;            // fileId -> matches; null when nothing is searched for
let nextHitPos = 0;             // for Enter = next match
const docGrid = new DocGrid($("#docs"), { store, tip: $("#maptip"), hits: pageHitMap, fileHits: () => fileHits, open: (key) => openViewer(key) });

// Enter in the query box = open the next matching page
els.q.addEventListener("keydown", (e) => {
  if (e.key !== "Enter" || !pageHitMap.size) return;
  const keys = [...pageHitMap.keys()];
  openViewer(keys[nextHitPos++ % keys.length]);
});

// ---------- file processing ----------

// Every document goes straight to the pool, which decides page by page what
// runs where. This side only stores results and reports progress.

const DOC_FILE = /\.(pdf|png|jpe?g|webp|bmp|gif|avif)$/i;
const isDoc = (f) => DOC_FILE.test(f.name) || f.type === "application/pdf" || f.type.startsWith("image/");
let starting = null;             // resolves when the first reader can take pages
const job = { docs: 0, docsDone: 0, pages: 0, pagesDone: 0, failed: 0, t0: 0, raf: 0, hide: 0 };

function drawJob() {
  if (job.raf) return;
  job.raf = requestAnimationFrame(() => {
    job.raf = 0;
    const Q = els.queue;
    if (!job.docs) { Q.replaceChildren(); return; }
    let box = Q.querySelector(".job");
    if (!box) {
      box = document.createElement("div");
      box.className = "qitem job";
      box.innerHTML = `<div class="name"></div><div class="qmeta"></div><div class="bar"><i></i></div>`;
      Q.replaceChildren(box);
    }
    const s = Math.max(0.5, (performance.now() - job.t0) / 1000), rate = job.pagesDone / s;
    const left = job.pages - job.pagesDone, over = job.docsDone === job.docs;
    box.querySelector(".name").textContent = over
      ? `Read ${job.pagesDone.toLocaleString()} page${job.pagesDone === 1 ? "" : "s"} from ${job.docs.toLocaleString()} document${job.docs === 1 ? "" : "s"} in ${s.toFixed(1)}s`
      : starting ? `${job.docs.toLocaleString()} document${job.docs === 1 ? "" : "s"} waiting for setup`
      : `Reading ${(job.docs - job.docsDone).toLocaleString()} document${job.docs - job.docsDone === 1 ? "" : "s"}`;
    box.querySelector(".qmeta").textContent = starting && !over ? "" : [
      over ? "" : `${job.pagesDone.toLocaleString()} of ${job.pages.toLocaleString()} pages`,
      job.pagesDone > 2 ? `${rate.toFixed(1)} pages/s` : "",
      !over && rate > 0 && left > 20 ? `about ${left / rate > 90 ? Math.round(left / rate / 60) + " min" : Math.ceil(left / rate) + "s"} left` : "",
      job.failed ? `${job.failed} failed` : "",
    ].filter(Boolean).join(" · ");
    box.querySelector(".bar i").style.width = `${job.pages ? (100 * job.pagesDone) / job.pages : 0}%`;
    clearTimeout(job.hide);
    if (over) job.hide = setTimeout(() => { Object.assign(job, { docs: 0, docsDone: 0, pages: 0, pagesDone: 0, failed: 0 }); drawJob(); }, 8000);
  });
}

let lastAdded = 0;               // no two alike, so files stay in the order they were added
async function processFile(file, resume = null) {
  if (!job.docs) job.t0 = performance.now();
  const fileId = resume?.id || crypto.randomUUID();
  job.docs++;
  fileHandles.set(fileId, file);
  processing.set(fileId, true);
  let lines = resume?.lines || 0;
  const modes = { text: 0, ocr: 0 };
  if (!resume) {
    store.addFile({ id: fileId, name: file.name, size: file.size, modified: file.lastModified, pageCount: 0, addedAt: (lastAdded = Math.max(Date.now(), lastAdded + 1)), mode: "", status: "parsing", lines: 0, note: "" });
    store.saveOriginal(fileId, file);
  }
  updateStats(); drawJob();
  try {
    const { failed } = await pool.add({
      docId: fileId, file, skip: resume?.skip,
      onOpen: ({ pages }) => {
        const todo = pages - (resume?.skip?.size || 0);
        job.pages += todo;
        store.updateFile(fileId, { pageCount: pages });
        drawJob();
      },
      onPage: (page, r) => {
        if (!store.files.has(fileId)) return;            // deleted while reading
        store.addPage(fileId, page, r.lines, { blocks: r.blocks });
        insights.addPage(fileId, page, r.lines, r.blocks, r.insights);
        lines += r.lines.length; modes[r.mode]++;
        job.pagesDone++;
        drawJob();
      },
    });
    for (const f of failed) { console.error(`${file.name} p${f.page + 1}: ${f.error}`); job.pagesDone++; job.failed++; }
    store.updateFile(fileId, {
      status: "done", lines, mode: modes.ocr && modes.text ? "text + ocr" : modes.ocr ? "ocr" : "text",
      note: failed.length ? `${failed.length} page${failed.length > 1 ? "s" : ""} failed` : "",
    });
  } catch (e) {
    job.failed++;
    store.updateFile(fileId, { status: "error", note: String(e.message || e).split("\n")[0].slice(0, 200) });
  }
  processing.delete(fileId); job.docsDone++;
  drawJob();
  semantic.onFileDone(fileId);
  scheduleSearch();
}

/** Queue many files; ones already in the library are skipped. */
function processFiles(files) {
  const have = new Set([...store.files.values()].filter((f) => f.status !== "error").map((f) => `${f.name}|${f.size}`));
  let dup = 0, other = 0;
  for (const f of files) {
    if (!isDoc(f)) { other++; continue; }
    const k = `${f.name}|${f.size}`;
    if (have.has(k)) { dup++; continue; }
    have.add(k);
    processFile(f);
  }
  if (dup || other) notify([dup && `${dup} already in your library`, other && `${other} not a PDF or image`].filter(Boolean).join(" · "));
}

/** Files from a drop, walking into folders. Entries must be grabbed synchronously. */
async function droppedFiles(dt) {
  const roots = [...dt.items].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!roots.length) return [...dt.files];
  const out = [];
  const walk = async (e) => {
    if (e.isFile) out.push(await new Promise((a, b) => e.file(a, b)));
    else {
      const r = e.createReader();
      for (;;) { const es = await new Promise((a, b) => r.readEntries(a, b)); if (!es.length) break; for (const x of es) await walk(x); }
    }
  };
  for (const e of roots) await walk(e).catch((x) => console.warn("could not read", e.name, x));
  return out;
}

/** Pick up documents that were cut short by a reload or crash. */
async function resumeUnfinished() {
  for (const f of [...store.files.values()].filter((f) => f.status === "parsing" && !processing.has(f.id))) {   // not ones dropped while OCR was starting
    const file = await sourceFile(f.id);
    if (!file) { store.updateFile(f.id, { status: "error", note: "interrupted — add the file again" }); continue; }
    const skip = new Set([...store.pageLines.keys()].filter((k) => k.startsWith(f.id + ":")).map((k) => +k.slice(k.lastIndexOf(":") + 1)));
    const lines = [...skip].reduce((n, p) => n + store.pageDocIdxs(f.id, p).length, 0);
    processFile(file, { id: f.id, skip, lines });
  }
}

// ---------- library ----------

function renderLibrary() {
  const tb = els.libTable;
  const rows = [...store.files.values()].sort((a, b) => b.addedAt - a.addedAt);
  const frag = document.createDocumentFragment();
  for (const f of rows) {
    const tr = document.createElement("tr");
    const pagesDone = [...store.pageLines.keys()].filter((k) => k.startsWith(f.id + ":")).length;
    const cls = f.status === "done" ? "status-ok" : f.status === "error" ? "status-err" : "status-run";
    tr.innerHTML = `
      <td class="file"></td>
      <td class="num">${pagesDone}/${f.pageCount || "?"}</td>
      <td class="num">${(f.lines || 0).toLocaleString()}</td>
      <td>${{ text: "Text", ocr: "Scan", "text + ocr": "Text and scan" }[f.mode] || ""}</td>
      <td class="date">${new Date(f.addedAt).toLocaleDateString(undefined, { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" })}</td>
      <td><span class="pill ${cls}"></span></td>
      <td class="row-actions"><button data-del="${f.id}">Delete</button></td>`;
    const open = document.createElement("button");
    open.className = "doc-name"; open.textContent = open.title = f.name; open.dataset.open = f.id; open.disabled = !f.pageCount;
    tr.querySelector(".file").append(open);
    tr.querySelector("[data-del]").setAttribute("aria-label", `Delete ${f.name}`);
    tr.querySelector(".pill").textContent = f.status === "error" ? "Couldn't be read" : f.status === "done" ? f.note || "Ready" : "Reading";
    tr.querySelector(".pill").title = f.note || "";
    frag.appendChild(tr);
  }
  tb.replaceChildren(frag);
  for (const b of [els.exportBtn, els.parquetBtn, els.clearBtn]) b.disabled = !rows.length;
  navigator.storage?.estimate?.().then((e) => {
    els.libUsage.textContent =
      `Saved in this browser${e?.usage ? ` · ${(e.usage / 1048576).toFixed(1)} MB` : ""}`;
  });
}

function download(blob, name) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

const stamp = () => new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-");

async function busy(btn, label, fn) {
  const prev = btn.textContent;
  btn.disabled = true;
  btn.textContent = label;
  try { await fn(); } catch (e) { notify(`${prev} failed: ${String(e.message || e).slice(0, 120)}`); console.error(e); } finally {
    btn.disabled = false;
    btn.textContent = prev;
  }
}

const exportDump = () => busy(els.exportBtn, "Exporting…", async () => {
  const text = await store.exportDump();
  download(new Blob([text], { type: "application/x-ndjson" }), `localscrape-${stamp()}.jsonl`);
});

// one row per line; boxes in PDF points (72/in), top-left origin
const exportParquet = () => busy(els.parquetBtn, "Exporting…", async () => {
  const { parquetWriteBuffer } = await import("../vendor/hyparquet-writer.min.mjs");
  const docs = store.docs;
  const pt = 72 / DPI;
  const col = (f) => docs.map(f);
  const box = (i) => (d) => (d.box ? Math.round(d.box[i] * pt * 100) / 100 : null);
  const buf = parquetWriteBuffer({
    columnData: [
      { name: "file", data: col((d) => d.fileName), type: "STRING" },
      { name: "page", data: col((d) => d.page + 1), type: "INT32" },
      { name: "line", data: col((d) => d.lineIdx + 1), type: "INT32" },
      { name: "text", data: col((d) => d.text), type: "STRING" },
      { name: "x0", data: col(box(0)), type: "DOUBLE" },
      { name: "y0", data: col(box(1)), type: "DOUBLE" },
      { name: "x1", data: col(box(2)), type: "DOUBLE" },
      { name: "y1", data: col(box(3)), type: "DOUBLE" },
    ],
    kvMetadata: [{ key: "created_by_app", value: "localscrape" }, { key: "box_units", value: "pdf points, top-left origin" }],
  });
  download(new Blob([buf], { type: "application/vnd.apache.parquet" }), `localscrape-${stamp()}.parquet`);
});

const importDump = (file) => busy(els.importBtn, "Importing…", async () => {
  const n = await store.importDump(await file.text());
  insights.restore();
  notify(`Restored ${n} document${n === 1 ? "" : "s"}`);
  scheduleSearch();
});

// ---------- chrome ----------

function setStatus(s) { els.qstatus.textContent = s; }

let noticeTimer = 0;
/** A short message at the bottom of the window, whatever tab is open. */
function notify(text) {
  const el = $("#notice");
  el.textContent = text; el.classList.add("on");
  clearTimeout(noticeTimer);
  noticeTimer = setTimeout(() => el.classList.remove("on"), 4000);
}

function updateStats() {
  const s = store.stats();
  document.body.classList.toggle("has-docs", s.files > 0 || processing.size > 0);
}

function setSemanticAllowed(on) {
  semanticAllowed = on;
  try { on ? localStorage.setItem("ls-adv-semantic", "1") : localStorage.removeItem("ls-adv-semantic"); } catch { /* no storage */ }
  els.optSemantic.checked = on;
  els.modes.querySelector('[data-mode="semantic"]').classList.toggle("hidden", !on);
  if (on) setMode("semantic");
  else {
    semantic.disable();
    if (mode === "semantic") setMode("regex");
  }
}

function setMode(m) {
  if (m === "semantic" && !semanticAllowed) m = "regex";
  mode = m;
  try { localStorage.setItem("ls-mode", m); } catch { /* no storage */ }
  els.modes.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.mode === m));
  els.ciWrap.classList.toggle("hidden", m !== "regex");
  els.q.placeholder = {
    regex: "Words or regex",
    fuzzy: "Words, typos allowed",
    semantic: "Describe what you're looking for",
  }[m];
  scheduleSearch();
}

// ---------- wiring ----------

const scrolled = {};            // tab -> where it was left
function switchTab(name) {
  scrolled[document.querySelector(".tab.active").dataset.tab] = scrollY;
  document.querySelectorAll(".tab").forEach((t) => t.classList.toggle("active", t.dataset.tab === name));
  $("#view-search").classList.toggle("hidden", name !== "search");
  $("#view-library").classList.toggle("hidden", name !== "library");
  $("#view-insights").classList.toggle("hidden", name !== "insights");
  insightsView.show(name === "insights");
  if (name === "library") renderLibrary();
  if (name === "search") docGrid.schedule();
  scrollTo(0, scrolled[name] || 0);
}

async function boot() {
  document.querySelectorAll(".tab").forEach((t) => (t.onclick = () => switchTab(t.dataset.tab)));
  els.modes.querySelectorAll("button").forEach((b) => (b.onclick = () => { setMode(b.dataset.mode); els.q.focus(); }));
  els.optSemantic.checked = semanticAllowed;
  els.modes.querySelector('[data-mode="semantic"]').classList.toggle("hidden", !semanticAllowed);
  setMode(mode);
  const toggleAdv = (open) => {
    els.advPop.classList.toggle("hidden", !open);
    els.advBtn.setAttribute("aria-expanded", String(open));
  };
  els.advBtn.onclick = (e) => { e.stopPropagation(); toggleAdv(els.advPop.classList.contains("hidden")); };
  els.optSemantic.onchange = () => setSemanticAllowed(els.optSemantic.checked);
  document.addEventListener("click", (e) => { if (!e.target.closest(".adv")) toggleAdv(false); });

  const dz = els.dropzone;
  const prevent = (e) => { e.preventDefault(); e.stopPropagation(); };
  ["dragenter", "dragover"].forEach((ev) => document.addEventListener(ev, (e) => { prevent(e); if (e.dataTransfer?.types.includes("Files")) document.body.classList.add("dragging"); }));
  ["dragleave", "drop"].forEach((ev) => document.addEventListener(ev, (e) => { prevent(e); if (ev === "drop" || !e.relatedTarget) document.body.classList.remove("dragging"); }));
  document.addEventListener("drop", async (e) => {
    const files = await droppedFiles(e.dataTransfer);
    if (files.length) { switchTab("search"); processFiles(files); }
  });
  const folderInput = $("#folder-input");
  dz.onclick = (e) => (e.target.closest("[data-folder]") ? folderInput : els.fileInput).click();
  for (const inp of [els.fileInput, folderInput]) inp.onchange = () => { processFiles([...inp.files]); inp.value = ""; };

  document.addEventListener("keydown", (e) => {
    const open = !els.viewer.classList.contains("hidden");
    if (e.key === "Escape" && !els.advPop.classList.contains("hidden")) { els.advPop.classList.add("hidden"); els.advBtn.setAttribute("aria-expanded", "false"); return; }
    if (open) {
      if (e.key === "Escape") closeViewer();
      else if (e.key === "ArrowRight" || e.key === "j") stepViewer(1);
      else if (e.key === "ArrowLeft" || e.key === "k") stepViewer(-1);
      else return;
      e.preventDefault();
      return;
    }
    if (e.key === "Escape" && document.activeElement === els.q) els.q.blur();
    if (e.key === "/" && !/^(INPUT|TEXTAREA)$/.test(document.activeElement?.tagName)) {
      e.preventDefault();
      switchTab("search");
      els.q.focus(); els.q.select();
    }
  });

  let debounce = null;
  els.q.addEventListener("input", () => {
    clear.classList.toggle("hidden", !els.q.value);
    clearTimeout(debounce);
    debounce = setTimeout(scheduleSearch, mode === "semantic" ? 350 : 80);
  });
  els.ci.addEventListener("change", scheduleSearch);
  els.results.addEventListener("click", (e) => {
    const row = e.target.closest(".res");
    if (row && !getSelection().toString()) openViewer(pageKey(store.docs[+row.dataset.doc]), +row.dataset.doc);
  });
  els.results.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && e.target.matches(".res")) { e.preventDefault(); e.target.click(); } });
  const clear = $("#q-clear");
  clear.onclick = () => { els.q.value = ""; clear.classList.add("hidden"); scheduleSearch(); els.q.focus(); };
  els.libTable.addEventListener("click", (e) => {
    if (e.target.dataset?.open) return openViewer(`${e.target.dataset.open}:0`);
    const id = e.target.dataset?.del;
    if (id && confirm(`Delete ${store.files.get(id)?.name}?`)) {
      fileHandles.delete(id);
      pool.cancel(id);
      store.deleteFile(id).then(() => { semantic.onFileDeleted(id); insights.forget(id); renderLibrary(); scheduleSearch(); });
    }
  });
  els.exportBtn.onclick = exportDump;
  els.parquetBtn.onclick = exportParquet;
  els.importBtn.onclick = () => els.importFile.click();
  els.importFile.onchange = () => { if (els.importFile.files[0]) importDump(els.importFile.files[0]); els.importFile.value = ""; };
  els.clearBtn.onclick = () => {
    if (confirm(`Delete all ${store.files.size} documents? This can't be undone.`)) { fileHandles.clear(); for (const id of store.files.keys()) pool.cancel(id); store.clearAll(); semantic.clear(); insights.forget(); }
  };

  store.addEventListener("docs", () => { updateStats(); if (els.q.value.trim() && mode !== "semantic") scheduleSearch(); docGrid.schedule(); });
  store.addEventListener("files", () => { updateStats(); if (!$("#view-library").classList.contains("hidden")) renderLibrary(); docGrid.schedule(); });

  // OCR loads while the library opens; the setup panel says how far along it is.
  const setup = new Setup($("#setup"));
  pool.onProgress = (p) => { if (starting) setup.set("reader", p < 1 ? "download" : "start", p < 1 ? p : 0); };
  starting = pool.start();
  starting.catch(() => {});
  await store.init();
  window.__store = store; // debug: inspect docs/pages in devtools
  window.__semantic = semantic;
  window.__insights = insights; window.__pool = pool; window.__add = processFiles;
  updateStats();
  if (semanticAllowed) semantic.init();

  gpu = await GpuSearch.create();

  insights.restore();
  try {
    await starting;
    starting = null;
    setup.set("reader", "ready");
    job.t0 = performance.now(); drawJob();         // waiting for setup is not reading time
    resumeUnfinished();
  } catch (e) {
    starting = null;
    console.error("OCR engine failed to load", e);
    setup.set("reader", "error");
  }
  // the entity model waits for OCR, so it can't slow down the first page
  await pool.all;
  insights.addEventListener("change", () => {
    const { state, loaded } = insights;
    if (state !== "idle") setup.set("names", state === "loading" ? (loaded < 1 ? "download" : "start") : state, state === "loading" ? loaded : 0);
  });
  insights.start(BASE).catch((e) => console.error("entity model failed to load", e));
}

boot();
