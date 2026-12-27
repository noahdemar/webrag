// Page scheduler: many documents, many workers, one queue.
//
// Work is pulled a page at a time. A free worker stays on the PDF it already has
// open while that has pages left (opening is the expensive part), otherwise it
// joins the document with the fewest workers on it — so a 2-page letter isn't
// stuck behind an 800-page book, and the book still gets every idle core.
// A page that crashes, hangs or errors is retried once on a CPU worker; after
// that it is reported as failed and the rest of the job carries on.

// Startup is staged: every file is downloaded once and handed to the workers, one
// worker starts alone so the first page isn't competing with seven others to
// compile the same shaders, and the rest follow.

const PAGE_TIMEOUT = 90_000;

// name -> [path, MB] (sizes only drive the progress figure)
const CORE = {
  wasm: ["vendor/ort/ort-wasm-simd-threaded.asyncify.wasm", 26.8], meta: ["models/meta.json", 0.1], det: ["models/det.onnx", 0.4],
  rec: ["models/rec.onnx", 5], order: ["models/order.onnx", 3], orient: ["models/orient.onnx", 0.4], script: ["models/script.onnx", 0.2],
};
const LATER = { recCjk: "models/rec_cjk.onnx" };

async function download(url, onBytes, tries = 2) {
  let got = 0;
  try {
    const r = await fetch(url);
    if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
    const parts = [], rd = r.body.getReader();
    for (let x; !(x = await rd.read()).done;) { parts.push(x.value); got += x.value.length; onBytes?.(x.value.length); }
    return new Blob(parts, { type: url.endsWith(".wasm") ? "application/wasm" : "" });
  } catch (e) {
    if (tries <= 1) throw e;
    onBytes?.(-got);
    return download(url, onBytes, tries - 1);
  }
}

/** With WebGPU every worker uses it: on bench/hard.js a CPU worker needs 4-5x as
 *  long per page and takes the cores the GPU workers use to render, crop and
 *  decode. Each GPU worker holds 0.7-1 GB of GPU memory while busy, and
 *  browsers won't say how much there is, so go by the core count: eight workers on
 *  10+ core machines, half the cores on smaller ones. */
export function defaultPlan() {
  const cores = navigator.hardwareConcurrency || 4;
  const mem = navigator.deviceMemory || 8;          // GB, capped at 8 by browsers
  const cap = mem >= 8 ? 8 : Math.floor(mem);
  if (navigator.gpu) { const n = Math.max(1, Math.min(cap, cores >= 10 ? cores - 2 : cores >> 1)); return { gpu: n, total: n }; }
  return { gpu: 0, total: Math.max(1, Math.min(cores - 2, cap)) };
}

class PageWorker {
  constructor(pool, webgpu) {
    this.pool = pool; this.webgpu = webgpu;
    this.docId = null; this.busy = false; this.failures = 0;
    this.spawn();
  }
  spawn() {
    this.w = new Worker(new URL("./page.worker.js", import.meta.url), { type: "module" });
    this.pending = new Map(); this.seq = 0;
    this.w.onmessage = ({ data }) => {
      if (data.need) {
        const { w } = this, name = data.need;
        this.pool.later(name).then((blob) => w.postMessage({ cmd: "asset", name, blob }), (e) => w.postMessage({ cmd: "asset", name, error: String(e.message || e) }));
        return;
      }
      const p = this.pending.get(data.id);
      if (!p) return;
      this.pending.delete(data.id);
      data.ok ? p.res(data) : p.rej(new Error(data.error));
    };
    this.w.onerror = (e) => { e.preventDefault?.(); this.fail(new Error("page worker crashed: " + (e.message || "load error"))); };
    this.docId = null;
    this.up = false;          // takes no pages until it has loaded
    this.ready = this.pool.core().then((assets) => this.call("init", { base: this.pool.base, webgpu: this.webgpu, assets }));
    // after a second failure let pages through, so they get reported as failed
    this.ready.then(() => { this.up = true; }, () => { this.up = ++this.failures > 1; }).then(() => this.pool.pump());
  }
  fail(err) {
    this.dead = true;
    for (const p of this.pending.values()) p.rej(err);
    this.pending.clear();
  }
  call(cmd, args = {}, timeout = 0) {
    return new Promise((res, rej) => {
      const id = ++this.seq;
      const timer = timeout && setTimeout(() => this.fail(new Error(`page timed out after ${timeout / 1000}s`)), timeout);
      const done = (f) => (v) => { clearTimeout(timer); f(v); };
      this.pending.set(id, { res: done(res), rej: done(rej) });
      this.w.postMessage({ cmd, id, ...args });
    });
  }
  /** Replace a dead worker; a GPU worker that died comes back on the CPU. */
  revive() {
    this.w.terminate();
    this.dead = false; this.webgpu = false;
    this.spawn();
  }
  terminate() { this.w.terminate(); this.fail(new Error("stopped")); }
}

export class PagePool {
  constructor({ base, gpu, total } = {}) {
    const plan = defaultPlan();
    this.base = base || new URL("../", import.meta.url).href;
    this.gpu = gpu ?? plan.gpu; this.total = total ?? plan.total;
    this.workers = [];
    this.jobs = new Map();     // docId -> job
    this.files = {};           // downloads, by name
  }

  /** The files every worker needs, as Blobs. onProgress(0..1) while they arrive. */
  core() {
    return (this.files.core ||= (async () => {
      const all = Object.values(CORE).reduce((s, [, mb]) => s + mb * 1e6, 0); let got = 0;
      const add = (n) => { got += n; this.onProgress?.(Math.min(0.99, got / all)); };
      const files = Object.fromEntries(await Promise.all(Object.entries(CORE).map(async ([k, [path]]) => [k, await download(this.base + path, add)])));
      this.onProgress?.(1);
      return files;
    })().catch((e) => { this.files.core = null; throw e; }));
  }
  /** A model only some documents need. */
  later(name) {
    return (this.files[name] ||= download(this.base + LATER[name]).catch((e) => { this.files[name] = null; throw e; }));
  }

  /** Start one worker, then the others. Resolves when the first can take pages;
   *  `this.all` resolves once every worker has loaded or given up. */
  async start() {
    const spawn = (i) => {
      const w = new PageWorker(this, i < this.gpu);
      this.workers.push(w);
      return w.ready.catch(() => { w.revive(); return w.ready; });
    };
    await spawn(0);
    this.all = Promise.allSettled(Array.from({ length: this.total - 1 }, (_, i) => spawn(i + 1)));
    return { gpu: this.workers.filter((w) => w.webgpu).length, total: this.workers.length };
  }

  /** Queue a document. onOpen({pages}), then onPage(i, result) in completion
   *  order; pages in `skip` (a Set) are already done. Resolves {pages, failed:[{page,error}]} when every page is in. */
  add({ docId, file, force, markdown, skip = null, onOpen, onPage }) {
    return new Promise((res, rej) => {
      const job = { docId, file, force, markdown, skip, onOpen, onPage, res, rej, pages: -1, next: 0, retry: [], done: 0, active: 0, failed: [] };
      this.jobs.set(docId, job);
      this.pump();
    });
  }

  cancel(docId) {
    const j = this.jobs.get(docId);
    if (!j) return;
    this.jobs.delete(docId);
    j.rej(new Error("cancelled"));
  }

  hasWork(j, w) {
    if (j.pages < 0) return !j.opening;
    return j.next < j.pages || j.retry.some((r) => !w.webgpu || !this.workers.some((x) => !x.webgpu));
  }

  advance(j) { while (j.next < j.pages && j.skip?.has(j.next)) j.next++; }

  pick(w) {
    const mine = this.jobs.get(w.docId);
    if (mine && this.hasWork(mine, w)) return mine;
    let best = null;
    for (const j of this.jobs.values())
      if (this.hasWork(j, w) && (!best || j.active < best.active)) best = j;
    return best;
  }

  pump() {
    for (const w of this.workers) {
      if (w.busy || !w.up) continue;
      const j = this.pick(w);
      if (!j) continue;
      w.busy = true;
      this.step(w, j).finally(() => { w.busy = false; this.pump(); });
    }
  }

  async step(w, j) {
    j.active++;
    const opening = j.pages < 0;
    let retry = null, page = -1;
    if (opening) j.opening = true;
    else if (j.next < j.pages) { page = j.next++; this.advance(j); }
    else { retry = j.retry.shift(); page = retry.page; }
    try {
      try { await w.ready; } catch { w.revive(); await w.ready; }
      w.docId = j.docId;
      if (opening) {
        const r = await w.call("open", { docId: j.docId, file: j.file }, PAGE_TIMEOUT);
        await j.onOpen?.(r);
        j.pages = r.pages;
        for (const p of j.skip || []) if (p < j.pages) j.done++;
        this.advance(j);
      } else {
        const r = await w.call("page", { docId: j.docId, file: j.file, page, force: j.force, markdown: j.markdown }, PAGE_TIMEOUT);
        r.worker = w.webgpu ? "gpu" : "cpu";
        if (this.jobs.has(j.docId)) await j.onPage?.(page, r);
        j.done++;
      }
    } catch (e) {
      if (opening) { this.jobs.delete(j.docId); j.rej(e); }
      else if (!retry) j.retry.push({ page });
      else { j.failed.push({ page, error: String(e.message || e).slice(0, 300) }); j.done++; }
      if (w.dead) w.revive();
    } finally {
      j.active--;
      if (j.pages >= 0 && j.done === j.pages && this.jobs.delete(j.docId)) {
        for (const x of this.workers) if (x.docId === j.docId) { x.w.postMessage({ cmd: "close", id: 0, docId: j.docId }); x.docId = null; }
        j.res({ pages: j.pages, failed: j.failed });
      }
    }
  }

  stop() { this.workers.forEach((w) => w.terminate()); this.workers = []; }
}
