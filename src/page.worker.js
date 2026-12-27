// Page worker: owns one page end to end — read the PDF, take the text layer or
// render + OCR, order lines, classify blocks. Nothing touches the main thread,
// so throughput scales with the number of workers (see pool.js).
//
//   {cmd:'init', base, webgpu, threads, assets} -> {eps}   (assets: Blobs, see pool.js)
//   posts {need: name} for a model it wants later; the pool answers {cmd:'asset', name, blob}
//   {cmd:'open', docId, file}                -> {pages, kind}
//   {cmd:'page', docId, file, page, force, markdown} -> {lines, blocks:[{label,n}], mode, w, h, timings, insights, markdown?}
//   {cmd:'close', docId}
import * as ort from "../vendor/ort/ort.webgpu.min.mjs";
import { OcrEngine } from "./ocr.js";
import { GpuRecogniser } from "./rec-gpu.js";
import { rgbaToGray } from "./image.js";
import { analysePage, compact } from "./analyse.js";
import { openPdf, blobSource, pageTextRuns, textLayerOk, runsToLines, renderGray } from "./pdf-extract.js";

export const DPI = 200;
const MAX_SIDE = 4400;        // oversized scans/plans: more pixels cost time, not accuracy
const SMALL = 1 << 22;        // PDFs up to this size are read whole: a file.slice() blocks for several ms
const MAX_OPEN = 2;           // PDFs kept open per worker

let engine = null, eps = ["wasm"];
const docs = new Map();       // docId -> Promise<pdf>, most recent last
let canvas = null, ctx = null;

async function init({ base, webgpu = false, threads = 1, assets }) {
  ort.env.wasm.wasmPaths = { mjs: base + "vendor/ort/ort-wasm-simd-threaded.asyncify.mjs", wasm: URL.createObjectURL(assets.wasm) };
  // The pool provides the parallelism. One thread per worker beats threading
  // inside a session, and needs no cross-origin isolation.
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads : 1;
  ort.env.logLevel = "error";
  eps = webgpu && navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  const meta = JSON.parse(await assets.meta.text());
  // Strictly one at a time: with the WebGPU EP, session creation suspends
  // inside an asyncify'd wasm call, and re-entering the module while it is
  // suspended corrupts its heap ("memory access out of bounds" in _malloc).
  // The reading-order net is tiny and its shape changes every page: CPU wins.
  // Recognisers run on our own GPU code when they can (rec-gpu.js), and need a
  // device, which exists once the first session (det) does.
  const open = async (key, blob) => {
    const bytes = new Uint8Array(await blob.arrayBuffer());
    if (key.startsWith("rec") && eps[0] === "webgpu") {
      try { return await GpuRecogniser.open(await ort.env.webgpu.device, bytes); } catch (e) { console.warn("own GPU recogniser unavailable, using onnxruntime", e); }
    }
    return ort.InferenceSession.create(bytes, { executionProviders: key === "order" ? ["wasm"] : eps, graphOptimizationLevel: "all" });
  };
  const s = {};
  for (const key of ["det", "rec", "order", "orient", "script"]) s[key] = await open(key, assets[key]);
  engine = new OcrEngine(ort, s, meta);
  // a third of the download, and most people never need it
  engine.loadCjk = async () => open("recCjk", await need("recCjk"));
  engine.gpu = eps[0] === "webgpu";
  return { eps };
}

const waiting = new Map();
const need = (name) => new Promise((res, rej) => { waiting.set(name, { res, rej }); self.postMessage({ need: name }); });

const isPdf = (f) => f.type === "application/pdf" || /\.pdf$/i.test(f.name || "");

function pdfOf(docId, file) {
  let p = docs.get(docId);
  if (p) docs.delete(docId);
  else p = file.size <= SMALL ? file.arrayBuffer().then((b) => openPdf(b)) : openPdf(null, blobSource(file));
  docs.set(docId, p);
  while (docs.size > MAX_OPEN) closeDoc(docs.keys().next().value);
  return p;
}

function closeDoc(docId) {
  const p = docs.get(docId);
  docs.delete(docId);
  p?.then((d) => d.destroy(), () => {});
}

function surface() {
  if (!canvas) {
    canvas = new OffscreenCanvas(1, 1);
    ctx = canvas.getContext("2d", { willReadFrequently: true });
  }
  return [canvas, ctx];
}

async function ocrGray({ gray, w, h }) {
  const r = await engine.ocrPage(gray, w, h, true);
  return { ...r, mode: "ocr", w, h };
}

/** Boxes back to full-size page pixels after OCR on a capped image. */
function unscale(r, k) {
  for (const l of r.lines) l.box = l.box.map((v) => v / k);
  for (const b of r.blocks) b.bbox = b.bbox.map((v) => v / k);
}

async function doPage({ docId, file, page: i, force }) {
  const t0 = performance.now();
  if (!isPdf(file)) {
    const bmp = await createImageBitmap(file);
    const [cv, cx] = surface(), W = bmp.width, H = bmp.height, k = Math.min(1, MAX_SIDE / Math.max(W, H));
    const w = Math.max(1, Math.round(W * k)), h = Math.max(1, Math.round(H * k));
    cv.width = w; cv.height = h;
    cx.drawImage(bmp, 0, 0, w, h);
    bmp.close();
    const r = await ocrGray({ gray: rgbaToGray(cx.getImageData(0, 0, w, h).data, w, h), w, h });
    if (k < 1) unscale(r, k);
    r.w = W; r.h = H;
    return r;
  }
  const page = await (await pdfOf(docId, file)).getPage(i + 1);
  try {
    const vp = page.getViewport({ scale: DPI / 72 });
    if (force !== "ocr") {
      const tl = await pageTextRuns(page, vp).catch(() => null);
      if (tl && textLayerOk(tl)) {
        const { boxes, texts, contentIdx, cells } = runsToLines(tl.runs, ...(force || "").split(":").slice(2).map(Number));
        if (texts.length) {
          const r = await engine.orderAndLayout(boxes, texts, vp.width, vp.height, { contentOrder: true, contentIdx, cells, gap: +(force || "").split(":")[1] || undefined });
          return { ...r, mode: "text", w: vp.width, h: vp.height, timings: { total_ms: performance.now() - t0 } };
        }
      }
    }
    // OCR at 200 dpi, but report boxes in 200-dpi space even if we had to cap it
    const k = Math.min(1, MAX_SIDE / Math.max(vp.width, vp.height));
    const img = await renderGray(page, (DPI / 72) * k, ...surface());
    const render_ms = performance.now() - t0;
    const r = await ocrGray(img);
    if (k < 1) unscale(r, k);
    r.w = vp.width; r.h = vp.height;
    r.timings.render_ms = render_ms; r.timings.total_ms += render_ms;
    return r;
  } finally {
    page.cleanup();
  }
}

const COMMANDS = {
  init,
  open: async ({ docId, file }) => (isPdf(file) ? { pages: (await pdfOf(docId, file)).numPages, kind: "pdf" } : { pages: 1, kind: "image" }),
  page: async (d) => {
    const { markdown, blocks, prof, ...r } = await doPage(d);
    const c = compact(r.lines, blocks.map((b) => ({ label: b.label, n: b.text.split("\n").length, ...(b.table ? { table: b.table } : {}) })));
    return { ...r, ...c, insights: analysePage(c.lines, c.blocks), ...(d.markdown ? { markdown, prof } : {}) };
  },
  close: ({ docId }) => (closeDoc(docId), {}),
};

self.onmessage = async ({ data: d }) => {
  if (d.cmd === "asset") { const w = waiting.get(d.name); waiting.delete(d.name); return d.blob ? w?.res(d.blob) : w?.rej(new Error(d.error)); }
  try {
    self.postMessage({ id: d.id, ok: true, ...(await COMMANDS[d.cmd](d)) });
  } catch (e) {
    self.postMessage({ id: d.id, ok: false, error: String((e && e.stack) || e) });
  }
};
