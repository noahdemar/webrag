// Dev-only: rec-gpu.js against onnxruntime on the real line crops of a few hard pages.
import * as ort from "../vendor/ort/ort.webgpu.min.mjs";
import { OcrEngine, gpuBatches, padBatch } from "../src/ocr.js";
import { GpuRecogniser } from "../src/rec-gpu.js";
import { openPdf, blobSource, renderGray } from "../src/pdf-extract.js";
window.recCompare = async ({ pages = 6, model = "rec", reps = 5 } = {}) => {
  ort.env.wasm.wasmPaths = new URL("../vendor/ort/", location.href).href; ort.env.wasm.numThreads = 1; ort.env.logLevel = "error";
  const open = (f, ep = ["webgpu"]) => ort.InferenceSession.create(`../models/${f}.onnx`, { executionProviders: ep, graphOptimizationLevel: "all" });
  const rec = await open(model), S = { det: await open("det"), rec, order: await open("order", ["wasm"]), orient: await open("orient") };
  const meta = await (await fetch("../models/meta.json")).json(), e = new OcrEngine(ort, S, meta); e.gpu = true;
  const dev = await ort.env.webgpu.device; dev.addEventListener("uncapturederror", (x) => console.error("GPU", x.error.message));
  const t0 = performance.now(), g = await GpuRecogniser.open(dev, new Uint8Array(await (await fetch(`../models/${model}.onnx`)).arrayBuffer())), load = performance.now() - t0;
  const all = await (await fetch("_hard/olmocr/index.json")).json(), step = Math.floor(all.length / pages), rows = [];
  let same = 0, n = 0, steps = 0, diffIds = 0, maxConf = 0;
  for (let p = 0; p < pages; p++) {
    let crops; const real = e.hanziLines; e.s.script = {}; e.loadCjk = 1; e.hanziLines = async (c) => { crops = c; return c.map(() => false); };
    const cv = document.createElement("canvas"), pdf = await openPdf(null, blobSource(await (await fetch("_hard/olmocr/pdfs/" + all[p * step].pdf.split("/").map(encodeURIComponent).join("/"))).blob()));
    const im = await renderGray(await pdf.getPage(1), 200 / 72, cv, cv.getContext("2d", { willReadFrequently: true })); await e.ocrPage(im.gray, im.w, im.h, true); e.hanziLines = real;
    if (!crops?.length) continue;
    const old = async () => { const out = []; for (const part of gpuBatches(crops.map((c) => c.w))) { const b = part.map((i) => crops[i]), { arr, widths, Wm } = padBatch(b); const r = await rec.run({ x: new ort.Tensor("float32", arr, [b.length, 1, 32, Wm]), widths: new ort.Tensor("int64", widths, [b.length]) }), o = rec.outputNames.map((k) => r[k]), T = o[0].dims[1]; const id = o.find((t) => t.dims.length === 2 && t.type !== "float32").data, pr = o.find((t) => t.dims.length === 2 && t.type === "float32").data, ln = o.find((t) => t.dims.length === 1).data; part.forEach((j, k) => { const L = Number(ln[k]); out[j] = { ids: Array.from(id.slice(k * T, k * T + L), Number), conf: pr.slice(k * T, k * T + L) }; }); } return out; };
    let A, B, ta = [], tb = [];
    for (let i = 0; i < reps; i++) { let t = performance.now(); A = await old(); ta.push(performance.now() - t); t = performance.now(); B = await g.run(crops); tb.push(performance.now() - t); }
    A.forEach((a, i) => { n++; const b = B[i]; let d = a.ids.length !== b.ids.length ? 1e6 : 0; a.ids.forEach((v, t) => { steps++; if (v !== b.ids[t]) d++; else maxConf = Math.max(maxConf, Math.abs(a.conf[t] - b.conf[t])); }); diffIds += d; if (!d) same++; });
    const med = (x) => +x.sort((p, q) => p - q)[x.length >> 1].toFixed(1); rows.push([crops.length, crops.reduce((s, c) => s + c.w, 0), med(ta), med(tb), +Math.min(...tb).toFixed(1)]);
  }
  return { load: Math.round(load), lines: n, same, steps, diffIds, maxConf, "rows [lines, columns, ort ms, new ms, new min]": rows };
};
