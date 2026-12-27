// Dev-only: the hand-written entity model against onnxruntime, same passages.
//   await nerCompare({n: 60})                  speed, and how far the scores differ
//   await nerCompare({trace: true, ref: false})  GPU time of each step
//   {full: true} runs it in full precision
import { Tokenizer } from "../vendor/tokenizers.min.mjs";
import { WordTokenizer, encodeRow, collate, decodeSpans } from "../src/ner.js";
import { GpuNer } from "../src/ner-gpu.js";
export const LABELS = ["person", "organization", "location", "product", "law or standard"];
/** Real text of a few hard pages, cut into model-sized passages. */
export async function texts(n = 120, words = 180) {
  const { pageTextRuns, runsToLines, openPdf, blobSource } = await import("../src/pdf-extract.js"), all = await (await fetch("_hard/olmocr/index.json")).json(); let out = [];
  for (let i = 0; out.length < n && i < all.length; i += 7) try { const pdf = await openPdf(null, blobSource(await (await fetch("_hard/olmocr/pdfs/" + all[i].pdf.split("/").map(encodeURIComponent).join("/"))).blob())), pg = await pdf.getPage(1); const w = (await pg.getTextContent()).items.map((x) => x.str).join(" ").split(/\s+/).filter(Boolean); for (let k = 0; k + 40 < w.length; k += words) out.push(w.slice(k, k + words).join(" ")); } catch {}
  return out.slice(0, n);
}
window.nerCompare = async ({ n = 60, reps = 3, ref = true, full = false, trace = false, streams = 0 } = {}) => {
  const get = (f) => fetch("../models/ner/" + f), bytes = async (f) => new Uint8Array(await (await get(f)).arrayBuffer());
  const wt = new WordTokenizer(new Tokenizer(await (await get("tokenizer.json")).json(), await (await get("tokenizer_config.json")).json()));
  const [encoder, head, wx, lstm] = await Promise.all(["encoder.onnx", "head.onnx", "wx.onnx", "lstm.bin"].map(bytes));
  let t = performance.now(); const net = await GpuNer.open({ encoder, head, wx, lstm }, { full, streams, features: trace ? ["timestamp-query"] : [] }), load = performance.now() - t;
  const rows = (await texts(n)).map((x) => encodeRow(wt, x, LABELS)).sort((a, b) => b.ids.length - a.ids.length), batches = [];
  let sum = 1e9; for (const r of rows) { if (sum + r.ids.length + 8 > 6144) { batches.push([]); sum = 0; } batches.at(-1).push(r); sum += r.ids.length + 8; }
  await net.run(batches[0], LABELS.length);
  let mine, best = 1e9; for (let i = 0; i < reps; i++) { t = performance.now(); mine = []; for (const b of batches) mine.push(...(await net.run(b, LABELS.length))); best = Math.min(best, performance.now() - t); }
  const words = rows.reduce((s, r) => s + r.words.length, 0), out = { half: net.half, load: Math.round(load), rows: rows.length, words, batches: batches.length, gpuMs: Math.round(best), gpuWordsPerS: Math.round(words / best * 1000), finite: mine.every((a) => a.every(Number.isFinite)) };
  if (trace) {                                             // GPU time per kind of step, best of a few runs
    const dev = net.device, N = net.steps.length, qs = dev.createQuerySet({ type: "timestamp", count: 2 * N }), qb = dev.createBuffer({ size: 16 * N, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), qr = dev.createBuffer({ size: 16 * N, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }), plain = net.encode; let b = Array(N).fill(1e9);
    net.encode = function (enc, count) { this.steps.forEach(([p, g, c], i) => { const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } }); pass.setPipeline(this.pipes[p]); pass.setBindGroup(0, g); pass.dispatchWorkgroups(...count[c]); pass.end(); }); enc.resolveQuerySet(qs, 0, 2 * N, qb, 0); enc.copyBufferToBuffer(qb, 0, qr, 0, 16 * N); };
    for (let k = 0; k < 8; k++) { await net.run(batches[0], LABELS.length); await qr.mapAsync(1); const d = new BigInt64Array(qr.getMappedRange().slice(0)); qr.unmap(); b = b.map((v, i) => Math.min(v, Number(d[2 * i + 1] - d[2 * i]) / 1e6)); }
    net.encode = plain; const by = {}; net.steps.forEach(([p], i) => (by[p] = (by[p] || 0) + b[i])); out.batch0 = { rows: batches[0].length, tokens: batches[0].reduce((s, r) => s + r.ids.length, 0), words: batches[0].reduce((s, r) => s + r.words.length, 0), longest: Math.max(...batches[0].map((r) => r.words.length)) };
    out.ms = Object.fromEntries(Object.entries(by).map(([k, v]) => [k, +v.toFixed(1)])); out.sum = Math.round(b.reduce((a, x) => a + x));
  }
  if (!ref) return out;
  // reference: plain onnxruntime on the CPU, one row at a time so nothing is padded
  const ort = await import("../vendor/ort/ort.webgpu.min.mjs"); ort.env.wasm.wasmPaths = new URL("../vendor/ort/", location.href).href; ort.env.wasm.numThreads = 1; ort.env.logLevel = "error";
  const open = (b) => ort.InferenceSession.create(b, { graphOptimizationLevel: "all", extra: { session: { disable_quant_qdq: "1" } }, executionProviders: ["wasm"] });
  const E = await open(encoder), L = await open(await bytes("lstm.onnx")), H = await open(head), I = (d, dims) => new ort.Tensor("int64", d, dims);
  let max = 0, near = 0, flips = 0, cells = 0, spans = 0, spanDiff = 0; t = performance.now(); let done = 0;
  for (let i = 0; i < rows.length && performance.now() - t < 25000; i += Math.max(1, Math.floor(rows.length / 24))) {
    const r = rows[i], c = collate([r]), { words: w, labels: l } = await E.run({ input_ids: I(c.ids, [1, c.L]), attention_mask: I(c.att, [1, c.L]), word_idx: I(c.wi, [1, c.W]), label_idx: I(c.li, [1, c.C]) });
    const { rnn } = await L.run({ words: w, lens: new ort.Tensor("int32", Int32Array.from(c.lens), [1]) }), { logits } = await H.run({ rnn, labels: l }), a = logits.data, b = mine[i]; done++;
    for (let k = 0; k < a.length; k++) { const d = Math.abs(a[k] - b[k]); max = Math.max(max, d); if (Math.abs(a[k]) < 3) near = Math.max(near, d); cells++; if (a[k] > 0 !== b[k] > 0) flips++; }
    const f = (x) => decodeSpans(x, [1, c.W, c.C, 3], [r], LABELS, 0.5)[0].map((s) => s.start + "-" + s.end + s.label), A = f(a), B = f(b); spans += A.length; spanDiff += A.filter((x) => !B.includes(x)).length + B.filter((x) => !A.includes(x)).length;
  }
  return { ...out, checkedRows: done, cells, maxDiff: +max.toFixed(4), maxDiffNearThreshold: +near.toFixed(4), signFlips: flips, spans, spanDiff };
};
/** GPU time per kind of step for `rows` passages of real text, cut to `words` words each. */
window.nerSteps = async ({ shapes = [[1, 200], [5, 200], [10, 200], [20, 200], [40, 200], [40, 100]], url = "../src/ner-gpu.js", reps = 7, streams = 0 } = {}) => {
  const { GpuNer: G } = await import(new URL(url, location.href).href), get = (f) => fetch("../models/ner/" + f), bytes = async (f) => new Uint8Array(await (await get(f)).arrayBuffer());
  const wt = new WordTokenizer(new Tokenizer(await (await get("tokenizer.json")).json(), await (await get("tokenizer_config.json")).json())), [encoder, head, wx, lstm] = await Promise.all(["encoder.onnx", "head.onnx", "wx.onnx", "lstm.bin"].map(bytes));
  const net = await G.open({ encoder, head, wx, lstm }, { streams, features: ["timestamp-query"] }), dev = net.device, all = (await texts(80, 400)).filter((x) => x.split(/\s+/).length > 210), out = {};
  const plain = net.encode; let qs, qb, qr, N;
  net.encode = function (enc, count) { const steps = this.steps; N = steps.length; qs ||= dev.createQuerySet({ type: "timestamp", count: 2 * N }); qb ||= dev.createBuffer({ size: 16 * N, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }); qr ||= dev.createBuffer({ size: 16 * N, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); this.kinds = steps.map((s) => s[0]);
    steps.forEach(([p, g, c], i) => { const pass = enc.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 2 * i, endOfPassWriteIndex: 2 * i + 1 } }); pass.setPipeline(this.pipes[p]); pass.setBindGroup(0, g); pass.dispatchWorkgroups(...count[c]); pass.end(); }); enc.resolveQuerySet(qs, 0, 2 * N, qb, 0); enc.copyBufferToBuffer(qb, 0, qr, 0, 16 * N); };
  for (const [n, w] of shapes) {
    const rows = Array.from({ length: n }, (_, i) => encodeRow(wt, all[i % all.length].split(/\s+/).slice(0, w).join(" "), LABELS)); let best = null;
    for (let k = 0; k < reps; k++) { await net.run(rows, LABELS.length); await qr.mapAsync(1); const d = new BigInt64Array(qr.getMappedRange().slice(0)); qr.unmap(); const v = net.kinds.map((_, i) => Number(d[2 * i + 1] - d[2 * i]) / 1e6); best = best ? best.map((x, i) => Math.min(x, v[i])) : v; }
    const by = {}; net.kinds.forEach((p, i) => (by[p] = (by[p] || 0) + best[i])); out[`${n}x${w}`] = { words: rows.reduce((s, r) => s + r.words.length, 0), longest: Math.max(...rows.map((r) => r.words.length)), sum: +best.reduce((a, b) => a + b).toFixed(1), ...Object.fromEntries(Object.entries(by).map(([k, v]) => [k, +v.toFixed(1)])) };
  }
  dev.destroy(); return out;
};
