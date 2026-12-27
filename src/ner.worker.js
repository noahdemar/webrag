// Entity worker. Model weights are served with the app (models/ner/) and kept in
// Cache Storage, so after the first load it works offline.
//   {cmd:'init', base, webgpu}                     -> {eps}
//   {cmd:'ner', texts:[...], labels, threshold}    -> {spans:[[{start,end,label,score}]]}
import { Tokenizer } from "../vendor/tokenizers.min.mjs";
import { GpuNer } from "./ner-gpu.js";
import { WordTokenizer, encodeRow, collate, decodeSpans } from "./ner.js";

const CACHE = "webrag-ner-v2";
const CELLS = { gpu: 12288, cpu: 6144 };        // tokens per batch
let net = null, wt = null, base = "", threads = 0, ready = Promise.resolve();

const TOTAL = 48.2e6;          // bytes of everything below, for the progress figure
let loaded = 0, told = 0;
function arrived(n) {
  loaded += n;
  const p = Math.min(0.99, loaded / TOTAL);
  if (p - told >= 0.01) { told = p; self.postMessage({ progress: p }); }
}

async function cached(url) {
  const store = await caches.open(CACHE).catch(() => null);
  const hit = await store?.match(url);
  if (hit) return hit;
  const got = await fetch(url);
  if (!got.ok) throw new Error(`could not load ${url} (${got.status})`);
  const r = new Response(got.body.pipeThrough(new TransformStream({ transform(part, out) { arrived(part.length); out.enqueue(part); } })), { headers: { "content-type": got.headers.get("content-type") || "" } });
  await store?.put(url, r.clone()).catch(() => {});
  return r;
}

const get = (f) => cached(`${base}models/ner/${f}`), bytes = async (f) => new Uint8Array(await (await get(f)).arrayBuffer());

async function init(o) {
  base = o.base; threads = o.threads;
  const [tok, cfg] = await Promise.all([get("tokenizer.json").then((r) => r.json()), get("tokenizer_config.json").then((r) => r.json())]);
  wt = new WordTokenizer(new Tokenizer(tok, cfg));
  // half precision, full precision, then the CPU: the first that gets a simple
  // sentence right (drivers have been known to accept a shader and miscompute it)
  for (const open of o.webgpu && navigator.gpu ? [openGpu, () => openGpu({ full: true }), openCpu] : [openCpu]) {
    try {
      net = await open();
      const [found] = await run(["Warm up in Paris."], ["location"], 0.5);
      if (found.length !== 1 || found[0].start !== 11 || found[0].end !== 16) throw new Error("self-test failed");
      return { eps: [net.name] };
    } catch (e) {
      if (open === openCpu) throw e;
      net?.device?.destroy(); net = null;
      console.warn("entity model: WebGPU failed, trying the next option", e);
    }
  }
}

async function openGpu(options) {
  const [encoder, head, wx, lstm] = await Promise.all(["encoder.onnx", "head.onnx", "wx.onnx", "lstm.bin"].map(bytes));
  self.postMessage({ progress: 1 });
  const g = await GpuNer.open({ encoder, head, wx, lstm }, options);
  return { name: "webgpu", device: g.device, cells: CELLS.gpu, forward: async (rows, C) => (await g.run(rows, C)).map((data, i) => [data, [1, rows[i].words.length, C, 3]]) };
}

/** The same model through onnxruntime, in three parts (tools/build_ner.py). */
async function openCpu() {
  const ort = await import("../vendor/ort/ort.webgpu.min.mjs");
  ort.env.wasm.wasmPaths = base + "vendor/ort/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads || Math.min(4, navigator.hardwareConcurrency || 4) : 1;
  ort.env.logLevel = "error";
  // weights ship as int8 and are expanded to float once, while loading
  const open = async (f) => ort.InferenceSession.create(await bytes(f), { graphOptimizationLevel: "all", extra: { session: { disable_quant_qdq: "1" } }, executionProviders: ["wasm"] });
  const encoder = await open("encoder.onnx"), lstm = await open("lstm.onnx"), head = await open("head.onnx");
  return {
    name: "wasm", cells: CELLS.cpu,
    async forward(rows) {
      const c = collate(rows), { n, L, W, C } = c, T = (d, dims) => new ort.Tensor("int64", d, dims);
      const { words, labels } = await encoder.run({ input_ids: T(c.ids, [n, L]), attention_mask: T(c.att, [n, L]), word_idx: T(c.wi, [n, W]), label_idx: T(c.li, [n, C]) });
      const { rnn } = await lstm.run({ words, lens: new ort.Tensor("int32", Int32Array.from(c.lens), [n]) });
      const { logits } = await head.run({ rnn, labels }), size = W * C * 3;
      return rows.map((_, i) => [logits.data.subarray(i * size, (i + 1) * size), [1, W, C, 3]]);
    },
  };
}

// Passages of all requests wait here together, and a batch is made whenever the model is
// free: longest first, so similar lengths share a batch and no passage waits long for
// another. Full batches matter: the LSTM costs about the same for 5 passages as for 30.
let waiting = [], busy = false;

async function pump() {
  if (busy) return;                                          // neither model can be re-entered
  busy = true;
  while (waiting.length) {
    const labels = waiting[0].labels, same = waiting.filter((p) => p.labels.join("|") === labels.join("|")).sort((a, b) => b.row.ids.length - a.row.ids.length);
    const part = []; let cells = 0;
    for (const p of same) { cells += p.row.ids.length; if (part.length && cells > net.cells) break; part.push(p); }
    const taken = new Set(part); waiting = waiting.filter((p) => !taken.has(p));
    try {
      const o = await net.forward(part.map((p) => p.row), labels.length);
      o.forEach(([data, dims], k) => part[k].res(decodeSpans(data, dims, [part[k].row], labels, part[k].threshold)[0]));
    } catch (e) { part.forEach((p) => p.rej(e)); }
  }
  busy = false;
}

async function run(texts, labels, threshold) {
  const spans = texts.map((t) => {
    const row = encodeRow(wt, t, labels);
    return row.words.length ? new Promise((res, rej) => waiting.push({ row, labels, threshold, res, rej })) : [];
  });
  pump();
  // wait for all of them even if one fails, so a retry never overlaps what it replaces
  const got = await Promise.allSettled(spans), bad = got.find((r) => r.status === "rejected");
  if (bad) throw bad.reason;
  return got.map((r) => r.value);
}

let moving = null;             // the switch to the CPU, once
const COMMANDS = {
  init,
  ner: async ({ texts, labels, threshold = 0.5 }) => {
    const t0 = performance.now(), used = net; let spans;
    try { spans = await run(texts, labels, threshold); } catch (e) {
      if (!used.device) throw e;                             // the GPU went away or ran out of memory
      moving ||= (async () => { console.warn("entity model: GPU run failed, using the CPU", e); used.device.destroy(); net = await openCpu(); })();
      await moving; spans = await run(texts, labels, threshold);
    }
    return { spans, ms: performance.now() - t0 };
  },
  encode: async ({ text, labels }) => encodeRow(wt, text, labels),   // used by tests
};

self.onmessage = ({ data: d }) => {
  // requests may overlap (see pump), but none starts before the model is ready
  const go = async () => {
    try { self.postMessage({ id: d.id, ok: true, ...(await COMMANDS[d.cmd](d)) }); }
    catch (e) { self.postMessage({ id: d.id, ok: false, error: String((e && e.stack) || e) }); }
  };
  if (d.cmd === "init") ready = go(); else ready.then(go);
};
