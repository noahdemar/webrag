// Entity worker. Model weights are served with the app (models/ner/) and kept in
// Cache Storage, so after the first load it works offline.
//   {cmd:'init', base, webgpu}                     -> {eps}
//   {cmd:'ner', texts:[...], labels, threshold}    -> {spans:[[{start,end,label,score}]]}
import { Tokenizer } from "../vendor/tokenizers.min.mjs";
import { GpuNer } from "./ner-gpu.js";
import { WordTokenizer, encodeRow, collate, decodeSpans } from "./ner.js";

const CACHE = "webrag-ner-v2";
const MAX_CELLS = 6144;        // tokens per batch
let net = null, wt = null, base = "", threads = 0, busy = Promise.resolve();

async function cached(url) {
  const store = await caches.open(CACHE).catch(() => null);
  const hit = await store?.match(url);
  if (hit) return hit;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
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
  const g = await GpuNer.open({ encoder, head, wx, lstm }, options);
  return { name: "webgpu", device: g.device, forward: async (rows, C) => (await g.run(rows, C)).map((data, i) => [data, [1, rows[i].words.length, C, 3]]) };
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
    name: "wasm",
    async forward(rows) {
      const c = collate(rows), { n, L, W, C } = c, T = (d, dims) => new ort.Tensor("int64", d, dims);
      const { words, labels } = await encoder.run({ input_ids: T(c.ids, [n, L]), attention_mask: T(c.att, [n, L]), word_idx: T(c.wi, [n, W]), label_idx: T(c.li, [n, C]) });
      const { rnn } = await lstm.run({ words, lens: new ort.Tensor("int32", Int32Array.from(c.lens), [n]) });
      const { logits } = await head.run({ rnn, labels }), size = W * C * 3;
      return rows.map((_, i) => [logits.data.subarray(i * size, (i + 1) * size), [1, W, C, 3]]);
    },
  };
}

const prof = { tokenize: 0, model: 0, decode: 0, batches: 0 };
async function run(texts, labels, threshold) {
  for (const k in prof) prof[k] = 0;
  const t = performance.now();
  const rows = texts.map((t) => encodeRow(wt, t, labels));
  prof.tokenize = performance.now() - t;
  const spans = new Array(rows.length).fill(null).map(() => []);
  // longest first; similar lengths share a batch, so no sequence waits long for another
  const order = rows.map((_, i) => i).filter((i) => rows[i].words.length).sort((a, b) => rows[b].ids.length - rows[a].ids.length);
  for (let i = 0; i < order.length;) {
    const idx = order.slice(i, i + Math.max(1, Math.floor(MAX_CELLS / rows[order[i]].ids.length))); i += idx.length;
    const part = idx.map((k) => rows[k]), t0 = performance.now();
    const o = await net.forward(part, labels.length), t1 = performance.now();
    o.forEach(([data, dims], k) => (spans[idx[k]] = decodeSpans(data, dims, [part[k]], labels, threshold)[0]));
    prof.model += t1 - t0; prof.decode += performance.now() - t1; prof.batches++;
  }
  return spans;
}

const COMMANDS = {
  init,
  ner: async ({ texts, labels, threshold = 0.5 }) => {
    const t0 = performance.now(); let spans;
    try { spans = await run(texts, labels, threshold); } catch (e) {
      if (!net.device) throw e;                              // the GPU went away or ran out of memory
      console.warn("entity model: GPU run failed, using the CPU", e);
      net.device.destroy(); net = await openCpu(); spans = await run(texts, labels, threshold);
    }
    return { spans, ms: performance.now() - t0, prof: { ...prof } };
  },
  encode: async ({ text, labels }) => encodeRow(wt, text, labels),   // used by tests
};

self.onmessage = ({ data: d }) => {
  // one request at a time: a session can't be re-entered while it is running
  busy = busy.then(async () => {
    try { self.postMessage({ id: d.id, ok: true, ...(await COMMANDS[d.cmd](d)) }); }
    catch (e) { self.postMessage({ id: d.id, ok: false, error: String((e && e.stack) || e) }); }
  });
};
