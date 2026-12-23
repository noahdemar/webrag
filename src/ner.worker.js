// Entity worker. Model weights are served with the app (models/ner/) and kept in
// Cache Storage, so after the first load it works offline.
//   {cmd:'init', base, webgpu}                     -> {eps}
//   {cmd:'ner', texts:[...], labels, threshold}    -> {spans:[[{start,end,label,score}]]}
import * as ort from "../vendor/ort/ort.webgpu.min.mjs";
import { Tokenizer } from "../vendor/tokenizers.min.mjs";
import { GpuLstm } from "./lstm-gpu.js";
import { WordTokenizer, encodeRow, collate, decodeSpans } from "./ner.js";

const CACHE = "webrag-ner-v2";
const MAX_CELLS = 6144;        // tokens per batch, padding included
// weights ship as int8 and are expanded to float once, while loading
const SESSION = { graphOptimizationLevel: "all", extra: { session: { disable_quant_qdq: "1" } } };
let net = null, wt = null, gpu = false, busy = Promise.resolve();

async function cached(url) {
  const store = await caches.open(CACHE).catch(() => null);
  const hit = await store?.match(url);
  if (hit) return hit;
  const r = await fetch(url);
  if (!r.ok) throw new Error(`could not load ${url} (${r.status})`);
  await store?.put(url, r.clone()).catch(() => {});
  return r;
}

async function init({ base, webgpu, threads }) {
  ort.env.wasm.wasmPaths = base + "vendor/ort/";
  ort.env.wasm.numThreads = self.crossOriginIsolated ? threads || Math.min(4, navigator.hardwareConcurrency || 4) : 1;
  ort.env.logLevel = "error";
  const get = (f) => cached(`${base}models/ner/${f}`);
  const [tok, cfg] = await Promise.all([get("tokenizer.json").then((r) => r.json()), get("tokenizer_config.json").then((r) => r.json())]);
  wt = new WordTokenizer(new Tokenizer(tok, cfg));
  for (const g of webgpu && navigator.gpu ? [true, false] : [false]) {
    try {
      gpu = g;
      net = await load(get);
      await run(["Warm up in Paris."], ["location"], 0.5);
      return { eps: [g ? "webgpu" : "wasm"] };
    } catch (e) {
      if (!g) throw e;
      console.warn("entity model: WebGPU failed, using the CPU", e);
    }
  }
}

/** The model comes in three parts (tools/build_ner.py): encoder -> LSTM -> head.
 *  On WebGPU the data stays on the GPU throughout. */
async function load(get) {
  const bytes = async (f) => (await get(f)).arrayBuffer();
  // sessions one at a time: see the note in page.worker.js
  const open = async (f, stay) => ort.InferenceSession.create(new Uint8Array(await bytes(f)), {
    ...SESSION, executionProviders: gpu ? ["webgpu", "wasm"] : ["wasm"], ...(gpu && stay ? { preferredOutputLocation: "gpu-buffer" } : {}),
  });
  const encoder = await open("encoder.onnx", true), head = await open("head.onnx", false);
  if (!gpu) return { encoder, head, lstm: await open("lstm.onnx") };
  const wx = await open("wx.onnx", true);
  return { encoder, head, wx, lstm: new GpuLstm(await ort.env.webgpu.device, await bytes("lstm.bin")) };
}

async function forward(c) {
  const T = (d, dims) => new ort.Tensor("int64", d, dims), { n, L, W, C } = c;
  const { words, labels } = await net.encoder.run({ input_ids: T(c.ids, [n, L]), attention_mask: T(c.att, [n, L]), word_idx: T(c.wi, [n, W]), label_idx: T(c.li, [n, C]) });
  if (!gpu) {
    const { rnn } = await net.lstm.run({ words, lens: new ort.Tensor("int32", Int32Array.from(c.lens), [n]) });
    return (await net.head.run({ rnn, labels })).logits;
  }
  const { wx } = await net.wx.run({ words });
  const buf = net.lstm.run(wx.gpuBuffer, n, W, c.lens);
  const rnn = ort.Tensor.fromGpuBuffer(buf, { dataType: "float32", dims: [n, W, 768] });
  const { logits } = await net.head.run({ rnn, labels });
  for (const t of [words, labels, wx]) t.dispose();
  buf.destroy();
  return logits;
}

const prof = { tokenize: 0, prep: 0, model: 0, decode: 0, batches: 0 };
async function run(texts, labels, threshold) {
  for (const k in prof) prof[k] = 0;
  const t = performance.now();
  const rows = texts.map((t) => encodeRow(wt, t, labels));
  prof.tokenize = performance.now() - t;
  const spans = new Array(rows.length).fill(null).map(() => []);
  // longest first; similar lengths share a batch so little is spent on padding
  const order = rows.map((_, i) => i).filter((i) => rows[i].words.length).sort((a, b) => rows[b].ids.length - rows[a].ids.length);
  for (let i = 0; i < order.length;) {
    const n = Math.max(1, Math.floor(MAX_CELLS / rows[order[i]].ids.length));
    const idx = order.slice(i, i + n); i += n;
    const part = idx.map((k) => rows[k]);
    const t0 = performance.now(), c = collate(part, gpu ? 32 : 1), t1 = performance.now();
    const o = await forward(c), t2 = performance.now();
    decodeSpans(o.data, o.dims, part, labels, threshold).forEach((s, k) => (spans[idx[k]] = s));
    prof.prep += t1 - t0; prof.model += t2 - t1; prof.decode += performance.now() - t2; prof.batches++;
  }
  return spans;
}

const COMMANDS = {
  init,
  ner: async ({ texts, labels, threshold = 0.5 }) => {
    const t0 = performance.now();
    return { spans: await run(texts, labels, threshold), ms: performance.now() - t0, prof: { ...prof } };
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
