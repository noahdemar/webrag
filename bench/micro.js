// Dev-only: what one recogniser run costs on this GPU, by batch shape. gpuBatches()
// in src/ocr.js uses the result (fixed cost per run + cost per pixel column).
/** Cost of one recogniser batch by shape: fixed overhead vs work. */
window.shapes = async ({ list = [[1, 64], [1, 512], [4, 320], [4, 1000], [8, 1000], [16, 1000], [32, 1000], [40, 1000], [64, 640]], n = 10, ortUrl = "../vendor/ort/ort.webgpu.min.mjs", wasm = "../vendor/ort/", model = "rec" } = {}) => {
  const o = await import(new URL(ortUrl, location.href).href); o.env.wasm.wasmPaths = new URL(wasm, location.href).href; o.env.wasm.numThreads = 1; o.env.logLevel = "error";
  const s = await o.InferenceSession.create(`../models/${model}.onnx`, { executionProviders: ["webgpu"], graphOptimizationLevel: "all" }), out = {};
  for (const [b, w] of list) {
    const x = new Float32Array(b * 32 * w).map(() => Math.random() * 0.5), wd = new BigInt64Array(b).fill(BigInt(w)); let m = 1e9;
    for (let i = 0; i < n; i++) { const t = performance.now(); const r = await s.run({ x: new o.Tensor("float32", x, [b, 1, 32, w]), widths: new o.Tensor("int64", wd, [b]) }); r[s.outputNames[0]].data; m = Math.min(m, performance.now() - t); }
    out[b + "x" + w] = +m.toFixed(1);
  }
  return out;
};
