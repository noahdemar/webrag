// Dev-only: which shape of matrix-multiply kernel is fastest on this GPU.
// Y[N x O] = X[N x K] · W, by data type, rows and outputs per invocation, and
// workgroup size. Reports billions of multiply-adds per second (best of n).
window.matmul = async ({ N = 2048, K = 384, O = 1152, n = 9, list = [["f32", 8, 4, 64], ["f32", 8, 8, 64], ["f32", 4, 8, 64], ["f32", 8, 16, 32], ["f16", 8, 4, 64], ["f16", 8, 8, 64], ["f16", 4, 8, 64], ["f16", 8, 16, 32], ["f16", 16, 8, 32], ["f16", 16, 16, 16], ["mix", 8, 8, 64], ["mix", 8, 4, 64], ["mix", 4, 8, 64], ["mix", 4, 4, 64], ["mix", 4, 16, 64]] } = {}) => {
  const a = await navigator.gpu.requestAdapter({ powerPreference: "high-performance" }), dev = await a.requestDevice({ requiredFeatures: ["timestamp-query", "shader-f16"] }), errs = new Set();
  dev.addEventListener("uncapturederror", (e) => errs.add(e.error.message.slice(0, 400)));
  const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST, qs = dev.createQuerySet({ type: "timestamp", count: 2 }), qb = dev.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC }), qr = dev.createBuffer({ size: 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const k4 = K / 4, o4 = O / 4, jobs = [];
  for (const [ty, R, C, WG] of list) {
    const c4 = C / 4, h = ty !== "f32", mix = ty === "mix", A = mix ? "vec4f" : h ? "vec4h" : "vec4f", V = h ? "vec4h" : "vec4f", M = h ? "mat4x4h" : "mat4x4f", sz = h ? 2 : 4, r = [...Array(R).keys()], c = [...Array(c4).keys()];
    // weights: for each group of C outputs, for each k, c4 blocks side by side
    const code = `${h ? "enable f16;" : ""}
@group(0) @binding(0) var<storage, read> x: array<${V}>; @group(0) @binding(1) var<storage, read> w: array<${M}>; @group(0) @binding(2) var<storage, read_write> y: array<${V}>;
@compute @workgroup_size(${WG}) fn main(@builtin(global_invocation_id) g: vec3u) {
  let cols = ${o4 / c4}u; let o = g.x % cols; let t = (g.x / cols) * ${R}u; if (t >= ${N}u) { return; }
  ${r.map((i) => c.map((j) => `var a${i}_${j} = ${A}(0.0);`).join(" ")).join("\n")}
  for (var k = 0u; k < ${k4}u; k++) { let q = (o * ${k4}u + k) * ${c4}u; let p = t * ${k4}u + k;
    ${c.map((j) => `let m${j} = w[q + ${j}u];`).join(" ")}
    ${r.map((i) => `let v${i} = x[p + ${i * k4}u]; ${c.map((j) => `a${i}_${j} += ${A}(m${j} * v${i});`).join(" ")}`).join("\n    ")}
  }
  let p = t * ${o4}u + o * ${c4}u;
  ${r.map((i) => c.map((j) => `y[p + ${i * o4 + j}u] = ${V}(a${i}_${j});`).join(" ")).join("\n  ")}
}`;
    const b = [N * K * sz, K * O * sz, N * O * sz].map((size) => dev.createBuffer({ size, usage: S })), pipe = dev.createComputePipeline({ layout: "auto", compute: { module: dev.createShaderModule({ code }), entryPoint: "main" } });
    jobs.push({ name: [ty, R + "x" + C, "wg" + WG].join(" "), pipe, bg: dev.createBindGroup({ layout: pipe.getBindGroupLayout(0), entries: b.map((buffer, binding) => ({ binding, resource: { buffer } })) }), count: Math.ceil((N / R) * (o4 / c4) / WG), best: 1e9 });
  }
  for (let i = 0; i < n; i++) for (const j of jobs) {
    const e = dev.createCommandEncoder(), p = e.beginComputePass({ timestampWrites: { querySet: qs, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 } }); p.setPipeline(j.pipe); p.setBindGroup(0, j.bg); for (let q = 0; q < 4; q++) p.dispatchWorkgroups(j.count); p.end();
    e.resolveQuerySet(qs, 0, 2, qb, 0); e.copyBufferToBuffer(qb, 0, qr, 0, 16); dev.queue.submit([e.finish()]); await qr.mapAsync(1); const d = new BigInt64Array(qr.getMappedRange().slice(0)); qr.unmap(); j.best = Math.min(j.best, Number(d[1] - d[0]) / 1e6);
  }
  dev.destroy(); return { gmacs: Object.fromEntries(jobs.map((j) => [j.name, Math.round((4 * N * K * O) / 1e6 / j.best)])), errs: [...errs] };
};
