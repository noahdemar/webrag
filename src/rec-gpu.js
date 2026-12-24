// The line recogniser, written directly for WebGPU. Same weights and same maths
// as rec.onnx, without the general-purpose runtime.
//
// After its first layer the network is one-dimensional: 128 numbers per 4-pixel
// step, ten blocks of (blur along the line, widen to 256, weigh the channels by
// their average over the line, narrow back, add), then one score per character.
// So lines don't have to be padded into rectangular batches. All the lines of a
// page are laid end to end in one strip, and the page is one submission.
//
// The strip is cut into tiles of 8 steps, and every line starts on a new tile.
// A workgroup handles one tile.
import { readOnnx } from "./onnx-weights.js";

const D = 128, HID = 256, SE = 64, BLOCKS = 10, K = 9, H = 32, STRIDE = 4, TILE = 8;
const MAX_STEPS = 24576;       // per submission, about 40 MB of buffers
const D4 = D / 4, H4 = HID / 4, S4 = SE / 4;

/** The five kernels. An invocation computes 4 outputs for all 8 steps of a tile,
 *  so each weight is read once per tile. (Half precision was only 5% faster.) */
function kernels(classes) {
  const rows = [...Array(TILE).keys()], C4 = Math.ceil(classes / 4);
  const each = (f, sep = "\n") => rows.map(f).join(sep);
  const common = `
struct Line { start: u32, len: u32 };                         // in steps
@group(0) @binding(0) var<storage, read> lines: array<Line>;
@group(0) @binding(1) var<storage, read> tiles: array<u32>;   // tile -> line
fn hswish(x: vec4f) -> vec4f { return x * clamp(x * ${1 / 6} + 0.5, vec4f(0.0), vec4f(1.0)); }
`;
  const args = "@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) me: u32";
  return {
    stem: common + `
@group(0) @binding(2) var<storage, read> px: array<u32>;   // [step][${H} rows], 4 pixels each
@group(0) @binding(3) var<storage, read> W: array<mat4x4f>;   // [${D4} out][${H} rows]
@group(0) @binding(4) var<storage, read> B: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> x: array<vec4f>;
@compute @workgroup_size(${D4})
fn main(${args}) {
  let ln = lines[tiles[wg.x]]; let end = ln.start + ln.len; let o = me; let t = wg.x * ${TILE}u;
  ${each((r) => `var a${r} = B[o];`)}
  for (var k = 0u; k < ${H}u; k++) {
    let m = W[o * ${H}u + k];
    ${each((r) => `a${r} += m * unpack4x8unorm(px[(t + ${r}u) * ${H}u + k]);`)}
  }
  ${each((r) => `x[(t + ${r}u) * ${D4}u + o] = select(vec4f(0.0), hswish(a${r}), t + ${r}u < end);`)}
}`,
    // blur along the line (each channel on its own), then widen
    expand: common + `
@group(0) @binding(2) var<storage, read> x: array<vec4f>;
@group(0) @binding(3) var<storage, read> K: array<vec4f>;   // [${K}][${D4}], then bias [${D4}]
@group(0) @binding(4) var<storage, read> W: array<mat4x4f>;   // [${H4}][${D4}]
@group(0) @binding(5) var<storage, read> B: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> h: array<vec4f>;
var<workgroup> d: array<vec4f, ${TILE * D4}>;
@compute @workgroup_size(${H4})
fn main(${args}) {
  let ln = lines[tiles[wg.x]]; let end = ln.start + ln.len; let t0 = wg.x * ${TILE}u;
  for (var i = me; i < ${TILE * D4}u; i += ${H4}u) {
    let c = i % ${D4}u; let t = t0 + i / ${D4}u; var v = K[${K * D4}u + c];
    // steps outside the line count as zero
    let lo = select(0u, ln.start + ${K >> 1}u - t, t < ln.start + ${K >> 1}u);
    let hi = min(${K}u, select(0u, end + ${K >> 1}u - t, t < end + ${K >> 1}u));
    for (var j = lo; j < hi; j++) { v += K[j * ${D4}u + c] * x[(t + j - ${K >> 1}u) * ${D4}u + c]; }
    d[i] = v;
  }
  workgroupBarrier();
  let o = me;
  ${each((r) => `var a${r} = B[o];`)}
  for (var k = 0u; k < ${D4}u; k++) {
    let m = W[o * ${D4}u + k];
    ${each((r) => `a${r} += m * d[k + ${r * D4}u];`)}
  }
  let p = t0 * ${H4}u + o;
  ${each((r) => `h[p + ${r * H4}u] = hswish(a${r});`)}
}`,
    // channel weights from the line's average: one workgroup per line
    weigh: common + `
@group(0) @binding(2) var<storage, read> h: array<vec4f>;
@group(0) @binding(3) var<storage, read> W1: array<mat4x4f>;   // [${S4}][${H4}]
@group(0) @binding(4) var<storage, read> W2: array<mat4x4f>;   // [${H4}][${S4}]
@group(0) @binding(5) var<storage, read> B: array<vec4f>;   // bias 1 [${S4}], bias 2 [${H4}]
@group(0) @binding(6) var<storage, read_write> s: array<vec4f>;
var<workgroup> m: array<vec4f, ${H4}>;
var<workgroup> f: array<vec4f, ${S4}>;
@compute @workgroup_size(${H4})
fn main(${args}) {
  let ln = lines[wg.x]; var v = vec4f(0.0);
  for (var t = 0u; t < ln.len; t++) { v += vec4f(h[(ln.start + t) * ${H4}u + me]); }
  m[me] = v / f32(max(ln.len, 1u));
  workgroupBarrier();
  if (me < ${S4}u) { var a = vec4f(B[me]); for (var k = 0u; k < ${H4}u; k++) { a += mat4x4f(W1[me * ${H4}u + k]) * m[k]; } f[me] = max(a, vec4f(0.0)); }
  workgroupBarrier();
  var a = vec4f(B[${S4}u + me]); for (var k = 0u; k < ${S4}u; k++) { a += mat4x4f(W2[me * ${S4}u + k]) * f[k]; }
  s[wg.x * ${H4}u + me] = vec4f(1.0 / (1.0 + exp(-a)));
}`,
    project: common + `
@group(0) @binding(2) var<storage, read> h: array<vec4f>;
@group(0) @binding(3) var<storage, read> s: array<vec4f>;
@group(0) @binding(4) var<storage, read> W: array<mat4x4f>;   // [${D4}][${H4}]
@group(0) @binding(5) var<storage, read> B: array<vec4f>;
@group(0) @binding(6) var<storage, read_write> x: array<vec4f>;
@compute @workgroup_size(${D4})
fn main(${args}) {
  let l = tiles[wg.x]; let end = lines[l].start + lines[l].len; let o = me; let t = wg.x * ${TILE}u;
  ${each((r) => `var a${r} = B[o];`)}
  for (var k = 0u; k < ${H4}u; k++) {
    let m = W[o * ${H4}u + k]; let g = s[l * ${H4}u + k]; let p = t * ${H4}u + k;
    ${each((r) => `a${r} += m * (g * h[p + ${r * H4}u]);`)}
  }
  let p = t * ${D4}u + o;
  ${each((r) => `if (t + ${r}u < end) { x[p + ${r * D4}u] += a${r}; }`)}
}`,
    // best character and its softmax probability, keeping a running max and
    // sum(exp(score - max)) so the scores themselves are never stored
    head: common + `
@group(0) @binding(2) var<storage, read> x: array<vec4f>;
@group(0) @binding(3) var<storage, read> W: array<mat4x4f>;   // [${C4}][${D4}]
@group(0) @binding(4) var<storage, read> B: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> best: array<vec2u>;   // id, probability
struct Top { m: f32, sum: f32, id: u32 };
var<workgroup> top: array<array<Top, 4>, 64>;
fn add(t: Top, v: vec4f, o: u32) -> Top {
  let m = max(max(v.x, v.y), max(v.z, v.w)); let hi = max(m, t.m);
  // on a tie the lower id wins, as in argmax
  let id = o * 4u + select(select(select(3u, 2u, v.z == m), 1u, v.y == m), 0u, v.x == m);
  return Top(hi, t.sum * exp(t.m - hi) + dot(exp(v - hi), vec4f(1.0)), select(t.id, id, m > t.m));
}
@compute @workgroup_size(64)
fn main(${args}) {
  let ln = lines[tiles[wg.x / 2u]]; let t = wg.x * 4u;
  if (t >= ln.start + ln.len) { return; }
  ${[0, 1, 2, 3].map((r) => `var t${r} = Top(-1e30, 0.0, 0u);`).join(" ")}
  for (var o = me; o < ${C4}u; o += 64u) {
    ${[0, 1, 2, 3].map((r) => `var a${r} = B[o];`).join(" ")}
    for (var k = 0u; k < ${D4}u; k++) {
      let m = W[o * ${D4}u + k]; let p = t * ${D4}u + k;
      ${[0, 1, 2, 3].map((r) => `a${r} += m * x[p + ${r * D4}u];`).join(" ")}
    }
    ${classes % 4 ? `if (o == ${C4 - 1}u) { ${[0, 1, 2, 3].map((r) => ["w", "z", "y"].slice(0, 4 - (classes % 4)).map((c) => `a${r}.${c} = -6e4;`).join(" ")).join(" ")} }` : ""}
    ${[0, 1, 2, 3].map((r) => `t${r} = add(t${r}, vec4f(a${r}), o);`).join(" ")}
  }
  top[me] = array<Top, 4>(t0, t1, t2, t3);
  workgroupBarrier();
  if (me < 4u) {
    var b = top[0][me];
    for (var i = 1u; i < 64u; i++) {
      let c = top[i][me]; let hi = max(b.m, c.m);
      b = Top(hi, b.sum * exp(b.m - hi) + c.sum * exp(c.m - hi), select(b.id, c.id, c.m > b.m || (c.m == b.m && c.id < b.id)));
    }
    best[t + me] = vec2u(b.id, bitcast<u32>(1.0 / b.sum));
  }
}`,
  };
}

/** Row-major [out][in] -> 4x4 blocks, columns = inputs, padded to whole blocks. */
function blocks(data, out, inp) {
  const O = Math.ceil(out / 4), I = Math.ceil(inp / 4), m = new Float32Array(O * I * 16);
  for (let r = 0; r < out; r++) for (let c = 0; c < inp; c++) m[((r >> 2) * I + (c >> 2)) * 16 + (c & 3) * 4 + (r & 3)] = data[r * inp + c];
  return m;
}
const pad4 = (a) => { const r = new Float32Array(Math.ceil(a.length / 4) * 4); r.set(a); return r; };

/** Run `f`, turning GPU errors (bad shader, out of memory) into exceptions:
 *  left alone they only show up as empty results. */
export async function checked(device, f) {
  const kinds = ["validation", "out-of-memory", "internal"];
  kinds.forEach((k) => device.pushErrorScope(k));
  let r, thrown; try { r = f(); } catch (e) { thrown = e; }
  const errs = await Promise.all(kinds.map(() => device.popErrorScope())), bad = errs.find(Boolean);
  if (thrown || bad) throw thrown || new Error("GPU: " + bad.message);
  return r;
}

export class GpuRecogniser {
  /** bytes: rec.onnx or rec_cjk.onnx */
  static open(device, bytes) { return checked(device, () => new GpuRecogniser(device, bytes)); }

  constructor(device, bytes) {
    this.device = device; this.steps = 0; this.nLines = 0;
    const { tensors, nodes } = readOnnx(bytes);
    const w = (name) => tensors.get(name).data, input = (node, i) => w(nodes.get(node).inputs[i]);
    const buf = (data) => { const b = device.createBuffer({ size: data.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
    // first layer: fold the batch normalisation into the weights
    const sw = w("rec.stem.weight"), sb = w("rec.stem.bias"), g = w("rec.stem_bn.weight"), b = w("rec.stem_bn.bias"), mean = w("rec.stem_bn.running_mean"), va = w("rec.stem_bn.running_var");
    const W0 = new Float32Array(sw.length), B0 = new Float32Array(D), n = H * STRIDE;
    for (let o = 0; o < D; o++) {
      const k = g[o] / Math.sqrt(va[o] + 1e-5);
      for (let i = 0; i < n; i++) W0[o * n + i] = sw[o * n + i] * k;
      B0[o] = (sb[o] - mean[o]) * k + b[o];
    }
    this.classes = tensors.get("rec.head.weight").dims[0];
    this.w = { stem: [buf(blocks(W0, D, n)), buf(B0)], blocks: [], head: [buf(blocks(w("rec.head.weight"), this.classes, D)), buf(pad4(w("rec.head.bias")))] };
    for (let i = 0; i < BLOCKS; i++) {
      const p = `rec.blocks.${i}.`, dw = input(`/rec/blocks.${i}/dw/Conv`, 1), kern = new Float32Array((K + 1) * D);
      for (let c = 0; c < D; c++) for (let j = 0; j < K; j++) kern[j * D + c] = dw[c * K + j];
      kern.set(input(`/rec/blocks.${i}/dw/Conv`, 2), K * D);
      const se = new Float32Array(SE + HID); se.set(w(p + "se.fc1.bias")); se.set(w(p + "se.fc2.bias"), SE);
      this.w.blocks.push({
        kern: buf(kern), expand: buf(blocks(w(p + "expand.weight"), HID, D)), expandB: buf(w(p + "expand.bias")),
        fc1: buf(blocks(w(p + "se.fc1.weight"), SE, HID)), fc2: buf(blocks(w(p + "se.fc2.weight"), HID, SE)), seB: buf(se),
        project: buf(blocks(w(p + "project.weight"), D, HID)), projectB: buf(w(p + "project.bias")),
      });
    }
    this.pipes = Object.fromEntries(Object.entries(kernels(this.classes)).map(([k, code]) =>
      [k, device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code }), entryPoint: "main" } })]));
  }

  /** Buffers for at least this much work, with their bind groups. */
  reserve(steps, nLines) {
    for (const b of Object.values(this.buf || {})) b.destroy();
    this.steps = steps = Math.max(this.steps, Math.ceil(steps * 1.25 / TILE) * TILE); this.nLines = nLines = Math.max(this.nLines, Math.ceil(nLines * 1.25));
    const { device, w, pipes } = this, S = GPUBufferUsage.STORAGE, mk = (size, usage) => device.createBuffer({ size, usage });
    const b = this.buf = {
      lines: mk(nLines * 8, S | GPUBufferUsage.COPY_DST), tiles: mk((steps / TILE) * 4, S | GPUBufferUsage.COPY_DST), px: mk(steps * H * STRIDE, S | GPUBufferUsage.COPY_DST),
      x: mk(steps * D * 4, S), h: mk(steps * HID * 4, S), s: mk(nLines * HID * 4, S), best: mk(steps * 8, S | GPUBufferUsage.COPY_SRC), read: mk(steps * 8, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ),
    };
    const group = (p, list, tiles = true) => device.createBindGroup({ layout: pipes[p].getBindGroupLayout(0), entries: [b.lines, tiles ? b.tiles : null, ...list].map((buffer, binding) => buffer && ({ binding, resource: { buffer } })).filter(Boolean) });
    this.stemG = group("stem", [b.px, ...w.stem, b.x]);
    this.blockG = w.blocks.map((k) => [group("expand", [b.x, k.kern, k.expand, k.expandB, b.h]), group("weigh", [b.h, k.fc1, k.fc2, k.seB, b.s], false), group("project", [b.h, b.s, k.project, k.projectB, b.x])]);
    this.headG = group("head", [b.x, ...w.head, b.best]);
  }

  encode(go, nTiles, nLines) {
    go("stem", this.stemG, nTiles);
    for (const [a, b, c] of this.blockG) { go("expand", a, nTiles); go("weigh", b, nLines); go("project", c, nTiles); }
    go("head", this.headG, nTiles * 2);
  }

  /** crops: [{ink: Float32Array [32 x w], w}] -> [{ids: Uint32Array, conf: Float32Array}] per line, one entry per step. */
  async run(crops) {
    const out = [];
    for (let i = 0; i < crops.length;) {          // nearly always one round
      const from = i;
      for (let n = 0; i < crops.length && (i === from || n + crops[i].w / STRIDE + TILE <= MAX_STEPS); i++) n += crops[i].w / STRIDE + TILE;
      out.push(...await this.round(crops.slice(from, i)));
    }
    return out;
  }

  async round(crops) {
    const n = crops.length, lines = new Uint32Array(n * 2); let steps = 0;
    crops.forEach((c, i) => { const len = Math.ceil(c.w / STRIDE); lines[2 * i] = steps; lines[2 * i + 1] = len; steps += Math.ceil(len / TILE) * TILE; });
    const tiles = new Uint32Array(steps / TILE), px = new Uint8Array(steps * H * STRIDE);
    crops.forEach(({ ink, w }, i) => {
      const at = lines[2 * i], len = lines[2 * i + 1];
      tiles.fill(i, at / TILE, at / TILE + Math.ceil(len / TILE));
      for (let y = 0; y < H; y++) for (let t = 0, c = y * w, e = c + w; t < len; t++) {
        const p = ((at + t) * H + y) * STRIDE;
        for (let j = 0; j < STRIDE && c < e; j++, c++) px[p + j] = ink[c] * 255 + 0.5;
      }
    });
    if (steps > this.steps || n > this.nLines) await checked(this.device, () => this.reserve(steps, n));
    const { device, buf, pipes } = this, q = device.queue;
    q.writeBuffer(buf.lines, 0, lines); q.writeBuffer(buf.tiles, 0, tiles); q.writeBuffer(buf.px, 0, px);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass(), nt = tiles.length;
    const go = (p, g, count) => { pass.setPipeline(pipes[p]); pass.setBindGroup(0, g); pass.dispatchWorkgroups(count); };
    this.encode(go, nt, n);
    pass.end();
    enc.copyBufferToBuffer(buf.best, 0, buf.read, 0, steps * 8);
    q.submit([enc.finish()]);
    await buf.read.mapAsync(GPUMapMode.READ, 0, steps * 8);
    const all = new Uint32Array(buf.read.getMappedRange(0, steps * 8).slice(0)), prob = new Float32Array(all.buffer);
    buf.read.unmap();
    return crops.map((_, i) => {
      const at = lines[2 * i], len = lines[2 * i + 1], ids = new Uint32Array(len), conf = new Float32Array(len);
      for (let t = 0; t < len; t++) { ids[t] = all[2 * (at + t)]; conf[t] = prob[2 * (at + t) + 1]; }
      return { ids, conf };
    });
  }
}
