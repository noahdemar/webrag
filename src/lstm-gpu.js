// Bidirectional LSTM as one WebGPU dispatch. onnxruntime-web has no GPU kernel
// for LSTM, and falling back to the CPU in the middle of a model costs far more
// than the layer itself. Time steps depend on each other, but sequences and
// directions don't: one workgroup walks one sequence in one direction, sharing
// the matrix-vector work of each step between its invocations.
//
// Input is the already projected x·W + b (wx.onnx), so this only does the
// recurrent half: gates = wx[t] + R·h, ONNX gate order i, o, f, c.
const HID = 384, G = (4 * HID) / 4, H4 = HID / 4, SIZE = 192;

const shader = /* wgsl */ `
struct P { words: u32 };
@group(0) @binding(0) var<storage, read> wx: array<vec4f>;          // [B, W, 2, ${4 * HID}]
@group(0) @binding(1) var<storage, read> R: array<mat4x4f>;         // [2, ${G}, ${H4}] blocks, columns = inputs
@group(0) @binding(2) var<storage, read> lens: array<u32>;
@group(0) @binding(3) var<storage, read_write> outp: array<vec4f>;  // [B, W, 2, ${HID}]
@group(0) @binding(4) var<uniform> p: P;
var<workgroup> h: array<vec4f, ${H4}>;
var<workgroup> c: array<vec4f, ${H4}>;
var<workgroup> g: array<vec4f, ${G}>;
var<workgroup> n: u32;

@compute @workgroup_size(${SIZE})
fn main(@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) me: u32) {
  let b = wg.x; let d = wg.y;
  if (me == 0u) { n = lens[b]; }
  let len = workgroupUniformLoad(&n);
  for (var s = 0u; s < len; s++) {
    let t = select(s, len - 1u - s, d == 1u);
    let row = (b * p.words + t) * 2u + d;
    for (var k = me; k < ${G}u; k += ${SIZE}u) {
      var v = wx[row * ${G}u + k];
      let m = (d * ${G}u + k) * ${H4}u;
      for (var j = 0u; j < ${H4}u; j++) { v += R[m + j] * h[j]; }
      g[k] = v;
    }
    workgroupBarrier();
    if (me < ${H4}u) {
      let i = 1.0 / (1.0 + exp(-g[me]));
      let o = 1.0 / (1.0 + exp(-g[${H4}u + me]));
      let f = 1.0 / (1.0 + exp(-g[${2 * H4}u + me]));
      // Metal's tanh returns NaN for large inputs
      let cc = f * c[me] + i * tanh(clamp(g[${3 * H4}u + me], vec4f(-20.0), vec4f(20.0)));
      let hh = o * tanh(clamp(cc, vec4f(-20.0), vec4f(20.0)));
      c[me] = cc; h[me] = hh;
      outp[row * ${H4}u + me] = hh;
    }
    workgroupBarrier();
  }
}`;

const BUF = () => GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST;

export class GpuLstm {
  /** bin: lstm.bin — float32 scale per row, then int8 rows of R [2*1536, 384]. */
  constructor(device, bin) {
    this.device = device;
    const rows = 2 * 4 * HID, sc = new Float32Array(bin, 0, rows), q = new Int8Array(bin, rows * 4);
    const m = new Float32Array(rows * HID);
    // row-major rows -> 4x4 blocks stored column by column
    for (let r = 0; r < rows; r++) {
      const k = r >> 2, i = r & 3;
      for (let x = 0; x < HID; x++) m[(k * H4 + (x >> 2)) * 16 + (x & 3) * 4 + i] = q[r * HID + x] * sc[r];
    }
    this.R = device.createBuffer({ size: m.byteLength, usage: BUF() });
    device.queue.writeBuffer(this.R, 0, m);
    this.pipe = device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: shader }), entryPoint: "main" } });
  }

  /** wx: GPUBuffer [B, W, 3072]; lens: number[B]. -> GPUBuffer [B, W, 768] (caller destroys). */
  run(wx, B, W, lens) {
    const { device } = this;
    const small = (data, usage) => { const b = device.createBuffer({ size: Math.max(16, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
    const out = device.createBuffer({ size: B * W * 2 * HID * 4, usage: BUF() });
    const l = small(Uint32Array.from(lens), GPUBufferUsage.STORAGE), u = small(Uint32Array.of(W, 0, 0, 0), GPUBufferUsage.UNIFORM);
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(this.pipe);
    pass.setBindGroup(0, device.createBindGroup({
      layout: this.pipe.getBindGroupLayout(0),
      entries: [wx, this.R, l, out, u].map((buffer, binding) => ({ binding, resource: { buffer } })),
    }));
    pass.dispatchWorkgroups(B, 2);
    pass.end();
    device.queue.submit([enc.finish()]);
    l.destroy(); u.destroy();
    return out;
  }
}
