// The entity model (tools/build_ner.py) written directly for WebGPU: a 10-layer
// text encoder, one bidirectional LSTM, and a head that scores every word against
// every label. Same weights and maths as the .onnx files; nothing leaves the GPU
// until the scores are ready.
//
// Passages are laid end to end in one strip instead of being padded to the same
// length. Everything is computed in tiles of 8 rows (tokens or words), and every
// passage starts on a new tile. Nearly all the time goes into matrix products, so
// those have one shape throughout: 8 rows by 8 outputs per invocation, stored in
// half precision (speeds by shape: bench/matmul.js). The encoder's sums are kept
// in full precision, because its few very large activations make half-precision
// sums drift enough to change which names are found. GPUs without half precision
// get 8 by 4 in full precision.
import { readOnnx } from "./onnx-weights.js";
import { checked } from "./rec-gpu.js";
import { starts } from "./ner.js";

const D = 384, HEADS = 6, HD = D / HEADS, FF = 576, REP = 768, HID = 384, HH = 3072, LAYERS = 10, TILE = 8, WINDOW = 64;
const d4 = D / 4, hd4 = HD / 4, f4 = FF / 4, r4 = REP / 4, h4 = HID / 4, H4 = HH / 4, LAB = (HH + REP) / 4;
const range = (n) => [...Array(n).keys()];
const ARGS = "@builtin(workgroup_id) wg: vec3u, @builtin(local_invocation_index) me: u32";

/** How many passages the LSTM walks at once: two where a workgroup has the memory. Four is
 *  faster only in batches of 40 or more (nerSteps() in bench/ner-compare.js). */
const lstmStreams = (half, limit) => [2, 1].find((n) => n === 1 || n * (half ? 8 * (h4 + HID) + 16 * h4 : 16 * (2 * h4 + HID)) + 256 <= limit);
/** Shader source for one numeric format. */
function kernels(half, STREAMS) {
  const V = half ? "vec4h" : "vec4f", M = half ? "mat4x4h" : "mat4x4f", C4 = half ? 2 : 1, WG = 48, rows = range(TILE), cols = range(C4);
  const each = (f) => rows.map(f).join("\n"), streams = (f) => range(STREAMS).map(f).join(" ");
  const bind = (...list) => (half ? "enable f16;\n" : "") + list.map(([name, type, rw], i) => `@group(0) @binding(${i}) var<storage, ${rw ? "read_write" : "read"}> ${name}: array<${type}>;`).join("\n") + `
struct Seq { tok: u32, ntok: u32, word: u32, nword: u32 };`;
  /** a{row}_{j} = init + input(row, k) · W for output group g; K = inputs / 4;
   *  `exact` sums in full precision. */
  const product = (W, K, input, init, exact) => { const A = exact ? "vec4f" : V; return `
    ${each((r) => cols.map((j) => `var a${r}_${j} = ${A}(${init(r, `(g * ${C4}u + ${j}u)`)});`).join(" "))}
    for (var k = 0u; k < ${K}u; k++) {
      let q = (g * ${K}u + k) * ${C4}u; ${cols.map((j) => `let m${j} = ${W}[q + ${j}u];`).join(" ")}
      ${each((r) => `let v${r} = ${input(r)}; ${cols.map((j) => `a${r}_${j} += ${A}(m${j} * v${r});`).join(" ")}`)}
    }`; };
  const groups = (n) => `for (var g = me; g < ${n / C4}u; g += ${WG}u)`;
  const store = (f) => each((r) => cols.map((j) => f(r, `(g * ${C4}u + ${j}u)`, `a${r}_${j}`)).join(" "));

  // layer norm of the 8 rows of x starting at t0, into workgroup memory
  const norm = (src) => `
  { let r = me % ${TILE}u; var s = 0.0; for (var k = (me / ${TILE}u) * ${d4 / 6}u; k < (me / ${TILE}u + 1u) * ${d4 / 6}u; k++) { s += dot(${src}, vec4f(1.0)); } part[me] = vec2f(s, 0.0); }
  workgroupBarrier();
  { let r = me % ${TILE}u; var s = 0.0; for (var i = 0u; i < 6u; i++) { s += part[r + i * ${TILE}u].x; }
    let mean = s / ${D}.0; var v = 0.0; for (var k = (me / ${TILE}u) * ${d4 / 6}u; k < (me / ${TILE}u + 1u) * ${d4 / 6}u; k++) { let e = ${src} - mean; v += dot(e, e); } dev[me] = vec2f(mean, v); }
  workgroupBarrier();
  { let r = me % ${TILE}u; var v = 0.0; for (var i = 0u; i < 6u; i++) { v += dev[r + i * ${TILE}u].y; } let mean = dev[me].x; let f = inverseSqrt(v / ${D}.0 + 1e-5);
    for (var k = (me / ${TILE}u) * ${d4 / 6}u; k < (me / ${TILE}u + 1u) * ${d4 / 6}u; k++) { n[r * ${d4}u + k] = ${V}((${src} - mean) * f * scale[k]); } }
  workgroupBarrier();`;
  const normVars = `var<workgroup> part: array<vec2f, ${WG}>; var<workgroup> dev: array<vec2f, ${WG}>; var<workgroup> n: array<${V}, ${TILE * d4}>;`;
  const x = `x[(t0 + r) * ${d4}u + k]`;

  // queries, keys and values. Output columns are ordered so that the two halves
  // of each rotary pair are neighbours, and are rotated before they are stored.
  const qkv = (first) => bind(["x", "vec4f"], ["scale", "vec4f"], ["W", M], ["seqs", "Seq"], ["tiles", "u32"], ["o", V, 1]) + normVars + `
const FREQ = array<vec4f, ${hd4 / 2}>(FREQS);
fn turn(a: vec4f, b: vec4f, pos: f32, i: u32) -> array<vec4f, 2> {
  let w = pos * FREQ[i]; let c = cos(w); let s = sin(w);
  return array<vec4f, 2>(a * c - b * s, b * c + a * s);
}
@compute @workgroup_size(${WG}) fn main(${ARGS}) {
  let t0 = wg.x * ${TILE}u; let start = seqs[tiles[wg.x]].tok;
  ${first ? `for (var i = me; i < ${TILE * d4}u; i += ${WG}u) { n[i] = ${V}(x[t0 * ${d4}u + i]); } workgroupBarrier();` : norm(x)}
  for (var pair = me; pair < ${(3 * d4) / 2}u; pair += ${WG}u) {
    // pair -> which of q, k, v; head; position inside the half
    let head = pair / ${hd4 / 2}u; let i = pair % ${hd4 / 2}u; let at = head * ${hd4}u + i;
    ${half ? "let g = pair;" + product("W", d4, (r) => `n[k + ${r * d4}u]`, () => `${V}(0.0)`, true)
    : `var lo: array<vec4f, 8>; { let g = pair * 2u; ${product("W", d4, (r) => `n[k + ${r * d4}u]`, () => `${V}(0.0)`, true)} ${each((r) => `lo[${r}] = a${r}_0;`)} }
       let g = pair * 2u + 1u; ${product("W", d4, (r) => `n[k + ${r * d4}u]`, () => `${V}(0.0)`, true)}`}
    ${each((r) => { const [a, b] = half ? [`vec4f(a${r}_0)`, `vec4f(a${r}_1)`] : [`lo[${r}]`, `a${r}_0`]; return `{ let p = (t0 + ${r}u) * ${3 * d4}u + at; if (head < ${2 * HEADS}u) { let z = turn(${a}, ${b}, f32(t0 + ${r}u - start), i); o[p] = ${V}(z[0]); o[p + ${hd4 / 2}u] = ${V}(z[1]); } else { o[p] = ${V}(${a}); o[p + ${hd4 / 2}u] = ${V}(${b}); } }`; })}
  }
}`;

  // Attention for 8 tokens and one head, a block of keys at a time so passages can
  // be any length. Each invocation scores a few keys against all 8 tokens, then
  // sums one column of values over its share of the block (16 columns x `parts`
  // shares). Every share keeps its own running softmax: largest score so far, sum
  // of weights, weighted sum of values. The shares are combined at the end.
  const attend = (local) => {
    const parts = local ? 3 : 4, per = local ? 3 : 4, N = parts * hd4, share = hd4 * per, ks = range(per);
    return bind(["z", V], ["seqs", "Seq"], ["tiles", "u32"], ["o", V, 1]) + `
struct Run { top: array<vec4f, 2>, sum: array<vec4f, 2> };
var<workgroup> Q: array<${M}, ${2 * hd4}>; var<workgroup> s: array<vec4f, ${N * TILE}>; var<workgroup> most: array<array<vec4f, 2>, ${N}>; var<workgroup> runs: array<Run, ${parts}>;
@compute @workgroup_size(${N}) fn main(${ARGS}) {
  let sq = seqs[tiles[wg.x]]; let end = sq.tok + sq.ntok; let t0 = wg.x * ${TILE}u; let h = wg.y * ${hd4}u; let col = me % ${hd4}u; let part = me / ${hd4}u;
  if (me < ${2 * hd4}u) { let p = (t0 + (me / ${hd4}u) * 4u) * ${3 * d4}u + h + col; Q[me] = transpose(${M}(${range(4).map((r) => `z[p + ${r * 3 * d4}u]`).join(", ")})); }
  workgroupBarrier();
  ${local ? `let lo = max(sq.tok, max(t0, ${WINDOW}u) - ${WINDOW}u); let hi = min(end, t0 + ${TILE + WINDOW}u);
  let row0 = vec4f(f32(t0)) + vec4f(0.0, 1.0, 2.0, 3.0); let row1 = row0 + 4.0;` : "let lo = sq.tok; let hi = end;"}
  var top0 = vec4f(-1e30); var top1 = top0; var sum0 = vec4f(0.0); var sum1 = sum0; ${range(TILE).map((r) => `var a${r} = vec4f(0.0);`).join(" ")}
  for (var c = lo; c < hi; c += ${N * per}u) {
    { let key = c + me * ${per}u; ${ks.map((k) => `var e${k}0 = vec4f(0.0); var e${k}1 = vec4f(0.0);`).join(" ")}
      for (var i = 0u; i < ${hd4}u; i++) {
        let q0 = Q[i]; let q1 = Q[${hd4}u + i]; let p = key * ${3 * d4}u + ${d4}u + h + i;
        ${ks.map((k) => `let k${k} = z[p + ${k * 3 * d4}u]; e${k}0 += vec4f(q0 * k${k}); e${k}1 += vec4f(q1 * k${k});`).join("\n        ")}
      }
      var m0 = vec4f(-1e30); var m1 = m0;
      ${ks.map((k) => `{ let y = key + ${k}u; let no = vec4<bool>(y >= hi); ${[0, 1].map((g) => `let v${g} = select(e${k}${g} * ${1 / Math.sqrt(HD)}, vec4f(-1e30), no${local ? ` | (abs(vec4f(f32(y)) - row${g}) > vec4f(${WINDOW}.0))` : ""}); m${g} = max(m${g}, v${g}); s[(me * ${per}u + ${k}u) * 2u + ${g}u] = v${g};`).join(" ")} }`).join("\n      ")}
      most[me] = array<vec4f, 2>(m0, m1);
    }
    workgroupBarrier();
    { var m0 = top0; var m1 = top1; for (var i = 0u; i < ${hd4}u; i++) { let y = most[part * ${hd4}u + i]; m0 = max(m0, y[0]); m1 = max(m1, y[1]); }
      let f0 = exp(top0 - m0); let f1 = exp(top1 - m1); top0 = m0; top1 = m1; sum0 *= f0; sum1 *= f1;
      ${range(TILE).map((r) => `a${r} *= f${r >> 2}[${r & 3}];`).join(" ")}
      for (var i = me * ${2 * per}u; i < (me + 1u) * ${2 * per}u; i += 2u) { s[i] = exp(s[i] - m0); s[i + 1u] = exp(s[i + 1u] - m1); } }
    workgroupBarrier();
    for (var i = 0u; i < ${share}u; i++) {
      let y = part * ${share}u + i; let w0 = s[y * 2u]; let w1 = s[y * 2u + 1u]; let v = vec4f(z[(c + y) * ${3 * d4}u + ${2 * d4}u + h + col]);
      sum0 += w0; sum1 += w1; ${range(TILE).map((r) => `a${r} += w${r >> 2}[${r & 3}] * v;`).join(" ")}
    }
    workgroupBarrier();
  }
  if (col == 0u) { runs[part] = Run(array<vec4f, 2>(top0, top1), array<vec4f, 2>(sum0, sum1)); }
  ${range(TILE).map((r) => `s[me * ${TILE}u + ${r}u] = a${r};`).join(" ")}
  workgroupBarrier();
  for (var i = me; i < ${TILE * hd4}u; i += ${N}u) {
    let r = i / ${hd4}u; let k = i % ${hd4}u; var best = -1e30; for (var p = 0u; p < ${parts}u; p++) { best = max(best, runs[p].top[r / 4u][r % 4u]); }
    var v = vec4f(0.0); var w = 0.0; for (var p = 0u; p < ${parts}u; p++) { let f = exp(runs[p].top[r / 4u][r % 4u] - best); w += f * runs[p].sum[r / 4u][r % 4u]; v += f * s[(p * ${hd4}u + k) * ${TILE}u + r]; }
    o[(t0 + r) * ${d4}u + h + k] = ${V}(v / max(w, 1e-30));
  }
}`; };

  // add the attention result, then the gated feed-forward layer
  const feed = bind(["x", "vec4f", 1], ["att", V], ["scale", "vec4f"], ["Wo", M], ["Wi", M], ["Wf", M]) + normVars + `
var<workgroup> u: array<${V}, ${TILE * f4}>;
// 0.5 * (1 + erf(x / sqrt 2)) * x
fn gelu(x: vec4f) -> vec4f {
  let z = abs(x) * ${Math.SQRT1_2}; let t = 1.0 / (1.0 + 0.3275911 * z);
  let e = 1.0 - t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))) * exp(-min(z * z, vec4f(80.0)));
  return 0.5 * x * (1.0 + sign(x) * e);
}
@compute @workgroup_size(${WG}) fn main(${ARGS}) {
  let t0 = wg.x * ${TILE}u;
  ${groups(d4)} {${product("Wo", d4, (r) => `att[(t0 + ${r}u) * ${d4}u + k]`, () => `${V}(0.0)`, true)}
    ${store((r, c, a) => `x[(t0 + ${r}u) * ${d4}u + ${c}] += vec4f(${a});`)}
  }
  storageBarrier(); workgroupBarrier();
  ${norm(x)}
  for (var c = me; c < ${f4}u; c += ${WG}u) {      // gate and value side by side
    ${half ? "let g = c;" + product("Wi", d4, (r) => `n[k + ${r * d4}u]`, () => `${V}(0.0)`, true) + each((r) => `u[c + ${r * f4}u] = ${V}(gelu(vec4f(a${r}_0)) * vec4f(a${r}_1));`)
    : `var lo: array<vec4f, 8>; { let g = c * 2u; ${product("Wi", d4, (r) => `n[k + ${r * d4}u]`, () => `${V}(0.0)`, true)} ${each((r) => `lo[${r}] = gelu(a${r}_0);`)} }
       let g = c * 2u + 1u; ${product("Wi", d4, (r) => `n[k + ${r * d4}u]`, () => `${V}(0.0)`, true)} ${each((r) => `u[c + ${r * f4}u] = lo[${r}] * a${r}_0;`)}`}
  }
  workgroupBarrier();
  ${groups(d4)} {${product("Wf", f4, (r) => `u[k + ${r * f4}u]`, () => `${V}(0.0)`, true)}
    ${store((r, c, a) => `x[(t0 + ${r}u) * ${d4}u + ${c}] += vec4f(${a});`)}
  }
}`;

  return {
    // token ids -> normalised embeddings (kept as int8, one scale per token)
    embed: bind(["ids", "u32"], ["E", "u32"], ["es", "f32"], ["scale", "vec4f"], ["x", "vec4f", 1]) + `
@compute @workgroup_size(8) fn main(${ARGS}) {
  let t = wg.x * ${TILE}u + me; let id = ids[t]; let s = es[id]; var a: array<vec4f, ${d4}>; var mean = 0.0; var v = 0.0;
  for (var k = 0u; k < ${d4}u; k++) { a[k] = unpack4x8snorm(E[id * ${d4}u + k]) * 127.0 * s; mean += dot(a[k], vec4f(${1 / D})); }
  for (var k = 0u; k < ${d4}u; k++) { let e = a[k] - mean; v += dot(e, e); }
  let f = inverseSqrt(v / ${D}.0 + 1e-5); for (var k = 0u; k < ${d4}u; k++) { x[t * ${d4}u + k] = (a[k] - mean) * f * scale[k]; }
}`,
    qkv0: qkv(true), qkv: qkv(false), global: attend(false), local: attend(true), feed,
    // final norm and projection, only for the tokens that start a word or a label
    reps: bind(["x", "vec4f"], ["at", "u32"], ["scale", "vec4f"], ["W", M], ["B", V], ["o", V, 1]) + normVars + `
@compute @workgroup_size(${WG}) fn main(${ARGS}) {
  let t0 = wg.x * ${TILE}u;
  ${norm(`x[at[t0 + r] * ${d4}u + k]`)}
  ${groups(r4)} {${product("W", d4, (r) => `n[k + ${r * d4}u]`, (_, c) => `B[${c}]`)}
    ${store((r, c, a) => `o[(t0 + ${r}u) * ${r4}u + ${c}] = ${V}(${a});`)}
  }
}`,
    ...Object.fromEntries([["wide", H4], ["both", LAB]].map(([name, O]) => [name, bind(["i", V], ["W", M], ["B", V], ["o", V, 1]) + `
@compute @workgroup_size(${WG}) fn main(${ARGS}) {
  let t0 = wg.x * ${TILE}u;
  ${groups(O)} {${product("W", r4, (r) => `i[(t0 + ${r}u) * ${r4}u + k]`, (_, c) => `B[${c}]`)}
    ${store((r, c, a) => `o[(t0 + ${r}u) * ${O}u + ${c}] = ${V}(${a});`)}
  }
}`])),
    // One workgroup walks a few passages of similar length in one direction, sharing the
    // work of each step. Input is already x·W + b, so this is the recurrent half:
    // gates = wx[t] + R·h, ONNX gate order i, o, f, c. A core spends its time streaming
    // R from memory, so every read of it serves them all.
    lstm: bind(["wx", V], ["R", M], ["seqs", "Seq"], ["o", V, 1]) + `
var<workgroup> h: array<array<${V}, ${h4}>, ${STREAMS}>; var<workgroup> c: array<array<vec4f, ${h4}>, ${STREAMS}>; var<workgroup> gate: array<array<${V}, ${HID}>, ${STREAMS}>; var<workgroup> len: u32;
@compute @workgroup_size(192) fn main(${ARGS}) {
  let d = wg.y; ${streams((p) => `let s${p} = seqs[wg.x * ${STREAMS}u + ${p}u];`)}
  if (me == 0u) { len = ${range(STREAMS).map((p) => `s${p}.nword`).reduce((a, b) => `max(${a}, ${b})`)}; } let n = workgroupUniformLoad(&len);
  for (var step = 0u; step < n; step++) {
    // a passage that has ended goes on computing, but stores nothing
    ${streams((p) => `let on${p} = step < s${p}.nword; let row${p} = (s${p}.word + select(0u, select(step, s${p}.nword - 1u - step, d == 1u), on${p})) * 2u + d;`)}
    for (var g = me; g < ${HID / C4}u; g += 192u) {
      ${streams((p) => cols.map((j) => `var a${p}_${j} = ${V}(0.0);`).join(" "))}
      for (var k = 0u; k < ${h4}u; k++) {
        let q = ((d * ${HID / C4}u + g) * ${h4}u + k) * ${C4}u; ${cols.map((j) => `let m${j} = R[q + ${j}u];`).join(" ")}
        ${streams((p) => `let h${p} = h[${p}][k]; ${cols.map((j) => `a${p}_${j} += m${j} * h${p};`).join(" ")}`)}
      }
      ${cols.map((j) => `let at${j} = g * ${C4}u + ${j}u; ${streams((p) => `gate[${p}][at${j}] = ${V}(vec4f(wx[row${p} * ${HID}u + at${j}]) + vec4f(a${p}_${j}));`)}`).join(" ")}
    }
    workgroupBarrier();
    let on = array<bool, ${STREAMS}>(${range(STREAMS).map((p) => "on" + p)}); let row = array<u32, ${STREAMS}>(${range(STREAMS).map((p) => "row" + p)});
    for (var y = me; y < ${STREAMS * h4}u; y += 192u) {
      let p = y / ${h4}u; let e = y % ${h4}u;
      let i = 1.0 / (1.0 + exp(-vec4f(gate[p][e]))); let u = 1.0 / (1.0 + exp(-vec4f(gate[p][${h4}u + e]))); let f = 1.0 / (1.0 + exp(-vec4f(gate[p][${2 * h4}u + e])));
      // Metal's tanh returns NaN for large inputs
      let cc = f * c[p][e] + i * tanh(clamp(vec4f(gate[p][${3 * h4}u + e]), vec4f(-20.0), vec4f(20.0)));
      let hh = ${V}(u * tanh(clamp(cc, vec4f(-20.0), vec4f(20.0))));
      c[p][e] = cc; h[p][e] = hh; if (on[p]) { o[row[p] * ${h4}u + e] = hh; }
    }
    workgroupBarrier();
  }
}`,
    // 8 words against one label: relu((word * label) · Wc + word' + label') · W3
    head: bind(["w", V], ["l", V], ["W", M], ["W3", "mat4x4f"], ["tiles", "u32"], ["o", "f32", 1]) + `
const B3 = vec3f(BIAS3);
var<workgroup> d: array<${V}, ${TILE * r4}>; var<workgroup> part: array<array<vec4f, ${TILE}>, ${WG}>;
@compute @workgroup_size(${WG}) fn main(${ARGS}, @builtin(num_workgroups) nw: vec3u) {
  let t0 = wg.x * ${TILE}u; let si = tiles[wg.x]; let lab = (si * nw.y + wg.y) * ${LAB}u;
  for (var i = me; i < ${TILE * r4}u; i += ${WG}u) { d[i] = w[(t0 + i / ${r4}u) * ${LAB}u + ${H4}u + i % ${r4}u] * l[lab + ${H4}u + i % ${r4}u]; }
  workgroupBarrier();
  var s: array<vec4f, ${TILE}>;
  ${groups(H4)} {${product("W", r4, (r) => `d[k + ${r * r4}u]`, (r, c) => `w[(t0 + ${r}u) * ${LAB}u + ${c}] + l[lab + ${c}]`)}
    ${store((r, c, a) => `s[${r}] += W3[${c}] * max(vec4f(${a}), vec4f(0.0));`)}
  }
  part[me] = s;
  workgroupBarrier();
  if (me < ${TILE}u) {
    var v = vec4f(0.0); for (var i = 0u; i < ${WG}u; i++) { v += part[i][me]; }
    let p = ((t0 + me) * nw.y + wg.y) * 3u; let y = v.xyz + B3; o[p] = y.x; o[p + 1u] = y.y; o[p + 2u] = y.z;
  }
}`,
  };
}

/** Float32 -> half precision, as raw bits. */
function toHalf(a) {
  if (globalThis.Float16Array) return new Float16Array(a);
  const f = new Float32Array(1), u = new Uint32Array(f.buffer), out = new Uint16Array(a.length);
  for (let i = 0; i < a.length; i++) {
    const s = a[i] < 0 ? 0x8000 : 0; f[0] = Math.abs(a[i]);
    if (f[0] < 2 ** -14) out[i] = s | Math.round(f[0] * 2 ** 24);
    else { const r = u[0] & 0x1fff; out[i] = s | (((u[0] - 0x38000000) >>> 13) + (r > 0x1000 || (r === 0x1000 && u[0] & 0x2000) ? 1 : 0)); }
  }
  return out;
}

export class GpuNer {
  /** files: {encoder, head, wx, lstm} as Uint8Array (lstm is lstm.bin). */
  static async open(files, { full = false, features = [], streams = 0 } = {}) {
    const a = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" });
    if (!a) throw new Error("no WebGPU adapter");
    const half = !full && a.features.has("shader-f16"), requiredLimits = {};
    for (const k of ["maxComputeWorkgroupStorageSize", "maxStorageBufferBindingSize", "maxBufferSize"]) requiredLimits[k] = a.limits[k];
    const device = await a.requestDevice({ requiredFeatures: [...(half ? ["shader-f16"] : []), ...features], requiredLimits });
    return checked(device, () => new GpuNer(device, files, half, streams));
  }

  constructor(device, files, half, streams) {
    this.device = device; this.half = half; this.streams = streams || lstmStreams(half, device.limits.maxComputeWorkgroupStorageSize); this.cap = {}; this.buf = {};
    const S = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST, C4 = half ? 2 : 1;
    const put = (data) => { const b = device.createBuffer({ size: Math.ceil(data.byteLength / 4) * 4, usage: S, mappedAtCreation: true }); new Uint8Array(b.getMappedRange()).set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength)); b.unmap(); return b; };
    const num = (d) => put(half ? toHalf(d) : d), enc = readOnnx(files.encoder), head = readOnnx(files.head), wx = readOnnx(files.wx);
    /** Weights [K x O] with one scale per output, as 4x4 blocks ordered group, input, column; `order` says which output goes where. */
    const matrix = (parts, order) => {
      const K = parts[0].K, O = parts.reduce((s, p) => s + p.O, 0), m = new Float32Array(K * O), k4 = K / 4; let base = 0;
      const place = new Int32Array(O); (order || range(O)).forEach((from, to) => (place[from] = to));
      for (const { q, s, K, O } of parts) {
        for (let o = 0; o < O; o++) { const to = place[base + o], v = to >> 2, g = Math.floor(v / C4), j = v % C4, i = to & 3; for (let k = 0; k < K; k++) m[((g * k4 + (k >> 2)) * C4 + j) * 16 + (k & 3) * 4 + i] = q[k * O + o] * s[o]; }
        base += O;
      }
      return num(m);
    };
    const quant = (g, name) => { const [q, s] = g.nodes.get(name).inputs, t = g.tensors.get(q); return { q: t.data, s: g.tensors.get(s).data, K: t.dims[0], O: t.dims[1] }; };
    const P = "/core/token_rep_layer/", L = P + "bert_layer/model/layers.", T = "core.token_rep_layer.bert_layer.model.";
    const mat = (node) => quant(enc, enc.nodes.get(node + "/MatMul_output_0").inputs[1]), scale = (n) => put(enc.tensors.get(T + n + ".weight").data);
    // q, k, v: each head's first and second half interleaved four by four
    const pairs = range(3 * HEADS).flatMap((h) => range(HD / 8).flatMap((i) => [0, 1].flatMap((s) => range(4).map((e) => h * HD + s * (HD / 2) + i * 4 + e))));
    const gated = range(f4).flatMap((i) => [0, 1].flatMap((s) => range(4).map((e) => s * FF + i * 4 + e)));
    const e = enc.tensors.get(T + "embeddings.tok_embeddings.weight_q").data;
    this.w = {
      E: put(e), es: put(enc.tensors.get(T + "embeddings.tok_embeddings.weight_s").data), en: scale("embeddings.norm"), fn: scale("final_norm"),
      layers: range(LAYERS).map((i) => ({ an: i ? scale(`layers.${i}.attn_norm`) : null, mn: scale(`layers.${i}.mlp_norm`), qkv: matrix([mat(`${L}${i}/attn/Wqkv`)], pairs), o: matrix([mat(`${L}${i}/attn/Wo`)]), wi: matrix([mat(`${L}${i}/mlp/Wi`)], gated), wf: matrix([mat(`${L}${i}/mlp/Wo`)]) })),
      proj: matrix([mat(P + "projection")]), projB: num(enc.tensors.get("core.token_rep_layer.projection.bias").data),
      wx: matrix([quant(wx, "w")]), wxB: num(wx.tensors.get("b").data),
      // word side: ta (no bias) then tb; label side: la then lb
      word: matrix([quant(head, "w_ta"), quant(head, "w_tb")]), label: matrix([quant(head, "w_la"), quant(head, "w_lb")]), c: matrix([quant(head, "w_c")]),
    };
    const join = (a, b) => { const r = new Float32Array(HH + REP); if (a) r.set(a); r.set(b, HH); return num(r); }, ht = (n) => head.tensors.get(n).data;
    this.w.wordB = join(null, ht("b_tb")); this.w.labelB = join(ht("b_0"), ht("b_lb"));
    const w3 = quant(head, "w_3"), m3 = new Float32Array(H4 * 16); for (let k = 0; k < HH; k++) for (let o = 0; o < 3; o++) m3[(k >> 2) * 16 + (k & 3) * 4 + o] = w3.q[k * 3 + o] * w3.s[o];
    this.w.w3 = put(m3);
    // lstm.bin: a float scale per row, then int8 rows of R [2 directions x 4 gates x 384, 384]
    const nr = 8 * HID, rs = new Float32Array(files.lstm.slice(0, nr * 4).buffer), rq = new Int8Array(files.lstm.buffer, files.lstm.byteOffset + nr * 4), R = new Float32Array(nr * HID);
    for (let r = 0; r < nr; r++) { const v = r >> 2, g = Math.floor(v / C4), j = v % C4; for (let k = 0; k < HID; k++) R[((g * h4 + (k >> 2)) * C4 + j) * 16 + (k & 3) * 4 + (r & 3)] = rq[r * HID + k] * rs[r]; }
    this.w.R = num(R);
    const b3 = head.nodes.get("logits").inputs.map((n) => head.tensors.get(n)?.data).find(Boolean);
    const turnBy = enc.tensors.get(enc.nodes.get(L + "0/attn/rotary_emb/MatMul_output_0").inputs[0]).data;
    const freqs = range(HD / 8).map((i) => `vec4f(${[...turnBy.subarray(i * 4, i * 4 + 4)].join(", ")})`).join(", ");
    this.pipes = Object.fromEntries(Object.entries(kernels(half, this.streams)).map(([k, code]) => [k, device.createComputePipeline({ layout: "auto", compute: { module: device.createShaderModule({ code: code.replace("BIAS3", [...b3].join(", ")).replace("FREQS", freqs) }), entryPoint: "main" } })]));
  }

  /** Buffers and bind groups for at least this many of each. */
  reserve(need) {
    const cap = this.cap = Object.fromEntries(Object.entries(need).map(([k, v]) => [k, Math.max(this.cap[k] || 0, Math.ceil((v * 1.15) / TILE) * TILE)]));
    Object.values(this.buf).forEach((b) => b.destroy());
    const { device, w, pipes } = this, S = GPUBufferUsage.STORAGE, IN = S | GPUBufferUsage.COPY_DST, F = this.half ? 2 : 4, mk = (size, usage = S) => device.createBuffer({ size, usage });
    const { tok, word, label, seq, out } = cap;
    const b = this.buf = {
      ids: mk(tok * 4, IN), seqs: mk(seq * 16, IN), tokTiles: mk((tok / TILE) * 4, IN), wordTiles: mk((word / TILE) * 4, IN), wordAt: mk(word * 4, IN), labelAt: mk(label * 4, IN),
      x: mk(tok * D * 4), z: mk(tok * 3 * D * F), att: mk(tok * D * F), words: mk(word * REP * F), labels: mk(label * REP * F), wx: mk(word * HH * F), rnn: mk(word * REP * F),
      word2: mk(word * LAB * 4 * F), label2: mk(label * LAB * 4 * F), out: mk(out * 4, S | GPUBufferUsage.COPY_SRC), read: mk(out * 4, GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ),
    };
    const g = (p, ...list) => [p, device.createBindGroup({ layout: pipes[p].getBindGroupLayout(0), entries: list.map((buffer, binding) => buffer && { binding, resource: { buffer } }).filter(Boolean) })];
    this.steps = [
      [...g("embed", b.ids, w.E, w.es, w.en, b.x), "tok"],
      ...w.layers.flatMap((l, i) => [
        [...(i ? g("qkv", b.x, l.an, l.qkv, b.seqs, b.tokTiles, b.z) : g("qkv0", b.x, null, l.qkv, b.seqs, b.tokTiles, b.z)), "tok"],
        [...g(i % 3 ? "local" : "global", b.z, b.seqs, b.tokTiles, b.att), "heads"],
        [...g("feed", b.x, b.att, l.mn, l.o, l.wi, l.wf), "tok"],
      ]),
      [...g("reps", b.x, b.wordAt, w.fn, w.proj, w.projB, b.words), "word"], [...g("reps", b.x, b.labelAt, w.fn, w.proj, w.projB, b.labels), "label"],
      [...g("wide", b.words, w.wx, w.wxB, b.wx), "word"], [...g("lstm", b.wx, w.R, b.seqs, b.rnn), "seq"],
      [...g("both", b.rnn, w.word, w.wordB, b.word2), "word"], [...g("both", b.labels, w.label, w.labelB, b.label2), "label"],
      [...g("head", b.word2, b.label2, w.c, w.w3, b.wordTiles, b.out), "pairs"],
    ];
  }

  encode(enc, count) {
    const pass = enc.beginComputePass();
    for (const [p, g, c] of this.steps) { pass.setPipeline(this.pipes[p]); pass.setBindGroup(0, g); pass.dispatchWorkgroups(...count[c]); }
    pass.end();
  }

  /** rows: encodeRow() results, all with the same labels. -> per row Float32Array [words, labels, 3]. One batch at a time. */
  async run(rows, nLabels) {
    const up = (n) => Math.ceil(n / TILE) * TILE, n = rows.length, seqs = new Uint32Array(Math.ceil(n / this.streams) * this.streams * 4); let tok = 0, word = 0;
    rows.forEach((r, i) => { seqs.set([tok, r.ids.length, word, r.words.length], i * 4); tok += up(r.ids.length); word += up(r.words.length); });
    const ids = new Uint32Array(tok), tokTiles = new Uint32Array(tok / TILE), wordTiles = new Uint32Array(word / TILE), wordAt = new Uint32Array(word), labelAt = new Uint32Array(up(n * nLabels));
    rows.forEach((r, i) => {
      const at = starts(r), [t, nt, w, nw] = seqs.subarray(i * 4, i * 4 + 4); let a = w, b = i * nLabels;
      ids.set(r.ids, t); tokTiles.fill(i, t / TILE, (t + up(nt)) / TILE); wordTiles.fill(i, w / TILE, (w + up(nw)) / TILE);
      at.w.forEach((j) => (wordAt[a++] = t + j)); at.l.forEach((j) => (labelAt[b++] = t + j));
    });
    const need = { tok, word, label: labelAt.length, seq: n, out: word * nLabels * 3 };
    if (Object.entries(need).some(([k, v]) => !(v <= this.cap[k]))) await checked(this.device, () => this.reserve(need));
    const { device, buf } = this, q = device.queue;
    for (const [k, v] of Object.entries({ ids, seqs, tokTiles, wordTiles, wordAt, labelAt })) q.writeBuffer(buf[k], 0, v);
    const count = { tok: [tok / TILE], heads: [tok / TILE, HEADS], word: [word / TILE], label: [labelAt.length / TILE], seq: [Math.ceil(n / this.streams), 2], pairs: [word / TILE, nLabels] };
    const enc = device.createCommandEncoder();
    this.encode(enc, count);
    enc.copyBufferToBuffer(buf.out, 0, buf.read, 0, need.out * 4);
    q.submit([enc.finish()]);
    await buf.read.mapAsync(GPUMapMode.READ, 0, need.out * 4);
    const all = new Float32Array(buf.read.getMappedRange(0, need.out * 4).slice(0)); buf.read.unmap();
    return rows.map((r, i) => all.subarray(seqs[i * 4 + 2] * nLabels * 3, (seqs[i * 4 + 2] + r.words.length) * nLabels * 3));
  }
}
