// Just enough ONNX (protobuf) to get at a model's weights: the hand-written GPU
// kernels read the same .onnx files that onnxruntime does.
//   readOnnx(bytes) -> {tensors: Map(name -> {dims, data: Float32Array | Int8Array}), nodes: Map(name or first output -> {op, inputs})}
const text = new TextDecoder();

function* fields(b, at, end) {
  const varint = () => { let r = 0, m = 1, c; do { c = b[at++]; r += (c & 127) * m; m *= 128; } while (c & 128); return r; };
  while (at < end) {
    const key = varint(), kind = key & 7, id = Math.floor(key / 8);
    if (kind === 0) yield [id, varint(), 0];
    else if (kind === 2) { const n = varint(); yield [id, at, at + n]; at += n; }
    else if (kind === 5) { yield [id, at, at + 4]; at += 4; }
    else if (kind === 1) { yield [id, at, at + 8]; at += 8; }
    else throw new Error("not an ONNX file");
  }
}

export function readOnnx(b) {
  const tensors = new Map(), nodes = new Map(), str = (s, e) => text.decode(b.subarray(s, e));
  for (const [id, s, e] of fields(b, 0, b.length)) {
    if (id !== 7) continue;                                                  // ModelProto.graph
    for (const [gid, gs, ge] of fields(b, s, e)) {
      if (gid === 5) {                                                       // initializer
        const dims = []; let name = "", type = 0, raw = null;
        for (const [t, ts, te] of fields(b, gs, ge)) {
          if (t === 1) { if (te) for (let p = ts; p < te;) { let r = 0, m = 1, c; do { c = b[p++]; r += (c & 127) * m; m *= 128; } while (c & 128); dims.push(r); } else dims.push(ts); }
          else if (t === 2) type = ts;
          else if (t === 8) name = str(ts, te);
          else if (t === 9) raw = [ts, te];
        }
        if (type === 3 && raw) tensors.set(name, { dims, data: new Int8Array(b.buffer, b.byteOffset + raw[0], raw[1] - raw[0]) });
        if (type === 1 && raw) tensors.set(name, { dims, data: new Float32Array(b.slice(raw[0], raw[1]).buffer) });
      } else if (gid === 1) {                                                // node
        const inputs = []; let name = "", op = "", out = "";
        for (const [t, ts, te] of fields(b, gs, ge)) { if (t === 1) inputs.push(str(ts, te)); else if (t === 2) out ||= str(ts, te); else if (t === 3) name = str(ts, te); else if (t === 4) op = str(ts, te); }
        nodes.set(name, { op, inputs }); nodes.set(out, { op, inputs });
      }
    }
  }
  return { tensors, nodes };
}
