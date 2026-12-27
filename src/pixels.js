// WebAssembly versions of the pixel loops in image.js (source: pixels.c). `pixels` is
// null where WebAssembly SIMD is missing, and image.js then uses its own loops.
import code from "./pixels-wasm.js";

const STRIP = 1 << 18;          // RGBA is converted this many pixels at a time
let x, u8, base, held = null, heldEnd = 0;

function room(end) {
  const short = end - x.memory.buffer.byteLength;
  if (short > 0) x.memory.grow(Math.ceil(short / 65536));
  if (u8?.buffer !== x.memory.buffer) u8 = new Uint8Array(x.memory.buffer);
}
const up = (p) => (p + 15) & ~15;

/** Address of a plane in wasm memory. The last large one stays there, because every
 *  line of a page is cut from the same plane; planes are never changed once made. */
function place(g, len) {
  if (held === g) return base;
  if (len >= 1 << 19) { room(base + len + 16); u8.set(g, base); held = g; heldEnd = up(base + len + 16); return base; }
  room(heldEnd + len + 16); u8.set(g, heldEnd);
  return heldEnd;
}
const after = (p, len) => (p === base && held ? heldEnd : up(p + len + 16));

const api = {
  /** null if some pixel is see-through. */
  gray(rgba, n) {
    const out = new Uint8Array(n), a = heldEnd, b = up(a + 4 * STRIP);
    room(b + STRIP + 16);
    for (let i = 0; i < n; i += STRIP) {
      const m = Math.min(STRIP, n - i);
      u8.set(rgba.subarray(4 * i, 4 * (i + m)), a);
      if (!x.gray(a, b, m)) return null;
      out.set(u8.subarray(b, b + m), i);
    }
    return out;
  },
  halve(g, w, h) {
    const n = (w >> 1) * (h >> 1), p = place(g, w * h), o = after(p, w * h);
    room(o + n + 16); x.halve(p, w, h, o);
    return u8.slice(o, o + n);
  },
  area(g, w, h, nw, nh, from, stride) {
    const p = place(g, g.length), o = after(p, g.length), t = up(o + nw * nh + 16);
    room(t + 16 * (nw + nh) + 4 * w + 64); x.area(p + from, stride, w, h, nw, nh, o, t);
    return u8.slice(o, o + nw * nh);
  },
  bilinear(g, w, h, nw, nh) {
    const p = place(g, w * h), o = after(p, w * h), t = up(o + nw * nh + 16);
    room(t + 16 * nw); x.bilinear(p, w, h, nw, nh, o, t);
    return u8.slice(o, o + nw * nh);
  },
  /** angle in degrees -> sharpness, for n ink points. Valid until the next call to anything here. */
  sharpness(px, py, pv, n, sh) {
    const a = heldEnd, b = a + 4 * n, c = b + 4 * n, d = up(c + 4 * n);
    room(d + 8 * (sh + 2));
    const f = new Float32Array(x.memory.buffer, a, 3 * n);
    f.set(px.subarray(0, n)); f.set(py.subarray(0, n), n); f.set(pv.subarray(0, n), 2 * n);
    return (deg) => { const r = (deg * Math.PI) / 180; return x.sharpness(a, b, c, n, Math.sin(r), Math.cos(r), sh, d); };
  },
};

function start() {
  try {
    const bytes = Uint8Array.from(atob(code), (c) => c.charCodeAt(0));
    x = new WebAssembly.Instance(new WebAssembly.Module(bytes)).exports;
    base = heldEnd = up(x.__heap_base.value);
    return api;
  } catch { return null; }
}
export const pixels = start();
