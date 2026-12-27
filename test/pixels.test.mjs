// The WebAssembly pixel loops must give the same bytes as the JavaScript ones.
import test from "node:test"; import assert from "node:assert/strict";
import { rgbaToGray, resizeArea, resizeBilinear, halve, estimateSkew, rotatePage, usePixels } from "../src/image.js";
import { pixels } from "../src/pixels.js";
let s = 7; const rnd = () => (s = (s * 1103515245 + 12345) & 0x7fffffff) / 0x7fffffff, int = (a, b) => a + Math.floor(rnd() * (b - a + 1));
const noise = (n) => Uint8Array.from({ length: n }, () => (rnd() < 0.3 ? 255 : rnd() * 256));
const both = (f, what) => { usePixels(false); const a = f(); usePixels(true); const b = f(); assert.ok(Buffer.compare(Buffer.from(a.buffer ?? a), Buffer.from(b.buffer ?? b)) === 0, what); };
test("WebAssembly SIMD runs here", () => assert.ok(pixels));
test("gray", () => {
  for (const n of [1, 7, 8, 9, 1003, 300001]) { const p = noise(4 * n); for (let i = 3; i < p.length; i += 4) p[i] = 255; both(() => rgbaToGray(p, n, 1), `opaque ${n}`); p[4 * int(0, n - 1) + 3] = 90; both(() => rgbaToGray(p, n, 1), `see-through ${n}`); }
});
test("shrink, whole and windowed", () => {
  for (let k = 0; k < 250; k++) {
    const W = int(1, 400), H = int(1, 300), g = noise(W * H), w = int(1, W), h = int(1, H), x = int(0, W - w), y = int(0, H - h), nw = int(1, w), nh = int(1, h);
    both(() => resizeArea(g, w, h, nw, nh, y * W + x, W), `${W}x${H} ${w}x${h}+${x}+${y} -> ${nw}x${nh}`);
    both(() => resizeArea(g, W, H, int(1, 1) * nw, nh), "whole");
  }
  // shrinks one way, grows the other
  for (let k = 0; k < 60; k++) { const w = int(1, 90), h = int(40, 90), g = noise(w * h), nw = int(1, 300); both(() => resizeArea(g, w, h, nw, 32), `${w}x${h} -> ${nw}x32`); }
  const g = noise(1700 * 2200); both(() => resizeArea(g, 1700, 2200, 989, 1280), "page"); both(() => resizeArea(g, 1211, 47, 824, 32, 1700 * 900 + 77, 1700), "line of the page");
});
test("grow", () => { for (let k = 0; k < 150; k++) { const w = int(1, 200), h = int(1, 60), g = noise(w * h), nw = int(1, 500), nh = int(1, 90); both(() => resizeBilinear(g, w, h, nw, nh), `${w}x${h} -> ${nw}x${nh}`); } });
test("halve", () => { for (let k = 0; k < 80; k++) { const w = int(2, 200), h = int(2, 60), g = noise(w * h); both(() => halve(g, w, h).data, `${w}x${h}`); } });
test("skew angle", () => {
  const w = 900, h = 1200, g = new Uint8Array(w * h).fill(255);
  for (let y = 60; y < 1100; y += 24) for (let r = 0; r < 9; r++) for (let x = 80; x < 820; x++) if (rnd() < 0.5) g[(y + r) * w + x] = 20;
  for (const a of [0, 0.4, -1.7, 3.3, -4.6]) { const t = rotatePage(g, w, h, a); usePixels(false); const j = estimateSkew(t, w, h); usePixels(true); assert.equal(estimateSkew(t, w, h), j); }
});
