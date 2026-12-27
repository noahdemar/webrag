// Typed-array image ops mirroring the cv2 calls in indra_ocr.
// Grayscale pages are Uint8Array (or Uint8ClampedArray) [h*w], row-major.
// The hot loops also exist in WebAssembly with identical output (pixels.js); the
// JavaScript here is the reference, and what runs where that is unavailable.
import { pixels } from "./pixels.js";

/** For tests and timings: false makes everything use the JavaScript loops. */
let P = pixels;
export const usePixels = (on) => { P = on ? pixels : null; };

/** RGBA ImageData -> grayscale Uint8Array (ITU-R 601 luma, like pdfium grayscale). */
export function rgbaToGray(rgba, w, h) {
  const n = w * h, fast = P?.gray(rgba, n);
  if (fast) return fast;
  const out = new Uint8Array(n);
  for (let i = 0, j = 0; i < n; i++, j += 4) {
    // canvas alpha is over transparent black; composite onto white paper first
    const a = rgba[j + 3] / 255;
    const r = rgba[j] * a + 255 * (1 - a);
    const g = rgba[j + 1] * a + 255 * (1 - a);
    const b = rgba[j + 2] * a + 255 * (1 - a);
    out[i] = (77 * r + 150 * g + 29 * b) >> 8;
  }
  return out;
}

/** Bilinear resize of a gray plane to (nw, nh) — cv2.INTER_LINEAR. */
export function resizeBilinear(gray, w, h, nw, nh) {
  if (P) return P.bilinear(gray, w, h, nw, nh);
  const out = new Uint8Array(nw * nh);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const y0 = Math.floor(fy), wy = fy - y0;
    const ya = Math.max(0, Math.min(h - 1, y0));
    const yb = Math.max(0, Math.min(h - 1, y0 + 1));
    for (let x = 0; x < nw; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const x0 = Math.floor(fx), wx = fx - x0;
      const xa = Math.max(0, Math.min(w - 1, x0));
      const xb = Math.max(0, Math.min(w - 1, x0 + 1));
      const p00 = gray[ya * w + xa], p01 = gray[ya * w + xb];
      const p10 = gray[yb * w + xa], p11 = gray[yb * w + xb];
      const p = (p00 * (1 - wx) + p01 * wx) * (1 - wy) + (p10 * (1 - wx) + p11 * wx) * wy;
      out[y * nw + x] = p < 0 ? 0 : p > 255 ? 255 : p | 0;
    }
  }
  return out;
}

/** Box-filter spans for one axis: out pixel i covers src [lo[i], hi[i]) with
 *  partial coverage wLo on the first and wHi on the last source pixel. */
function areaSpans(n, nn) {
  const r = n / nn, lo = new Int32Array(nn), hi = new Int32Array(nn);
  const wLo = new Float32Array(nn), wHi = new Float32Array(nn);
  for (let i = 0; i < nn; i++) {
    const a = i * r, b = Math.min(n, a + r);
    lo[i] = Math.floor(a); hi[i] = Math.min(n, Math.ceil(b - 1e-9));
    wLo[i] = Math.min(b, lo[i] + 1) - a;
    wHi[i] = hi[i] - 1 > lo[i] ? b - (hi[i] - 1) : 0;
  }
  return { lo, hi, wLo, wHi, inv: 1 / r };
}

/** Area-average downscale — cv2.INTER_AREA (used when shrinking). Separable:
 *  sum source rows into one accumulator row, then sum that along x. */
export function resizeArea(gray, w, h, nw, nh, from = 0, stride = w) {
  // from/stride: shrink a w x h window of a larger plane without copying it out
  if (P) return P.area(gray, w, h, nw, nh, from, stride);
  const out = new Uint8Array(nw * nh);
  const X = areaSpans(w, nw), Y = areaSpans(h, nh), k = X.inv * Y.inv;
  const acc = new Float32Array(w);
  for (let y = 0; y < nh; y++) {
    const y0 = Y.lo[y], y1 = Y.hi[y];
    acc.fill(0);
    for (let yy = y0; yy < y1; yy++) {
      const c = yy === y0 ? Y.wLo[y] : yy === y1 - 1 ? Y.wHi[y] : 1;
      const row = from + yy * stride;
      if (c === 1) for (let x = 0; x < w; x++) acc[x] += gray[row + x];
      else for (let x = 0; x < w; x++) acc[x] += gray[row + x] * c;
    }
    const drow = y * nw;
    for (let x = 0; x < nw; x++) {
      const a = X.lo[x], b = X.hi[x];
      let v = acc[a] * X.wLo[x];
      if (b - 1 > a) {
        for (let xx = a + 1; xx < b - 1; xx++) v += acc[xx];
        v += acc[b - 1] * X.wHi[x];
      }
      out[drow + x] = Math.min(255, v * k + 1e-3);   // rounding can nudge white past 255 and wrap
    }
  }
  return out;
}

/** Exact 2x2 average: a cheap first step for models that see the page small. */
export function halve(gray, w, h) {
  if (P) return { data: P.halve(gray, w, h), w: w >> 1, h: h >> 1 };
  const hw = w >> 1, hh = h >> 1, out = new Uint8Array(hw * hh);
  for (let y = 0, o = 0; y < hh; y++) {
    let a = 2 * y * w, b = a + w;
    for (let x = 0; x < hw; x++, a += 2, b += 2) out[o++] = (gray[a] + gray[a + 1] + gray[b] + gray[b + 1] + 2) >> 2;
  }
  return { data: out, w: hw, h: hh };
}

/** cv2.resize choosing INTER_AREA down / INTER_LINEAR up, like the pipeline. */
export function resizeGray(gray, w, h, nw, nh) {
  if (nw === w && nh === h) return gray;
  return (nw * nh < w * h ? resizeArea : resizeBilinear)(gray, w, h, nw, nh);
}

/** Float32 gray plane bilinear resize (mask output path). */
export function resizeBilinearF(f, w, h, nw, nh) {
  const out = new Float32Array(nw * nh);
  const sx = w / nw, sy = h / nh;
  for (let y = 0; y < nh; y++) {
    const fy = (y + 0.5) * sy - 0.5;
    const y0 = Math.floor(fy), wy = fy - y0;
    const ya = Math.max(0, Math.min(h - 1, y0));
    const yb = Math.max(0, Math.min(h - 1, y0 + 1));
    for (let x = 0; x < nw; x++) {
      const fx = (x + 0.5) * sx - 0.5;
      const x0 = Math.floor(fx), wx = fx - x0;
      const xa = Math.max(0, Math.min(w - 1, x0));
      const xb = Math.max(0, Math.min(w - 1, x0 + 1));
      const p00 = f[ya * w + xa], p01 = f[ya * w + xb];
      const p10 = f[yb * w + xa], p11 = f[yb * w + xb];
      out[y * nw + x] = (p00 * (1 - wx) + p01 * wx) * (1 - wy) + (p10 * (1 - wx) + p11 * wx) * wy;
    }
  }
  return out;
}

/** np.rot90(-k): k quarter turns clockwise (k=1 -> 90° CW). Returns {data,w,h}. */
export function rot90cw(gray, w, h, k) {
  k = ((k % 4) + 4) % 4;
  if (k === 0) return { data: gray, w, h };
  let nw = k % 2 ? h : w, nh = k % 2 ? w : h;
  const out = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      let nx, ny;
      if (k === 1) { nx = h - 1 - y; ny = x; }
      else if (k === 2) { nx = w - 1 - x; ny = h - 1 - y; }
      else { nx = y; ny = w - 1 - x; }
      out[ny * nw + nx] = gray[row + x];
    }
  }
  return { data: out, w: nw, h: nh };
}

/** cv2.getRotationMatrix2D + warpAffine(bilinear, BORDER_REPLICATE): rotate about
 *  centre by `deg` counter-clockwise (positive = CCW), same output size. */
export function rotatePage(gray, w, h, deg) {
  const rad = (deg * Math.PI) / 180;
  const cos = Math.cos(rad), sin = Math.sin(rad);
  const cx = w / 2, cy = h / 2;
  // inverse map: dst = R(+deg) src  =>  src = R(-deg) dst, stepped along each row
  const out = new Uint8Array(w * h);
  const xm = w - 1, ym = h - 1;
  for (let y = 0; y < h; y++) {
    const dy = y - cy, bx = sin * dy + cx - cos * cx, by = cos * dy + cy + sin * cx;
    for (let x = 0, o = y * w; x < w; x++, o++) {
      const sx = bx + cos * x, sy = by - sin * x;
      if (sx >= 0 && sy >= 0 && sx < xm && sy < ym) {
        const x0 = sx | 0, y0 = sy | 0, wx = sx - x0, wy = sy - y0, i = y0 * w + x0;
        const a = gray[i], b = gray[i + 1], c = gray[i + w], d = gray[i + w + 1];
        const t = a + (b - a) * wx;
        out[o] = t + (c + (d - c) * wx - t) * wy;
      } else {   // BORDER_REPLICATE
        const qx = sx < 0 ? 0 : sx > xm ? xm : Math.round(sx), qy = sy < 0 ? 0 : sy > ym ? ym : Math.round(sy);
        out[o] = gray[qy * w + qx];
      }
    }
  }
  return out;
}

const DESKEW_MAX = 5.0, DESKEW_MIN = 0.3;
const INK_MIN = 0.25;   // above paper tint and scanner noise

/** Degrees (CCW) that straighten the text rows — port of pipeline.estimate_skew. */
export function estimateSkew(gray, w, h, side = 800) {
  const s = side / Math.max(h, w);
  const small = resizeArea(gray, w, h, Math.max(1, Math.round(w * s)), Math.max(1, Math.round(h * s)));
  const sw = Math.max(1, Math.round(w * s)), sh = Math.max(1, Math.round(h * s));
  // Row-profile sharpness at angle a only needs each ink pixel's rotated y, so
  // project the ink pixels instead of resampling the whole page per angle.
  let mean = 0, n = 0;
  const px = new Float32Array(sw * sh), py = new Float32Array(sw * sh), pv = new Float32Array(sw * sh);
  // Four neighbours in a row move together (within 0.15 px at 5 degrees), so they
  // count as one point.
  for (let y = 0, i = 0; y < sh; y++) {
    for (let x = 0; x < sw; x += 4) {
      let ink = 0;
      for (const e = Math.min(sw, x + 4) - x + i; i < e; i++) {
        const v = (255 - small[i]) / 255;
        mean += v;
        if (v > INK_MIN) ink += v;
      }
      if (ink) { px[n] = x + 1.5 - sw / 2; py[n] = y - sh / 2; pv[n++] = ink; }
    }
  }
  if (mean / (sw * sh) < 0.003) return 0.0;
  const prof = new Float64Array(sh + 2);
  const sharpness = P ? P.sharpness(px, py, pv, n, sh) : (a) => {
    const rad = (a * Math.PI) / 180, cos = Math.cos(rad), sin = Math.sin(rad), oy = sh / 2;
    prof.fill(0);
    for (let i = 0; i < n; i++) {
      const y = sin * px[i] + cos * py[i] + oy;
      if (y < 0 || y >= sh) continue;
      const y0 = y | 0, f = (y - y0) * pv[i];
      prof[y0] += pv[i] - f; prof[y0 + 1] += f;
    }
    let acc = 0;
    for (let y = 1; y < sh; y++) { const d = prof[y] - prof[y - 1]; acc += d * d; }
    return acc;
  };
  let best = -DESKEW_MAX, bestS = -Infinity;
  for (let a = -DESKEW_MAX; a <= DESKEW_MAX + 1e-6; a += 0.5) {
    const s2 = sharpness(a);
    if (s2 > bestS) { bestS = s2; best = a; }
  }
  let best2 = best, bestS2 = -Infinity;
  for (let a = best - 0.5; a <= best + 0.5 + 1e-6; a += 0.1) {
    const s2 = sharpness(a);
    if (s2 > bestS2) { bestS2 = s2; best2 = a; }
  }
  return Math.abs(best2) >= DESKEW_MIN ? best2 : 0;
}

/** The page rotated so that `deg` CCW tilt is undone. */
export function deskew(gray, w, h, deg) {
  return rotatePage(gray, w, h, deg);
}

/** Map a box on the deskewed page back to the turned page (pipeline.unrotate_box). */
export function unrotateBox(box, deg, w, h) {
  const rad = (deg * Math.PI) / 180;
  const cos = Math.cos(rad), sin = Math.sin(rad);
  const cx = w / 2, cy = h / 2;
  const [x0, y0, x1, y1] = box;
  const xs = [x0, x1, x0, x1], ys = [y0, y0, y1, y1];
  let nx0 = Infinity, ny0 = Infinity, nx1 = -Infinity, ny1 = -Infinity;
  for (let i = 0; i < 4; i++) {
    const dx = xs[i] - cx, dy = ys[i] - cy;
    const mx = cos * dx - sin * dy + cx;
    const my = sin * dx + cos * dy + cy;
    nx0 = Math.min(nx0, mx); nx1 = Math.max(nx1, mx);
    ny0 = Math.min(ny0, my); ny1 = Math.max(ny1, my);
  }
  return [
    Math.round(Math.max(0, Math.min(w, nx0)) * 10) / 10,
    Math.round(Math.max(0, Math.min(h, ny0)) * 10) / 10,
    Math.round(Math.max(0, Math.min(w, nx1)) * 10) / 10,
    Math.round(Math.max(0, Math.min(h, ny1)) * 10) / 10,
  ];
}

/** median of a numeric array (small helper, sorts a copy). */
export function median(a) {
  if (!a.length) return 0;
  const s = Float64Array.from(a).sort();
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}
