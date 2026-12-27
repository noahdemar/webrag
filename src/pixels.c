// The pixel loops of image.js as WebAssembly SIMD. Every function gives exactly the
// bytes its JavaScript twin gives (test/pixels.test.mjs), so sums that JavaScript
// does in double precision are done in double precision here too.
// Build with tools/build_pixels.sh, which writes pixels-wasm.js.
#include <wasm_simd128.h>
typedef unsigned char u8; typedef unsigned short u16;
#define API __attribute__((visibility("default")))

/** Opaque RGBA -> gray. Returns 0 if any pixel is not opaque. */
API int gray(const u8 *p, u8 *out, int n) {
  int i = 0; v128_t alpha = wasm_i8x16_splat(-1);
  const v128_t lo = wasm_i32x4_const_splat(0x00ff00ff), kr = wasm_i32x4_const_splat(77 | 29 << 16), kg = wasm_i32x4_const_splat(150);
  for (; i + 8 <= n; i += 8, p += 32) {
    v128_t a = wasm_v128_load(p), b = wasm_v128_load(p + 16);
    alpha = wasm_v128_and(alpha, wasm_v128_and(a, b));
    #define LUMA(v) wasm_u32x4_shr(wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_v128_and(v, lo), kr), wasm_i32x4_dot_i16x8(wasm_v128_and(wasm_u16x8_shr(v, 8), lo), kg)), 8)
    v128_t w = wasm_i16x8_narrow_i32x4(LUMA(a), LUMA(b));
    wasm_v128_store64_lane(out + i, wasm_u8x16_narrow_i16x8(w, w), 0);
  }
  int ok = (wasm_i32x4_extract_lane(alpha, 0) & wasm_i32x4_extract_lane(alpha, 1) & wasm_i32x4_extract_lane(alpha, 2) & wasm_i32x4_extract_lane(alpha, 3)) >> 24 == -1;
  for (; i < n; i++, p += 4) { out[i] = (77 * p[0] + 150 * p[1] + 29 * p[2]) >> 8; ok &= p[3] == 255; }
  return ok;
}

API void halve(const u8 *src, int w, int h, u8 *out) {
  int hw = w >> 1, hh = h >> 1;
  for (int y = 0; y < hh; y++, out += hw) {
    const u8 *a = src + 2 * y * w, *b = a + w; int x = 0;
    for (; x + 8 <= hw; x += 8) {
      v128_t s = wasm_i16x8_add(wasm_u16x8_extadd_pairwise_u8x16(wasm_v128_load(a + 2 * x)), wasm_u16x8_extadd_pairwise_u8x16(wasm_v128_load(b + 2 * x)));
      s = wasm_u16x8_shr(wasm_i16x8_add(s, wasm_i16x8_const_splat(2)), 2);
      wasm_v128_store64_lane(out + x, wasm_u8x16_narrow_i16x8(s, s), 0);
    }
    for (; x < hw; x++) out[x] = (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2;
  }
}

typedef struct { int lo, hi; float wLo, wHi; } Span;
static double spans(int n, int nn, Span *s) {
  double r = (double)n / nn;
  for (int i = 0; i < nn; i++) {
    double a = i * r, b = a + r < n ? a + r : n;
    int lo = (int)__builtin_floor(a), hi = (int)__builtin_ceil(b - 1e-9);
    if (hi > n) hi = n;
    s[i].lo = lo; s[i].hi = hi;
    s[i].wLo = (b < lo + 1 ? b : lo + 1) - a;
    s[i].wHi = hi - 1 > lo ? b - (hi - 1) : 0;
  }
  return 1 / r;
}
#define U8F32(v, k) wasm_f32x4_convert_i32x4(k ? wasm_u32x4_extend_high_u16x8(v) : wasm_u32x4_extend_low_u16x8(v))

/** tmp: room for nw + nh spans and w + 16 floats */
API void area(const u8 *src, int stride, int w, int h, int nw, int nh, u8 *out, void *tmp) {
  Span *X = tmp, *Y = X + nw; float *acc = (float *)(Y + nh);
  double kx = spans(w, nw, X), k = kx * spans(h, nh, Y);
  for (int y = 0; y < nh; y++, out += nw) {
    int y0 = Y[y].lo, y1 = Y[y].hi;
    for (int yy = y0; yy < y1; yy++) {
      float c = yy == y0 ? Y[y].wLo : yy == y1 - 1 ? Y[y].wHi : 1;
      const u8 *r = src + yy * stride; int x = 0;
      if (yy == y0) {                              // first row: nothing to add to yet
        v128_t vc = wasm_f32x4_splat(c);
        for (; x + 8 <= w; x += 8) {
          v128_t v = wasm_u16x8_load8x8(r + x);
          wasm_v128_store(acc + x, wasm_f32x4_mul(U8F32(v, 0), vc)); wasm_v128_store(acc + x + 4, wasm_f32x4_mul(U8F32(v, 1), vc));
        }
        for (; x < w; x++) acc[x] = r[x] * c;
      } else if (c == 1) {
        for (; x + 8 <= w; x += 8) {
          v128_t v = wasm_u16x8_load8x8(r + x);
          wasm_v128_store(acc + x, wasm_f32x4_add(wasm_v128_load(acc + x), U8F32(v, 0))); wasm_v128_store(acc + x + 4, wasm_f32x4_add(wasm_v128_load(acc + x + 4), U8F32(v, 1)));
        }
        for (; x < w; x++) acc[x] += r[x];
      } else {
        v128_t vc = wasm_f64x2_splat(c);
        for (; x + 4 <= w; x += 4) {
          v128_t v = wasm_u32x4_extend_low_u16x8(wasm_u16x8_extend_low_u8x16(wasm_v128_load32_zero(r + x))), a = wasm_v128_load(acc + x);
          v128_t p = wasm_f64x2_add(wasm_f64x2_promote_low_f32x4(a), wasm_f64x2_mul(wasm_f64x2_convert_low_i32x4(v), vc));
          v128_t q = wasm_f64x2_add(wasm_f64x2_promote_low_f32x4(wasm_i64x2_shuffle(a, a, 1, 1)), wasm_f64x2_mul(wasm_f64x2_convert_low_i32x4(wasm_i64x2_shuffle(v, v, 1, 1)), vc));
          wasm_v128_store(acc + x, wasm_i64x2_shuffle(wasm_f32x4_demote_f64x2_zero(p), wasm_f32x4_demote_f64x2_zero(q), 0, 2));
        }
        for (; x < w; x++) acc[x] = (double)acc[x] + (double)r[x] * c;
      }
    }
    for (int x = 0; x < nw; x++) {
      int a = X[x].lo, b = X[x].hi;
      double v = (double)acc[a] * X[x].wLo;
      if (b - 1 > a) { for (int i = a + 1; i < b - 1; i++) v += acc[i]; v += (double)acc[b - 1] * X[x].wHi; }
      v = v * k + 1e-3;
      out[x] = v > 255 ? 255 : (int)v;
    }
  }
}

/** tmp: room for nw {int, int, double} */
API void bilinear(const u8 *g, int w, int h, int nw, int nh, u8 *out, void *tmp) {
  struct { int a, b; double w; } *X = tmp;
  double sx = (double)w / nw, sy = (double)h / nh;
  #define CLAMP(v, m) ((v) < 0 ? 0 : (v) > (m) ? (m) : (v))
  for (int x = 0; x < nw; x++) { double f = (x + 0.5) * sx - 0.5, o = __builtin_floor(f); int i = (int)o; X[x].a = CLAMP(i, w - 1); X[x].b = CLAMP(i + 1, w - 1); X[x].w = f - o; }
  for (int y = 0; y < nh; y++, out += nw) {
    double f = (y + 0.5) * sy - 0.5, o = __builtin_floor(f), wy = f - o; int i = (int)o;
    const u8 *A = g + CLAMP(i, h - 1) * w, *B = g + CLAMP(i + 1, h - 1) * w;
    for (int x = 0; x < nw; x++) {
      double wx = X[x].w; int a = X[x].a, b = X[x].b;
      double p = (A[a] * (1 - wx) + A[b] * wx) * (1 - wy) + (B[a] * (1 - wx) + B[b] * wx) * wy;
      out[x] = p < 0 ? 0 : p > 255 ? 255 : (int)p;
    }
  }
}

/** Row-profile sharpness of n ink points turned by (sin, cos); prof: sh + 2 doubles. */
API double sharpness(const float *px, const float *py, const float *pv, int n, double sin, double cos, int sh, double *prof) {
  double oy = sh / 2.0, acc = 0;
  for (int i = 0; i < sh + 2; i++) prof[i] = 0;
  for (int i = 0; i < n; i++) {
    double y = sin * px[i] + cos * py[i] + oy;
    if (y < 0 || y >= sh) continue;
    int y0 = (int)y; double f = (y - y0) * pv[i];
    prof[y0] += pv[i] - f; prof[y0 + 1] += f;
  }
  for (int y = 1; y < sh; y++) { double d = prof[y] - prof[y - 1]; acc += d * d; }
  return acc;
}
