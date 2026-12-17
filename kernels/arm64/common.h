#ifndef VELTA_KERNELS_ARM64_COMMON_H
#define VELTA_KERNELS_ARM64_COMMON_H

// Data movement shared by the NEON kernels: BF16 conversion, packing and workspaces.
// Nothing here adds or multiplies two values, so both modes share it unchanged.

#include "arm64.h"
#include <arm_neon.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#define OMP(...) _Pragma(#__VA_ARGS__)
#else
#define OMP(...)
#endif

// ---------------------------------------------------------------------------
// 4-lane BF16 conversion (arithmetic rule 2). Scalar helpers are in runtime/kernels.h.
// ---------------------------------------------------------------------------

static inline uint16x4_t enc4(float32x4_t x) {
    uint32x4_t u = vreinterpretq_u32_f32(x);
    uint32x4_t nan = vcgtq_u32(vandq_u32(u, vdupq_n_u32(0x7fffffffu)), vdupq_n_u32(0x7f800000u));
    uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1));
    uint32x4_t r = vshrq_n_u32(vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), lsb), 16);
    return vmovn_u32(vbslq_u32(nan, vdupq_n_u32(0x7fc0u), r));
}

static inline float32x4_t dec4(uint16x4_t b) {
    return vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(b), 16));
}

static inline float32x4_t load4(const tensor *x, size_t i) {
    if (x->type == BF16) return dec4(vld1_u16((const uint16_t *)x->data + i));
    float32x4_t v = vld1q_f32((const float *)x->data + i);
    return x->type == F32 ? v : dec4(enc4(v));
}

static inline void store4(tensor *y, size_t i, float32x4_t v) {
    if (y->type == BF16)
        vst1_u16((uint16_t *)y->data + i, enc4(v));
    else
        vst1q_f32((float *)y->data + i, v);
}

// Weights are INT8 codes or float32. Activations use velta_readf.
static inline float value(const tensor *t, size_t i) {
    return t->type == Q8 ? (float)((const int8_t *)t->data)[i] : velta_readf(t, i);
}

static inline void decode(const tensor *x, size_t off, size_t n, float *dst) {
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vst1q_f32(dst + i, load4(x, off + i));
    for (; i < n; i++) dst[i] = velta_readf(x, off + i);
}

static inline void transpose4(float32x4_t r[4]) {
    float32x4_t t0 = vzip1q_f32(r[0], r[2]), t1 = vzip2q_f32(r[0], r[2]);
    float32x4_t t2 = vzip1q_f32(r[1], r[3]), t3 = vzip2q_f32(r[1], r[3]);
    r[0] = vzip1q_f32(t0, t2);
    r[1] = vzip2q_f32(t0, t2);
    r[2] = vzip1q_f32(t1, t3);
    r[3] = vzip2q_f32(t1, t3);
}

// The first largest value wins and a NaN always wins (rules 3 and 9).
static inline float32x4_t max_nan(float32x4_t best, float32x4_t v) {
    uint32x4_t take = vorrq_u32(vcgtq_f32(v, best), vmvnq_u32(vceqq_f32(v, v)));
    return vbslq_f32(take, v, best);
}

// ---------------------------------------------------------------------------
// Sizes and workspaces
// ---------------------------------------------------------------------------

static inline size_t min_size(size_t a, size_t b) { return a < b ? a : b; }

static inline int thread_id(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// Packing for the 4x16 microkernel: A as [k][4] rows, B as [k][16] columns
// ---------------------------------------------------------------------------

// Pack rows [row0, row0 + rows) and depths [k0, k0 + kc) of a row-major matrix with row
// length K as dst[k * width + j]. Rows past `rows` are zero up to width.
static inline void pack_rows(const tensor *t, size_t row0, size_t rows, size_t width, size_t k0,
                             size_t K, size_t kc, float *dst) {
    size_t j = 0;
    for (; j + 4 <= rows; j += 4) {
        size_t base = (row0 + j) * K + k0, k = 0;
        float *d = dst + j;
        if (t->type == Q8) {
            const int8_t *p = (const int8_t *)t->data + base;
            for (; k + 8 <= kc; k += 8) {
                float32x4_t lo[4], hi[4];
                for (int r = 0; r < 4; r++) {
                    int16x8_t h = vmovl_s8(vld1_s8(p + r * K + k));
                    lo[r] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(h)));
                    hi[r] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(h)));
                }
                transpose4(lo);
                transpose4(hi);
                for (int q = 0; q < 4; q++) {
                    vst1q_f32(d + (k + q) * width, lo[q]);
                    vst1q_f32(d + (k + 4 + q) * width, hi[q]);
                }
            }
        } else {
            for (; k + 4 <= kc; k += 4) {
                float32x4_t v[4];
                for (int r = 0; r < 4; r++) v[r] = load4(t, base + r * K + k);
                transpose4(v);
                for (int q = 0; q < 4; q++) vst1q_f32(d + (k + q) * width, v[q]);
            }
        }
        for (; k < kc; k++)
            for (size_t r = 0; r < 4; r++) d[k * width + r] = value(t, base + r * K + k);
    }
    for (; j < rows; j++)
        for (size_t k = 0; k < kc; k++) dst[k * width + j] = value(t, (row0 + j) * K + k0 + k);
    if (rows < width)
        for (size_t k = 0; k < kc; k++)
            memset(dst + k * width + rows, 0, (width - rows) * sizeof(float));
}

// Pack columns [col0, col0 + cols) of rows [row0, row0 + kc) of a matrix with row length
// ld as dst[k * 16 + j], zero past cols. Attention reads V this way.
static inline void pack_cols(const tensor *t, size_t row0, size_t col0, size_t cols, size_t ld,
                             size_t kc, float *dst) {
    for (size_t k = 0; k < kc; k++, dst += 16) {
        size_t base = (row0 + k) * ld + col0, j = 0;
        for (; j + 4 <= cols; j += 4) vst1q_f32(dst + j, load4(t, base + j));
        for (; j < cols; j++) dst[j] = velta_readf(t, base + j);
        for (; j < 16; j++) dst[j] = 0;
    }
}

typedef struct {
    size_t H, W, kh, kw, sh, sw, pt, pl, ow;
    bool pointwise; // 1x1, stride 1, no padding: pixels are contiguous input elements
} window;

// Pack up to 4 output pixels [m0, m0 + mr) of channels from ic0 as im2col rows [k][4], with
// k in (input channel, kernel row, kernel column) order. Padding reads +0 (rule 4).
static inline void pack_im2col(const tensor *x, const window *g, size_t ic0, size_t m0, size_t mr,
                               size_t k0, size_t kc, float *dst) {
    size_t top[4], left[4], plane = g->H * g->W;
    for (size_t r = 0; r < 4; r++) {
        size_t pix = m0 + (r < mr ? r : 0);
        top[r] = pix / g->ow * g->sh - g->pt;
        left[r] = pix % g->ow * g->sw - g->pl;
    }
    bool line = mr == 4 && top[0] == top[3] && (g->sw == 1 || g->sw == 2);
    size_t span = g->sw == 1 ? 4 : 8, khw = g->kh * g->kw;
    size_t ic = k0 / khw, kr = k0 % khw / g->kw, kq = k0 % g->kw;
    for (size_t t = 0; t < kc; t++, dst += 4) {
        size_t base = (ic0 + ic) * g->H, row = top[0] + kr, col = left[0] + kq;
        if (g->pointwise && mr == 4) {
            vst1q_f32(dst, load4(x, (ic0 + k0 + t) * plane + m0));
            continue;
        }
        if (line && row < g->H && col < g->W && g->W - col >= span) {
            size_t off = (base + row) * g->W + col;
            if (g->sw == 1)
                vst1q_f32(dst, load4(x, off));
            else if (x->type == F32)
                vst1q_f32(dst, vld2q_f32((const float *)x->data + off).val[0]);
            else if (x->type == BF16)
                vst1q_f32(dst, dec4(vld2_u16((const uint16_t *)x->data + off).val[0]));
            else
                for (size_t r = 0; r < 4; r++) dst[r] = velta_readf(x, off + 2 * r);
        } else {
            for (size_t r = 0; r < 4; r++) {
                row = top[r] + kr;
                col = left[r] + kq;
                bool ok = r < mr && row < g->H && col < g->W;
                dst[r] = ok ? velta_readf(x, (base + row) * g->W + col) : 0.0f;
            }
        }
        if (++kq == g->kw) {
            kq = 0;
            if (++kr == g->kh) {
                kr = 0;
                ic++;
            }
        }
    }
}

// Copy one channel plane into a zero- or -inf-filled buffer with `pt` rows and `pl` columns
// of padding before it. Every window read by depthwise and pool stays inside the buffer.
static inline void pad_plane(const tensor *x, size_t off, size_t H, size_t W, size_t pt, size_t pl,
                             size_t hp, size_t wp, float fill, float *dst) {
    float32x4_t f = vdupq_n_f32(fill);
    for (size_t i = 0; i < hp; i++) {
        float *d = dst + i * wp;
        size_t j = 0;
        for (; j + 4 <= wp; j += 4) vst1q_f32(d + j, f);
        for (; j < wp; j++) d[j] = fill;
        if (i >= pt && i - pt < H) decode(x, off + (i - pt) * W, W, d + pl);
    }
}

#endif
