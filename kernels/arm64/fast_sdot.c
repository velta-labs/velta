// Fast-mode ARM64 DotProd (vdotq_s32: s8 x s8 -> s32) kernels for Q8 and Q4 weights.
//
// Compiled as an isolated translation unit with -march=armv8.2-a+dotprod so baseline
// ARMv8.0 CPUs (e.g. Raspberry Pi 4 Cortex-A72) never execute sdot unless runtime
// capability detection confirms FEAT_DotProd (HWCAP_ASIMDDP on Linux, sysctl on macOS)
// and VELTA_SDOT != 0.
//
// Algorithm: per-group G=64 asymmetric affine signed int8 dynamic activation quantization
// with exact zero preservation (x ~= sc * (q_s8 - zp), q_s8 in [-128..127], zp in [-128..127]).
// G=64 aligns 1:1 with Q4_GROUP=64, so both Q8 and Q4 share the same activation encoding
// and 4-instruction-per-group vdotq_s32 inner loop. Zero persistent RAM overhead.

#define VELTA_ARM64_FAST
#include "common.h"
#include <stddef.h>

#define SDOT_G 64u
#define SDOT_KC 512u
#define SDOT_KC_GROUPS (SDOT_KC / SDOT_G)
#define SDOT_MC 64u
#define SDOT_NP 4u // 4 panels of 16 cols = 64 output cols per tile

_Static_assert(SDOT_G == Q4_GROUP, "SDOT_G must match Q4_GROUP");
_Static_assert(SDOT_KC % SDOT_G == 0, "SDOT_KC must be a multiple of SDOT_G");

static inline int sdot_force(void) {
    const char *env = getenv("VELTA_SDOT");
    return env && ((env[0] == '2' && env[1] == '\0') || !strcmp(env, "force"));
}

static inline float q4_nibble_sdot(const uint8_t *p, size_t k) {
    unsigned nib = ((unsigned)p[k >> 1] >> ((k & 1u) * 4u)) & 15u;
    return (float)((int)(nib ^ 8u) - 8);
}

// ---------------------------------------------------------------------------
// Exact ordered scalar fallbacks (used only when inputs contain NaN/Inf/|x|>=1e30
// or tiny spans, or when fast accumulation overflows to non-finite).
// ---------------------------------------------------------------------------

static float sdot_dot_q8_ordered(const tensor *x, size_t x_off, const int8_t *w, size_t K,
                                 float scale, float bias, bool has_scale, bool has_bias) {
    float acc = 0.0f;
    for (size_t k = 0; k < K; k++) acc += velta_readf(x, x_off + k) * (float)w[k];
    if (has_scale) acc *= scale;
    if (has_bias) acc += bias;
    return acc;
}

static float sdot_dot_q4_ordered(const tensor *x, size_t x_off, const uint8_t *w,
                                 const uint16_t *sc, size_t K, float bias, bool has_bias) {
    size_t ng = q4_groups(K);
    float total = 0.0f;
    for (size_t g = 0; g < ng; g++) {
        size_t k0 = g * Q4_GROUP, glen = min_size(Q4_GROUP, K - k0);
        const uint8_t *wg = w + g * (Q4_GROUP / 2);
        float partial = 0.0f;
        for (size_t t = 0; t < glen; t++)
            partial += velta_readf(x, x_off + k0 + t) * q4_nibble_sdot(wg, t);
        total += partial * velta_decode(sc[g]);
    }
    if (has_bias) total += bias;
    return total;
}

static float sdot_conv_pixel_ordered(const kernel_call *c, const window *win, size_t gi, size_t pix,
                                     size_t n, size_t K) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    size_t ic0 = gi * w->dim[1];
    size_t top = pix / win->ow * win->sh - win->pt;
    size_t left = pix % win->ow * win->sw - win->pl;
    size_t plane = win->H * win->W, khw = win->kh * win->kw;
    float total = 0.0f;
    if (w->type == Q8) {
        const int8_t *wr = (const int8_t *)w->data + n * K;
        for (size_t k = 0; k < K; k++) {
            size_t ic = k / khw, rem = k % khw, kr = rem / win->kw, kq = rem % win->kw;
            size_t r = top + kr, col = left + kq;
            float xv = (r < win->H && col < win->W)
                           ? velta_readf(x, (ic0 + ic) * plane + r * win->W + col)
                           : 0.0f;
            total += xv * (float)wr[k];
        }
        if (w->scale) total *= w->scale[n];
    } else {
        size_t stride = q4_stride(K), ng = q4_groups(K);
        const uint8_t *wr = (const uint8_t *)w->data + n * stride;
        const uint16_t *sr = w->q4_scale + n * ng;
        for (size_t g = 0; g < ng; g++) {
            size_t k0 = g * Q4_GROUP, glen = min_size(Q4_GROUP, K - k0);
            const uint8_t *wg = wr + g * (Q4_GROUP / 2);
            float partial = 0.0f;
            for (size_t t = 0; t < glen; t++) {
                size_t k = k0 + t;
                size_t ic = k / khw, rem = k % khw, kr = rem / win->kw, kq = rem % win->kw;
                size_t r = top + kr, col = left + kq;
                float xv = (r < win->H && col < win->W)
                               ? velta_readf(x, (ic0 + ic) * plane + r * win->W + col)
                               : 0.0f;
                partial += xv * q4_nibble_sdot(wg, t);
            }
            total += partial * velta_decode(sr[g]);
        }
    }
    if (s->bias.data) total += ((const float *)s->bias.data)[n];
    return total;
}

// ---------------------------------------------------------------------------
// Per-group G=64 asymmetric signed int8 activation quantization
// x ~= sc * (q_s8 - zp), q_s8 in [-128..127], zp in [-128..127], exact zero.
// Returns 1 on success, 0 if any lane is NaN/Inf/|x|>=1e30 or span<1e-25.
// ---------------------------------------------------------------------------

static inline int sdot_affine_params(float xmin, float xmax, float *out_sc, float *out_inv_sc,
                                     int32_t *out_zp) {
    float lo = xmin < 0.0f ? xmin : 0.0f;
    float hi = xmax > 0.0f ? xmax : 0.0f;
    float span = hi - lo;
    if (__builtin_expect(span < 1e-25f, 0)) return 0;
    int32_t zp;
    float sc, inv_sc;
    if (lo == 0.0f) {
        zp = -128;
        sc = hi * (1.0f / 255.0f);
        inv_sc = 255.0f / hi;
    } else if (hi == 0.0f) {
        zp = 127;
        sc = (-lo) * (1.0f / 255.0f);
        inv_sc = 255.0f / (-lo);
    } else {
        int32_t zpi = -128 + (int32_t)lrintf((-lo) * (255.0f / span));
        if (zpi < -127) zpi = -127;
        if (zpi > 126) zpi = 126;
        zp = zpi;
        float sc_lo = (-lo) / (float)(zp + 128);
        float sc_hi = hi / (float)(127 - zp);
        sc = sc_lo > sc_hi ? sc_lo : sc_hi;
        inv_sc = 1.0f / sc;
    }
    *out_sc = sc;
    *out_inv_sc = inv_sc;
    *out_zp = zp;
    return 1;
}

static inline int sdot_quant_group64(const float *restrict x, int8_t *restrict q_dst,
                                     float *out_sc, int32_t *out_zp) {
    float32x4_t lim = vdupq_n_f32(1e30f);
    float32x4_t v[16];
    uint32x4_t ok = vdupq_n_u32(0xffffffffu);
    float32x4_t mn = vld1q_f32(x), mx = mn;
    for (int i = 0; i < 16; i++) {
        v[i] = vld1q_f32(x + 4 * i);
        ok = vandq_u32(ok, vcltq_f32(vabsq_f32(v[i]), lim));
        mn = vminq_f32(mn, v[i]);
        mx = vmaxq_f32(mx, v[i]);
    }
    if (__builtin_expect(vminvq_u32(ok) == 0, 0)) return 0;
    float xmin = vminvq_f32(mn), xmax = vmaxvq_f32(mx);
    if (__builtin_expect(xmin == xmax, 0)) {
        *out_zp = 0;
        if (xmin == 0.0f) {
            *out_sc = 0.0f;
            int8x16_t z = vdupq_n_s8(0);
            for (int i = 0; i < 4; i++) vst1q_s8(q_dst + 16 * i, z);
        } else {
            *out_sc = xmin;
            int8x16_t o = vdupq_n_s8(1);
            for (int i = 0; i < 4; i++) vst1q_s8(q_dst + 16 * i, o);
        }
        return 1;
    }
    int32_t zp;
    float sc, inv_sc;
    if (!sdot_affine_params(xmin, xmax, &sc, &inv_sc, &zp)) return 0;
    *out_sc = sc;
    *out_zp = zp;
    float32x4_t vinv = vdupq_n_f32(inv_sc);
    int32x4_t vzp = vdupq_n_s32(zp);
    for (int b = 0; b < 4; b++) {
        int32x4_t q0 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(v[4 * b + 0], vinv)), vzp);
        int32x4_t q1 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(v[4 * b + 1], vinv)), vzp);
        int32x4_t q2 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(v[4 * b + 2], vinv)), vzp);
        int32x4_t q3 = vaddq_s32(vcvtnq_s32_f32(vmulq_f32(v[4 * b + 3], vinv)), vzp);
        int16x8_t p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
        int16x8_t p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
        vst1q_s8(q_dst + 16 * b, vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
    }
    return 1;
}

// Quantize a partial group (1 <= len < 64) and zero-pad q_dst[len..63].
static int sdot_quant_group_tail(const float *restrict x, size_t len, int8_t *restrict q_dst,
                                 float *out_sc, int32_t *out_zp) {
    float xmin = x[0], xmax = x[0];
    for (size_t i = 0; i < len; i++) {
        float v = x[i];
        if (__builtin_expect(!(fabsf(v) < 1e30f), 0)) return 0;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    memset(q_dst, 0, SDOT_G);
    if (xmin == xmax) {
        *out_zp = 0;
        if (xmin == 0.0f) {
            *out_sc = 0.0f;
        } else {
            *out_sc = xmin;
            memset(q_dst, 1, len);
        }
        return 1;
    }
    int32_t zp;
    float sc, inv_sc;
    if (!sdot_affine_params(xmin, xmax, &sc, &inv_sc, &zp)) return 0;
    *out_sc = sc;
    *out_zp = zp;
    for (size_t i = 0; i < len; i++) {
        long q = lrintf(x[i] * inv_sc) + (long)zp;
        if (q < -128) q = -128;
        if (q > 127) q = 127;
        q_dst[i] = (int8_t)q;
    }
    return 1;
}

static int sdot_quant_row_f32(const float *restrict x, size_t kc, int8_t *restrict q_dst,
                              float *restrict sc_dst, int32_t *restrict zp_dst) {
    size_t g = 0, ng = kc / SDOT_G, rem = kc % SDOT_G;
    for (; g < ng; g++) {
        if (!sdot_quant_group64(x + g * SDOT_G, q_dst + g * SDOT_G, sc_dst + g, zp_dst + g))
            return 0;
    }
    if (rem) {
        if (!sdot_quant_group_tail(x + ng * SDOT_G, rem, q_dst + ng * SDOT_G, sc_dst + ng,
                                   zp_dst + ng))
            return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Weight unpacking helpers: unpack 1 group (<= 64 elements) of Q4 or Q8 into
// 4 x int8x16_t + int32 weight sum.
// ---------------------------------------------------------------------------

static inline int32_t sdot_unpack_q4_group64(const uint8_t *restrict p, int8x16_t out[4]) {
    int8x16_t r0 = vld1q_s8((const int8_t *)p);
    int8x16_t r1 = vld1q_s8((const int8_t *)p + 16);
    int8x16_t lo0 = vshrq_n_s8(vshlq_n_s8(r0, 4), 4);
    int8x16_t hi0 = vshrq_n_s8(r0, 4);
    int8x16_t lo1 = vshrq_n_s8(vshlq_n_s8(r1, 4), 4);
    int8x16_t hi1 = vshrq_n_s8(r1, 4);
    out[0] = vzip1q_s8(lo0, hi0);
    out[1] = vzip2q_s8(lo0, hi0);
    out[2] = vzip1q_s8(lo1, hi1);
    out[3] = vzip2q_s8(lo1, hi1);
    int8x16_t ones = vdupq_n_s8(1);
    int32x4_t s = vdotq_s32(vdupq_n_s32(0), out[0], ones);
    s = vdotq_s32(s, out[1], ones);
    s = vdotq_s32(s, out[2], ones);
    s = vdotq_s32(s, out[3], ones);
    return vaddvq_s32(s);
}

static inline int32_t sdot_unpack_q4_group_tail(const uint8_t *restrict p, size_t len,
                                                int8_t dst[64]) {
    memset(dst, 0, SDOT_G);
    int32_t sum = 0;
    for (size_t k = 0; k < len; k++) {
        unsigned nib = ((unsigned)p[k >> 1] >> ((k & 1u) * 4u)) & 15u;
        int8_t v = (int8_t)((int)(nib ^ 8u) - 8);
        dst[k] = v;
        sum += (int32_t)v;
    }
    return sum;
}

// ---------------------------------------------------------------------------
// Path A: M == 1 GEMV (direct streaming weights, zero B-packing overhead)
// ---------------------------------------------------------------------------

typedef struct {
    const kernel_call *c;
    const int8_t *a_q;
    const float *a_sc;
    const int32_t *a_zp;
    size_t N, K, ng, stride, n_full_g, rem;
} sdot_gemv_job;

static void sdot_gemv_q8_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const sdot_gemv_job *j = (const sdot_gemv_job *)arg;
    const kernel_call *c = j->c;
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    const int8_t *wd = (const int8_t *)w->data, *a_q = j->a_q;
    const float *scale = w->scale, *bias = s->bias.data, *a_sc = j->a_sc;
    const int32_t *a_zp = j->a_zp;
    size_t N = j->N, K = j->K, n_full_g = j->n_full_g, rem = j->rem;
    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 4, nc = min_size(4, N - n0);
        int8x16_t ones = vdupq_n_s8(1);
        if (nc == 4) {
            const int8_t *w0 = wd + (n0 + 0) * K;
            const int8_t *w1 = wd + (n0 + 1) * K;
            const int8_t *w2 = wd + (n0 + 2) * K;
            const int8_t *w3 = wd + (n0 + 3) * K;
            float32x4_t acc = vdupq_n_f32(0.0f);
            for (size_t g = 0; g < n_full_g; g++) {
                const int8_t *aq = a_q + g * SDOT_G;
                int8x16_t a0 = vld1q_s8(aq + 0), a1 = vld1q_s8(aq + 16);
                int8x16_t a2 = vld1q_s8(aq + 32), a3 = vld1q_s8(aq + 48);
                size_t off = g * SDOT_G;
                int32x4_t d0 = vdupq_n_s32(0), d1 = d0, d2 = d0, d3 = d0;
                int32x4_t s0 = d0, s1 = d0, s2 = d0, s3 = d0;
#define ACC_ROW(wptr, d, ws_v)                                                                     \
    do {                                                                                           \
        int8x16_t b0 = vld1q_s8((wptr) + off + 0), b1 = vld1q_s8((wptr) + off + 16);               \
        int8x16_t b2 = vld1q_s8((wptr) + off + 32), b3 = vld1q_s8((wptr) + off + 48);              \
        d = vdotq_s32(d, a0, b0);                                                                  \
        ws_v = vdotq_s32(ws_v, ones, b0);                                                          \
        d = vdotq_s32(d, a1, b1);                                                                  \
        ws_v = vdotq_s32(ws_v, ones, b1);                                                          \
        d = vdotq_s32(d, a2, b2);                                                                  \
        ws_v = vdotq_s32(ws_v, ones, b2);                                                          \
        d = vdotq_s32(d, a3, b3);                                                                  \
        ws_v = vdotq_s32(ws_v, ones, b3);                                                          \
    } while (0)
                ACC_ROW(w0, d0, s0);
                ACC_ROW(w1, d1, s1);
                ACC_ROW(w2, d2, s2);
                ACC_ROW(w3, d3, s3);
#undef ACC_ROW
                int32x4_t dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                int32x4_t wsums = vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3));
                int32x4_t corr = vsubq_s32(dots, vmulq_s32(vdupq_n_s32(a_zp[g]), wsums));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(corr), vdupq_n_f32(a_sc[g]));
            }
            if (rem) {
                const int8_t *aq = a_q + n_full_g * SDOT_G;
                size_t off = n_full_g * SDOT_G;
                int32_t dots[4], wsums[4];
                const int8_t *wptrs[4] = {w0 + off, w1 + off, w2 + off, w3 + off};
                for (int r = 0; r < 4; r++) {
                    int32_t d = 0, ws_v = 0;
                    for (size_t t = 0; t < rem; t++) {
                        int32_t wv = (int32_t)wptrs[r][t];
                        d += (int32_t)aq[t] * wv;
                        ws_v += wv;
                    }
                    dots[r] = d;
                    wsums[r] = ws_v;
                }
                int32x4_t vd = vld1q_s32(dots), vs = vld1q_s32(wsums);
                int32x4_t corr = vsubq_s32(vd, vmulq_s32(vdupq_n_s32(a_zp[n_full_g]), vs));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(corr), vdupq_n_f32(a_sc[n_full_g]));
            }
            if (scale) acc = vmulq_f32(acc, vld1q_f32(scale + n0));
            if (bias) acc = vaddq_f32(acc, vld1q_f32(bias + n0));
            _Alignas(16) float out[4];
            vst1q_f32(out, acc);
            for (size_t r = 0; r < 4; r++) {
                float v = out[r];
                if (__builtin_expect(!isfinite(v), 0))
                    v = sdot_dot_q8_ordered(x, 0, wd + (n0 + r) * K, K, scale ? scale[n0 + r] : 1,
                                            bias ? bias[n0 + r] : 0, scale != NULL, bias != NULL);
                velta_writef(c->out, n0 + r, v);
            }
        } else {
            for (size_t r = 0; r < nc; r++) {
                const int8_t *wr = wd + (n0 + r) * K;
                float acc = 0.0f;
                for (size_t g = 0; g < n_full_g; g++) {
                    const int8_t *aq = a_q + g * SDOT_G;
                    const int8_t *wg = wr + g * SDOT_G;
                    int32x4_t d = vdupq_n_s32(0), ws_v = d;
                    for (int t = 0; t < 4; t++) {
                        int8x16_t av = vld1q_s8(aq + 16 * t), bv = vld1q_s8(wg + 16 * t);
                        d = vdotq_s32(d, av, bv);
                        ws_v = vdotq_s32(ws_v, ones, bv);
                    }
                    int32_t corr = vaddvq_s32(d) - a_zp[g] * vaddvq_s32(ws_v);
                    acc = fmaf((float)corr, a_sc[g], acc);
                }
                if (rem) {
                    const int8_t *aq = a_q + n_full_g * SDOT_G;
                    const int8_t *wg = wr + n_full_g * SDOT_G;
                    int32_t d = 0, ws_v = 0;
                    for (size_t t = 0; t < rem; t++) {
                        int32_t wv = (int32_t)wg[t];
                        d += (int32_t)aq[t] * wv;
                        ws_v += wv;
                    }
                    acc = fmaf((float)(d - a_zp[n_full_g] * ws_v), a_sc[n_full_g], acc);
                }
                if (scale) acc *= scale[n0 + r];
                if (bias) acc += bias[n0 + r];
                if (__builtin_expect(!isfinite(acc), 0))
                    acc = sdot_dot_q8_ordered(x, 0, wr, K, scale ? scale[n0 + r] : 1,
                                              bias ? bias[n0 + r] : 0, scale != NULL, bias != NULL);
                velta_writef(c->out, n0 + r, acc);
            }
        }
    }
}

static const char *sdot_gemv_q8(const kernel_call *c, size_t N, size_t K) {
    const tensor *x = c->in[0];
    size_t ng = (K + SDOT_G - 1) / SDOT_G;
    size_t f_q = (ng * SDOT_G + 3) / 4;
    size_t total;
    if (!velta_add_size(K, f_q, &total) || !velta_add_size(total, 2 * ng, &total))
        return "Out of memory";
    float *ws = velta_reserve_floats(c->aux, total);
    if (!ws) return "Out of memory";
    float *xf = ws;
    float *a_sc = xf + K;
    int32_t *a_zp = (int32_t *)(a_sc + ng);
    int8_t *a_q = (int8_t *)(a_zp + ng);
    decode(x, 0, K, xf);
    if (!sdot_quant_row_f32(xf, K, a_q, a_sc, a_zp)) return velta_arm64_fast_linear(c);
    size_t blocks = (N + 3) / 4;
    int run = c->threads > 1 && N * K >= 65536 ? c->threads : 1;
    sdot_gemv_job job = {c, a_q, a_sc, a_zp, N, K, ng, 0, K / SDOT_G, K % SDOT_G};
    velta_parallel_for(run, blocks, sdot_gemv_q8_work, &job);
    return NULL;
}

static void sdot_gemv_q4_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const sdot_gemv_job *j = (const sdot_gemv_job *)arg;
    const kernel_call *c = j->c;
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    const uint8_t *wd = (const uint8_t *)w->data;
    const uint16_t *wsc = w->q4_scale;
    const float *bias = s->bias.data, *a_sc = j->a_sc;
    const int8_t *a_q = j->a_q;
    const int32_t *a_zp = j->a_zp;
    size_t N = j->N, K = j->K, ng = j->ng, stride = j->stride;
    size_t n_full_g = j->n_full_g, rem = j->rem;
    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 4, nc = min_size(4, N - n0);
        if (nc == 4) {
            const uint8_t *w0 = wd + (n0 + 0) * stride;
            const uint8_t *w1 = wd + (n0 + 1) * stride;
            const uint8_t *w2 = wd + (n0 + 2) * stride;
            const uint8_t *w3 = wd + (n0 + 3) * stride;
            const uint16_t *s0 = wsc + (n0 + 0) * ng;
            const uint16_t *s1 = wsc + (n0 + 1) * ng;
            const uint16_t *s2 = wsc + (n0 + 2) * ng;
            const uint16_t *s3 = wsc + (n0 + 3) * ng;
            float32x4_t acc = vdupq_n_f32(0.0f);
            bool bad_scale = false;
            for (size_t g = 0; g < n_full_g; g++) {
                uint16_t su[4] = {s0[g], s1[g], s2[g], s3[g]};
                float32x4_t gs = dec4(vld1_u16(su));
                if (__builtin_expect(
                        vminvq_u32(vcltq_f32(vabsq_f32(gs), vdupq_n_f32(1e30f))) == 0, 0)) {
                    bad_scale = true;
                    break;
                }
                const int8_t *aq = a_q + g * SDOT_G;
                int8x16_t a0 = vld1q_s8(aq + 0), a1 = vld1q_s8(aq + 16);
                int8x16_t a2 = vld1q_s8(aq + 32), a3 = vld1q_s8(aq + 48);
                size_t boff = g * (Q4_GROUP / 2);
                int8x16_t b[4];
                int32_t wsums[4];
                int32x4_t d0 = vdupq_n_s32(0), d1 = d0, d2 = d0, d3 = d0;
#define Q4_ROW(wptr, d, idx)                                                                       \
    do {                                                                                           \
        wsums[idx] = sdot_unpack_q4_group64((wptr) + boff, b);                                     \
        d = vdotq_s32(d, a0, b[0]);                                                                \
        d = vdotq_s32(d, a1, b[1]);                                                                \
        d = vdotq_s32(d, a2, b[2]);                                                                \
        d = vdotq_s32(d, a3, b[3]);                                                                \
    } while (0)
                Q4_ROW(w0, d0, 0);
                Q4_ROW(w1, d1, 1);
                Q4_ROW(w2, d2, 2);
                Q4_ROW(w3, d3, 3);
#undef Q4_ROW
                int32x4_t dots = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
                int32x4_t corr = vsubq_s32(dots, vmulq_s32(vdupq_n_s32(a_zp[g]), vld1q_s32(wsums)));
                acc = vfmaq_f32(acc, vcvtq_f32_s32(corr), vmulq_f32(gs, vdupq_n_f32(a_sc[g])));
            }
            if (!bad_scale && rem) {
                uint16_t su[4] = {s0[n_full_g], s1[n_full_g], s2[n_full_g], s3[n_full_g]};
                float32x4_t gs = dec4(vld1_u16(su));
                if (__builtin_expect(
                        vminvq_u32(vcltq_f32(vabsq_f32(gs), vdupq_n_f32(1e30f))) == 0, 0)) {
                    bad_scale = true;
                } else {
                    const int8_t *aq = a_q + n_full_g * SDOT_G;
                    size_t boff = n_full_g * (Q4_GROUP / 2);
                    const uint8_t *wptrs[4] = {w0 + boff, w1 + boff, w2 + boff, w3 + boff};
                    int32_t dots[4], wsums[4];
                    for (int r = 0; r < 4; r++) {
                        int8_t tmp[SDOT_G];
                        wsums[r] = sdot_unpack_q4_group_tail(wptrs[r], rem, tmp);
                        int32_t d = 0;
                        for (size_t t = 0; t < rem; t++) d += (int32_t)aq[t] * (int32_t)tmp[t];
                        dots[r] = d;
                    }
                    int32x4_t corr = vsubq_s32(
                        vld1q_s32(dots), vmulq_s32(vdupq_n_s32(a_zp[n_full_g]), vld1q_s32(wsums)));
                    acc = vfmaq_f32(acc, vcvtq_f32_s32(corr),
                                    vmulq_f32(gs, vdupq_n_f32(a_sc[n_full_g])));
                }
            }
            if (!bad_scale && bias) acc = vaddq_f32(acc, vld1q_f32(bias + n0));
            _Alignas(16) float out[4];
            vst1q_f32(out, acc);
            for (size_t r = 0; r < 4; r++) {
                float v = out[r];
                if (__builtin_expect(bad_scale || !isfinite(v), 0))
                    v = sdot_dot_q4_ordered(x, 0, wd + (n0 + r) * stride, wsc + (n0 + r) * ng, K,
                                            bias ? bias[n0 + r] : 0, bias != NULL);
                velta_writef(c->out, n0 + r, v);
            }
        } else {
            for (size_t r = 0; r < nc; r++) {
                const uint8_t *wr = wd + (n0 + r) * stride;
                const uint16_t *sr = wsc + (n0 + r) * ng;
                float acc = 0.0f;
                bool bad_scale = false;
                for (size_t g = 0; g < n_full_g; g++) {
                    float gs = velta_decode(sr[g]);
                    if (__builtin_expect(!(fabsf(gs) < 1e30f), 0)) {
                        bad_scale = true;
                        break;
                    }
                    const int8_t *aq = a_q + g * SDOT_G;
                    int8x16_t b[4];
                    int32_t ws_v = sdot_unpack_q4_group64(wr + g * (Q4_GROUP / 2), b);
                    int32x4_t d = vdupq_n_s32(0);
                    for (int t = 0; t < 4; t++) d = vdotq_s32(d, vld1q_s8(aq + 16 * t), b[t]);
                    int32_t corr = vaddvq_s32(d) - a_zp[g] * ws_v;
                    acc = fmaf((float)corr, gs * a_sc[g], acc);
                }
                if (!bad_scale && rem) {
                    float gs = velta_decode(sr[n_full_g]);
                    if (__builtin_expect(!(fabsf(gs) < 1e30f), 0)) {
                        bad_scale = true;
                    } else {
                        const int8_t *aq = a_q + n_full_g * SDOT_G;
                        int8_t tmp[SDOT_G];
                        int32_t ws_v =
                            sdot_unpack_q4_group_tail(wr + n_full_g * (Q4_GROUP / 2), rem, tmp);
                        int32_t d = 0;
                        for (size_t t = 0; t < rem; t++) d += (int32_t)aq[t] * (int32_t)tmp[t];
                        acc = fmaf((float)(d - a_zp[n_full_g] * ws_v), gs * a_sc[n_full_g], acc);
                    }
                }
                if (!bad_scale && bias) acc += bias[n0 + r];
                if (__builtin_expect(bad_scale || !isfinite(acc), 0))
                    acc = sdot_dot_q4_ordered(x, 0, wr, sr, K, bias ? bias[n0 + r] : 0,
                                              bias != NULL);
                velta_writef(c->out, n0 + r, acc);
            }
        }
    }
}

static const char *sdot_gemv_q4(const kernel_call *c, size_t N, size_t K) {
    const tensor *x = c->in[0];
    size_t ng = q4_groups(K), stride = q4_stride(K);
    size_t f_q = (ng * SDOT_G + 3) / 4;
    size_t total;
    if (!velta_add_size(K, f_q, &total) || !velta_add_size(total, 2 * ng, &total))
        return "Out of memory";
    float *ws = velta_reserve_floats(c->aux, total);
    if (!ws) return "Out of memory";
    float *xf = ws;
    float *a_sc = xf + K;
    int32_t *a_zp = (int32_t *)(a_sc + ng);
    int8_t *a_q = (int8_t *)(a_zp + ng);
    decode(x, 0, K, xf);
    if (!sdot_quant_row_f32(xf, K, a_q, a_sc, a_zp)) return velta_arm64_fast_linear(c);
    size_t blocks = (N + 3) / 4;
    int run = c->threads > 1 && N * K >= 65536 ? c->threads : 1;
    sdot_gemv_job job = {c, a_q, a_sc, a_zp, N, K, ng, stride, K / SDOT_G, K % SDOT_G};
    velta_parallel_for(run, blocks, sdot_gemv_q4_work, &job);
    return NULL;
}

// ---------------------------------------------------------------------------
// Path B: M > 1 Tiled GEMM (4x16 vdotq_laneq_s32 microkernel, zero vpaddq)
//
// Packed B panel for 16 output cols x ng_kc groups of 64:
//   Each group g (1024 bytes) has 16 k4-steps (k = 4*step .. 4*step+3).
//   At each step, 4 x int8x16_t hold columns [0..3], [4..7], [8..11], [12..15],
//   where lane j (4 consecutive bytes) holds the 4 k-values of column 4*q + j.
//   vdotq_laneq_s32(acc[r][q], b[q], a[r], lane) computes 4 output columns per
//   instruction with zero horizontal reductions.
//
//   b_q[g * 1024 + step * 64 + q * 16]   (ng_kc * 1024 bytes)
//   b_ws[g * 16 + col]                   (int32 weight sum per group & col)
//   b_sc[g * 16 + col]                   (float: Q4 group scale when is_q4)
// ---------------------------------------------------------------------------

static inline void sdot_transpose_4x4_u32(uint32x4_t r[4]) {
    uint32x4_t t0 = vzip1q_u32(r[0], r[2]), t1 = vzip2q_u32(r[0], r[2]);
    uint32x4_t t2 = vzip1q_u32(r[1], r[3]), t3 = vzip2q_u32(r[1], r[3]);
    r[0] = vzip1q_u32(t0, t2);
    r[1] = vzip2q_u32(t0, t2);
    r[2] = vzip1q_u32(t1, t3);
    r[3] = vzip2q_u32(t1, t3);
}

// Pack 4 rows x 64 sequential int8 weights into the 4-col slice (offset q*16, stride 64)
// of one 1024-byte group, and store their 4 weight sums in ws_out[0..3].
static inline void sdot_interleave_4x64(const int8_t *r0, const int8_t *r1, const int8_t *r2,
                                        const int8_t *r3, int8_t *restrict dst_q,
                                        int32_t *restrict ws_out) {
    int8x16_t ones = vdupq_n_s8(1);
    int32x4_t s0 = vdupq_n_s32(0), s1 = s0, s2 = s0, s3 = s0;
    for (size_t blk = 0; blk < 4; blk++) {
        int8x16_t v0 = vld1q_s8(r0 + blk * 16);
        int8x16_t v1 = vld1q_s8(r1 + blk * 16);
        int8x16_t v2 = vld1q_s8(r2 + blk * 16);
        int8x16_t v3 = vld1q_s8(r3 + blk * 16);
        s0 = vdotq_s32(s0, ones, v0);
        s1 = vdotq_s32(s1, ones, v1);
        s2 = vdotq_s32(s2, ones, v2);
        s3 = vdotq_s32(s3, ones, v3);
        uint32x4_t tr[4] = {vreinterpretq_u32_s8(v0), vreinterpretq_u32_s8(v1),
                            vreinterpretq_u32_s8(v2), vreinterpretq_u32_s8(v3)};
        sdot_transpose_4x4_u32(tr);
        for (size_t l = 0; l < 4; l++)
            vst1q_s8(dst_q + (blk * 4 + l) * 64, vreinterpretq_s8_u32(tr[l]));
    }
    vst1q_s32(ws_out, vpaddq_s32(vpaddq_s32(s0, s1), vpaddq_s32(s2, s3)));
}

static bool sdot_pack_b16_q8(const int8_t *wd, size_t K, size_t n0, size_t nc, size_t k0, size_t kc,
                             int8_t *restrict b_q, int32_t *restrict b_ws) {
    size_t ng = (kc + SDOT_G - 1) / SDOT_G;
    _Alignas(16) int8_t zrow[SDOT_G] = {0};
    for (size_t g = 0; g < ng; g++) {
        size_t glen = min_size(SDOT_G, kc - g * SDOT_G);
        size_t off = k0 + g * SDOT_G;
        int8_t *gdst = b_q + g * 1024;
        int32_t *gws = b_ws + g * 16;
        for (size_t q = 0; q < 4; q++) {
            size_t j0 = q * 4;
            if (j0 >= nc) {
                for (size_t st = 0; st < 16; st++)
                    vst1q_s8(gdst + st * 64 + q * 16, vdupq_n_s8(0));
                vst1q_s32(gws + j0, vdupq_n_s32(0));
                continue;
            }
            size_t cnt = min_size(4, nc - j0);
            if (glen == SDOT_G && cnt == 4) {
                sdot_interleave_4x64(wd + (n0 + j0 + 0) * K + off, wd + (n0 + j0 + 1) * K + off,
                                     wd + (n0 + j0 + 2) * K + off, wd + (n0 + j0 + 3) * K + off,
                                     gdst + q * 16, gws + j0);
            } else {
                _Alignas(16) int8_t tmp[4][SDOT_G];
                for (size_t r = 0; r < cnt; r++) {
                    if (glen == SDOT_G) {
                        memcpy(tmp[r], wd + (n0 + j0 + r) * K + off, SDOT_G);
                    } else {
                        memcpy(tmp[r], wd + (n0 + j0 + r) * K + off, glen);
                        memset(tmp[r] + glen, 0, SDOT_G - glen);
                    }
                }
                for (size_t r = cnt; r < 4; r++) memcpy(tmp[r], zrow, SDOT_G);
                sdot_interleave_4x64(tmp[0], tmp[1], tmp[2], tmp[3], gdst + q * 16, gws + j0);
            }
        }
    }
    return true;
}

static bool sdot_pack_b16_q4(const tensor *w, size_t K, size_t n0, size_t nc, size_t k0, size_t kc,
                             int8_t *restrict b_q, int32_t *restrict b_ws, float *restrict b_sc) {
    size_t stride = q4_stride(K), n_groups = q4_groups(K), g0 = k0 / Q4_GROUP;
    size_t ng = (kc + SDOT_G - 1) / SDOT_G;
    const uint8_t *wd = (const uint8_t *)w->data;
    const uint16_t *wsc = w->q4_scale;
    bool ok = true;
    for (size_t sg = 0; sg < ng; sg++) {
        size_t g = g0 + sg, glen = min_size(SDOT_G, kc - sg * SDOT_G);
        size_t boff = g * (Q4_GROUP / 2);
        int8_t *gdst = b_q + sg * 1024;
        int32_t *gws = b_ws + sg * 16;
        float *gsc = b_sc + sg * 16;
        for (size_t q = 0; q < 4; q++) {
            size_t j0 = q * 4;
            if (j0 >= nc) {
                for (size_t st = 0; st < 16; st++)
                    vst1q_s8(gdst + st * 64 + q * 16, vdupq_n_s8(0));
                vst1q_s32(gws + j0, vdupq_n_s32(0));
                vst1q_f32(gsc + j0, vdupq_n_f32(0.0f));
                continue;
            }
            size_t cnt = min_size(4, nc - j0);
            _Alignas(16) int8_t tmp[4][SDOT_G];
            for (size_t r = 0; r < cnt; r++) {
                float sc = velta_decode(wsc[(n0 + j0 + r) * n_groups + g]);
                if (__builtin_expect(!(fabsf(sc) < 1e30f), 0)) ok = false;
                gsc[j0 + r] = sc;
                const uint8_t *src = wd + (n0 + j0 + r) * stride + boff;
                if (glen == SDOT_G) {
                    int8x16_t v[4];
                    (void)sdot_unpack_q4_group64(src, v);
                    for (int t = 0; t < 4; t++) vst1q_s8(tmp[r] + 16 * t, v[t]);
                } else {
                    (void)sdot_unpack_q4_group_tail(src, glen, tmp[r]);
                }
            }
            for (size_t r = cnt; r < 4; r++) {
                memset(tmp[r], 0, SDOT_G);
                gsc[j0 + r] = 0.0f;
            }
            sdot_interleave_4x64(tmp[0], tmp[1], tmp[2], tmp[3], gdst + q * 16, gws + j0);
        }
    }
    return ok;
}

// 4x16 microkernel over ng groups of 64 int8 elements.
// Accumulates into c_tile[mr][16] (row stride 16).
static void sdot_micro_mr16(size_t mr, size_t ng, const int8_t *restrict a_q, size_t a_q_stride,
                            const float *restrict a_sc, const int32_t *restrict a_zp,
                            size_t a_g_stride, const int8_t *restrict b_q,
                            const int32_t *restrict b_ws, const float *restrict b_sc,
                            float *restrict c_tile, bool init) {
    float32x4_t acc[4][4];
    for (size_t r = 0; r < mr; r++)
        for (int q = 0; q < 4; q++)
            acc[r][q] = init ? vdupq_n_f32(0.0f) : vld1q_f32(c_tile + r * 16 + q * 4);
    for (size_t r = mr; r < 4; r++)
        for (int q = 0; q < 4; q++) acc[r][q] = vdupq_n_f32(0.0f);

    if (mr == 4) {
        const int8_t *ar0 = a_q + 0 * a_q_stride;
        const int8_t *ar1 = a_q + 1 * a_q_stride;
        const int8_t *ar2 = a_q + 2 * a_q_stride;
        const int8_t *ar3 = a_q + 3 * a_q_stride;
        for (size_t g = 0; g < ng; g++) {
            const int8_t *bp = b_q + g * 1024;
            int32x4_t d00 = vdupq_n_s32(0), d01 = d00, d02 = d00, d03 = d00;
            int32x4_t d10 = d00, d11 = d00, d12 = d00, d13 = d00;
            int32x4_t d20 = d00, d21 = d00, d22 = d00, d23 = d00;
            int32x4_t d30 = d00, d31 = d00, d32 = d00, d33 = d00;
            size_t aoff = g * SDOT_G;
            for (size_t blk = 0; blk < 4; blk++, bp += 256) {
                int8x16_t a0 = vld1q_s8(ar0 + aoff + blk * 16);
                int8x16_t a1 = vld1q_s8(ar1 + aoff + blk * 16);
                int8x16_t a2 = vld1q_s8(ar2 + aoff + blk * 16);
                int8x16_t a3 = vld1q_s8(ar3 + aoff + blk * 16);
#define STEP_LANE(L)                                                                               \
    do {                                                                                           \
        int8x16_t b0 = vld1q_s8(bp + (L) * 64 + 0);                                                \
        int8x16_t b1 = vld1q_s8(bp + (L) * 64 + 16);                                               \
        int8x16_t b2 = vld1q_s8(bp + (L) * 64 + 32);                                               \
        int8x16_t b3 = vld1q_s8(bp + (L) * 64 + 48);                                               \
        d00 = vdotq_laneq_s32(d00, b0, a0, L);                                                     \
        d01 = vdotq_laneq_s32(d01, b1, a0, L);                                                     \
        d02 = vdotq_laneq_s32(d02, b2, a0, L);                                                     \
        d03 = vdotq_laneq_s32(d03, b3, a0, L);                                                     \
        d10 = vdotq_laneq_s32(d10, b0, a1, L);                                                     \
        d11 = vdotq_laneq_s32(d11, b1, a1, L);                                                     \
        d12 = vdotq_laneq_s32(d12, b2, a1, L);                                                     \
        d13 = vdotq_laneq_s32(d13, b3, a1, L);                                                     \
        d20 = vdotq_laneq_s32(d20, b0, a2, L);                                                     \
        d21 = vdotq_laneq_s32(d21, b1, a2, L);                                                     \
        d22 = vdotq_laneq_s32(d22, b2, a2, L);                                                     \
        d23 = vdotq_laneq_s32(d23, b3, a2, L);                                                     \
        d30 = vdotq_laneq_s32(d30, b0, a3, L);                                                     \
        d31 = vdotq_laneq_s32(d31, b1, a3, L);                                                     \
        d32 = vdotq_laneq_s32(d32, b2, a3, L);                                                     \
        d33 = vdotq_laneq_s32(d33, b3, a3, L);                                                     \
    } while (0)
                STEP_LANE(0);
                STEP_LANE(1);
                STEP_LANE(2);
                STEP_LANE(3);
#undef STEP_LANE
            }
            int32x4_t ws0 = vld1q_s32(b_ws + g * 16 + 0);
            int32x4_t ws1 = vld1q_s32(b_ws + g * 16 + 4);
            int32x4_t ws2 = vld1q_s32(b_ws + g * 16 + 8);
            int32x4_t ws3 = vld1q_s32(b_ws + g * 16 + 12);
            float32x4_t gs0 = b_sc ? vld1q_f32(b_sc + g * 16 + 0) : vdupq_n_f32(1.0f);
            float32x4_t gs1 = b_sc ? vld1q_f32(b_sc + g * 16 + 4) : vdupq_n_f32(1.0f);
            float32x4_t gs2 = b_sc ? vld1q_f32(b_sc + g * 16 + 8) : vdupq_n_f32(1.0f);
            float32x4_t gs3 = b_sc ? vld1q_f32(b_sc + g * 16 + 12) : vdupq_n_f32(1.0f);
#define FINISH_ROW16(r, c0, c1, c2, c3)                                                            \
    do {                                                                                           \
        int32x4_t vzp = vdupq_n_s32(a_zp[(r) * a_g_stride + g]);                                   \
        float32x4_t vsc = vdupq_n_f32(a_sc[(r) * a_g_stride + g]);                                 \
        acc[r][0] = vfmaq_f32(acc[r][0], vcvtq_f32_s32(vsubq_s32(c0, vmulq_s32(vzp, ws0))),        \
                              b_sc ? vmulq_f32(gs0, vsc) : vsc);                                   \
        acc[r][1] = vfmaq_f32(acc[r][1], vcvtq_f32_s32(vsubq_s32(c1, vmulq_s32(vzp, ws1))),        \
                              b_sc ? vmulq_f32(gs1, vsc) : vsc);                                   \
        acc[r][2] = vfmaq_f32(acc[r][2], vcvtq_f32_s32(vsubq_s32(c2, vmulq_s32(vzp, ws2))),        \
                              b_sc ? vmulq_f32(gs2, vsc) : vsc);                                   \
        acc[r][3] = vfmaq_f32(acc[r][3], vcvtq_f32_s32(vsubq_s32(c3, vmulq_s32(vzp, ws3))),        \
                              b_sc ? vmulq_f32(gs3, vsc) : vsc);                                   \
    } while (0)
            FINISH_ROW16(0, d00, d01, d02, d03);
            FINISH_ROW16(1, d10, d11, d12, d13);
            FINISH_ROW16(2, d20, d21, d22, d23);
            FINISH_ROW16(3, d30, d31, d32, d33);
#undef FINISH_ROW16
        }
    } else {
        for (size_t g = 0; g < ng; g++) {
            const int8_t *bp_g = b_q + g * 1024;
            int32x4_t ws[4] = {vld1q_s32(b_ws + g * 16 + 0), vld1q_s32(b_ws + g * 16 + 4),
                               vld1q_s32(b_ws + g * 16 + 8), vld1q_s32(b_ws + g * 16 + 12)};
            float32x4_t gs[4] = {
                b_sc ? vld1q_f32(b_sc + g * 16 + 0) : vdupq_n_f32(1.0f),
                b_sc ? vld1q_f32(b_sc + g * 16 + 4) : vdupq_n_f32(1.0f),
                b_sc ? vld1q_f32(b_sc + g * 16 + 8) : vdupq_n_f32(1.0f),
                b_sc ? vld1q_f32(b_sc + g * 16 + 12) : vdupq_n_f32(1.0f),
            };
            for (size_t r = 0; r < mr; r++) {
                const int8_t *ar = a_q + r * a_q_stride + g * SDOT_G;
                const int8_t *bp = bp_g;
                int32x4_t d0 = vdupq_n_s32(0), d1 = d0, d2 = d0, d3 = d0;
                for (size_t blk = 0; blk < 4; blk++, bp += 256) {
                    int8x16_t av = vld1q_s8(ar + blk * 16);
#define STEP_LANE1(L)                                                                              \
    do {                                                                                           \
        d0 = vdotq_laneq_s32(d0, vld1q_s8(bp + (L) * 64 + 0), av, L);                              \
        d1 = vdotq_laneq_s32(d1, vld1q_s8(bp + (L) * 64 + 16), av, L);                             \
        d2 = vdotq_laneq_s32(d2, vld1q_s8(bp + (L) * 64 + 32), av, L);                             \
        d3 = vdotq_laneq_s32(d3, vld1q_s8(bp + (L) * 64 + 48), av, L);                             \
    } while (0)
                    STEP_LANE1(0);
                    STEP_LANE1(1);
                    STEP_LANE1(2);
                    STEP_LANE1(3);
#undef STEP_LANE1
                }
                int32x4_t vzp = vdupq_n_s32(a_zp[r * a_g_stride + g]);
                float32x4_t vsc = vdupq_n_f32(a_sc[r * a_g_stride + g]);
                int32x4_t ds[4] = {d0, d1, d2, d3};
                for (int q = 0; q < 4; q++) {
                    float32x4_t sf = b_sc ? vmulq_f32(gs[q], vsc) : vsc;
                    acc[r][q] = vfmaq_f32(
                        acc[r][q], vcvtq_f32_s32(vsubq_s32(ds[q], vmulq_s32(vzp, ws[q]))), sf);
                }
            }
        }
    }
    for (size_t r = 0; r < mr; r++)
        for (int q = 0; q < 4; q++) vst1q_f32(c_tile + r * 16 + q * 4, acc[r][q]);
}

// Decode one im2col row (output pixel `pix`) for k in [k0, k0 + kc) into float buf.
static void sdot_decode_im2col_row(const tensor *x, const window *win, size_t ic0, size_t pix,
                                   size_t k0, size_t kc, float *restrict dst) {
    size_t top = pix / win->ow * win->sh - win->pt;
    size_t left = pix % win->ow * win->sw - win->pl;
    size_t plane = win->H * win->W, khw = win->kh * win->kw;
    if (win->pointwise) {
        for (size_t t = 0; t < kc; t++) dst[t] = velta_readf(x, (ic0 + k0 + t) * plane + pix);
        return;
    }
    size_t ic = k0 / khw, kr = k0 % khw / win->kw, kq = k0 % win->kw;
    for (size_t t = 0; t < kc; t++) {
        size_t r = top + kr, col = left + kq;
        dst[t] = (r < win->H && col < win->W) ? velta_readf(x, (ic0 + ic) * plane + r * win->W + col)
                                              : 0.0f;
        if (++kq == win->kw) {
            kq = 0;
            if (++kr == win->kh) {
                kr = 0;
                ic++;
            }
        }
    }
}

typedef struct {
    const kernel_call *c;
    const window *win;
    float *ws;
    size_t M, N, K, m_tiles, n_panels, n_tiles, per;
    bool is_conv;
} sdot_gemm_job;

static void sdot_gemm_work(size_t start, size_t end, int tid, void *arg) {
    const sdot_gemm_job *j = (const sdot_gemm_job *)arg;
    const kernel_call *c = j->c;
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    const window *win = j->win;
    bool is_conv = j->is_conv, is_q4 = w->type == Q4;
    const float *scale = is_q4 ? NULL : w->scale, *bias = s->bias.data;
    size_t M = j->M, N = j->N, K = j->K;
    size_t m_tiles = j->m_tiles, n_panels = j->n_panels, n_tiles = j->n_tiles;
    float *base = j->ws + (size_t)tid * j->per;
    int8_t *a_q = (int8_t *)base;
    float *a_sc = base + (SDOT_MC * SDOT_KC) / 4;
    int32_t *a_zp = (int32_t *)(a_sc + SDOT_MC * SDOT_KC_GROUPS);
    int8_t *b_q = (int8_t *)(a_zp + SDOT_MC * SDOT_KC_GROUPS);
    int32_t *b_ws = (int32_t *)((float *)b_q + SDOT_KC_GROUPS * 256);
    float *b_sc = (float *)(b_ws + SDOT_KC_GROUPS * 16);
    float *row_f = b_sc + SDOT_KC_GROUPS * 16;
    float *c_acc = row_f + SDOT_KC;
    int32_t *row_bad = (int32_t *)(c_acc + SDOT_NP * SDOT_MC * 16);

    for (size_t task = start; task < end; task++) {
        size_t gi = task / (m_tiles * n_tiles);
        size_t rem_t = task % (m_tiles * n_tiles);
        size_t mt = rem_t / n_tiles, nt = rem_t % n_tiles;
        size_t m0 = mt * SDOT_MC, mc = min_size(SDOT_MC, M - m0);
        size_t p0 = nt * SDOT_NP, p_cnt = min_size(SDOT_NP, n_panels - p0);
        memset(row_bad, 0, mc * sizeof(int32_t));
        bool panel_bad[SDOT_NP] = {false};

        size_t ic0 = gi * (is_conv ? w->dim[1] : 0);
        for (size_t k0 = 0; k0 < K; k0 += SDOT_KC) {
            size_t kc = min_size(SDOT_KC, K - k0);
            size_t ng_kc = (kc + SDOT_G - 1) / SDOT_G;

            // Quantize MC rows of A for this kc chunk.
            for (size_t m = 0; m < mc; m++) {
                if (row_bad[m]) continue;
                if (is_conv)
                    sdot_decode_im2col_row(x, win, ic0, m0 + m, k0, kc, row_f);
                else
                    decode(x, (m0 + m) * K + k0, kc, row_f);
                if (!sdot_quant_row_f32(row_f, kc, a_q + m * SDOT_KC, a_sc + m * SDOT_KC_GROUPS,
                                        a_zp + m * SDOT_KC_GROUPS)) {
                    row_bad[m] = 1;
                    memset(a_q + m * SDOT_KC, 0, ng_kc * SDOT_G);
                    memset(a_sc + m * SDOT_KC_GROUPS, 0, ng_kc * sizeof(float));
                    memset(a_zp + m * SDOT_KC_GROUPS, 0, ng_kc * sizeof(int32_t));
                }
            }

            bool init = (k0 == 0);
            for (size_t p = 0; p < p_cnt; p++) {
                size_t n_local = (p0 + p) * 16;
                size_t n_abs = gi * N + n_local;
                size_t nc = min_size(16, N - n_local);
                bool ok = is_q4 ? sdot_pack_b16_q4(w, K, n_abs, nc, k0, kc, b_q, b_ws, b_sc)
                                : sdot_pack_b16_q8((const int8_t *)w->data, K, n_abs, nc, k0, kc,
                                                   b_q, b_ws);
                if (!ok) panel_bad[p] = true;
                float *c_panel = c_acc + p * SDOT_MC * 16;
                for (size_t m = 0; m < mc; m += 4) {
                    size_t mr = min_size(4, mc - m);
                    sdot_micro_mr16(mr, ng_kc, a_q + m * SDOT_KC, SDOT_KC,
                                    a_sc + m * SDOT_KC_GROUPS, a_zp + m * SDOT_KC_GROUPS,
                                    SDOT_KC_GROUPS, b_q, b_ws, is_q4 ? b_sc : NULL,
                                    c_panel + m * 16, init);
                }
            }
        }

        // Epilogue (scale + bias + finite check) and store.
        for (size_t p = 0; p < p_cnt; p++) {
            size_t n_local = (p0 + p) * 16;
            size_t n_abs = gi * N + n_local;
            size_t nc = min_size(16, N - n_local);
            float *c_panel = c_acc + p * SDOT_MC * 16;
            bool pbad = panel_bad[p];
            for (size_t m = 0; m < mc; m++) {
                bool rbad = pbad || row_bad[m] != 0;
                float *row = c_panel + m * 16;
                if (!rbad) {
                    for (size_t j = 0; j < nc; j++) {
                        float v = row[j];
                        if (scale) v *= scale[n_abs + j];
                        if (bias) v += bias[n_abs + j];
                        row[j] = v;
                        if (__builtin_expect(!isfinite(v), 0)) rbad = true;
                    }
                }
                if (__builtin_expect(rbad, 0)) {
                    for (size_t j = 0; j < nc; j++) {
                        size_t col = n_abs + j;
                        if (is_conv) {
                            row[j] = sdot_conv_pixel_ordered(c, win, gi, m0 + m, col, K);
                        } else if (is_q4) {
                            size_t stride = q4_stride(K), ng = q4_groups(K);
                            row[j] = sdot_dot_q4_ordered(
                                x, (m0 + m) * K, (const uint8_t *)w->data + col * stride,
                                w->q4_scale + col * ng, K, bias ? bias[col] : 0, bias != NULL);
                        } else {
                            row[j] = sdot_dot_q8_ordered(
                                x, (m0 + m) * K, (const int8_t *)w->data + col * K, K,
                                scale ? scale[col] : 1, bias ? bias[col] : 0, scale != NULL,
                                bias != NULL);
                        }
                    }
                }
                if (is_conv) {
                    for (size_t j = 0; j < nc; j++)
                        velta_writef(y, (n_abs + j) * M + m0 + m, row[j]);
                } else {
                    size_t col_i = 0;
                    for (; col_i + 4 <= nc; col_i += 4)
                        store4(y, (m0 + m) * N + n_local + col_i, vld1q_f32(row + col_i));
                    for (; col_i < nc; col_i++)
                        velta_writef(y, (m0 + m) * N + n_local + col_i, row[col_i]);
                }
            }
        }
    }
}

static const char *sdot_gemm_run(const kernel_call *c, size_t M, size_t N, size_t K, size_t groups,
                                 bool is_conv, const window *win) {
    size_t m_tiles = (M + SDOT_MC - 1) / SDOT_MC;
    size_t n_panels = (N + 15) / 16;
    size_t n_tiles = (n_panels + SDOT_NP - 1) / SDOT_NP;
    size_t tasks = groups * m_tiles * n_tiles;
    int run = c->threads > 1 && tasks > 1 && groups * M * N * K >= 65536 ? c->threads : 1;
    size_t per = (SDOT_MC * SDOT_KC) / 4 + 2 * SDOT_MC * SDOT_KC_GROUPS + SDOT_KC_GROUPS * 256 +
                 2 * SDOT_KC_GROUPS * 16 + SDOT_KC + SDOT_NP * SDOT_MC * 16 + SDOT_MC;
    size_t total;
    if (!velta_mul_size(per, (size_t)run, &total)) return "Out of memory";
    float *ws = velta_reserve_floats(c->aux, total);
    if (!ws) return "Out of memory";
    sdot_gemm_job job = {c, win, ws, M, N, K, m_tiles, n_panels, n_tiles, per, is_conv};
    velta_parallel_for(run, tasks, sdot_gemm_work, &job);
    return NULL;
}

// ---------------------------------------------------------------------------
// Entry points & registration
// ---------------------------------------------------------------------------

static const char *sdot_linear(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    if (!c->out->count) return NULL;
    if ((w->type != Q8 && w->type != Q4) || (x->type != BF16 && x->type != RETURN))
        return velta_arm64_fast_linear(c);
    size_t N = w->dim[0], K = w->dim[1];
    if (!K) return velta_arm64_fast_linear(c);
    size_t M = c->out->count / N;
    int force = sdot_force();
    if (M == 1) {
        if (!force && (K < SDOT_G || N * K < 16384u)) return velta_arm64_fast_linear(c);
        return w->type == Q4 ? sdot_gemv_q4(c, N, K) : sdot_gemv_q8(c, N, K);
    }
    if (!force && (K < SDOT_G || M * N * K < 16384u)) return velta_arm64_fast_linear(c);
    return sdot_gemm_run(c, M, N, K, 1, false, NULL);
}

static const char *sdot_conv(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    if (!y->count) return NULL;
    if (y->dim[0] != 1 || (w->type != Q8 && w->type != Q4) ||
        (x->type != BF16 && x->type != RETURN))
        return velta_arm64_fast_conv(c);
    if (s->kernel[0] == 1 && s->kernel[1] == 1 && s->stride[0] == 1 && s->stride[1] == 1 &&
        !s->padding[0] && !s->padding[1] && !s->padding[2] && !s->padding[3])
        return velta_arm64_fast_conv(c);
    size_t M = y->dim[2] * y->dim[3];
    size_t N = y->dim[1] / s->groups;
    size_t K = w->dim[1] * s->kernel[0] * s->kernel[1];
    int force = sdot_force();
    if (!K || (!force && (K < SDOT_G || s->groups * M * N * K < 32768)))
        return velta_arm64_fast_conv(c);
    const size_t *pad = s->padding;
    window win = {.H = x->dim[2],
                  .W = x->dim[3],
                  .kh = s->kernel[0],
                  .kw = s->kernel[1],
                  .sh = s->stride[0],
                  .sw = s->stride[1],
                  .pt = pad[0],
                  .pl = pad[2],
                  .ow = y->dim[3]};
    win.pointwise = win.kh == 1 && win.kw == 1 && win.sh == 1 && win.sw == 1 &&
                    !(pad[0] | pad[1] | pad[2] | pad[3]);
    return sdot_gemm_run(c, M, N, K, s->groups, true, &win);
}

void velta_arm64_register_fast_sdot(velta_kernels *out, velta_arithmetic arithmetic) {
    if (arithmetic != VELTA_ARITH_BF16_INT8 && arithmetic != VELTA_ARITH_BF16_INT4) return;
    out->run[LINEAR] = sdot_linear;
    out->run[CONV] = sdot_conv;
}
