// NEON kernels for baseline ARMv8-A (Raspberry Pi 4/5, Jetson Orin CPU, Apple Silicon).
//
// Exact mode multiplies, rounds, then adds each product term in ascending order, exactly as
// docs/arithmetic.md rule 3 states, so every result matches the reference runtime bit for
// bit. Build with -ffp-contract=off: the disassembly must contain no fmla or fmadd.
// fast_neon.c includes this file with VELTA_ARM64_FAST, which fuses each product into its sum.

#include "common.h"

#ifdef VELTA_ARM64_FAST
#define MADD(acc, a, b) vfmaq_f32(acc, a, b)
#define MADD_LANE(acc, b, a, lane) vfmaq_laneq_f32(acc, b, a, lane)
#define REGISTER velta_arm64_register_fast
#else
#define MADD(acc, a, b) vaddq_f32(acc, vmulq_f32(a, b))
#define MADD_LANE(acc, b, a, lane) vaddq_f32(acc, vmulq_laneq_f32(b, a, lane))
#define REGISTER velta_arm64_register_exact
#endif

#define KC 256 // depth of one packed block
#define MC 64  // rows of A per task, a multiple of 4
#define NP 8   // 16-wide B panels per task
#define M1_KC 128

_Static_assert(KC % Q4_GROUP == 0, "KC must be a multiple of Q4_GROUP");

static const char *reference(const kernel_call *c) { return velta_reference.run[c->s->op](c); }

#ifndef VELTA_ARM64_FAST
typedef struct {
    const uint8_t *bytes;
    uint16_t *dst;
} neon_encode_job;

static void neon_encode_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const neon_encode_job *j = (const neon_encode_job *)arg;
    for (size_t b = start; b < end; b++)
        vst1_u16(j->dst + 4 * b, enc4(vreinterpretq_f32_u8(vld1q_u8(j->bytes + 16 * b))));
}

static void encode_array(size_t n, const void *src, uint16_t *dst, int threads) {
    const uint8_t *bytes = src; // Inputs may be unaligned.
    size_t blocks = n / 4;
    neon_encode_job j = {bytes, dst};
    velta_parallel_for(n >= 65536 ? threads : 1, blocks, neon_encode_work, &j);
    for (size_t i = blocks * 4; i < n; i++) {
        float v;
        memcpy(&v, bytes + 4 * i, 4);
        dst[i] = velta_encode(v);
    }
}
#endif

// ---------------------------------------------------------------------------
// Microkernels
// ---------------------------------------------------------------------------

// c[4][16] (+)= a[kc][4] x b[kc][16], one k at a time in ascending order. Each of the 16
// accumulators holds 4 outputs of one row.
static void gemm4x16(size_t kc, const float *restrict a, const float *restrict b, float *restrict c,
                     bool init) {
    float32x4_t acc[4][4];
    for (int r = 0; r < 4; r++)
        for (int q = 0; q < 4; q++)
            acc[r][q] = init ? vdupq_n_f32(0) : vld1q_f32(c + r * 16 + 4 * q);
    for (size_t k = 0; k < kc; k++, a += 4, b += 16) {
        float32x4_t av = vld1q_f32(a);
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
        float32x4_t b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
#define ROW(r)                                                                                     \
    acc[r][0] = MADD_LANE(acc[r][0], b0, av, r);                                                   \
    acc[r][1] = MADD_LANE(acc[r][1], b1, av, r);                                                   \
    acc[r][2] = MADD_LANE(acc[r][2], b2, av, r);                                                   \
    acc[r][3] = MADD_LANE(acc[r][3], b3, av, r);
        ROW(0)
        ROW(1)
        ROW(2)
        ROW(3)
#undef ROW
    }
    for (int r = 0; r < 4; r++)
        for (int q = 0; q < 4; q++) vst1q_f32(c + r * 16 + 4 * q, acc[r][q]);
}

// c[4][16] (+)= (a[kc][4] x b[kc][16]) * sc[16], one Q4 group in ascending k order.
static void gemm4x16_q4_group(size_t kc, const float *restrict a, const float *restrict b,
                              const float *restrict sc, float *restrict c, bool init) {
    float32x4_t acc[4][4];
    for (int r = 0; r < 4; r++)
        for (int q = 0; q < 4; q++) acc[r][q] = vdupq_n_f32(0);
    for (size_t k = 0; k < kc; k++, a += 4, b += 16) {
        float32x4_t av = vld1q_f32(a);
        float32x4_t b0 = vld1q_f32(b), b1 = vld1q_f32(b + 4);
        float32x4_t b2 = vld1q_f32(b + 8), b3 = vld1q_f32(b + 12);
#define ROW(r)                                                                                     \
    acc[r][0] = MADD_LANE(acc[r][0], b0, av, r);                                                   \
    acc[r][1] = MADD_LANE(acc[r][1], b1, av, r);                                                   \
    acc[r][2] = MADD_LANE(acc[r][2], b2, av, r);                                                   \
    acc[r][3] = MADD_LANE(acc[r][3], b3, av, r);
        ROW(0)
        ROW(1)
        ROW(2)
        ROW(3)
#undef ROW
    }
    float32x4_t s[4] = {vld1q_f32(sc), vld1q_f32(sc + 4), vld1q_f32(sc + 8), vld1q_f32(sc + 12)};
    float32x4_t z = vdupq_n_f32(0);
    for (int r = 0; r < 4; r++)
        for (int q = 0; q < 4; q++) {
            float32x4_t prev = init ? z : vld1q_f32(c + r * 16 + 4 * q);
            vst1q_f32(c + r * 16 + 4 * q, MADD(prev, acc[r][q], s[q]));
        }
}

// ---------------------------------------------------------------------------
// Q4 (q4s64) unpacking and panel helpers
// ---------------------------------------------------------------------------

static inline float q4_nibble(const uint8_t *p, size_t k) {
    unsigned nib = ((unsigned)p[k >> 1] >> ((k & 1u) * 4u)) & 15u;
    return (float)((int)(nib ^ 8u) - 8);
}

// Load 4 rows x 8 packed bytes (= 16 Q4 nibbles/row) and transpose bytes into out[0] (k=0..7)
// and out[1] (k=8..15), where each 4-byte lane holds the same byte index across rows 0..3.
static inline void q4_transpose_4x8(const uint8_t *p, size_t stride, int8x16_t out[2]) {
    uint8x8_t r0 = vld1_u8(p + 0 * stride), r1 = vld1_u8(p + 1 * stride);
    uint8x8_t r2 = vld1_u8(p + 2 * stride), r3 = vld1_u8(p + 3 * stride);
    uint8x8_t t0 = vzip1_u8(r0, r2), t1 = vzip1_u8(r1, r3);
    uint8x8_t t2 = vzip2_u8(r0, r2), t3 = vzip2_u8(r1, r3);
    out[0] = vreinterpretq_s8_u8(vcombine_u8(vzip1_u8(t0, t1), vzip2_u8(t0, t1)));
    out[1] = vreinterpretq_s8_u8(vcombine_u8(vzip1_u8(t2, t3), vzip2_u8(t2, t3)));
}

static inline void q4_store_4x8(int8x16_t blk, float *d, bool scaled, float32x4_t sv) {
    int8x16_t lo = vshrq_n_s8(vshlq_n_s8(blk, 4), 4);
    int8x16_t hi = vshrq_n_s8(blk, 4);
    int16x8_t lo0 = vmovl_s8(vget_low_s8(lo)), lo1 = vmovl_s8(vget_high_s8(lo));
    int16x8_t hi0 = vmovl_s8(vget_low_s8(hi)), hi1 = vmovl_s8(vget_high_s8(hi));
    float32x4_t v[8] = {
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo0))),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi0))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo0))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi0))),
        vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo1))),  vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi1))),
        vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo1))), vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi1))),
    };
    for (int t = 0; t < 8; t++)
        vst1q_f32(d + (size_t)t * 16, scaled ? vmulq_f32(v[t], sv) : v[t]);
}

static inline void q4_decode_scales(const tensor *w, size_t n0, size_t nc, size_t g,
                                    size_t n_groups, float sc[16]) {
    const uint16_t *sp = w->q4_scale + n0 * n_groups + g;
    for (size_t j = 0; j < nc; j++) sc[j] = velta_decode(sp[j * n_groups]);
    for (size_t j = nc; j < 16; j++) sc[j] = 0.0f;
}

static inline void pack_q4_group(const tensor *w, size_t n0, size_t nc, size_t g, size_t stride,
                                 size_t glen, float *dst, bool scaled, const float *sc) {
    const uint8_t *base = (const uint8_t *)w->data + n0 * stride + g * (Q4_GROUP / 2);
    size_t j = 0;
    for (; j + 4 <= nc; j += 4) {
        const uint8_t *p = base + j * stride;
        float *d = dst + j;
        float32x4_t sv = scaled ? vld1q_f32(sc + j) : vdupq_n_f32(1.0f);
        size_t k = 0;
        for (; k + 16 <= glen; k += 16) {
            int8x16_t blk[2];
            q4_transpose_4x8(p + (k >> 1), stride, blk);
            q4_store_4x8(blk[0], d + k * 16, scaled, sv);
            q4_store_4x8(blk[1], d + (k + 8) * 16, scaled, sv);
        }
        for (; k < glen; k++)
            for (size_t r = 0; r < 4; r++) {
                float v = q4_nibble(p + r * stride, k);
                d[k * 16 + r] = scaled ? v * sc[j + r] : v;
            }
    }
    for (; j < nc; j++) {
        const uint8_t *p = base + j * stride;
        float s = scaled ? sc[j] : 1.0f;
        for (size_t k = 0; k < glen; k++) {
            float v = q4_nibble(p, k);
            dst[k * 16 + j] = scaled ? v * s : v;
        }
    }
    if (nc < 16)
        for (size_t k = 0; k < glen; k++)
            memset(dst + k * 16 + nc, 0, (16 - nc) * sizeof(float));
}

#ifdef VELTA_ARM64_FAST
// Compute max(|a|) over packed A block [rows_pad * kc] so scaled packing never overflows.
static float q4_max_abs(const float *a, size_t n) {
    float32x4_t vmax = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) vmax = vmaxq_f32(vmax, vabsq_f32(vld1q_f32(a + i)));
    float m = vmaxvq_f32(vmax);
    for (; i < n; i++) {
        float v = fabsf(a[i]);
        if (!(v <= m)) m = v; // propagates NaN
    }
    return m;
}

// Fast-mode panel packer: pre-multiplies codes by BF16 group scales unless any product
// across the kc <= 256 block could overflow float32 (8 * 256 * |s| * a_max <= 2.05e37 < FLT_MAX).
static bool pack_q4_panel_scaled(const tensor *w, size_t n0, size_t nc, size_t g0, size_t stride,
                                 size_t n_groups, size_t kc, float a_max, float *dst) {
    if (!isfinite(a_max)) return false;
    size_t n_sg = (kc + Q4_GROUP - 1) / Q4_GROUP;
    for (size_t sg = 0; sg < n_sg; sg++) {
        size_t g = g0 + sg, k_off = sg * Q4_GROUP;
        size_t glen = min_size(Q4_GROUP, kc - k_off);
        const uint16_t *sp = w->q4_scale + n0 * n_groups + g;
        _Alignas(16) float sc[16];
        for (size_t j = 0; j < nc; j++) {
            float s = velta_decode(sp[j * n_groups]);
            if (fabsf(s) > 1e36f || fabsf(s) * a_max > 1e34f) return false;
            sc[j] = s;
        }
        for (size_t j = nc; j < 16; j++) sc[j] = 0.0f;
        pack_q4_group(w, n0, nc, g, stride, glen, dst + k_off * 16, true, sc);
    }
    return true;
}
#endif

static void gemm_q4_panel(const tensor *w, size_t n0, size_t nc, size_t k0, size_t K, size_t kc,
                          size_t rows, float a_max, const float *a, float *b, float *c_panel) {
    size_t stride = q4_stride(K), n_groups = q4_groups(K), g0 = k0 / Q4_GROUP;
#ifdef VELTA_ARM64_FAST
    if (pack_q4_panel_scaled(w, n0, nc, g0, stride, n_groups, kc, a_max, b)) {
        for (size_t m = 0; m < rows; m += 4)
            gemm4x16(kc, a + m * kc, b, c_panel + m * 16, k0 == 0);
        return;
    }
#else
    (void)a_max;
#endif
    size_t n_sg = (kc + Q4_GROUP - 1) / Q4_GROUP;
    for (size_t sg = 0; sg < n_sg; sg++) {
        size_t k_off = sg * Q4_GROUP, glen = min_size(Q4_GROUP, kc - k_off);
        _Alignas(16) float sc[16];
        q4_decode_scales(w, n0, nc, g0 + sg, n_groups, sc);
        pack_q4_group(w, n0, nc, g0 + sg, stride, glen, b, false, NULL);
        for (size_t m = 0; m < rows; m += 4)
            gemm4x16_q4_group(glen, a + m * kc + k_off * 4, b, sc, c_panel + m * 16,
                              k0 == 0 && sg == 0);
    }
}

// Write sums for output columns [n0, n0 + nc) of one row, scaled and biased (rule 4).
static void store_row(tensor *y, size_t off, size_t n0, size_t nc, const float *sum,
                      const float *scale, const float *bias) {
    size_t j = 0;
    for (; j + 4 <= nc; j += 4) {
        float32x4_t v = vld1q_f32(sum + j);
        if (scale) v = vmulq_f32(v, vld1q_f32(scale + n0 + j));
        if (bias) v = vaddq_f32(v, vld1q_f32(bias + n0 + j));
        store4(y, off + n0 + j, v);
    }
    for (; j < nc; j++) {
        float v = sum[j];
        if (scale) v *= scale[n0 + j];
        if (bias) v += bias[n0 + j];
        velta_writef(y, off + n0 + j, v);
    }
}

// Write acc[m * 16 + j], pixel m0 + m of output channel n0 + j, into a [C, M] output.
static void store_cols(tensor *y, size_t M, size_t m0, size_t mc, size_t n0, size_t nc,
                       const float *acc, const float *scale, const float *bias) {
    size_t m = 0;
    for (; m + 4 <= mc; m += 4) {
        size_t j = 0;
        for (; j + 4 <= nc; j += 4) {
            float32x4_t v[4];
            for (int r = 0; r < 4; r++) v[r] = vld1q_f32(acc + (m + r) * 16 + j);
            transpose4(v);
            for (size_t q = 0; q < 4; q++) {
                size_t oc = n0 + j + q;
                if (scale) v[q] = vmulq_f32(v[q], vdupq_n_f32(scale[oc]));
                if (bias) v[q] = vaddq_f32(v[q], vdupq_n_f32(bias[oc]));
                store4(y, oc * M + m0 + m, v[q]);
            }
        }
        for (; j < nc; j++)
            for (size_t r = 0; r < 4; r++) {
                float v = acc[(m + r) * 16 + j];
                if (scale) v *= scale[n0 + j];
                if (bias) v += bias[n0 + j];
                velta_writef(y, (n0 + j) * M + m0 + m + r, v);
            }
    }
    for (; m < mc; m++)
        for (size_t j = 0; j < nc; j++) {
            float v = acc[m * 16 + j];
            if (scale) v *= scale[n0 + j];
            if (bias) v += bias[n0 + j];
            velta_writef(y, (n0 + j) * M + m0 + m, v);
        }
}

// ---------------------------------------------------------------------------
// Tiled GEMM driver shared by LINEAR and CONV
// ---------------------------------------------------------------------------

// Per group g: y[M, N] = A[M, K] x W[g * N + n, K]^T. A is packed by a callback.
typedef struct gemm gemm;
struct gemm {
    const kernel_call *c;
    size_t M, N, K, groups;
    window win;
    void (*pack_a)(const gemm *, size_t g, size_t m0, size_t mr, size_t k0, size_t kc, float *);
    void (*store)(const gemm *, size_t g, size_t m0, size_t mc, size_t n0, size_t nc,
                  const float *acc);
};

typedef struct {
    const gemm *g;
    float *ws;
    size_t panels, mc, chunks, mblocks, per;
} neon_gemm_job;

static void neon_gemm_work(size_t start, size_t end, int tid, void *arg) {
    const neon_gemm_job *j = (const neon_gemm_job *)arg;
    const gemm *g = j->g;
    const kernel_call *c = g->c;
    size_t panels = j->panels, mc = j->mc, chunks = j->chunks, mblocks = j->mblocks;
    float *a = j->ws + (size_t)tid * j->per, *b = a + MC * KC, *acc = b + KC * 16;
    for (size_t task = start; task < end; task++) {
        size_t gi = task / (mblocks * chunks), rest = task % (mblocks * chunks);
        size_t m0 = rest / chunks * mc, chunk = rest % chunks, rows = min_size(mc, g->M - m0);
        size_t p0 = chunk * panels / chunks, p1 = (chunk + 1) * panels / chunks;
        if (!g->K) memset(acc, 0, NP * MC * 16 * sizeof(float));
        for (size_t k0 = 0; k0 < g->K; k0 += KC) {
            size_t kc = min_size(KC, g->K - k0);
            for (size_t m = 0; m < rows; m += 4)
                g->pack_a(g, gi, m0 + m, min_size(4, rows - m), k0, kc, a + m * kc);
            float a_max = 0.0f;
#ifdef VELTA_ARM64_FAST
            if (c->s->weight.type == Q4) a_max = q4_max_abs(a, ((rows + 3) & ~(size_t)3) * kc);
#endif
            for (size_t p = p0; p < p1; p++) {
                size_t n0 = p * 16, nc = min_size(16, g->N - n0);
                float *c_panel = acc + (p - p0) * MC * 16;
                if (c->s->weight.type == Q4) {
                    gemm_q4_panel(&c->s->weight, gi * g->N + n0, nc, k0, g->K, kc, rows, a_max, a,
                                  b, c_panel);
                } else {
                    pack_rows(&c->s->weight, gi * g->N + n0, nc, 16, k0, g->K, kc, b);
                    for (size_t m = 0; m < rows; m += 4)
                        gemm4x16(kc, a + m * kc, b, c_panel + m * 16, k0 == 0);
                }
            }
        }
        for (size_t p = p0; p < p1; p++)
            g->store(g, gi, m0, rows, p * 16, min_size(16, g->N - p * 16),
                     acc + (p - p0) * MC * 16);
    }
}

static const char *gemm_run(const gemm *g) {
    const kernel_call *c = g->c;
    size_t panels = (g->N + 15) / 16, mc = MC, chunks = (panels + NP - 1) / NP;
    size_t mblocks = (g->M + mc - 1) / mc, threads = (size_t)c->threads;
    // Small problems split panels first, then rows, until every thread has a task.
    while (g->groups * mblocks * chunks < threads) {
        if (chunks < panels)
            chunks++;
        else if (mc > 4) {
            mc = (mc / 2 + 3) & ~(size_t)3;
            mblocks = (g->M + mc - 1) / mc;
        } else
            break;
    }
    size_t tasks = g->groups * mblocks * chunks;
    size_t per = MC * KC + KC * 16 + NP * MC * 16, total;
    double work = (double)g->groups * (double)g->M * (double)g->N * (double)g->K;
    int run = threads > 1 && work >= 65536 ? c->threads : 1;
    float *ws =
        velta_mul_size(per, (size_t)run, &total) ? velta_reserve_floats(c->aux, total) : NULL;
    if (!ws) return "Out of memory";
    neon_gemm_job job = {g, ws, panels, mc, chunks, mblocks, per};
    velta_parallel_for(run, tasks, neon_gemm_work, &job);
    return NULL;
}

// ---------------------------------------------------------------------------
// LINEAR
// ---------------------------------------------------------------------------

static void linear_pack(const gemm *g, size_t gi, size_t m0, size_t mr, size_t k0, size_t kc,
                        float *dst) {
    (void)gi;
    pack_rows(g->c->in[0], m0, mr, 4, k0, g->K, kc, dst);
}

static void linear_store(const gemm *g, size_t gi, size_t m0, size_t mc, size_t n0, size_t nc,
                         const float *acc) {
    const step *s = g->c->s;
    (void)gi;
    for (size_t m = 0; m < mc; m++)
        store_row(g->c->out, (m0 + m) * g->N, n0, nc, acc + m * 16, s->weight.scale, s->bias.data);
}

typedef struct {
    const kernel_call *c;
    const float *xf;
    size_t N, K;
} neon_m1_job;

static void neon_m1_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const neon_m1_job *j = (const neon_m1_job *)arg;
    const kernel_call *c = j->c;
    const tensor *w = &c->s->weight;
    const float *xf = j->xf;
    size_t N = j->N, K = j->K;
    for (size_t nb = start; nb < end; nb++) {
        _Alignas(64) float b[M1_KC * 32], sum[32];
        size_t n0 = nb * 32, nc = min_size(32, N - n0);
        float32x4_t acc[8];
        for (int q = 0; q < 8; q++) acc[q] = vdupq_n_f32(0);
        for (size_t k0 = 0; k0 < K; k0 += M1_KC) {
            size_t kc = min_size(M1_KC, K - k0);
            pack_rows(w, n0, nc, 32, k0, K, kc, b);
            for (size_t k = 0; k < kc; k++) {
                float32x4_t xv = vdupq_n_f32(xf[k0 + k]);
                for (int q = 0; q < 8; q++)
                    acc[q] = MADD(acc[q], xv, vld1q_f32(b + k * 32 + 4 * q));
            }
        }
        for (int q = 0; q < 8; q++) vst1q_f32(sum + 4 * q, acc[q]);
        store_row(c->out, 0, n0, nc, sum, w->scale, c->s->bias.data);
    }
}

// One row: 32 output channels per task, so the 8 independent sums hide the add latency.
static const char *linear_m1(const kernel_call *c, size_t N, size_t K) {
    const tensor *x = c->in[0];
    const float *xf = x->data;
    if (x->type != F32) {
        float *buf = velta_reserve_floats(c->aux, K);
        if (!buf) return "Out of memory";
        decode(x, 0, K, buf);
        xf = buf;
    }
    size_t blocks = (N + 31) / 32;
    int run = c->threads > 1 && N * K >= 65536 ? c->threads : 1;
    neon_m1_job job = {c, xf, N, K};
    velta_parallel_for(run, blocks, neon_m1_work, &job);
    return NULL;
}

#ifdef VELTA_ARM64_FAST
// 32-element Q4 dot product into even/odd FMA accumulators (zero transpose via vld2q_f32).
static inline void q4_dot32_fast(const uint8_t *w16, float32x4x2_t x0, float32x4x2_t x1,
                                 float32x4x2_t x2, float32x4x2_t x3, float32x4_t *ae,
                                 float32x4_t *ao) {
    int8x16_t raw = vreinterpretq_s8_u8(vld1q_u8(w16));
    int8x16_t lo = vshrq_n_s8(vshlq_n_s8(raw, 4), 4);
    int8x16_t hi = vshrq_n_s8(raw, 4);
    int16x8_t l0 = vmovl_s8(vget_low_s8(lo)), l1 = vmovl_s8(vget_high_s8(lo));
    int16x8_t h0 = vmovl_s8(vget_low_s8(hi)), h1 = vmovl_s8(vget_high_s8(hi));
    float32x4_t e = *ae, o = *ao;
    e = vfmaq_f32(e, x0.val[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
    o = vfmaq_f32(o, x0.val[1], vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
    e = vfmaq_f32(e, x1.val[0], vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0))));
    o = vfmaq_f32(o, x1.val[1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0))));
    e = vfmaq_f32(e, x2.val[0], vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
    o = vfmaq_f32(o, x2.val[1], vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
    e = vfmaq_f32(e, x3.val[0], vcvtq_f32_s32(vmovl_s16(vget_high_s16(l1))));
    o = vfmaq_f32(o, x3.val[1], vcvtq_f32_s32(vmovl_s16(vget_high_s16(h1))));
    *ae = e;
    *ao = o;
}
#else
// Exact M=1 step: accumulate 8 ascending k elements across 16 output channels in registers.
static inline void q4_m1_acc8(float32x4_t par[4], const int8x16_t blk[4], const float *xp) {
    float32x4_t xv0 = vld1q_f32(xp), xv1 = vld1q_f32(xp + 4);
    int8x16_t lo[4], hi[4];
    int16x8_t l0[4], h0[4];
    for (int q = 0; q < 4; q++) {
        lo[q] = vshrq_n_s8(vshlq_n_s8(blk[q], 4), 4);
        hi[q] = vshrq_n_s8(blk[q], 4);
        l0[q] = vmovl_s8(vget_low_s8(lo[q]));
        h0[q] = vmovl_s8(vget_low_s8(hi[q]));
    }
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0[q]))), xv0, 0);
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0[q]))), xv0, 1);
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0[q]))), xv0, 2);
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0[q]))), xv0, 3);
    for (int q = 0; q < 4; q++) {
        l0[q] = vmovl_s8(vget_high_s8(lo[q]));
        h0[q] = vmovl_s8(vget_high_s8(hi[q]));
    }
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0[q]))), xv1, 0);
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0[q]))), xv1, 1);
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_high_s16(l0[q]))), xv1, 2);
    for (int q = 0; q < 4; q++)
        par[q] = MADD_LANE(par[q], vcvtq_f32_s32(vmovl_s16(vget_high_s16(h0[q]))), xv1, 3);
}
#endif

#ifdef VELTA_ARM64_FAST
// Reduce even/odd fast accumulators; if intermediate overflow caused NaN/Inf, fall back
// to ordered scalar summation over the 64-element group.
static inline float q4_group_sum_fast(const uint8_t *wg, const float *xg, float32x4_t ae,
                                      float32x4_t ao) {
    float s = vaddvq_f32(vaddq_f32(ae, ao));
    if (__builtin_expect(isfinite(s), 1)) return s;
    float exact = 0.0f;
    for (size_t t = 0; t < Q4_GROUP; t++) exact += xg[t] * q4_nibble(wg, t);
    return exact;
}
#endif

typedef struct {
    const kernel_call *c;
    const float *xf;
    size_t N, K, stride, n_groups;
} neon_q4_m1_job;

static void neon_q4_m1_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const neon_q4_m1_job *j = (const neon_q4_m1_job *)arg;
    const kernel_call *c = j->c;
    const tensor *w = &c->s->weight;
    const uint8_t *wd = (const uint8_t *)w->data;
    const uint16_t *ws = w->q4_scale;
    const float *bias = (const float *)c->s->bias.data;
    const float *xf = j->xf;
    size_t N = j->N, K = j->K, stride = j->stride, n_groups = j->n_groups;
#ifdef VELTA_ARM64_FAST
    size_t full_groups = K / Q4_GROUP, tail_k = K - full_groups * Q4_GROUP;
    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 4, nr = min_size(4, N - n0);
        if (nr == 4) {
            const uint8_t *w0 = wd + (n0 + 0) * stride, *w1 = wd + (n0 + 1) * stride;
            const uint8_t *w2 = wd + (n0 + 2) * stride, *w3 = wd + (n0 + 3) * stride;
            const uint16_t *s0 = ws + (n0 + 0) * n_groups, *s1 = ws + (n0 + 1) * n_groups;
            const uint16_t *s2 = ws + (n0 + 2) * n_groups, *s3 = ws + (n0 + 3) * n_groups;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (size_t g = 0; g < full_groups; g++) {
                const float *xg = xf + g * Q4_GROUP;
                size_t bo = g * (Q4_GROUP / 2);
                float32x4_t ae0 = vdupq_n_f32(0), ao0 = vdupq_n_f32(0);
                float32x4_t ae1 = vdupq_n_f32(0), ao1 = vdupq_n_f32(0);
                float32x4_t ae2 = vdupq_n_f32(0), ao2 = vdupq_n_f32(0);
                float32x4_t ae3 = vdupq_n_f32(0), ao3 = vdupq_n_f32(0);
                float32x4x2_t x0 = vld2q_f32(xg + 0), x1 = vld2q_f32(xg + 8);
                float32x4x2_t x2 = vld2q_f32(xg + 16), x3 = vld2q_f32(xg + 24);
                q4_dot32_fast(w0 + bo, x0, x1, x2, x3, &ae0, &ao0);
                q4_dot32_fast(w1 + bo, x0, x1, x2, x3, &ae1, &ao1);
                q4_dot32_fast(w2 + bo, x0, x1, x2, x3, &ae2, &ao2);
                q4_dot32_fast(w3 + bo, x0, x1, x2, x3, &ae3, &ao3);
                x0 = vld2q_f32(xg + 32);
                x1 = vld2q_f32(xg + 40);
                x2 = vld2q_f32(xg + 48);
                x3 = vld2q_f32(xg + 56);
                q4_dot32_fast(w0 + bo + 16, x0, x1, x2, x3, &ae0, &ao0);
                q4_dot32_fast(w1 + bo + 16, x0, x1, x2, x3, &ae1, &ao1);
                q4_dot32_fast(w2 + bo + 16, x0, x1, x2, x3, &ae2, &ao2);
                q4_dot32_fast(w3 + bo + 16, x0, x1, x2, x3, &ae3, &ao3);
                t0 += q4_group_sum_fast(w0 + bo, xg, ae0, ao0) * velta_decode(s0[g]);
                t1 += q4_group_sum_fast(w1 + bo, xg, ae1, ao1) * velta_decode(s1[g]);
                t2 += q4_group_sum_fast(w2 + bo, xg, ae2, ao2) * velta_decode(s2[g]);
                t3 += q4_group_sum_fast(w3 + bo, xg, ae3, ao3) * velta_decode(s3[g]);
            }
            if (tail_k) {
                size_t g = full_groups, k0 = g * Q4_GROUP, bo = g * (Q4_GROUP / 2);
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                for (size_t t = 0; t < tail_k; t++) {
                    float xv = xf[k0 + t];
                    p0 += xv * q4_nibble(w0 + bo, t);
                    p1 += xv * q4_nibble(w1 + bo, t);
                    p2 += xv * q4_nibble(w2 + bo, t);
                    p3 += xv * q4_nibble(w3 + bo, t);
                }
                t0 += p0 * velta_decode(s0[g]);
                t1 += p1 * velta_decode(s1[g]);
                t2 += p2 * velta_decode(s2[g]);
                t3 += p3 * velta_decode(s3[g]);
            }
            float out4[4] = {t0, t1, t2, t3};
            store_row(c->out, 0, n0, 4, out4, NULL, bias);
        } else {
            for (size_t r = 0; r < nr; r++) {
                const uint8_t *wr = wd + (n0 + r) * stride;
                const uint16_t *sr = ws + (n0 + r) * n_groups;
                float total = 0.0f;
                for (size_t g = 0; g < full_groups; g++) {
                    const float *xg = xf + g * Q4_GROUP;
                    size_t bo = g * (Q4_GROUP / 2);
                    float32x4_t ae = vdupq_n_f32(0), ao = vdupq_n_f32(0);
                    q4_dot32_fast(wr + bo, vld2q_f32(xg + 0), vld2q_f32(xg + 8),
                                  vld2q_f32(xg + 16), vld2q_f32(xg + 24), &ae, &ao);
                    q4_dot32_fast(wr + bo + 16, vld2q_f32(xg + 32), vld2q_f32(xg + 40),
                                  vld2q_f32(xg + 48), vld2q_f32(xg + 56), &ae, &ao);
                    total += q4_group_sum_fast(wr + bo, xg, ae, ao) * velta_decode(sr[g]);
                }
                if (tail_k) {
                    size_t g = full_groups, k0 = g * Q4_GROUP;
                    const uint8_t *wg = wr + g * (Q4_GROUP / 2);
                    float partial = 0.0f;
                    for (size_t t = 0; t < tail_k; t++) partial += xf[k0 + t] * q4_nibble(wg, t);
                    total += partial * velta_decode(sr[g]);
                }
                if (bias) total += bias[n0 + r];
                velta_writef(c->out, n0 + r, total);
            }
        }
    }
#else
    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 16, nc = min_size(16, N - n0);
        if (nc == 16) {
            float32x4_t tot[4];
            for (int q = 0; q < 4; q++) tot[q] = vdupq_n_f32(0);
            for (size_t g = 0; g < n_groups; g++) {
                size_t k0 = g * Q4_GROUP, glen = min_size(Q4_GROUP, K - k0), k = 0;
                const uint8_t *base = wd + n0 * stride + g * (Q4_GROUP / 2);
                float32x4_t par[4];
                for (int q = 0; q < 4; q++) par[q] = vdupq_n_f32(0);
                for (; k + 16 <= glen; k += 16) {
                    int8x16_t b0[4], b1[4];
                    for (int q = 0; q < 4; q++) {
                        int8x16_t pair[2];
                        q4_transpose_4x8(base + (size_t)q * 4 * stride + (k >> 1), stride, pair);
                        b0[q] = pair[0];
                        b1[q] = pair[1];
                    }
                    q4_m1_acc8(par, b0, xf + k0 + k);
                    q4_m1_acc8(par, b1, xf + k0 + k + 8);
                }
                if (k < glen) {
                    _Alignas(16) float pf[16];
                    for (int q = 0; q < 4; q++) vst1q_f32(pf + 4 * q, par[q]);
                    for (; k < glen; k++) {
                        float xv = xf[k0 + k];
                        for (size_t r = 0; r < 16; r++)
                            pf[r] += xv * q4_nibble(base + r * stride, k);
                    }
                    for (int q = 0; q < 4; q++) par[q] = vld1q_f32(pf + 4 * q);
                }
                const uint16_t *sp = ws + n0 * n_groups + g;
                for (int q = 0; q < 4; q++) {
                    uint16_t su[4] = {sp[(4 * q + 0) * n_groups], sp[(4 * q + 1) * n_groups],
                                      sp[(4 * q + 2) * n_groups], sp[(4 * q + 3) * n_groups]};
                    tot[q] = MADD(tot[q], par[q], dec4(vld1_u16(su)));
                }
            }
            _Alignas(16) float sum[16];
            for (int q = 0; q < 4; q++) vst1q_f32(sum + 4 * q, tot[q]);
            store_row(c->out, 0, n0, 16, sum, NULL, bias);
        } else {
            for (size_t j = 0; j < nc; j++) {
                const uint8_t *wr = wd + (n0 + j) * stride;
                const uint16_t *sr = ws + (n0 + j) * n_groups;
                float total = 0.0f;
                for (size_t g = 0; g < n_groups; g++) {
                    size_t k0 = g * Q4_GROUP, glen = min_size(Q4_GROUP, K - k0);
                    const uint8_t *wg = wr + g * (Q4_GROUP / 2);
                    float partial = 0.0f;
                    for (size_t t = 0; t < glen; t++) partial += xf[k0 + t] * q4_nibble(wg, t);
                    total += partial * velta_decode(sr[g]);
                }
                if (bias) total += bias[n0 + j];
                velta_writef(c->out, n0 + j, total);
            }
        }
    }
#endif
}

static const char *linear_q4_m1(const kernel_call *c, size_t N, size_t K) {
    const tensor *x = c->in[0];
    _Alignas(64) float x_stack[4096];
    const float *xf = (const float *)x->data;
    if (x->type != F32) {
        float *buf = K <= 4096 ? x_stack : velta_reserve_floats(c->aux, K);
        if (!buf) return "Out of memory";
        decode(x, 0, K, buf);
        xf = buf;
    }
    size_t stride = q4_stride(K), n_groups = q4_groups(K);
    int run = c->threads > 1 && (double)N * (double)K >= 65536 ? c->threads : 1;
#ifdef VELTA_ARM64_FAST
    size_t blocks = (N + 3) / 4;
#else
    size_t blocks = (N + 15) / 16;
#endif
    neon_q4_m1_job job = {c, xf, N, K, stride, n_groups};
    velta_parallel_for(run, blocks, neon_q4_m1_work, &job);
    return NULL;
}

static const char *linear(const kernel_call *c) {
    const step *s = c->s;
    size_t N = s->weight.dim[0], K = s->weight.dim[1];
    if (!c->out->count) return NULL;
    size_t M = c->out->count / N;
    if (M == 1 && K) return s->weight.type == Q4 ? linear_q4_m1(c, N, K) : linear_m1(c, N, K);
    gemm g = {
        .c = c, .M = M, .N = N, .K = K, .groups = 1, .pack_a = linear_pack, .store = linear_store};
    return gemm_run(&g);
}

// ---------------------------------------------------------------------------
// CONV: im2col packed straight into the microkernel's A layout
// ---------------------------------------------------------------------------

static void conv_pack(const gemm *g, size_t gi, size_t m0, size_t mr, size_t k0, size_t kc,
                      float *dst) {
    pack_im2col(g->c->in[0], &g->win, gi * g->c->s->weight.dim[1], m0, mr, k0, kc, dst);
}

static void conv_store(const gemm *g, size_t gi, size_t m0, size_t mc, size_t n0, size_t nc,
                       const float *acc) {
    const step *s = g->c->s;
    store_cols(g->c->out, g->M, m0, mc, gi * g->N + n0, nc, acc, s->weight.scale, s->bias.data);
}

static const char *conv(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    if (!y->count) return NULL;
    if (y->dim[0] != 1) return reference(c);
    size_t K = w->dim[1] * s->kernel[0] * s->kernel[1];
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
    gemm g = {.c = c,
              .M = y->dim[2] * y->dim[3],
              .N = y->dim[1] / s->groups,
              .K = K,
              .groups = s->groups,
              .win = win,
              .pack_a = conv_pack,
              .store = conv_store};
    return gemm_run(&g);
}

// ---------------------------------------------------------------------------
// DEPTHWISE and max POOL: 4 output columns per vector over a padded channel plane
// ---------------------------------------------------------------------------

typedef struct {
    size_t H, W, oh, ow, kh, kw, sh, sw, hp, wp, plane;
} planes;

// Size a padded plane so every window, and an 8-wide stride-2 load, stays inside it.
static bool plane_size(const kernel_call *c, planes *p) {
    const step *s = c->s;
    const tensor *x = c->in[0], *y = c->out;
    *p = (planes){.H = x->dim[2],
                  .W = x->dim[3],
                  .oh = y->dim[2],
                  .ow = y->dim[3],
                  .kh = s->kernel[0],
                  .kw = s->kernel[1],
                  .sh = s->stride[0],
                  .sw = s->stride[1]};
    size_t h, w, hn, wn;
    if (!velta_add_size(p->H, s->padding[0] + s->padding[1], &h) ||
        !velta_add_size(p->W, s->padding[2] + s->padding[3], &w) ||
        !velta_mul_size(p->oh - 1, p->sh, &hn) || !velta_add_size(hn, p->kh, &hn) ||
        !velta_mul_size(p->ow - 1, p->sw, &wn) || !velta_add_size(wn, p->kw, &wn))
        return false;
    p->hp = h > hn ? h : hn;
    return velta_add_size(w > wn ? w : wn, 8, &p->wp) && velta_mul_size(p->hp, p->wp, &p->plane);
}

// Gather 4 window inputs for output columns ox..ox+3 from padded row `row`.
static inline float32x4_t window4(const float *row, size_t ox, size_t sw) {
    if (sw == 1) return vld1q_f32(row + ox);
    if (sw == 2) return vld2q_f32(row + 2 * ox).val[0];
    float v[4] = {row[ox * sw], row[(ox + 1) * sw], row[(ox + 2) * sw], row[(ox + 3) * sw]};
    return vld1q_f32(v);
}

typedef struct {
    const kernel_call *c;
    planes p;
    size_t per, khw;
    float *ws;
    bool pool;
} neon_win_job;

static void neon_win_work(size_t start, size_t end, int tid, void *arg) {
    const neon_win_job *j = (const neon_win_job *)arg;
    const kernel_call *c = j->c;
    const step *s = c->s;
    tensor *y = c->out;
    planes p = j->p;
    size_t khw = j->khw;
    bool pool = j->pool;
    const float *scale = s->weight.scale, *bias = s->bias.data;
    float *plane = j->ws + (size_t)tid * j->per, *wk = plane + p.plane;
    for (size_t ch = start; ch < end; ch++) {
        pad_plane(c->in[0], ch * p.H * p.W, p.H, p.W, s->padding[0], s->padding[2], p.hp, p.wp,
                  pool ? -INFINITY : 0.0f, plane);
        if (!pool)
            for (size_t i = 0; i < khw; i++) wk[i] = value(&s->weight, ch * khw + i);
        float sc = scale ? scale[ch] : 1, bi = bias ? bias[ch] : 0;
        for (size_t oy = 0; oy < p.oh; oy++) {
            size_t out = (ch * p.oh + oy) * p.ow, ox = 0;
            const float *rows = plane + oy * p.sh * p.wp;
            for (; ox + 4 <= p.ow; ox += 4) {
                float32x4_t acc = vdupq_n_f32(pool ? -INFINITY : 0.0f);
                for (size_t r = 0; r < p.kh; r++)
                    for (size_t q = 0; q < p.kw; q++) {
                        float32x4_t v = window4(rows + r * p.wp + q, ox, p.sw);
                        acc = pool ? max_nan(acc, v) : MADD(acc, v, vdupq_n_f32(wk[r * p.kw + q]));
                    }
                if (scale && !pool) acc = vmulq_f32(acc, vdupq_n_f32(sc));
                if (bias && !pool) acc = vaddq_f32(acc, vdupq_n_f32(bi));
                store4(y, out + ox, acc);
            }
            for (; ox < p.ow; ox++) {
                float acc = pool ? -INFINITY : 0.0f;
                for (size_t r = 0; r < p.kh; r++)
                    for (size_t q = 0; q < p.kw; q++) {
                        float v = rows[r * p.wp + ox * p.sw + q];
                        if (!pool)
                            acc += v * wk[r * p.kw + q];
                        else if (v > acc || isnan(v))
                            acc = v;
                    }
                if (scale && !pool) acc *= sc;
                if (bias && !pool) acc += bi;
                velta_writef(y, out + ox, acc);
            }
        }
    }
}

static const char *windows(const kernel_call *c) {
    const step *s = c->s;
    tensor *y = c->out;
    bool pool = s->op == POOL;
    if (!y->count) return NULL;
    if (y->dim[0] != 1 || (!pool && s->weight.dim[1] != 1)) return reference(c);
    planes p;
    size_t per, total, khw = s->kernel[0] * s->kernel[1], C = y->dim[1];
    if (!plane_size(c, &p) || !velta_add_size(p.plane, khw, &per)) return "Out of memory";
    size_t work = y->count * khw;
    int run = c->threads > 1 && work >= 32768 ? c->threads : 1;
    float *ws =
        velta_mul_size(per, (size_t)run, &total) ? velta_reserve_floats(c->aux, total) : NULL;
    if (!ws) return "Out of memory";
    neon_win_job job = {c, p, per, khw, ws, pool};
    velta_parallel_for(run, C, neon_win_work, &job);
    return NULL;
}

// ---------------------------------------------------------------------------
// GLOBAL_AVG, LAYERNORM, RMSNORM (rules 8, 9 and 11)
// ---------------------------------------------------------------------------

// Sum 4 rows of length n, one lane per row, each in ascending order. With `mean`, sum the
// squares of (x - mean) instead.
static float32x4_t sum_rows4(const float *buf, size_t n, const float32x4_t *mean) {
    float32x4_t acc = vdupq_n_f32(0);
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        float32x4_t v[4];
        for (size_t r = 0; r < 4; r++) v[r] = vld1q_f32(buf + r * n + i);
        transpose4(v);
        for (int q = 0; q < 4; q++) {
            if (mean) {
                float32x4_t d = vsubq_f32(v[q], *mean);
                acc = MADD(acc, d, d);
            } else
                acc = vaddq_f32(acc, v[q]);
        }
    }
    for (; i < n; i++) {
        float t[4] = {buf[i], buf[n + i], buf[2 * n + i], buf[3 * n + i]};
        float32x4_t v = vld1q_f32(t);
        if (mean) {
            float32x4_t d = vsubq_f32(v, *mean);
            acc = MADD(acc, d, d);
        } else
            acc = vaddq_f32(acc, v);
    }
    return acc;
}

typedef struct {
    const kernel_call *c;
    size_t n, rows;
    bool avg, layer;
    atomic_int oom;
} neon_reduce_job;

static void neon_reduce_work(size_t start, size_t end, int tid, void *arg) {
    neon_reduce_job *j = (neon_reduce_job *)arg;
    const kernel_call *c = j->c;
    const tensor *x = c->in[0];
    const step *s = c->s;
    tensor *y = c->out;
    size_t n = j->n, rows = j->rows;
    bool avg = j->avg, layer = j->layer;
    const float *w = s->weight.data, *b = s->bias.data;
    float32x4_t fn = vdupq_n_f32((float)n);
    _Alignas(64) float stack[4 * 1024];
    float *buf = stack;
    if (n > 1024) buf = velta_reserve_floats(&c->workers[tid].slot[0], 4 * n);
    if (!buf) {
        atomic_store_explicit(&j->oom, 1, memory_order_relaxed);
        return;
    }
    for (size_t gi = start; gi < end; gi++) {
        size_t r0 = gi * 4, nr = min_size(4, rows - r0);
        for (size_t r = 0; r < 4; r++) {
            if (r < nr)
                decode(x, (r0 + r) * n, n, buf + r * n);
            else
                memset(buf + r * n, 0, n * sizeof(float));
        }
        float32x4_t mean = vdupq_n_f32(0), sum;
        if (avg || layer) mean = vdivq_f32(sum_rows4(buf, n, NULL), fn);
        float m[4], ss[4];
        vst1q_f32(m, mean);
        if (avg) {
            for (size_t r = 0; r < nr; r++) velta_writef(y, r0 + r, m[r]);
            continue;
        }
        sum = sum_rows4(buf, n, &mean);
        vst1q_f32(ss, sum);
        for (size_t r = 0; r < nr; r++) {
            float rms = sqrtf(ss[r] / (float)n + s->eps), inv = 1 / rms;
            bool divide = layer && x->type == F32; // float32 LayerNorm divides by rms
            float32x4_t vm = vdupq_n_f32(m[r]), vr = vdupq_n_f32(rms), vi = vdupq_n_f32(inv);
            const float *row = buf + r * n;
            size_t rstart = (r0 + r) * n, i = 0;
            for (; i + 4 <= n; i += 4) {
                float32x4_t v = vld1q_f32(row + i);
                if (layer) v = vsubq_f32(v, vm);
                v = divide ? vdivq_f32(v, vr) : vmulq_f32(v, vi);
                if (w) v = vmulq_f32(v, vld1q_f32(w + i));
                if (b) v = vaddq_f32(v, vld1q_f32(b + i));
                store4(y, rstart + i, v);
            }
            for (; i < n; i++) {
                float v = row[i];
                if (layer) v -= m[r];
                v = divide ? v / rms : v * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                velta_writef(y, rstart + i, v);
            }
        }
    }
}

static const char *reduce(const kernel_call *c) {
    const tensor *x = c->in[0];
    const step *s = c->s;
    bool avg = s->op == GLOBAL_AVG, layer = s->op == LAYERNORM;
    if (!x->count) return NULL;
    size_t n = avg ? x->dim[2] * x->dim[3] : x->dim[x->rank - 1], rows = x->count / n;
    size_t groups = (rows + 3) / 4;
    int run = c->threads > 1 && x->count >= 32768 ? c->threads : 1;
    neon_reduce_job job = {.c = c, .n = n, .rows = rows, .avg = avg, .layer = layer, .oom = 0};
    velta_parallel_for(run, groups, neon_reduce_work, &job);
    return atomic_load_explicit(&job.oom, memory_order_relaxed) ? "Out of memory" : NULL;
}

// ---------------------------------------------------------------------------
// ATTENTION: two passes over full score rows (rule 10), 4 queries at a time
// ---------------------------------------------------------------------------

// The mask broadcasts to [1, H, T, S]. Returns query row qi of head h and the key stride.
static const uint8_t *mask_row(const tensor *mask, size_t h, size_t qi, size_t *stride) {
    size_t sh, st, ss;
    velta_mask_strides_4d(mask, &sh, &st, &ss);
    *stride = ss;
    return (const uint8_t *)mask->data + h * sh + qi * st;
}

typedef struct {
    const kernel_call *c;
    float *ws;
    size_t H, T, D, Hkv, S, Dv, sp, vp, tiles, kf, head, packed, per;
} neon_attn_job;

static void neon_attn_pack_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const neon_attn_job *j = (const neon_attn_job *)arg;
    const tensor *k = j->c->in[1], *v = j->c->in[2];
    size_t D = j->D, S = j->S, Dv = j->Dv, sp = j->sp, vp = j->vp, kf = j->kf, head = j->head;
    for (size_t item = start; item < end; item++) {
        size_t h = item / (sp + vp), p = item % (sp + vp);
        float *dst = j->ws + h * head;
        if (p < sp)
            pack_rows(k, h * S + p * 16, min_size(16, S - p * 16), 16, 0, D, D, dst + p * 16 * D);
        else {
            p -= sp;
            pack_cols(v, h * S, p * 16, min_size(16, Dv - p * 16), Dv, S, dst + kf + p * 16 * S);
        }
    }
}

static void neon_attn_run_work(size_t start, size_t end, int tid, void *arg) {
    const neon_attn_job *j = (const neon_attn_job *)arg;
    const kernel_call *c = j->c;
    const step *s = c->s;
    const tensor *q = c->in[0], *mask = s->n == 4 ? c->in[3] : NULL;
    tensor *out = c->out;
    size_t T = j->T, D = j->D, S = j->S, Dv = j->Dv, sp = j->sp, vp = j->vp, tiles = j->tiles;
    size_t kf = j->kf, head = j->head;
    const float32x4_t scale = vdupq_n_f32(s->scale), ninf = vdupq_n_f32(-INFINITY);
    float *qa = j->ws + j->packed + (size_t)tid * j->per, *pa = qa + D * 4;
    float *tile = pa + sp * 64, *otile = tile + 64;
    for (size_t task = start; task < end; task++) {
        size_t h = task / tiles, i0 = task % tiles * 4, mr = min_size(4, T - i0);
        const float *kp = j->ws + h / s->groups * head, *vpk = kp + kf;
        const uint8_t *mrow[4] = {NULL, NULL, NULL, NULL};
        size_t mstride = 0;
        if (mask)
            for (size_t r = 0; r < mr; r++) mrow[r] = mask_row(mask, h, i0 + r, &mstride);
        // Scores, transposed to pa[j][4] so each lane walks one query's row in key order.
        pack_rows(q, h * T + i0, mr, 4, 0, D, D, qa);
        for (size_t p = 0; p < sp; p++) {
            gemm4x16(D, qa, kp + p * 16 * D, tile, true);
            for (size_t col = 0; col < 16; col += 4) {
                float32x4_t t[4];
                for (int r = 0; r < 4; r++) t[r] = vld1q_f32(tile + r * 16 + col);
                transpose4(t);
                for (size_t u = 0; u < 4; u++) vst1q_f32(pa + (p * 16 + col + u) * 4, t[u]);
            }
        }
        float32x4_t peak = ninf;
        for (size_t col = 0; col < S; col++) {
            uint32_t hide[4] = {0, 0, 0, 0};
            for (size_t r = 0; r < mr; r++)
                if ((s->causal && col > i0 + r) || (mask && !mrow[r][col * mstride])) hide[r] = ~0u;
            float32x4_t t = vmulq_f32(vld1q_f32(pa + 4 * col), scale);
            t = vbslq_f32(vld1q_u32(hide), vaddq_f32(t, ninf), t);
            vst1q_f32(pa + 4 * col, t);
            peak = max_nan(peak, t);
        }
        float32x4_t z = vdupq_n_f32(0);
        for (size_t col = 0; col < S; col++) {
            uint16_t e[4];
            vst1_u16(e, enc4(vsubq_f32(vld1q_f32(pa + 4 * col), peak)));
            for (int r = 0; r < 4; r++) e[r] = c->table[e[r]];
            float32x4_t ev = dec4(vld1_u16(e));
            vst1q_f32(pa + 4 * col, ev);
            z = vaddq_f32(z, ev);
        }
        float inv[4], top[4];
        vst1q_f32(inv, vdivq_f32(vdupq_n_f32(1), z));
        vst1q_f32(top, peak);
        for (size_t p = 0; p < vp; p++) {
            size_t d0 = p * 16, nc = min_size(16, Dv - d0);
            gemm4x16(S, pa, vpk + p * 16 * S, otile, true);
            for (size_t r = 0; r < mr; r++) {
                float *o = otile + r * 16;
                for (size_t col = 0; col < nc; col++)
                    o[col] = top[r] == -INFINITY ? 0 : o[col] * inv[r];
                store_row(out, (h * T + i0 + r) * Dv, d0, nc, o, NULL, NULL);
            }
        }
    }
}

static const char *attention(const kernel_call *c) {
    if (!c->table) return reference(c); // float32 attention uses libm exp
    const tensor *q = c->in[0], *k = c->in[1], *v = c->in[2];
    size_t H = q->dim[1], T = q->dim[2], D = q->dim[3], Hkv = k->dim[1], S = k->dim[2];
    size_t Dv = v->dim[3], sp = (S + 15) / 16, vp = (Dv + 15) / 16, tiles = (T + 3) / 4;
    // Pack K as [D][16] key panels and V as [S][16] column panels, once per KV head.
    size_t kf, vf, head, packed, per, scratch, total;
    if (!velta_mul_size(sp * 16, D, &kf) || !velta_mul_size(vp * 16, S, &vf) ||
        !velta_add_size(kf, vf, &head) || !velta_mul_size(head, Hkv, &packed) ||
        !velta_add_size(D * 4, sp * 64 + 128, &per))
        return "Out of memory";
    double work = (double)H * (double)T * (double)S * (double)(D + Dv);
    int run = c->threads > 1 && work >= 32768 ? c->threads : 1;
    if (!velta_mul_size(per, (size_t)run, &scratch) || !velta_add_size(packed, scratch, &total))
        return "Out of memory";
    float *ws = velta_reserve_floats(c->aux, total);
    if (!ws) return "Out of memory";
    neon_attn_job job = {c, ws, H, T, D, Hkv, S, Dv, sp, vp, tiles, kf, head, packed, per};
    velta_parallel_for(run, Hkv * (sp + vp), neon_attn_pack_work, &job);
    velta_parallel_for(run, H * tiles, neon_attn_run_work, &job);
    return NULL;
}

#ifndef VELTA_ARM64_FAST
// ---------------------------------------------------------------------------
// Elementwise: RELU, RELU6 and NEG in vectors, table lookups, ADD and MUL
// ---------------------------------------------------------------------------

static void neon_lut_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const tensor *x = c->in[0];
    uint16_t *dst = (uint16_t *)c->out->data;
    const uint16_t *table = c->table;
    for (size_t i = start; i < end; i++)
        dst[i] = table[x->type == BF16 ? ((const uint16_t *)x->data)[i]
                                       : velta_encode(((const float *)x->data)[i])];
}

static void neon_unary_vec_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const tensor *x = c->in[0];
    tensor *y = c->out;
    operation op = c->s->op;
    const float32x4_t zero = vdupq_n_f32(0), six = vdupq_n_f32(6);
    for (size_t b = start; b < end; b++) {
        float32x4_t v = load4(x, 4 * b);
        if (op == NEG)
            v = vnegq_f32(v);
        else
            v = vbslq_f32(vcltq_f32(v, zero), zero, v);
        if (op == RELU6) v = vbslq_f32(vcgtq_f32(v, six), six, v);
        store4(y, 4 * b, v);
    }
}

static const char *unary(const kernel_call *c) {
    const tensor *x = c->in[0];
    tensor *y = c->out;
    operation op = c->s->op;
    size_t n = y->count, blocks = n / 4;
    int run = c->threads > 1 && n >= 65536 ? c->threads : 1;
    if (op != RELU && op != RELU6 && op != NEG) {
        if (!c->table) return reference(c); // float32 transcendentals use libm
        velta_parallel_for(run, n, neon_lut_work, (void *)c);
        return NULL;
    }
    // ReLU keeps -0 since -0 < 0 is false, and NaN stays NaN (rule 6).
    velta_parallel_for(run, blocks, neon_unary_vec_work, (void *)c);
    for (size_t i = blocks * 4; i < n; i++) {
        float v = velta_readf(x, i);
        v = op == NEG ? -v : v < 0 ? 0 : op == RELU6 && v > 6 ? 6 : v;
        velta_writef(y, i, v);
    }
    return NULL;
}

typedef struct {
    const kernel_call *c;
    size_t L, sa, sb;
    bool add;
} neon_binary_job;

static void neon_binary_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const neon_binary_job *j = (const neon_binary_job *)arg;
    const kernel_call *c = j->c;
    const tensor *a = c->in[0], *b = c->in[1];
    tensor *y = c->out;
    size_t L = j->L, sa = j->sa, sb = j->sb;
    bool add = j->add;
    for (size_t r = start; r < end; r++) {
        size_t oa = velta_broadcast_index(a, y, r * L), ob = velta_broadcast_index(b, y, r * L),
               i = 0;
        float32x4_t ca = vdupq_n_f32(velta_readf(a, oa)), cb = vdupq_n_f32(velta_readf(b, ob));
        for (; i + 4 <= L; i += 4) {
            float32x4_t u = sa ? load4(a, oa + i) : ca, v = sb ? load4(b, ob + i) : cb;
            store4(y, r * L + i, add ? vaddq_f32(u, v) : vmulq_f32(u, v));
        }
        for (; i < L; i++) {
            float u = velta_readf(a, oa + sa * i), v = velta_readf(b, ob + sb * i);
            velta_writef(y, r * L + i, add ? u + v : u * v);
        }
    }
}

// Broadcasting ADD and MUL over rows of the output's last dimension. An operand's last
// dimension is either the full row or 1.
static const char *binary(const kernel_call *c) {
    const tensor *a = c->in[0], *b = c->in[1];
    tensor *y = c->out;
    if (!y->count) return NULL;
    bool add = c->s->op == ADD;
    size_t L = y->rank ? y->dim[y->rank - 1] : 1, rows = y->count / L;
    int run = c->threads > 1 && y->count >= 65536 ? c->threads : 1;
    size_t sa = a->rank && a->dim[a->rank - 1] == L, sb = b->rank && b->dim[b->rank - 1] == L;
    neon_binary_job job = {c, L, sa, sb, add};
    velta_parallel_for(run, rows, neon_binary_work, &job);
    return NULL;
}
#endif

#ifdef VELTA_ARM64_FAST
const char *velta_arm64_fast_linear(const kernel_call *c) { return linear(c); }
const char *velta_arm64_fast_conv(const kernel_call *c) { return conv(c); }
#endif

void REGISTER(velta_kernels *out, velta_arithmetic arithmetic) {
    (void)arithmetic;
    out->run[LINEAR] = linear;
    out->run[CONV] = conv;
    out->run[DEPTHWISE] = windows;
    out->run[ATTENTION] = attention;
    out->run[LAYERNORM] = reduce;
    out->run[RMSNORM] = reduce;
#ifndef VELTA_ARM64_FAST
    out->encode = encode_array;
    out->run[POOL] = windows;
    out->run[GLOBAL_AVG] = reduce;
    for (operation op = RELU; op <= GELU_TANH; op++) out->run[op] = unary;
    out->run[NEG] = unary;
    out->run[ADD] = binary;
    out->run[MUL] = binary;
#endif
}
