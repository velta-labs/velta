// Fast-mode AVX-VNNI (u8 x s8) kernels for x86_64.
//
// Compiled as an isolated translation unit with -mavx2 -mfma -mavxvnni so
// pre-VNNI CPUs never execute VNNI instructions unless CPUID leaf 7 subleaf 1
// EAX bit 4 is set (and VELTA_VNNI != 0).
//
// Algorithm: per-group G=64 asymmetric affine u8 dynamic activation quantization
// with integer zero-point zp in [0..255] (x ~= s * (q_u8 - zp), exact zero
// preservation) + on-the-fly 4x16 VNNI B-packing + exact int32 (dot - zp*wsum)
// correction. Zero extra persistent RAM.

#define VELTA_X86_FAST
#include "common.h"
#include <stddef.h>

#define VNNI_G 64u
#define VNNI_KC 512u
#define VNNI_KC_GROUPS (VNNI_KC / VNNI_G)
#define VNNI_MC_MAX 204u
#define VNNI_NP_MAX 8u

// Threshold bypass for tests exercising odd/tiny shapes on the VNNI path.
static inline int vnni_force(void) {
    const char *env = getenv("VELTA_VNNI");
    return env && ((env[0] == '2' && env[1] == '\0') || !strcmp(env, "force"));
}

static inline float vnni_hmin256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_min_ps(lo, hi);
    m = _mm_min_ps(m, _mm_movehl_ps(m, m));
    m = _mm_min_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

static inline float vnni_hmax256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 m = _mm_max_ps(lo, hi);
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}

// ---------------------------------------------------------------------------
// Per-group G=64 asymmetric affine u8 activation quantization with exact zero
// Returns 1 on success, 0 if any element is NaN/Inf/|x|>=1e30 or span<1e-25.
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) int
vnni_affine_params(float xmin, float xmax, float *out_sc, float *out_inv_sc, int32_t *out_zp) {
    float lo = xmin < 0.0f ? xmin : 0.0f;
    float hi = xmax > 0.0f ? xmax : 0.0f;
    float span = hi - lo;
    if (__builtin_expect(span < 1e-25f, 0)) return 0;
    int32_t zp;
    float sc, inv_sc;
    if (lo == 0.0f) {
        zp = 0;
        sc = hi * (1.0f / 255.0f);
        inv_sc = 255.0f / hi;
    } else if (hi == 0.0f) {
        zp = 255;
        sc = (-lo) * (1.0f / 255.0f);
        inv_sc = 255.0f / (-lo);
    } else {
        int32_t zpi = _mm_cvtss_si32(_mm_set_ss((-lo) * (255.0f / span)));
        if (zpi < 1) zpi = 1;
        if (zpi > 254) zpi = 254;
        zp = zpi;
        float sc_lo = (-lo) / (float)zp;
        float sc_hi = hi / (float)(255 - zp);
        sc = sc_lo > sc_hi ? sc_lo : sc_hi;
        inv_sc = 1.0f / sc;
    }
    *out_sc = sc;
    *out_inv_sc = inv_sc;
    *out_zp = zp;
    return 1;
}

static inline void vnni_zero_quant_row(size_t n_full, size_t rem, uint8_t *q_dst, float *sc_dst,
                                       int32_t *zp_dst) {
    size_t ng = n_full + (rem ? 1u : 0u);
    size_t q_bytes = n_full * VNNI_G + ((rem + 3u) & ~(size_t)3u);
    memset(q_dst, 0, q_bytes);
    memset(sc_dst, 0, ng * sizeof(float));
    memset(zp_dst, 0, ng * sizeof(int32_t));
}

static inline __attribute__((always_inline)) int
vnni_quant_vecs64(__m256 v0, __m256 v1, __m256 v2, __m256 v3, __m256 v4, __m256 v5, __m256 v6,
                  __m256 v7, uint8_t * restrict q_dst, float *out_sc, int32_t *out_zp) {
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 lim = _mm256_set1_ps(1e30f);
    // Ordered < returns false for NaN, +-Inf, and |v| >= 1e30.
    __m256 ok0 = _mm256_and_ps(_mm256_cmp_ps(_mm256_and_ps(v0, abs_m), lim, _CMP_LT_OQ),
                               _mm256_cmp_ps(_mm256_and_ps(v1, abs_m), lim, _CMP_LT_OQ));
    __m256 ok1 = _mm256_and_ps(_mm256_cmp_ps(_mm256_and_ps(v2, abs_m), lim, _CMP_LT_OQ),
                               _mm256_cmp_ps(_mm256_and_ps(v3, abs_m), lim, _CMP_LT_OQ));
    __m256 ok2 = _mm256_and_ps(_mm256_cmp_ps(_mm256_and_ps(v4, abs_m), lim, _CMP_LT_OQ),
                               _mm256_cmp_ps(_mm256_and_ps(v5, abs_m), lim, _CMP_LT_OQ));
    __m256 ok3 = _mm256_and_ps(_mm256_cmp_ps(_mm256_and_ps(v6, abs_m), lim, _CMP_LT_OQ),
                               _mm256_cmp_ps(_mm256_and_ps(v7, abs_m), lim, _CMP_LT_OQ));
    __m256 ok = _mm256_and_ps(_mm256_and_ps(ok0, ok1), _mm256_and_ps(ok2, ok3));
    if (__builtin_expect(_mm256_movemask_ps(ok) != 0xff, 0)) return 0;

    __m256 mn0 = _mm256_min_ps(_mm256_min_ps(v0, v1), _mm256_min_ps(v2, v3));
    __m256 mn1 = _mm256_min_ps(_mm256_min_ps(v4, v5), _mm256_min_ps(v6, v7));
    __m256 mx0 = _mm256_max_ps(_mm256_max_ps(v0, v1), _mm256_max_ps(v2, v3));
    __m256 mx1 = _mm256_max_ps(_mm256_max_ps(v4, v5), _mm256_max_ps(v6, v7));
    float xmin = vnni_hmin256_ps(_mm256_min_ps(mn0, mn1));
    float xmax = vnni_hmax256_ps(_mm256_max_ps(mx0, mx1));

    if (__builtin_expect(xmin == xmax, 0)) {
        *out_zp = 0;
        if (xmin == 0.0f) {
            *out_sc = 0.0f;
            __m256i z = _mm256_setzero_si256();
            _mm256_storeu_si256((__m256i *)(q_dst + 0), z);
            _mm256_storeu_si256((__m256i *)(q_dst + 32), z);
        } else {
            *out_sc = xmin;
            __m256i o = _mm256_set1_epi8(1);
            _mm256_storeu_si256((__m256i *)(q_dst + 0), o);
            _mm256_storeu_si256((__m256i *)(q_dst + 32), o);
        }
        return 1;
    }

    int32_t zp;
    float sc, inv_sc;
    if (!vnni_affine_params(xmin, xmax, &sc, &inv_sc, &zp)) return 0;
    *out_sc = sc;
    *out_zp = zp;

    __m256 vinv = _mm256_set1_ps(inv_sc);
    __m256i vzp = _mm256_set1_epi32(zp);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);

    __m256i q0 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v0, vinv)), vzp);
    __m256i q1 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v1, vinv)), vzp);
    __m256i q2 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v2, vinv)), vzp);
    __m256i q3 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v3, vinv)), vzp);
    __m256i p01 = _mm256_packus_epi32(q0, q1);
    __m256i p23 = _mm256_packus_epi32(q2, q3);
    __m256i b0 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p01, p23), perm);
    _mm256_storeu_si256((__m256i *)(q_dst + 0), b0);

    __m256i q4 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v4, vinv)), vzp);
    __m256i q5 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v5, vinv)), vzp);
    __m256i q6 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v6, vinv)), vzp);
    __m256i q7 = _mm256_add_epi32(_mm256_cvtps_epi32(_mm256_mul_ps(v7, vinv)), vzp);
    __m256i p45 = _mm256_packus_epi32(q4, q5);
    __m256i p67 = _mm256_packus_epi32(q6, q7);
    __m256i b1 = _mm256_permutevar8x32_epi32(_mm256_packus_epi16(p45, p67), perm);
    _mm256_storeu_si256((__m256i *)(q_dst + 32), b1);
    return 1;
}

static inline int vnni_quant_group_tail_f32(const float * restrict src, size_t glen,
                                            uint8_t * restrict q_dst, float *out_sc,
                                            int32_t *out_zp) {
    float xmin = src[0], xmax = src[0];
    for (size_t k = 0; k < glen; k++) {
        float v = src[k];
        if (__builtin_expect(!(fabsf(v) < 1e30f), 0)) return 0;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    size_t k4_bytes = (glen + 3u) & ~(size_t)3u;
    if (xmin == xmax) {
        *out_zp = 0;
        if (xmin == 0.0f) {
            *out_sc = 0.0f;
            memset(q_dst, 0, k4_bytes);
        } else {
            *out_sc = xmin;
            memset(q_dst, 1, glen);
            for (size_t k = glen; k < k4_bytes; k++) q_dst[k] = 0;
        }
        return 1;
    }
    int32_t zp;
    float sc, inv_sc;
    if (!vnni_affine_params(xmin, xmax, &sc, &inv_sc, &zp)) return 0;
    *out_sc = sc;
    *out_zp = zp;

    for (size_t k = 0; k < glen; k++) {
        int32_t q = _mm_cvtss_si32(_mm_set_ss(src[k] * inv_sc)) + zp;
        if (q < 0) q = 0;
        if (q > 255) q = 255;
        q_dst[k] = (uint8_t)q;
    }
    for (size_t k = glen; k < k4_bytes; k++) q_dst[k] = 0;
    return 1;
}

static int vnni_quant_row_slice_tensor(const tensor *x, size_t base_off, size_t kc,
                                       uint8_t * restrict q_dst, float * restrict sc_dst,
                                       int32_t * restrict zp_dst) {
    size_t n_full = kc / VNNI_G;
    size_t rem = kc - n_full * VNNI_G;
    if (x->type == BF16) {
        const uint16_t *src = (const uint16_t *)x->data + base_off;
        for (size_t g = 0; g < n_full; g++) {
            const uint16_t *p = src + g * VNNI_G;
            __m256 v0 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 0)));
            __m256 v1 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 8)));
            __m256 v2 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 16)));
            __m256 v3 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 24)));
            __m256 v4 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 32)));
            __m256 v5 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 40)));
            __m256 v6 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 48)));
            __m256 v7 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + 56)));
            if (!vnni_quant_vecs64(v0, v1, v2, v3, v4, v5, v6, v7, q_dst + g * VNNI_G, sc_dst + g,
                                   zp_dst + g))
                goto bad;
        }
        if (rem) {
            float tmp[VNNI_G];
            const uint16_t *p = src + n_full * VNNI_G;
            for (size_t k = 0; k < rem; k++) tmp[k] = velta_decode(p[k]);
            if (!vnni_quant_group_tail_f32(tmp, rem, q_dst + n_full * VNNI_G, sc_dst + n_full,
                                           zp_dst + n_full))
                goto bad;
        }
        return 1;
    }
    const float *src = (const float *)x->data + base_off;
    for (size_t g = 0; g < n_full; g++) {
        const float *p = src + g * VNNI_G;
        __m256 v0 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 0)));
        __m256 v1 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 8)));
        __m256 v2 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 16)));
        __m256 v3 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 24)));
        __m256 v4 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 32)));
        __m256 v5 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 40)));
        __m256 v6 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 48)));
        __m256 v7 = x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(p + 56)));
        if (!vnni_quant_vecs64(v0, v1, v2, v3, v4, v5, v6, v7, q_dst + g * VNNI_G, sc_dst + g,
                               zp_dst + g))
            goto bad;
    }
    if (rem) {
        float tmp[VNNI_G];
        const float *p = src + n_full * VNNI_G;
        for (size_t k = 0; k < rem; k++) tmp[k] = velta_decode(velta_encode(p[k]));
        if (!vnni_quant_group_tail_f32(tmp, rem, q_dst + n_full * VNNI_G, sc_dst + n_full,
                                       zp_dst + n_full))
            goto bad;
    }
    return 1;
bad:
    vnni_zero_quant_row(n_full, rem, q_dst, sc_dst, zp_dst);
    return 0;
}

static int vnni_quant_row_f32(const float * restrict src, size_t kc, uint8_t * restrict q_dst,
                              float * restrict sc_dst, int32_t * restrict zp_dst) {
    size_t n_full = kc / VNNI_G;
    size_t rem = kc - n_full * VNNI_G;
    for (size_t g = 0; g < n_full; g++) {
        const float *p = src + g * VNNI_G;
        __m256 v0 = _mm256_loadu_ps(p + 0);
        __m256 v1 = _mm256_loadu_ps(p + 8);
        __m256 v2 = _mm256_loadu_ps(p + 16);
        __m256 v3 = _mm256_loadu_ps(p + 24);
        __m256 v4 = _mm256_loadu_ps(p + 32);
        __m256 v5 = _mm256_loadu_ps(p + 40);
        __m256 v6 = _mm256_loadu_ps(p + 48);
        __m256 v7 = _mm256_loadu_ps(p + 56);
        if (!vnni_quant_vecs64(v0, v1, v2, v3, v4, v5, v6, v7, q_dst + g * VNNI_G, sc_dst + g,
                               zp_dst + g))
            goto bad;
    }
    if (rem) {
        if (!vnni_quant_group_tail_f32(src + n_full * VNNI_G, rem, q_dst + n_full * VNNI_G,
                                       sc_dst + n_full, zp_dst + n_full))
            goto bad;
    }
    return 1;
bad:
    vnni_zero_quant_row(n_full, rem, q_dst, sc_dst, zp_dst);
    return 0;
}

// ---------------------------------------------------------------------------
// On-the-fly 4x16 VNNI B-packing + per-group int8 weight sum (wsum)
// Layout per group g: dst + g * 1024, each k4 step is 64 bytes (16 rows x 4B).
// ---------------------------------------------------------------------------

static inline __attribute__((always_inline)) void
vnni_pack_8x32_b(const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3,
                 const int8_t *w4, const int8_t *w5, const int8_t *w6, const int8_t *w7,
                 int8_t * restrict dst, __m256i *wsum, __m256i ones) {
    __m256i r0 = _mm256_loadu_si256((const __m256i *)w0);
    __m256i r1 = _mm256_loadu_si256((const __m256i *)w1);
    __m256i r2 = _mm256_loadu_si256((const __m256i *)w2);
    __m256i r3 = _mm256_loadu_si256((const __m256i *)w3);
    __m256i r4 = _mm256_loadu_si256((const __m256i *)w4);
    __m256i r5 = _mm256_loadu_si256((const __m256i *)w5);
    __m256i r6 = _mm256_loadu_si256((const __m256i *)w6);
    __m256i r7 = _mm256_loadu_si256((const __m256i *)w7);

    __m256i t0 = _mm256_unpacklo_epi32(r0, r1), t1 = _mm256_unpackhi_epi32(r0, r1);
    __m256i t2 = _mm256_unpacklo_epi32(r2, r3), t3 = _mm256_unpackhi_epi32(r2, r3);
    __m256i t4 = _mm256_unpacklo_epi32(r4, r5), t5 = _mm256_unpackhi_epi32(r4, r5);
    __m256i t6 = _mm256_unpacklo_epi32(r6, r7), t7 = _mm256_unpackhi_epi32(r6, r7);

    __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
    __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
    __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
    __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);

    __m256i c0 = _mm256_permute2x128_si256(u0, u4, 0x20);
    __m256i c1 = _mm256_permute2x128_si256(u1, u5, 0x20);
    __m256i c2 = _mm256_permute2x128_si256(u2, u6, 0x20);
    __m256i c3 = _mm256_permute2x128_si256(u3, u7, 0x20);
    __m256i c4 = _mm256_permute2x128_si256(u0, u4, 0x31);
    __m256i c5 = _mm256_permute2x128_si256(u1, u5, 0x31);
    __m256i c6 = _mm256_permute2x128_si256(u2, u6, 0x31);
    __m256i c7 = _mm256_permute2x128_si256(u3, u7, 0x31);

    _mm256_storeu_si256((__m256i *)(dst + 0 * 64), c0);
    _mm256_storeu_si256((__m256i *)(dst + 1 * 64), c1);
    _mm256_storeu_si256((__m256i *)(dst + 2 * 64), c2);
    _mm256_storeu_si256((__m256i *)(dst + 3 * 64), c3);
    _mm256_storeu_si256((__m256i *)(dst + 4 * 64), c4);
    _mm256_storeu_si256((__m256i *)(dst + 5 * 64), c5);
    _mm256_storeu_si256((__m256i *)(dst + 6 * 64), c6);
    _mm256_storeu_si256((__m256i *)(dst + 7 * 64), c7);

    __m256i ws = *wsum;
    ws = _mm256_dpbusd_epi32(ws, ones, c0);
    ws = _mm256_dpbusd_epi32(ws, ones, c1);
    ws = _mm256_dpbusd_epi32(ws, ones, c2);
    ws = _mm256_dpbusd_epi32(ws, ones, c3);
    ws = _mm256_dpbusd_epi32(ws, ones, c4);
    ws = _mm256_dpbusd_epi32(ws, ones, c5);
    ws = _mm256_dpbusd_epi32(ws, ones, c6);
    ws = _mm256_dpbusd_epi32(ws, ones, c7);
    *wsum = ws;
}

static inline void vnni_pack_b_group_scalar(const int8_t *base, size_t K, size_t nc, size_t goff,
                                            size_t glen, int8_t *gdst, int32_t *gws) {
    size_t k4 = (glen + 3u) / 4u;
    memset(gdst, 0, k4 * 64u);
    for (size_t j = 0; j < nc; j++) {
        const int8_t *row = base + j * K + goff;
        int32_t acc = 0;
        for (size_t k = 0; k < glen; k++) {
            int8_t v = row[k];
            acc += (int32_t)v;
            gdst[(k >> 2) * 64u + j * 4u + (k & 3u)] = v;
        }
        gws[j] = acc;
    }
    for (size_t j = nc; j < 16; j++) gws[j] = 0;
}

static void vnni_pack_b16_panel(const int8_t * restrict w, size_t K, size_t n0, size_t nc,
                                size_t k0, size_t kc, int8_t * restrict dst,
                                int32_t * restrict wsum) {
    size_t n_groups = (kc + VNNI_G - 1u) / VNNI_G;
    const __m256i ones = _mm256_set1_epi8(1);
    const int8_t *base = w + n0 * K + k0;

    if (nc == 16) {
        const int8_t *r0 = base + 0 * K, *r1 = base + 1 * K, *r2 = base + 2 * K, *r3 = base + 3 * K;
        const int8_t *r4 = base + 4 * K, *r5 = base + 5 * K, *r6 = base + 6 * K, *r7 = base + 7 * K;
        const int8_t *r8 = base + 8 * K, *r9 = base + 9 * K, *r10 = base + 10 * K,
                     *r11 = base + 11 * K;
        const int8_t *r12 = base + 12 * K, *r13 = base + 13 * K, *r14 = base + 14 * K,
                     *r15 = base + 15 * K;

        for (size_t g = 0; g < n_groups; g++) {
            size_t goff = g * VNNI_G;
            size_t glen = kc - goff < VNNI_G ? kc - goff : VNNI_G;
            int8_t *gdst = dst + g * 1024u;
            int32_t *gws = wsum + g * 16u;

            if (glen == VNNI_G) {
                if (g + 1 < n_groups) {
                    size_t poff = goff + VNNI_G;
                    _mm_prefetch((const char *)(r0 + poff), _MM_HINT_T0);
                    _mm_prefetch((const char *)(r4 + poff), _MM_HINT_T0);
                    _mm_prefetch((const char *)(r8 + poff), _MM_HINT_T0);
                    _mm_prefetch((const char *)(r12 + poff), _MM_HINT_T0);
                }
                __m256i ws0 = _mm256_setzero_si256(), ws1 = _mm256_setzero_si256();
                vnni_pack_8x32_b(r0 + goff, r1 + goff, r2 + goff, r3 + goff, r4 + goff, r5 + goff,
                                 r6 + goff, r7 + goff, gdst + 0, &ws0, ones);
                vnni_pack_8x32_b(r0 + goff + 32, r1 + goff + 32, r2 + goff + 32, r3 + goff + 32,
                                 r4 + goff + 32, r5 + goff + 32, r6 + goff + 32, r7 + goff + 32,
                                 gdst + 512, &ws0, ones);
                vnni_pack_8x32_b(r8 + goff, r9 + goff, r10 + goff, r11 + goff, r12 + goff,
                                 r13 + goff, r14 + goff, r15 + goff, gdst + 32, &ws1, ones);
                vnni_pack_8x32_b(r8 + goff + 32, r9 + goff + 32, r10 + goff + 32, r11 + goff + 32,
                                 r12 + goff + 32, r13 + goff + 32, r14 + goff + 32, r15 + goff + 32,
                                 gdst + 544, &ws1, ones);
                _mm256_storeu_si256((__m256i *)(gws + 0), ws0);
                _mm256_storeu_si256((__m256i *)(gws + 8), ws1);
                continue;
            }
            vnni_pack_b_group_scalar(base, K, 16, goff, glen, gdst, gws);
        }
        return;
    }

    for (size_t g = 0; g < n_groups; g++) {
        size_t goff = g * VNNI_G;
        size_t glen = kc - goff < VNNI_G ? kc - goff : VNNI_G;
        vnni_pack_b_group_scalar(base, K, nc, goff, glen, dst + g * 1024u, wsum + g * 16u);
    }
}

// ---------------------------------------------------------------------------
// Zero-spill 6x16 and mr<=3 VNNI microkernels ({vex} vpdpbusd)
// ---------------------------------------------------------------------------

typedef struct {
    const uint8_t *a[6]; // 0..47
    const int8_t *bp;    // 48
    size_t k4;           // 56
    const int32_t *ws;   // 64
    float *c;            // 72
    float sc[6];         // 80..103
    int32_t zp[6];       // 104..127
} vnni_6x16_ctx;

_Static_assert(offsetof(vnni_6x16_ctx, bp) == 48, "ctx.bp");
_Static_assert(offsetof(vnni_6x16_ctx, k4) == 56, "ctx.k4");
_Static_assert(offsetof(vnni_6x16_ctx, ws) == 64, "ctx.ws");
_Static_assert(offsetof(vnni_6x16_ctx, c) == 72, "ctx.c");
_Static_assert(offsetof(vnni_6x16_ctx, sc) == 80, "ctx.sc");
_Static_assert(offsetof(vnni_6x16_ctx, zp) == 104, "ctx.zp");

#if !defined(__SANITIZE_ADDRESS__)
#define VNNI_EPI_ACC(Y0, Y1, OFF_SC, OFF_ZP, OFF_C)       \
    "vpbroadcastd " #OFF_ZP "(%[ctx]),%%ymm14\n"          \
    "vpmulld %%ymm12,%%ymm14,%%ymm15\n"                   \
    "vpsubd %%ymm15,%%" #Y0 ",%%" #Y0 "\n"                \
    "vpmulld %%ymm13,%%ymm14,%%ymm15\n"                   \
    "vpsubd %%ymm15,%%" #Y1 ",%%" #Y1 "\n"                \
    "vcvtdq2ps %%" #Y0 ",%%" #Y0 "\n"                     \
    "vcvtdq2ps %%" #Y1 ",%%" #Y1 "\n"                     \
    "vbroadcastss " #OFF_SC "(%[ctx]),%%ymm15\n"          \
    "vfmadd213ps " #OFF_C "(%%rdx),%%ymm15,%%" #Y0 "\n"   \
    "vfmadd213ps " #OFF_C "+32(%%rdx),%%ymm15,%%" #Y1 "\n" \
    "vmovups %%" #Y0 "," #OFF_C "(%%rdx)\n"               \
    "vmovups %%" #Y1 "," #OFF_C "+32(%%rdx)\n"

static inline __attribute__((always_inline)) void vnni_dot_6x16_group(const vnni_6x16_ctx *ctx) {
    // 12 YMM int32 accumulators (ymm0..ymm11), b0=ymm12, b1=ymm13, av=ymm14, tmp=ymm15.
    // Zero callee-saved GPRs clobbered and zero stack spills in the hot k4 loop!
    __asm__ volatile(
        "vpxor %%ymm0,%%ymm0,%%ymm0\n"
        "vpxor %%ymm1,%%ymm1,%%ymm1\n"
        "vpxor %%ymm2,%%ymm2,%%ymm2\n"
        "vpxor %%ymm3,%%ymm3,%%ymm3\n"
        "vpxor %%ymm4,%%ymm4,%%ymm4\n"
        "vpxor %%ymm5,%%ymm5,%%ymm5\n"
        "vpxor %%ymm6,%%ymm6,%%ymm6\n"
        "vpxor %%ymm7,%%ymm7,%%ymm7\n"
        "vpxor %%ymm8,%%ymm8,%%ymm8\n"
        "vpxor %%ymm9,%%ymm9,%%ymm9\n"
        "vpxor %%ymm10,%%ymm10,%%ymm10\n"
        "vpxor %%ymm11,%%ymm11,%%ymm11\n"

        "movq 0(%[ctx]),%%r8\n"
        "movq 8(%[ctx]),%%r9\n"
        "movq 16(%[ctx]),%%r10\n"
        "movq 24(%[ctx]),%%r11\n"
        "movq 32(%[ctx]),%%rcx\n"
        "movq 40(%[ctx]),%%rdx\n"
        "movq 48(%[ctx]),%%rsi\n"
        "xorq %%rax,%%rax\n"

        ".p2align 4\n"
        "1:\n"
        "vmovdqu (%%rsi),%%ymm12\n"
        "vmovdqu 32(%%rsi),%%ymm13\n"

        "vpbroadcastd (%%r8,%%rax,4),%%ymm14\n"
        "%{vex%} vpdpbusd %%ymm12,%%ymm14,%%ymm0\n"
        "%{vex%} vpdpbusd %%ymm13,%%ymm14,%%ymm1\n"

        "vpbroadcastd (%%r9,%%rax,4),%%ymm14\n"
        "%{vex%} vpdpbusd %%ymm12,%%ymm14,%%ymm2\n"
        "%{vex%} vpdpbusd %%ymm13,%%ymm14,%%ymm3\n"

        "vpbroadcastd (%%r10,%%rax,4),%%ymm14\n"
        "%{vex%} vpdpbusd %%ymm12,%%ymm14,%%ymm4\n"
        "%{vex%} vpdpbusd %%ymm13,%%ymm14,%%ymm5\n"

        "vpbroadcastd (%%r11,%%rax,4),%%ymm14\n"
        "%{vex%} vpdpbusd %%ymm12,%%ymm14,%%ymm6\n"
        "%{vex%} vpdpbusd %%ymm13,%%ymm14,%%ymm7\n"

        "vpbroadcastd (%%rcx,%%rax,4),%%ymm14\n"
        "%{vex%} vpdpbusd %%ymm12,%%ymm14,%%ymm8\n"
        "%{vex%} vpdpbusd %%ymm13,%%ymm14,%%ymm9\n"

        "vpbroadcastd (%%rdx,%%rax,4),%%ymm14\n"
        "%{vex%} vpdpbusd %%ymm12,%%ymm14,%%ymm10\n"
        "%{vex%} vpdpbusd %%ymm13,%%ymm14,%%ymm11\n"

        "addq $64,%%rsi\n"
        "incq %%rax\n"
        "cmpq 56(%[ctx]),%%rax\n"
        "jb 1b\n"

        "movq 64(%[ctx]),%%rsi\n"
        "movq 72(%[ctx]),%%rdx\n"
        "vmovdqu (%%rsi),%%ymm12\n"
        "vmovdqu 32(%%rsi),%%ymm13\n"

        VNNI_EPI_ACC(ymm0, ymm1, 80, 104, 0)
        VNNI_EPI_ACC(ymm2, ymm3, 84, 108, 64)
        VNNI_EPI_ACC(ymm4, ymm5, 88, 112, 128)
        VNNI_EPI_ACC(ymm6, ymm7, 92, 116, 192)
        VNNI_EPI_ACC(ymm8, ymm9, 96, 120, 256)
        VNNI_EPI_ACC(ymm10, ymm11, 100, 124, 320)
        :
        : [ctx] "r"(ctx)
        : "rax", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "ymm0", "ymm1", "ymm2", "ymm3",
          "ymm4", "ymm5", "ymm6", "ymm7", "ymm8", "ymm9", "ymm10", "ymm11", "ymm12", "ymm13",
          "ymm14", "ymm15", "cc", "memory");
}
#undef VNNI_EPI_ACC
#else
static inline void vnni_dot_6x16_group(const vnni_6x16_ctx *ctx) {
    __m256i r00 = _mm256_setzero_si256(), r01 = _mm256_setzero_si256();
    __m256i r10 = _mm256_setzero_si256(), r11 = _mm256_setzero_si256();
    __m256i r20 = _mm256_setzero_si256(), r21 = _mm256_setzero_si256();
    __m256i r30 = _mm256_setzero_si256(), r31 = _mm256_setzero_si256();
    __m256i r40 = _mm256_setzero_si256(), r41 = _mm256_setzero_si256();
    __m256i r50 = _mm256_setzero_si256(), r51 = _mm256_setzero_si256();
    const int8_t *bp = ctx->bp;
    for (size_t k = 0; k < ctx->k4; k++, bp += 64) {
        __m256i b0 = _mm256_loadu_si256((const __m256i *)bp);
        __m256i b1 = _mm256_loadu_si256((const __m256i *)(bp + 32));
        __m256i av;
        int32_t w;
        memcpy(&w, ctx->a[0] + k * 4, 4);
        av = _mm256_set1_epi32(w);
        r00 = _mm256_dpbusd_epi32(r00, av, b0);
        r01 = _mm256_dpbusd_epi32(r01, av, b1);
        memcpy(&w, ctx->a[1] + k * 4, 4);
        av = _mm256_set1_epi32(w);
        r10 = _mm256_dpbusd_epi32(r10, av, b0);
        r11 = _mm256_dpbusd_epi32(r11, av, b1);
        memcpy(&w, ctx->a[2] + k * 4, 4);
        av = _mm256_set1_epi32(w);
        r20 = _mm256_dpbusd_epi32(r20, av, b0);
        r21 = _mm256_dpbusd_epi32(r21, av, b1);
        memcpy(&w, ctx->a[3] + k * 4, 4);
        av = _mm256_set1_epi32(w);
        r30 = _mm256_dpbusd_epi32(r30, av, b0);
        r31 = _mm256_dpbusd_epi32(r31, av, b1);
        memcpy(&w, ctx->a[4] + k * 4, 4);
        av = _mm256_set1_epi32(w);
        r40 = _mm256_dpbusd_epi32(r40, av, b0);
        r41 = _mm256_dpbusd_epi32(r41, av, b1);
        memcpy(&w, ctx->a[5] + k * 4, 4);
        av = _mm256_set1_epi32(w);
        r50 = _mm256_dpbusd_epi32(r50, av, b0);
        r51 = _mm256_dpbusd_epi32(r51, av, b1);
    }
    __m256i acc0[6] = {r00, r10, r20, r30, r40, r50};
    __m256i acc1[6] = {r01, r11, r21, r31, r41, r51};
    __m256i ws0 = _mm256_loadu_si256((const __m256i *)ctx->ws);
    __m256i ws1 = _mm256_loadu_si256((const __m256i *)(ctx->ws + 8));
    for (int r = 0; r < 6; r++) {
        __m256i vz = _mm256_set1_epi32(ctx->zp[r]);
        __m256i d0 = _mm256_sub_epi32(acc0[r], _mm256_mullo_epi32(vz, ws0));
        __m256i d1 = _mm256_sub_epi32(acc1[r], _mm256_mullo_epi32(vz, ws1));
        __m256 vs = _mm256_set1_ps(ctx->sc[r]);
        __m256 f0 = _mm256_fmadd_ps(vs, _mm256_cvtepi32_ps(d0), _mm256_loadu_ps(ctx->c + r * 16));
        __m256 f1 =
            _mm256_fmadd_ps(vs, _mm256_cvtepi32_ps(d1), _mm256_loadu_ps(ctx->c + r * 16 + 8));
        _mm256_storeu_ps(ctx->c + r * 16, f0);
        _mm256_storeu_ps(ctx->c + r * 16 + 8, f1);
    }
}
#endif

static void vnni_gemm_mr16_kc(size_t mr, size_t n_groups, size_t last_k4, const uint8_t *a_q,
                              size_t a_row_stride, const float *a_sc, const int32_t *a_zp,
                              size_t g_row_stride, const int8_t *b_pack, const int32_t *wsum,
                              float *c, int init_zero) {
    if (mr > 3) {
        if (init_zero) memset(c, 0, 6u * 16u * sizeof(float));
        vnni_6x16_ctx ctx;
        ctx.c = c;
        for (size_t g = 0; g < n_groups; g++) {
            for (size_t r = 0; r < mr; r++) {
                ctx.a[r] = a_q + r * a_row_stride + g * VNNI_G;
                ctx.sc[r] = a_sc[r * g_row_stride + g];
                ctx.zp[r] = a_zp[r * g_row_stride + g];
            }
            for (size_t r = mr; r < 6; r++) {
                ctx.a[r] = ctx.a[0];
                ctx.sc[r] = 0.0f;
                ctx.zp[r] = 0;
            }
            ctx.bp = b_pack + g * 1024u;
            ctx.k4 = (g + 1 == n_groups) ? last_k4 : 16u;
            ctx.ws = wsum + g * 16u;
            vnni_dot_6x16_group(&ctx);
        }
        return;
    }

    // mr in {1, 2, 3}: 6 accumulators fit effortlessly in YMM registers.
    __m256 f00, f01, f10, f11, f20, f21;
    if (init_zero) {
        f00 = f01 = f10 = f11 = f20 = f21 = _mm256_setzero_ps();
    } else {
        f00 = _mm256_loadu_ps(c + 0);
        f01 = _mm256_loadu_ps(c + 8);
        f10 = mr > 1 ? _mm256_loadu_ps(c + 16) : _mm256_setzero_ps();
        f11 = mr > 1 ? _mm256_loadu_ps(c + 24) : _mm256_setzero_ps();
        f20 = mr > 2 ? _mm256_loadu_ps(c + 32) : _mm256_setzero_ps();
        f21 = mr > 2 ? _mm256_loadu_ps(c + 40) : _mm256_setzero_ps();
    }

    for (size_t g = 0; g < n_groups; g++) {
        size_t k4 = (g + 1 == n_groups) ? last_k4 : 16u;
        const int8_t *bp = b_pack + g * 1024u;
        const uint8_t *a0 = a_q + g * VNNI_G;
        const uint8_t *a1 = mr > 1 ? a0 + a_row_stride : a0;
        const uint8_t *a2 = mr > 2 ? a0 + 2 * a_row_stride : a0;
        __m256i i00 = _mm256_setzero_si256(), i01 = _mm256_setzero_si256();
        __m256i i10 = _mm256_setzero_si256(), i11 = _mm256_setzero_si256();
        __m256i i20 = _mm256_setzero_si256(), i21 = _mm256_setzero_si256();
        for (size_t k = 0; k < k4; k++, bp += 64) {
            __m256i b0 = _mm256_loadu_si256((const __m256i *)bp);
            __m256i b1 = _mm256_loadu_si256((const __m256i *)(bp + 32));
            int32_t w;
            memcpy(&w, a0 + k * 4, 4);
            __m256i av = _mm256_set1_epi32(w);
            i00 = _mm256_dpbusd_epi32(i00, av, b0);
            i01 = _mm256_dpbusd_epi32(i01, av, b1);
            if (mr > 1) {
                memcpy(&w, a1 + k * 4, 4);
                av = _mm256_set1_epi32(w);
                i10 = _mm256_dpbusd_epi32(i10, av, b0);
                i11 = _mm256_dpbusd_epi32(i11, av, b1);
            }
            if (mr > 2) {
                memcpy(&w, a2 + k * 4, 4);
                av = _mm256_set1_epi32(w);
                i20 = _mm256_dpbusd_epi32(i20, av, b0);
                i21 = _mm256_dpbusd_epi32(i21, av, b1);
            }
        }
        __m256i ws0 = _mm256_loadu_si256((const __m256i *)(wsum + g * 16u));
        __m256i ws1 = _mm256_loadu_si256((const __m256i *)(wsum + g * 16u + 8u));
        __m256i vz = _mm256_set1_epi32(a_zp[g]);
        __m256 vs = _mm256_set1_ps(a_sc[g]);
        f00 = _mm256_fmadd_ps(
            vs, _mm256_cvtepi32_ps(_mm256_sub_epi32(i00, _mm256_mullo_epi32(vz, ws0))), f00);
        f01 = _mm256_fmadd_ps(
            vs, _mm256_cvtepi32_ps(_mm256_sub_epi32(i01, _mm256_mullo_epi32(vz, ws1))), f01);
        if (mr > 1) {
            vz = _mm256_set1_epi32(a_zp[g_row_stride + g]);
            vs = _mm256_set1_ps(a_sc[g_row_stride + g]);
            f10 = _mm256_fmadd_ps(
                vs, _mm256_cvtepi32_ps(_mm256_sub_epi32(i10, _mm256_mullo_epi32(vz, ws0))), f10);
            f11 = _mm256_fmadd_ps(
                vs, _mm256_cvtepi32_ps(_mm256_sub_epi32(i11, _mm256_mullo_epi32(vz, ws1))), f11);
        }
        if (mr > 2) {
            vz = _mm256_set1_epi32(a_zp[2 * g_row_stride + g]);
            vs = _mm256_set1_ps(a_sc[2 * g_row_stride + g]);
            f20 = _mm256_fmadd_ps(
                vs, _mm256_cvtepi32_ps(_mm256_sub_epi32(i20, _mm256_mullo_epi32(vz, ws0))), f20);
            f21 = _mm256_fmadd_ps(
                vs, _mm256_cvtepi32_ps(_mm256_sub_epi32(i21, _mm256_mullo_epi32(vz, ws1))), f21);
        }
    }

    _mm256_storeu_ps(c + 0, f00);
    _mm256_storeu_ps(c + 8, f01);
    if (mr > 1) {
        _mm256_storeu_ps(c + 16, f10);
        _mm256_storeu_ps(c + 24, f11);
    }
    if (mr > 2) {
        _mm256_storeu_ps(c + 32, f20);
        _mm256_storeu_ps(c + 40, f21);
    }
}

// ---------------------------------------------------------------------------
// Allocation-free ordered scalar fallbacks for non-finite / extreme / tiny rows
// ---------------------------------------------------------------------------

static void vnni_fallback_linear_row(const tensor *x, const int8_t *w, size_t row, size_t K,
                                     size_t n0, size_t nc, float *c_row) {
    size_t row_off = row * K;
    for (size_t j = 0; j < nc; j++) {
        const int8_t *wj = w + (n0 + j) * K;
        float sum = 0.0f;
        for (size_t k = 0; k < K; k++) sum += velta_readf(x, row_off + k) * (float)wj[k];
        c_row[j] = sum;
    }
}

static void vnni_fallback_conv_pixel(const kernel_call *c, size_t g, size_t pix, size_t n0,
                                     size_t nc, float *c_row) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    const tensor *y = c->out;
    size_t H = x->dim[2], W = x->dim[3], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1], sh = s->stride[0], sw = s->stride[1];
    size_t pt = s->padding[0], pl = s->padding[2];
    size_t c_in_g = w->dim[1];
    size_t K = c_in_g * kh * kw;
    size_t ic0 = g * c_in_g;
    size_t oy = pix / ow, ox = pix % ow;
    size_t top = oy * sh - pt, left = ox * sw - pl;
    const int8_t *wd = (const int8_t *)w->data;

    for (size_t j = 0; j < nc; j++) {
        const int8_t *wj = wd + (n0 + j) * K;
        float sum = 0.0f;
        size_t idx = 0;
        for (size_t ic = 0; ic < c_in_g; ic++) {
            size_t c_base = (ic0 + ic) * H;
            for (size_t kr = 0; kr < kh; kr++) {
                size_t ir = top + kr;
                if (ir < H) {
                    size_t r_off = (c_base + ir) * W;
                    for (size_t kq = 0; kq < kw; kq++, idx++) {
                        size_t col = left + kq;
                        float xv = col < W ? velta_readf(x, r_off + col) : 0.0f;
                        sum += xv * (float)wj[idx];
                    }
                } else {
                    // Preserve IEEE 0 * w = 0 (all int8 weights are finite).
                    idx += kw;
                }
            }
        }
        c_row[j] = sum;
    }
}

// ---------------------------------------------------------------------------
// LINEAR M=1: zero-pack 4-row vpdpbusd GEMV
// ---------------------------------------------------------------------------

typedef struct {
    const tensor *x;
    const int8_t *wd;
    const float *scale;
    const float *bias;
    tensor *y;
    const uint8_t *a_q;
    const float *a_sc;
    const int32_t *a_zp;
    size_t K, N, n_full, rem;
} vnni_linear_m1_job;

static void vnni_linear_m1_fallback_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const vnni_linear_m1_job *j = (const vnni_linear_m1_job *)arg;
    const tensor *x = j->x;
    const int8_t *wd = j->wd;
    const float *scale = j->scale, *bias = j->bias;
    tensor *y = j->y;
    size_t K = j->K;

    for (size_t n = start; n < end; n++) {
        float sum = 0.0f;
        vnni_fallback_linear_row(x, wd, 0, K, n, 1, &sum);
        if (scale) sum *= scale[n];
        if (bias) sum += bias[n];
        velta_writef(y, n, sum);
    }
}

static void vnni_linear_m1_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const vnni_linear_m1_job *j = (const vnni_linear_m1_job *)arg;
    const int8_t *wd = j->wd;
    const float *scale = j->scale, *bias = j->bias;
    tensor *y = j->y;
    const uint8_t *a_q = j->a_q;
    const float *a_sc = j->a_sc;
    const int32_t *a_zp = j->a_zp;
    size_t K = j->K, N = j->N, n_full = j->n_full, rem = j->rem;
    const __m256i ones = _mm256_set1_epi8(1);

    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 4u;
        size_t nr = N - n0 < 4u ? N - n0 : 4u;

        if (nr == 4) {
            const int8_t *w0 = wd + (n0 + 0) * K;
            const int8_t *w1 = wd + (n0 + 1) * K;
            const int8_t *w2 = wd + (n0 + 2) * K;
            const int8_t *w3 = wd + (n0 + 3) * K;
            __m128 acc4 = _mm_setzero_ps();

            for (size_t g = 0; g < n_full; g++) {
                size_t off = g * VNNI_G;
                __m256i a0 = _mm256_load_si256((const __m256i *)(a_q + off));
                __m256i a1 = _mm256_load_si256((const __m256i *)(a_q + off + 32));
                __m256i z = _mm256_setzero_si256();

                __m256i b00 = _mm256_loadu_si256((const __m256i *)(w0 + off));
                __m256i b01 = _mm256_loadu_si256((const __m256i *)(w0 + off + 32));
                __m256i d0 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, a0, b00), a1, b01);
                __m256i s0 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, ones, b00), ones, b01);

                __m256i b10 = _mm256_loadu_si256((const __m256i *)(w1 + off));
                __m256i b11 = _mm256_loadu_si256((const __m256i *)(w1 + off + 32));
                __m256i d1 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, a0, b10), a1, b11);
                __m256i s1 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, ones, b10), ones, b11);

                __m256i b20 = _mm256_loadu_si256((const __m256i *)(w2 + off));
                __m256i b21 = _mm256_loadu_si256((const __m256i *)(w2 + off + 32));
                __m256i d2 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, a0, b20), a1, b21);
                __m256i s2 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, ones, b20), ones, b21);

                __m256i b30 = _mm256_loadu_si256((const __m256i *)(w3 + off));
                __m256i b31 = _mm256_loadu_si256((const __m256i *)(w3 + off + 32));
                __m256i d3 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, a0, b30), a1, b31);
                __m256i s3 = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, ones, b30), ones, b31);

                __m256i hd = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
                __m256i hs = _mm256_hadd_epi32(_mm256_hadd_epi32(s0, s1), _mm256_hadd_epi32(s2, s3));
                __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(hd), _mm256_extracti128_si256(hd, 1));
                __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(hs), _mm256_extracti128_si256(hs, 1));
                __m128i diff4 = _mm_sub_epi32(d4, _mm_mullo_epi32(_mm_set1_epi32(a_zp[g]), s4));

                acc4 = _mm_fmadd_ps(_mm_set1_ps(a_sc[g]), _mm_cvtepi32_ps(diff4), acc4);
            }
            _Alignas(16) float out4[4];
            _mm_store_ps(out4, acc4);
            if (rem) {
                size_t off = n_full * VNNI_G;
                float sc = a_sc[n_full];
                int32_t zp = a_zp[n_full];
                const int8_t *ws[4] = {w0 + off, w1 + off, w2 + off, w3 + off};
                const uint8_t *aq = a_q + off;
                for (size_t r = 0; r < 4; r++) {
                    int32_t d = 0, s_acc = 0;
                    for (size_t k = 0; k < rem; k++) {
                        int32_t wv = (int32_t)ws[r][k];
                        d += (int32_t)aq[k] * wv;
                        s_acc += wv;
                    }
                    out4[r] += sc * (float)(d - zp * s_acc);
                }
            }
            for (size_t r = 0; r < 4; r++) {
                float v = out4[r];
                if (scale) v *= scale[n0 + r];
                if (bias) v += bias[n0 + r];
                velta_writef(y, n0 + r, v);
            }
        } else {
            for (size_t r = 0; r < nr; r++) {
                const int8_t *wr = wd + (n0 + r) * K;
                float sum = 0.0f;
                for (size_t g = 0; g < n_full; g++) {
                    size_t off = g * VNNI_G;
                    __m256i a0 = _mm256_load_si256((const __m256i *)(a_q + off));
                    __m256i a1 = _mm256_load_si256((const __m256i *)(a_q + off + 32));
                    __m256i b0 = _mm256_loadu_si256((const __m256i *)(wr + off));
                    __m256i b1 = _mm256_loadu_si256((const __m256i *)(wr + off + 32));
                    __m256i z = _mm256_setzero_si256();
                    __m256i d = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, a0, b0), a1, b1);
                    __m256i sv = _mm256_dpbusd_epi32(_mm256_dpbusd_epi32(z, ones, b0), ones, b1);
                    __m128i d4 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256(d, 1));
                    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(sv), _mm256_extracti128_si256(sv, 1));
                    d4 = _mm_hadd_epi32(d4, s4);
                    d4 = _mm_hadd_epi32(d4, d4);
                    int32_t d_tot = _mm_cvtsi128_si32(d4);
                    int32_t s_tot = _mm_extract_epi32(d4, 1);
                    sum += a_sc[g] * (float)(d_tot - a_zp[g] * s_tot);
                }
                if (rem) {
                    size_t off = n_full * VNNI_G;
                    int32_t d = 0, s_acc = 0;
                    for (size_t k = 0; k < rem; k++) {
                        int32_t wv = (int32_t)wr[off + k];
                        d += (int32_t)a_q[off + k] * wv;
                        s_acc += wv;
                    }
                    sum += a_sc[n_full] * (float)(d - a_zp[n_full] * s_acc);
                }
                if (scale) sum *= scale[n0 + r];
                if (bias) sum += bias[n0 + r];
                velta_writef(y, n0 + r, sum);
            }
        }
    }
}

static const char *vnni_linear_m1(const kernel_call *c, size_t K, size_t N) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    const int8_t *wd = (const int8_t *)w->data;
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    size_t n_groups = (K + VNNI_G - 1u) / VNNI_G;
    size_t n_full = K / VNNI_G;
    size_t rem = K - n_full * VNNI_G;
    size_t k_pad = n_groups * VNNI_G;

    _Alignas(64) uint8_t a_q_stack[4096];
    _Alignas(64) float a_sc_stack[64];
    _Alignas(64) int32_t a_zp_stack[64];
    uint8_t *a_q = a_q_stack;
    float *a_sc = a_sc_stack;
    int32_t *a_zp = a_zp_stack;

    if (k_pad > sizeof a_q_stack) {
        size_t q_bytes = (k_pad + 63u) & ~(size_t)63u;
        size_t f_bytes;
        size_t total;
        if (!velta_mul_size(n_groups, sizeof(float), &f_bytes)) return "Out of memory";
        if (f_bytes > SIZE_MAX - 63u) return "Out of memory";
        size_t f_pad = (f_bytes + 63u) & ~(size_t)63u;
        if (!velta_add_size(q_bytes, f_pad, &total) || !velta_add_size(total, f_pad, &total))
            return "Out of memory";
        uint8_t *buf = (uint8_t *)velta_reserve(c->aux, total);
        if (!buf) return "Out of memory";
        a_q = buf;
        a_sc = (float *)(buf + q_bytes);
        a_zp = (int32_t *)(buf + q_bytes + f_pad);
    }

    size_t work = N * K;
    int run_threads = (c->threads > 1 && work >= 32768u) ? c->threads : 1;
    vnni_linear_m1_job job = {x, wd, scale, bias, y, a_q, a_sc, a_zp, K, N, n_full, rem};

    if (__builtin_expect(!vnni_quant_row_slice_tensor(x, 0, K, a_q, a_sc, a_zp), 0)) {
        velta_parallel_for(run_threads, N, vnni_linear_m1_fallback_work, &job);
        return NULL;
    }

    size_t n_blocks = (N + 3u) / 4u;
    velta_parallel_for(run_threads, n_blocks, vnni_linear_m1_work, &job);
    return NULL;
}

// ---------------------------------------------------------------------------
// LINEAR (M >= 2): G=64 asymmetric u8 + on-the-fly 4x16 B-pack + KC=512
// ---------------------------------------------------------------------------

typedef struct {
    const tensor *x;
    const int8_t *wd;
    const float *scale;
    const float *bias;
    tensor *y;
    uint8_t *aux_mem;
    uint8_t *a_q_global;
    float *a_sc_global;
    int32_t *a_zp_global;
    uint8_t *row_bad_global;
    size_t M, N, K;
    size_t n_panels, m6_total, k_blocks, n_groups_total, k_pad;
    size_t m_blocks, n_chunks;
    size_t b_bytes, ws_wsum_bytes, c_bytes, ta_q_bytes, ta_f_bytes, t_bytes;
    int p_outer;
} vnni_linear_job;

static void vnni_linear_prequant_a_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const vnni_linear_job *j = (const vnni_linear_job *)arg;
    const tensor *x = j->x;
    uint8_t *a_q_global = j->a_q_global;
    float *a_sc_global = j->a_sc_global;
    int32_t *a_zp_global = j->a_zp_global;
    uint8_t *row_bad_global = j->row_bad_global;
    size_t K = j->K, k_pad = j->k_pad, n_groups_total = j->n_groups_total;

    for (size_t m = start; m < end; m++) {
        int ok = vnni_quant_row_slice_tensor(x, m * K, K, a_q_global + m * k_pad,
                                             a_sc_global + m * n_groups_total,
                                             a_zp_global + m * n_groups_total);
        row_bad_global[m] = (uint8_t)(!ok);
    }
}

static void vnni_linear_tasks_work(size_t start, size_t end, int tid, void *arg) {
    const vnni_linear_job *j = (const vnni_linear_job *)arg;
    const tensor *x = j->x;
    const int8_t *wd = j->wd;
    const float *scale = j->scale, *bias = j->bias;
    tensor *y = j->y;
    const uint8_t *a_q_global = j->a_q_global;
    const float *a_sc_global = j->a_sc_global;
    const int32_t *a_zp_global = j->a_zp_global;
    const uint8_t *row_bad_global = j->row_bad_global;
    size_t M = j->M, N = j->N, K = j->K;
    size_t n_panels = j->n_panels, m6_total = j->m6_total, k_blocks = j->k_blocks;
    size_t n_groups_total = j->n_groups_total, k_pad = j->k_pad;
    size_t m_blocks = j->m_blocks, n_chunks = j->n_chunks;
    int p_outer = j->p_outer;

    uint8_t *t_ws = j->aux_mem + (size_t)tid * j->t_bytes;
    int8_t *b_pack = (int8_t *)t_ws;
    int32_t *wsum = (int32_t *)(t_ws + j->b_bytes);
    float *c_acc = (float *)(t_ws + j->b_bytes + j->ws_wsum_bytes);
    uint8_t *ta_q = t_ws + j->b_bytes + j->ws_wsum_bytes + j->c_bytes;
    float *ta_sc = (float *)(ta_q + j->ta_q_bytes);
    int32_t *ta_zp = (int32_t *)(ta_q + j->ta_q_bytes + j->ta_f_bytes);
    uint8_t *ta_bad = ta_q + j->ta_q_bytes + 2u * j->ta_f_bytes;

    for (size_t task = start; task < end; task++) {
        size_t mb = task / n_chunks;
        size_t nc_i = task % n_chunks;
        size_t m6_start = (mb * m6_total) / m_blocks;
        size_t m6_end = ((mb + 1u) * m6_total) / m_blocks;
        size_t m0 = m6_start * 6u;
        size_t m1 = m6_end * 6u;
        if (m1 > M) m1 = M;
        if (m0 >= m1) continue;
        size_t mc = m1 - m0;
        size_t mc_pad = ((mc + 5u) / 6u) * 6u;

        size_t p0 = (nc_i * n_panels) / n_chunks;
        size_t p1 = ((nc_i + 1u) * n_panels) / n_chunks;
        size_t p_cnt = p1 - p0;
        if (!p_cnt) continue;

        if (p_outer) {
            for (size_t p = 0; p < p_cnt; p++) {
                size_t n0 = (p0 + p) * 16u;
                size_t nc = N - n0 < 16u ? N - n0 : 16u;
                for (size_t kb = 0; kb < k_blocks; kb++) {
                    size_t k0 = kb * VNNI_KC;
                    size_t kc = K - k0 < VNNI_KC ? K - k0 : VNNI_KC;
                    size_t ng_kc = (kc + VNNI_G - 1u) / VNNI_G;
                    size_t last_glen = kc - (ng_kc - 1u) * VNNI_G;
                    size_t last_k4 = (last_glen + 3u) / 4u;
                    size_t g0 = kb * VNNI_KC_GROUPS;

                    vnni_pack_b16_panel(wd, K, n0, nc, k0, kc, b_pack, wsum);
                    int init = (kb == 0);
                    for (size_t m = 0; m < mc; m += 6u) {
                        size_t mr = mc - m < 6u ? mc - m : 6u;
                        vnni_gemm_mr16_kc(
                            mr, ng_kc, last_k4, a_q_global + (m0 + m) * k_pad + k0, k_pad,
                            a_sc_global + (m0 + m) * n_groups_total + g0,
                            a_zp_global + (m0 + m) * n_groups_total + g0, n_groups_total,
                            b_pack, wsum, c_acc + m * 16u, init);
                    }
                }
                for (size_t m = 0; m < mc; m++) {
                    float *crow = c_acc + m * 16u;
                    if (__builtin_expect(row_bad_global[m0 + m], 0))
                        vnni_fallback_linear_row(x, wd, m0 + m, K, n0, nc, crow);
                    x86_store_linear_row(y, (m0 + m) * N, n0, nc, crow, scale, bias);
                }
            }
        } else {
            memset(ta_bad, 0, mc);
            for (size_t kb = 0; kb < k_blocks; kb++) {
                size_t k0 = kb * VNNI_KC;
                size_t kc = K - k0 < VNNI_KC ? K - k0 : VNNI_KC;
                size_t ng_kc = (kc + VNNI_G - 1u) / VNNI_G;
                size_t last_glen = kc - (ng_kc - 1u) * VNNI_G;
                size_t last_k4 = (last_glen + 3u) / 4u;
                for (size_t m = 0; m < mc; m++) {
                    int ok = vnni_quant_row_slice_tensor(
                        x, (m0 + m) * K + k0, kc, ta_q + m * VNNI_KC,
                        ta_sc + m * VNNI_KC_GROUPS, ta_zp + m * VNNI_KC_GROUPS);
                    if (!ok) ta_bad[m] = 1;
                }
                int init = (kb == 0);
                for (size_t p = 0; p < p_cnt; p++) {
                    size_t n0 = (p0 + p) * 16u;
                    size_t nc = N - n0 < 16u ? N - n0 : 16u;
                    vnni_pack_b16_panel(wd, K, n0, nc, k0, kc, b_pack, wsum);
                    float *c_panel = c_acc + p * mc_pad * 16u;
                    for (size_t m = 0; m < mc; m += 6u) {
                        size_t mr = mc - m < 6u ? mc - m : 6u;
                        vnni_gemm_mr16_kc(mr, ng_kc, last_k4, ta_q + m * VNNI_KC, VNNI_KC,
                                          ta_sc + m * VNNI_KC_GROUPS,
                                          ta_zp + m * VNNI_KC_GROUPS, VNNI_KC_GROUPS, b_pack,
                                          wsum, c_panel + m * 16u, init);
                    }
                }
            }
            for (size_t m = 0; m < mc; m++) {
                size_t row_off = (m0 + m) * N;
                int is_bad = ta_bad[m];
                for (size_t p = 0; p < p_cnt; p++) {
                    size_t n0 = (p0 + p) * 16u;
                    size_t nc = N - n0 < 16u ? N - n0 : 16u;
                    float *crow = c_acc + (p * mc_pad + m) * 16u;
                    if (__builtin_expect(is_bad, 0))
                        vnni_fallback_linear_row(x, wd, m0 + m, K, n0, nc, crow);
                    x86_store_linear_row(y, row_off, n0, nc, crow, scale, bias);
                }
            }
        }
    }
}

static const char *vnni_linear(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    if (w->type != Q8 || (x->type != BF16 && x->type != RETURN)) return velta_x86_fast_linear(c);
    size_t N = w->dim[0], K = w->dim[1];
    if (!y->count) return NULL;
    size_t M = y->count / N;
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    if (!K) {
        x86_empty_linear(y, M, N, scale, bias);
        return NULL;
    }

    int force = vnni_force();
    if (M == 1) {
        if (!force && (K < 64u || N * K < 16384u)) return velta_x86_fast_linear(c);
        return vnni_linear_m1(c, K, N);
    }

    size_t work = M * N * K;
    if (!force && (K < 16u || work < 8192u)) return velta_x86_fast_linear(c);

    const int8_t *wd = (const int8_t *)w->data;
    int threads = c->threads;
    size_t n_panels = (N + 15u) / 16u;
    size_t m6_total = (M + 5u) / 6u;
    size_t k_blocks = (K + VNNI_KC - 1u) / VNNI_KC;
    size_t n_groups_total = (K + VNNI_G - 1u) / VNNI_G;
    size_t k_pad;
    if (!velta_mul_size(n_groups_total, VNNI_G, &k_pad)) return "Out of memory";

    // Pre-quantize all A rows once when total quantized A <= 16 MiB (covers all standard models).
    size_t aq_bytes = 0, af_bytes = 0, ab_bytes = 0, a_global_bytes = 0;
    int prequant_a = 0;
    if (velta_mul_size(M, k_pad, &aq_bytes) &&
        velta_mul_size(M, n_groups_total, &af_bytes) &&
        velta_mul_size(af_bytes, sizeof(float), &af_bytes) &&
        aq_bytes <= SIZE_MAX - 63u && af_bytes <= SIZE_MAX - 63u && M <= SIZE_MAX - 63u) {
        aq_bytes = (aq_bytes + 63u) & ~(size_t)63u;
        af_bytes = (af_bytes + 63u) & ~(size_t)63u;
        ab_bytes = (M + 63u) & ~(size_t)63u;
        if (velta_add_size(aq_bytes, af_bytes, &a_global_bytes) &&
            velta_add_size(a_global_bytes, af_bytes, &a_global_bytes) &&
            velta_add_size(a_global_bytes, ab_bytes, &a_global_bytes) &&
            a_global_bytes <= 16u * 1024u * 1024u) {
            prequant_a = 1;
        }
    }

    // With prequant_a, p_outer uses only 1 L1-resident c_acc panel (13 KB) per thread.
    int p_outer = prequant_a;
    size_t max_p = p_outer ? n_panels : VNNI_NP_MAX;
    size_t m_blocks, n_chunks;
    x86_gemm_tile_grid(M, n_panels, threads, VNNI_MC_MAX, max_p, &m_blocks, &n_chunks);
    size_t total_tasks = m_blocks * n_chunks;
    int run_threads = (threads > 1 && work >= 65536u) ? threads : 1;

    // Per-thread workspace: b_pack (8 KB) + wsum (512 B) + c_acc (+ tiled A if !prequant_a).
    const size_t b_bytes = VNNI_KC_GROUPS * 1024u;
    const size_t ws_wsum_bytes = VNNI_KC_GROUPS * 16u * sizeof(int32_t);
    const size_t c_bytes =
        (((p_outer ? 1u : VNNI_NP_MAX) * VNNI_MC_MAX * 16u * sizeof(float)) + 63u) & ~(size_t)63u;
    const size_t ta_q_bytes = prequant_a ? 0u : ((VNNI_MC_MAX * VNNI_KC + 63u) & ~(size_t)63u);
    const size_t ta_f_bytes =
        prequant_a ? 0u : (((VNNI_MC_MAX * VNNI_KC_GROUPS * sizeof(float)) + 63u) & ~(size_t)63u);
    const size_t ta_bad_bytes = prequant_a ? 0u : ((VNNI_MC_MAX + 63u) & ~(size_t)63u);
    const size_t t_bytes =
        b_bytes + ws_wsum_bytes + c_bytes + ta_q_bytes + 2u * ta_f_bytes + ta_bad_bytes;

    size_t all_thread_bytes, total_aux_bytes;
    if (!velta_mul_size((size_t)run_threads, t_bytes, &all_thread_bytes) ||
        !velta_add_size(all_thread_bytes, prequant_a ? a_global_bytes : 0u, &total_aux_bytes))
        return "Out of memory";

    uint8_t *aux_mem = (uint8_t *)velta_reserve(c->aux, total_aux_bytes);
    if (!aux_mem) return "Out of memory";

    uint8_t *a_q_global = prequant_a ? (aux_mem + all_thread_bytes) : NULL;
    float *a_sc_global = prequant_a ? (float *)(a_q_global + aq_bytes) : NULL;
    int32_t *a_zp_global = prequant_a ? (int32_t *)(a_q_global + aq_bytes + af_bytes) : NULL;
    uint8_t *row_bad_global = prequant_a ? (a_q_global + aq_bytes + 2u * af_bytes) : NULL;

    vnni_linear_job job = {
        .x = x,
        .wd = wd,
        .scale = scale,
        .bias = bias,
        .y = y,
        .aux_mem = aux_mem,
        .a_q_global = a_q_global,
        .a_sc_global = a_sc_global,
        .a_zp_global = a_zp_global,
        .row_bad_global = row_bad_global,
        .M = M,
        .N = N,
        .K = K,
        .n_panels = n_panels,
        .m6_total = m6_total,
        .k_blocks = k_blocks,
        .n_groups_total = n_groups_total,
        .k_pad = k_pad,
        .m_blocks = m_blocks,
        .n_chunks = n_chunks,
        .b_bytes = b_bytes,
        .ws_wsum_bytes = ws_wsum_bytes,
        .c_bytes = c_bytes,
        .ta_q_bytes = ta_q_bytes,
        .ta_f_bytes = ta_f_bytes,
        .t_bytes = t_bytes,
        .p_outer = p_outer,
    };

    if (prequant_a) velta_parallel_for(run_threads, M, vnni_linear_prequant_a_work, &job);
    velta_parallel_for(run_threads, total_tasks, vnni_linear_tasks_work, &job);
    return NULL;
}

// ---------------------------------------------------------------------------
// CONV2D (im2col BF16 x Q8): G=64 asymmetric u8 + 4x16 VNNI B-pack + KC=512
// ---------------------------------------------------------------------------

// Transpose interleaved im2col [kc][6] -> row-major [mr][kc] and quantize into u8 groups.
static void vnni_transpose_quant_6rows(const float * restrict src_k6, size_t mr, size_t kc,
                                       uint8_t * restrict q_dst, float * restrict sc_dst,
                                       int32_t * restrict zp_dst, uint8_t * restrict bad_dst) {
    _Alignas(32) float rows[6][VNNI_KC + 8u];
    size_t k = 0;
    if (mr == 6) {
        for (; k + 8 <= kc; k += 8) {
            const float *p = src_k6 + k * 6u;
            __m256 r0 = _mm256_loadu_ps(p + 0);
            __m256 r1 = _mm256_loadu_ps(p + 6);
            __m256 r2 = _mm256_loadu_ps(p + 12);
            __m256 r3 = _mm256_loadu_ps(p + 18);
            __m256 r4 = _mm256_loadu_ps(p + 24);
            __m256 r5 = _mm256_loadu_ps(p + 30);
            __m256 r6 = _mm256_loadu_ps(p + 36);
            __m256 r7 = _mm256_loadu_ps(p + 42);
            x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
            _mm256_storeu_ps(rows[0] + k, r0);
            _mm256_storeu_ps(rows[1] + k, r1);
            _mm256_storeu_ps(rows[2] + k, r2);
            _mm256_storeu_ps(rows[3] + k, r3);
            _mm256_storeu_ps(rows[4] + k, r4);
            _mm256_storeu_ps(rows[5] + k, r5);
        }
        for (; k < kc; k++) {
            const float *p = src_k6 + k * 6u;
            rows[0][k] = p[0];
            rows[1][k] = p[1];
            rows[2][k] = p[2];
            rows[3][k] = p[3];
            rows[4][k] = p[4];
            rows[5][k] = p[5];
        }
    } else {
        for (; k < kc; k++) {
            const float *p = src_k6 + k * 6u;
            for (size_t r = 0; r < mr; r++) rows[r][k] = p[r];
        }
    }

    for (size_t r = 0; r < mr; r++) {
        int ok = vnni_quant_row_f32(rows[r], kc, q_dst + r * VNNI_KC,
                                    sc_dst + r * VNNI_KC_GROUPS, zp_dst + r * VNNI_KC_GROUPS);
        if (!ok) bad_dst[r] = 1;
    }
}

// Direct row-major im2col + G=64 u8 quantization for interior BF16 6-pixel blocks (zero transpose).
static int vnni_im2col_direct_bf16_6rows(const tensor *x, size_t ic0, size_t H, size_t W, size_t kh,
                                         size_t kw, size_t sh, size_t sw, size_t pt, size_t pl,
                                         size_t ow, size_t m0, size_t k0, size_t kc,
                                         uint8_t * restrict q_dst, float * restrict sc_dst,
                                         int32_t * restrict zp_dst, uint8_t * restrict bad_dst) {
    if (x->type != BF16) return 0;
    size_t oy[6], ox[6], top[6], left[6];
    for (size_t r = 0; r < 6; r++) {
        size_t pix = m0 + r;
        oy[r] = pix / ow;
        ox[r] = pix % ow;
        top[r] = oy[r] * sh - pt;
        left[r] = ox[r] * sw - pl;
        if (left[r] >= W || W - left[r] < kw) return 0;
        if (top[r] >= H || H - top[r] < kh) return 0;
    }

    const uint16_t *xd = (const uint16_t *)x->data;
    _Alignas(32) float rows[6][VNNI_KC + 8u];
    size_t khkw = kh * kw;
    size_t ic = k0 / khkw;
    size_t rem = k0 % khkw;
    size_t kr = rem / kw;
    size_t kq = rem % kw;

    int same_row_sw1_k3 = (sw == 1 && kw == 3 && oy[0] == oy[5] && W - left[0] >= 8u);
    int can_vec8 = (W - left[5] >= 8u && W - left[0] >= 8u);
    for (size_t r = 0; can_vec8 && r < 6; r++)
        if (W - left[r] < (kw > 8u ? kw : 8u)) can_vec8 = 0;

    size_t t = 0;
    while (t < kc) {
        size_t c_base = (ic0 + ic) * H;
        for (; kr < kh && t < kc; kr++, kq = 0) {
            if (same_row_sw1_k3 && kq == 0 && t + 3u <= kc) {
                size_t row_off = (c_base + top[0] + kr) * W + left[0];
                _Alignas(32) float tmp[8];
                _mm256_store_ps(tmp, x86_decode_avx2(_mm_loadu_si128((const __m128i *)(xd + row_off))));
                _mm_storeu_ps(rows[0] + t, _mm_loadu_ps(tmp + 0));
                _mm_storeu_ps(rows[1] + t, _mm_loadu_ps(tmp + 1));
                _mm_storeu_ps(rows[2] + t, _mm_loadu_ps(tmp + 2));
                _mm_storeu_ps(rows[3] + t, _mm_loadu_ps(tmp + 3));
                _mm_storeu_ps(rows[4] + t, _mm_loadu_ps(tmp + 4));
                rows[5][t + 0] = tmp[5];
                rows[5][t + 1] = tmp[6];
                rows[5][t + 2] = tmp[7];
                t += 3u;
                kq = 3u;
            } else if (kq == 0 && kw <= 8u && can_vec8 && t + kw <= kc) {
                for (size_t r = 0; r < 6; r++) {
                    const uint16_t *p = xd + (c_base + top[r] + kr) * W + left[r];
                    _mm256_storeu_ps(rows[r] + t,
                                     x86_decode_avx2(_mm_loadu_si128((const __m128i *)p)));
                }
                t += kw;
                kq = kw;
            } else {
                size_t step_w = kw - kq;
                if (step_w > kc - t) step_w = kc - t;
                for (size_t r = 0; r < 6; r++) {
                    const uint16_t *p = xd + (c_base + top[r] + kr) * W + left[r] + kq;
                    size_t j = 0;
                    for (; j + 8u <= step_w; j += 8u)
                        _mm256_storeu_ps(rows[r] + t + j,
                                         x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p + j))));
                    for (; j < step_w; j++) rows[r][t + j] = velta_decode(p[j]);
                }
                t += step_w;
                kq += step_w;
            }
        }
        ic++;
        kr = 0;
        kq = 0;
    }

    for (size_t r = 0; r < 6; r++) {
        int ok = vnni_quant_row_f32(rows[r], kc, q_dst + r * VNNI_KC,
                                    sc_dst + r * VNNI_KC_GROUPS, zp_dst + r * VNNI_KC_GROUPS);
        if (!ok) bad_dst[r] = 1;
    }
    return 1;
}

typedef struct {
    const kernel_call *c;
    const tensor *x;
    const int8_t *wd;
    const float *scale;
    const float *bias;
    tensor *y;
    uint8_t *aux_mem;
    int8_t *b_global;
    int32_t *ws_global;
    size_t H, W, ow;
    size_t kh, kw, sh, sw, pt, pl;
    size_t c_in_g, c_out_g, K, M;
    size_t n_panels, m_blocks, n_chunks, m6_total, k_blocks, n_groups_total;
    size_t b_panel_bytes;
    size_t aq_bytes, af_bytes, abad_bytes, b_local_bytes, ws_local_bytes, t_bytes;
    int prepack_b;
} vnni_conv_job;

static void vnni_conv_prepack_b_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const vnni_conv_job *j = (const vnni_conv_job *)arg;
    const int8_t *wd = j->wd;
    int8_t *b_global = j->b_global;
    int32_t *ws_global = j->ws_global;
    size_t k_blocks = j->k_blocks, n_panels = j->n_panels;
    size_t K = j->K, c_out_g = j->c_out_g;
    size_t b_panel_bytes = j->b_panel_bytes, n_groups_total = j->n_groups_total;

    for (size_t item = start; item < end; item++) {
        size_t gp = item / k_blocks;
        size_t kb = item % k_blocks;
        size_t g = gp / n_panels;
        size_t p = gp % n_panels;
        size_t k0 = kb * VNNI_KC;
        size_t kc = K - k0 < VNNI_KC ? K - k0 : VNNI_KC;
        size_t g0 = kb * VNNI_KC_GROUPS;
        size_t n0 = g * c_out_g + p * 16u;
        size_t oc_g_end = (g + 1u) * c_out_g;
        size_t nc = oc_g_end - n0 < 16u ? oc_g_end - n0 : 16u;
        vnni_pack_b16_panel(wd, K, n0, nc, k0, kc,
                            b_global + gp * b_panel_bytes + g0 * 1024u,
                            ws_global + (gp * n_groups_total + g0) * 16u);
    }
}

static void vnni_conv_im2col_tasks_work(size_t start, size_t end, int tid, void *arg) {
    const vnni_conv_job *j = (const vnni_conv_job *)arg;
    const kernel_call *c = j->c;
    const tensor *x = j->x;
    const int8_t *wd = j->wd;
    const float *scale = j->scale, *bias = j->bias;
    tensor *y = j->y;
    const int8_t *b_global = j->b_global;
    const int32_t *ws_global = j->ws_global;
    size_t H = j->H, W = j->W, ow = j->ow;
    size_t kh = j->kh, kw = j->kw, sh = j->sh, sw = j->sw, pt = j->pt, pl = j->pl;
    size_t c_in_g = j->c_in_g, c_out_g = j->c_out_g, K = j->K, M = j->M;
    size_t n_panels = j->n_panels, m_blocks = j->m_blocks, n_chunks = j->n_chunks;
    size_t m6_total = j->m6_total, k_blocks = j->k_blocks, n_groups_total = j->n_groups_total;
    size_t b_panel_bytes = j->b_panel_bytes;
    int prepack_b = j->prepack_b;

    uint8_t *t_ws = j->aux_mem + (size_t)tid * j->t_bytes;
    uint8_t *a_q = t_ws;
    float *a_sc = (float *)(t_ws + j->aq_bytes);
    int32_t *a_zp = (int32_t *)(t_ws + j->aq_bytes + j->af_bytes);
    uint8_t *row_bad = t_ws + j->aq_bytes + 2u * j->af_bytes;
    int8_t *b_pack = (int8_t *)(row_bad + j->abad_bytes);
    int32_t *wsum = (int32_t *)(b_pack + j->b_local_bytes);
    float *c_acc = (float *)((uint8_t *)wsum + j->ws_local_bytes);
    _Alignas(32) float im2col_buf[VNNI_KC * 6u + 8u];
    memset(im2col_buf + VNNI_KC * 6u, 0, 8u * sizeof(float));

    for (size_t task = start; task < end; task++) {
        size_t g = task / (m_blocks * n_chunks);
        size_t rem = task % (m_blocks * n_chunks);
        size_t mb = rem / n_chunks;
        size_t nc_i = rem % n_chunks;

        size_t m0 = (mb * m6_total) / m_blocks * 6u;
        size_t m1 = ((mb + 1u) * m6_total) / m_blocks * 6u;
        if (m1 > M) m1 = M;
        if (m0 >= m1) continue;
        size_t mc = m1 - m0;
        size_t mc_pad = ((mc + 5u) / 6u) * 6u;

        size_t p0 = (nc_i * n_panels) / n_chunks;
        size_t p1 = ((nc_i + 1u) * n_panels) / n_chunks;
        size_t p_cnt = p1 - p0;
        if (!p_cnt) continue;

        size_t ic0 = g * c_in_g;
        size_t oc_g_end = (g + 1u) * c_out_g;
        memset(row_bad, 0, mc);

        for (size_t kb = 0; kb < k_blocks; kb++) {
            size_t k0 = kb * VNNI_KC;
            size_t kc = K - k0 < VNNI_KC ? K - k0 : VNNI_KC;
            size_t ng_kc = (kc + VNNI_G - 1u) / VNNI_G;
            size_t last_glen = kc - (ng_kc - 1u) * VNNI_G;
            size_t last_k4 = (last_glen + 3u) / 4u;
            size_t g0 = kb * VNNI_KC_GROUPS;

            for (size_t m = 0; m < mc; m += 6u) {
                size_t mr = mc - m < 6u ? mc - m : 6u;
                if (mr == 6u &&
                    vnni_im2col_direct_bf16_6rows(
                        x, ic0, H, W, kh, kw, sh, sw, pt, pl, ow, m0 + m, k0, kc,
                        a_q + m * VNNI_KC, a_sc + m * VNNI_KC_GROUPS, a_zp + m * VNNI_KC_GROUPS,
                        row_bad + m))
                    continue;
                x86_pack_im2col_a6(x, ic0, H, W, kh, kw, sh, sw, pt, pl, ow, m0 + m, mr, k0, kc,
                                   im2col_buf);
                vnni_transpose_quant_6rows(im2col_buf, mr, kc, a_q + m * VNNI_KC,
                                           a_sc + m * VNNI_KC_GROUPS,
                                           a_zp + m * VNNI_KC_GROUPS, row_bad + m);
            }

            int init = (kb == 0);
            for (size_t p = 0; p < p_cnt; p++) {
                size_t n0 = g * c_out_g + (p0 + p) * 16u;
                size_t nc = oc_g_end - n0 < 16u ? oc_g_end - n0 : 16u;
                const int8_t *bp;
                const int32_t *ws;
                if (prepack_b) {
                    size_t gp = g * n_panels + p0 + p;
                    bp = b_global + gp * b_panel_bytes + g0 * 1024u;
                    ws = ws_global + (gp * n_groups_total + g0) * 16u;
                } else {
                    vnni_pack_b16_panel(wd, K, n0, nc, k0, kc, b_pack, wsum);
                    bp = b_pack;
                    ws = wsum;
                }
                float *c_panel = c_acc + p * mc_pad * 16u;
                for (size_t m = 0; m < mc; m += 6u) {
                    size_t mr = mc - m < 6u ? mc - m : 6u;
                    vnni_gemm_mr16_kc(mr, ng_kc, last_k4, a_q + m * VNNI_KC, VNNI_KC,
                                      a_sc + m * VNNI_KC_GROUPS, a_zp + m * VNNI_KC_GROUPS,
                                      VNNI_KC_GROUPS, bp, ws, c_panel + m * 16u, init);
                }
            }
        }

        int any_bad = 0;
        for (size_t m = 0; m < mc; m++) any_bad |= row_bad[m];
        for (size_t p = 0; p < p_cnt; p++) {
            size_t n0 = g * c_out_g + (p0 + p) * 16u;
            size_t nc = oc_g_end - n0 < 16u ? oc_g_end - n0 : 16u;
            float *c_panel = c_acc + p * mc_pad * 16u;
            if (__builtin_expect(any_bad, 0)) {
                for (size_t m = 0; m < mc; m++)
                    if (row_bad[m])
                        vnni_fallback_conv_pixel(c, g, m0 + m, n0, nc, c_panel + m * 16u);
            }
            x86_conv_store_c16(y, M, m0, mc, n0, nc, c_panel, scale, bias);
        }
    }
}

static const char *vnni_conv_im2col(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    size_t H = x->dim[2], W = x->dim[3], oh = y->dim[2], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1], sh = s->stride[0], sw = s->stride[1];
    size_t pt = s->padding[0], pl = s->padding[2];
    size_t c_out = y->dim[1], groups = s->groups;
    size_t c_in_g = w->dim[1], c_out_g = c_out / groups;
    size_t K = c_in_g * kh * kw;
    size_t M = oh * ow;
    if (!y->count) return NULL;
    if (!K) return velta_x86_fast_conv(c);

    size_t work = y->count * K;
    if (!vnni_force() && (K < 32u || work < 32768u)) return velta_x86_fast_conv(c);

    const int8_t *wd = (const int8_t *)w->data;
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    int threads = c->threads;
    size_t n_panels = (c_out_g + 15u) / 16u;
    size_t m_blocks, n_chunks;
    x86_gemm_tile_grid(M, n_panels, threads, VNNI_MC_MAX, VNNI_NP_MAX, &m_blocks, &n_chunks);
    size_t m6_total = (M + 5u) / 6u;
    size_t total_tasks = groups * m_blocks * n_chunks;
    size_t k_blocks = (K + VNNI_KC - 1u) / VNNI_KC;
    size_t n_groups_total = (K + VNNI_G - 1u) / VNNI_G;

    // Prepack B once in c->aux across all m_blocks when m_blocks > 1 and total packed B <= 4 MiB.
    size_t total_panels = 0, b_panel_bytes = 0, ws_panel_bytes = 0;
    size_t b_all_bytes = 0, ws_all_bytes = 0, b_global_bytes = 0;
    int prepack_b = 0;
    if (m_blocks > 1 && velta_mul_size(groups, n_panels, &total_panels) &&
        velta_mul_size(n_groups_total, 1024u, &b_panel_bytes) &&
        velta_mul_size(n_groups_total, 16u * sizeof(int32_t), &ws_panel_bytes) &&
        velta_mul_size(total_panels, b_panel_bytes, &b_all_bytes) &&
        velta_mul_size(total_panels, ws_panel_bytes, &ws_all_bytes) &&
        velta_add_size(b_all_bytes, ws_all_bytes, &b_global_bytes) &&
        b_global_bytes <= 4u * 1024u * 1024u) {
        prepack_b = 1;
    }

    const size_t aq_bytes = (VNNI_MC_MAX * VNNI_KC + 63u) & ~(size_t)63u;
    const size_t af_bytes = ((VNNI_MC_MAX * VNNI_KC_GROUPS * sizeof(float)) + 63u) & ~(size_t)63u;
    const size_t abad_bytes = (VNNI_MC_MAX + 63u) & ~(size_t)63u;
    const size_t b_local_bytes = prepack_b ? 0u : (VNNI_KC_GROUPS * 1024u);
    const size_t ws_local_bytes = prepack_b ? 0u : (VNNI_KC_GROUPS * 16u * sizeof(int32_t));
    const size_t c_bytes = ((VNNI_NP_MAX * VNNI_MC_MAX * 16u * sizeof(float)) + 63u) & ~(size_t)63u;
    const size_t t_bytes =
        aq_bytes + 2u * af_bytes + abad_bytes + b_local_bytes + ws_local_bytes + c_bytes;

    int run_threads = (threads > 1 && work >= 65536u) ? threads : 1;
    size_t all_thread_bytes, total_aux_bytes;
    if (!velta_mul_size((size_t)run_threads, t_bytes, &all_thread_bytes) ||
        !velta_add_size(all_thread_bytes, prepack_b ? b_global_bytes : 0u, &total_aux_bytes))
        return "Out of memory";

    uint8_t *aux_mem = (uint8_t *)velta_reserve(c->aux, total_aux_bytes);
    if (!aux_mem) return "Out of memory";

    int8_t *b_global = prepack_b ? (int8_t *)(aux_mem + all_thread_bytes) : NULL;
    int32_t *ws_global = prepack_b ? (int32_t *)(aux_mem + all_thread_bytes + b_all_bytes) : NULL;

    vnni_conv_job job = {
        .c = c,
        .x = x,
        .wd = wd,
        .scale = scale,
        .bias = bias,
        .y = y,
        .aux_mem = aux_mem,
        .b_global = b_global,
        .ws_global = ws_global,
        .H = H,
        .W = W,
        .ow = ow,
        .kh = kh,
        .kw = kw,
        .sh = sh,
        .sw = sw,
        .pt = pt,
        .pl = pl,
        .c_in_g = c_in_g,
        .c_out_g = c_out_g,
        .K = K,
        .M = M,
        .n_panels = n_panels,
        .m_blocks = m_blocks,
        .n_chunks = n_chunks,
        .m6_total = m6_total,
        .k_blocks = k_blocks,
        .n_groups_total = n_groups_total,
        .b_panel_bytes = b_panel_bytes,
        .aq_bytes = aq_bytes,
        .af_bytes = af_bytes,
        .abad_bytes = abad_bytes,
        .b_local_bytes = b_local_bytes,
        .ws_local_bytes = ws_local_bytes,
        .t_bytes = t_bytes,
        .prepack_b = prepack_b,
    };

    if (prepack_b)
        velta_parallel_for(run_threads, total_panels * k_blocks, vnni_conv_prepack_b_work, &job);
    velta_parallel_for(run_threads, total_tasks, vnni_conv_im2col_tasks_work, &job);
    return NULL;
}

static const char *vnni_conv(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    if (w->type != Q8 || (x->type != BF16 && x->type != RETURN)) return velta_x86_fast_conv(c);
    if (s->kernel[0] == 1 && s->kernel[1] == 1 && s->stride[0] == 1 && s->stride[1] == 1 &&
        !s->padding[0] && !s->padding[1] && !s->padding[2] && !s->padding[3])
        return velta_x86_fast_conv(c);
    return vnni_conv_im2col(c);
}

void velta_x86_register_fast_vnni(velta_kernels *out, velta_arithmetic arithmetic) {
    if (arithmetic != VELTA_ARITH_BF16_INT8) return;
    out->run[LINEAR] = vnni_linear;
    out->run[CONV] = vnni_conv;
}
