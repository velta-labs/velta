#ifndef VELTA_KERNELS_X86_COMMON_H
#define VELTA_KERNELS_X86_COMMON_H

#include "../../runtime/pool.h"
#include "x86.h"
#include <immintrin.h>
#include <math.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static inline __m256i x86_encode_avx2_i32(__m256 x) {
    __m256i u = _mm256_castps_si256(x);
    __m256i abs_u = _mm256_and_si256(u, _mm256_set1_epi32(0x7fffffff));
    __m256i is_nan = _mm256_cmpgt_epi32(abs_u, _mm256_set1_epi32(0x7f800000));
    __m256i lsb = _mm256_and_si256(_mm256_srli_epi32(u, 16), _mm256_set1_epi32(1));
    __m256i rounded =
        _mm256_srli_epi32(_mm256_add_epi32(_mm256_add_epi32(u, _mm256_set1_epi32(0x7fff)), lsb), 16);
    return _mm256_blendv_epi8(rounded, _mm256_set1_epi32(0x7fc0), is_nan);
}

static inline __m128i x86_encode_avx2(__m256 x) {
    __m256i res = x86_encode_avx2_i32(x);
    __m128i lo = _mm256_castsi256_si128(res);
    __m128i hi = _mm256_extracti128_si256(res, 1);
    return _mm_packus_epi32(lo, hi);
}

static inline __m256 x86_decode_avx2(__m128i b) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b), 16));
}

static inline __m256 x86_load8(const tensor *x, size_t i) {
    if (x->type == F32) return _mm256_loadu_ps((const float *)x->data + i);
    if (x->type == BF16)
        return x86_decode_avx2(_mm_loadu_si128((const __m128i *)((const uint16_t *)x->data + i)));
    return x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps((const float *)x->data + i)));
}

static inline void x86_store8(tensor *y, size_t i, __m256 v) {
    if (y->type == BF16)
        _mm_storeu_si128((__m128i *)((uint16_t *)y->data + i), x86_encode_avx2(v));
    else
        _mm256_storeu_ps((float *)y->data + i, v);
}

static inline __attribute__((always_inline)) void x86_store6_ps(float *d, __m256 v) {
    _mm_storeu_ps(d, _mm256_castps256_ps128(v));
    _mm_storel_epi64((__m128i *)(d + 4), _mm_castps_si128(_mm256_extractf128_ps(v, 1)));
}

static inline __m256 x86_apply_scale_bias(__m256 v, __m256 sc, __m256 bi, int has_sc, int has_bi) {
#ifdef VELTA_X86_FAST
    if (has_sc && has_bi) return _mm256_fmadd_ps(v, sc, bi);
#endif
    if (has_sc) v = _mm256_mul_ps(v, sc);
    if (has_bi) v = _mm256_add_ps(v, bi);
    return v;
}

static inline void x86_store_linear_row(tensor *y, size_t row_off, size_t n0, size_t nc,
                                    const float *c_row, const float *scale, const float *bias) {
    if (nc == 16) {
        __m256 v0 = _mm256_loadu_ps(c_row), v1 = _mm256_loadu_ps(c_row + 8);
        __m256 z = _mm256_setzero_ps();
        __m256 s0 = scale ? _mm256_loadu_ps(scale + n0) : z;
        __m256 s1 = scale ? _mm256_loadu_ps(scale + n0 + 8) : z;
        __m256 b0 = bias ? _mm256_loadu_ps(bias + n0) : z;
        __m256 b1 = bias ? _mm256_loadu_ps(bias + n0 + 8) : z;
        x86_store8(y, row_off + n0, x86_apply_scale_bias(v0, s0, b0, scale != NULL, bias != NULL));
        x86_store8(y, row_off + n0 + 8,
                   x86_apply_scale_bias(v1, s1, b1, scale != NULL, bias != NULL));
        return;
    }
    size_t j = 0;
    if (nc >= 8) {
        __m256 v0 = _mm256_loadu_ps(c_row), z = _mm256_setzero_ps();
        __m256 s0 = scale ? _mm256_loadu_ps(scale + n0) : z;
        __m256 b0 = bias ? _mm256_loadu_ps(bias + n0) : z;
        x86_store8(y, row_off + n0, x86_apply_scale_bias(v0, s0, b0, scale != NULL, bias != NULL));
        j = 8;
    }
    for (; j < nc; j++) {
        float v = c_row[j];
        if (scale) v *= scale[n0 + j];
        if (bias) v += bias[n0 + j];
        velta_writef(y, row_off + n0 + j, v);
    }
}

static inline void x86_empty_linear(tensor *y, size_t M, size_t N, const float *scale,
                                    const float *bias) {
    // An empty dot starts at +0. The scale can be negative, infinite or NaN.
    for (size_t m = 0; m < M; m++) {
        for (size_t n = 0; n < N; n++) {
            float v = 0.0f;
            if (scale) v *= scale[n];
            if (bias) v += bias[n];
            velta_writef(y, m * N + n, v);
        }
    }
}

static inline void x86_transpose_8x8_ps(__m256 *r0, __m256 *r1, __m256 *r2, __m256 *r3,
                                        __m256 *r4, __m256 *r5, __m256 *r6, __m256 *r7) {
    __m256 t0 = _mm256_unpacklo_ps(*r0, *r1);
    __m256 t1 = _mm256_unpackhi_ps(*r0, *r1);
    __m256 t2 = _mm256_unpacklo_ps(*r2, *r3);
    __m256 t3 = _mm256_unpackhi_ps(*r2, *r3);
    __m256 t4 = _mm256_unpacklo_ps(*r4, *r5);
    __m256 t5 = _mm256_unpackhi_ps(*r4, *r5);
    __m256 t6 = _mm256_unpacklo_ps(*r6, *r7);
    __m256 t7 = _mm256_unpackhi_ps(*r6, *r7);

    __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
    __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
    __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

    *r0 = _mm256_permute2f128_ps(s0, s4, 0x20);
    *r1 = _mm256_permute2f128_ps(s1, s5, 0x20);
    *r2 = _mm256_permute2f128_ps(s2, s6, 0x20);
    *r3 = _mm256_permute2f128_ps(s3, s7, 0x20);
    *r4 = _mm256_permute2f128_ps(s0, s4, 0x31);
    *r5 = _mm256_permute2f128_ps(s1, s5, 0x31);
    *r6 = _mm256_permute2f128_ps(s2, s6, 0x31);
    *r7 = _mm256_permute2f128_ps(s3, s7, 0x31);
}

// Fast im2col packer: packs mr (1..6) output pixels into dst[kc * 6] directly in [kc][6] order!
// Zero per-element integer divisions; uses AVX2 vector loads for sw==1 interior rows,
// sw==2 interior rows (4-instr BF16 stride-2 decode), and wide patches (kw>=8, e.g. 16x16).
static inline void x86_pack_im2col_a6(const tensor *x, size_t ic0, size_t H, size_t W,
                                      size_t kh, size_t kw, size_t sh, size_t sw, size_t pt,
                                      size_t pl, size_t ow, size_t m0, size_t mr, size_t k0,
                                      size_t kc, float *dst) {
    size_t oy[6], ox[6], top[6], left[6];
    int all_cols_inside = (mr == 6);
    for (size_t r = 0; r < mr; r++) {
        size_t pix = m0 + r;
        oy[r] = pix / ow;
        ox[r] = pix % ow;
        top[r] = oy[r] * sh - pt;
        left[r] = ox[r] * sw - pl;
        if (left[r] >= W || W - left[r] < kw) all_cols_inside = 0;
    }
    int same_row_sw1_k3 =
        (mr == 6 && sw == 1 && kw == 3 && oy[0] == oy[5] && left[0] < W && W - left[0] >= 8);
    int same_row_sw1 =
        (mr == 6 && sw == 1 && oy[0] == oy[5] && left[0] < W && W - left[0] >= kw + 7);
    int same_row_sw2 =
        (mr == 6 && sw == 2 && oy[0] == oy[5] && left[0] < W && W - left[0] >= kw + 15);

    size_t khkw = kh * kw;
    size_t ic = k0 / khkw;
    size_t rem = k0 % khkw;
    size_t kr = rem / kw;
    size_t kq = rem % kw;

    size_t t = 0;
    while (t < kc) {
        size_t c_base = (ic0 + ic) * H;
        for (; kr < kh && t < kc; kr++, kq = 0) {
            if (same_row_sw1_k3 && kq == 0 && t + 3 <= kc && (x->type == BF16 || x->type == F32)) {
                size_t ir = top[0] + kr;
                if (ir < H) {
                    size_t row_off = (c_base + ir) * W + left[0];
                    __m256 v = x->type == BF16
                                   ? x86_decode_avx2(_mm_loadu_si128(
                                         (const __m128i *)((const uint16_t *)x->data + row_off)))
                                   : _mm256_loadu_ps((const float *)x->data + row_off);
                    _Alignas(32) float tmp[8];
                    _mm256_store_ps(tmp, v);
                    float *d0 = dst + t * 6;
                    _mm_storeu_ps(d0, _mm_load_ps(tmp));
                    d0[4] = tmp[4];
                    d0[5] = tmp[5];
                    _mm_storeu_ps(d0 + 6, _mm_loadu_ps(tmp + 1));
                    d0[10] = tmp[5];
                    d0[11] = tmp[6];
                    _mm_storeu_ps(d0 + 12, _mm_loadu_ps(tmp + 2));
                    d0[16] = tmp[6];
                    d0[17] = tmp[7];
                } else {
                    memset(dst + t * 6, 0, 18 * sizeof(float));
                }
                t += 3;
                kq = 3;
            } else if (same_row_sw1) {
                size_t ir = top[0] + kr;
                if (ir < H) {
                    size_t row_off = (c_base + ir) * W + left[0];
                    if (x->type == BF16) {
                        const uint16_t *src = (const uint16_t *)x->data + row_off;
                        for (; kq < kw && t < kc; kq++, t++)
                            x86_store6_ps(dst + t * 6,
                                          x86_decode_avx2(_mm_loadu_si128((const __m128i *)(src + kq))));
                    } else if (x->type == F32) {
                        const float *src = (const float *)x->data + row_off;
                        for (; kq < kw && t < kc; kq++, t++)
                            x86_store6_ps(dst + t * 6, _mm256_loadu_ps(src + kq));
                    } else {
                        for (; kq < kw && t < kc; kq++, t++) {
                            float *d = dst + t * 6;
                            for (size_t r = 0; r < 6; r++)
                                d[r] = velta_readf(x, row_off + kq + r);
                        }
                    }
                } else {
                    size_t n_zero = kw - kq;
                    if (n_zero > kc - t) n_zero = kc - t;
                    memset(dst + t * 6, 0, n_zero * 6 * sizeof(float));
                    t += n_zero;
                    kq += n_zero;
                }
            } else if (same_row_sw2) {
                size_t ir = top[0] + kr;
                if (ir < H) {
                    size_t row_off = (c_base + ir) * W + left[0];
                    if (x->type == BF16) {
                        const uint16_t *src = (const uint16_t *)x->data + row_off;
                        for (; kq < kw && t < kc; kq++, t++) {
                            // Even uint16 lanes at src+kq+{0,2,4,6} sit in low 16 bits of 32-bit
                            // lanes; shifting left by 16 yields exact decoded FP32!
                            __m128i lo = _mm_slli_epi32(
                                _mm_loadu_si128((const __m128i *)(src + kq)), 16);
                            __m128i hi = _mm_slli_epi32(
                                _mm_loadl_epi64((const __m128i *)(src + kq + 8)), 16);
                            float *d = dst + t * 6;
                            _mm_storeu_ps(d, _mm_castsi128_ps(lo));
                            _mm_storel_epi64((__m128i *)(d + 4), hi);
                        }
                    } else if (x->type == F32) {
                        const float *src = (const float *)x->data + row_off;
                        for (; kq < kw && t < kc; kq++, t++) {
                            __m256 lo = _mm256_loadu_ps(src + kq);
                            __m256 hi = _mm256_loadu_ps(src + kq + 8);
                            __m256 even = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
                            __m256 v = _mm256_castsi256_ps(
                                _mm256_permute4x64_epi64(_mm256_castps_si256(even), 0xD8));
                            x86_store6_ps(dst + t * 6, v);
                        }
                    } else {
                        for (; kq < kw && t < kc; kq++, t++) {
                            float *d = dst + t * 6;
                            for (size_t r = 0; r < 6; r++)
                                d[r] = velta_readf(x, row_off + kq + r * 2);
                        }
                    }
                } else {
                    size_t n_zero = kw - kq;
                    if (n_zero > kc - t) n_zero = kc - t;
                    memset(dst + t * 6, 0, n_zero * 6 * sizeof(float));
                    t += n_zero;
                    kq += n_zero;
                }
            } else {
                // Precompute valid row pointers/offsets for the mr pixels at this (ic, kr)
                size_t r_off[6];
                int r_ok[6];
                int all_rows_ok = (mr == 6);
                for (size_t r = 0; r < mr; r++) {
                    size_t ir = top[r] + kr;
                    r_ok[r] = (ir < H);
                    if (!r_ok[r]) all_rows_ok = 0;
                    r_off[r] = (c_base + ir) * W;
                }
                if (x->type == BF16) {
                    const uint16_t *xd = (const uint16_t *)x->data;
                    if (all_cols_inside && all_rows_ok) {
                        const uint16_t *p0 = xd + r_off[0] + left[0];
                        const uint16_t *p1 = xd + r_off[1] + left[1];
                        const uint16_t *p2 = xd + r_off[2] + left[2];
                        const uint16_t *p3 = xd + r_off[3] + left[3];
                        const uint16_t *p4 = xd + r_off[4] + left[4];
                        const uint16_t *p5 = xd + r_off[5] + left[5];
                        for (; kq + 8 <= kw && t + 8 <= kc; kq += 8, t += 8) {
                            __m256 r0 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p0 + kq)));
                            __m256 r1 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p1 + kq)));
                            __m256 r2 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p2 + kq)));
                            __m256 r3 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p3 + kq)));
                            __m256 r4 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p4 + kq)));
                            __m256 r5 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(p5 + kq)));
                            __m256 r6 = _mm256_setzero_ps(), r7 = _mm256_setzero_ps();
                            x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                            __m256 cols[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
                            for (int u = 0; u < 8; u++)
                                x86_store6_ps(dst + (t + (size_t)u) * 6, cols[u]);
                        }
                        for (; kq < kw && t < kc; kq++, t++) {
                            float *d = dst + t * 6;
                            d[0] = velta_decode(p0[kq]);
                            d[1] = velta_decode(p1[kq]);
                            d[2] = velta_decode(p2[kq]);
                            d[3] = velta_decode(p3[kq]);
                            d[4] = velta_decode(p4[kq]);
                            d[5] = velta_decode(p5[kq]);
                        }
                    } else {
                        for (; kq < kw && t < kc; kq++, t++) {
                            float *d = dst + t * 6;
                            for (size_t r = 0; r < mr; r++) {
                                size_t col = left[r] + kq;
                                d[r] = (r_ok[r] && col < W) ? velta_decode(xd[r_off[r] + col])
                                                            : 0.0f;
                            }
                            for (size_t r = mr; r < 6; r++) d[r] = 0.0f;
                        }
                    }
                } else if (x->type == F32) {
                    const float *xd = (const float *)x->data;
                    if (all_cols_inside && all_rows_ok) {
                        const float *p0 = xd + r_off[0] + left[0];
                        const float *p1 = xd + r_off[1] + left[1];
                        const float *p2 = xd + r_off[2] + left[2];
                        const float *p3 = xd + r_off[3] + left[3];
                        const float *p4 = xd + r_off[4] + left[4];
                        const float *p5 = xd + r_off[5] + left[5];
                        for (; kq + 8 <= kw && t + 8 <= kc; kq += 8, t += 8) {
                            __m256 r0 = _mm256_loadu_ps(p0 + kq), r1 = _mm256_loadu_ps(p1 + kq);
                            __m256 r2 = _mm256_loadu_ps(p2 + kq), r3 = _mm256_loadu_ps(p3 + kq);
                            __m256 r4 = _mm256_loadu_ps(p4 + kq), r5 = _mm256_loadu_ps(p5 + kq);
                            __m256 r6 = _mm256_setzero_ps(), r7 = _mm256_setzero_ps();
                            x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                            __m256 cols[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
                            for (int u = 0; u < 8; u++)
                                x86_store6_ps(dst + (t + (size_t)u) * 6, cols[u]);
                        }
                        for (; kq < kw && t < kc; kq++, t++) {
                            float *d = dst + t * 6;
                            d[0] = p0[kq];
                            d[1] = p1[kq];
                            d[2] = p2[kq];
                            d[3] = p3[kq];
                            d[4] = p4[kq];
                            d[5] = p5[kq];
                        }
                    } else {
                        for (; kq < kw && t < kc; kq++, t++) {
                            float *d = dst + t * 6;
                            for (size_t r = 0; r < mr; r++) {
                                size_t col = left[r] + kq;
                                d[r] = (r_ok[r] && col < W) ? xd[r_off[r] + col] : 0.0f;
                            }
                            for (size_t r = mr; r < 6; r++) d[r] = 0.0f;
                        }
                    }
                } else {
                    for (; kq < kw && t < kc; kq++, t++) {
                        float *d = dst + t * 6;
                        for (size_t r = 0; r < mr; r++) {
                            size_t col = left[r] + kq;
                            d[r] = (r_ok[r] && col < W) ? velta_readf(x, r_off[r] + col) : 0.0f;
                        }
                        for (size_t r = mr; r < 6; r++) d[r] = 0.0f;
                    }
                }
            }
        }
        ic++;
        kr = 0;
        kq = 0;
    }
}

// Choose balanced (m_blocks, n_chunks) grid for packed-A 6x16 GEMM/conv.
// Minimizes worst-case thread wave work + packing overhead while keeping mc <= mc_max, p <= max_p.
static inline void x86_gemm_tile_grid(size_t M, size_t n_panels, int threads, size_t mc_max,
                                      size_t max_p, size_t *out_mb, size_t *out_nc) {
    size_t m6 = (M + 5) / 6;
    if (m6 < 1) m6 = 1;
    size_t min_mb = (M + mc_max - 1) / mc_max;
    if (min_mb < 1) min_mb = 1;
    size_t min_nc = (n_panels + max_p - 1) / max_p;
    if (min_nc < 1) min_nc = 1;
    if (threads <= 1) {
        *out_mb = min_mb;
        *out_nc = min_nc;
        return;
    }
    size_t T = (size_t)threads;
    size_t max_mb = (M + 11) / 12;
    if (max_mb < min_mb) max_mb = min_mb;
    if (max_mb > m6) max_mb = m6;
    size_t mb_lim = min_mb + T * 2;
    if (mb_lim > max_mb) mb_lim = max_mb;
    size_t nc_lim = min_nc + T * 2;
    if (nc_lim > n_panels) nc_lim = n_panels;

    size_t best_mb = min_mb, best_nc = min_nc;
    double best_cost = 1e30;
    for (size_t mb = min_mb; mb <= mb_lim; mb++) {
        size_t max_rows = ((m6 + mb - 1) / mb) * 6;
        if (max_rows > mc_max) continue;
        for (size_t nc = min_nc; nc <= nc_lim; nc++) {
            size_t max_p_here = (n_panels + nc - 1) / nc;
            if (max_p_here > max_p) continue;
            size_t tasks = mb * nc;
            size_t waves = (tasks + T - 1) / T;
            double eff_work = (double)waves * (double)max_rows * (double)max_p_here;
            double repack = (double)mb * (double)n_panels * 0.45 + (double)nc * (double)M * 0.12;
            double cost = eff_work + repack;
            if (cost < best_cost) {
                best_cost = cost;
                best_mb = mb;
                best_nc = nc;
            }
        }
    }
    *out_mb = best_mb;
    *out_nc = best_nc;
}

// Store 8 transposed channels from an 8x8 tile at column offset `half` (0 or 8) without
// spilling the 8 YMM vectors to the stack.
static inline __attribute__((always_inline)) void
x86_conv_store_half8(tensor *y, size_t M, size_t m0, size_t m, size_t n0, size_t half, size_t lim,
                     const float *c0, const float *scale, const float *bias) {
    __m256 r0 = _mm256_load_ps(c0 + 0 * 16), r1 = _mm256_load_ps(c0 + 1 * 16);
    __m256 r2 = _mm256_load_ps(c0 + 2 * 16), r3 = _mm256_load_ps(c0 + 3 * 16);
    __m256 r4 = _mm256_load_ps(c0 + 4 * 16), r5 = _mm256_load_ps(c0 + 5 * 16);
    __m256 r6 = _mm256_load_ps(c0 + 6 * 16), r7 = _mm256_load_ps(c0 + 7 * 16);
    x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
    __m256 ch[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
    for (size_t j = 0; j < lim; j++) {
        size_t oc = n0 + half + j;
        __m256 v = ch[j];
        if (scale) v = _mm256_mul_ps(v, _mm256_set1_ps(scale[oc]));
        if (bias) v = _mm256_add_ps(v, _mm256_set1_ps(bias[oc]));
        x86_store8(y, oc * M + m0 + m, v);
    }
}

// Vectorized 8x8 transpose-store from c_acc[mc][16] (row=pixel, col=channel) into
// Y[oc, m0..m0+mc-1] (row=channel, col=pixel), applying optional scale & bias.
static inline void x86_conv_store_c16(tensor *y, size_t M, size_t m0, size_t mc, size_t n0,
                                      size_t nc, const float *c_acc, const float *scale,
                                      const float *bias) {
    size_t m = 0;
    for (; m + 8 <= mc; m += 8) {
        size_t lim0 = nc < 8 ? nc : 8;
        x86_conv_store_half8(y, M, m0, m, n0, 0, lim0, c_acc + m * 16, scale, bias);
        if (nc > 8)
            x86_conv_store_half8(y, M, m0, m, n0, 8, nc - 8, c_acc + m * 16 + 8, scale, bias);
    }
    for (size_t j = 0; j < nc; j++) {
        size_t oc = n0 + j;
        float sc = scale ? scale[oc] : 1.0f;
        float bi = bias ? bias[oc] : 0.0f;
        size_t y_base = oc * M + m0;
        for (size_t mm = m; mm < mc; mm++) {
            float v = c_acc[mm * 16 + j];
            if (scale) v *= sc;
            if (bias) v += bi;
            velta_writef(y, y_base + mm, v);
        }
    }
}

#endif
