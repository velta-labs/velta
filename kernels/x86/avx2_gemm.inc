// AVX2 GEMM packers, microkernels, and unified LINEAR driver (included by exact_avx2.c).

// Pack 8 rows of Q8 weights [8, kc] (stride K) into dst[k*16 + col_off .. +7].
static inline void x86_pack_b8_q8(const int8_t *w, size_t K, size_t kc, float *dst) {
    const int8_t *w0 = w + 0 * K, *w1 = w + 1 * K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    const int8_t *w4 = w + 4 * K, *w5 = w + 5 * K, *w6 = w + 6 * K, *w7 = w + 7 * K;
    size_t k = 0;
    for (; k + 8 <= kc; k += 8) {
        __m256 v[8];
        x86_transpose_8x8_i8_to_f32(w0 + k, w1 + k, w2 + k, w3 + k, w4 + k, w5 + k, w6 + k, w7 + k,
                                    v);
        float *d = dst + k * 16;
        for (int r = 0; r < 8; r++) _mm256_storeu_ps(d + (size_t)r * 16, v[r]);
    }
    for (; k < kc; k++) {
        float *d = dst + k * 16;
        d[0] = (float)w0[k];
        d[1] = (float)w1[k];
        d[2] = (float)w2[k];
        d[3] = (float)w3[k];
        d[4] = (float)w4[k];
        d[5] = (float)w5[k];
        d[6] = (float)w6[k];
        d[7] = (float)w7[k];
    }
}

// Pack 8 rows of F32 weights [8, kc] (stride K) into dst[k*16 .. +7].
static inline void x86_pack_b8_f32(const float *w, size_t K, size_t kc, float *dst) {
    const float *w0 = w + 0 * K, *w1 = w + 1 * K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    const float *w4 = w + 4 * K, *w5 = w + 5 * K, *w6 = w + 6 * K, *w7 = w + 7 * K;
    size_t k = 0;
    for (; k + 8 <= kc; k += 8) {
        __m256 r0 = _mm256_loadu_ps(w0 + k), r1 = _mm256_loadu_ps(w1 + k);
        __m256 r2 = _mm256_loadu_ps(w2 + k), r3 = _mm256_loadu_ps(w3 + k);
        __m256 r4 = _mm256_loadu_ps(w4 + k), r5 = _mm256_loadu_ps(w5 + k);
        __m256 r6 = _mm256_loadu_ps(w6 + k), r7 = _mm256_loadu_ps(w7 + k);
        x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
        float *d = dst + k * 16;
        _mm256_storeu_ps(d + 0 * 16, r0);
        _mm256_storeu_ps(d + 1 * 16, r1);
        _mm256_storeu_ps(d + 2 * 16, r2);
        _mm256_storeu_ps(d + 3 * 16, r3);
        _mm256_storeu_ps(d + 4 * 16, r4);
        _mm256_storeu_ps(d + 5 * 16, r5);
        _mm256_storeu_ps(d + 6 * 16, r6);
        _mm256_storeu_ps(d + 7 * 16, r7);
    }
    for (; k < kc; k++) {
        float *d = dst + k * 16;
        d[0] = w0[k];
        d[1] = w1[k];
        d[2] = w2[k];
        d[3] = w3[k];
        d[4] = w4[k];
        d[5] = w5[k];
        d[6] = w6[k];
        d[7] = w7[k];
    }
}

// Pack 8 rows of BF16/RETURN/F32 tensor [8, kc] (stride K) into dst[k*16 .. +7].
static inline void x86_pack_b8_tensor(const tensor *t, size_t row0, size_t k0, size_t K, size_t kc,
                                      float *dst) {
    if (t->type == F32) {
        x86_pack_b8_f32((const float *)t->data + row0 * K + k0, K, kc, dst);
        return;
    }
    if (t->type == Q8) {
        x86_pack_b8_q8((const int8_t *)t->data + row0 * K + k0, K, kc, dst);
        return;
    }
    if (t->type == BF16) {
        const uint16_t *w = (const uint16_t *)t->data + row0 * K + k0;
        const uint16_t *w0 = w + 0 * K, *w1 = w + 1 * K, *w2 = w + 2 * K, *w3 = w + 3 * K;
        const uint16_t *w4 = w + 4 * K, *w5 = w + 5 * K, *w6 = w + 6 * K, *w7 = w + 7 * K;
        size_t k = 0;
        for (; k + 8 <= kc; k += 8) {
            __m256 r0 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w0 + k)));
            __m256 r1 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w1 + k)));
            __m256 r2 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w2 + k)));
            __m256 r3 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w3 + k)));
            __m256 r4 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w4 + k)));
            __m256 r5 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w5 + k)));
            __m256 r6 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w6 + k)));
            __m256 r7 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)(w7 + k)));
            x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
            float *d = dst + k * 16;
            _mm256_storeu_ps(d + 0 * 16, r0);
            _mm256_storeu_ps(d + 1 * 16, r1);
            _mm256_storeu_ps(d + 2 * 16, r2);
            _mm256_storeu_ps(d + 3 * 16, r3);
            _mm256_storeu_ps(d + 4 * 16, r4);
            _mm256_storeu_ps(d + 5 * 16, r5);
            _mm256_storeu_ps(d + 6 * 16, r6);
            _mm256_storeu_ps(d + 7 * 16, r7);
        }
        for (; k < kc; k++) {
            float *d = dst + k * 16;
            d[0] = velta_decode(w0[k]);
            d[1] = velta_decode(w1[k]);
            d[2] = velta_decode(w2[k]);
            d[3] = velta_decode(w3[k]);
            d[4] = velta_decode(w4[k]);
            d[5] = velta_decode(w5[k]);
            d[6] = velta_decode(w6[k]);
            d[7] = velta_decode(w7[k]);
        }
        return;
    }
    for (size_t k = 0; k < kc; k++) {
        float *d = dst + k * 16;
        for (size_t r = 0; r < 8; r++) d[r] = velta_readf(t, (row0 + r) * K + k0 + k);
    }
}

// Pack 16 rows of Q8 weights [16, kc] (stride K) into dst[k*16 .. +15] in ONE cache-line-friendly pass.
static inline void x86_pack_b16_q8(const int8_t *w, size_t K, size_t kc, float *dst) {
    const int8_t *w0 = w + 0 * K, *w1 = w + 1 * K, *w2 = w + 2 * K, *w3 = w + 3 * K;
    const int8_t *w4 = w + 4 * K, *w5 = w + 5 * K, *w6 = w + 6 * K, *w7 = w + 7 * K;
    const int8_t *w8 = w + 8 * K, *w9 = w + 9 * K, *w10 = w + 10 * K, *w11 = w + 11 * K;
    const int8_t *w12 = w + 12 * K, *w13 = w + 13 * K, *w14 = w + 14 * K, *w15 = w + 15 * K;
    size_t k = 0;
    for (; k + 8 <= kc; k += 8) {
        if (k + 64 < kc) {
            _mm_prefetch((const char *)(w0 + k + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(w4 + k + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(w8 + k + 64), _MM_HINT_T0);
            _mm_prefetch((const char *)(w12 + k + 64), _MM_HINT_T0);
        }
        float *d = dst + k * 16;
        __m256 a[8], b[8];
        x86_transpose_8x8_i8_to_f32(w0 + k, w1 + k, w2 + k, w3 + k, w4 + k, w5 + k, w6 + k, w7 + k,
                                    a);
        for (int r = 0; r < 8; r++) _mm256_storeu_ps(d + (size_t)r * 16 + 0, a[r]);
        x86_transpose_8x8_i8_to_f32(w8 + k, w9 + k, w10 + k, w11 + k, w12 + k, w13 + k, w14 + k,
                                    w15 + k, b);
        for (int r = 0; r < 8; r++) _mm256_storeu_ps(d + (size_t)r * 16 + 8, b[r]);
    }
    for (; k < kc; k++) {
        float *d = dst + k * 16;
        d[0] = (float)w0[k];
        d[1] = (float)w1[k];
        d[2] = (float)w2[k];
        d[3] = (float)w3[k];
        d[4] = (float)w4[k];
        d[5] = (float)w5[k];
        d[6] = (float)w6[k];
        d[7] = (float)w7[k];
        d[8] = (float)w8[k];
        d[9] = (float)w9[k];
        d[10] = (float)w10[k];
        d[11] = (float)w11[k];
        d[12] = (float)w12[k];
        d[13] = (float)w13[k];
        d[14] = (float)w14[k];
        d[15] = (float)w15[k];
    }
}

// Pack up to 16 rows [nc, kc] from tensor w[N, K] into dst[kc][16].
static inline void x86_pack_b16_panel(const tensor *w, size_t n0, size_t nc, size_t k0, size_t K,
                                      size_t kc, float *dst) {
    if (nc == 16) {
        if (w->type == Q8) {
            x86_pack_b16_q8((const int8_t *)w->data + n0 * K + k0, K, kc, dst);
            return;
        }
        x86_pack_b8_tensor(w, n0, k0, K, kc, dst);
        x86_pack_b8_tensor(w, n0 + 8, k0, K, kc, dst + 8);
        return;
    }
    size_t r = 0;
    if (nc >= 8) {
        x86_pack_b8_tensor(w, n0, k0, K, kc, dst);
        r = 8;
    }
    for (size_t k = 0; k < kc; k++) {
        float *d = dst + k * 16;
        for (size_t j = r; j < nc; j++) {
            size_t idx = (n0 + j) * K + k0 + k;
            d[j] = w->type == Q8 ? (float)((const int8_t *)w->data)[idx]
                                 : velta_readf(w, idx);
        }
        for (size_t j = nc; j < 16; j++) d[j] = 0.0f;
    }
}

static inline __attribute__((always_inline)) void x86_q4_unpack16_rows8(const uint8_t *w,
                                                                        size_t stride, size_t bo,
                                                                        __m128i out[4]) {
    const uint8_t *p = w + bo;
    __m128i r0 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r1 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r2 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r3 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r4 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r5 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r6 = _mm_loadl_epi64((const __m128i *)p);
    p += stride;
    __m128i r7 = _mm_loadl_epi64((const __m128i *)p);

    __m128i t0 = _mm_unpacklo_epi8(r0, r1), t1 = _mm_unpacklo_epi8(r2, r3);
    __m128i t2 = _mm_unpacklo_epi8(r4, r5), t3 = _mm_unpacklo_epi8(r6, r7);
    __m128i u0 = _mm_unpacklo_epi16(t0, t1), u1 = _mm_unpackhi_epi16(t0, t1);
    __m128i u2 = _mm_unpacklo_epi16(t2, t3), u3 = _mm_unpackhi_epi16(t2, t3);
    out[0] = _mm_unpacklo_epi32(u0, u2);
    out[1] = _mm_unpackhi_epi32(u0, u2);
    out[2] = _mm_unpacklo_epi32(u1, u3);
    out[3] = _mm_unpackhi_epi32(u1, u3);
}

// Pack 8 rows of Q4 weights [8, kc] (row byte stride = q4_stride(K), starting at a group boundary)
// into dst[k*16 .. k*16+7] (kc <= 64).
static inline void x86_pack_b8_q4(const uint8_t *w, size_t stride, size_t kc, float *dst) {
    size_t k = 0;
    for (; k + 16 <= kc; k += 16) {
        __m128i c[4];
        x86_q4_unpack16_rows8(w, stride, k >> 1, c);
        float *d = dst + k * 16;
        for (int q = 0; q < 4; q++) {
            __m256i x0 = _mm256_cvtepu8_epi32(c[q]);
            __m256i x1 = _mm256_cvtepu8_epi32(_mm_srli_si128(c[q], 8));
            float *dq = d + (size_t)q * 64;
            _mm256_storeu_ps(dq + 0 * 16,
                             _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(x0, 28), 28)));
            _mm256_storeu_ps(dq + 1 * 16,
                             _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(x0, 24), 28)));
            _mm256_storeu_ps(dq + 2 * 16,
                             _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(x1, 28), 28)));
            _mm256_storeu_ps(dq + 3 * 16,
                             _mm256_cvtepi32_ps(_mm256_srai_epi32(_mm256_slli_epi32(x1, 24), 28)));
        }
    }
    for (; k < kc; k++) {
        size_t bo = k >> 1;
        int sh = (int)(k & 1u) * 4;
        float *d = dst + k * 16;
        for (size_t r = 0; r < 8; r++)
            d[r] = (float)((((w[r * stride + bo] >> sh) & 15) ^ 8) - 8);
    }
}

static inline __attribute__((always_inline)) void
x86_q4_store16x16(const uint8_t *w, size_t stride, size_t bo, float *d, __m256i lut, __m256i m0f,
                  int scaled, __m256 sc0, __m256 sc1) {
    __m128i a[4], b[4];
    x86_q4_unpack16_rows8(w, stride, bo, a);
    x86_q4_unpack16_rows8(w + 8 * stride, stride, bo, b);
    for (int q = 0; q < 4; q++) {
        __m256i ab = _mm256_set_m128i(b[q], a[q]);
        __m256i lo = _mm256_shuffle_epi8(lut, _mm256_and_si256(ab, m0f));
        __m256i hi = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(ab, 4), m0f));
        __m128i lo_a = _mm256_castsi256_si128(lo), lo_b = _mm256_extracti128_si256(lo, 1);
        __m128i hi_a = _mm256_castsi256_si128(hi), hi_b = _mm256_extracti128_si256(hi, 1);
        __m256 v0a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_a));
        __m256 v0b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_b));
        __m256 v1a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_a));
        __m256 v1b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_b));
        __m256 v2a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_a, 8)));
        __m256 v2b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_b, 8)));
        __m256 v3a = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_a, 8)));
        __m256 v3b = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_b, 8)));
        if (scaled) {
            v0a = _mm256_mul_ps(v0a, sc0);
            v0b = _mm256_mul_ps(v0b, sc1);
            v1a = _mm256_mul_ps(v1a, sc0);
            v1b = _mm256_mul_ps(v1b, sc1);
            v2a = _mm256_mul_ps(v2a, sc0);
            v2b = _mm256_mul_ps(v2b, sc1);
            v3a = _mm256_mul_ps(v3a, sc0);
            v3b = _mm256_mul_ps(v3b, sc1);
        }
        float *dq = d + (size_t)q * 64;
        _mm256_store_ps(dq + 0 * 16 + 0, v0a);
        _mm256_store_ps(dq + 0 * 16 + 8, v0b);
        _mm256_store_ps(dq + 1 * 16 + 0, v1a);
        _mm256_store_ps(dq + 1 * 16 + 8, v1b);
        _mm256_store_ps(dq + 2 * 16 + 0, v2a);
        _mm256_store_ps(dq + 2 * 16 + 8, v2b);
        _mm256_store_ps(dq + 3 * 16 + 0, v3a);
        _mm256_store_ps(dq + 3 * 16 + 8, v3b);
    }
}

// Pack 16 rows of Q4 weights [16, kc] (row byte stride = q4_stride(K), starting at a group
// boundary) into dst[k*16 .. k*16+15] in ONE full-cache-line pass (512 bytes -> 4 KB L1).
static inline void x86_pack_b16_q4(const uint8_t *w, size_t stride, size_t kc, float *dst) {
    const __m256i lut =
        _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5,
                         6, 7, -8, -7, -6, -5, -4, -3, -2, -1);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256 z = _mm256_setzero_ps();
    size_t k = 0;
    for (; k + 16 <= kc; k += 16)
        x86_q4_store16x16(w, stride, k >> 1, dst + k * 16, lut, m0f, 0, z, z);
    for (; k < kc; k++) {
        size_t bo = k >> 1;
        int sh = (int)(k & 1u) * 4;
        float *d = dst + k * 16;
        for (size_t r = 0; r < 16; r++)
            d[r] = (float)((((w[r * stride + bo] >> sh) & 15) ^ 8) - 8);
    }
}

// Pack up to 16 rows [nc, kc] from Q4 tensor w[N, K] at group g into dst[kc][16], and decode
// the corresponding nc BF16 group scales into sc[16].
static inline void x86_pack_b16_q4_group(const tensor *w, size_t n0, size_t nc, size_t g,
                                         size_t stride, size_t n_groups, size_t kc, float *dst,
                                         float *sc) {
    const uint8_t *base = (const uint8_t *)w->data + n0 * stride + g * (Q4_GROUP / 2);
    const uint16_t *sp = w->q4_scale + n0 * n_groups + g;
    if (nc == 16) {
        if (g + 1 < n_groups) {
            const uint8_t *pf = base + (Q4_GROUP / 2);
            for (size_t r = 0; r < 16; r++, pf += stride) _mm_prefetch((const char *)pf, _MM_HINT_T0);
        }
        x86_pack_b16_q4(base, stride, kc, dst);
        _Alignas(32) uint16_t tmp[16];
        for (size_t j = 0; j < 16; j++) tmp[j] = sp[j * n_groups];
        _mm256_storeu_ps(sc, x86_decode_avx2(_mm_load_si128((const __m128i *)tmp)));
        _mm256_storeu_ps(sc + 8, x86_decode_avx2(_mm_load_si128((const __m128i *)(tmp + 8))));
        return;
    }
    size_t r = 0;
    if (nc >= 8) {
        x86_pack_b8_q4(base, stride, kc, dst);
        r = 8;
    }
    for (size_t k = 0; k < kc; k++) {
        size_t bo = k >> 1;
        int sh = (int)(k & 1u) * 4;
        float *d = dst + k * 16;
        for (size_t j = r; j < nc; j++) {
            int nib = (base[j * stride + bo] >> sh) & 15;
            d[j] = (float)((nib ^ 8) - 8);
        }
        for (size_t j = nc; j < 16; j++) d[j] = 0.0f;
    }
    for (size_t j = 0; j < nc; j++) sc[j] = velta_decode(sp[j * n_groups]);
    for (size_t j = nc; j < 16; j++) sc[j] = 0.0f;
}

static inline float x86_max_abs_f32(const float *a, size_t n) {
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    __m256 vmax = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_and_ps(_mm256_loadu_ps(a + i), abs_m);
        // Keep NaN if present (v > vmax is false for NaN, so select v when !(v <= vmax)).
        __m256 mask = _mm256_cmp_ps(v, vmax, _CMP_NLE_UQ);
        vmax = _mm256_blendv_ps(vmax, v, mask);
    }
    _Alignas(32) float tmp[8];
    _mm256_store_ps(tmp, vmax);
    float m = 0.0f;
    for (int j = 0; j < 8; j++)
        if (!(tmp[j] <= m)) m = tmp[j];
    for (; i < n; i++) {
        float v = fabsf(a[i]);
        if (!(v <= m)) m = v;
    }
    return m;
}

// Fast-mode Q4 panel packer: unpacks up to 16 rows [nc, kc] across groups starting at g0
// (kc <= 256) in ONE full-cache-line pass and pre-multiplies by decoded BF16 group scales.
// Returns 1 on success, or 0 if any group scale exceeds s_lim (caller falls back to unscaled).
static inline int x86_pack_b16_q4_scaled(const tensor *w, size_t n0, size_t nc, size_t g0,
                                         size_t stride, size_t n_groups, size_t kc, float s_lim,
                                         float *dst) {
    if (s_lim < 0.0f) return 0;
    size_t n_sg = (kc + Q4_GROUP - 1) / Q4_GROUP;
    const __m256 abs_m = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 lim = _mm256_set1_ps(s_lim);
    const __m256i lut =
        _mm256_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5,
                         6, 7, -8, -7, -6, -5, -4, -3, -2, -1);
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    for (size_t sg = 0; sg < n_sg; sg++) {
        size_t g = g0 + sg;
        size_t k_off = sg * Q4_GROUP;
        size_t glen = kc - k_off < Q4_GROUP ? kc - k_off : Q4_GROUP;
        const uint16_t *sp = w->q4_scale + n0 * n_groups + g;
        _Alignas(32) float sc[16];
        if (nc == 16) {
            _Alignas(32) uint16_t tmp[16];
            for (size_t j = 0; j < 16; j++) tmp[j] = sp[j * n_groups];
            __m256 sc0 = x86_decode_avx2(_mm_load_si128((const __m128i *)tmp));
            __m256 sc1 = x86_decode_avx2(_mm_load_si128((const __m128i *)(tmp + 8)));
            __m256 bad = _mm256_or_ps(_mm256_cmp_ps(_mm256_and_ps(sc0, abs_m), lim, _CMP_GT_OQ),
                                      _mm256_cmp_ps(_mm256_and_ps(sc1, abs_m), lim, _CMP_GT_OQ));
            if (__builtin_expect(_mm256_movemask_ps(bad) != 0, 0)) return 0;
            const uint8_t *base = (const uint8_t *)w->data + n0 * stride + g * (Q4_GROUP / 2);
            if (g + 1 < n_groups) {
                const uint8_t *pf = base + (Q4_GROUP / 2);
                for (size_t r = 0; r < 16; r++, pf += stride)
                    _mm_prefetch((const char *)pf, _MM_HINT_T0);
            }
            float *gdst = dst + k_off * 16;
            size_t k = 0;
            for (; k + 16 <= glen; k += 16)
                x86_q4_store16x16(base, stride, k >> 1, gdst + k * 16, lut, m0f, 1, sc0, sc1);
            if (k < glen) {
                _mm256_store_ps(sc, sc0);
                _mm256_store_ps(sc + 8, sc1);
                for (; k < glen; k++) {
                    size_t bo = k >> 1;
                    int sh = (int)(k & 1u) * 4;
                    float *d = gdst + k * 16;
                    for (size_t j = 0; j < 16; j++)
                        d[j] = (float)((((base[j * stride + bo] >> sh) & 15) ^ 8) - 8) * sc[j];
                }
            }
        } else {
            for (size_t j = 0; j < nc; j++) {
                float s = velta_decode(sp[j * n_groups]);
                if (fabsf(s) > s_lim) return 0;
                sc[j] = s;
            }
            for (size_t j = nc; j < 16; j++) sc[j] = 0.0f;
            float *gdst = dst + k_off * 16;
            x86_pack_b16_q4_group(w, n0, nc, g, stride, n_groups, glen, gdst, sc);
            __m256 sc0 = _mm256_load_ps(sc), sc1 = _mm256_load_ps(sc + 8);
            for (size_t k = 0; k < glen; k++) {
                float *d = gdst + k * 16;
                _mm256_storeu_ps(d, _mm256_mul_ps(_mm256_loadu_ps(d), sc0));
                _mm256_storeu_ps(d + 8, _mm256_mul_ps(_mm256_loadu_ps(d + 8), sc1));
            }
        }
    }
    return 1;
}

// Pack mr (1..6) rows of a float buffer src[mr, lda] into dst[kc * 6] (interleaved).
static inline void x86_pack_a6_f32(const float *src, size_t lda, size_t mr, size_t kc, float *dst) {
    if (mr == 6) {
        const float *p0 = src + 0 * lda, *p1 = src + 1 * lda, *p2 = src + 2 * lda;
        const float *p3 = src + 3 * lda, *p4 = src + 4 * lda, *p5 = src + 5 * lda;
        size_t k = 0;
        for (; k + 8 <= kc; k += 8) {
            __m256 r0 = _mm256_loadu_ps(p0 + k), r1 = _mm256_loadu_ps(p1 + k);
            __m256 r2 = _mm256_loadu_ps(p2 + k), r3 = _mm256_loadu_ps(p3 + k);
            __m256 r4 = _mm256_loadu_ps(p4 + k), r5 = _mm256_loadu_ps(p5 + k);
            __m256 r6 = _mm256_setzero_ps(), r7 = _mm256_setzero_ps();
            x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
            __m256 cols[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
            for (int t = 0; t < 8; t++) x86_store6_ps(dst + (k + (size_t)t) * 6, cols[t]);
        }
        for (; k < kc; k++) {
            float *d = dst + k * 6;
            d[0] = p0[k];
            d[1] = p1[k];
            d[2] = p2[k];
            d[3] = p3[k];
            d[4] = p4[k];
            d[5] = p5[k];
        }
        return;
    }
    for (size_t k = 0; k < kc; k++) {
        float *d = dst + k * 6;
        for (size_t r = 0; r < mr; r++) d[r] = src[r * lda + k];
        for (size_t r = mr; r < 6; r++) d[r] = 0.0f;
    }
}

// Pack mr (1..6) rows of tensor x[M, K] at [m0..m0+mr, k0..k0+kc] into dst[kc * 6] (interleaved).
// If sub_bits != NULL (requires kc <= 256), sets bit k iff any row at step k is a non-zero
// subnormal float (0 < |x| < 2^-126). Returns non-zero if any packed element is a non-zero subnormal.
static inline int x86_pack_a6_tensor_sub(const tensor *x, size_t m0, size_t mr, size_t k0, size_t K,
                                         size_t kc, float *dst, uint64_t *sub_bits) {
    int has_sub = 0;
    if (sub_bits) {
        sub_bits[0] = 0;
        sub_bits[1] = 0;
        sub_bits[2] = 0;
        sub_bits[3] = 0;
    }
    if (x->type == F32) {
        x86_pack_a6_f32((const float *)x->data + m0 * K + k0, K, mr, kc, dst);
        return 0;
    }
    if (mr == 6 && x->type == BF16) {
        size_t k = 0;
        const uint16_t *p0 = (const uint16_t *)x->data + (m0 + 0) * K + k0;
        const uint16_t *p1 = (const uint16_t *)x->data + (m0 + 1) * K + k0;
        const uint16_t *p2 = (const uint16_t *)x->data + (m0 + 2) * K + k0;
        const uint16_t *p3 = (const uint16_t *)x->data + (m0 + 3) * K + k0;
        const uint16_t *p4 = (const uint16_t *)x->data + (m0 + 4) * K + k0;
        const uint16_t *p5 = (const uint16_t *)x->data + (m0 + 5) * K + k0;
        __m128i sub_acc = _mm_setzero_si128();
        const __m128i abs16 = _mm_set1_epi16(0x7fff);
        const __m128i sub_lim = _mm_set1_epi16(0x0080);
        const __m128i zero16 = _mm_setzero_si128();
        for (; k + 8 <= kc; k += 8) {
            __m128i b0 = _mm_loadu_si128((const __m128i *)(p0 + k));
            __m128i b1 = _mm_loadu_si128((const __m128i *)(p1 + k));
            __m128i b2 = _mm_loadu_si128((const __m128i *)(p2 + k));
            __m128i b3 = _mm_loadu_si128((const __m128i *)(p3 + k));
            __m128i b4 = _mm_loadu_si128((const __m128i *)(p4 + k));
            __m128i b5 = _mm_loadu_si128((const __m128i *)(p5 + k));
            if (sub_bits) {
                __m128i a0 = _mm_and_si128(b0, abs16), a1 = _mm_and_si128(b1, abs16);
                __m128i a2 = _mm_and_si128(b2, abs16), a3 = _mm_and_si128(b3, abs16);
                __m128i a4 = _mm_and_si128(b4, abs16), a5 = _mm_and_si128(b5, abs16);
                __m128i s0 =
                    _mm_and_si128(_mm_cmpgt_epi16(a0, zero16), _mm_cmpgt_epi16(sub_lim, a0));
                __m128i s1 =
                    _mm_and_si128(_mm_cmpgt_epi16(a1, zero16), _mm_cmpgt_epi16(sub_lim, a1));
                __m128i s2 =
                    _mm_and_si128(_mm_cmpgt_epi16(a2, zero16), _mm_cmpgt_epi16(sub_lim, a2));
                __m128i s3 =
                    _mm_and_si128(_mm_cmpgt_epi16(a3, zero16), _mm_cmpgt_epi16(sub_lim, a3));
                __m128i s4 =
                    _mm_and_si128(_mm_cmpgt_epi16(a4, zero16), _mm_cmpgt_epi16(sub_lim, a4));
                __m128i s5 =
                    _mm_and_si128(_mm_cmpgt_epi16(a5, zero16), _mm_cmpgt_epi16(sub_lim, a5));
                __m128i sk = _mm_or_si128(_mm_or_si128(_mm_or_si128(s0, s1), _mm_or_si128(s2, s3)),
                                          _mm_or_si128(s4, s5));
                sub_acc = _mm_or_si128(sub_acc, sk);
                int mm = _mm_movemask_epi8(sk);
                if (__builtin_expect(mm != 0, 0) && k < 256) {
                    uint64_t bits = 0;
                    for (int u = 0; u < 8; u++) {
                        if (mm & (1 << (u * 2))) bits |= 1ULL << u;
                    }
                    sub_bits[k >> 6] |= bits << (k & 63);
                }
            }
            __m256 r0 = x86_decode_avx2(b0), r1 = x86_decode_avx2(b1);
            __m256 r2 = x86_decode_avx2(b2), r3 = x86_decode_avx2(b3);
            __m256 r4 = x86_decode_avx2(b4), r5 = x86_decode_avx2(b5);
            __m256 r6 = _mm256_setzero_ps(), r7 = _mm256_setzero_ps();
            x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
            __m256 cols[8] = {r0, r1, r2, r3, r4, r5, r6, r7};
            for (int t = 0; t < 8; t++) x86_store6_ps(dst + (k + (size_t)t) * 6, cols[t]);
        }
        if (sub_bits && _mm_movemask_epi8(sub_acc) != 0) has_sub = 1;
        for (; k < kc; k++) {
            float *d = dst + k * 6;
            uint16_t u0 = p0[k], u1 = p1[k], u2 = p2[k], u3 = p3[k], u4 = p4[k], u5 = p5[k];
            if (sub_bits &&
                (((u0 & 0x7fffu) - 1u) < 0x007fu || ((u1 & 0x7fffu) - 1u) < 0x007fu ||
                 ((u2 & 0x7fffu) - 1u) < 0x007fu || ((u3 & 0x7fffu) - 1u) < 0x007fu ||
                 ((u4 & 0x7fffu) - 1u) < 0x007fu || ((u5 & 0x7fffu) - 1u) < 0x007fu)) {
                has_sub = 1;
                if (k < 256) sub_bits[k >> 6] |= 1ULL << (k & 63);
            }
            d[0] = velta_decode(u0);
            d[1] = velta_decode(u1);
            d[2] = velta_decode(u2);
            d[3] = velta_decode(u3);
            d[4] = velta_decode(u4);
            d[5] = velta_decode(u5);
        }
        return has_sub;
    }
    if (x->type == BF16) {
        const uint16_t *base = (const uint16_t *)x->data + m0 * K + k0;
        for (size_t k = 0; k < kc; k++) {
            float *d = dst + k * 6;
            int row_sub = 0;
            for (size_t r = 0; r < mr; r++) {
                uint16_t u = base[r * K + k];
                if (sub_bits && ((u & 0x7fffu) - 1u) < 0x007fu) row_sub = 1;
                d[r] = velta_decode(u);
            }
            if (row_sub) {
                has_sub = 1;
                if (k < 256) sub_bits[k >> 6] |= 1ULL << (k & 63);
            }
            for (size_t r = mr; r < 6; r++) d[r] = 0.0f;
        }
        return has_sub;
    }
    for (size_t k = 0; k < kc; k++) {
        float *d = dst + k * 6;
        for (size_t r = 0; r < mr; r++) d[r] = velta_readf(x, (m0 + r) * K + k0 + k);
        for (size_t r = mr; r < 6; r++) d[r] = 0.0f;
    }
    return 0;
}

static inline int x86_pack_a6_tensor(const tensor *x, size_t m0, size_t mr, size_t k0, size_t K,
                                     size_t kc, float *dst) {
    return x86_pack_a6_tensor_sub(x, m0, mr, k0, K, kc, dst, NULL);
}

// ---------------------------------------------------------------------------
// Packed-A 6x16 AVX2 microkernels (ascending k; exact = mul+add, fast = FMA)
// a: [kc][6] contiguous, b: [kc][16] 32B-aligned, c: [6][ldc]
// ---------------------------------------------------------------------------

#define GEMM_6X16_STEP(AP, BP)                \
    do {                                      \
        __m256 b0 = _mm256_load_ps((BP));     \
        __m256 b1 = _mm256_load_ps((BP) + 8); \
        __m256 av;                            \
        av = _mm256_broadcast_ss((AP) + 0);   \
        r00 = X86_MADD(av, b0, r00);          \
        r01 = X86_MADD(av, b1, r01);          \
        av = _mm256_broadcast_ss((AP) + 1);   \
        r10 = X86_MADD(av, b0, r10);          \
        r11 = X86_MADD(av, b1, r11);          \
        av = _mm256_broadcast_ss((AP) + 2);   \
        r20 = X86_MADD(av, b0, r20);          \
        r21 = X86_MADD(av, b1, r21);          \
        av = _mm256_broadcast_ss((AP) + 3);   \
        r30 = X86_MADD(av, b0, r30);          \
        r31 = X86_MADD(av, b1, r31);          \
        av = _mm256_broadcast_ss((AP) + 4);   \
        r40 = X86_MADD(av, b0, r40);          \
        r41 = X86_MADD(av, b1, r41);          \
        av = _mm256_broadcast_ss((AP) + 5);   \
        r50 = X86_MADD(av, b0, r50);          \
        r51 = X86_MADD(av, b1, r51);          \
    } while (0)

static inline void gemm_6x16_packed(size_t kc, const float * restrict a, const float * restrict b,
                                    float * restrict c, size_t ldc, int init_zero) {
    __m256 r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51;
    if (init_zero) {
        r00 = r01 = r10 = r11 = r20 = r21 = _mm256_setzero_ps();
        r30 = r31 = r40 = r41 = r50 = r51 = _mm256_setzero_ps();
    } else {
        r00 = _mm256_loadu_ps(c + 0 * ldc);
        r01 = _mm256_loadu_ps(c + 0 * ldc + 8);
        r10 = _mm256_loadu_ps(c + 1 * ldc);
        r11 = _mm256_loadu_ps(c + 1 * ldc + 8);
        r20 = _mm256_loadu_ps(c + 2 * ldc);
        r21 = _mm256_loadu_ps(c + 2 * ldc + 8);
        r30 = _mm256_loadu_ps(c + 3 * ldc);
        r31 = _mm256_loadu_ps(c + 3 * ldc + 8);
        r40 = _mm256_loadu_ps(c + 4 * ldc);
        r41 = _mm256_loadu_ps(c + 4 * ldc + 8);
        r50 = _mm256_loadu_ps(c + 5 * ldc);
        r51 = _mm256_loadu_ps(c + 5 * ldc + 8);
    }

#ifdef VELTA_X86_FAST
    size_t k = 0;
    for (; k + 4 <= kc; k += 4, a += 24, b += 64) {
        GEMM_6X16_STEP(a + 0, b + 0);
        GEMM_6X16_STEP(a + 6, b + 16);
        GEMM_6X16_STEP(a + 12, b + 32);
        GEMM_6X16_STEP(a + 18, b + 48);
    }
    for (; k < kc; k++, a += 6, b += 16) GEMM_6X16_STEP(a, b);
#else
    for (size_t k = 0; k < kc; k++, a += 6, b += 16) GEMM_6X16_STEP(a, b);
#endif

    _mm256_storeu_ps(c + 0 * ldc, r00);
    _mm256_storeu_ps(c + 0 * ldc + 8, r01);
    _mm256_storeu_ps(c + 1 * ldc, r10);
    _mm256_storeu_ps(c + 1 * ldc + 8, r11);
    _mm256_storeu_ps(c + 2 * ldc, r20);
    _mm256_storeu_ps(c + 2 * ldc + 8, r21);
    _mm256_storeu_ps(c + 3 * ldc, r30);
    _mm256_storeu_ps(c + 3 * ldc + 8, r31);
    _mm256_storeu_ps(c + 4 * ldc, r40);
    _mm256_storeu_ps(c + 4 * ldc + 8, r41);
    _mm256_storeu_ps(c + 5 * ldc, r50);
    _mm256_storeu_ps(c + 5 * ldc + 8, r51);
}

#ifndef VELTA_X86_FAST
// 100% IEEE-754 bit-exact check: true iff every lane of (r0, r1) is a normal float
// with 2^-89 < |r| < Inf. For any Q8 weight |b| <= 128 and subnormal/zero |a| < 2^-126,
// |a * b| < 2^-119 < 0.25 * ulp(2^-89) = 2^-114, so fl(r + fl(a * b)) == r bit-for-bit!
static inline int acc16_normal_safe(__m256 r0, __m256 r1) {
    const __m256i abs_m = _mm256_set1_epi32(0x7fffffff);
    const __m256i lo = _mm256_set1_epi32(0x13000000);
    const __m256i hi = _mm256_set1_epi32(0x7f800000);
    __m256i a0 = _mm256_and_si256(_mm256_castps_si256(r0), abs_m);
    __m256i ok0 = _mm256_and_si256(_mm256_cmpgt_epi32(a0, lo), _mm256_cmpgt_epi32(hi, a0));
    if (_mm256_movemask_epi8(ok0) != -1) return 0;
    __m256i a1 = _mm256_and_si256(_mm256_castps_si256(r1), abs_m);
    __m256i ok1 = _mm256_and_si256(_mm256_cmpgt_epi32(a1, lo), _mm256_cmpgt_epi32(hi, a1));
    return _mm256_movemask_epi8(ok1) == -1;
}

#define SUBSAFE_ROW(IDX, R0, R1)                                                   \
    do {                                                                           \
        uint32_t au_;                                                              \
        memcpy(&au_, a + (IDX), 4);                                                \
        if (!__builtin_expect(((au_ & 0x7fffffffu) - 1u) < 0x007fffffu, 0) ||      \
            !acc16_normal_safe((R0), (R1))) {                                      \
            __m256 av_ = _mm256_broadcast_ss(a + (IDX));                           \
            (R0) = _mm256_add_ps((R0), _mm256_mul_ps(av_, _mm256_load_ps(b)));     \
            (R1) = _mm256_add_ps((R1), _mm256_mul_ps(av_, _mm256_load_ps(b + 8))); \
        }                                                                          \
    } while (0)

static void gemm_6x16_packed_subsafe(size_t kc, const float * restrict a, const float * restrict b,
                                     float * restrict c, size_t ldc, int init_zero,
                                     const uint64_t * restrict sub_bits) {
    __m256 r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51;
    if (init_zero) {
        r00 = r01 = r10 = r11 = r20 = r21 = _mm256_setzero_ps();
        r30 = r31 = r40 = r41 = r50 = r51 = _mm256_setzero_ps();
    } else {
        r00 = _mm256_loadu_ps(c + 0 * ldc);
        r01 = _mm256_loadu_ps(c + 0 * ldc + 8);
        r10 = _mm256_loadu_ps(c + 1 * ldc);
        r11 = _mm256_loadu_ps(c + 1 * ldc + 8);
        r20 = _mm256_loadu_ps(c + 2 * ldc);
        r21 = _mm256_loadu_ps(c + 2 * ldc + 8);
        r30 = _mm256_loadu_ps(c + 3 * ldc);
        r31 = _mm256_loadu_ps(c + 3 * ldc + 8);
        r40 = _mm256_loadu_ps(c + 4 * ldc);
        r41 = _mm256_loadu_ps(c + 4 * ldc + 8);
        r50 = _mm256_loadu_ps(c + 5 * ldc);
        r51 = _mm256_loadu_ps(c + 5 * ldc + 8);
    }

    for (size_t k = 0; k < kc; k++, a += 6, b += 16) {
        if (__builtin_expect(((sub_bits[k >> 6] >> (k & 63)) & 1ULL) == 0, 1)) {
            GEMM_6X16_STEP(a, b);
        } else {
            SUBSAFE_ROW(0, r00, r01);
            SUBSAFE_ROW(1, r10, r11);
            SUBSAFE_ROW(2, r20, r21);
            SUBSAFE_ROW(3, r30, r31);
            SUBSAFE_ROW(4, r40, r41);
            SUBSAFE_ROW(5, r50, r51);
        }
    }

    _mm256_storeu_ps(c + 0 * ldc, r00);
    _mm256_storeu_ps(c + 0 * ldc + 8, r01);
    _mm256_storeu_ps(c + 1 * ldc, r10);
    _mm256_storeu_ps(c + 1 * ldc + 8, r11);
    _mm256_storeu_ps(c + 2 * ldc, r20);
    _mm256_storeu_ps(c + 2 * ldc + 8, r21);
    _mm256_storeu_ps(c + 3 * ldc, r30);
    _mm256_storeu_ps(c + 3 * ldc + 8, r31);
    _mm256_storeu_ps(c + 4 * ldc, r40);
    _mm256_storeu_ps(c + 4 * ldc + 8, r41);
    _mm256_storeu_ps(c + 5 * ldc, r50);
    _mm256_storeu_ps(c + 5 * ldc + 8, r51);
}
#endif

static inline void gemm_mr16_packed(size_t mr, size_t kc, const float * restrict a,
                                    const float * restrict b, float * restrict c, size_t ldc,
                                    int init_zero) {
    if (mr > 3) {
        gemm_6x16_packed(kc, a, b, c, ldc, init_zero);
        return;
    }
    __m256 r00, r01, r10, r11, r20, r21;
    if (init_zero) {
        r00 = r01 = r10 = r11 = r20 = r21 = _mm256_setzero_ps();
    } else {
        r00 = _mm256_loadu_ps(c + 0 * ldc);
        r01 = _mm256_loadu_ps(c + 0 * ldc + 8);
        r10 = mr > 1 ? _mm256_loadu_ps(c + 1 * ldc) : _mm256_setzero_ps();
        r11 = mr > 1 ? _mm256_loadu_ps(c + 1 * ldc + 8) : _mm256_setzero_ps();
        r20 = mr > 2 ? _mm256_loadu_ps(c + 2 * ldc) : _mm256_setzero_ps();
        r21 = mr > 2 ? _mm256_loadu_ps(c + 2 * ldc + 8) : _mm256_setzero_ps();
    }
    for (size_t k = 0; k < kc; k++, a += 6, b += 16) {
        __m256 b0 = _mm256_load_ps(b), b1 = _mm256_load_ps(b + 8), av;
        av = _mm256_broadcast_ss(a + 0);
        r00 = X86_MADD(av, b0, r00);
        r01 = X86_MADD(av, b1, r01);
        if (mr > 1) {
            av = _mm256_broadcast_ss(a + 1);
            r10 = X86_MADD(av, b0, r10);
            r11 = X86_MADD(av, b1, r11);
        }
        if (mr > 2) {
            av = _mm256_broadcast_ss(a + 2);
            r20 = X86_MADD(av, b0, r20);
            r21 = X86_MADD(av, b1, r21);
        }
    }
    _mm256_storeu_ps(c + 0 * ldc, r00);
    _mm256_storeu_ps(c + 0 * ldc + 8, r01);
    if (mr > 1) {
        _mm256_storeu_ps(c + 1 * ldc, r10);
        _mm256_storeu_ps(c + 1 * ldc + 8, r11);
    }
    if (mr > 2) {
        _mm256_storeu_ps(c + 2 * ldc, r20);
        _mm256_storeu_ps(c + 2 * ldc + 8, r21);
    }
}

// ---------------------------------------------------------------------------
// LINEAR M=1 (Exact = ascending-k 32-col GEMV, Fast = zero-transpose 4-row FMA)
// ---------------------------------------------------------------------------

#ifdef VELTA_X86_FAST
static inline float x86_dot_q8_ordered(const float *xf, const int8_t *wr, size_t K) {
    float sum = 0.0f;
    for (size_t k = 0; k < K; k++) sum += xf[k] * (float)wr[k];
    return sum;
}

static inline float x86_dot_f32_ordered(const float *xf, const float *wr, size_t K) {
    float sum = 0.0f;
    for (size_t k = 0; k < K; k++) sum += xf[k] * wr[k];
    return sum;
}
#endif

typedef struct {
    const tensor *w;
    tensor *y;
    const float *xf;
    const float *scale;
    const float *bias;
    size_t K, N;
} x86_linear_m1_job;

#ifdef VELTA_X86_FAST
static void x86_linear_m1_fast_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_linear_m1_job *j = (const x86_linear_m1_job *)arg;
    const tensor *w = j->w;
    tensor *y = j->y;
    const float *xf = j->xf, *scale = j->scale, *bias = j->bias;
    size_t K = j->K, N = j->N;

    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 4;
        size_t nr = N - n0 < 4 ? N - n0 : 4;
        if (nr == 4) {
            __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
            __m256 a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
            __m256 b0 = _mm256_setzero_ps(), b1 = _mm256_setzero_ps();
            __m256 b2 = _mm256_setzero_ps(), b3 = _mm256_setzero_ps();
            size_t k = 0;
            if (w->type == Q8) {
                const int8_t *w0 = (const int8_t *)w->data + (n0 + 0) * K;
                const int8_t *w1 = (const int8_t *)w->data + (n0 + 1) * K;
                const int8_t *w2 = (const int8_t *)w->data + (n0 + 2) * K;
                const int8_t *w3 = (const int8_t *)w->data + (n0 + 3) * K;
                for (; k + 16 <= K; k += 16) {
                    __m256 x0 = _mm256_loadu_ps(xf + k);
                    __m256 x1 = _mm256_loadu_ps(xf + k + 8);
                    __m128i q0 = _mm_loadu_si128((const __m128i *)(w0 + k));
                    a0 = _mm256_fmadd_ps(x0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0)), a0);
                    b0 = _mm256_fmadd_ps(
                        x1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0, 8))), b0);
                    __m128i q1 = _mm_loadu_si128((const __m128i *)(w1 + k));
                    a1 = _mm256_fmadd_ps(x0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1)), a1);
                    b1 = _mm256_fmadd_ps(
                        x1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q1, 8))), b1);
                    __m128i q2 = _mm_loadu_si128((const __m128i *)(w2 + k));
                    a2 = _mm256_fmadd_ps(x0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2)), a2);
                    b2 = _mm256_fmadd_ps(
                        x1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q2, 8))), b2);
                    __m128i q3 = _mm_loadu_si128((const __m128i *)(w3 + k));
                    a3 = _mm256_fmadd_ps(x0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3)), a3);
                    b3 = _mm256_fmadd_ps(
                        x1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q3, 8))), b3);
                }
                float s0 = hsum256_ps(_mm256_add_ps(a0, b0)), s1 = hsum256_ps(_mm256_add_ps(a1, b1));
                float s2 = hsum256_ps(_mm256_add_ps(a2, b2)), s3 = hsum256_ps(_mm256_add_ps(a3, b3));
                for (; k < K; k++) {
                    float xv = xf[k];
                    s0 += xv * (float)w0[k];
                    s1 += xv * (float)w1[k];
                    s2 += xv * (float)w2[k];
                    s3 += xv * (float)w3[k];
                }
                float out4[4] = {s0, s1, s2, s3};
                const int8_t *w4[4] = {w0, w1, w2, w3};
                for (size_t r = 0; r < 4; r++) {
                    float v = out4[r];
                    if (__builtin_expect(!isfinite(v), 0)) v = x86_dot_q8_ordered(xf, w4[r], K);
                    if (scale) v *= scale[n0 + r];
                    if (bias) v += bias[n0 + r];
                    velta_writef(y, n0 + r, v);
                }
            } else {
                const float *w0 = (const float *)w->data + (n0 + 0) * K;
                const float *w1 = (const float *)w->data + (n0 + 1) * K;
                const float *w2 = (const float *)w->data + (n0 + 2) * K;
                const float *w3 = (const float *)w->data + (n0 + 3) * K;
                for (; k + 16 <= K; k += 16) {
                    __m256 x0 = _mm256_loadu_ps(xf + k);
                    __m256 x1 = _mm256_loadu_ps(xf + k + 8);
                    a0 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w0 + k), a0);
                    b0 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w0 + k + 8), b0);
                    a1 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w1 + k), a1);
                    b1 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w1 + k + 8), b1);
                    a2 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w2 + k), a2);
                    b2 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w2 + k + 8), b2);
                    a3 = _mm256_fmadd_ps(x0, _mm256_loadu_ps(w3 + k), a3);
                    b3 = _mm256_fmadd_ps(x1, _mm256_loadu_ps(w3 + k + 8), b3);
                }
                float s0 = hsum256_ps(_mm256_add_ps(a0, b0)), s1 = hsum256_ps(_mm256_add_ps(a1, b1));
                float s2 = hsum256_ps(_mm256_add_ps(a2, b2)), s3 = hsum256_ps(_mm256_add_ps(a3, b3));
                for (; k < K; k++) {
                    float xv = xf[k];
                    s0 += xv * w0[k];
                    s1 += xv * w1[k];
                    s2 += xv * w2[k];
                    s3 += xv * w3[k];
                }
                float out4[4] = {s0, s1, s2, s3};
                const float *w4[4] = {w0, w1, w2, w3};
                for (size_t r = 0; r < 4; r++) {
                    float v = out4[r];
                    if (__builtin_expect(!isfinite(v), 0)) v = x86_dot_f32_ordered(xf, w4[r], K);
                    if (scale) v *= scale[n0 + r];
                    if (bias) v += bias[n0 + r];
                    velta_writef(y, n0 + r, v);
                }
            }
        } else {
            for (size_t r = 0; r < nr; r++) {
                __m256 acc = _mm256_setzero_ps();
                size_t k = 0;
                float sum;
                if (w->type == Q8) {
                    const int8_t *wr = (const int8_t *)w->data + (n0 + r) * K;
                    for (; k + 8 <= K; k += 8) {
                        __m256 xv = _mm256_loadu_ps(xf + k);
                        __m256 wv = _mm256_cvtepi32_ps(
                            _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(wr + k))));
                        acc = _mm256_fmadd_ps(xv, wv, acc);
                    }
                    sum = hsum256_ps(acc);
                    for (; k < K; k++) sum += xf[k] * (float)wr[k];
                    if (__builtin_expect(!isfinite(sum), 0)) sum = x86_dot_q8_ordered(xf, wr, K);
                } else {
                    const float *wr = (const float *)w->data + (n0 + r) * K;
                    for (; k + 8 <= K; k += 8)
                        acc = _mm256_fmadd_ps(_mm256_loadu_ps(xf + k), _mm256_loadu_ps(wr + k), acc);
                    sum = hsum256_ps(acc);
                    for (; k < K; k++) sum += xf[k] * wr[k];
                    if (__builtin_expect(!isfinite(sum), 0)) sum = x86_dot_f32_ordered(xf, wr, K);
                }
                if (scale) sum *= scale[n0 + r];
                if (bias) sum += bias[n0 + r];
                velta_writef(y, n0 + r, sum);
            }
        }
    }
}
#else
static void x86_linear_m1_exact_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_linear_m1_job *j = (const x86_linear_m1_job *)arg;
    const tensor *w = j->w;
    tensor *y = j->y;
    const float *xf = j->xf, *scale = j->scale, *bias = j->bias;
    size_t K = j->K, N = j->N;

    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 32;
        size_t nc = N - n0 < 32 ? N - n0 : 32;
        if (nc == 32) {
            __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();
            _Alignas(32) float b_blk[8 * 32];
            size_t k = 0;
            for (; k + 8 <= K; k += 8) {
                if (w->type == Q8) {
                    const int8_t *wp = (const int8_t *)w->data + k;
                    for (int g = 0; g < 4; g++) {
                        const int8_t *wg = wp + (n0 + (size_t)g * 8) * K;
                        __m128i r0 = _mm_loadl_epi64((const __m128i *)(wg + 0 * K));
                        __m128i r1 = _mm_loadl_epi64((const __m128i *)(wg + 1 * K));
                        __m128i r2 = _mm_loadl_epi64((const __m128i *)(wg + 2 * K));
                        __m128i r3 = _mm_loadl_epi64((const __m128i *)(wg + 3 * K));
                        __m128i r4 = _mm_loadl_epi64((const __m128i *)(wg + 4 * K));
                        __m128i r5 = _mm_loadl_epi64((const __m128i *)(wg + 5 * K));
                        __m128i r6 = _mm_loadl_epi64((const __m128i *)(wg + 6 * K));
                        __m128i r7 = _mm_loadl_epi64((const __m128i *)(wg + 7 * K));
                        __m128i t0 = _mm_unpacklo_epi8(r0, r1), t1 = _mm_unpacklo_epi8(r2, r3);
                        __m128i t2 = _mm_unpacklo_epi8(r4, r5), t3 = _mm_unpacklo_epi8(r6, r7);
                        __m128i u0 = _mm_unpacklo_epi16(t0, t1), u1 = _mm_unpackhi_epi16(t0, t1);
                        __m128i u2 = _mm_unpacklo_epi16(t2, t3), u3 = _mm_unpackhi_epi16(t2, t3);
                        __m128i c01 = _mm_unpacklo_epi32(u0, u2), c23 = _mm_unpackhi_epi32(u0, u2);
                        __m128i c45 = _mm_unpacklo_epi32(u1, u3), c67 = _mm_unpackhi_epi32(u1, u3);
                        float *d = b_blk + g * 8;
                        _mm256_store_ps(d + 0 * 32, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c01)));
                        _mm256_store_ps(
                            d + 1 * 32,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c01, 8))));
                        _mm256_store_ps(d + 2 * 32, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c23)));
                        _mm256_store_ps(
                            d + 3 * 32,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c23, 8))));
                        _mm256_store_ps(d + 4 * 32, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c45)));
                        _mm256_store_ps(
                            d + 5 * 32,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c45, 8))));
                        _mm256_store_ps(d + 6 * 32, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c67)));
                        _mm256_store_ps(
                            d + 7 * 32,
                            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c67, 8))));
                    }
                } else {
                    const float *wp = (const float *)w->data + k;
                    for (int g = 0; g < 4; g++) {
                        const float *wg = wp + (n0 + (size_t)g * 8) * K;
                        __m256 r0 = _mm256_loadu_ps(wg + 0 * K), r1 = _mm256_loadu_ps(wg + 1 * K);
                        __m256 r2 = _mm256_loadu_ps(wg + 2 * K), r3 = _mm256_loadu_ps(wg + 3 * K);
                        __m256 r4 = _mm256_loadu_ps(wg + 4 * K), r5 = _mm256_loadu_ps(wg + 5 * K);
                        __m256 r6 = _mm256_loadu_ps(wg + 6 * K), r7 = _mm256_loadu_ps(wg + 7 * K);
                        x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
                        float *d = b_blk + g * 8;
                        _mm256_store_ps(d + 0 * 32, r0);
                        _mm256_store_ps(d + 1 * 32, r1);
                        _mm256_store_ps(d + 2 * 32, r2);
                        _mm256_store_ps(d + 3 * 32, r3);
                        _mm256_store_ps(d + 4 * 32, r4);
                        _mm256_store_ps(d + 5 * 32, r5);
                        _mm256_store_ps(d + 6 * 32, r6);
                        _mm256_store_ps(d + 7 * 32, r7);
                    }
                }
                for (int t = 0; t < 8; t++) {
                    __m256 xv = _mm256_broadcast_ss(xf + k + t);
                    const float *d = b_blk + t * 32;
                    acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(xv, _mm256_load_ps(d + 0)));
                    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(xv, _mm256_load_ps(d + 8)));
                    acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(xv, _mm256_load_ps(d + 16)));
                    acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(xv, _mm256_load_ps(d + 24)));
                }
            }
            _Alignas(32) float out32[32];
            _mm256_store_ps(out32 + 0, acc0);
            _mm256_store_ps(out32 + 8, acc1);
            _mm256_store_ps(out32 + 16, acc2);
            _mm256_store_ps(out32 + 24, acc3);
            for (; k < K; k++) {
                float xv = xf[k];
                if (w->type == Q8) {
                    const int8_t *wp = (const int8_t *)w->data + k;
                    for (size_t i = 0; i < 32; i++) out32[i] += xv * (float)wp[(n0 + i) * K];
                } else {
                    const float *wp = (const float *)w->data + k;
                    for (size_t i = 0; i < 32; i++) out32[i] += xv * wp[(n0 + i) * K];
                }
            }
            x86_store_linear_row(y, 0, n0, 16, out32, scale, bias);
            x86_store_linear_row(y, 0, n0 + 16, 16, out32 + 16, scale, bias);
        } else {
            for (size_t i = 0; i < nc; i++) {
                float sum = 0.0f;
                if (w->type == Q8) {
                    const int8_t *wr = (const int8_t *)w->data + (n0 + i) * K;
                    for (size_t k = 0; k < K; k++) sum += xf[k] * (float)wr[k];
                } else {
                    const float *wr = (const float *)w->data + (n0 + i) * K;
                    for (size_t k = 0; k < K; k++) sum += xf[k] * wr[k];
                }
                if (scale) sum *= scale[n0 + i];
                if (bias) sum += bias[n0 + i];
                velta_writef(y, n0 + i, sum);
            }
        }
    }
}
#endif

static const char *x86_linear_m1(const kernel_call *c, const float *xf, size_t K, size_t N) {
    const step *s = c->s;
    const tensor *w = &s->weight;
    tensor *y = c->out;
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;
    size_t work = N * K;

    x86_linear_m1_job job = {w, y, xf, scale, bias, K, N};
#ifdef VELTA_X86_FAST
    size_t n_blocks = (N + 3) / 4;
    velta_parallel_for(work >= 32768 ? c->threads : 1, n_blocks, x86_linear_m1_fast_work, &job);
#else
    size_t n_blocks = (N + 31) / 32;
    velta_parallel_for(work >= 65536 ? c->threads : 1, n_blocks, x86_linear_m1_exact_work, &job);
#endif
    return NULL;
}

// ---------------------------------------------------------------------------
// LINEAR Q4 (M=1 + tiled 6x16 GEMM)
// ---------------------------------------------------------------------------

#ifdef VELTA_X86_FAST
static inline __m256 q4_dot32_fma(const uint8_t *w16, const __m256 x0, const __m256 x1,
                                  const __m256 x2, const __m256 x3, __m128i lut, __m128i m0f,
                                  __m256 acc) {
    __m128i raw = _mm_loadu_si128((const __m128i *)w16);
    __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(raw, m0f));
    __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), m0f));
    __m128i k0 = _mm_unpacklo_epi8(lo, hi);
    __m128i k1 = _mm_unpackhi_epi8(lo, hi);
    acc = _mm256_fmadd_ps(x0, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k0)), acc);
    acc = _mm256_fmadd_ps(x1, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k0, 8))), acc);
    acc = _mm256_fmadd_ps(x2, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(k1)), acc);
    acc = _mm256_fmadd_ps(x3, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(k1, 8))), acc);
    return acc;
}
#endif

#ifdef VELTA_X86_FAST
static inline float x86_q4_group_sum_fast(const uint8_t *wg, const float *xg, __m256 p) {
    float s = hsum256_ps(p);
    if (__builtin_expect(isfinite(s), 1)) return s;
    float exact = 0.0f;
    for (size_t t = 0; t < Q4_GROUP; t++) {
        int nib = (wg[t >> 1] >> ((t & 1u) * 4)) & 15;
        exact += xg[t] * (float)((nib ^ 8) - 8);
    }
    return exact;
}
#endif

typedef struct {
    const uint8_t *wd;
    const uint16_t *ws;
    const float *bias;
    const float *xf;
    tensor *y;
    size_t K, N, stride, n_groups;
#ifdef VELTA_X86_FAST
    size_t full_groups, tail_k;
#endif
} x86_linear_q4_m1_job;

#ifdef VELTA_X86_FAST
static void x86_linear_q4_m1_fast_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_linear_q4_m1_job *j = (const x86_linear_q4_m1_job *)arg;
    const uint8_t *wd = j->wd;
    const uint16_t *ws = j->ws;
    const float *bias = j->bias, *xf = j->xf;
    tensor *y = j->y;
    size_t N = j->N, stride = j->stride, n_groups = j->n_groups;
    size_t full_groups = j->full_groups, tail_k = j->tail_k;

    unsigned saved_csr = _mm_getcsr();
    _mm_setcsr(saved_csr | 0x8040u);
    const __m128i lut = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, -8, -7, -6, -5, -4, -3, -2, -1);
    const __m128i m0f = _mm_set1_epi8(0x0f);
    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 4;
        size_t nr = N - n0 < 4 ? N - n0 : 4;
        if (nr == 4) {
            const uint8_t *w0 = wd + (n0 + 0) * stride, *w1 = wd + (n0 + 1) * stride;
            const uint8_t *w2 = wd + (n0 + 2) * stride, *w3 = wd + (n0 + 3) * stride;
            const uint16_t *s0 = ws + (n0 + 0) * n_groups, *s1 = ws + (n0 + 1) * n_groups;
            const uint16_t *s2 = ws + (n0 + 2) * n_groups, *s3 = ws + (n0 + 3) * n_groups;
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            for (size_t g = 0; g < full_groups; g++) {
                const float *xg = xf + g * Q4_GROUP;
                size_t bo = g * (Q4_GROUP / 2);
                __m256 x0 = _mm256_loadu_ps(xg + 0), x1 = _mm256_loadu_ps(xg + 8);
                __m256 x2 = _mm256_loadu_ps(xg + 16), x3 = _mm256_loadu_ps(xg + 24);
                __m256 x4 = _mm256_loadu_ps(xg + 32), x5 = _mm256_loadu_ps(xg + 40);
                __m256 x6 = _mm256_loadu_ps(xg + 48), x7 = _mm256_loadu_ps(xg + 56);
                __m256 p0 = q4_dot32_fma(w0 + bo, x0, x1, x2, x3, lut, m0f, _mm256_setzero_ps());
                p0 = q4_dot32_fma(w0 + bo + 16, x4, x5, x6, x7, lut, m0f, p0);
                __m256 p1 = q4_dot32_fma(w1 + bo, x0, x1, x2, x3, lut, m0f, _mm256_setzero_ps());
                p1 = q4_dot32_fma(w1 + bo + 16, x4, x5, x6, x7, lut, m0f, p1);
                __m256 p2 = q4_dot32_fma(w2 + bo, x0, x1, x2, x3, lut, m0f, _mm256_setzero_ps());
                p2 = q4_dot32_fma(w2 + bo + 16, x4, x5, x6, x7, lut, m0f, p2);
                __m256 p3 = q4_dot32_fma(w3 + bo, x0, x1, x2, x3, lut, m0f, _mm256_setzero_ps());
                p3 = q4_dot32_fma(w3 + bo + 16, x4, x5, x6, x7, lut, m0f, p3);
                t0 += x86_q4_group_sum_fast(w0 + bo, xg, p0) * velta_decode(s0[g]);
                t1 += x86_q4_group_sum_fast(w1 + bo, xg, p1) * velta_decode(s1[g]);
                t2 += x86_q4_group_sum_fast(w2 + bo, xg, p2) * velta_decode(s2[g]);
                t3 += x86_q4_group_sum_fast(w3 + bo, xg, p3) * velta_decode(s3[g]);
            }
            if (tail_k) {
                size_t g = full_groups, k0 = g * Q4_GROUP, bo = g * (Q4_GROUP / 2);
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                for (size_t t = 0; t < tail_k; t++) {
                    float xv = xf[k0 + t];
                    size_t bi = bo + (t >> 1);
                    int sh = (int)(t & 1u) * 4;
                    p0 += xv * (float)((((w0[bi] >> sh) & 15) ^ 8) - 8);
                    p1 += xv * (float)((((w1[bi] >> sh) & 15) ^ 8) - 8);
                    p2 += xv * (float)((((w2[bi] >> sh) & 15) ^ 8) - 8);
                    p3 += xv * (float)((((w3[bi] >> sh) & 15) ^ 8) - 8);
                }
                t0 += p0 * velta_decode(s0[g]);
                t1 += p1 * velta_decode(s1[g]);
                t2 += p2 * velta_decode(s2[g]);
                t3 += p3 * velta_decode(s3[g]);
            }
            float out4[4] = {t0, t1, t2, t3};
            for (size_t r = 0; r < 4; r++) {
                float v = out4[r];
                if (bias) v += bias[n0 + r];
                velta_writef(y, n0 + r, v);
            }
        } else {
            for (size_t r = 0; r < nr; r++) {
                const uint8_t *wr = wd + (n0 + r) * stride;
                const uint16_t *sr = ws + (n0 + r) * n_groups;
                float total = 0.0f;
                for (size_t g = 0; g < full_groups; g++) {
                    const float *xg = xf + g * Q4_GROUP;
                    size_t bo = g * (Q4_GROUP / 2);
                    __m256 p = q4_dot32_fma(wr + bo, _mm256_loadu_ps(xg + 0),
                                            _mm256_loadu_ps(xg + 8), _mm256_loadu_ps(xg + 16),
                                            _mm256_loadu_ps(xg + 24), lut, m0f,
                                            _mm256_setzero_ps());
                    p = q4_dot32_fma(wr + bo + 16, _mm256_loadu_ps(xg + 32),
                                     _mm256_loadu_ps(xg + 40), _mm256_loadu_ps(xg + 48),
                                     _mm256_loadu_ps(xg + 56), lut, m0f, p);
                    total += x86_q4_group_sum_fast(wr + bo, xg, p) * velta_decode(sr[g]);
                }
                if (tail_k) {
                    size_t g = full_groups, k0 = g * Q4_GROUP;
                    const uint8_t *wg = wr + g * (Q4_GROUP / 2);
                    float partial = 0.0f;
                    for (size_t t = 0; t < tail_k; t++) {
                        int nib = (wg[t >> 1] >> ((t & 1u) * 4)) & 15;
                        partial += xf[k0 + t] * (float)((nib ^ 8) - 8);
                    }
                    total += partial * velta_decode(sr[g]);
                }
                if (bias) total += bias[n0 + r];
                velta_writef(y, n0 + r, total);
            }
        }
    }
    _mm_setcsr(saved_csr);
}
#else
static void x86_linear_q4_m1_exact_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_linear_q4_m1_job *j = (const x86_linear_q4_m1_job *)arg;
    const uint8_t *wd = j->wd;
    const uint16_t *ws = j->ws;
    const float *bias = j->bias, *xf = j->xf;
    tensor *y = j->y;
    size_t K = j->K, N = j->N, stride = j->stride, n_groups = j->n_groups;

    for (size_t nb = start; nb < end; nb++) {
        size_t n0 = nb * 32;
        size_t nc = N - n0 < 32 ? N - n0 : 32;
        if (nc == 32) {
            __m256 tot0 = _mm256_setzero_ps(), tot1 = _mm256_setzero_ps();
            __m256 tot2 = _mm256_setzero_ps(), tot3 = _mm256_setzero_ps();
            _Alignas(32) float b0[Q4_GROUP * 16];
            _Alignas(32) float b1[Q4_GROUP * 16];
            for (size_t g = 0; g < n_groups; g++) {
                size_t k0 = g * Q4_GROUP;
                size_t glen = K - k0 < Q4_GROUP ? K - k0 : Q4_GROUP;
                x86_pack_b16_q4(wd + (n0 + 0) * stride + g * (Q4_GROUP / 2), stride, glen, b0);
                x86_pack_b16_q4(wd + (n0 + 16) * stride + g * (Q4_GROUP / 2), stride, glen, b1);
                __m256 p0 = _mm256_setzero_ps(), p1 = _mm256_setzero_ps();
                __m256 p2 = _mm256_setzero_ps(), p3 = _mm256_setzero_ps();
                for (size_t t = 0; t < glen; t++) {
                    __m256 xv = _mm256_broadcast_ss(xf + k0 + t);
                    const float *d0 = b0 + t * 16, *d1 = b1 + t * 16;
                    p0 = _mm256_add_ps(p0, _mm256_mul_ps(xv, _mm256_load_ps(d0 + 0)));
                    p1 = _mm256_add_ps(p1, _mm256_mul_ps(xv, _mm256_load_ps(d0 + 8)));
                    p2 = _mm256_add_ps(p2, _mm256_mul_ps(xv, _mm256_load_ps(d1 + 0)));
                    p3 = _mm256_add_ps(p3, _mm256_mul_ps(xv, _mm256_load_ps(d1 + 8)));
                }
                _Alignas(32) uint16_t su[32];
                const uint16_t *sp = ws + n0 * n_groups + g;
                for (size_t i = 0; i < 32; i++) su[i] = sp[i * n_groups];
                __m256 sc0 = x86_decode_avx2(_mm_load_si128((const __m128i *)(su + 0)));
                __m256 sc1 = x86_decode_avx2(_mm_load_si128((const __m128i *)(su + 8)));
                __m256 sc2 = x86_decode_avx2(_mm_load_si128((const __m128i *)(su + 16)));
                __m256 sc3 = x86_decode_avx2(_mm_load_si128((const __m128i *)(su + 24)));
                tot0 = _mm256_add_ps(tot0, _mm256_mul_ps(p0, sc0));
                tot1 = _mm256_add_ps(tot1, _mm256_mul_ps(p1, sc1));
                tot2 = _mm256_add_ps(tot2, _mm256_mul_ps(p2, sc2));
                tot3 = _mm256_add_ps(tot3, _mm256_mul_ps(p3, sc3));
            }
            _Alignas(32) float out32[32];
            _mm256_store_ps(out32 + 0, tot0);
            _mm256_store_ps(out32 + 8, tot1);
            _mm256_store_ps(out32 + 16, tot2);
            _mm256_store_ps(out32 + 24, tot3);
            x86_store_linear_row(y, 0, n0, 16, out32, NULL, bias);
            x86_store_linear_row(y, 0, n0 + 16, 16, out32 + 16, NULL, bias);
        } else {
            for (size_t i = 0; i < nc; i++) {
                const uint8_t *wr = wd + (n0 + i) * stride;
                const uint16_t *sr = ws + (n0 + i) * n_groups;
                float total = 0.0f;
                for (size_t g = 0; g < n_groups; g++) {
                    size_t k0 = g * Q4_GROUP;
                    size_t glen = K - k0 < Q4_GROUP ? K - k0 : Q4_GROUP;
                    const uint8_t *wg = wr + g * (Q4_GROUP / 2);
                    float partial = 0.0f;
                    for (size_t t = 0; t < glen; t++) {
                        int nib = (wg[t >> 1] >> ((t & 1u) * 4)) & 15;
                        partial += xf[k0 + t] * (float)((nib ^ 8) - 8);
                    }
                    total += partial * velta_decode(sr[g]);
                }
                if (bias) total += bias[n0 + i];
                velta_writef(y, n0 + i, total);
            }
        }
    }
}
#endif

static const char *x86_linear_q4_m1(const kernel_call *c, const float *xf, size_t K, size_t N) {
    const step *s = c->s;
    const tensor *w = &s->weight;
    tensor *y = c->out;
    const uint8_t *wd = (const uint8_t *)w->data;
    const uint16_t *ws = w->q4_scale;
    const float *bias = (const float *)s->bias.data;
    size_t stride = q4_stride(K);
    size_t n_groups = q4_groups(K);
    size_t work = N * K;

#ifdef VELTA_X86_FAST
    size_t full_groups = K / Q4_GROUP;
    size_t tail_k = K - full_groups * Q4_GROUP;
    size_t n_blocks = (N + 3) / 4;
    x86_linear_q4_m1_job job = {
        wd, ws, bias, xf, y, K, N, stride, n_groups, full_groups, tail_k,
    };
    velta_parallel_for(work >= 32768 ? c->threads : 1, n_blocks, x86_linear_q4_m1_fast_work, &job);
#else
    size_t n_blocks = (N + 31) / 32;
    x86_linear_q4_m1_job job = {wd, ws, bias, xf, y, K, N, stride, n_groups};
    velta_parallel_for(work >= 65536 ? c->threads : 1, n_blocks, x86_linear_q4_m1_exact_work, &job);
#endif
    return NULL;
}

static __attribute__((noinline)) void gemm_6x16_q4_group(size_t kc, const float * restrict a,
                                                         const float * restrict b,
                                                         const float * restrict sc,
                                                         float * restrict c, int init_zero) {
    __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
    __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
    __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
    __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
    __m256 r40 = _mm256_setzero_ps(), r41 = _mm256_setzero_ps();
    __m256 r50 = _mm256_setzero_ps(), r51 = _mm256_setzero_ps();

#ifdef VELTA_X86_FAST
    size_t k = 0;
    for (; k + 4 <= kc; k += 4, a += 24, b += 64) {
        GEMM_6X16_STEP(a + 0, b + 0);
        GEMM_6X16_STEP(a + 6, b + 16);
        GEMM_6X16_STEP(a + 12, b + 32);
        GEMM_6X16_STEP(a + 18, b + 48);
    }
    for (; k < kc; k++, a += 6, b += 16) GEMM_6X16_STEP(a, b);
#else
    const float *b_end = b + kc * 16;
    for (; b != b_end; a += 6, b += 16) GEMM_6X16_STEP(a, b);
#endif

    __m256 sc0 = _mm256_load_ps(sc);
    __m256 sc1 = _mm256_load_ps(sc + 8);
    if (init_zero) {
#ifdef VELTA_X86_FAST
        _mm256_store_ps(c + 0 * 16 + 0, _mm256_mul_ps(r00, sc0));
        _mm256_store_ps(c + 0 * 16 + 8, _mm256_mul_ps(r01, sc1));
        _mm256_store_ps(c + 1 * 16 + 0, _mm256_mul_ps(r10, sc0));
        _mm256_store_ps(c + 1 * 16 + 8, _mm256_mul_ps(r11, sc1));
        _mm256_store_ps(c + 2 * 16 + 0, _mm256_mul_ps(r20, sc0));
        _mm256_store_ps(c + 2 * 16 + 8, _mm256_mul_ps(r21, sc1));
        _mm256_store_ps(c + 3 * 16 + 0, _mm256_mul_ps(r30, sc0));
        _mm256_store_ps(c + 3 * 16 + 8, _mm256_mul_ps(r31, sc1));
        _mm256_store_ps(c + 4 * 16 + 0, _mm256_mul_ps(r40, sc0));
        _mm256_store_ps(c + 4 * 16 + 8, _mm256_mul_ps(r41, sc1));
        _mm256_store_ps(c + 5 * 16 + 0, _mm256_mul_ps(r50, sc0));
        _mm256_store_ps(c + 5 * 16 + 8, _mm256_mul_ps(r51, sc1));
#else
        static const float z0 = 0.0f;
        __m256 z = _mm256_broadcast_ss(&z0);
        _mm256_store_ps(c + 0 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r00, sc0)));
        _mm256_store_ps(c + 0 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r01, sc1)));
        _mm256_store_ps(c + 1 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r10, sc0)));
        _mm256_store_ps(c + 1 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r11, sc1)));
        _mm256_store_ps(c + 2 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r20, sc0)));
        _mm256_store_ps(c + 2 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r21, sc1)));
        _mm256_store_ps(c + 3 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r30, sc0)));
        _mm256_store_ps(c + 3 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r31, sc1)));
        _mm256_store_ps(c + 4 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r40, sc0)));
        _mm256_store_ps(c + 4 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r41, sc1)));
        _mm256_store_ps(c + 5 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r50, sc0)));
        _mm256_store_ps(c + 5 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r51, sc1)));
#endif
    } else {
        _mm256_store_ps(c + 0 * 16 + 0, X86_MADD(r00, sc0, _mm256_load_ps(c + 0 * 16 + 0)));
        _mm256_store_ps(c + 0 * 16 + 8, X86_MADD(r01, sc1, _mm256_load_ps(c + 0 * 16 + 8)));
        _mm256_store_ps(c + 1 * 16 + 0, X86_MADD(r10, sc0, _mm256_load_ps(c + 1 * 16 + 0)));
        _mm256_store_ps(c + 1 * 16 + 8, X86_MADD(r11, sc1, _mm256_load_ps(c + 1 * 16 + 8)));
        _mm256_store_ps(c + 2 * 16 + 0, X86_MADD(r20, sc0, _mm256_load_ps(c + 2 * 16 + 0)));
        _mm256_store_ps(c + 2 * 16 + 8, X86_MADD(r21, sc1, _mm256_load_ps(c + 2 * 16 + 8)));
        _mm256_store_ps(c + 3 * 16 + 0, X86_MADD(r30, sc0, _mm256_load_ps(c + 3 * 16 + 0)));
        _mm256_store_ps(c + 3 * 16 + 8, X86_MADD(r31, sc1, _mm256_load_ps(c + 3 * 16 + 8)));
        _mm256_store_ps(c + 4 * 16 + 0, X86_MADD(r40, sc0, _mm256_load_ps(c + 4 * 16 + 0)));
        _mm256_store_ps(c + 4 * 16 + 8, X86_MADD(r41, sc1, _mm256_load_ps(c + 4 * 16 + 8)));
        _mm256_store_ps(c + 5 * 16 + 0, X86_MADD(r50, sc0, _mm256_load_ps(c + 5 * 16 + 0)));
        _mm256_store_ps(c + 5 * 16 + 8, X86_MADD(r51, sc1, _mm256_load_ps(c + 5 * 16 + 8)));
    }
}

#ifndef VELTA_X86_FAST
static void gemm_6x16_q4_group_subsafe(size_t kc, const float * restrict a,
                                       const float * restrict b, const float * restrict sc,
                                       float * restrict c, int init_zero, uint64_t sub_mask) {
    __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
    __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
    __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
    __m256 r30 = _mm256_setzero_ps(), r31 = _mm256_setzero_ps();
    __m256 r40 = _mm256_setzero_ps(), r41 = _mm256_setzero_ps();
    __m256 r50 = _mm256_setzero_ps(), r51 = _mm256_setzero_ps();

    for (size_t k = 0; k < kc; k++, a += 6, b += 16) {
        if (__builtin_expect(((sub_mask >> k) & 1ULL) == 0, 1)) {
            GEMM_6X16_STEP(a, b);
        } else {
            SUBSAFE_ROW(0, r00, r01);
            SUBSAFE_ROW(1, r10, r11);
            SUBSAFE_ROW(2, r20, r21);
            SUBSAFE_ROW(3, r30, r31);
            SUBSAFE_ROW(4, r40, r41);
            SUBSAFE_ROW(5, r50, r51);
        }
    }

    __m256 sc0 = _mm256_load_ps(sc);
    __m256 sc1 = _mm256_load_ps(sc + 8);
    if (init_zero) {
        static const float z0 = 0.0f;
        __m256 z = _mm256_broadcast_ss(&z0);
        _mm256_store_ps(c + 0 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r00, sc0)));
        _mm256_store_ps(c + 0 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r01, sc1)));
        _mm256_store_ps(c + 1 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r10, sc0)));
        _mm256_store_ps(c + 1 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r11, sc1)));
        _mm256_store_ps(c + 2 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r20, sc0)));
        _mm256_store_ps(c + 2 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r21, sc1)));
        _mm256_store_ps(c + 3 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r30, sc0)));
        _mm256_store_ps(c + 3 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r31, sc1)));
        _mm256_store_ps(c + 4 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r40, sc0)));
        _mm256_store_ps(c + 4 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r41, sc1)));
        _mm256_store_ps(c + 5 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r50, sc0)));
        _mm256_store_ps(c + 5 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r51, sc1)));
    } else {
        _mm256_store_ps(c + 0 * 16 + 0,
                        _mm256_add_ps(_mm256_load_ps(c + 0 * 16 + 0), _mm256_mul_ps(r00, sc0)));
        _mm256_store_ps(c + 0 * 16 + 8,
                        _mm256_add_ps(_mm256_load_ps(c + 0 * 16 + 8), _mm256_mul_ps(r01, sc1)));
        _mm256_store_ps(c + 1 * 16 + 0,
                        _mm256_add_ps(_mm256_load_ps(c + 1 * 16 + 0), _mm256_mul_ps(r10, sc0)));
        _mm256_store_ps(c + 1 * 16 + 8,
                        _mm256_add_ps(_mm256_load_ps(c + 1 * 16 + 8), _mm256_mul_ps(r11, sc1)));
        _mm256_store_ps(c + 2 * 16 + 0,
                        _mm256_add_ps(_mm256_load_ps(c + 2 * 16 + 0), _mm256_mul_ps(r20, sc0)));
        _mm256_store_ps(c + 2 * 16 + 8,
                        _mm256_add_ps(_mm256_load_ps(c + 2 * 16 + 8), _mm256_mul_ps(r21, sc1)));
        _mm256_store_ps(c + 3 * 16 + 0,
                        _mm256_add_ps(_mm256_load_ps(c + 3 * 16 + 0), _mm256_mul_ps(r30, sc0)));
        _mm256_store_ps(c + 3 * 16 + 8,
                        _mm256_add_ps(_mm256_load_ps(c + 3 * 16 + 8), _mm256_mul_ps(r31, sc1)));
        _mm256_store_ps(c + 4 * 16 + 0,
                        _mm256_add_ps(_mm256_load_ps(c + 4 * 16 + 0), _mm256_mul_ps(r40, sc0)));
        _mm256_store_ps(c + 4 * 16 + 8,
                        _mm256_add_ps(_mm256_load_ps(c + 4 * 16 + 8), _mm256_mul_ps(r41, sc1)));
        _mm256_store_ps(c + 5 * 16 + 0,
                        _mm256_add_ps(_mm256_load_ps(c + 5 * 16 + 0), _mm256_mul_ps(r50, sc0)));
        _mm256_store_ps(c + 5 * 16 + 8,
                        _mm256_add_ps(_mm256_load_ps(c + 5 * 16 + 8), _mm256_mul_ps(r51, sc1)));
    }
}
#undef SUBSAFE_ROW
#else
static __attribute__((noinline)) void gemm_6x16_q4_packed_fma(size_t kc, const float * restrict a,
                                                              const float * restrict b,
                                                              float * restrict c, int init_zero) {
    __m256 r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51;
    if (init_zero) {
        r00 = r01 = r10 = r11 = r20 = r21 = _mm256_setzero_ps();
        r30 = r31 = r40 = r41 = r50 = r51 = _mm256_setzero_ps();
    } else {
        r00 = _mm256_load_ps(c + 0 * 16);
        r01 = _mm256_load_ps(c + 0 * 16 + 8);
        r10 = _mm256_load_ps(c + 1 * 16);
        r11 = _mm256_load_ps(c + 1 * 16 + 8);
        r20 = _mm256_load_ps(c + 2 * 16);
        r21 = _mm256_load_ps(c + 2 * 16 + 8);
        r30 = _mm256_load_ps(c + 3 * 16);
        r31 = _mm256_load_ps(c + 3 * 16 + 8);
        r40 = _mm256_load_ps(c + 4 * 16);
        r41 = _mm256_load_ps(c + 4 * 16 + 8);
        r50 = _mm256_load_ps(c + 5 * 16);
        r51 = _mm256_load_ps(c + 5 * 16 + 8);
    }

    const float *b_end = b + kc * 16;
    for (; b != b_end; a += 6, b += 16) GEMM_6X16_STEP(a, b);

    _mm256_store_ps(c + 0 * 16, r00);
    _mm256_store_ps(c + 0 * 16 + 8, r01);
    _mm256_store_ps(c + 1 * 16, r10);
    _mm256_store_ps(c + 1 * 16 + 8, r11);
    _mm256_store_ps(c + 2 * 16, r20);
    _mm256_store_ps(c + 2 * 16 + 8, r21);
    _mm256_store_ps(c + 3 * 16, r30);
    _mm256_store_ps(c + 3 * 16 + 8, r31);
    _mm256_store_ps(c + 4 * 16, r40);
    _mm256_store_ps(c + 4 * 16 + 8, r41);
    _mm256_store_ps(c + 5 * 16, r50);
    _mm256_store_ps(c + 5 * 16 + 8, r51);
}
#endif

#undef GEMM_6X16_STEP

static inline void gemm_mr16_q4_group(size_t mr, size_t kc, const float * restrict a,
                                      const float * restrict b, const float * restrict sc,
                                      float * restrict c, int init_zero, uint64_t sub_mask) {
    if (mr > 3) {
#ifndef VELTA_X86_FAST
        if (__builtin_expect(sub_mask != 0, 0))
            gemm_6x16_q4_group_subsafe(kc, a, b, sc, c, init_zero, sub_mask);
        else
#else
        (void)sub_mask;
#endif
            gemm_6x16_q4_group(kc, a, b, sc, c, init_zero);
        return;
    }
    __m256 r00 = _mm256_setzero_ps(), r01 = _mm256_setzero_ps();
    __m256 r10 = _mm256_setzero_ps(), r11 = _mm256_setzero_ps();
    __m256 r20 = _mm256_setzero_ps(), r21 = _mm256_setzero_ps();
    for (size_t k = 0; k < kc; k++, a += 6, b += 16) {
        __m256 b0 = _mm256_load_ps(b), b1 = _mm256_load_ps(b + 8), av;
        av = _mm256_broadcast_ss(a + 0);
        r00 = X86_MADD(av, b0, r00);
        r01 = X86_MADD(av, b1, r01);
        if (mr > 1) {
            av = _mm256_broadcast_ss(a + 1);
            r10 = X86_MADD(av, b0, r10);
            r11 = X86_MADD(av, b1, r11);
        }
        if (mr > 2) {
            av = _mm256_broadcast_ss(a + 2);
            r20 = X86_MADD(av, b0, r20);
            r21 = X86_MADD(av, b1, r21);
        }
    }
    __m256 sc0 = _mm256_load_ps(sc);
    __m256 sc1 = _mm256_load_ps(sc + 8);
    if (init_zero) {
#ifdef VELTA_X86_FAST
        _mm256_store_ps(c + 0 * 16 + 0, _mm256_mul_ps(r00, sc0));
        _mm256_store_ps(c + 0 * 16 + 8, _mm256_mul_ps(r01, sc1));
        if (mr > 1) {
            _mm256_store_ps(c + 1 * 16 + 0, _mm256_mul_ps(r10, sc0));
            _mm256_store_ps(c + 1 * 16 + 8, _mm256_mul_ps(r11, sc1));
        }
        if (mr > 2) {
            _mm256_store_ps(c + 2 * 16 + 0, _mm256_mul_ps(r20, sc0));
            _mm256_store_ps(c + 2 * 16 + 8, _mm256_mul_ps(r21, sc1));
        }
#else
        __m256 z = _mm256_setzero_ps();
        _mm256_store_ps(c + 0 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r00, sc0)));
        _mm256_store_ps(c + 0 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r01, sc1)));
        if (mr > 1) {
            _mm256_store_ps(c + 1 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r10, sc0)));
            _mm256_store_ps(c + 1 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r11, sc1)));
        }
        if (mr > 2) {
            _mm256_store_ps(c + 2 * 16 + 0, _mm256_add_ps(z, _mm256_mul_ps(r20, sc0)));
            _mm256_store_ps(c + 2 * 16 + 8, _mm256_add_ps(z, _mm256_mul_ps(r21, sc1)));
        }
#endif
    } else {
        _mm256_store_ps(c + 0 * 16 + 0, X86_MADD(r00, sc0, _mm256_load_ps(c + 0 * 16 + 0)));
        _mm256_store_ps(c + 0 * 16 + 8, X86_MADD(r01, sc1, _mm256_load_ps(c + 0 * 16 + 8)));
        if (mr > 1) {
            _mm256_store_ps(c + 1 * 16 + 0, X86_MADD(r10, sc0, _mm256_load_ps(c + 1 * 16 + 0)));
            _mm256_store_ps(c + 1 * 16 + 8, X86_MADD(r11, sc1, _mm256_load_ps(c + 1 * 16 + 8)));
        }
        if (mr > 2) {
            _mm256_store_ps(c + 2 * 16 + 0, X86_MADD(r20, sc0, _mm256_load_ps(c + 2 * 16 + 0)));
            _mm256_store_ps(c + 2 * 16 + 8, X86_MADD(r21, sc1, _mm256_load_ps(c + 2 * 16 + 8)));
        }
    }
}

static inline void q4_panel_compute(const tensor *w, size_t n0, size_t nc, size_t kb, size_t kc,
                                    size_t stride, size_t n_groups, size_t mc, size_t mc6,
                                    const float *a_slice, const uint8_t *sub_flags,
                                    const uint64_t *sub_bits_base, float *b_pack, float *c_panel) {
    size_t g0 = kb * (GEMM_KC / Q4_GROUP);
    size_t n_sg = (kc + Q4_GROUP - 1) / Q4_GROUP;
#ifdef VELTA_X86_FAST
    (void)sub_flags;
    (void)sub_bits_base;
    float a_max = x86_max_abs_f32(a_slice, mc6 * 6 * kc);
    float s_lim = isfinite(a_max) ? (a_max > 1.0f ? 1e34f / a_max : 1e36f) : -1.0f;
    if (__builtin_expect(x86_pack_b16_q4_scaled(w, n0, nc, g0, stride, n_groups, kc, s_lim, b_pack),
                         1)) {
        int init = (kb == 0);
        for (size_t mi = 0; mi < mc6; mi++) {
            size_t m = mi * 6;
            size_t mr = mc - m < 6 ? mc - m : 6;
            if (mr > 3)
                gemm_6x16_q4_packed_fma(kc, a_slice + m * kc, b_pack, c_panel + m * 16, init);
            else
                gemm_mr16_packed(mr, kc, a_slice + m * kc, b_pack, c_panel + m * 16, 16, init);
        }
        return;
    }
#endif
    _Alignas(32) float sc4[GEMM_KC / Q4_GROUP][16];
    for (size_t sg = 0; sg < n_sg; sg++) {
        size_t g = g0 + sg;
        size_t k_off = sg * Q4_GROUP;
        size_t glen = kc - k_off < Q4_GROUP ? kc - k_off : Q4_GROUP;
        x86_pack_b16_q4_group(w, n0, nc, g, stride, n_groups, glen, b_pack + k_off * 16, sc4[sg]);
    }
    for (size_t mi = 0; mi < mc6; mi++) {
        size_t m = mi * 6;
        size_t mr = mc - m < 6 ? mc - m : 6;
        const float *a_mi = a_slice + m * kc;
        float *c_mi = c_panel + m * 16;
#ifndef VELTA_X86_FAST
        int hsub = sub_flags ? sub_flags[mi] : 0;
        const uint64_t *sb = (hsub && sub_bits_base) ? (sub_bits_base + mi * 4) : NULL;
#else
        const uint64_t *sb = NULL;
#endif
        for (size_t sg = 0; sg < n_sg; sg++) {
            size_t k_off = sg * Q4_GROUP;
            size_t glen = kc - k_off < Q4_GROUP ? kc - k_off : Q4_GROUP;
            gemm_mr16_q4_group(mr, glen, a_mi + k_off * 6, b_pack + k_off * 16, sc4[sg], c_mi,
                               kb == 0 && sg == 0, sb ? sb[sg] : 0);
        }
    }
}

// ---------------------------------------------------------------------------
// LINEAR (Q4, Q8 & F32 unified outer driver)
// ---------------------------------------------------------------------------

static inline void linear_panel_compute(size_t mc, size_t mc6, size_t kc, int init,
                                        const float *a_slice, const float *b_pack, float *c_panel,
                                        const uint8_t *sub_flags, const uint64_t *sub_bits_base) {
    for (size_t mi = 0; mi < mc6; mi++) {
        size_t m = mi * 6;
        size_t mr = mc - m < 6 ? mc - m : 6;
#ifndef VELTA_X86_FAST
        int hsub = sub_flags ? sub_flags[mi] : 0;
        if (hsub && mr > 3) {
            gemm_6x16_packed_subsafe(kc, a_slice + m * kc, b_pack, c_panel + m * 16, 16, init,
                                     sub_bits_base + mi * 4);
            continue;
        }
#else
        (void)sub_flags;
        (void)sub_bits_base;
#endif
        gemm_mr16_packed(mr, kc, a_slice + m * kc, b_pack, c_panel + m * 16, 16, init);
    }
}

typedef struct {
    const tensor *x;
    const tensor *w;
    tensor *y;
    const float *scale;
    const float *bias;
    float *ws_all;
    float *a_global;
    uint64_t *a_sub_bits;
    uint8_t *a_sub_global;
    size_t M, N, K;
    size_t n_panels, m6_total, k_blocks, stride, n_groups;
    size_t m_blocks, n_chunks;
    size_t a_ws_floats, b_floats, ws_floats;
    int is_q4, is_quant, p_outer, prepack_a;
} x86_linear_job;

static void x86_linear_prepack_a_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_linear_job *j = (const x86_linear_job *)arg;
    const tensor *x = j->x;
    float *a_global = j->a_global;
    uint64_t *a_sub_bits = j->a_sub_bits;
    uint8_t *a_sub_global = j->a_sub_global;
    size_t M = j->M, K = j->K, m6_total = j->m6_total;

    for (size_t item = start; item < end; item++) {
        size_t kb = item / m6_total;
        size_t m6 = item % m6_total;
        size_t k0 = kb * GEMM_KC;
        size_t kc = K - k0 < GEMM_KC ? K - k0 : GEMM_KC;
        size_t m0 = m6 * 6;
        size_t mr = M - m0 < 6 ? M - m0 : 6;
        float *dst = a_global + k0 * m6_total * 6 + m6 * kc * 6;
        uint64_t *sbits = a_sub_bits ? (a_sub_bits + item * 4) : NULL;
        int sub = x86_pack_a6_tensor_sub(x, m0, mr, k0, K, kc, dst, sbits);
        if (a_sub_global) a_sub_global[item] = (uint8_t)sub;
    }
}

static void x86_linear_tasks_work(size_t start, size_t end, int tid, void *arg) {
    const x86_linear_job *j = (const x86_linear_job *)arg;
    const tensor *x = j->x, *w = j->w;
    tensor *y = j->y;
    const float *scale = j->scale, *bias = j->bias;
    const float *a_global = j->a_global;
    const uint64_t *a_sub_bits = j->a_sub_bits;
    const uint8_t *a_sub_global = j->a_sub_global;
    size_t M = j->M, N = j->N, K = j->K;
    size_t n_panels = j->n_panels, m6_total = j->m6_total, k_blocks = j->k_blocks;
    size_t stride = j->stride, n_groups = j->n_groups;
    size_t m_blocks = j->m_blocks, n_chunks = j->n_chunks;
    int is_q4 = j->is_q4, is_quant = j->is_quant, p_outer = j->p_outer, prepack_a = j->prepack_a;

#ifdef VELTA_X86_FAST
    unsigned saved_csr = _mm_getcsr();
    if (is_quant) _mm_setcsr(saved_csr | 0x8040u);
#endif
    (void)is_quant;

    float *t_ws = j->ws_all + (size_t)tid * j->ws_floats;
    float *a_pack = t_ws;
    float *b_pack = t_ws + j->a_ws_floats;
    float *c_acc = b_pack + j->b_floats;

    for (size_t task = start; task < end; task++) {
        size_t mb = task / n_chunks;
        size_t nc_i = task % n_chunks;
        size_t m6_start = (mb * m6_total) / m_blocks;
        size_t m6_end = ((mb + 1) * m6_total) / m_blocks;
        size_t m0 = m6_start * 6;
        size_t m1 = m6_end * 6;
        if (m1 > M) m1 = M;
        if (m0 >= m1) continue;
        size_t mc = m1 - m0;
        size_t mc_pad = (mc + 5) / 6 * 6;
        size_t mc6 = mc_pad / 6;

        size_t p0 = (nc_i * n_panels) / n_chunks;
        size_t p1 = ((nc_i + 1) * n_panels) / n_chunks;
        size_t p_cnt = p1 - p0;
        if (!p_cnt) continue;

#ifndef VELTA_X86_FAST
        uint8_t local_sub[GEMM_MC_MAX / 6 + 1];
        uint64_t local_sub_bits[(GEMM_MC_MAX / 6 + 1) * 4];
#endif

        if (p_outer) {
            for (size_t p = 0; p < p_cnt; p++) {
                size_t n0 = (p0 + p) * 16;
                size_t nc = N - n0 < 16 ? N - n0 : 16;
                for (size_t kb = 0; kb < k_blocks; kb++) {
                    size_t k0 = kb * GEMM_KC;
                    size_t kc = K - k0 < GEMM_KC ? K - k0 : GEMM_KC;
                    const float *a_slice = a_global + k0 * m6_total * 6 + m6_start * kc * 6;
                    const uint8_t *sub_flags =
                        a_sub_global ? (a_sub_global + kb * m6_total + m6_start) : NULL;
                    const uint64_t *sub_bits_base =
                        a_sub_bits ? (a_sub_bits + (kb * m6_total + m6_start) * 4) : NULL;
                    if (is_q4) {
                        q4_panel_compute(w, n0, nc, kb, kc, stride, n_groups, mc, mc6, a_slice,
                                         sub_flags, sub_bits_base, b_pack, c_acc);
                    } else {
                        x86_pack_b16_panel(w, n0, nc, k0, K, kc, b_pack);
                        linear_panel_compute(mc, mc6, kc, kb == 0, a_slice, b_pack, c_acc,
                                             sub_flags, sub_bits_base);
                    }
                }
                for (size_t m = 0; m < mc; m++)
                    x86_store_linear_row(y, (m0 + m) * N, n0, nc, c_acc + m * 16, scale, bias);
            }
        } else {
            for (size_t kb = 0; kb < k_blocks; kb++) {
                size_t k0 = kb * GEMM_KC;
                size_t kc = K - k0 < GEMM_KC ? K - k0 : GEMM_KC;
                const float *a_slice;
                const uint8_t *sub_flags = NULL;
                const uint64_t *sub_bits_base = NULL;
                if (prepack_a) {
                    a_slice = a_global + k0 * m6_total * 6 + m6_start * kc * 6;
                    sub_flags =
                        a_sub_global ? (a_sub_global + kb * m6_total + m6_start) : NULL;
                    sub_bits_base =
                        a_sub_bits ? (a_sub_bits + (kb * m6_total + m6_start) * 4) : NULL;
                } else {
                    for (size_t mi = 0; mi < mc6; mi++) {
                        size_t m = mi * 6;
                        size_t mr = mc - m < 6 ? mc - m : 6;
#ifndef VELTA_X86_FAST
                        local_sub[mi] = (uint8_t)x86_pack_a6_tensor_sub(
                            x, m0 + m, mr, k0, K, kc, a_pack + m * kc,
                            is_quant ? local_sub_bits + mi * 4 : NULL);
#else
                        (void)x86_pack_a6_tensor(x, m0 + m, mr, k0, K, kc, a_pack + m * kc);
#endif
                    }
                    a_slice = a_pack;
#ifndef VELTA_X86_FAST
                    sub_flags = is_quant ? local_sub : NULL;
                    sub_bits_base = is_quant ? local_sub_bits : NULL;
#endif
                }
                int init = (kb == 0);
                for (size_t p = 0; p < p_cnt; p++) {
                    size_t n0 = (p0 + p) * 16;
                    size_t nc = N - n0 < 16 ? N - n0 : 16;
                    float *c_panel = c_acc + p * mc_pad * 16;
                    if (is_q4) {
                        q4_panel_compute(w, n0, nc, kb, kc, stride, n_groups, mc, mc6, a_slice,
                                         sub_flags, sub_bits_base, b_pack, c_panel);
                    } else {
                        x86_pack_b16_panel(w, n0, nc, k0, K, kc, b_pack);
                        linear_panel_compute(mc, mc6, kc, init, a_slice, b_pack, c_panel,
                                             sub_flags, sub_bits_base);
                    }
                }
            }
            for (size_t m = 0; m < mc; m++) {
                size_t row_off = (m0 + m) * N;
                for (size_t p = 0; p < p_cnt; p++) {
                    size_t n0 = (p0 + p) * 16;
                    size_t nc = N - n0 < 16 ? N - n0 : 16;
                    x86_store_linear_row(y, row_off, n0, nc, c_acc + (p * mc_pad + m) * 16,
                                         scale, bias);
                }
            }
        }
    }
#ifdef VELTA_X86_FAST
    if (is_quant) _mm_setcsr(saved_csr);
#endif
}

static const char *x86_linear(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    size_t N = w->dim[0], K = w->dim[1];
    if (!y->count) return NULL;
    size_t M = y->count / N;
    int is_q4 = (w->type == Q4);
    int is_quant = (w->type == Q8 || is_q4);
    const float *scale = is_q4 ? NULL : w->scale;
    const float *bias = (const float *)s->bias.data;

    if (!K) {
        x86_empty_linear(y, M, N, scale, bias);
        return NULL;
    }
    if (M == 1) {
        _Alignas(64) float x_stack[4096];
        const float *af;
        if (x->type == F32) {
            af = (const float *)x->data;
        } else if (K <= 4096) {
            x86_decode_slice(x, 0, x_stack, K);
            af = x_stack;
        } else {
            float *buf = velta_reserve_floats(c->aux, K);
            if (!buf) return "Out of memory";
            x86_decode_slice(x, 0, buf, K);
            af = buf;
        }
        return is_q4 ? x86_linear_q4_m1(c, af, K, N) : x86_linear_m1(c, af, K, N);
    }

    int threads = c->threads;
    size_t n_panels = (N + 15) / 16;
    size_t m6_total = (M + 5) / 6;
    size_t k_blocks = (K + GEMM_KC - 1) / GEMM_KC;
    size_t stride = is_q4 ? q4_stride(K) : 0;
    size_t n_groups = is_q4 ? q4_groups(K) : 0;
    size_t work = M * N * K;

    // When pre-packed A fits in private L2 (<= 1 MiB), p-outer mode reuses a single L1-resident
    // 12 KB c_acc panel across all p in the task.
    size_t a_all_floats;
    if (!velta_mul_size(m6_total, 6, &a_all_floats) ||
        !velta_mul_size(a_all_floats, K, &a_all_floats))
        return "Out of memory";
    int p_outer = (a_all_floats <= 262144u && n_panels >= 4);
    size_t max_p = p_outer ? n_panels : GEMM_NP_MAX;
    size_t m_blocks, n_chunks;
    x86_gemm_tile_grid(M, n_panels, threads, GEMM_MC_MAX, max_p, &m_blocks, &n_chunks);
    size_t total_tasks = m_blocks * n_chunks;

    int prepack_a = (p_outer || (n_chunks >= 4 && a_all_floats <= 4194304u));

    const size_t a_ws_floats = prepack_a ? 0 : GEMM_MC_MAX * GEMM_KC;
    const size_t b_floats = GEMM_KC * 16;
    const size_t c_floats = (p_outer ? 1u : GEMM_NP_MAX) * GEMM_MC_MAX * 16;
    const size_t ws_floats = ((a_ws_floats + b_floats + c_floats) + 15u) & ~(size_t)15u;
    int run_threads = (threads > 1 && work >= 65536) ? threads : 1;

    size_t prepack_pad = prepack_a ? ((a_all_floats + 15u) & ~(size_t)15u) : 0;
#ifndef VELTA_X86_FAST
    size_t n_sub_blocks = (prepack_a && is_quant) ? m6_total * k_blocks : 0;
    size_t sub_bits_floats = n_sub_blocks * 8u;
    size_t sub_flags_floats = (n_sub_blocks + 3u) / 4u;
    size_t extra_floats = prepack_pad + ((sub_bits_floats + 15u) & ~(size_t)15u) +
                          ((sub_flags_floats + 15u) & ~(size_t)15u);
#else
    size_t extra_floats = prepack_pad;
#endif
    size_t thread_floats, total_aux_floats;
    if (!velta_mul_size(run_threads, ws_floats, &thread_floats) ||
        !velta_add_size(thread_floats, extra_floats, &total_aux_floats))
        return "Out of memory";
    float *ws_all = velta_reserve_floats(c->aux, total_aux_floats);
    if (!ws_all) return "Out of memory";
    float *a_global = prepack_a ? (ws_all + thread_floats) : NULL;
#ifndef VELTA_X86_FAST
    uint64_t *a_sub_bits = n_sub_blocks ? (uint64_t *)(a_global + prepack_pad) : NULL;
    uint8_t *a_sub_global =
        n_sub_blocks
            ? (uint8_t *)(a_global + prepack_pad + ((sub_bits_floats + 15u) & ~(size_t)15u))
            : NULL;
#else
    uint64_t *a_sub_bits = NULL;
    uint8_t *a_sub_global = NULL;
#endif

    x86_linear_job job = {
        .x = x,
        .w = w,
        .y = y,
        .scale = scale,
        .bias = bias,
        .ws_all = ws_all,
        .a_global = a_global,
        .a_sub_bits = a_sub_bits,
        .a_sub_global = a_sub_global,
        .M = M,
        .N = N,
        .K = K,
        .n_panels = n_panels,
        .m6_total = m6_total,
        .k_blocks = k_blocks,
        .stride = stride,
        .n_groups = n_groups,
        .m_blocks = m_blocks,
        .n_chunks = n_chunks,
        .a_ws_floats = a_ws_floats,
        .b_floats = b_floats,
        .ws_floats = ws_floats,
        .is_q4 = is_q4,
        .is_quant = is_quant,
        .p_outer = p_outer,
        .prepack_a = prepack_a,
    };

    if (prepack_a)
        velta_parallel_for(run_threads, k_blocks * m6_total, x86_linear_prepack_a_work, &job);
    velta_parallel_for(run_threads, total_tasks, x86_linear_tasks_work, &job);
    return NULL;
}
