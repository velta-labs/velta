// AVX2 CONV2D (1x1, im2col) and DEPTHWISE kernels + packers (included by exact_avx2.c).

// Pack nr (1..6) rows of Q8 weights [nr, K] into wp[K][6] using AVX2 6x8 int8->fp32 transpose.
static inline void x86_pack_w6_q8(const int8_t *ws, size_t K, size_t nr, float *wp) {
    if (nr == 6) {
        const int8_t *w0 = ws + 0 * K, *w1 = ws + 1 * K, *w2 = ws + 2 * K;
        const int8_t *w3 = ws + 3 * K, *w4 = ws + 4 * K, *w5 = ws + 5 * K;
        __m128i z = _mm_setzero_si128();
        size_t k = 0;
        for (; k + 8 <= K; k += 8) {
            __m128i r0 = _mm_loadl_epi64((const __m128i *)(w0 + k));
            __m128i r1 = _mm_loadl_epi64((const __m128i *)(w1 + k));
            __m128i r2 = _mm_loadl_epi64((const __m128i *)(w2 + k));
            __m128i r3 = _mm_loadl_epi64((const __m128i *)(w3 + k));
            __m128i r4 = _mm_loadl_epi64((const __m128i *)(w4 + k));
            __m128i r5 = _mm_loadl_epi64((const __m128i *)(w5 + k));
            __m128i t0 = _mm_unpacklo_epi8(r0, r1), t1 = _mm_unpacklo_epi8(r2, r3);
            __m128i t2 = _mm_unpacklo_epi8(r4, r5);
            __m128i u0 = _mm_unpacklo_epi16(t0, t1), u1 = _mm_unpackhi_epi16(t0, t1);
            __m128i u2 = _mm_unpacklo_epi16(t2, z), u3 = _mm_unpackhi_epi16(t2, z);
            __m128i c[4] = {_mm_unpacklo_epi32(u0, u2), _mm_unpackhi_epi32(u0, u2),
                            _mm_unpacklo_epi32(u1, u3), _mm_unpackhi_epi32(u1, u3)};
            for (int q = 0; q < 4; q++) {
                __m256 v0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c[q]));
                __m256 v1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c[q], 8)));
                float *d0 = wp + (k + (size_t)q * 2) * 6;
                x86_store6_ps(d0, v0);
                x86_store6_ps(d0 + 6, v1);
            }
        }
        for (; k < K; k++) {
            float *d = wp + k * 6;
            d[0] = (float)w0[k];
            d[1] = (float)w1[k];
            d[2] = (float)w2[k];
            d[3] = (float)w3[k];
            d[4] = (float)w4[k];
            d[5] = (float)w5[k];
        }
        return;
    }
    for (size_t k = 0; k < K; k++) {
        float *d = wp + k * 6;
        for (size_t r = 0; r < nr; r++) d[r] = (float)ws[r * K + k];
        for (size_t r = nr; r < 6; r++) d[r] = 0.0f;
    }
}

// Row ring-buffer size for 8-channel vectorized depthwise convolution (layout [kh+1][w_pad][8]).
static inline bool x86_row_buffer_size8(const step *s, size_t W, size_t ow, size_t *w_pad,
                                        size_t *bytes) {
    size_t width, need = 0, slots, count;
    if (!velta_add_size(W, s->padding[2], &width) ||
        !velta_add_size(width, s->padding[3], &width))
        return false;
    if (ow && (!velta_mul_size(ow - 1, s->stride[1], &need) ||
               !velta_add_size(need, s->kernel[1], &need)))
        return false;
    *w_pad = width < need ? need : width;
    if (!*w_pad) *w_pad = 1;
    return velta_add_size(s->kernel[0], 1, &slots) && velta_mul_size(slots, *w_pad, &count) &&
           velta_mul_size(count, 8 * sizeof(float), bytes);
}

static inline __attribute__((always_inline)) void
x86_dw8_f32_8x8(const float *p0, const float *p1, const float *p2, const float *p3,
                const float *p4, const float *p5, const float *p6, const float *p7, float *dp) {
    __m256 r0 = _mm256_loadu_ps(p0), r1 = _mm256_loadu_ps(p1);
    __m256 r2 = _mm256_loadu_ps(p2), r3 = _mm256_loadu_ps(p3);
    __m256 r4 = _mm256_loadu_ps(p4), r5 = _mm256_loadu_ps(p5);
    __m256 r6 = _mm256_loadu_ps(p6), r7 = _mm256_loadu_ps(p7);
    x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
    _mm256_store_ps(dp + 0 * 8, r0);
    _mm256_store_ps(dp + 1 * 8, r1);
    _mm256_store_ps(dp + 2 * 8, r2);
    _mm256_store_ps(dp + 3 * 8, r3);
    _mm256_store_ps(dp + 4 * 8, r4);
    _mm256_store_ps(dp + 5 * 8, r5);
    _mm256_store_ps(dp + 6 * 8, r6);
    _mm256_store_ps(dp + 7 * 8, r7);
}

// Pack 8 channels of depthwise weights [8, klen] into dst[klen][8] (32B-aligned).
static inline void x86_pack_dw8_weights(const tensor *w, size_t ch0, size_t klen, float *dst) {
    size_t k = 0;
    if (w->type == Q8) {
        const int8_t *ws = (const int8_t *)w->data + ch0 * klen;
        const int8_t *w0 = ws + 0 * klen, *w1 = ws + 1 * klen, *w2 = ws + 2 * klen;
        const int8_t *w3 = ws + 3 * klen, *w4 = ws + 4 * klen, *w5 = ws + 5 * klen;
        const int8_t *w6 = ws + 6 * klen, *w7 = ws + 7 * klen;
        for (; k + 8 <= klen; k += 8) {
            __m256 v[8];
            x86_transpose_8x8_i8_to_f32(w0 + k, w1 + k, w2 + k, w3 + k, w4 + k, w5 + k, w6 + k,
                                        w7 + k, v);
            float *d = dst + k * 8;
            for (int r = 0; r < 8; r++) _mm256_store_ps(d + (size_t)r * 8, v[r]);
        }
        for (; k < klen; k++) {
            float *d = dst + k * 8;
            d[0] = (float)w0[k];
            d[1] = (float)w1[k];
            d[2] = (float)w2[k];
            d[3] = (float)w3[k];
            d[4] = (float)w4[k];
            d[5] = (float)w5[k];
            d[6] = (float)w6[k];
            d[7] = (float)w7[k];
        }
        return;
    }
    const float *ws = (const float *)w->data + ch0 * klen;
    const float *w0 = ws + 0 * klen, *w1 = ws + 1 * klen, *w2 = ws + 2 * klen;
    const float *w3 = ws + 3 * klen, *w4 = ws + 4 * klen, *w5 = ws + 5 * klen;
    const float *w6 = ws + 6 * klen, *w7 = ws + 7 * klen;
    for (; k + 8 <= klen; k += 8)
        x86_dw8_f32_8x8(w0 + k, w1 + k, w2 + k, w3 + k, w4 + k, w5 + k, w6 + k, w7 + k,
                        dst + k * 8);
    for (; k < klen; k++) {
        float *d = dst + k * 8;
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

static inline void x86_dw8_bf16_4x8(const uint16_t *p0, const uint16_t *p1, const uint16_t *p2,
                                    const uint16_t *p3, const uint16_t *p4, const uint16_t *p5,
                                    const uint16_t *p6, const uint16_t *p7, float *dp) {
    __m128i r0 = _mm_loadl_epi64((const __m128i *)p0), r1 = _mm_loadl_epi64((const __m128i *)p1);
    __m128i r2 = _mm_loadl_epi64((const __m128i *)p2), r3 = _mm_loadl_epi64((const __m128i *)p3);
    __m128i r4 = _mm_loadl_epi64((const __m128i *)p4), r5 = _mm_loadl_epi64((const __m128i *)p5);
    __m128i r6 = _mm_loadl_epi64((const __m128i *)p6), r7 = _mm_loadl_epi64((const __m128i *)p7);
    __m128i t0 = _mm_unpacklo_epi16(r0, r1), t1 = _mm_unpacklo_epi16(r2, r3);
    __m128i t2 = _mm_unpacklo_epi16(r4, r5), t3 = _mm_unpacklo_epi16(r6, r7);
    __m128i u0 = _mm_unpacklo_epi32(t0, t1), u1 = _mm_unpackhi_epi32(t0, t1);
    __m128i u2 = _mm_unpacklo_epi32(t2, t3), u3 = _mm_unpackhi_epi32(t2, t3);
    _mm256_store_ps(dp + 0 * 8, x86_decode_avx2(_mm_unpacklo_epi64(u0, u2)));
    _mm256_store_ps(dp + 1 * 8, x86_decode_avx2(_mm_unpackhi_epi64(u0, u2)));
    _mm256_store_ps(dp + 2 * 8, x86_decode_avx2(_mm_unpacklo_epi64(u1, u3)));
    _mm256_store_ps(dp + 3 * 8, x86_decode_avx2(_mm_unpackhi_epi64(u1, u3)));
}

static inline void x86_dw8_bf16_8x8(const uint16_t *p0, const uint16_t *p1, const uint16_t *p2,
                                    const uint16_t *p3, const uint16_t *p4, const uint16_t *p5,
                                    const uint16_t *p6, const uint16_t *p7, float *dp) {
    __m256 r0 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p0));
    __m256 r1 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p1));
    __m256 r2 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p2));
    __m256 r3 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p3));
    __m256 r4 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p4));
    __m256 r5 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p5));
    __m256 r6 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p6));
    __m256 r7 = x86_decode_avx2(_mm_loadu_si128((const __m128i *)p7));
    x86_transpose_8x8_ps(&r0, &r1, &r2, &r3, &r4, &r5, &r6, &r7);
    _mm256_store_ps(dp + 0 * 8, r0);
    _mm256_store_ps(dp + 1 * 8, r1);
    _mm256_store_ps(dp + 2 * 8, r2);
    _mm256_store_ps(dp + 3 * 8, r3);
    _mm256_store_ps(dp + 4 * 8, r4);
    _mm256_store_ps(dp + 5 * 8, r5);
    _mm256_store_ps(dp + 6 * 8, r6);
    _mm256_store_ps(dp + 7 * 8, r7);
}

// Decode and transpose one spatial row ir across 8 channels [ch0..ch0+7] into dst[w_pad][8].
static inline void x86_pack_dw8_row(const tensor *x, size_t ch0, size_t H, size_t W, size_t ir,
                                    size_t pl, size_t w_pad, float *dst) {
    if (pl) memset(dst, 0, pl * 8 * sizeof(float));
    if (pl + W < w_pad) memset(dst + (pl + W) * 8, 0, (w_pad - pl - W) * 8 * sizeof(float));
    float *dp = dst + pl * 8;
    size_t hw = H * W;
    size_t base = (ch0 * H + ir) * W;
    if (x->type == BF16) {
        const uint16_t *p0 = (const uint16_t *)x->data + base;
        const uint16_t *p1 = p0 + 1 * hw, *p2 = p0 + 2 * hw, *p3 = p0 + 3 * hw;
        const uint16_t *p4 = p0 + 4 * hw, *p5 = p0 + 5 * hw, *p6 = p0 + 6 * hw, *p7 = p0 + 7 * hw;
        if (W >= 8) {
            for (size_t c0 = 0; c0 + 8 <= W; c0 += 8)
                x86_dw8_bf16_8x8(p0 + c0, p1 + c0, p2 + c0, p3 + c0, p4 + c0, p5 + c0, p6 + c0,
                                 p7 + c0, dp + c0 * 8);
            if (W & 7u) {
                size_t c0 = W - 8;
                x86_dw8_bf16_8x8(p0 + c0, p1 + c0, p2 + c0, p3 + c0, p4 + c0, p5 + c0, p6 + c0,
                                 p7 + c0, dp + c0 * 8);
            }
        } else if (W >= 4) {
            x86_dw8_bf16_4x8(p0, p1, p2, p3, p4, p5, p6, p7, dp);
            if (W > 4) {
                size_t c0 = W - 4;
                x86_dw8_bf16_4x8(p0 + c0, p1 + c0, p2 + c0, p3 + c0, p4 + c0, p5 + c0, p6 + c0,
                                 p7 + c0, dp + c0 * 8);
            }
        } else {
            for (size_t col = 0; col < W; col++) {
                float *d = dp + col * 8;
                d[0] = velta_decode(p0[col]);
                d[1] = velta_decode(p1[col]);
                d[2] = velta_decode(p2[col]);
                d[3] = velta_decode(p3[col]);
                d[4] = velta_decode(p4[col]);
                d[5] = velta_decode(p5[col]);
                d[6] = velta_decode(p6[col]);
                d[7] = velta_decode(p7[col]);
            }
        }
        return;
    }
    if (x->type == F32) {
        const float *p0 = (const float *)x->data + base;
        const float *p1 = p0 + 1 * hw, *p2 = p0 + 2 * hw, *p3 = p0 + 3 * hw;
        const float *p4 = p0 + 4 * hw, *p5 = p0 + 5 * hw, *p6 = p0 + 6 * hw, *p7 = p0 + 7 * hw;
        if (W >= 8) {
            for (size_t c0 = 0; c0 + 8 <= W; c0 += 8)
                x86_dw8_f32_8x8(p0 + c0, p1 + c0, p2 + c0, p3 + c0, p4 + c0, p5 + c0, p6 + c0,
                                p7 + c0, dp + c0 * 8);
            if (W & 7u) {
                size_t c0 = W - 8;
                x86_dw8_f32_8x8(p0 + c0, p1 + c0, p2 + c0, p3 + c0, p4 + c0, p5 + c0, p6 + c0,
                                p7 + c0, dp + c0 * 8);
            }
        } else {
            for (size_t col = 0; col < W; col++) {
                float *d = dp + col * 8;
                d[0] = p0[col];
                d[1] = p1[col];
                d[2] = p2[col];
                d[3] = p3[col];
                d[4] = p4[col];
                d[5] = p5[col];
                d[6] = p6[col];
                d[7] = p7[col];
            }
        }
        return;
    }
    for (size_t col = 0; col < W; col++) {
        float *d = dp + col * 8;
        for (size_t r = 0; r < 8; r++) d[r] = velta_readf(x, base + r * hw + col);
    }
}

// ---------------------------------------------------------------------------
// CONV2D (X3: single-OMP + SIMD weight unpack in 1x1; prepacked B in im2col)
// ---------------------------------------------------------------------------

static void conv_store_spatial_16(tensor *y, size_t base, size_t nw, __m256 v0, __m256 v1,
                                  float sc, int has_sc, float bi, int has_bi) {
    __m256 sv = _mm256_set1_ps(sc), bv = _mm256_set1_ps(bi);
    v0 = x86_apply_scale_bias(v0, sv, bv, has_sc, has_bi);
    v1 = x86_apply_scale_bias(v1, sv, bv, has_sc, has_bi);
    if (nw == 16) {
        x86_store8(y, base, v0);
        x86_store8(y, base + 8, v1);
        return;
    }
    _Alignas(32) float tmp[16];
    _mm256_store_ps(tmp, v0);
    _mm256_store_ps(tmp + 8, v1);
    size_t i = 0;
    if (nw >= 8) {
        x86_store8(y, base, v0);
        i = 8;
    }
    for (; i < nw; i++) velta_writef(y, base + i, tmp[i]);
}

typedef struct {
    const kernel_call *c;
    const tensor *x;
    const tensor *w;
    tensor *y;
    const float *scale;
    const float *bias;
    const float *xf;
    float *x_buf;
    size_t hw, hw_pad, x_stride;
    size_t c_in_g, c_out_g;
    size_t oc_blocks, m_tile, m_blocks;
    atomic_int oom;
} x86_conv1x1_job;

static void x86_conv1x1_decode_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_conv1x1_job *j = (const x86_conv1x1_job *)arg;
    const tensor *x = j->x;
    float *x_buf = j->x_buf;
    size_t hw = j->hw, hw_pad = j->hw_pad;
    for (size_t ch = start; ch < end; ch++) {
        float *dst = x_buf + ch * hw_pad;
        x86_decode_slice(x, ch * hw, dst, hw);
        for (size_t t = hw; t < hw_pad; t++) dst[t] = 0.0f;
    }
}

static void x86_conv1x1_tasks_work(size_t start, size_t end, int tid, void *arg) {
    x86_conv1x1_job *j = (x86_conv1x1_job *)arg;
    const kernel_call *c = j->c;
    const tensor *x = j->x, *w = j->w;
    tensor *y = j->y;
    const float *scale = j->scale, *bias = j->bias, *xf = j->xf;
    size_t hw = j->hw, x_stride = j->x_stride;
    size_t c_in_g = j->c_in_g, c_out_g = j->c_out_g;
    size_t oc_blocks = j->oc_blocks, m_tile = j->m_tile, m_blocks = j->m_blocks;

    _Alignas(64) float w_stack[256 * 6];
    float *wp = w_stack;
    if (c_in_g > 256) {
        wp = x86_worker_buffer(c, tid, 0, c_in_g, 6 * sizeof(float), &j->oom);
        if (!wp) return;
    }
    size_t last_gob = SIZE_MAX;

    for (size_t task = start; task < end; task++) {
        size_t g = task / (oc_blocks * m_blocks);
        size_t rem = task % (oc_blocks * m_blocks);
        size_t ob = rem / m_blocks;
        size_t mb = rem % m_blocks;
        size_t gob = g * oc_blocks + ob;
        size_t oc0 = g * c_out_g + ob * 6;
        size_t nr = (g + 1) * c_out_g - oc0 < 6 ? (g + 1) * c_out_g - oc0 : 6;
        size_t ic0 = g * c_in_g;
        size_t m0 = mb * m_tile;
        size_t mc = hw - m0 < m_tile ? hw - m0 : m_tile;

        if (gob != last_gob) {
            if (w->type == Q8)
                x86_pack_w6_q8((const int8_t *)w->data + oc0 * c_in_g, c_in_g, nr, wp);
            else
                x86_pack_a6_f32((const float *)w->data + oc0 * c_in_g, c_in_g, nr, c_in_g, wp);
            last_gob = gob;
        }

        for (size_t ms = 0; ms < mc; ms += 16) {
            size_t nw = mc - ms < 16 ? mc - ms : 16;
            size_t pos = m0 + ms;
            __m256 a00 = _mm256_setzero_ps(), a01 = _mm256_setzero_ps();
            __m256 a10 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps();
            __m256 a20 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps();
            __m256 a30 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
            __m256 a40 = _mm256_setzero_ps(), a41 = _mm256_setzero_ps();
            __m256 a50 = _mm256_setzero_ps(), a51 = _mm256_setzero_ps();

            if (xf) {
                const float *xp = xf + ic0 * x_stride + pos;
                const float *wcur = wp;
                for (size_t ic = 0; ic < c_in_g; ic++, xp += x_stride, wcur += 6) {
                    __m256 xv0 = _mm256_loadu_ps(xp);
                    __m256 xv1 = _mm256_loadu_ps(xp + 8);
                    __m256 wv;
                    wv = _mm256_broadcast_ss(wcur + 0);
                    a00 = X86_MADD(xv0, wv, a00);
                    a01 = X86_MADD(xv1, wv, a01);
                    wv = _mm256_broadcast_ss(wcur + 1);
                    a10 = X86_MADD(xv0, wv, a10);
                    a11 = X86_MADD(xv1, wv, a11);
                    wv = _mm256_broadcast_ss(wcur + 2);
                    a20 = X86_MADD(xv0, wv, a20);
                    a21 = X86_MADD(xv1, wv, a21);
                    wv = _mm256_broadcast_ss(wcur + 3);
                    a30 = X86_MADD(xv0, wv, a30);
                    a31 = X86_MADD(xv1, wv, a31);
                    wv = _mm256_broadcast_ss(wcur + 4);
                    a40 = X86_MADD(xv0, wv, a40);
                    a41 = X86_MADD(xv1, wv, a41);
                    wv = _mm256_broadcast_ss(wcur + 5);
                    a50 = X86_MADD(xv0, wv, a50);
                    a51 = X86_MADD(xv1, wv, a51);
                }
            } else {
                _Alignas(32) float xtmp[16];
                const float *wcur = wp;
                for (size_t ic = 0; ic < c_in_g; ic++, wcur += 6) {
                    __m256 xv0, xv1;
                    size_t xoff = (ic0 + ic) * hw + pos;
                    if (nw == 16) {
                        xv0 = x86_load8(x, xoff);
                        xv1 = x86_load8(x, xoff + 8);
                    } else {
                        x86_decode_slice(x, xoff, xtmp, nw);
                        for (size_t t = nw; t < 16; t++) xtmp[t] = 0.0f;
                        xv0 = _mm256_load_ps(xtmp);
                        xv1 = _mm256_load_ps(xtmp + 8);
                    }
                    __m256 wv;
                    wv = _mm256_broadcast_ss(wcur + 0);
                    a00 = X86_MADD(xv0, wv, a00);
                    a01 = X86_MADD(xv1, wv, a01);
                    wv = _mm256_broadcast_ss(wcur + 1);
                    a10 = X86_MADD(xv0, wv, a10);
                    a11 = X86_MADD(xv1, wv, a11);
                    wv = _mm256_broadcast_ss(wcur + 2);
                    a20 = X86_MADD(xv0, wv, a20);
                    a21 = X86_MADD(xv1, wv, a21);
                    wv = _mm256_broadcast_ss(wcur + 3);
                    a30 = X86_MADD(xv0, wv, a30);
                    a31 = X86_MADD(xv1, wv, a31);
                    wv = _mm256_broadcast_ss(wcur + 4);
                    a40 = X86_MADD(xv0, wv, a40);
                    a41 = X86_MADD(xv1, wv, a41);
                    wv = _mm256_broadcast_ss(wcur + 5);
                    a50 = X86_MADD(xv0, wv, a50);
                    a51 = X86_MADD(xv1, wv, a51);
                }
            }
            __m256 o0[6] = {a00, a10, a20, a30, a40, a50};
            __m256 o1[6] = {a01, a11, a21, a31, a41, a51};
            for (size_t r = 0; r < nr; r++) {
                size_t oc = oc0 + r;
                conv_store_spatial_16(y, oc * hw + pos, nw, o0[r], o1[r],
                                      scale ? scale[oc] : 1.0f, scale != NULL,
                                      bias ? bias[oc] : 0.0f, bias != NULL);
            }
        }
    }
}

static const char *x86_conv_1x1(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    if (!y->count) return NULL;
    size_t hw = y->dim[2] * y->dim[3];
    size_t c_out = y->dim[1], groups = s->groups;
    size_t c_in_g = w->dim[1], c_out_g = c_out / groups;
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    // Pre-decode x into padded [C_in, hw_pad] float buffer if <= 1M floats (eliminates tail memcpy!)
    size_t hw_pad, padded_count;
    size_t total_c = x->dim[1];
    if (!velta_add_size(hw, 15, &hw_pad)) return "Out of memory";
    hw_pad &= ~(size_t)15u;
    if (!velta_mul_size(total_c, hw_pad, &padded_count)) return "Out of memory";
    const float *xf = NULL;
    float *x_buf = NULL;
    size_t x_stride = hw;
    int decode_x = 0;
    if (x->type == F32 && (hw & 15u) == 0) {
        xf = (const float *)x->data;
        x_stride = hw;
    } else if (padded_count <= 1048576u) {
        x_buf = velta_reserve_floats(c->aux, padded_count);
        if (!x_buf) return "Out of memory";
        xf = x_buf;
        x_stride = hw_pad;
        decode_x = 1;
    }

    size_t oc_blocks = (c_out_g + 5) / 6;
    size_t m_tile = hw >= 256 ? 128 : hw_pad;
    if (m_tile < 16) m_tile = 16;
    size_t m_blocks = (hw + m_tile - 1) / m_tile;
    size_t total_tasks = groups * oc_blocks * m_blocks;
    size_t work = y->count * c_in_g;
    size_t total_elems = total_c * hw;
    int run_threads = (c->threads > 1 && (work >= 65536 || (decode_x && total_elems >= 65536)))
                          ? c->threads
                          : 1;

    x86_conv1x1_job job = {
        .c = c,
        .x = x,
        .w = w,
        .y = y,
        .scale = scale,
        .bias = bias,
        .xf = xf,
        .x_buf = x_buf,
        .hw = hw,
        .hw_pad = hw_pad,
        .x_stride = x_stride,
        .c_in_g = c_in_g,
        .c_out_g = c_out_g,
        .oc_blocks = oc_blocks,
        .m_tile = m_tile,
        .m_blocks = m_blocks,
    };
    atomic_init(&job.oom, 0);

    if (decode_x) velta_parallel_for(run_threads, total_c, x86_conv1x1_decode_work, &job);
    velta_parallel_for(run_threads, total_tasks, x86_conv1x1_tasks_work, &job);
    return atomic_load_explicit(&job.oom, memory_order_relaxed) ? "Out of memory" : NULL;
}

typedef struct {
    const tensor *x;
    const tensor *w;
    tensor *y;
    const float *scale;
    const float *bias;
    float *ws_all;
    float *b_global;
    size_t H, W, ow;
    size_t kh, kw, sh, sw, pt, pl;
    size_t c_in_g, c_out_g, K, M;
    size_t n_panels, m_blocks, n_chunks, m6_total, k_blocks;
    size_t a_floats, b_floats, ws_floats;
    int prepack_b;
} x86_conv_im2col_job;

static void x86_conv_prepack_b_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_conv_im2col_job *j = (const x86_conv_im2col_job *)arg;
    const tensor *w = j->w;
    float *b_global = j->b_global;
    size_t k_blocks = j->k_blocks, n_panels = j->n_panels;
    size_t K = j->K, c_out_g = j->c_out_g;

    for (size_t item = start; item < end; item++) {
        size_t gp = item / k_blocks;
        size_t kb = item % k_blocks;
        size_t g = gp / n_panels;
        size_t p = gp % n_panels;
        size_t k0 = kb * GEMM_KC;
        size_t kc = K - k0 < GEMM_KC ? K - k0 : GEMM_KC;
        size_t n0 = g * c_out_g + p * 16;
        size_t oc_g_end = (g + 1) * c_out_g;
        size_t nc = oc_g_end - n0 < 16 ? oc_g_end - n0 : 16;
        x86_pack_b16_panel(w, n0, nc, k0, K, kc, b_global + (gp * K + k0) * 16);
    }
}

static void x86_conv_im2col_tasks_work(size_t start, size_t end, int tid, void *arg) {
    const x86_conv_im2col_job *j = (const x86_conv_im2col_job *)arg;
    const tensor *x = j->x, *w = j->w;
    tensor *y = j->y;
    const float *scale = j->scale, *bias = j->bias;
    const float *b_global = j->b_global;
    size_t H = j->H, W = j->W, ow = j->ow;
    size_t kh = j->kh, kw = j->kw, sh = j->sh, sw = j->sw, pt = j->pt, pl = j->pl;
    size_t c_in_g = j->c_in_g, c_out_g = j->c_out_g, K = j->K, M = j->M;
    size_t n_panels = j->n_panels, m_blocks = j->m_blocks, n_chunks = j->n_chunks;
    size_t m6_total = j->m6_total;
    int prepack_b = j->prepack_b;

    float *a_pack = j->ws_all + (size_t)tid * j->ws_floats;
    float *b_pack = a_pack + j->a_floats;
    float *c_acc = b_pack + j->b_floats;

    for (size_t task = start; task < end; task++) {
        size_t g = task / (m_blocks * n_chunks);
        size_t rem = task % (m_blocks * n_chunks);
        size_t mb = rem / n_chunks;
        size_t nc_i = rem % n_chunks;

        size_t m0 = (mb * m6_total) / m_blocks * 6;
        size_t m1 = ((mb + 1) * m6_total) / m_blocks * 6;
        if (m1 > M) m1 = M;
        if (m0 >= m1) continue;
        size_t mc = m1 - m0;
        size_t mc_pad = (mc + 5) / 6 * 6;

        size_t p0 = (nc_i * n_panels) / n_chunks;
        size_t p1 = ((nc_i + 1) * n_panels) / n_chunks;
        size_t p_cnt = p1 - p0;
        if (!p_cnt) continue;

        size_t ic0 = g * c_in_g;
        size_t oc_g_end = (g + 1) * c_out_g;

        for (size_t k0 = 0; k0 < K; k0 += GEMM_KC) {
            size_t kc = K - k0 < GEMM_KC ? K - k0 : GEMM_KC;
            for (size_t m = 0; m < mc; m += 6) {
                size_t mr = mc - m < 6 ? mc - m : 6;
                x86_pack_im2col_a6(x, ic0, H, W, kh, kw, sh, sw, pt, pl, ow, m0 + m, mr, k0, kc,
                                   a_pack + m * kc);
            }
            int init = (k0 == 0);
            for (size_t p = 0; p < p_cnt; p++) {
                size_t n0 = g * c_out_g + (p0 + p) * 16;
                size_t nc = oc_g_end - n0 < 16 ? oc_g_end - n0 : 16;
                const float *bp;
                if (prepack_b) {
                    bp = b_global + ((g * n_panels + p0 + p) * K + k0) * 16;
                } else {
                    x86_pack_b16_panel(w, n0, nc, k0, K, kc, b_pack);
                    bp = b_pack;
                }
                float *c_panel = c_acc + p * mc_pad * 16;
                for (size_t m = 0; m < mc; m += 6) {
                    size_t mr = mc - m < 6 ? mc - m : 6;
                    gemm_mr16_packed(mr, kc, a_pack + m * kc, bp, c_panel + m * 16, 16, init);
                }
            }
        }
        for (size_t p = 0; p < p_cnt; p++) {
            size_t n0 = g * c_out_g + (p0 + p) * 16;
            size_t nc = oc_g_end - n0 < 16 ? oc_g_end - n0 : 16;
            x86_conv_store_c16(y, M, m0, mc, n0, nc, c_acc + p * mc_pad * 16, scale, bias);
        }
    }
}

static const char *x86_conv_im2col(const kernel_call *c) {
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
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    int threads = c->threads;
    size_t n_panels = (c_out_g + 15) / 16;
    size_t m_blocks, n_chunks;
    x86_gemm_tile_grid(M, n_panels, threads, GEMM_MC_MAX, GEMM_NP_MAX, &m_blocks, &n_chunks);
    size_t m6_total = (M + 5) / 6;
    size_t total_tasks = groups * m_blocks * n_chunks;
    size_t work = y->count * K;

    // Prepack weights once across all m_blocks when m_blocks > 1 and total packed B <= 4 MiB.
    size_t total_panels = 0, b_all_floats = 0;
    int prepack_b = (m_blocks > 1 && velta_mul_size(groups, n_panels, &total_panels) &&
                     velta_mul_size(total_panels, K, &b_all_floats) &&
                     velta_mul_size(b_all_floats, 16, &b_all_floats) && b_all_floats <= 1048576u);

    const size_t a_floats = GEMM_MC_MAX * GEMM_KC;
    const size_t b_floats = prepack_b ? 0 : GEMM_KC * 16;
    const size_t c_floats = GEMM_NP_MAX * GEMM_MC_MAX * 16;
    const size_t ws_floats = ((a_floats + b_floats + c_floats) + 15u) & ~(size_t)15u;
    int run_threads = (threads > 1 && work >= 65536) ? threads : 1;
    size_t b_pad = prepack_b ? ((b_all_floats + 15u) & ~(size_t)15u) : 0;
    size_t thread_floats, total_floats;
    if (!velta_mul_size(run_threads, ws_floats, &thread_floats) ||
        !velta_add_size(thread_floats, b_pad, &total_floats))
        return "Out of memory";
    float *ws_all = velta_reserve_floats(c->aux, total_floats);
    if (!ws_all) return "Out of memory";
    float *b_global = prepack_b ? (ws_all + thread_floats) : NULL;
    size_t k_blocks = (K + GEMM_KC - 1) / GEMM_KC;

    x86_conv_im2col_job job = {
        .x = x,
        .w = w,
        .y = y,
        .scale = scale,
        .bias = bias,
        .ws_all = ws_all,
        .b_global = b_global,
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
        .a_floats = a_floats,
        .b_floats = b_floats,
        .ws_floats = ws_floats,
        .prepack_b = prepack_b,
    };

    if (prepack_b)
        velta_parallel_for(run_threads, total_panels * k_blocks, x86_conv_prepack_b_work, &job);
    velta_parallel_for(run_threads, total_tasks, x86_conv_im2col_tasks_work, &job);
    return NULL;
}

static const char *x86_conv(const kernel_call *c) {
    const step *s = c->s;
    if (s->kernel[0] == 1 && s->kernel[1] == 1 && s->stride[0] == 1 && s->stride[1] == 1 &&
        !s->padding[0] && !s->padding[1] && !s->padding[2] && !s->padding[3])
        return x86_conv_1x1(c);
    return x86_conv_im2col(c);
}

// ---------------------------------------------------------------------------
// DEPTHWISE CONV2D (X2: 8-channel SIMD for W <= 14, spatial SIMD otherwise)
// ---------------------------------------------------------------------------

static void depthwise_1ch_channel(const kernel_call *c, int tid, size_t ch, size_t klen,
                                  size_t w_pad, size_t row_bytes, atomic_int *oom) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    size_t H = x->dim[2], W = x->dim[3], oh = y->dim[2], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1], sh = s->stride[0], sw = s->stride[1];
    size_t pt = s->padding[0], pl = s->padding[2];
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    float wv[64];
    float *wt = wv;
    if (klen > 64) {
        wt = x86_worker_buffer(c, tid, 0, klen, sizeof(float), oom);
        if (!wt) return;
    }
    if (w->type == Q8) {
        const int8_t *ws = (const int8_t *)w->data + ch * klen;
        for (size_t k = 0; k < klen; k++) wt[k] = (float)ws[k];
    } else {
        memcpy(wt, (const float *)w->data + ch * klen, klen * sizeof(float));
    }

    _Alignas(32) float rbuf_s[4096];
    float *rbuf = rbuf_s;
    if (row_bytes > sizeof rbuf_s) {
        rbuf = x86_worker_buffer(c, tid, 1, row_bytes, 1, oom);
        if (!rbuf) return;
    }
    float *zero_row_ptr = rbuf + kh * w_pad;
    memset(zero_row_ptr, 0, w_pad * sizeof(float));

    size_t slot_ir_s[32];
    size_t *slot_ir = slot_ir_s;
    if (kh > 32) {
        slot_ir = x86_worker_buffer(c, tid, 2, kh, sizeof(size_t), oom);
        if (!slot_ir) return;
    }
    for (size_t k = 0; k < kh; k++) slot_ir[k] = SIZE_MAX;

    const float *rptr_s[32];
    const float **rptr = rptr_s;
    if (kh > 32) {
        rptr = x86_worker_buffer(c, tid, 3, kh, sizeof(const float *), oom);
        if (!rptr) return;
    }

    float sc = scale ? scale[ch] : 1.0f;
    float bi = bias ? bias[ch] : 0.0f;
    __m256 vsc = _mm256_set1_ps(sc);
    __m256 vbi = _mm256_set1_ps(bi);

    for (size_t oy = 0; oy < oh; oy++) {
        size_t top = oy * sh - pt;
        for (size_t kr = 0; kr < kh; kr++) {
            size_t ir = top + kr;
            if (ir < H) {
                size_t sl = ir % kh;
                float *dst = rbuf + sl * w_pad;
                if (slot_ir[sl] != ir) {
                    for (size_t p = 0; p < pl; p++) dst[p] = 0.0f;
                    x86_decode_slice(x, (ch * H + ir) * W, dst + pl, W);
                    for (size_t p = pl + W; p < w_pad; p++) dst[p] = 0.0f;
                    slot_ir[sl] = ir;
                }
                rptr[kr] = dst;
            } else {
                rptr[kr] = zero_row_ptr;
            }
        }

        size_t y_row = (ch * oh + oy) * ow;
        size_t ox = 0;
        if (kh == 3 && kw == 3 && (sw == 1 || sw == 2)) {
            const float *r0 = rptr[0], *r1 = rptr[1], *r2 = rptr[2];
            __m256 w0 = _mm256_set1_ps(wt[0]), w1 = _mm256_set1_ps(wt[1]),
                   w2 = _mm256_set1_ps(wt[2]);
            __m256 w3 = _mm256_set1_ps(wt[3]), w4 = _mm256_set1_ps(wt[4]),
                   w5 = _mm256_set1_ps(wt[5]);
            __m256 w6 = _mm256_set1_ps(wt[6]), w7 = _mm256_set1_ps(wt[7]),
                   w8 = _mm256_set1_ps(wt[8]);
            if (sw == 1) {
                for (; ox + 16 <= ow; ox += 16) {
                    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
                    a0 = X86_MADD(_mm256_loadu_ps(r0 + ox + 0), w0, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r0 + ox + 8), w0, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r0 + ox + 1), w1, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r0 + ox + 9), w1, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r0 + ox + 2), w2, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r0 + ox + 10), w2, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r1 + ox + 0), w3, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r1 + ox + 8), w3, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r1 + ox + 1), w4, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r1 + ox + 9), w4, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r1 + ox + 2), w5, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r1 + ox + 10), w5, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r2 + ox + 0), w6, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r2 + ox + 8), w6, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r2 + ox + 1), w7, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r2 + ox + 9), w7, a1);
                    a0 = X86_MADD(_mm256_loadu_ps(r2 + ox + 2), w8, a0);
                    a1 = X86_MADD(_mm256_loadu_ps(r2 + ox + 10), w8, a1);
                    a0 = x86_apply_scale_bias(a0, vsc, vbi, scale != NULL, bias != NULL);
                    a1 = x86_apply_scale_bias(a1, vsc, vbi, scale != NULL, bias != NULL);
                    x86_store8(y, y_row + ox, a0);
                    x86_store8(y, y_row + ox + 8, a1);
                }
                for (; ox + 8 <= ow; ox += 8) {
                    __m256 a0 = _mm256_setzero_ps();
                    a0 = X86_MADD(_mm256_loadu_ps(r0 + ox + 0), w0, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r0 + ox + 1), w1, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r0 + ox + 2), w2, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r1 + ox + 0), w3, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r1 + ox + 1), w4, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r1 + ox + 2), w5, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r2 + ox + 0), w6, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r2 + ox + 1), w7, a0);
                    a0 = X86_MADD(_mm256_loadu_ps(r2 + ox + 2), w8, a0);
                    x86_store8(y, y_row + ox,
                               x86_apply_scale_bias(a0, vsc, vbi, scale != NULL, bias != NULL));
                }
            } else {
                for (; ox + 8 <= ow; ox += 8) {
                    size_t o2 = ox * 2;
                    __m256 a0 = _mm256_setzero_ps();
                    a0 = X86_MADD(x86_load_stride2_8(r0 + o2 + 0), w0, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r0 + o2 + 1), w1, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r0 + o2 + 2), w2, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r1 + o2 + 0), w3, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r1 + o2 + 1), w4, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r1 + o2 + 2), w5, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r2 + o2 + 0), w6, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r2 + o2 + 1), w7, a0);
                    a0 = X86_MADD(x86_load_stride2_8(r2 + o2 + 2), w8, a0);
                    x86_store8(y, y_row + ox,
                               x86_apply_scale_bias(a0, vsc, vbi, scale != NULL, bias != NULL));
                }
            }
        } else if (sw == 1) {
            for (; ox + 8 <= ow; ox += 8) {
                __m256 acc = _mm256_setzero_ps();
                size_t wi = 0;
                for (size_t kr = 0; kr < kh; kr++) {
                    const float *rx = rptr[kr] + ox;
                    for (size_t kq = 0; kq < kw; kq++, wi++)
                        acc = X86_MADD(_mm256_loadu_ps(rx + kq), _mm256_set1_ps(wt[wi]), acc);
                }
                x86_store8(y, y_row + ox,
                           x86_apply_scale_bias(acc, vsc, vbi, scale != NULL, bias != NULL));
            }
        } else if (sw == 2) {
            for (; ox + 8 <= ow; ox += 8) {
                __m256 acc = _mm256_setzero_ps();
                size_t wi = 0;
                for (size_t kr = 0; kr < kh; kr++) {
                    const float *rx = rptr[kr] + ox * 2;
                    for (size_t kq = 0; kq < kw; kq++, wi++)
                        acc = X86_MADD(x86_load_stride2_8(rx + kq), _mm256_set1_ps(wt[wi]), acc);
                }
                x86_store8(y, y_row + ox,
                           x86_apply_scale_bias(acc, vsc, vbi, scale != NULL, bias != NULL));
            }
        }
        for (; ox < ow; ox++) {
            float sum = 0.0f;
            size_t wi = 0;
            for (size_t kr = 0; kr < kh; kr++) {
                const float *rx = rptr[kr] + ox * sw;
                for (size_t kq = 0; kq < kw; kq++, wi++) sum += rx[kq] * wt[wi];
            }
            if (scale) sum *= sc;
            if (bias) sum += bi;
            velta_writef(y, y_row + ox, sum);
        }
    }
}

static void depthwise_8ch_group(const kernel_call *c, int tid, size_t ch0, size_t klen,
                                size_t w_pad, size_t row_bytes, atomic_int *oom) {
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    size_t H = x->dim[2], W = x->dim[3], oh = y->dim[2], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1], sh = s->stride[0], sw = s->stride[1];
    size_t pt = s->padding[0], pl = s->padding[2];
    const float *scale = w->scale;
    const float *bias = (const float *)s->bias.data;

    _Alignas(32) float wv[64 * 8];
    float *wt = wv;
    if (klen > 64) {
        wt = x86_worker_buffer(c, tid, 0, klen, 8 * sizeof(float), oom);
        if (!wt) return;
    }
    x86_pack_dw8_weights(w, ch0, klen, wt);

    _Alignas(32) float rbuf_s[4096];
    float *rbuf = rbuf_s;
    if (row_bytes > sizeof rbuf_s) {
        rbuf = x86_worker_buffer(c, tid, 1, row_bytes, 1, oom);
        if (!rbuf) return;
    }
    float *zero_row_ptr = rbuf + kh * w_pad * 8;
    memset(zero_row_ptr, 0, w_pad * 8 * sizeof(float));

    size_t slot_ir_s[32];
    size_t *slot_ir = slot_ir_s;
    if (kh > 32) {
        slot_ir = x86_worker_buffer(c, tid, 2, kh, sizeof(size_t), oom);
        if (!slot_ir) return;
    }
    for (size_t k = 0; k < kh; k++) slot_ir[k] = SIZE_MAX;

    const float *rptr_s[32];
    const float **rptr = rptr_s;
    if (kh > 32) {
        rptr = x86_worker_buffer(c, tid, 3, kh, sizeof(const float *), oom);
        if (!rptr) return;
    }

    __m256 vsc = scale ? _mm256_loadu_ps(scale + ch0) : _mm256_set1_ps(1.0f);
    __m256 vbi = bias ? _mm256_loadu_ps(bias + ch0) : _mm256_setzero_ps();
    int is_3x3 = (kh == 3 && kw == 3);
    __m256 w0 = _mm256_setzero_ps(), w1 = _mm256_setzero_ps(), w2 = _mm256_setzero_ps();
    __m256 w3 = _mm256_setzero_ps(), w4 = _mm256_setzero_ps(), w5 = _mm256_setzero_ps();
    __m256 w6 = _mm256_setzero_ps(), w7 = _mm256_setzero_ps(), w8 = _mm256_setzero_ps();
    if (is_3x3) {
        w0 = _mm256_load_ps(wt + 0 * 8);
        w1 = _mm256_load_ps(wt + 1 * 8);
        w2 = _mm256_load_ps(wt + 2 * 8);
        w3 = _mm256_load_ps(wt + 3 * 8);
        w4 = _mm256_load_ps(wt + 4 * 8);
        w5 = _mm256_load_ps(wt + 5 * 8);
        w6 = _mm256_load_ps(wt + 6 * 8);
        w7 = _mm256_load_ps(wt + 7 * 8);
        w8 = _mm256_load_ps(wt + 8 * 8);
    }

    for (size_t oy = 0; oy < oh; oy++) {
        size_t top = oy * sh - pt;
        for (size_t kr = 0; kr < kh; kr++) {
            size_t ir = top + kr;
            if (ir < H) {
                size_t sl = ir % kh;
                float *dst = rbuf + sl * w_pad * 8;
                if (slot_ir[sl] != ir) {
                    x86_pack_dw8_row(x, ch0, H, W, ir, pl, w_pad, dst);
                    slot_ir[sl] = ir;
                }
                rptr[kr] = dst;
            } else {
                rptr[kr] = zero_row_ptr;
            }
        }

        for (size_t ox0 = 0; ox0 < ow; ox0 += 8) {
            size_t nw = ow - ox0 < 8 ? ow - ox0 : 8;
            __m256 ov[8];
            if (is_3x3) {
                const float *r0 = rptr[0], *r1 = rptr[1], *r2 = rptr[2];
                for (size_t u = 0; u < nw; u++) {
                    size_t col = (ox0 + u) * sw;
                    __m256 acc = _mm256_setzero_ps();
                    acc = X86_MADD(_mm256_load_ps(r0 + (col + 0) * 8), w0, acc);
                    acc = X86_MADD(_mm256_load_ps(r0 + (col + 1) * 8), w1, acc);
                    acc = X86_MADD(_mm256_load_ps(r0 + (col + 2) * 8), w2, acc);
                    acc = X86_MADD(_mm256_load_ps(r1 + (col + 0) * 8), w3, acc);
                    acc = X86_MADD(_mm256_load_ps(r1 + (col + 1) * 8), w4, acc);
                    acc = X86_MADD(_mm256_load_ps(r1 + (col + 2) * 8), w5, acc);
                    acc = X86_MADD(_mm256_load_ps(r2 + (col + 0) * 8), w6, acc);
                    acc = X86_MADD(_mm256_load_ps(r2 + (col + 1) * 8), w7, acc);
                    acc = X86_MADD(_mm256_load_ps(r2 + (col + 2) * 8), w8, acc);
                    ov[u] = x86_apply_scale_bias(acc, vsc, vbi, scale != NULL, bias != NULL);
                }
            } else {
                for (size_t u = 0; u < nw; u++) {
                    size_t col = (ox0 + u) * sw;
                    __m256 acc = _mm256_setzero_ps();
                    size_t wi = 0;
                    for (size_t kr = 0; kr < kh; kr++) {
                        const float *rx = rptr[kr] + col * 8;
                        for (size_t kq = 0; kq < kw; kq++, wi++)
                            acc = X86_MADD(_mm256_load_ps(rx + kq * 8), _mm256_load_ps(wt + wi * 8),
                                           acc);
                    }
                    ov[u] = x86_apply_scale_bias(acc, vsc, vbi, scale != NULL, bias != NULL);
                }
            }
            for (size_t u = nw; u < 8; u++) ov[u] = _mm256_setzero_ps();
            x86_transpose_8x8_ps(&ov[0], &ov[1], &ov[2], &ov[3], &ov[4], &ov[5], &ov[6], &ov[7]);

            if (nw == 8) {
                for (size_t r = 0; r < 8; r++)
                    x86_store8(y, ((ch0 + r) * oh + oy) * ow + ox0, ov[r]);
            } else if (y->type == BF16) {
                for (size_t r = 0; r < 8; r++) {
                    _Alignas(16) uint16_t tmp[8];
                    _mm_store_si128((__m128i *)tmp, x86_encode_avx2(ov[r]));
                    memcpy((uint16_t *)y->data + ((ch0 + r) * oh + oy) * ow + ox0, tmp,
                           nw * sizeof(uint16_t));
                }
            } else {
                for (size_t r = 0; r < 8; r++) {
                    _Alignas(32) float tmp[8];
                    _mm256_store_ps(tmp, ov[r]);
                    memcpy((float *)y->data + ((ch0 + r) * oh + oy) * ow + ox0, tmp,
                           nw * sizeof(float));
                }
            }
        }
    }
}

typedef struct {
    const kernel_call *c;
    size_t ch_base;
    size_t klen;
    size_t w_pad;
    size_t row_bytes;
    atomic_int *oom;
} x86_depthwise_job;

static void x86_depthwise_8ch_work(size_t start, size_t end, int tid, void *arg) {
    const x86_depthwise_job *j = (const x86_depthwise_job *)arg;
    for (size_t cg = start; cg < end; cg++)
        depthwise_8ch_group(j->c, tid, cg * 8, j->klen, j->w_pad, j->row_bytes, j->oom);
}

static void x86_depthwise_1ch_work(size_t start, size_t end, int tid, void *arg) {
    const x86_depthwise_job *j = (const x86_depthwise_job *)arg;
    for (size_t ch = start; ch < end; ch++)
        depthwise_1ch_channel(j->c, tid, j->ch_base + ch, j->klen, j->w_pad, j->row_bytes, j->oom);
}

static const char *x86_depthwise(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0];
    tensor *y = c->out;
    if (!y->count) return NULL;
    size_t C = y->dim[1], W = x->dim[3], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1];
    size_t klen;
    if (!velta_mul_size(kh, kw, &klen)) return "Out of memory";
    size_t work = y->count * klen;
    int run_threads = (c->threads > 1 && work >= 32768) ? c->threads : 1;

    atomic_int oom;
    atomic_init(&oom, 0);
    if (W <= 14 && C >= 8) {
        size_t w_pad8, row_bytes8, w_pad1 = 0, row_bytes1 = 0;
        if (!x86_row_buffer_size8(s, W, ow, &w_pad8, &row_bytes8)) return "Out of memory";
        size_t c_vec = C & ~(size_t)7u;
        size_t c_groups = c_vec / 8;
        if (c_vec < C && !x86_row_buffer_size(s, W, ow, &w_pad1, &row_bytes1))
            return "Out of memory";
        x86_depthwise_job job8 = {c, 0, klen, w_pad8, row_bytes8, &oom};
        velta_parallel_for(run_threads, c_groups, x86_depthwise_8ch_work, &job8);
        if (c_vec < C) {
            x86_depthwise_job job1 = {c, c_vec, klen, w_pad1, row_bytes1, &oom};
            velta_parallel_for(run_threads, C - c_vec, x86_depthwise_1ch_work, &job1);
        }
        return atomic_load_explicit(&oom, memory_order_relaxed) ? "Out of memory" : NULL;
    }

    size_t w_pad, row_bytes;
    if (!x86_row_buffer_size(s, W, ow, &w_pad, &row_bytes)) return "Out of memory";
    x86_depthwise_job job1 = {c, 0, klen, w_pad, row_bytes, &oom};
    velta_parallel_for(run_threads, C, x86_depthwise_1ch_work, &job1);
    return atomic_load_explicit(&oom, memory_order_relaxed) ? "Out of memory" : NULL;
}
