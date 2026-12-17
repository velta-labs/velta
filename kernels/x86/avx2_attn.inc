// AVX2 ATTENTION kernel and KV/mask helpers (included by exact_avx2.c).

// Pack all KV heads up to 8 MiB, otherwise reuse the workspace one head at a time.
static inline float *x86_reserve_kv(velta_buf *buf, size_t heads, size_t S, size_t D,
                                    size_t s_panels, size_t dv_panels, size_t *k_head,
                                    size_t *per_head, int *pack_all) {
    size_t v_head, total;
    if (!velta_mul_size(s_panels, D, k_head) || !velta_mul_size(*k_head, 16, k_head) ||
        !velta_mul_size(dv_panels, S, &v_head) || !velta_mul_size(v_head, 16, &v_head) ||
        !velta_add_size(*k_head, v_head, per_head) || !velta_mul_size(heads, *per_head, &total))
        return NULL;
    *pack_all = total <= 2097152u;
    return velta_reserve_floats(buf, *pack_all ? total : *per_head);
}

// Pack up to 16 columns [kc, nc] from row-major tensor v[S, Dv] (NOT transposed!) into dst[kc][16].
static inline void x86_pack_v16_panel(const tensor *v, size_t row0, size_t d0, size_t nc,
                                      size_t Dv, size_t kc, float *dst) {
    if (nc == 16) {
        if (v->type == F32) {
            const float *src = (const float *)v->data + row0 * Dv + d0;
            for (size_t k = 0; k < kc; k++, src += Dv, dst += 16) {
                _mm256_storeu_ps(dst, _mm256_loadu_ps(src));
                _mm256_storeu_ps(dst + 8, _mm256_loadu_ps(src + 8));
            }
            return;
        }
        if (v->type == BF16) {
            const uint16_t *src = (const uint16_t *)v->data + row0 * Dv + d0;
            for (size_t k = 0; k < kc; k++, src += Dv, dst += 16) {
                _mm256_storeu_ps(dst, x86_decode_avx2(_mm_loadu_si128((const __m128i *)src)));
                _mm256_storeu_ps(dst + 8,
                                 x86_decode_avx2(_mm_loadu_si128((const __m128i *)(src + 8))));
            }
            return;
        }
    }
    for (size_t k = 0; k < kc; k++) {
        float *d = dst + k * 16;
        size_t base = (row0 + k) * Dv + d0;
        for (size_t j = 0; j < nc; j++) d[j] = velta_readf(v, base + j);
        for (size_t j = nc; j < 16; j++) d[j] = 0.0f;
    }
}

// Compute exact max over a float array, preserving NaN propagation (matching v > peak || isnan(v)).
static inline float x86_max_f32_exact(const float *a, size_t n) {
    float peak = -INFINITY;
    size_t j = 0;
    if (n >= 8) {
        __m256 vmax = _mm256_set1_ps(-INFINITY);
        for (; j + 8 <= n; j += 8) {
            __m256 v = _mm256_loadu_ps(a + j);
            __m256 gt = _mm256_cmp_ps(v, vmax, _CMP_GT_OQ);
            __m256 unord = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
            vmax = _mm256_blendv_ps(vmax, v, _mm256_or_ps(gt, unord));
        }
        _Alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vmax);
        for (int t = 0; t < 8; t++) {
            float v = tmp[t];
            if (v > peak || isnan(v)) peak = v;
        }
    }
    for (; j < n; j++) {
        float v = a[j];
        if (v > peak || isnan(v)) peak = v;
    }
    return peak;
}

static inline const uint8_t *x86_attn_mask_row(const tensor *mask, size_t h, size_t qi,
                                               size_t *stride) {
    if (!mask) return NULL;
    size_t s1, s2, s3;
    velta_mask_strides_4d(mask, &s1, &s2, &s3);
    *stride = s3;
    return (const uint8_t *)mask->data + h * s1 + qi * s2;
}

// ---------------------------------------------------------------------------
// ATTENTION (packed-A 6x16 QK^T + fused softmax+pack + packed-A 6x16 PV)
// ---------------------------------------------------------------------------

static const char *x86_attention(const kernel_call *c) {
    const step *s = c->s;
    const tensor *q = c->in[0], *k = c->in[1], *v = c->in[2];
    const tensor *mask = s->n == 4 ? c->in[3] : NULL;
    tensor *out = c->out;
    size_t H = q->dim[1], T = q->dim[2], D = q->dim[3];
    size_t Hkv = k->dim[1], S = k->dim[2], Dv = v->dim[3];
    size_t groups = s->groups;
    float scale = s->scale;
    const uint16_t *table = c->table;

    size_t s_pad, dv_pad;
    if (!velta_add_size(S, 15, &s_pad) || !velta_add_size(Dv, 15, &dv_pad)) return "Out of memory";
    size_t s_panels = s_pad / 16, dv_panels = dv_pad / 16;
    // Avoid 4 KiB aliasing between score rows.
    size_t s_stride = s_panels * 16;
    if (!(s_stride & 127u) && !velta_add_size(s_stride, 16, &s_stride)) return "Out of memory";
    size_t k_head_floats, per_kv_floats;
    int pack_all;
    float *kv_buf = x86_reserve_kv(c->aux, Hkv, S, D, s_panels, dv_panels, &k_head_floats,
                                   &per_kv_floats, &pack_all);
    if (!kv_buf) return "Out of memory";

    size_t q_tiles = (T + 5) / 6;
    size_t work = H * T * S * (D + Dv);
    int threads = c->threads;
    size_t kv_outer_iters = pack_all ? 1 : Hkv;
    int run_threads = (threads > 1 && work >= 32768) ? threads : 1;
    (void)run_threads;

    for (size_t kv_iter = 0; kv_iter < kv_outer_iters; kv_iter++) {
        size_t kv_start = pack_all ? 0 : kv_iter;
        size_t kv_count = pack_all ? Hkv : 1;
        size_t h_start = pack_all ? 0 : kv_iter * groups;
        size_t h_count = pack_all ? H : groups;
        size_t total_tasks = h_count * q_tiles;

        int oom = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(run_threads) if (run_threads > 1)
#endif
        {
#ifdef VELTA_X86_FAST
            unsigned saved_csr = _mm_getcsr();
            if (table) _mm_setcsr(saved_csr | 0x8040u);
#endif
            // 1. Cooperatively pack K and V panels
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (size_t idx = 0; idx < kv_count * (s_panels + dv_panels); idx++) {
                size_t kvl = idx / (s_panels + dv_panels);
                size_t p = idx % (s_panels + dv_panels);
                size_t kvh = kv_start + kvl;
                float *base = kv_buf + kvl * per_kv_floats;
                if (p < s_panels) {
                    size_t j0 = p * 16;
                    size_t nc = S - j0 < 16 ? S - j0 : 16;
                    x86_pack_b16_panel(k, kvh * S + j0, nc, 0, D, D, base + p * D * 16);
                } else {
                    size_t dp = p - s_panels;
                    size_t d0 = dp * 16;
                    size_t nc = Dv - d0 < 16 ? Dv - d0 : 16;
                    x86_pack_v16_panel(v, kvh * S, d0, nc, Dv, S,
                                       base + k_head_floats + dp * S * 16);
                }
            }

            // 2. Compute QK^T, fused softmax+pack, and PV
#ifdef _OPENMP
#pragma omp for schedule(static) nowait
#endif
            for (size_t task = 0; task < total_tasks; task++) {
                size_t hl = task / q_tiles;
                size_t qt = task % q_tiles;
                size_t h = h_start + hl;
                size_t kvl = pack_all ? (h / groups) : 0;
                size_t i0 = qt * 6;
                size_t mr = T - i0 < 6 ? T - i0 : 6;

                const float *k_pack = kv_buf + kvl * per_kv_floats;
                const float *v_pack = k_pack + k_head_floats;

                _Alignas(64) float q_stack[6 * 256];
                _Alignas(64) float s_stack[6 * 1056];
                _Alignas(64) float p_stack[6 * 1040];
                _Alignas(64) float o_stack[6 * 16];
                float *q_pack = q_stack;
                float *scores = s_stack;
                float *p_pack = p_stack;
                if (D > 256) {
                    q_pack = x86_worker_buffer(c, 0, D, 6 * sizeof(float), &oom);
                    if (!q_pack) continue;
                }
                if (s_stride > 1056) {
                    scores = x86_worker_buffer(c, 1, s_stride, 6 * sizeof(float), &oom);
                    if (!scores) continue;
                }
                if (S > 1040) {
                    p_pack = x86_worker_buffer(c, 2, S, 6 * sizeof(float), &oom);
                    if (!p_pack) continue;
                }

                x86_pack_a6_tensor(q, h * T + i0, mr, 0, D, D, q_pack);

                for (size_t sp = 0; sp < s_panels; sp++)
                    gemm_mr16_packed(mr, D, q_pack, k_pack + sp * D * 16, scores + sp * 16,
                                     s_stride, 1);

                float peak_row[6] = {-INFINITY, -INFINITY, -INFINITY,
                                     -INFINITY, -INFINITY, -INFINITY};
                float inv_row[6] = {0, 0, 0, 0, 0, 0};
                int zero_row[6] = {0, 0, 0, 0, 0, 0};
                int any_zero = 0;
                __m256 vscale = _mm256_set1_ps(scale);

                for (size_t r = 0; r < mr; r++) {
                    size_t qi = i0 + r;
                    float *a = scores + r * s_stride;
                    float peak;
                    if (!s->causal && !mask) {
                        __m256 vmax = _mm256_set1_ps(-INFINITY);
                        size_t j = 0;
                        for (; j + 8 <= S; j += 8) {
                            __m256 vv = _mm256_mul_ps(_mm256_loadu_ps(a + j), vscale);
                            _mm256_storeu_ps(a + j, vv);
                            __m256 gt = _mm256_cmp_ps(vv, vmax, _CMP_GT_OQ);
                            __m256 unord = _mm256_cmp_ps(vv, vv, _CMP_UNORD_Q);
                            vmax = _mm256_blendv_ps(vmax, vv, _mm256_or_ps(gt, unord));
                        }
                        _Alignas(32) float tmp[8];
                        _mm256_store_ps(tmp, vmax);
                        peak = -INFINITY;
                        for (int t = 0; t < 8; t++) {
                            float vv = tmp[t];
                            if (vv > peak || isnan(vv)) peak = vv;
                        }
                        for (; j < S; j++) {
                            float vv = a[j] * scale;
                            a[j] = vv;
                            if (vv > peak || isnan(vv)) peak = vv;
                        }
                    } else {
                        size_t j = 0;
                        for (; j + 8 <= S; j += 8)
                            _mm256_storeu_ps(a + j, _mm256_mul_ps(_mm256_loadu_ps(a + j), vscale));
                        for (; j < S; j++) a[j] *= scale;

                        if (s->causal && qi + 1 < S) {
                            for (size_t c_j = qi + 1; c_j < S; c_j++) a[c_j] += -INFINITY;
                        }
                        if (mask) {
                            size_t m_stride = 0;
                            const uint8_t *mrow = x86_attn_mask_row(mask, h, qi, &m_stride);
                            if (m_stride == 0) {
                                if (!mrow[0])
                                    for (size_t c_j = 0; c_j < S; c_j++) a[c_j] += -INFINITY;
                            } else {
                                for (size_t c_j = 0; c_j < S; c_j++)
                                    if (!mrow[c_j]) a[c_j] += -INFINITY;
                            }
                        }
                        peak = x86_max_f32_exact(a, S);
                    }
                    peak_row[r] = peak;
                    if (peak == -INFINITY && table) {
                        zero_row[r] = 1;
                        any_zero = 1;
                    }
                }

                if (table) {
                    if (mr == 6 && !any_zero) {
                        const float *a0 = scores + 0 * s_stride, *a1 = scores + 1 * s_stride;
                        const float *a2 = scores + 2 * s_stride, *a3 = scores + 3 * s_stride;
                        const float *a4 = scores + 4 * s_stride, *a5 = scores + 5 * s_stride;
                        __m256 vp0 = _mm256_set1_ps(peak_row[0]), vp1 = _mm256_set1_ps(peak_row[1]);
                        __m256 vp2 = _mm256_set1_ps(peak_row[2]), vp3 = _mm256_set1_ps(peak_row[3]);
                        __m256 vp4 = _mm256_set1_ps(peak_row[4]), vp5 = _mm256_set1_ps(peak_row[5]);
                        float s0 = 0, s1 = 0, s2 = 0, s3 = 0, s4 = 0, s5 = 0;
                        size_t j0 = 0;
                        for (; j0 + 8 <= S; j0 += 8) {
                            _Alignas(16) uint16_t idx[6][8];
                            _mm_store_si128(
                                (__m128i *)idx[0],
                                x86_encode_avx2(_mm256_sub_ps(_mm256_loadu_ps(a0 + j0), vp0)));
                            _mm_store_si128(
                                (__m128i *)idx[1],
                                x86_encode_avx2(_mm256_sub_ps(_mm256_loadu_ps(a1 + j0), vp1)));
                            _mm_store_si128(
                                (__m128i *)idx[2],
                                x86_encode_avx2(_mm256_sub_ps(_mm256_loadu_ps(a2 + j0), vp2)));
                            _mm_store_si128(
                                (__m128i *)idx[3],
                                x86_encode_avx2(_mm256_sub_ps(_mm256_loadu_ps(a3 + j0), vp3)));
                            _mm_store_si128(
                                (__m128i *)idx[4],
                                x86_encode_avx2(_mm256_sub_ps(_mm256_loadu_ps(a4 + j0), vp4)));
                            _mm_store_si128(
                                (__m128i *)idx[5],
                                x86_encode_avx2(_mm256_sub_ps(_mm256_loadu_ps(a5 + j0), vp5)));
                            float *pd = p_pack + j0 * 6;
                            for (int u = 0; u < 8; u++, pd += 6) {
                                float v0 = velta_decode(table[idx[0][u]]);
                                float v1 = velta_decode(table[idx[1][u]]);
                                float v2 = velta_decode(table[idx[2][u]]);
                                float v3 = velta_decode(table[idx[3][u]]);
                                float v4 = velta_decode(table[idx[4][u]]);
                                float v5 = velta_decode(table[idx[5][u]]);
                                s0 += v0;
                                s1 += v1;
                                s2 += v2;
                                s3 += v3;
                                s4 += v4;
                                s5 += v5;
                                pd[0] = v0;
                                pd[1] = v1;
                                pd[2] = v2;
                                pd[3] = v3;
                                pd[4] = v4;
                                pd[5] = v5;
                            }
                        }
                        for (; j0 < S; j0++) {
                            float *pd = p_pack + j0 * 6;
                            float v0 = velta_decode(table[velta_encode(a0[j0] - peak_row[0])]);
                            float v1 = velta_decode(table[velta_encode(a1[j0] - peak_row[1])]);
                            float v2 = velta_decode(table[velta_encode(a2[j0] - peak_row[2])]);
                            float v3 = velta_decode(table[velta_encode(a3[j0] - peak_row[3])]);
                            float v4 = velta_decode(table[velta_encode(a4[j0] - peak_row[4])]);
                            float v5 = velta_decode(table[velta_encode(a5[j0] - peak_row[5])]);
                            s0 += v0;
                            s1 += v1;
                            s2 += v2;
                            s3 += v3;
                            s4 += v4;
                            s5 += v5;
                            pd[0] = v0;
                            pd[1] = v1;
                            pd[2] = v2;
                            pd[3] = v3;
                            pd[4] = v4;
                            pd[5] = v5;
                        }
                        inv_row[0] = 1.0f / s0;
                        inv_row[1] = 1.0f / s1;
                        inv_row[2] = 1.0f / s2;
                        inv_row[3] = 1.0f / s3;
                        inv_row[4] = 1.0f / s4;
                        inv_row[5] = 1.0f / s5;
                    } else {
                        float sums[6] = {0, 0, 0, 0, 0, 0};
                        size_t j0 = 0;
                        for (; j0 + 8 <= S; j0 += 8) {
                            _Alignas(16) uint16_t idx[6][8];
                            for (size_t r = 0; r < mr; r++) {
                                if (!zero_row[r]) {
                                    __m256 z = _mm256_sub_ps(
                                        _mm256_loadu_ps(scores + r * s_stride + j0),
                                        _mm256_set1_ps(peak_row[r]));
                                    _mm_store_si128((__m128i *)idx[r], x86_encode_avx2(z));
                                }
                            }
                            float *pd = p_pack + j0 * 6;
                            for (int u = 0; u < 8; u++, pd += 6) {
                                for (size_t r = 0; r < mr; r++) {
                                    float ve = zero_row[r] ? 0.0f : velta_decode(table[idx[r][u]]);
                                    sums[r] += ve;
                                    pd[r] = ve;
                                }
                                for (size_t r = mr; r < 6; r++) pd[r] = 0.0f;
                            }
                        }
                        for (; j0 < S; j0++) {
                            float *pd = p_pack + j0 * 6;
                            for (size_t r = 0; r < mr; r++) {
                                float ve = zero_row[r]
                                               ? 0.0f
                                               : velta_decode(table[velta_encode(
                                                     scores[r * s_stride + j0] - peak_row[r])]);
                                sums[r] += ve;
                                pd[r] = ve;
                            }
                            for (size_t r = mr; r < 6; r++) pd[r] = 0.0f;
                        }
                        for (size_t r = 0; r < mr; r++)
                            inv_row[r] = zero_row[r] ? 0.0f : (1.0f / sums[r]);
                    }
                } else {
                    for (size_t r = 0; r < mr; r++) {
                        float *a = scores + r * s_stride;
#ifdef VELTA_X86_FAST
                        if (peak_row[r] == -INFINITY) {
                            inv_row[r] = 1.0f;
                            memset(a, 0, S * sizeof(float));
                            continue;
                        }
                        __m256 vpeak = _mm256_set1_ps(peak_row[r]);
                        __m256 vsum0 = _mm256_setzero_ps(), vsum1 = _mm256_setzero_ps();
                        float sum_tail = 0.0f;
                        size_t jj = 0;
                        for (; jj + 16 <= S; jj += 16) {
                            __m256 vf0 =
                                fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(a + jj), vpeak));
                            __m256 vf1 =
                                fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(a + jj + 8), vpeak));
                            _mm256_storeu_ps(a + jj, vf0);
                            _mm256_storeu_ps(a + jj + 8, vf1);
                            vsum0 = _mm256_add_ps(vsum0, vf0);
                            vsum1 = _mm256_add_ps(vsum1, vf1);
                        }
                        for (; jj + 8 <= S; jj += 8) {
                            __m256 vf = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(a + jj), vpeak));
                            _mm256_storeu_ps(a + jj, vf);
                            vsum0 = _mm256_add_ps(vsum0, vf);
                        }
                        for (; jj < S; jj++) {
                            float v_e = expf(a[jj] - peak_row[r]);
                            a[jj] = v_e;
                            sum_tail += v_e;
                        }
                        inv_row[r] = 1.0f / (hsum256_ps(_mm256_add_ps(vsum0, vsum1)) + sum_tail);
#else
                        float peak = peak_row[r], sum = 0.0f;
                        for (size_t jj = 0; jj < S; jj++) {
                            a[jj] = expf(a[jj] - peak);
                            sum += a[jj];
                        }
                        if (peak == -INFINITY) {
                            for (size_t jj = 0; jj < S; jj++) a[jj] = 0.0f;
                        } else {
                            for (size_t jj = 0; jj < S; jj++) a[jj] /= sum;
                        }
                        inv_row[r] = 1.0f;
#endif
                    }
                    x86_pack_a6_f32(scores, s_stride, mr, S, p_pack);
                }

                // PV across all dv_panels
                for (size_t dp = 0; dp < dv_panels; dp++) {
                    size_t d0 = dp * 16;
                    size_t nc = Dv - d0 < 16 ? Dv - d0 : 16;
                    gemm_mr16_packed(mr, S, p_pack, v_pack + dp * S * 16, o_stack, 16, 1);
                    for (size_t r = 0; r < mr; r++) {
                        size_t row_off = (h * T + i0 + r) * Dv + d0;
                        if (zero_row[r]) {
                            for (size_t j = 0; j < nc; j++) velta_writef(out, row_off + j, 0.0f);
                            continue;
                        }
                        const float *orow = o_stack + r * 16;
#ifndef VELTA_X86_FAST
                        if (!table) {
                            if (nc == 16) {
                                x86_store8(out, row_off, _mm256_load_ps(orow));
                                x86_store8(out, row_off + 8, _mm256_load_ps(orow + 8));
                            } else {
                                size_t j = 0;
                                if (nc >= 8) {
                                    x86_store8(out, row_off, _mm256_load_ps(orow));
                                    j = 8;
                                }
                                for (; j < nc; j++) velta_writef(out, row_off + j, orow[j]);
                            }
                            continue;
                        }
#endif
                        __m256 vinv = _mm256_set1_ps(inv_row[r]);
                        if (nc == 16) {
                            x86_store8(out, row_off, _mm256_mul_ps(_mm256_load_ps(orow), vinv));
                            x86_store8(out, row_off + 8,
                                       _mm256_mul_ps(_mm256_load_ps(orow + 8), vinv));
                        } else {
                            size_t j = 0;
                            if (nc >= 8) {
                                x86_store8(out, row_off,
                                           _mm256_mul_ps(_mm256_load_ps(orow), vinv));
                                j = 8;
                            }
                            for (; j < nc; j++)
                                velta_writef(out, row_off + j, orow[j] * inv_row[r]);
                        }
                    }
                }
            }
#ifdef VELTA_X86_FAST
            if (table) _mm_setcsr(saved_csr);
#endif
        }
        if (oom) return "Out of memory";
    }
    return NULL;
}
