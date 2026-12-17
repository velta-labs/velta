// Exact-mode-only AVX2 kernels: encode/decode, pool, unary, binary, permute, gather.
// Included by exact_avx2.c under #ifndef VELTA_X86_FAST.

// ---------------------------------------------------------------------------
// Boundary conversion: FP32 -> BF16 encode and BF16/RETURN -> FP32 decode (X1)
// ---------------------------------------------------------------------------

static void x86_encode_array(size_t n, const void *src, uint16_t *dst, int threads) {
    const unsigned char *bytes = src;
    size_t vec_n = n & ~(size_t)15;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#else
    (void)threads;
#endif
    for (size_t i = 0; i < vec_n; i += 16) {
        __m256 lo, hi;
        memcpy(&lo, bytes + i * sizeof(float), sizeof lo);
        memcpy(&hi, bytes + (i + 8) * sizeof(float), sizeof hi);
        __m256i r0 = x86_encode_avx2_i32(lo);
        __m256i r1 = x86_encode_avx2_i32(hi);
        __m256i packed = _mm256_permute4x64_epi64(_mm256_packus_epi32(r0, r1), 0xD8);
        memcpy(dst + i, &packed, sizeof packed);
    }
    for (size_t i = vec_n; i < n; i++) {
        float v;
        memcpy(&v, bytes + i * sizeof(float), sizeof v);
        dst[i] = velta_encode(v);
    }
}

static void x86_decode_result(const tensor *t, void *dst, int threads) {
    if (t->type != RETURN && t->type != BF16) {
        memcpy(dst, t->data, t->count * width(t->type));
        return;
    }
    size_t n = t->count;
    size_t vec_n = n & ~(size_t)15;
    unsigned char *bytes = dst;
    if (t->type == BF16) {
        const uint16_t *src = (const uint16_t *)t->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#else
        (void)threads;
#endif
        for (size_t i = 0; i < vec_n; i += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
            __m256i abs_v = _mm256_and_si256(v, _mm256_set1_epi16(0x7fff));
            __m256i is_nan = _mm256_cmpgt_epi16(abs_v, _mm256_set1_epi16(0x7f80));
            v = _mm256_blendv_epi8(v, _mm256_set1_epi16(0x7fc0), is_nan);
            __m256i u0 =
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_castsi256_si128(v)), 16);
            __m256i u1 =
                _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm256_extracti128_si256(v, 1)), 16);
            memcpy(bytes + i * 4, &u0, sizeof u0);
            memcpy(bytes + (i + 8) * 4, &u1, sizeof u1);
        }
        for (size_t i = vec_n; i < n; i++) {
            uint32_t u = (uint32_t)src[i] << 16;
            if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
            memcpy(bytes + i * 4, &u, 4);
        }
        return;
    }
    const float *src = (const float *)t->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#else
    (void)threads;
#endif
    for (size_t i = 0; i < vec_n; i += 16) {
        __m256i u0 = _mm256_castps_si256(_mm256_loadu_ps(src + i));
        __m256i u1 = _mm256_castps_si256(_mm256_loadu_ps(src + i + 8));
        __m256i m = _mm256_set1_epi32(0x7fffffff);
        __m256i inf = _mm256_set1_epi32(0x7f800000);
        __m256i qnan = _mm256_set1_epi32(0x7fc00000);
        u0 = _mm256_blendv_epi8(u0, qnan, _mm256_cmpgt_epi32(_mm256_and_si256(u0, m), inf));
        u1 = _mm256_blendv_epi8(u1, qnan, _mm256_cmpgt_epi32(_mm256_and_si256(u1, m), inf));
        memcpy(bytes + i * 4, &u0, sizeof u0);
        memcpy(bytes + (i + 8) * 4, &u1, sizeof u1);
    }
    for (size_t i = vec_n; i < n; i++) {
        uint32_t u;
        memcpy(&u, src + i, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
        memcpy(bytes + i * 4, &u, 4);
    }
}

// ---------------------------------------------------------------------------
// MAX POOL2D (Exact AVX2: rolling row ring buffer + 16-wide first-max + NaN)
// ---------------------------------------------------------------------------

static inline __m256 avx2_max_first_nan(__m256 best, __m256 v) {
    __m256 gt = _mm256_cmp_ps(v, best, _CMP_GT_OQ);
    __m256 unord = _mm256_cmp_ps(v, v, _CMP_UNORD_Q);
    return _mm256_blendv_ps(best, v, _mm256_or_ps(gt, unord));
}

static const char *x86_exact_pool(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0];
    tensor *y = c->out;
    size_t C = y->dim[1], H = x->dim[2], W = x->dim[3], oh = y->dim[2], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1], sh = s->stride[0], sw = s->stride[1];
    size_t pt = s->padding[0], pl = s->padding[2];
    size_t w_pad, row_bytes;
    if (!x86_row_buffer_size(s, W, ow, &w_pad, &row_bytes)) return "Out of memory";
    size_t work = y->count * kh * kw;

    int oom = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(c->threads) if (c->threads > 1 && work >= 32768)
#else
    (void)work;
#endif
    for (size_t ch = 0; ch < C; ch++) {
        _Alignas(32) float rbuf_s[4096];
        float *rbuf = rbuf_s;
        if (row_bytes > sizeof rbuf_s) {
            rbuf = x86_worker_buffer(c, 1, row_bytes, 1, &oom);
            if (!rbuf) continue;
        }
        float *neg_inf_row = rbuf + kh * w_pad;
        for (size_t p = 0; p < w_pad; p++) neg_inf_row[p] = -INFINITY;

        size_t slot_ir_s[32];
        size_t *slot_ir = slot_ir_s;
        if (kh > 32) {
            slot_ir = x86_worker_buffer(c, 2, kh, sizeof(size_t), &oom);
            if (!slot_ir) continue;
        }
        for (size_t k = 0; k < kh; k++) slot_ir[k] = SIZE_MAX;

        const float *rptr_s[32];
        const float **rptr = rptr_s;
        if (kh > 32) {
            rptr = x86_worker_buffer(c, 3, kh, sizeof(const float *), &oom);
            if (!rptr) continue;
        }

        for (size_t oy = 0; oy < oh; oy++) {
            size_t top = oy * sh - pt;
            for (size_t kr = 0; kr < kh; kr++) {
                size_t ir = top + kr;
                if (ir < H) {
                    size_t sl = ir % kh;
                    float *dst = rbuf + sl * w_pad;
                    if (slot_ir[sl] != ir) {
                        for (size_t p = 0; p < pl; p++) dst[p] = -INFINITY;
                        x86_decode_slice(x, (ch * H + ir) * W, dst + pl, W);
                        for (size_t p = pl + W; p < w_pad; p++) dst[p] = -INFINITY;
                        slot_ir[sl] = ir;
                    }
                    rptr[kr] = dst;
                } else {
                    rptr[kr] = neg_inf_row;
                }
            }
            size_t y_row = (ch * oh + oy) * ow;
            size_t ox = 0;
            if (sw == 1) {
                for (; ox + 16 <= ow; ox += 16) {
                    __m256 b0 = _mm256_set1_ps(-INFINITY), b1 = _mm256_set1_ps(-INFINITY);
                    for (size_t kr = 0; kr < kh; kr++) {
                        const float *rx = rptr[kr] + ox;
                        for (size_t kq = 0; kq < kw; kq++) {
                            b0 = avx2_max_first_nan(b0, _mm256_loadu_ps(rx + kq));
                            b1 = avx2_max_first_nan(b1, _mm256_loadu_ps(rx + kq + 8));
                        }
                    }
                    x86_store8(y, y_row + ox, b0);
                    x86_store8(y, y_row + ox + 8, b1);
                }
                for (; ox + 8 <= ow; ox += 8) {
                    __m256 best = _mm256_set1_ps(-INFINITY);
                    for (size_t kr = 0; kr < kh; kr++) {
                        const float *rx = rptr[kr] + ox;
                        for (size_t kq = 0; kq < kw; kq++)
                            best = avx2_max_first_nan(best, _mm256_loadu_ps(rx + kq));
                    }
                    x86_store8(y, y_row + ox, best);
                }
            } else if (sw == 2) {
                for (; ox + 16 <= ow; ox += 16) {
                    __m256 b0 = _mm256_set1_ps(-INFINITY), b1 = _mm256_set1_ps(-INFINITY);
                    for (size_t kr = 0; kr < kh; kr++) {
                        const float *rx = rptr[kr] + ox * 2;
                        for (size_t kq = 0; kq < kw; kq++) {
                            b0 = avx2_max_first_nan(b0, x86_load_stride2_8(rx + kq));
                            b1 = avx2_max_first_nan(b1, x86_load_stride2_8(rx + kq + 16));
                        }
                    }
                    x86_store8(y, y_row + ox, b0);
                    x86_store8(y, y_row + ox + 8, b1);
                }
                for (; ox + 8 <= ow; ox += 8) {
                    __m256 best = _mm256_set1_ps(-INFINITY);
                    for (size_t kr = 0; kr < kh; kr++) {
                        const float *rx = rptr[kr] + ox * 2;
                        for (size_t kq = 0; kq < kw; kq++)
                            best = avx2_max_first_nan(best, x86_load_stride2_8(rx + kq));
                    }
                    x86_store8(y, y_row + ox, best);
                }
            }
            for (; ox < ow; ox++) {
                float best = -INFINITY;
                for (size_t kr = 0; kr < kh; kr++) {
                    const float *rx = rptr[kr] + ox * sw;
                    for (size_t kq = 0; kq < kw; kq++) {
                        float v = rx[kq];
                        if (v > best || isnan(v)) best = v;
                    }
                }
                velta_writef(y, y_row + ox, best);
            }
        }
    }
    return oom ? "Out of memory" : NULL;
}

// ---------------------------------------------------------------------------
// ELEMWISE (Exact AVX2: RELU, RELU6, NEG, LUT ops, ADD, MUL, LE)
// ---------------------------------------------------------------------------

static const char *x86_exact_unary_bf16_fast(const kernel_call *c) {
    const tensor *x = c->in[0];
    tensor *y = c->out;
    operation op = c->s->op;
    size_t n = y->count;
    int threads = c->threads;
    (void)threads;

    if (x->type == BF16 && y->type == BF16 && (op == RELU || op == RELU6 || op == NEG)) {
        const uint16_t *src = (const uint16_t *)x->data;
        uint16_t *dst = (uint16_t *)y->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#endif
        for (size_t i = 0; i < (n & ~(size_t)15); i += 16) {
            __m256i v = _mm256_loadu_si256((const __m256i *)(src + i));
            __m256i abs_v = _mm256_and_si256(v, _mm256_set1_epi16(0x7fff));
            __m256i is_nan = _mm256_cmpgt_epi16(abs_v, _mm256_set1_epi16(0x7f80));
            __m256i res;
            if (op == NEG) {
                res = _mm256_xor_si256(v, _mm256_set1_epi16((short)0x8000));
            } else {
                __m256i is_neg = _mm256_cmpgt_epi16(_mm256_setzero_si256(), v);
                __m256i nz = _mm256_cmpgt_epi16(abs_v, _mm256_setzero_si256());
                res = _mm256_andnot_si256(_mm256_and_si256(is_neg, nz), v);
                if (op == RELU6) {
                    __m256i gt6 = _mm256_cmpgt_epi16(res, _mm256_set1_epi16(0x40c0));
                    res = _mm256_blendv_epi8(res, _mm256_set1_epi16(0x40c0), gt6);
                }
            }
            res = _mm256_blendv_epi8(res, _mm256_set1_epi16(0x7fc0), is_nan);
            _mm256_storeu_si256((__m256i *)(dst + i), res);
        }
        for (size_t i = n & ~(size_t)15; i < n; i++) {
            uint16_t b = src[i];
            if ((b & 0x7fffu) > 0x7f80u)
                dst[i] = 0x7fc0u;
            else if (op == NEG)
                dst[i] = b ^ 0x8000u;
            else if (b > 0x8000u)
                dst[i] = 0;
            else if (op == RELU6 && b > 0x40c0u && b <= 0x7f80u)
                dst[i] = 0x40c0u;
            else
                dst[i] = b;
        }
        return NULL;
    }

    if (c->table) {
        const uint16_t *tbl = c->table;
        uint16_t *dst = (uint16_t *)y->data;
        if (x->type == BF16) {
            const uint16_t *src = (const uint16_t *)x->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 32768)
#endif
            for (size_t i = 0; i < (n & ~(size_t)7); i += 8) {
                uint16_t r0 = tbl[src[i + 0]], r1 = tbl[src[i + 1]];
                uint16_t r2 = tbl[src[i + 2]], r3 = tbl[src[i + 3]];
                uint16_t r4 = tbl[src[i + 4]], r5 = tbl[src[i + 5]];
                uint16_t r6 = tbl[src[i + 6]], r7 = tbl[src[i + 7]];
                dst[i + 0] = r0;
                dst[i + 1] = r1;
                dst[i + 2] = r2;
                dst[i + 3] = r3;
                dst[i + 4] = r4;
                dst[i + 5] = r5;
                dst[i + 6] = r6;
                dst[i + 7] = r7;
            }
            for (size_t i = n & ~(size_t)7; i < n; i++) dst[i] = tbl[src[i]];
        } else {
            const float *src = (const float *)x->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 32768)
#endif
            for (size_t i = 0; i < (n & ~(size_t)7); i += 8) {
                _Alignas(16) uint16_t idx[8];
                _mm_store_si128((__m128i *)idx, x86_encode_avx2(_mm256_loadu_ps(src + i)));
                for (int t = 0; t < 8; t++) dst[i + t] = tbl[idx[t]];
            }
            for (size_t i = n & ~(size_t)7; i < n; i++) dst[i] = tbl[velta_encode(src[i])];
        }
        return NULL;
    }

    if (op == NEG || op == RELU || op == RELU6) {
        __m256 vneg0 = _mm256_set1_ps(-0.0f);
        __m256 vzero = _mm256_setzero_ps();
        __m256 vsix = _mm256_set1_ps(6.0f);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#endif
        for (size_t i = 0; i < (n & ~(size_t)7); i += 8) {
            __m256 v = x86_load8(x, i);
            if (op == NEG) {
                v = _mm256_xor_ps(v, vneg0);
            } else {
                __m256 lt0 = _mm256_cmp_ps(v, vzero, _CMP_LT_OQ);
                v = _mm256_blendv_ps(v, vzero, lt0);
                if (op == RELU6) {
                    __m256 gt6 = _mm256_cmp_ps(v, vsix, _CMP_GT_OQ);
                    v = _mm256_blendv_ps(v, vsix, gt6);
                }
            }
            x86_store8(y, i, v);
        }
        for (size_t i = n & ~(size_t)7; i < n; i++) {
            float v = velta_readf(x, i);
            if (op == NEG)
                v = -v;
            else if (op == RELU)
                v = v < 0 ? 0 : v;
            else
                v = v < 0 ? 0 : v > 6 ? 6 : v;
            velta_writef(y, i, v);
        }
        return NULL;
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 4096)
#endif
    for (size_t i = 0; i < n; i++) {
        float v = velta_readf(x, i);
        float r;
        if (op == SILU)
            r = v / (1.0f + expf(-v));
        else if (op == MISH)
            r = v * tanhf(v > 20.0f ? v : log1pf(expf(v)));
        else if (op == TANH)
            r = tanhf(v);
        else if (op == GELU)
            r = v * (0.5f + 0.5f * (float)erf(v / sqrtf(2.0f)));
        else {
            float z = v < -8.0f ? -8.0f : v > 8.0f ? 8.0f : v;
            r = v * (0.5f + 0.5f * tanhf(0.7978845608f * z * (1.0f + 0.044715f * z * z)));
        }
        velta_writef(y, i, r);
    }
    return NULL;
}

static inline void compute_bcast_strides(const tensor *x, const tensor *y, size_t strides[8]) {
    size_t off = y->rank - x->rank;
    size_t st = 1;
    for (size_t j = y->rank; j--;) {
        if (j >= off) {
            size_t dim = x->dim[j - off];
            strides[j] = dim == 1 ? 0 : st;
            st *= dim;
        } else {
            strides[j] = 0;
        }
    }
}

static const char *x86_exact_binary(const kernel_call *c) {
    const tensor *a = c->in[0], *b = c->in[1];
    tensor *y = c->out;
    operation op = c->s->op;
    size_t n = y->count;
    if (!n) return NULL;
    int threads = c->threads;
    (void)threads;

    if (op == LE && (a->type == I32 || a->type == BOOL)) {
        size_t sa[8], sb[8];
        compute_bcast_strides(a, y, sa);
        compute_bcast_strides(b, y, sb);
        for (size_t i = 0; i < n; i++) {
            size_t rem = i, la = 0, lb = 0;
            for (size_t j = y->rank; j--;) {
                size_t idx = rem % y->dim[j];
                rem /= y->dim[j];
                la += idx * sa[j];
                lb += idx * sb[j];
            }
            bool v = a->type == I32 ? ((const int32_t *)a->data)[la] <= ((const int32_t *)b->data)[lb]
                                    : !!((const uint8_t *)a->data)[la] <=
                                          !!((const uint8_t *)b->data)[lb];
            ((uint8_t *)y->data)[i] = v;
        }
        return NULL;
    }

    if (a->count == n && b->count == n) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#endif
        for (size_t i = 0; i < (n & ~(size_t)7); i += 8) {
            __m256 va = x86_load8(a, i), vb = x86_load8(b, i);
            if (op == ADD)
                x86_store8(y, i, _mm256_add_ps(va, vb));
            else if (op == MUL)
                x86_store8(y, i, _mm256_mul_ps(va, vb));
            else {
                int m = _mm256_movemask_ps(_mm256_cmp_ps(va, vb, _CMP_LE_OQ));
                for (int t = 0; t < 8; t++) ((uint8_t *)y->data)[i + t] = (uint8_t)((m >> t) & 1);
            }
        }
        for (size_t i = n & ~(size_t)7; i < n; i++) {
            float va = velta_readf(a, i), vb = velta_readf(b, i);
            if (op == ADD)
                velta_writef(y, i, va + vb);
            else if (op == MUL)
                velta_writef(y, i, va * vb);
            else
                ((uint8_t *)y->data)[i] = (uint8_t)(va <= vb);
        }
        return NULL;
    }

    if (b->count == 1 || a->count == 1) {
        int swap = (a->count == 1 && b->count != 1);
        const tensor *vec = swap ? b : a;
        float sc = velta_readf(swap ? a : b, 0);
        __m256 vsc = _mm256_set1_ps(sc);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#endif
        for (size_t i = 0; i < (n & ~(size_t)7); i += 8) {
            __m256 vv = x86_load8(vec, i);
            if (op == ADD)
                x86_store8(y, i, swap ? _mm256_add_ps(vsc, vv) : _mm256_add_ps(vv, vsc));
            else if (op == MUL)
                x86_store8(y, i, swap ? _mm256_mul_ps(vsc, vv) : _mm256_mul_ps(vv, vsc));
            else {
                __m256 cmp = swap ? _mm256_cmp_ps(vsc, vv, _CMP_LE_OQ)
                                  : _mm256_cmp_ps(vv, vsc, _CMP_LE_OQ);
                int m = _mm256_movemask_ps(cmp);
                for (int t = 0; t < 8; t++) ((uint8_t *)y->data)[i + t] = (uint8_t)((m >> t) & 1);
            }
        }
        for (size_t i = n & ~(size_t)7; i < n; i++) {
            float va = swap ? sc : velta_readf(vec, i);
            float vb = swap ? velta_readf(vec, i) : sc;
            if (op == ADD)
                velta_writef(y, i, va + vb);
            else if (op == MUL)
                velta_writef(y, i, va * vb);
            else
                ((uint8_t *)y->data)[i] = (uint8_t)(va <= vb);
        }
        return NULL;
    }

    size_t sa[8], sb[8];
    compute_bcast_strides(a, y, sa);
    compute_bcast_strides(b, y, sb);

    size_t rank = y->rank;
    size_t inner = y->dim[rank - 1];
    size_t isa = sa[rank - 1], isb = sb[rank - 1];
    size_t dim_split = rank - 1;
    while (dim_split > 0) {
        size_t prev = dim_split - 1;
        size_t expected_a = isa ? isa * inner : 0;
        size_t expected_b = isb ? isb * inner : 0;
        if (sa[prev] == expected_a && sb[prev] == expected_b) {
            inner *= y->dim[prev];
            dim_split = prev;
        } else {
            break;
        }
    }
    size_t outer = n / inner;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if (threads > 1 && n >= 65536)
#endif
    for (size_t row = 0; row < outer; row++) {
        size_t rem = row, la = 0, lb = 0;
        for (size_t j = dim_split; j--;) {
            size_t idx = rem % y->dim[j];
            rem /= y->dim[j];
            la += idx * sa[j];
            lb += idx * sb[j];
        }
        size_t out_base = row * inner;
        if (isa == 1 && isb == 0) {
            float sc = velta_readf(b, lb);
            __m256 vsc = _mm256_set1_ps(sc);
            size_t i = 0;
            for (; i + 8 <= inner; i += 8) {
                __m256 va = x86_load8(a, la + i);
                if (op == ADD)
                    x86_store8(y, out_base + i, _mm256_add_ps(va, vsc));
                else if (op == MUL)
                    x86_store8(y, out_base + i, _mm256_mul_ps(va, vsc));
                else {
                    int m = _mm256_movemask_ps(_mm256_cmp_ps(va, vsc, _CMP_LE_OQ));
                    for (int t = 0; t < 8; t++)
                        ((uint8_t *)y->data)[out_base + i + t] = (uint8_t)((m >> t) & 1);
                }
            }
            for (; i < inner; i++) {
                float va = velta_readf(a, la + i);
                if (op == ADD)
                    velta_writef(y, out_base + i, va + sc);
                else if (op == MUL)
                    velta_writef(y, out_base + i, va * sc);
                else
                    ((uint8_t *)y->data)[out_base + i] = (uint8_t)(va <= sc);
            }
        } else if (isa == 0 && isb == 1) {
            float sc = velta_readf(a, la);
            __m256 vsc = _mm256_set1_ps(sc);
            size_t i = 0;
            for (; i + 8 <= inner; i += 8) {
                __m256 vb = x86_load8(b, lb + i);
                if (op == ADD)
                    x86_store8(y, out_base + i, _mm256_add_ps(vsc, vb));
                else if (op == MUL)
                    x86_store8(y, out_base + i, _mm256_mul_ps(vsc, vb));
                else {
                    int m = _mm256_movemask_ps(_mm256_cmp_ps(vsc, vb, _CMP_LE_OQ));
                    for (int t = 0; t < 8; t++)
                        ((uint8_t *)y->data)[out_base + i + t] = (uint8_t)((m >> t) & 1);
                }
            }
            for (; i < inner; i++) {
                float vb = velta_readf(b, lb + i);
                if (op == ADD)
                    velta_writef(y, out_base + i, sc + vb);
                else if (op == MUL)
                    velta_writef(y, out_base + i, sc * vb);
                else
                    ((uint8_t *)y->data)[out_base + i] = (uint8_t)(sc <= vb);
            }
        } else if (isa == 1 && isb == 1) {
            size_t i = 0;
            for (; i + 8 <= inner; i += 8) {
                __m256 va = x86_load8(a, la + i), vb = x86_load8(b, lb + i);
                if (op == ADD)
                    x86_store8(y, out_base + i, _mm256_add_ps(va, vb));
                else if (op == MUL)
                    x86_store8(y, out_base + i, _mm256_mul_ps(va, vb));
                else {
                    int m = _mm256_movemask_ps(_mm256_cmp_ps(va, vb, _CMP_LE_OQ));
                    for (int t = 0; t < 8; t++)
                        ((uint8_t *)y->data)[out_base + i + t] = (uint8_t)((m >> t) & 1);
                }
            }
            for (; i < inner; i++) {
                float va = velta_readf(a, la + i), vb = velta_readf(b, lb + i);
                if (op == ADD)
                    velta_writef(y, out_base + i, va + vb);
                else if (op == MUL)
                    velta_writef(y, out_base + i, va * vb);
                else
                    ((uint8_t *)y->data)[out_base + i] = (uint8_t)(va <= vb);
            }
        } else {
            for (size_t i = 0; i < inner; i++) {
                float va = velta_readf(a, la + i * isa);
                float vb = velta_readf(b, lb + i * isb);
                if (op == ADD)
                    velta_writef(y, out_base + i, va + vb);
                else if (op == MUL)
                    velta_writef(y, out_base + i, va * vb);
                else
                    ((uint8_t *)y->data)[out_base + i] = (uint8_t)(va <= vb);
            }
        }
    }
    return NULL;
}

// ---------------------------------------------------------------------------
// PERMUTE & GATHER (Exact AVX2)
// ---------------------------------------------------------------------------

static const char *x86_exact_permute(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0];
    tensor *y = c->out;
    if (!y->count) return NULL;

    size_t strides[8];
    for (size_t j = 0; j < y->rank; j++) strides[j] = velta_inner_stride(x, s->axes[j]);

    size_t block = 1, split = y->rank;
    while (split > 0 && strides[split - 1] == block) {
        block *= y->dim[split - 1];
        split--;
    }
    size_t outer = y->count / block;
    size_t w = width(y->type);

    if (x->type != RETURN && split >= 2) {
        size_t non1 = 0, ax0 = 0, ax1 = 0;
        for (size_t j = 0; j < split; j++) {
            if (y->dim[j] > 1) {
                if (non1 == 0)
                    ax0 = j;
                else if (non1 == 1)
                    ax1 = j;
                non1++;
            }
        }
        if (non1 == 2) {
            size_t D0 = y->dim[ax0], D1 = y->dim[ax1];
            size_t S0 = strides[ax0] * w, S1 = strides[ax1] * w, bbytes = block * w;
            const uint8_t *src = (const uint8_t *)x->data;
            uint8_t *dst = (uint8_t *)y->data;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(c->threads) if (c->threads > 1 && y->count >= 65536)
#endif
            for (size_t i0 = 0; i0 < D0; i0++) {
                uint8_t *drow = dst + i0 * D1 * bbytes;
                const uint8_t *sbase = src + i0 * S0;
                for (size_t i1 = 0; i1 < D1; i1++)
                    memcpy(drow + i1 * bbytes, sbase + i1 * S1, bbytes);
            }
            return NULL;
        }
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(c->threads) if (c->threads > 1 && y->count >= 65536)
#endif
    for (size_t i = 0; i < outer; i++) {
        size_t idx = 0, r = i;
        for (size_t j = split; j--;) {
            idx += (r % y->dim[j]) * strides[j];
            r /= y->dim[j];
        }
        if (x->type == RETURN) {
            const float *src = (const float *)x->data + idx;
            uint16_t *dst = (uint16_t *)y->data + i * block;
            size_t k = 0;
            for (; k + 8 <= block; k += 8)
                _mm_storeu_si128((__m128i *)(dst + k), x86_encode_avx2(_mm256_loadu_ps(src + k)));
            for (; k < block; k++) dst[k] = velta_encode(src[k]);
        } else {
            memcpy((uint8_t *)y->data + i * block * w, (const uint8_t *)x->data + idx * w,
                   block * w);
        }
    }
    return NULL;
}

static const char *x86_exact_gather(const kernel_call *c) {
    const tensor *x = c->in[0], *ids = c->in[1];
    const int32_t *index = (const int32_t *)ids->data;
    tensor *y = c->out;
    size_t limit = x->dim[c->s->axis];
    for (size_t i = 0; i < ids->count; i++)
        if (index[i] < 0 || (size_t)index[i] >= limit) return "index out of bounds";
    size_t n = x->dim[1];
    size_t w = width(y->type);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(c->threads) if (c->threads > 1 && ids->count * n >= 65536)
#endif
    for (size_t i = 0; i < ids->count; i++) {
        size_t row = (size_t)index[i];
        if (x->type == Q8) {
            const int8_t *src = (const int8_t *)x->data + row * n;
            float sc = x->scale[row];
            __m256 vsc = _mm256_set1_ps(sc);
            size_t j = 0;
            for (; j + 8 <= n; j += 8) {
                __m256 v = _mm256_cvtepi32_ps(
                    _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(src + j))));
                x86_store8(y, i * n + j, _mm256_mul_ps(v, vsc));
            }
            for (; j < n; j++) velta_writef(y, i * n + j, (float)src[j] * sc);
        } else {
            memcpy((uint8_t *)y->data + i * n * w, (const uint8_t *)x->data + row * n * w, n * w);
        }
    }
    return NULL;
}
