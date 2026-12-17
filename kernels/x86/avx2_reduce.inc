// AVX2 LAYERNORM, RMSNORM, GLOBAL_AVG, and fast transcendentals (included by exact_avx2.c).

#ifdef VELTA_X86_FAST
static inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 lo_lim = _mm256_set1_ps(-87.33654475f);
    const __m256 hi_lim = _mm256_set1_ps(88.72283936f);
    __m256 xc = _mm256_max_ps(_mm256_min_ps(x, hi_lim), lo_lim);

    const __m256 log2e = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);

    __m256 k =
        _mm256_round_ps(_mm256_mul_ps(xc, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r = _mm256_fnmadd_ps(k, ln2_hi, xc);
    r = _mm256_fnmadd_ps(k, ln2_lo, r);

    __m256 p = _mm256_set1_ps(1.0f / 120.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    __m256i ki = _mm256_cvtps_epi32(k);
    __m256 pow2k =
        _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ki, _mm256_set1_epi32(127)), 23));
    __m256 res = _mm256_mul_ps(p, pow2k);

    __m256 under = _mm256_cmp_ps(x, lo_lim, _CMP_LE_OQ);
    __m256 over = _mm256_cmp_ps(x, hi_lim, _CMP_GE_OQ);
    __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
    res = _mm256_blendv_ps(res, _mm256_setzero_ps(), under);
    res = _mm256_blendv_ps(res, _mm256_set1_ps(INFINITY), over);
    res = _mm256_blendv_ps(res, x, is_nan);
    return res;
}

static inline __m256 fast_tanh_avx2(__m256 x) {
    __m256 sign_mask = _mm256_set1_ps(-0.0f);
    __m256 sign = _mm256_and_ps(x, sign_mask);
    __m256 ax = _mm256_andnot_ps(sign_mask, x);

    // For |x| < 1.0: Pade [7/6] (exact to < 1e-9, preserves -0.0)
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 num = _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_add_ps(x2, _mm256_set1_ps(378.0f)), x2,
                                                 _mm256_set1_ps(17325.0f)),
                                 x2, _mm256_set1_ps(135135.0f));
    __m256 den = _mm256_fmadd_ps(
        _mm256_fmadd_ps(_mm256_fmadd_ps(_mm256_set1_ps(28.0f), x2, _mm256_set1_ps(3150.0f)), x2,
                        _mm256_set1_ps(62370.0f)),
        x2, _mm256_set1_ps(135135.0f));
    __m256 pade = _mm256_div_ps(_mm256_mul_ps(x, num), den);

    // For 1.0 <= |x| < 9.0: sign(x) * (1 - 2 / (exp(2|x|) + 1))
    __m256 e2 = fast_exp_avx2(_mm256_add_ps(ax, ax));
    __m256 big = _mm256_sub_ps(
        _mm256_set1_ps(1.0f),
        _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e2, _mm256_set1_ps(1.0f))));
    big = _mm256_or_ps(big, sign);

    __m256 sat = _mm256_or_ps(_mm256_set1_ps(1.0f), sign);
    __m256 lt1 = _mm256_cmp_ps(ax, _mm256_set1_ps(1.0f), _CMP_LT_OQ);
    __m256 ge9 = _mm256_cmp_ps(ax, _mm256_set1_ps(9.0f), _CMP_GE_OQ);
    __m256 is_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);

    __m256 res = _mm256_blendv_ps(big, pade, lt1);
    res = _mm256_blendv_ps(res, sat, ge9);
    res = _mm256_blendv_ps(res, x, is_nan);
    return res;
}
#endif

// ---------------------------------------------------------------------------
// REDUCE: LAYERNORM, RMSNORM, GLOBAL_AVG
// ---------------------------------------------------------------------------

typedef struct {
    const kernel_call *c;
    const tensor *x;
    tensor *y;
    const float *w;
    const float *b;
    size_t n;
    size_t rows;
    float eps;
    bool avg;
    bool layer;
    atomic_int oom;
} x86_reduce_job;

#ifdef VELTA_X86_FAST
static void x86_reduce_fast_work(size_t start, size_t end, int tid, void *arg) {
    x86_reduce_job *j = (x86_reduce_job *)arg;
    const kernel_call *c = j->c;
    const tensor *x = j->x;
    tensor *y = j->y;
    const float *w = j->w;
    const float *b = j->b;
    size_t n = j->n;
    float eps = j->eps;
    bool avg = j->avg;
    bool layer = j->layer;

    for (size_t row = start; row < end; row++) {
        size_t base = row * n;
        _Alignas(32) float buf_s[4096];
        float *buf = buf_s;
        if (n > 4096) {
            buf = x86_worker_buffer(c, tid, 0, n, sizeof(float), &j->oom);
            if (!buf) continue;
        }
        x86_decode_slice(x, base, buf, n);

        float mean = 0.0f;
        if (avg || layer) {
            __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps();
            __m256 s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
            size_t i = 0;
            for (; i + 32 <= n; i += 32) {
                s0 = _mm256_add_ps(s0, _mm256_loadu_ps(buf + i));
                s1 = _mm256_add_ps(s1, _mm256_loadu_ps(buf + i + 8));
                s2 = _mm256_add_ps(s2, _mm256_loadu_ps(buf + i + 16));
                s3 = _mm256_add_ps(s3, _mm256_loadu_ps(buf + i + 24));
            }
            s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
            for (; i + 8 <= n; i += 8) s0 = _mm256_add_ps(s0, _mm256_loadu_ps(buf + i));
            float sum = hsum256_ps(s0);
            for (; i < n; i++) sum += buf[i];
            mean = sum / (float)n;
            if (avg) {
                velta_writef(y, row, mean);
                continue;
            }
        }

        __m256 vm = _mm256_set1_ps(mean);
        __m256 q0 = _mm256_setzero_ps(), q1 = _mm256_setzero_ps();
        __m256 q2 = _mm256_setzero_ps(), q3 = _mm256_setzero_ps();
        size_t i = 0;
        if (layer) {
            for (; i + 32 <= n; i += 32) {
                __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(buf + i), vm);
                __m256 v1 = _mm256_sub_ps(_mm256_loadu_ps(buf + i + 8), vm);
                __m256 v2 = _mm256_sub_ps(_mm256_loadu_ps(buf + i + 16), vm);
                __m256 v3 = _mm256_sub_ps(_mm256_loadu_ps(buf + i + 24), vm);
                q0 = _mm256_fmadd_ps(v0, v0, q0);
                q1 = _mm256_fmadd_ps(v1, v1, q1);
                q2 = _mm256_fmadd_ps(v2, v2, q2);
                q3 = _mm256_fmadd_ps(v3, v3, q3);
            }
            q0 = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
            for (; i + 8 <= n; i += 8) {
                __m256 v0 = _mm256_sub_ps(_mm256_loadu_ps(buf + i), vm);
                q0 = _mm256_fmadd_ps(v0, v0, q0);
            }
        } else {
            for (; i + 32 <= n; i += 32) {
                __m256 v0 = _mm256_loadu_ps(buf + i);
                __m256 v1 = _mm256_loadu_ps(buf + i + 8);
                __m256 v2 = _mm256_loadu_ps(buf + i + 16);
                __m256 v3 = _mm256_loadu_ps(buf + i + 24);
                q0 = _mm256_fmadd_ps(v0, v0, q0);
                q1 = _mm256_fmadd_ps(v1, v1, q1);
                q2 = _mm256_fmadd_ps(v2, v2, q2);
                q3 = _mm256_fmadd_ps(v3, v3, q3);
            }
            q0 = _mm256_add_ps(_mm256_add_ps(q0, q1), _mm256_add_ps(q2, q3));
            for (; i + 8 <= n; i += 8) {
                __m256 v0 = _mm256_loadu_ps(buf + i);
                q0 = _mm256_fmadd_ps(v0, v0, q0);
            }
        }
        float sum = hsum256_ps(q0);
        for (; i < n; i++) {
            float v = layer ? buf[i] - mean : buf[i];
            sum += v * v;
        }

        float inv = 1.0f / sqrtf(sum / (float)n + eps);
        __m256 vinv = _mm256_set1_ps(inv);
        i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 v = _mm256_loadu_ps(buf + i);
            if (layer) v = _mm256_sub_ps(v, vm);
            v = _mm256_mul_ps(v, vinv);
            __m256 z = _mm256_setzero_ps();
            __m256 vw = w ? _mm256_loadu_ps(w + i) : z;
            __m256 vb = b ? _mm256_loadu_ps(b + i) : z;
            x86_store8(y, base + i, x86_apply_scale_bias(v, vw, vb, w != NULL, b != NULL));
        }
        for (; i < n; i++) {
            float v = layer ? (buf[i] - mean) * inv : buf[i] * inv;
            if (w) v *= w[i];
            if (b) v += b[i];
            velta_writef(y, base + i, v);
        }
    }
}
#else
static void x86_reduce_exact_work(size_t start, size_t end, int tid, void *arg) {
    x86_reduce_job *j = (x86_reduce_job *)arg;
    const kernel_call *c = j->c;
    const tensor *x = j->x;
    tensor *y = j->y;
    const float *w = j->w;
    const float *b = j->b;
    size_t n = j->n;
    size_t rows = j->rows;
    float eps = j->eps;
    bool avg = j->avg;
    bool layer = j->layer;

    for (size_t g = start; g < end; g++) {
        size_t r0 = g * 4;
        size_t nr = rows - r0 < 4 ? rows - r0 : 4;
        _Alignas(32) float buf_s[4 * 2048];
        float *buf = buf_s;
        if (n > 2048) {
            buf = x86_worker_buffer(c, tid, 0, n, nr * sizeof(float), &j->oom);
            if (!buf) continue;
        }
        for (size_t r = 0; r < nr; r++) x86_decode_slice(x, (r0 + r) * n, buf + r * n, n);

        float mean[4] = {0, 0, 0, 0};
        if (avg || layer) {
            if (nr == 4) {
                const float *p0 = buf, *p1 = buf + n, *p2 = buf + 2 * n, *p3 = buf + 3 * n;
                float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                for (size_t i = 0; i < n; i++) {
                    s0 += p0[i];
                    s1 += p1[i];
                    s2 += p2[i];
                    s3 += p3[i];
                }
                mean[0] = s0 / (float)n;
                mean[1] = s1 / (float)n;
                mean[2] = s2 / (float)n;
                mean[3] = s3 / (float)n;
            } else {
                for (size_t r = 0; r < nr; r++) {
                    const float *pr = buf + r * n;
                    float sr = 0;
                    for (size_t i = 0; i < n; i++) sr += pr[i];
                    mean[r] = sr / (float)n;
                }
            }
            if (avg) {
                for (size_t r = 0; r < nr; r++) velta_writef(y, r0 + r, mean[r]);
                continue;
            }
        }

        float sum[4] = {0, 0, 0, 0};
        if (nr == 4) {
            const float *p0 = buf, *p1 = buf + n, *p2 = buf + 2 * n, *p3 = buf + 3 * n;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            if (layer) {
                float m0 = mean[0], m1 = mean[1], m2 = mean[2], m3 = mean[3];
                for (size_t i = 0; i < n; i++) {
                    float v0 = p0[i] - m0, v1 = p1[i] - m1, v2 = p2[i] - m2, v3 = p3[i] - m3;
                    s0 += v0 * v0;
                    s1 += v1 * v1;
                    s2 += v2 * v2;
                    s3 += v3 * v3;
                }
            } else {
                for (size_t i = 0; i < n; i++) {
                    float v0 = p0[i], v1 = p1[i], v2 = p2[i], v3 = p3[i];
                    s0 += v0 * v0;
                    s1 += v1 * v1;
                    s2 += v2 * v2;
                    s3 += v3 * v3;
                }
            }
            sum[0] = s0;
            sum[1] = s1;
            sum[2] = s2;
            sum[3] = s3;
        } else {
            for (size_t r = 0; r < nr; r++) {
                const float *pr = buf + r * n;
                float sr = 0, mr = mean[r];
                for (size_t i = 0; i < n; i++) {
                    float v = layer ? pr[i] - mr : pr[i];
                    sr += v * v;
                }
                sum[r] = sr;
            }
        }

        for (size_t r = 0; r < nr; r++) {
            float rms = sqrtf(sum[r] / (float)n + eps);
            float inv = 1.0f / rms;
            float mr = mean[r];
            size_t base = (r0 + r) * n;
            const float *pr = buf + r * n;
            __m256 vm = _mm256_set1_ps(mr);
            __m256 vrms = _mm256_set1_ps(rms);
            __m256 vinv = _mm256_set1_ps(inv);
            bool f32_div = layer && x->type == F32;

            size_t i = 0;
            for (; i + 8 <= n; i += 8) {
                __m256 v = _mm256_loadu_ps(pr + i);
                if (layer) v = _mm256_sub_ps(v, vm);
                v = f32_div ? _mm256_div_ps(v, vrms) : _mm256_mul_ps(v, vinv);
                if (w) v = _mm256_mul_ps(v, _mm256_loadu_ps(w + i));
                if (b) v = _mm256_add_ps(v, _mm256_loadu_ps(b + i));
                x86_store8(y, base + i, v);
            }
            for (; i < n; i++) {
                float v = pr[i];
                if (layer) v -= mr;
                v = f32_div ? v / rms : v * inv;
                if (w) v *= w[i];
                if (b) v += b[i];
                velta_writef(y, base + i, v);
            }
        }
    }
}
#endif

static const char *x86_reduce(const kernel_call *c) {
    const tensor *x = c->in[0];
    const step *s = c->s;
    tensor *y = c->out;
    bool avg = s->op == GLOBAL_AVG, layer = s->op == LAYERNORM;
    size_t n = avg ? x->dim[2] * x->dim[3] : x->dim[x->rank - 1];
    size_t work = x->count;
    size_t rows = work / n;
    int run_threads = (c->threads > 1 && work >= 32768) ? c->threads : 1;

    x86_reduce_job job = {
        .c = c,
        .x = x,
        .y = y,
        .w = (const float *)s->weight.data,
        .b = (const float *)s->bias.data,
        .n = n,
        .rows = rows,
        .eps = s->eps,
        .avg = avg,
        .layer = layer,
    };
    atomic_init(&job.oom, 0);

#ifdef VELTA_X86_FAST
    velta_parallel_for(run_threads, rows, x86_reduce_fast_work, &job);
#else
    // Process 4 rows per outer step to hide FP32 scalar add latency in exact mode.
    size_t groups4 = (rows + 3) / 4;
    velta_parallel_for(run_threads, groups4, x86_reduce_exact_work, &job);
#endif
    return atomic_load_explicit(&job.oom, memory_order_relaxed) ? "Out of memory" : NULL;
}

#ifdef VELTA_X86_FAST
// ---------------------------------------------------------------------------
// Fast AVX2 F32 transcendentals (SILU, TANH, GELU_TANH)
// ---------------------------------------------------------------------------

typedef struct {
    const tensor *x;
    tensor *y;
    operation op;
} x86_unary_trans_job;

static void x86_fast_unary_trans_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const x86_unary_trans_job *j = (const x86_unary_trans_job *)arg;
    const tensor *x = j->x;
    tensor *y = j->y;
    operation op = j->op;

    for (size_t b = start; b < end; b++) {
        size_t i = b * 8;
        __m256 v = x86_load8(x, i);
        __m256 r;
        if (op == SILU) {
            __m256 neg_v = _mm256_xor_ps(v, _mm256_set1_ps(-0.0f));
            r = _mm256_div_ps(v, _mm256_add_ps(_mm256_set1_ps(1.0f), fast_exp_avx2(neg_v)));
        } else if (op == TANH) {
            r = fast_tanh_avx2(v);
        } else {
            __m256 z = _mm256_max_ps(_mm256_min_ps(v, _mm256_set1_ps(8.0f)), _mm256_set1_ps(-8.0f));
            __m256 z2 = _mm256_mul_ps(z, z);
            __m256 inner = _mm256_mul_ps(
                _mm256_mul_ps(_mm256_set1_ps(0.7978845608f), z),
                _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), z2, _mm256_set1_ps(1.0f)));
            __m256 th = fast_tanh_avx2(inner);
            r = _mm256_mul_ps(v, _mm256_fmadd_ps(_mm256_set1_ps(0.5f), th, _mm256_set1_ps(0.5f)));
            r = _mm256_blendv_ps(r, v, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        }
        x86_store8(y, i, r);
    }
}

static const char *x86_fast_unary_trans(const kernel_call *c) {
    const tensor *x = c->in[0];
    tensor *y = c->out;
    operation op = c->s->op;
    size_t n = y->count;
    int threads = c->threads;

    x86_unary_trans_job job = {x, y, op};
    velta_parallel_for(n >= 16384 ? threads : 1, n >> 3, x86_fast_unary_trans_work, &job);

    for (size_t i = n & ~(size_t)7; i < n; i++) {
        float v = velta_readf(x, i);
        float r;
        if (op == SILU)
            r = v / (1.0f + expf(-v));
        else if (op == TANH)
            r = tanhf(v);
        else {
            float z = v < -8.0f ? -8.0f : v > 8.0f ? 8.0f : v;
            r = v * (0.5f + 0.5f * tanhf(0.7978845608f * z * (1.0f + 0.044715f * z * z)));
        }
        velta_writef(y, i, r);
    }
    return NULL;
}
#endif
