#include "kernels.h"
#include "pool.h"
#include <float.h>
#include <math.h>
#include <stdatomic.h>
#include <string.h>

_Static_assert(FLT_EVAL_METHOD == 0 && sizeof(float) == 4 && FLT_MANT_DIG == 24 &&
                   DBL_MANT_DIG == 53,
               "Velta requires IEEE binary32 and binary64");

typedef struct {
    const void *src;
    uint16_t *dst;
} encode_job;

static void encode_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const encode_job *j = (const encode_job *)arg;
    const uint8_t *in = (const uint8_t *)j->src;
    for (size_t i = start; i < end; i++) {
        float x;
        memcpy(&x, in + 4 * i, 4);
        j->dst[i] = velta_encode(x);
    }
}

static void encode_array(size_t n, const void *src, uint16_t *dst, int threads) {
    encode_job j = {src, dst};
    velta_parallel_for(n >= 262144 ? threads : 1, n, encode_work, &j);
}

typedef struct {
    const void *src;
    uint8_t *out;
    bool bf16;
} decode_job;

static void decode_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const decode_job *j = (const decode_job *)arg;
    if (j->bf16) {
        const uint16_t *src = (const uint16_t *)j->src;
        for (size_t i = start; i < end; i++) {
            uint32_t u = (uint32_t)src[i] << 16;
            if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
            memcpy(j->out + 4 * i, &u, 4);
        }
    } else {
        const float *src = (const float *)j->src;
        for (size_t i = start; i < end; i++) {
            uint32_t u;
            memcpy(&u, src + i, 4);
            if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
            memcpy(j->out + 4 * i, &u, 4);
        }
    }
}

static void decode_result(const tensor *t, void *dst, int threads) {
    if (t->type != RETURN && t->type != BF16) {
        memcpy(dst, t->data, t->count * width(t->type));
        return;
    }
    size_t n = t->count;
    decode_job j = {t->data, (uint8_t *)dst, t->type == BF16};
    velta_parallel_for(n >= 262144 ? threads : 1, n, decode_work, &j);
}

static uint16_t entry(operation op, uint16_t b) {
    double x = velta_decode(b), y;
    if (isnan(x)) return 0x7fc0;
    if (op == RELU || op == RELU6) return x < 0 ? 0 : op == RELU6 && x > 6 ? 0x40c0 : b;
    if (op == TANH)
        y = tanh(x);
    else if (op == ATTENTION)
        y = exp(x);
    else {
        if (b == 0xff80) return 0x8000;
        if (op == GELU)
            y = x * 0.5 * erfc(-x / sqrt(2.0));
        else if (op == MISH)
            y = x * tanh(log1p(exp(x)));
        else {
            double t =
                op == SILU ? x : 2 * sqrt(2 / 3.141592653589793) * (x + 0.044715 * x * x * x);
            y = x / (1 + exp(-t));
        }
    }
    // Round the double directly against adjacent BF16 midpoints. For tiny
    // odd inputs x/2 is a tie and the omitted quadratic term is positive.
    // Mish starts at 0.6x, which never ties.
    unsigned lo = 0, hi = 0x7f80;
    while (lo < hi) {
        unsigned m = (lo + hi) / 2;
        double next = m == 0x7f7f ? 0x1p128 : velta_decode(m + 1);
        if (fabs(y) > (velta_decode(m) + next) * 0.5)
            lo = m + 1;
        else
            hi = m;
    }
    if (op != TANH && op != MISH && op != ATTENTION && b < 256 && (b & 1)) lo++;
    return lo | (signbit(y) ? 0x8000 : 0);
}

const uint16_t *velta_bf16_lut(operation op) {
    enum { UNARY = GELU_TANH - RELU + 1 };
    static uint16_t tables[UNARY + 1][65536];
    static atomic_int state[UNARY + 1];
    if (!velta_op_has_bf16_lut(op)) return NULL;
    unsigned k = op == ATTENTION ? UNARY : op - RELU;
    if (atomic_load(&state[k]) != 2) {
        int expected = 0;
        if (atomic_compare_exchange_strong(&state[k], &expected, 1)) {
            for (unsigned i = 0; i < 65536; i++) tables[k][i] = entry(op, i);
            atomic_store(&state[k], 2);
        } else
            while (atomic_load(&state[k]) != 2) {
            }
    }
    return tables[k];
}

static float unary(operation op, float x) {
    switch (op) {
    case RELU:
        return x < 0 ? 0 : x;
    case RELU6:
        return x < 0 ? 0 : x > 6 ? 6 : x;
    case SILU:
        return x / (1 + expf(-x));
    case MISH:
        return x * tanhf(x > 20 ? x : log1pf(expf(x)));
    case TANH:
        return tanhf(x);
    case GELU:
        return x * (0.5f + 0.5f * (float)erf(x / sqrtf(2)));
    case GELU_TANH: {
        float z = x < -8 ? -8 : x > 8 ? 8 : x;
        return x * (0.5f + 0.5f * tanhf(0.7978845608f * z * (1 + 0.044715f * z * z)));
    }
    default:
        return -x;
    }
}

static void lut_elemwise_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const tensor *x = c->in[0];
    uint16_t *y = (uint16_t *)c->out->data;
    const uint16_t *table = c->table;
    for (size_t i = start; i < end; i++) y[i] = table[velta_bits(x, i)];
}

static const char *elemwise(const kernel_call *c) {
    const tensor *x = c->in[0];
    tensor *y = c->out;
    operation op = c->s->op;
    size_t work = y->count;
    if (c->table) {
        velta_parallel_for(work >= 131072 ? c->threads : 1, work, lut_elemwise_work, (void *)c);
    } else if (c->s->n == 1) {
        for (size_t i = 0; i < work; i++) velta_writef(y, i, unary(op, velta_readf(x, i)));
    } else {
        const tensor *b = c->in[1];
        for (size_t i = 0; i < work; i++) {
            size_t l = velta_broadcast_index(x, y, i), r = velta_broadcast_index(b, y, i);
            if (op == LE) {
                bool v = x->type == I32    ? ((int32_t *)x->data)[l] <= ((int32_t *)b->data)[r]
                         : x->type == BOOL ? !!((uint8_t *)x->data)[l] <= !!((uint8_t *)b->data)[r]
                                           : velta_readf(x, l) <= velta_readf(b, r);
                ((uint8_t *)y->data)[i] = v;
            } else {
                float a = velta_readf(x, l), d = velta_readf(b, r);
                velta_writef(y, i, op == ADD ? a + d : a * d);
            }
        }
    }
    return NULL;
}

static inline float weight(const tensor *w, size_t i) {
    return w->type == Q8 ? ((const int8_t *)w->data)[i] : ((const float *)w->data)[i];
}

static inline float affine(const step *s, float sum, size_t j) {
    if (s->weight.scale) sum *= s->weight.scale[j];
    if (s->bias.data) sum += ((const float *)s->bias.data)[j];
    return sum;
}

// Decode one group at a time and reuse it across rows. Independent columns
// let a C compiler vectorize without reordering either sum.
static void linear_q4_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const tensor *x = c->in[0], *w = &c->s->weight;
    size_t n = w->dim[0], k = w->dim[1], m = c->out->count / n;
    enum { ROWS = 64, COLS = 16 };
    for (size_t jb = start; jb < end; jb++) {
        size_t j = jb * COLS;
        size_t cols = n - j < COLS ? n - j : COLS;
        for (size_t i = 0; i < m; i += ROWS) {
            size_t rows = m - i < ROWS ? m - i : ROWS;
            float total[ROWS][COLS] = {0};
            for (size_t g = 0; g < q4_groups(k); g++) {
                size_t gstart = g * Q4_GROUP;
                size_t len = k - gstart < Q4_GROUP ? k - gstart : Q4_GROUP;
                float q[Q4_GROUP][COLS] = {0}, scale[COLS] = {0};
                for (size_t d = 0; d < cols; d++) {
                    size_t offset = (j + d) * q4_stride(k) + gstart / 2;
                    scale[d] = velta_decode(w->q4_scale[(j + d) * q4_groups(k) + g]);
                    for (size_t t = 0; t < len; t++) {
                        int byte = ((const uint8_t *)w->data)[offset + t / 2];
                        int bits = t % 2 ? byte >> 4 : byte & 15;
                        q[t][d] = (bits ^ 8) - 8;
                    }
                }
                for (size_t r = 0; r < rows; r++) {
                    float partial[COLS] = {0};
                    for (size_t t = 0; t < len; t++) {
                        float a = velta_readf(x, (i + r) * k + gstart + t);
                        for (size_t d = 0; d < COLS; d++) partial[d] += a * q[t][d];
                    }
                    for (size_t d = 0; d < cols; d++) total[r][d] += partial[d] * scale[d];
                }
            }
            for (size_t r = 0; r < rows; r++)
                for (size_t d = 0; d < cols; d++)
                    velta_writef(c->out, (i + r) * n + j + d, affine(c->s, total[r][d], j + d));
        }
    }
}

static const char *linear_q4(const kernel_call *c) {
    const tensor *w = &c->s->weight;
    size_t n = w->dim[0], k = w->dim[1], work = c->out->count * k;
    if (!c->out->count) return NULL;
    size_t blocks = (n + 15) / 16;
    velta_parallel_for(work >= 131072 ? c->threads : 1, blocks, linear_q4_work, (void *)c);
    return NULL;
}

static void linear_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const tensor *x = c->in[0], *w = &c->s->weight;
    size_t n = w->dim[0], k = w->dim[1];
    for (size_t i = start; i < end; i++) {
        size_t row = (i / n) * k, col = (i % n) * k;
        float sum = 0;
        for (size_t t = 0; t < k; t++) sum += velta_readf(x, row + t) * weight(w, col + t);
        velta_writef(c->out, i, affine(c->s, sum, i % n));
    }
}

static const char *linear(const kernel_call *c) {
    if (c->s->weight.type == Q4) return linear_q4(c);
    size_t k = c->s->weight.dim[1], work = c->out->count * k;
    velta_parallel_for(work >= 131072 ? c->threads : 1, c->out->count, linear_work, (void *)c);
    return NULL;
}

static void windows_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const step *s = c->s;
    const tensor *x = c->in[0], *w = &s->weight;
    tensor *y = c->out;
    size_t h = x->dim[2], b = x->dim[3], oh = y->dim[2], ow = y->dim[3];
    size_t kh = s->kernel[0], kw = s->kernel[1];
    bool pool = s->op == POOL;
    size_t channels = pool ? 1 : w->dim[1];
    for (size_t i = start; i < end; i++) {
        size_t oc = i / (oh * ow), ic = pool ? oc : oc / (y->dim[1] / s->groups) * channels;
        size_t top = i / ow % oh * s->stride[0] - s->padding[0],
               left = i % ow * s->stride[1] - s->padding[2];
        size_t wi = oc * channels * kh * kw;
        float sum = pool ? -INFINITY : 0;
        for (size_t j = 0; j < channels; j++)
            for (size_t r = 0; r < kh; r++)
                for (size_t q = 0; q < kw; q++, wi++) {
                    size_t row = top + r, col = left + q;
                    bool valid = row < h && col < b;
                    float v = valid ? velta_readf(x, ((ic + j) * h + row) * b + col) : 0;
                    if (pool) {
                        if (valid && (v > sum || isnan(v))) sum = v;
                    } else
                        sum += v * weight(w, wi);
                }
        velta_writef(y, i, pool ? sum : affine(s, sum, oc));
    }
}

static const char *windows(const kernel_call *c) {
    const step *s = c->s;
    bool pool = s->op == POOL;
    size_t channels = pool ? 1 : s->weight.dim[1];
    size_t work = c->out->count * channels * s->kernel[0] * s->kernel[1];
    velta_parallel_for(work >= 131072 ? c->threads : 1, c->out->count, windows_work, (void *)c);
    return NULL;
}

static void reduce_work(size_t start, size_t end, int tid, void *arg) {
    (void)tid;
    const kernel_call *c = (const kernel_call *)arg;
    const tensor *x = c->in[0];
    const step *s = c->s;
    bool avg = s->op == GLOBAL_AVG, layer = s->op == LAYERNORM;
    size_t n = avg ? x->dim[2] * x->dim[3] : x->dim[x->rank - 1];
    for (size_t row = start; row < end; row++) {
        size_t rstart = row * n;
        float mean = 0;
        if (avg || layer) {
            for (size_t i = 0; i < n; i++) mean += velta_readf(x, rstart + i);
            mean /= (float)n;
        }
        if (avg) {
            velta_writef(c->out, row, mean);
            continue;
        }
        float sum = 0;
        for (size_t i = 0; i < n; i++) {
            float v = velta_readf(x, rstart + i);
            if (layer) v -= mean;
            sum += v * v;
        }
        float rms = sqrtf(sum / (float)n + s->eps), inv = 1 / rms;
        for (size_t i = 0; i < n; i++) {
            float v = velta_readf(x, rstart + i);
            if (layer) v -= mean;
            v = layer && x->type == F32 ? v / rms : v * inv;
            if (s->weight.data) v *= ((const float *)s->weight.data)[i];
            velta_writef(c->out, rstart + i, affine(s, v, i));
        }
    }
}

static const char *reduce(const kernel_call *c) {
    const tensor *x = c->in[0];
    bool avg = c->s->op == GLOBAL_AVG;
    size_t n = avg ? x->dim[2] * x->dim[3] : x->dim[x->rank - 1], work = x->count;
    velta_parallel_for(work >= 131072 ? c->threads : 1, work / n, reduce_work, (void *)c);
    return NULL;
}

typedef struct {
    const kernel_call *c;
    tensor scores;
} attn_job;

static void attention_work(size_t start, size_t end, int tid, void *arg) {
    const attn_job *job = (const attn_job *)arg;
    const kernel_call *c = job->c;
    const step *s = c->s;
    const tensor *q = c->in[0], *k = c->in[1], *v = c->in[2];
    size_t t = q->dim[2], d = q->dim[3], n = k->dim[2], dv = v->dim[3];
    float *a = (float *)c->scratch + (size_t)tid * n;
    for (size_t row = start; row < end; row++) {
        size_t kv = row / t / s->groups * n;
        float peak = -INFINITY;
        for (size_t j = 0; j < n; j++) {
            float dot = 0;
            for (size_t i = 0; i < d; i++)
                dot += velta_readf(q, row * d + i) * velta_readf(k, (kv + j) * d + i);
            float z = dot * s->scale;
            if ((s->causal && j > row % t) ||
                (s->n == 4 &&
                 !((uint8_t *)c->in[3]
                       ->data)[velta_broadcast_index(c->in[3], &job->scores, row * n + j)]))
                z += -INFINITY;
            a[j] = z;
            if (z > peak || isnan(z)) peak = z;
        }
        if (peak == -INFINITY && c->table) {
            for (size_t i = 0; i < dv; i++) velta_writef(c->out, row * dv + i, 0);
            continue;
        }
        float sum = 0;
        for (size_t j = 0; j < n; j++) {
            float z = a[j] - peak;
            a[j] = c->table ? velta_decode(c->table[velta_encode(z)]) : expf(z);
            sum += a[j];
        }
        float inv = 1 / sum;
        if (!c->table)
            for (size_t j = 0; j < n; j++) a[j] = peak == -INFINITY ? 0 : a[j] / sum;
        for (size_t i = 0; i < dv; i++) {
            float dot = 0;
            for (size_t j = 0; j < n; j++) dot += a[j] * velta_readf(v, (kv + j) * dv + i);
            velta_writef(c->out, row * dv + i, c->table ? dot * inv : dot);
        }
    }
}

static const char *attention(const kernel_call *c) {
    const tensor *q = c->in[0], *k = c->in[1], *v = c->in[2];
    size_t t = q->dim[2], d = q->dim[3], n = k->dim[2], dv = v->dim[3];
    attn_job job = {.c = c, .scores = *q};
    job.scores.dim[3] = n;
    job.scores.count = q->dim[1] * t * n;
    size_t work = job.scores.count * (d + dv);
    velta_parallel_for(work >= 131072 ? c->threads : 1, q->dim[1] * t, attention_work, &job);
    return NULL;
}

static void copy(tensor *y, size_t dst, const tensor *x, size_t src, size_t n) {
    size_t w = width(y->type);
    if (x->type == RETURN) {
        for (size_t j = 0; j < n; j++) ((uint16_t *)y->data)[dst + j] = velta_bits(x, src + j);
    } else if (n)
        memcpy((uint8_t *)y->data + dst * w, (const uint8_t *)x->data + src * w, n * w);
}

static const char *movement(const kernel_call *c) {
    const step *s = c->s;
    const tensor *x = c->in[0];
    tensor *y = c->out;
    if (!y->count) return NULL;
    if (s->op == RESHAPE)
        copy(y, 0, x, 0, x->count);
    else if (s->op == PERMUTE) {
        size_t strides[8];
        for (size_t j = 0; j < y->rank; j++) strides[j] = velta_inner_stride(x, s->axes[j]);
        for (size_t i = 0; i < y->count; i++) {
            size_t idx = 0, r = i;
            for (size_t j = y->rank; j--;) {
                idx += r % y->dim[j] * strides[j];
                r /= y->dim[j];
            }
            copy(y, i, x, idx, 1);
        }
    } else if (s->op == SLICE) {
        size_t n = velta_inner_stride(x, s->axis),
               len = n * (x->rank == y->rank ? y->dim[s->axis] : 1);
        for (size_t i = 0; i < y->count / len; i++)
            copy(y, i * len, x, (i * x->dim[s->axis] + s->start) * n, len);
    } else {
        size_t n = velta_inner_stride(y, s->axis), pos = 0;
        while (pos < y->count)
            for (size_t j = 0; j < s->n; j++) {
                const tensor *a = c->in[j];
                size_t len = n * a->dim[s->axis];
                copy(y, pos, a, pos / (n * y->dim[s->axis]) * len, len);
                pos += len;
            }
    }
    return NULL;
}

static const char *indexed(const kernel_call *c) {
    const tensor *x = c->in[0], *ids = c->in[1];
    const int32_t *index = ids->data;
    tensor *y = c->out;
    size_t axis = c->s->axis, limit = x->dim[axis];
    for (size_t i = 0; i < ids->count; i++)
        if (index[i] < 0 || (size_t)index[i] >= limit) return "index out of bounds";
    if (c->s->op == GATHER) {
        size_t n = x->dim[1];
        for (size_t i = 0; i < ids->count; i++) {
            size_t row = index[i];
            if (x->type == Q8)
                for (size_t j = 0; j < n; j++)
                    velta_writef(y, i * n + j, weight(x, row * n + j) * x->scale[row]);
            else
                copy(y, i * n, x, row * n, n);
        }
        return NULL;
    }
    uint8_t *seen = c->scratch;
    memset(seen, 0, limit);
    for (size_t i = 0; i < ids->count; i++) {
        if (seen[index[i]]) return "duplicate update indices";
        seen[index[i]] = 1;
    }
    if (x->data != y->data) copy(y, 0, x, 0, x->count);
    tensor src = *c->in[2];
    if (!src.count) return NULL;
    if (y->data == src.data) {
        memcpy(c->scratch, src.data, src.count * width(src.type));
        src.data = c->scratch;
    }
    size_t n = velta_inner_stride(y, axis);
    for (size_t row = 0; row < y->count / (limit * n); row++)
        for (size_t j = 0; j < ids->count; j++)
            copy(y, (row * limit + index[j]) * n, &src, (row * ids->count + j) * n, n);
    return NULL;
}

const velta_kernels velta_reference = {
    .encode = encode_array,
    .decode = decode_result,
    .lut = velta_bf16_lut,
    .run = {[RESHAPE] = movement,   [SLICE] = movement, [PERMUTE] = movement,
            [CONCAT] = movement,    [GATHER] = indexed, [UPDATE] = indexed,
            [LE] = elemwise,        [ADD] = elemwise,   [MUL] = elemwise,
            [NEG] = elemwise,       [RELU] = elemwise,  [RELU6] = elemwise,
            [SILU] = elemwise,      [MISH] = elemwise,  [TANH] = elemwise,  [GELU] = elemwise,
            [GELU_TANH] = elemwise, [LINEAR] = linear,  [CONV] = windows,
            [DEPTHWISE] = windows,  [POOL] = windows,   [GLOBAL_AVG] = reduce,
            [LAYERNORM] = reduce,   [RMSNORM] = reduce, [ATTENTION] = attention}};
