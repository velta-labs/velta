#ifndef VELTA_KERNELS_H
#define VELTA_KERNELS_H

#include "velta.h"
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

// All tensors are contiguous in logical order. RETURN stores the fp32 result
// of a BF16 step. Kernels reading it must first round each element to BF16.
typedef enum { F32, I32, BOOL, BF16, Q8, RETURN, Q4 } storage;
typedef struct {
    storage type;
    size_t rank, dim[8], count;
    void *data;
    const float *scale; // Q8 only, per output channel or embedding row
    const uint16_t *q4_scale; // Q4 only, per output channel and group of 64
} tensor;

// Q4 is a packed weight, never a value. Its count and dimensions are logical.
enum { Q4_GROUP = 64 };
static inline size_t q4_stride(size_t k) { return (k + 1) / 2; }
static inline size_t q4_groups(size_t k) { return (k + Q4_GROUP - 1) / Q4_GROUP; }

// Byte width of an unpacked element.
static inline size_t width(storage t) { return t == BOOL || t == Q8 ? 1 : t == BF16 ? 2 : 4; }

typedef enum {
#define VELTA_OP(name, wire) name,
#include "ops.def"
#undef VELTA_OP
    OP_COUNT
} operation;

typedef struct {
    operation op;
    size_t n, *ids;
    tensor weight, bias;
    size_t kernel[2], stride[2], padding[4], groups;
    size_t axis, start, axes[8];
    float eps, scale;
    bool causal;
} step;

typedef struct {
    void *data;
    size_t cap;
} velta_buf;

// Scalar helpers shared by every CPU backend. BF16 rounds to nearest even and any
// NaN becomes the quiet NaN 0x7fc0 (arithmetic rule 2).
static inline uint16_t velta_encode(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return (uint16_t)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

static inline float velta_decode(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float x;
    memcpy(&x, &u, 4);
    return x;
}

static inline void velta_encode_bytes(const void *src, uint16_t *dst, size_t n) {
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) {
        float x;
        memcpy(&x, in + 4 * i, 4);
        uint16_t b = velta_encode(x);
        memcpy(out + 2 * i, &b, 2);
    }
}

static inline void velta_decode_bytes(const uint16_t *src, void *dst, size_t n) {
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) {
        uint16_t b;
        memcpy(&b, in + 2 * i, 2);
        uint32_t u = ((b & 0x7fffu) > 0x7f80u) ? 0x7fc00000u : ((uint32_t)b << 16);
        memcpy(out + 4 * i, &u, 4);
    }
}

static inline void velta_canonicalize_f32_bytes(const void *src, void *dst, size_t n) {
    const uint8_t *in = (const uint8_t *)src;
    uint8_t *out = (uint8_t *)dst;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, in + 4 * i, 4);
        if ((u & 0x7fffffffu) > 0x7f800000u) u = 0x7fc00000u;
        memcpy(out + 4 * i, &u, 4);
    }
}

static inline size_t velta_inner_stride(const tensor *t, size_t axis) {
    size_t n = 1;
    for (size_t i = axis + 1; i < t->rank; i++) n *= t->dim[i];
    return n;
}

static inline bool velta_conv_fits_i32(size_t in, size_t out, size_t kernel, size_t stride,
                                       size_t pad) {
    return in <= INT32_MAX && out && kernel && kernel <= INT32_MAX && stride &&
           stride <= INT32_MAX && pad <= INT32_MAX &&
           out - 1 <= (INT32_MAX - (kernel - 1)) / stride;
}

static inline bool velta_op_has_bf16_lut(operation op) {
    return op == ATTENTION || (op >= RELU && op <= GELU_TANH);
}

static inline void velta_mask_strides_4d(const tensor *mask, size_t *sh, size_t *st, size_t *ss) {
    size_t out[3] = {0, 0, 0};
    for (size_t axis = 1; axis <= 3; axis++) {
        if (axis + mask->rank >= 4) {
            size_t src_axis = axis + mask->rank - 4;
            if (src_axis < mask->rank && mask->dim[src_axis] != 1)
                out[axis - 1] = velta_inner_stride(mask, src_axis);
        }
    }
    *sh = out[0];
    *st = out[1];
    *ss = out[2];
}

static inline size_t velta_broadcast_index(const tensor *x, const tensor *y, size_t i) {
    if (x->count == y->count) return i;
    size_t index = 0, stride = 1;
    for (size_t j = 1; j <= x->rank; j++) {
        size_t n = y->dim[y->rank - j], m = x->dim[x->rank - j];
        if (m != 1) index += (i % n) * stride;
        stride *= m;
        i /= n;
    }
    return index;
}

static inline const char *velta_status_error(int status) {
    return status == 1 ? "index out of bounds" : "duplicate update indices";
}

// An activation's BF16 bits. RETURN holds fp32 results that readers see rounded.
static inline uint16_t velta_bits(const tensor *x, size_t i) {
    return x->type == BF16 ? ((const uint16_t *)x->data)[i]
                           : velta_encode(((const float *)x->data)[i]);
}

static inline float velta_readf(const tensor *x, size_t i) {
    if (x->type == F32) return ((const float *)x->data)[i];
    if (x->type == BF16) return velta_decode(((const uint16_t *)x->data)[i]);
    return velta_decode(velta_encode(((const float *)x->data)[i]));
}

static inline void velta_writef(tensor *y, size_t i, float v) {
    if (y->type == BF16)
        ((uint16_t *)y->data)[i] = velta_encode(v);
    else
        ((float *)y->data)[i] = v;
}

static inline bool velta_mul_size(size_t a, size_t b, size_t *out) {
    return !__builtin_mul_overflow(a, b, out);
}

static inline bool velta_add_size(size_t a, size_t b, size_t *out) {
    return !__builtin_add_overflow(a, b, out);
}

// Grow buf to at least bytes (64 when zero), 64-byte aligned. Returns NULL when out of
// memory and keeps the old buffer.
static inline void *velta_reserve(velta_buf *buf, size_t bytes) {
    if (bytes > SIZE_MAX - 63u) return NULL;
    size_t aligned = bytes ? (bytes + 63u) & ~(size_t)63u : 64u;
    if (buf->cap >= aligned) return buf->data;
    void *p = aligned_alloc(64, aligned);
    if (!p) return NULL;
    free(buf->data);
    buf->data = p;
    buf->cap = aligned;
    return p;
}

static inline float *velta_reserve_floats(velta_buf *buf, size_t count) {
    size_t bytes;
    return velta_mul_size(count, sizeof(float), &bytes) ? (float *)velta_reserve(buf, bytes) : NULL;
}

// Per-thread overflow storage for kernels whose tiles exceed their stack buffers.
// Depthwise convolution needs four live buffers (weights, rows, indices and pointers).
enum { VELTA_WORKER_SLOTS = 4 };
typedef struct {
    velta_buf slot[VELTA_WORKER_SLOTS];
} velta_worker;

typedef struct {
    const step *s;
    const tensor *const *in;
    tensor *out; // May alias an elementwise operand or update destination.
    void *scratch;
    velta_buf *aux;
    velta_worker *workers;
    const uint16_t *table;
    int threads;
} kernel_call;

// Return NULL on success or a static error message. The planner skips
// declarations and views. Each backend can replace individual operations.
typedef const char *(*kernel)(const kernel_call *);
typedef struct {
    void (*encode)(size_t, const void *, uint16_t *, int);
    void (*decode)(const tensor *, void *, int);
    const uint16_t *(*lut)(operation); // ATTENTION selects exp
    kernel run[OP_COUNT];
} velta_kernels;

extern const velta_kernels velta_reference;
const uint16_t *velta_bf16_lut(operation op);
void velta_select_kernels(velta_kernels *out, velta_arithmetic arithmetic, velta_mode mode);

#endif
