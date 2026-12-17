#pragma once
#include "backend.h"
#include <cuda_runtime.h>

// Kernel arguments are recorded by value in the graph. No device pointers
// into the host plan, and no device-side traversal of the plan.
struct Array {
    void *data;
    storage type;
    Array(const tensor &t) : data(t.data), type(t.type) {}

    __device__ float read(size_t i) const;
    __device__ void write(size_t i, float x) const;
};

__device__ inline uint16_t encode(float x) {
    unsigned u = __float_as_uint(x);
    if ((u & 0x7fffffff) > 0x7f800000) return 0x7fc0;
    return (u + 0x7fff + ((u >> 16) & 1)) >> 16;
}

__device__ inline float decode(uint16_t x) { return __uint_as_float(unsigned(x) << 16); }

__device__ __forceinline__ uint16_t bf16_relu(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return 0x7fc0u;
    return ((b & 0x8000u) && b != 0x8000u) ? 0x0000u : b;
}

__device__ __forceinline__ uint16_t bf16_relu6(uint16_t b) {
    if ((b & 0x7fffu) > 0x7f80u) return 0x7fc0u;
    if ((b & 0x8000u) && b != 0x8000u) return 0x0000u;
    return (!(b & 0x8000u) && b > 0x40c0u) ? 0x40c0u : b;
}

__device__ __forceinline__ uint16_t bf16_neg(uint16_t b) {
    return ((b & 0x7fffu) > 0x7f80u) ? 0x7fc0u : uint16_t(b ^ 0x8000u);
}

__device__ __forceinline__ uint32_t pack_bf16x2(uint16_t lo, uint16_t hi) {
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

__device__ __forceinline__ uint16_t read_bf16_bits(Array a, size_t i) {
    return a.type == BF16 ? static_cast<const uint16_t *>(a.data)[i]
                          : encode(static_cast<const float *>(a.data)[i]);
}

inline bool is_bf16_backed(storage t) { return t == BF16 || t == RETURN; }

enum EpilogueOp : uint8_t {
    EP_NONE = 0,
    EP_RELU = 1,
    EP_RELU6 = 2,
    EP_GELU = 3,
    EP_GELU_TANH = 4,
};

struct UnaryEpilogue {
    EpilogueOp op = EP_NONE;
    const uint16_t *lut = nullptr;

    __device__ __forceinline__ uint16_t apply_bf16(uint16_t b) const {
        if (op == EP_RELU) return bf16_relu(b);
        if (op == EP_RELU6) return bf16_relu6(b);
        if (op == EP_GELU || op == EP_GELU_TANH) return __ldg(lut + b);
        return b;
    }

    __device__ __forceinline__ void store(Array y, size_t idx, float v) const {
        if (op == EP_NONE) {
            y.write(idx, v);
            return;
        }
        static_cast<uint16_t *>(y.data)[idx] = apply_bf16(encode(v));
    }
};

struct Epilogue {
    EpilogueOp op = EP_NONE;
    const uint16_t *lut = nullptr;
    const uint16_t *bn_scale = nullptr;
    const uint16_t *bn_bias = nullptr;

    __host__ __device__ __forceinline__ UnaryEpilogue unary() const {
        return UnaryEpilogue{op, lut};
    }

    __device__ __forceinline__ uint16_t apply_bf16(uint16_t b) const {
        return unary().apply_bf16(b);
    }

    __device__ __forceinline__ void store(Array y, size_t idx, float v, size_t ch = 0) const {
        if (bn_scale) {
            uint16_t b0 = encode(v);
            uint16_t b1 = encode(__fmul_rn(decode(b0), decode(__ldg(bn_scale + ch))));
            v = __fadd_rn(decode(b1), decode(__ldg(bn_bias + ch)));
        }
        unary().store(y, idx, v);
    }
};

__host__ __device__ __forceinline__ size_t dev_q4_stride(size_t k) { return (k + 1) >> 1; }
__host__ __device__ __forceinline__ size_t dev_q4_groups(size_t k) {
    return (k + Q4_GROUP - 1) / Q4_GROUP;
}

__device__ inline float Array::read(size_t i) const {
    if (type == BF16) return decode(static_cast<uint16_t *>(data)[i]);
    if (type == Q8) return static_cast<int8_t *>(data)[i];
    float x = static_cast<float *>(data)[i];
    return type == RETURN ? decode(encode(x)) : x;
}

__device__ inline void Array::write(size_t i, float x) const {
    if (type == BF16)
        static_cast<uint16_t *>(data)[i] = encode(x);
    else
        static_cast<float *>(data)[i] = x;
}

struct FastDiv {
    uint32_t d, m, s;
    __host__ __device__ FastDiv() : d(1), m(0), s(0) {}
    __host__ explicit FastDiv(uint32_t div) : d(div), m(0), s(0) {
        if (d <= 1) return;
        uint32_t p = 32 - __builtin_clz(d - 1);
        uint64_t m64 = ((uint64_t(1) << (32 + p)) + d - 1) / d;
        m = uint32_t(m64 - (uint64_t(1) << 32));
        s = p;
    }
    __device__ __forceinline__ uint32_t div(uint32_t n) const {
        if (d == 1) return n;
        uint32_t t = __umulhi(m, n);
        return (t + ((n - t) >> 1)) >> (s - 1);
    }
    __device__ __forceinline__ uint32_t divmod(uint32_t n, uint32_t &rem) const {
        uint32_t q = div(n);
        rem = n - q * d;
        return q;
    }
};

struct Map {
    int rank = 0;
    size_t dim[8]{}, stride[8]{};
    FastDiv fdim[8]{};
    bool fast32 = false;

    Map(const tensor &src, const tensor &dst, const size_t *axes = nullptr) {
        if (!axes && src.count == dst.count) return;
        rank = dst.rank;
        fast32 = dst.count <= 0x7fffffffULL;
        for (int i = 0; i < rank; i++) {
            dim[i] = dst.dim[i];
            if (dim[i] > 0x7fffffffULL || dim[i] == 0) fast32 = false;
            else fdim[i] = FastDiv(uint32_t(dim[i]));
            size_t a = axes ? axes[i] : i + src.rank - dst.rank;
            if (a < src.rank && src.dim[a] != 1) stride[i] = velta_inner_stride(&src, a);
        }
    }
    __device__ size_t operator()(size_t i) const {
        if (!rank) return i;
        if (fast32) {
            uint32_t idx = uint32_t(i);
            size_t r = 0;
            for (int j = rank - 1; j >= 0; j--) {
                uint32_t rem;
                idx = fdim[j].divmod(idx, rem);
                r += size_t(rem) * stride[j];
            }
            return r;
        }
        size_t r = 0;
        for (int j = rank - 1; j >= 0; j--) {
            r += (i % dim[j]) * stride[j];
            i /= dim[j];
        }
        return r;
    }
};

struct MaskStrides {
    size_t sh = 0, st = 0, ss = 0;
    MaskStrides() = default;
    __host__ MaskStrides(const tensor &mask) { velta_mask_strides_4d(&mask, &sh, &st, &ss); }
    __device__ __forceinline__ size_t operator()(size_t head, size_t qi, size_t col) const {
        return head * sh + qi * st + col * ss;
    }
};

struct Status {
    size_t step;
    int error;
};

struct Call {
    cudaStream_t stream;
    const step &s;
    const tensor *values;
    const tensor &y;
    const uint16_t *lut;
    void *scratch;
    size_t scratch_bytes;
    Status *status;
    size_t index;
    Epilogue ep{};

    const tensor &arg(size_t i) const { return values[s.ids[i]]; }
};

// The smallest FlashAttention tile always fits for these dimensions. Keep
// scratch planning, graph dependencies and the actual launch in agreement.
inline bool can_flash(const tensor &q, const tensor &k, const tensor &v, const uint16_t *lut) {
    return lut && is_bf16_backed(q.type) && is_bf16_backed(k.type) && is_bf16_backed(v.type) &&
           q.dim[3] >= 16 && q.dim[3] <= 128 && v.dim[3] <= 128 && k.dim[2] >= 16 &&
           q.dim[1] * ((q.dim[2] + 15) / 16) <= INT32_MAX;
}

inline int flash_splitk_count(size_t h, size_t t, size_t s) {
    if (t > 32 || s < 256) return 1;
    size_t g16 = h * ((t + 15) / 16);
    if (g16 >= 80) return 1;
    int want = int((128 + g16 - 1) / g16);
    if (want > 8) want = 8;
    int max_by_s = int(s / 64);
    if (want > max_by_s) want = max_by_s;
    return want >= 2 ? want : 1;
}

inline unsigned blocks(size_t n) { return (n + 255) / 256; }
void convert(cudaStream_t, const tensor &, void *, bool);
void launch_exact(const Call &);
void launch_fast(const Call &);
void launch_fused_perm_rope(cudaStream_t, const tensor &, const tensor &, const tensor &,
                            const tensor &);
void launch_fused_silu_mul(cudaStream_t, const tensor &, const tensor &, const tensor &,
                           const uint16_t *);
void launch_fused_add_norm_exact(cudaStream_t, const tensor &, const tensor &, const tensor &,
                                 const tensor &, const step &);
void launch_fused_add_norm_fast(cudaStream_t, const tensor &, const tensor &, const tensor &,
                                const tensor &, const step &);
void launch_fused_attn_perm_exact(const Call &);
void launch_fused_attn_perm_fast(const Call &);
