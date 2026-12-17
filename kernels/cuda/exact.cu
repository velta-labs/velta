#include "math.cuh"

namespace {
__device__ __forceinline__ size_t index1d() { return size_t(blockIdx.x) * blockDim.x + threadIdx.x; }

__global__ void convert_float(Array a, float *io, size_t n, bool input) {
    size_t i = index1d();
    if (i >= n) return;
    if (input) {
        a.write(i, io[i]);
    } else {
        float x = a.type == RETURN ? static_cast<float *>(a.data)[i] : a.read(i);
        io[i] = isnan(x) ? __uint_as_float(0x7fc00000) : x;
    }
}

__device__ float unary(operation op, float x) {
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
        return x * (0.5f + 0.5f * erff(x / sqrtf(2)));
    case GELU_TANH: {
        float z = x < -8 ? -8 : x > 8 ? 8 : x;
        return x * (0.5f + 0.5f * tanhf(0.7978845608f * z * (1 + 0.044715f * z * z)));
    }
    default:
        return -x;
    }
}

// Fast vectorized BF16 unary (RELU, RELU6, NEG without LUT; or LUT ops), 4 BF16s per thread.
template <int Mode> // 0=RELU, 1=RELU6, 2=NEG, 3=LUT
__global__ void element_bf16_unary_vec4(const uint16_t *x, uint16_t *y,
                                        size_t n, const uint16_t *__restrict__ lut) {
    size_t i4 = index1d();
    size_t base = i4 * 4;
    if (base + 4 <= n) {
        uint2 v = reinterpret_cast<const uint2 *>(x)[i4];
        uint16_t b0 = v.x & 0xffffu, b1 = v.x >> 16;
        uint16_t b2 = v.y & 0xffffu, b3 = v.y >> 16;
        if constexpr (Mode == 0) {
            b0 = bf16_relu(b0); b1 = bf16_relu(b1); b2 = bf16_relu(b2); b3 = bf16_relu(b3);
        } else if constexpr (Mode == 1) {
            b0 = bf16_relu6(b0); b1 = bf16_relu6(b1); b2 = bf16_relu6(b2); b3 = bf16_relu6(b3);
        } else if constexpr (Mode == 2) {
            b0 = bf16_neg(b0); b1 = bf16_neg(b1); b2 = bf16_neg(b2); b3 = bf16_neg(b3);
        } else {
            b0 = __ldg(lut + b0); b1 = __ldg(lut + b1); b2 = __ldg(lut + b2); b3 = __ldg(lut + b3);
        }
        reinterpret_cast<uint2 *>(y)[i4] = uint2{pack_bf16x2(b0, b1), pack_bf16x2(b2, b3)};
    } else {
        for (size_t i = base; i < n; i++) {
            uint16_t b = x[i];
            if constexpr (Mode == 0) y[i] = bf16_relu(b);
            else if constexpr (Mode == 1) y[i] = bf16_relu6(b);
            else if constexpr (Mode == 2) y[i] = bf16_neg(b);
            else y[i] = __ldg(lut + b);
        }
    }
}

// Fast vectorized same-shape BF16 binary (ADD / MUL) with optional bit-exact epilogue, 4 BF16s/thread.
template <bool IsAdd>
__global__ void element_bf16_bin_vec4(const uint16_t *a, const uint16_t *b, uint16_t *y,
                                      size_t n, Epilogue ep) {
    size_t i4 = index1d();
    size_t base = i4 * 4;
    auto op = [&](float x, float z) -> uint16_t {
        uint16_t r = encode(IsAdd ? __fadd_rn(x, z) : __fmul_rn(x, z));
        return ep.op != EP_NONE ? ep.apply_bf16(r) : r;
    };
    if (base + 4 <= n) {
        uint2 va = reinterpret_cast<const uint2 *>(a)[i4];
        uint2 vb = reinterpret_cast<const uint2 *>(b)[i4];
        uint16_t r0 = op(__uint_as_float((va.x & 0xffffu) << 16), __uint_as_float((vb.x & 0xffffu) << 16));
        uint16_t r1 = op(__uint_as_float(va.x & 0xffff0000u), __uint_as_float(vb.x & 0xffff0000u));
        uint16_t r2 = op(__uint_as_float((va.y & 0xffffu) << 16), __uint_as_float((vb.y & 0xffffu) << 16));
        uint16_t r3 = op(__uint_as_float(va.y & 0xffff0000u), __uint_as_float(vb.y & 0xffff0000u));
        reinterpret_cast<uint2 *>(y)[i4] = uint2{pack_bf16x2(r0, r1), pack_bf16x2(r2, r3)};
    } else {
        for (size_t i = base; i < n; i++) y[i] = op(decode(a[i]), decode(b[i]));
    }
}

__global__ void element(operation op, Array x, Array b, Array y, size_t n, Map lhs, Map rhs,
                        const uint16_t *lut, Epilogue ep) {
    size_t i = index1d();
    if (i >= n) return;
    if (lut) {
        static_cast<uint16_t *>(y.data)[i] = lut[encode(x.read(i))];
    } else if (op == LE || op == ADD || op == MUL) {
        size_t l = lhs(i), r = rhs(i);
        if (op == LE) {
            bool v = x.type == I32 ? static_cast<int *>(x.data)[l] <= static_cast<int *>(b.data)[r]
                     : x.type == BOOL ? !!static_cast<uint8_t *>(x.data)[l] <=
                                            !!static_cast<uint8_t *>(b.data)[r]
                                      : x.read(l) <= b.read(r);
            static_cast<uint8_t *>(y.data)[i] = v;
        } else {
            float a = x.read(l), d = b.read(r);
            ep.store(y, i, op == ADD ? __fadd_rn(a, d) : __fmul_rn(a, d));
        }
    } else {
        y.write(i, unary(op, x.read(i)));
    }
}

// Specialized 4D (1, A, B, C) -> (1, B, A, C) transpose with 16-byte uint4 copies!
__global__ void permute_0213_u4(const uint4 *__restrict__ x, uint4 *__restrict__ y, uint32_t A,
                                uint32_t B, uint32_t C4, FastDiv fd_C4, FastDiv fd_A) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = A * B * C4;
    if (idx >= total) return;
    uint32_t c, tmp = fd_C4.divmod(idx, c);
    uint32_t a, b = fd_A.divmod(tmp, a);
    y[idx] = x[(size_t(a) * B + b) * C4 + c];
}

__global__ void permute_u4(const uint4 *__restrict__ x, uint4 *__restrict__ y, size_t n4,
                           size_t inner4, FastDiv fd_inner4, Map outer_map) {
    size_t i = index1d();
    if (i >= n4) return;
    uint32_t c, o = fd_inner4.divmod(uint32_t(i), c);
    y[i] = x[outer_map(o) * inner4 + c];
}

__global__ void permute(Array x, Array y, size_t n, Map src) {
    size_t i = index1d();
    if (i < n) y.write(i, x.read(src(i)));
}

__global__ void move_rows(Array x, Array y, size_t n, size_t span, size_t src_stride,
                          size_t dst_stride, size_t start, size_t pos, FastDiv fd_span,
                          bool fast32) {
    size_t i = index1d();
    if (i >= n) return;
    size_t row, col;
    if (fast32) {
        uint32_t c;
        row = fd_span.divmod(uint32_t(i), c);
        col = c;
    } else {
        row = i / span;
        col = i % span;
    }
    y.write(row * dst_stride + pos + col, x.read(row * src_stride + start + col));
}

__global__ void move_rows_u4(const uint4 *__restrict__ x, uint4 *__restrict__ y, uint32_t n4,
                             uint32_t src_stride4, uint32_t dst_stride4, uint32_t start4,
                             uint32_t pos4, FastDiv fd_span4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    uint32_t col, row = fd_span4.divmod(i, col);
    y[size_t(row) * dst_stride4 + pos4 + col] = x[size_t(row) * src_stride4 + start4 + col];
}

__global__ void concat2_u4(const uint4 *__restrict__ a, const uint4 *__restrict__ b,
                           uint4 *__restrict__ y, uint32_t total4, uint32_t span_a4,
                           uint32_t span_b4, FastDiv fd_dst4) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total4) return;
    uint32_t col, row = fd_dst4.divmod(i, col);
    y[i] = (col < span_a4) ? a[size_t(row) * span_a4 + col]
                           : b[size_t(row) * span_b4 + (col - span_a4)];
}

__global__ void concat2_generic(Array a, Array b, Array y, size_t total, size_t span_a,
                                size_t span_b, size_t dst_stride, FastDiv fd_dst, bool fast32) {
    size_t i = index1d();
    if (i >= total) return;
    size_t row, col;
    if (fast32) {
        uint32_t c;
        row = fd_dst.divmod(uint32_t(i), c);
        col = c;
    } else {
        row = i / dst_stride;
        col = i % dst_stride;
    }
    y.write(i, (col < span_a) ? a.read(row * span_a + col) : b.read(row * span_b + (col - span_a)));
}

__global__ void validate(const int *ids, size_t n, size_t limit, uint8_t *seen, Status *status,
                         size_t step_id) {
    if (status->error) return;
    for (size_t i = 0; i < n; i++) {
        if (ids[i] < 0 || size_t(ids[i]) >= limit) {
            *status = {step_id, 1};
            return;
        }
    }
    if (!seen) return;
    for (size_t i = 0; i < n; i++) {
        if (seen[ids[i]]) {
            *status = {step_id, 2};
            return;
        }
        seen[ids[i]] = 1;
    }
}

__global__ void gather(Array x, const float *scale, const int *ids, Array y, size_t n, size_t width,
                       const Status *status) {
    size_t i = index1d();
    if (i >= n) return;
    // Initialize integer results even on failure: a later step may use them as indices.
    size_t row = status->error ? 0 : ids[i / width];
    size_t j = row * width + i % width;
    if (x.type == I32)
        static_cast<int *>(y.data)[i] = status->error ? 0 : static_cast<int *>(x.data)[j];
    else if (x.type == BOOL)
        static_cast<uint8_t *>(y.data)[i] = status->error ? 0 : static_cast<uint8_t *>(x.data)[j];
    else
        y.write(i, status->error ? 0 : scale ? __fmul_rn(x.read(j), scale[row]) : x.read(j));
}

__global__ void scatter(Array src, Array y, const int *ids, size_t n, size_t rows, size_t limit,
                        size_t stride, const Status *status) {
    size_t i = index1d();
    if (i >= n || status->error) return;
    size_t j = i / stride;
    y.write((j / rows * limit + ids[j % rows]) * stride + i % stride, src.read(i));
}

void copy(void *dst, const void *src, size_t bytes, cudaStream_t stream) {
    cudaError_t e = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream);
    if (e != cudaSuccess) throw e;
}

void indexed(const Call &c) {
    const tensor &x = c.arg(0), &ids = c.arg(1), &y = c.y;
    const int *index = static_cast<int *>(ids.data);
    size_t limit = x.dim[c.s.axis];
    auto stream = c.stream;
    uint8_t *seen = c.s.op == UPDATE ? static_cast<uint8_t *>(c.scratch) : nullptr;
    if (seen && limit) {
        cudaError_t e = cudaMemsetAsync(seen, 0, limit, stream);
        if (e != cudaSuccess) throw e;
    }
    validate<<<1, 1, 0, stream>>>(index, ids.count, limit, seen, c.status, c.index);
    if (c.s.op == GATHER) {
        if (y.count)
            gather<<<blocks(y.count), 256, 0, stream>>>(x, x.scale, index, y, y.count, x.dim[1],
                                                        c.status);
        return;
    }
    if (!y.count) return;
    if (x.data != y.data) {
        if (x.type == RETURN)
            convert(stream, y, x.data, true);
        else
            copy(y.data, x.data, y.count * width(y.type), stream);
    }
    tensor src = c.arg(2);
    if (!src.count) return;
    if (y.data == src.data) {
        copy(c.scratch, src.data, src.count * width(src.type), stream);
        src.data = c.scratch;
    }
    scatter<<<blocks(src.count), 256, 0, stream>>>(src, y, index, src.count, ids.count, limit,
                                                   velta_inner_stride(&y, c.s.axis), c.status);
}

// ============================================================================
// Exact-mode specialized math kernels (compiled with --fmad=false --ftz=false)
// Unified Q8/Q4 templates + double-buffered register-prefetched loaders (C7)
// ============================================================================

struct ExactWeight {
    const void *data;
    const float *scale;       // Q8 per-channel scale
    const uint16_t *q4_scale; // Q4 per-channel group-64 BF16 scale
    const float *bias;
};

template <bool IsQ4> struct WeightVec {
    using Type = int4;
};
template <> struct WeightVec<true> {
    using Type = uint2;
};

template <bool IsQ4>
__device__ __forceinline__ typename WeightVec<IsQ4>::Type
load_w_vec16(const void *w, size_t row, size_t stride, size_t k_off) {
    if constexpr (IsQ4) {
        const auto *wp = static_cast<const uint8_t *>(w);
        return __ldg(reinterpret_cast<const uint2 *>(wp + row * stride + (k_off >> 1)));
    } else {
        const auto *wp = static_cast<const int8_t *>(w);
        return __ldg(reinterpret_cast<const int4 *>(wp + row * stride + k_off));
    }
}

template <bool IsQ4>
__device__ __forceinline__ void unpack_w_vec16(typename WeightVec<IsQ4>::Type v, float *dst,
                                               int smem_stride) {
    if constexpr (IsQ4)
        unpack_i4x16_col(v, dst, smem_stride);
    else
        unpack_i8x16_col(v, dst, smem_stride);
}

template <bool IsQ4>
__device__ __forceinline__ float load_w_scalar(const void *w, size_t row, size_t stride,
                                               size_t col) {
    if constexpr (IsQ4)
        return unpack_i4_at(static_cast<const uint8_t *>(w) + row * stride, col);
    else
        return float(static_cast<const int8_t *>(w)[row * stride + col]);
}

__device__ __forceinline__ void store_i8x16_col(int4 v, int8_t *dst, int stride) {
    auto s4 = [&](uint32_t u, int off) {
        dst[(off + 0) * stride] = int8_t(u);
        dst[(off + 1) * stride] = int8_t(u >> 8);
        dst[(off + 2) * stride] = int8_t(u >> 16);
        dst[(off + 3) * stride] = int8_t(u >> 24);
    };
    s4(uint32_t(v.x), 0);
    s4(uint32_t(v.y), 4);
    s4(uint32_t(v.z), 8);
    s4(uint32_t(v.w), 12);
}

// BK=32 exact BF16 x (Q8 | Q4) GEMM with float4 LDS.128.
// Uses double-buffered register-prefetched smem (1 sync/32 K) for 32x64 (26.6 KB),
// and single-buffered smem for 64x64 (17.4 KB) & 64x128 (25.6 KB) for high occupancy.
template <bool IsQ4, int BM, int BN, int TM, int TN>
__global__ void exact_gemm_bf16(const uint16_t *__restrict__ x, ExactWeight w, Array y, size_t m,
                                size_t n, size_t k, UnaryEpilogue ep) {
    constexpr int BK = 32;
    constexpr bool DBL = (BM + BN) <= 96;
    constexpr int BUFS = DBL ? 2 : 1;
    constexpr int A_STRIDE = BM + 4;
    constexpr int B_STRIDE = BN + 4;
    constexpr int MR = BM / TM;
    constexpr int NR = BN / TN;
    constexpr int NT = MR * NR;
    constexpr int A_TOTAL_V = BM * (BK / 8);
    constexpr int B_TOTAL_V = BN * (BK / 16);
    constexpr int NA = (A_TOTAL_V + NT - 1) / NT;
    constexpr int NB = (B_TOTAL_V + NT - 1) / NT;

    __shared__ float As[BUFS][BK][A_STRIDE];
    __shared__ float Bs[BUFS][BK][B_STRIDE];
    __shared__ float Sc[IsQ4 ? BUFS : 1][IsQ4 ? BN : 1];

    unsigned tid = threadIdx.x;
    unsigned ty = tid / NR;
    unsigned tx = tid % NR;
    size_t tiles_n = (n + BN - 1) / BN;
    size_t m0 = (size_t(blockIdx.x) / tiles_n) * BM;
    size_t n0 = (size_t(blockIdx.x) % tiles_n) * BN;

    size_t w_stride = IsQ4 ? dev_q4_stride(k) : k;
    size_t n_groups = IsQ4 ? dev_q4_groups(k) : 0;
    bool x_vec = (((uintptr_t)x & 15) == 0) && ((k & 7) == 0);
    bool w_vec = IsQ4 ? ((((uintptr_t)w.data & 7) == 0) && ((w_stride & 7) == 0))
                      : ((((uintptr_t)w.data & 15) == 0) && ((k & 15) == 0));

    auto load_scales = [&](int sbuf, size_t g) {
        if constexpr (IsQ4) {
            for (int idx = tid; idx < BN; idx += NT)
                Sc[sbuf][idx] = (n0 + idx < n)
                                    ? decode(__ldg(w.q4_scale + (n0 + idx) * n_groups + g))
                                    : 0.0f;
        }
    };

    auto load_tile = [&](int buf, size_t base) {
        bool full_k = (base + BK <= k);
        if (x_vec && full_k) {
#pragma unroll
            for (int idx = tid; idx < A_TOTAL_V; idx += NT) {
                int r = idx >> 2, c8 = (idx & 3) << 3;
                if (m0 + r < m) {
                    uint4 v = __ldg(reinterpret_cast<const uint4 *>(x + (m0 + r) * k + base + c8));
                    unpack_bf16x8_col(v, &As[buf][c8][r], A_STRIDE);
                } else {
#pragma unroll
                    for (int c = 0; c < 8; c++) As[buf][c8 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                As[buf][c][r] =
                    (m0 + r < m && base + c < k) ? decode(x[(m0 + r) * k + base + c]) : 0.0f;
            }
        }
        if (w_vec && full_k) {
#pragma unroll
            for (int idx = tid; idx < B_TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    auto v = load_w_vec16<IsQ4>(w.data, n0 + r, w_stride, base + c16);
                    unpack_w_vec16<IsQ4>(v, &Bs[buf][c16][r], B_STRIDE);
                } else {
#pragma unroll
                    for (int c = 0; c < 16; c++) Bs[buf][c16 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                Bs[buf][c][r] = (n0 + r < n && base + c < k)
                                    ? load_w_scalar<IsQ4>(w.data, n0 + r, w_stride, base + c)
                                    : 0.0f;
            }
        }
    };

    float total[TM][TN]{};
    float partial[IsQ4 ? TM : 1][IsQ4 ? TN : 1]{};
    size_t n_chunks = (k + BK - 1) / BK;
    if constexpr (DBL) {
        if (n_chunks > 0) {
            load_tile(0, 0);
            load_scales(0, 0);
            __syncthreads();
        }
    }

    int cur = 0;
    for (size_t ch = 0; ch < n_chunks; ch++) {
        size_t base = ch * BK;
        bool full_k = (base + BK <= k);
        bool has_next = (ch + 1 < n_chunks);
        if constexpr (!DBL) {
            load_tile(0, base);
            if constexpr (IsQ4) {
                if ((ch & 1u) == 0u) load_scales(0, ch >> 1);
            }
            __syncthreads();
        }

        size_t next_base = (ch + 1) * BK;
        bool pipe_next = DBL && has_next && x_vec && w_vec && (next_base + BK <= k);
        uint4 pa[DBL ? NA : 1];
        typename WeightVec<IsQ4>::Type pb[DBL ? NB : 1];
        if constexpr (DBL) {
            if (pipe_next) {
#pragma unroll
                for (int it = 0; it < NA; it++) {
                    int idx = tid + it * NT;
                    if (idx < A_TOTAL_V) {
                        int r = idx >> 2, c8 = (idx & 3) << 3;
                        pa[it] = (m0 + r < m) ? __ldg(reinterpret_cast<const uint4 *>(
                                                    x + (m0 + r) * k + next_base + c8))
                                              : uint4{0, 0, 0, 0};
                    }
                }
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        if (n0 + r < n)
                            pb[it] = load_w_vec16<IsQ4>(w.data, n0 + r, w_stride, next_base + c16);
                    }
                }
            }
        }

        auto step_k = [&](int l) {
            float ar[TM], br[TN];
            if constexpr (TM % 4 == 0) {
#pragma unroll
                for (int i = 0; i < TM; i += 4) {
                    float4 v =
                        reinterpret_cast<const float4 *>(&As[cur][l][ty * 4 + (i / 4) * (MR * 4)])[0];
                    ar[i + 0] = v.x; ar[i + 1] = v.y; ar[i + 2] = v.z; ar[i + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < TM; i++) ar[i] = As[cur][l][ty + i * MR];
            }
            if constexpr (TN % 4 == 0) {
#pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    float4 v =
                        reinterpret_cast<const float4 *>(&Bs[cur][l][tx * 4 + (j / 4) * (NR * 4)])[0];
                    br[j + 0] = v.x; br[j + 1] = v.y; br[j + 2] = v.z; br[j + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int j = 0; j < TN; j++) br[j] = Bs[cur][l][tx + j * NR];
            }
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++) {
                    if constexpr (IsQ4)
                        partial[i][j] = __fadd_rn(partial[i][j], __fmul_rn(ar[i], br[j]));
                    else
                        total[i][j] = __fadd_rn(total[i][j], __fmul_rn(ar[i], br[j]));
                }
        };

        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) step_k(l);
        } else {
            int kend = int(k - base);
            for (int l = 0; l < kend; l++) step_k(l);
        }

        if constexpr (IsQ4) {
            int cur_sc = DBL ? int((ch >> 1) & 1u) : 0;
            if ((ch & 1u) == 1u || !has_next) {
                float sc[TN];
                if constexpr (TN % 4 == 0) {
#pragma unroll
                    for (int j = 0; j < TN; j += 4) {
                        float4 v = reinterpret_cast<const float4 *>(
                            &Sc[cur_sc][tx * 4 + (j / 4) * (NR * 4)])[0];
                        sc[j + 0] = v.x; sc[j + 1] = v.y; sc[j + 2] = v.z; sc[j + 3] = v.w;
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < TN; j++) sc[j] = Sc[cur_sc][tx + j * NR];
                }
#pragma unroll
                for (int i = 0; i < TM; i++)
#pragma unroll
                    for (int j = 0; j < TN; j++) {
                        total[i][j] = __fadd_rn(total[i][j], __fmul_rn(partial[i][j], sc[j]));
                        partial[i][j] = 0.0f;
                    }
                if constexpr (DBL) {
                    if (has_next) load_scales(cur_sc ^ 1, (ch >> 1) + 1);
                }
            }
        }

        if constexpr (DBL) {
            int nxt = cur ^ 1;
            if (pipe_next) {
#pragma unroll
                for (int it = 0; it < NA; it++) {
                    int idx = tid + it * NT;
                    if (idx < A_TOTAL_V) {
                        int r = idx >> 2, c8 = (idx & 3) << 3;
                        if (m0 + r < m)
                            unpack_bf16x8_col(pa[it], &As[nxt][c8][r], A_STRIDE);
                        else {
#pragma unroll
                            for (int c = 0; c < 8; c++) As[nxt][c8 + c][r] = 0.0f;
                        }
                    }
                }
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        if (n0 + r < n)
                            unpack_w_vec16<IsQ4>(pb[it], &Bs[nxt][c16][r], B_STRIDE);
                        else {
#pragma unroll
                            for (int c = 0; c < 16; c++) Bs[nxt][c16 + c][r] = 0.0f;
                        }
                    }
                }
            } else if (has_next) {
                load_tile(nxt, next_base);
            }
            if (has_next) {
                __syncthreads();
                cur = nxt;
            }
        } else {
            __syncthreads();
        }
    }

#pragma unroll
    for (int i = 0; i < TM; i++) {
        size_t row =
            (TM % 4 == 0) ? (m0 + ty * 4 + (i / 4) * (MR * 4) + (i & 3)) : (m0 + ty + i * MR);
        if (row >= m) continue;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            size_t col =
                (TN % 4 == 0) ? (n0 + tx * 4 + (j / 4) * (NR * 4) + (j & 3)) : (n0 + tx + j * NR);
            if (col >= n) continue;
            float z = total[i][j];
            if constexpr (!IsQ4) {
                if (w.scale) z = __fmul_rn(z, w.scale[col]);
            }
            if (w.bias) z = __fadd_rn(z, w.bias[col]);
            ep.store(y, row * n + col, z);
        }
    }
}

// Unified 1-warp exact GEMV (M=1) for Q8 and Q4.
template <bool IsQ4>
__global__ void exact_gemv_bf16(const uint16_t *__restrict__ x, ExactWeight w, Array y, size_t n,
                                size_t k, UnaryEpilogue ep) {
    __shared__ float Xs[32];
    __shared__ float Ws[32][33];
    unsigned lane = threadIdx.x;
    size_t n0 = size_t(blockIdx.x) * 32;
    size_t col = n0 + lane;
    size_t w_stride = IsQ4 ? dev_q4_stride(k) : k;
    size_t n_groups = IsQ4 ? dev_q4_groups(k) : 0;
    bool w_vec = IsQ4 ? ((((uintptr_t)w.data & 15) == 0) && ((w_stride & 15) == 0))
                      : ((((uintptr_t)w.data & 15) == 0) && ((k & 15) == 0));

    float total = 0.0f;
    float partial = 0.0f;
    size_t n_chunks = (k + 31) / 32;
    for (size_t ch = 0; ch < n_chunks; ch++) {
        size_t base = ch * 32;
        bool full_k = (base + 32 <= k);
        Xs[lane] = (base + lane < k) ? decode(x[base + lane]) : 0.0f;
        if (w_vec && full_k) {
            if constexpr (IsQ4) {
                if (col < n) {
                    const auto *wp = static_cast<const uint8_t *>(w.data);
                    uint4 v = __ldg(reinterpret_cast<const uint4 *>(wp + col * w_stride + (base >> 1)));
                    unpack_i4x8(v.x, Ws[0][lane], Ws[1][lane], Ws[2][lane], Ws[3][lane],
                                Ws[4][lane], Ws[5][lane], Ws[6][lane], Ws[7][lane]);
                    unpack_i4x8(v.y, Ws[8][lane], Ws[9][lane], Ws[10][lane], Ws[11][lane],
                                Ws[12][lane], Ws[13][lane], Ws[14][lane], Ws[15][lane]);
                    unpack_i4x8(v.z, Ws[16][lane], Ws[17][lane], Ws[18][lane], Ws[19][lane],
                                Ws[20][lane], Ws[21][lane], Ws[22][lane], Ws[23][lane]);
                    unpack_i4x8(v.w, Ws[24][lane], Ws[25][lane], Ws[26][lane], Ws[27][lane],
                                Ws[28][lane], Ws[29][lane], Ws[30][lane], Ws[31][lane]);
                } else {
#pragma unroll
                    for (int c = 0; c < 32; c++) Ws[c][lane] = 0.0f;
                }
            } else {
#pragma unroll
                for (int iter = 0; iter < 2; iter++) {
                    int idx = iter * 32 + lane;
                    int r = idx >> 1;
                    int c16 = (idx & 1) << 4;
                    if (n0 + r < n) {
                        auto v = load_w_vec16<false>(w.data, n0 + r, w_stride, base + c16);
                        unpack_w_vec16<false>(v, &Ws[c16][r], 33);
                    } else {
#pragma unroll
                        for (int c = 0; c < 16; c++) Ws[c16 + c][r] = 0.0f;
                    }
                }
            }
        } else {
            for (int r = 0; r < 32; r++) {
                Ws[lane][r] = (n0 + r < n && base + lane < k)
                                  ? load_w_scalar<IsQ4>(w.data, n0 + r, w_stride, base + lane)
                                  : 0.0f;
            }
        }
        __syncwarp();
        if (col < n) {
            float &dst = IsQ4 ? partial : total;
            if (full_k) {
#pragma unroll 4
                for (int l = 0; l < 32; l++) dst = __fadd_rn(dst, __fmul_rn(Xs[l], Ws[l][lane]));
            } else {
                int kend = int(k - base);
                for (int l = 0; l < kend; l++) dst = __fadd_rn(dst, __fmul_rn(Xs[l], Ws[l][lane]));
            }
            if constexpr (IsQ4) {
                if ((ch & 1u) == 1u || ch + 1 == n_chunks) {
                    float sc = decode(__ldg(w.q4_scale + col * n_groups + (ch >> 1)));
                    total = __fadd_rn(total, __fmul_rn(partial, sc));
                    partial = 0.0f;
                }
            }
        }
        __syncwarp();
    }
    if (col < n) {
        float z = total;
        if constexpr (!IsQ4) {
            if (w.scale) z = __fmul_rn(z, w.scale[col]);
        }
        if (w.bias) z = __fadd_rn(z, w.bias[col]);
        ep.store(y, col, z);
    }
}

// High-occupancy 1-warp/block exact BF16 x (Q8 | Q4) GEMM for small M (BM=4, BN=8, BK=64):
// Single-buffered ~3.5 KB smem -> max 16 blocks/SM, ZERO __syncthreads()!
template <bool IsQ4>
__global__ void exact_gemm_warp4x8_bf16(const uint16_t *__restrict__ x, ExactWeight w, Array y,
                                        size_t m, size_t n, size_t k, UnaryEpilogue ep) {
    constexpr int BM = 4, BN = 8, BK = 64;
    constexpr int A_STRIDE = BM + 1, B_STRIDE = BN + 1;
    __shared__ float As[BK][A_STRIDE];
    __shared__ float Bs[BK][B_STRIDE];

    unsigned lane = threadIdx.x;
    unsigned ty = lane >> 3; // 0..3
    unsigned tx = lane & 7;  // 0..7
    size_t tiles_n = (n + BN - 1) / BN;
    size_t m0 = (size_t(blockIdx.x) / tiles_n) * BM;
    size_t n0 = (size_t(blockIdx.x) % tiles_n) * BN;

    size_t w_stride = IsQ4 ? dev_q4_stride(k) : k;
    size_t n_groups = IsQ4 ? dev_q4_groups(k) : 0;
    bool x_vec = (((uintptr_t)x & 15) == 0) && ((k & 7) == 0);
    bool w_vec = IsQ4 ? ((((uintptr_t)w.data & 7) == 0) && ((w_stride & 7) == 0))
                      : ((((uintptr_t)w.data & 15) == 0) && ((k & 15) == 0));

    int ar_load = lane >> 3, ac8_load = (lane & 7) << 3;
    int br_load = lane >> 2, bc16_load = (lane & 3) << 4;

    float total = 0.0f;
    size_t col = n0 + tx;
    size_t n_chunks = (k + BK - 1) / BK;
    for (size_t ch = 0; ch < n_chunks; ch++) {
        size_t base = ch * BK;
        bool full_k = (base + BK <= k);
        if (x_vec && full_k) {
            if (m0 + ar_load < m) {
                uint4 v =
                    __ldg(reinterpret_cast<const uint4 *>(x + (m0 + ar_load) * k + base + ac8_load));
                unpack_bf16x8_col(v, &As[ac8_load][ar_load], A_STRIDE);
            } else {
#pragma unroll
                for (int c = 0; c < 8; c++) As[ac8_load + c][ar_load] = 0.0f;
            }
        } else {
            for (int idx = lane; idx < BM * BK; idx += 32) {
                int r = idx / BK, c = idx % BK;
                As[c][r] = (m0 + r < m && base + c < k) ? decode(x[(m0 + r) * k + base + c]) : 0.0f;
            }
        }
        if (w_vec && full_k) {
            if (n0 + br_load < n) {
                auto v = load_w_vec16<IsQ4>(w.data, n0 + br_load, w_stride, base + bc16_load);
                unpack_w_vec16<IsQ4>(v, &Bs[bc16_load][br_load], B_STRIDE);
            } else {
#pragma unroll
                for (int c = 0; c < 16; c++) Bs[bc16_load + c][br_load] = 0.0f;
            }
        } else {
            for (int idx = lane; idx < BN * BK; idx += 32) {
                int r = idx / BK, c = idx % BK;
                Bs[c][r] = (n0 + r < n && base + c < k)
                               ? load_w_scalar<IsQ4>(w.data, n0 + r, w_stride, base + c)
                               : 0.0f;
            }
        }
        __syncwarp();

        float partial = 0.0f;
        float &dst = IsQ4 ? partial : total;
        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) dst = __fadd_rn(dst, __fmul_rn(As[l][ty], Bs[l][tx]));
        } else {
            int kend = int(k - base);
            for (int l = 0; l < kend; l++) dst = __fadd_rn(dst, __fmul_rn(As[l][ty], Bs[l][tx]));
        }
        if constexpr (IsQ4) {
            if (col < n) {
                float sc = decode(__ldg(w.q4_scale + col * n_groups + ch));
                total = __fadd_rn(total, __fmul_rn(partial, sc));
            }
        }
        __syncwarp();
    }
    size_t row = m0 + ty;
    if (row < m && col < n) {
        float z = total;
        if constexpr (!IsQ4) {
            if (w.scale) z = __fmul_rn(z, w.scale[col]);
        }
        if (w.bias) z = __fadd_rn(z, w.bias[col]);
        ep.store(y, row * n + col, z);
    }
}

// High-occupancy 1-warp/block exact BF16 x (Q8 | Q4) GEMM for small M (8x16 / 4x16, BK=32):
// Single-buffered ~3.6 KB smem, bank-conflict-free float2 LDS, ZERO __syncthreads()!
template <bool IsQ4, int BM, int BN, int TM, int TN>
__global__ void exact_gemm_warp_bf16(const uint16_t *__restrict__ x, ExactWeight w, Array y,
                                     size_t m, size_t n, size_t k, UnaryEpilogue ep) {
    constexpr int BK = 32;
    constexpr int A_STRIDE = BM + 2, B_STRIDE = BN + 2;
    constexpr int MR = BM / TM, NR = BN / TN;
    static_assert(MR * NR == 32 && TN == 2 && (TM == 1 || TM == 2), "Warp tile constraint");
    alignas(8) __shared__ float As[BK][A_STRIDE];
    alignas(8) __shared__ float Bs[BK][B_STRIDE];

    unsigned lane = threadIdx.x;
    unsigned ty = lane / NR;
    unsigned tx = lane % NR;
    size_t tiles_n = (n + BN - 1) / BN;
    size_t m0 = (size_t(blockIdx.x) / tiles_n) * BM;
    size_t n0 = (size_t(blockIdx.x) % tiles_n) * BN;

    size_t w_stride = IsQ4 ? dev_q4_stride(k) : k;
    size_t n_groups = IsQ4 ? dev_q4_groups(k) : 0;
    bool x_vec = (((uintptr_t)x & 15) == 0) && ((k & 7) == 0);
    bool w_vec = IsQ4 ? ((((uintptr_t)w.data & 7) == 0) && ((w_stride & 7) == 0))
                      : ((((uintptr_t)w.data & 15) == 0) && ((k & 15) == 0));

    float total[TM][TN]{};
    float partial[IsQ4 ? TM : 1][IsQ4 ? TN : 1]{};
    size_t n_chunks = (k + BK - 1) / BK;

    for (size_t ch = 0; ch < n_chunks; ch++) {
        size_t base = ch * BK;
        bool full_k = (base + BK <= k);
        if (x_vec && full_k) {
            constexpr int A_TOTAL_V = BM * (BK / 8);
#pragma unroll
            for (int idx = lane; idx < A_TOTAL_V; idx += 32) {
                int r = idx >> 2, c8 = (idx & 3) << 3;
                if (m0 + r < m) {
                    uint4 v = __ldg(reinterpret_cast<const uint4 *>(x + (m0 + r) * k + base + c8));
                    unpack_bf16x8_col(v, &As[c8][r], A_STRIDE);
                } else {
#pragma unroll
                    for (int c = 0; c < 8; c++) As[c8 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = lane; idx < BM * BK; idx += 32) {
                int r = idx / BK, c = idx % BK;
                As[c][r] = (m0 + r < m && base + c < k) ? decode(x[(m0 + r) * k + base + c]) : 0.0f;
            }
        }
        if (w_vec && full_k) {
            constexpr int B_TOTAL_V = BN * (BK / 16);
#pragma unroll
            for (int idx = lane; idx < B_TOTAL_V; idx += 32) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    auto v = load_w_vec16<IsQ4>(w.data, n0 + r, w_stride, base + c16);
                    unpack_w_vec16<IsQ4>(v, &Bs[c16][r], B_STRIDE);
                } else {
#pragma unroll
                    for (int c = 0; c < 16; c++) Bs[c16 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = lane; idx < BN * BK; idx += 32) {
                int r = idx / BK, c = idx % BK;
                Bs[c][r] = (n0 + r < n && base + c < k)
                               ? load_w_scalar<IsQ4>(w.data, n0 + r, w_stride, base + c)
                               : 0.0f;
            }
        }
        __syncwarp();

        auto step_k = [&](int l) {
            float2 bv = reinterpret_cast<const float2 *>(&Bs[l][tx * 2])[0];
            auto dst = [&](int i, int j) -> float & {
                if constexpr (IsQ4) return partial[i][j];
                else return total[i][j];
            };
            if constexpr (TM == 2) {
                float2 av = reinterpret_cast<const float2 *>(&As[l][ty * 2])[0];
                dst(0, 0) = __fadd_rn(dst(0, 0), __fmul_rn(av.x, bv.x));
                dst(0, 1) = __fadd_rn(dst(0, 1), __fmul_rn(av.x, bv.y));
                dst(1, 0) = __fadd_rn(dst(1, 0), __fmul_rn(av.y, bv.x));
                dst(1, 1) = __fadd_rn(dst(1, 1), __fmul_rn(av.y, bv.y));
            } else {
                float a0 = As[l][ty];
                dst(0, 0) = __fadd_rn(dst(0, 0), __fmul_rn(a0, bv.x));
                dst(0, 1) = __fadd_rn(dst(0, 1), __fmul_rn(a0, bv.y));
            }
        };

        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) step_k(l);
        } else {
            int kend = int(k - base);
            for (int l = 0; l < kend; l++) step_k(l);
        }

        if constexpr (IsQ4) {
            if ((ch & 1u) == 1u || ch + 1 == n_chunks) {
                size_t g = ch >> 1;
                size_t c0 = n0 + tx * 2, c1 = c0 + 1;
                float sc0 = (c0 < n) ? decode(__ldg(w.q4_scale + c0 * n_groups + g)) : 0.0f;
                float sc1 = (c1 < n) ? decode(__ldg(w.q4_scale + c1 * n_groups + g)) : 0.0f;
#pragma unroll
                for (int i = 0; i < TM; i++) {
                    total[i][0] = __fadd_rn(total[i][0], __fmul_rn(partial[i][0], sc0));
                    total[i][1] = __fadd_rn(total[i][1], __fmul_rn(partial[i][1], sc1));
                    partial[i][0] = 0.0f;
                    partial[i][1] = 0.0f;
                }
            }
        }
        __syncwarp();
    }

#pragma unroll
    for (int i = 0; i < TM; i++) {
        size_t row = (TM == 2) ? (m0 + ty * 2 + i) : (m0 + ty);
        if (row >= m) continue;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            size_t col = n0 + tx * TN + j;
            if (col < n) {
                float z = total[i][j];
                if constexpr (!IsQ4) {
                    if (w.scale) z = __fmul_rn(z, w.scale[col]);
                }
                if (w.bias) z = __fadd_rn(z, w.bias[col]);
                ep.store(y, row * n + col, z);
            }
        }
    }
}

// Double-buffered, register-prefetched BK=32 exact 1x1 Conv2d (BF16 x Q8), 1 __syncthreads()/32 K.
template <int BM, int BN, int TM, int TN>
__global__ void exact_conv1x1_bf16_q8(const uint16_t *__restrict__ x, const int8_t *__restrict__ w,
                                      Array y, size_t m, size_t n, size_t k, Affine affine,
                                      Epilogue ep) {
    constexpr int BK = 32;
    constexpr int A_STRIDE = BM + 4, B_STRIDE = BN + 4;
    constexpr int MR = BM / TM, NR = BN / TN, NT = MR * NR;
    constexpr int B_TOTAL_V = BN * 2, NB = (B_TOTAL_V + NT - 1) / NT;
    alignas(8) __shared__ uint16_t As[2][BK][A_STRIDE];
    alignas(4) __shared__ int8_t Bs[2][BK][B_STRIDE];

    unsigned tid = threadIdx.x;
    unsigned ty = tid / MR;
    unsigned tx = tid % MR;
    size_t tiles_m = (m + BM - 1) / BM;
    size_t n0 = (size_t(blockIdx.x) / tiles_m) * BN;
    size_t m0 = (size_t(blockIdx.x) % tiles_m) * BM;
    bool w_vec = (((uintptr_t)w & 15) == 0) && ((k & 15) == 0);

    auto load_tile = [&](int buf, size_t base) {
        bool full_k = (base + BK <= k);
        for (int idx = tid; idx < BK * BM; idx += NT) {
            int c = idx / BM, r = idx % BM;
            As[buf][c][r] = (base + c < k && m0 + r < m) ? __ldg(x + (base + c) * m + m0 + r) : 0;
        }
        if (w_vec && full_k) {
#pragma unroll
            for (int idx = tid; idx < B_TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    int4 v = __ldg(reinterpret_cast<const int4 *>(w + (n0 + r) * k + base + c16));
                    store_i8x16_col(v, &Bs[buf][c16][r], B_STRIDE);
                } else {
#pragma unroll
                    for (int c = 0; c < 16; c++) Bs[buf][c16 + c][r] = 0;
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                Bs[buf][c][r] = (n0 + r < n && base + c < k) ? w[(n0 + r) * k + base + c] : 0;
            }
        }
    };

    float acc[TN][TM]{};
    size_t n_chunks = (k + BK - 1) / BK;
    if (n_chunks > 0) {
        load_tile(0, 0);
        __syncthreads();
    }

    int cur = 0;
    for (size_t ch = 0; ch < n_chunks; ch++) {
        size_t base = ch * BK;
        bool full_k = (base + BK <= k);
        bool has_next = (ch + 1 < n_chunks);
        size_t next_base = (ch + 1) * BK;
        bool pipe_w = has_next && w_vec && (next_base + BK <= k);
        int nxt = cur ^ 1;

        int4 pb[NB];
        if (pipe_w) {
#pragma unroll
            for (int it = 0; it < NB; it++) {
                int idx = tid + it * NT;
                if (idx < B_TOTAL_V) {
                    int r = idx >> 1, c16 = (idx & 1) << 4;
                    if (n0 + r < n)
                        pb[it] = __ldg(
                            reinterpret_cast<const int4 *>(w + (n0 + r) * k + next_base + c16));
                }
            }
        }

        auto step_k = [&](int l) {
            float ar[TM], br[TN];
#pragma unroll
            for (int i = 0; i < TM; i++) ar[i] = decode(As[cur][l][tx + i * MR]);
            if constexpr (TN % 4 == 0) {
#pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    int32_t v =
                        reinterpret_cast<const int32_t *>(&Bs[cur][l][ty * 4 + (j / 4) * (NR * 4)])[0];
                    unpack_i8x4(v, br[j + 0], br[j + 1], br[j + 2], br[j + 3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < TN; j++) br[j] = float(Bs[cur][l][ty + j * NR]);
            }
#pragma unroll
            for (int j = 0; j < TN; j++)
#pragma unroll
                for (int i = 0; i < TM; i++)
                    acc[j][i] = __fadd_rn(acc[j][i], __fmul_rn(ar[i], br[j]));
        };

        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) step_k(l);
        } else {
            int kend = int(k - base);
            for (int l = 0; l < kend; l++) step_k(l);
        }

        if (has_next) {
            for (int idx = tid; idx < BK * BM; idx += NT) {
                int c = idx / BM, r = idx % BM;
                As[nxt][c][r] =
                    (next_base + c < k && m0 + r < m) ? __ldg(x + (next_base + c) * m + m0 + r) : 0;
            }
            if (pipe_w) {
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        if (n0 + r < n)
                            store_i8x16_col(pb[it], &Bs[nxt][c16][r], B_STRIDE);
                        else {
#pragma unroll
                            for (int c = 0; c < 16; c++) Bs[nxt][c16 + c][r] = 0;
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < BN * BK; idx += NT) {
                    int r = idx / BK, c = idx % BK;
                    Bs[nxt][c][r] =
                        (n0 + r < n && next_base + c < k) ? w[(n0 + r) * k + next_base + c] : 0;
                }
            }
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int j = 0; j < TN; j++) {
        size_t col =
            (TN % 4 == 0) ? (n0 + ty * 4 + (j / 4) * (NR * 4) + (j & 3)) : (n0 + ty + j * NR);
        if (col >= n) continue;
#pragma unroll
        for (int i = 0; i < TM; i++) {
            size_t row = m0 + tx + i * MR;
            if (row >= m) continue;
            ep.store(y, col * m + row, affine(acc[j][i], col), col);
        }
    }
}

// Double-buffered, 1-sync, incremental-tap BK=32 exact Conv2d (BF16 x Q8).
template <int BM, int BN, int TM, int TN>
__global__ void exact_conv_bf16_q8(const uint16_t *__restrict__ x, const int8_t *__restrict__ w,
                                   Array y, size_t m, size_t n, size_t k, Window win, Affine affine,
                                   Epilogue ep, size_t groups) {
    constexpr int BK = 32;
    constexpr int A_STRIDE = BM + 4, B_STRIDE = BN + 4;
    constexpr int MR = BM / TM, NR = BN / TN, NT = MR * NR;
    constexpr int B_TOTAL_V = BN * 2, NB = (B_TOTAL_V + NT - 1) / NT;
    static_assert(NT >= BM && NT % BM == 0 && NT >= BK, "Tile constraint");
    alignas(8) __shared__ uint16_t As[2][BK][A_STRIDE];
    alignas(4) __shared__ int8_t Bs[2][BK][B_STRIDE];
    __shared__ uint32_t tap_ic[2][BK], tap_kr[2][BK], tap_kc[2][BK];

    unsigned tid = threadIdx.x;
    unsigned ty = tid / MR;
    unsigned tx = tid % MR;
    size_t tiles_m = (m + BM - 1) / BM;
    size_t tiles_n = (n + BN - 1) / BN;
    size_t g = size_t(blockIdx.x) / (tiles_m * tiles_n);
    size_t rem_b = size_t(blockIdx.x) % (tiles_m * tiles_n);
    size_t n0 = (rem_b / tiles_m) * BN;
    size_t m0 = (rem_b % tiles_m) * BM;

    unsigned u_load = tid % BM;
    unsigned v0_load = tid / BM;
    constexpr int V_STRIDE = NT / BM;
    size_t m_load = m0 + u_load;
    bool m_ok = m_load < m;
    uint32_t base_r = 0, base_c = 0;
    if (m_ok) {
        uint32_t ox, oy = win.fd_ow.divmod(uint32_t(m_load), ox);
        base_r = oy * uint32_t(win.sh) - uint32_t(win.ph);
        base_c = ox * uint32_t(win.sw) - uint32_t(win.pw);
    }
    uint32_t h = uint32_t(win.h), wd = uint32_t(win.w);
    uint32_t kh32 = uint32_t(win.kh), kw32 = uint32_t(win.kw), khkw32 = kh32 * kw32;
    uint32_t step_ic = BK / khkw32, rem0 = BK % khkw32;
    uint32_t step_kr = rem0 / kw32, step_kc = rem0 % kw32;
    size_t ic_g_off = g * (k / (win.kh * win.kw));
    const int8_t *wg = w + g * n * k;
    bool w_vec = (((uintptr_t)wg & 15) == 0) && ((k & 15) == 0);

    uint32_t t_ic = 0, t_kr = 0, t_kc = 0;
    auto advance_tap = [&]() {
        t_kc += step_kc;
        if (t_kc >= kw32) { t_kc -= kw32; t_kr++; }
        t_kr += step_kr;
        if (t_kr >= kh32) { t_kr -= kh32; t_ic++; }
        t_ic += step_ic;
    };

    size_t n_chunks = (k + BK - 1) / BK;
    if (n_chunks > 0) {
        if (tid < BK && tid < k) {
            uint32_t rem;
            t_ic = win.fd_khkw.divmod(uint32_t(tid), rem);
            t_kr = win.fd_kw.divmod(rem, t_kc);
            tap_ic[0][tid] = t_ic; tap_kr[0][tid] = t_kr; tap_kc[0][tid] = t_kc;
            if (n_chunks > 1) {
                advance_tap();
                tap_ic[1][tid] = t_ic; tap_kr[1][tid] = t_kr; tap_kc[1][tid] = t_kc;
            }
        }
        __syncthreads();
#pragma unroll
        for (int v = v0_load; v < BK; v += V_STRIDE) {
            uint16_t val = 0;
            if (m_ok && size_t(v) < k) {
                uint32_t row = base_r + tap_kr[0][v];
                uint32_t col = base_c + tap_kc[0][v];
                if (row < h && col < wd)
                    val = __ldg(x + ((ic_g_off + tap_ic[0][v]) * h + row) * wd + col);
            }
            As[0][v][u_load] = val;
        }
        if (w_vec && BK <= k) {
#pragma unroll
            for (int idx = tid; idx < B_TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    int4 v = __ldg(reinterpret_cast<const int4 *>(wg + (n0 + r) * k + c16));
                    store_i8x16_col(v, &Bs[0][c16][r], B_STRIDE);
                } else {
#pragma unroll
                    for (int c = 0; c < 16; c++) Bs[0][c16 + c][r] = 0;
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                Bs[0][c][r] = (n0 + r < n && size_t(c) < k) ? wg[(n0 + r) * k + c] : 0;
            }
        }
        __syncthreads();
    }

    float acc[TN][TM]{};
    int cur = 0;
    for (size_t ch = 0; ch < n_chunks; ch++) {
        size_t base = ch * BK;
        bool full_k = (base + BK <= k);
        bool has_next = (ch + 1 < n_chunks);
        size_t next_base = (ch + 1) * BK;
        bool pipe_w = has_next && w_vec && (next_base + BK <= k);
        int nxt = cur ^ 1;

        int4 pb[NB];
        if (pipe_w) {
#pragma unroll
            for (int it = 0; it < NB; it++) {
                int idx = tid + it * NT;
                if (idx < B_TOTAL_V) {
                    int r = idx >> 1, c16 = (idx & 1) << 4;
                    if (n0 + r < n)
                        pb[it] = __ldg(
                            reinterpret_cast<const int4 *>(wg + (n0 + r) * k + next_base + c16));
                }
            }
        }

        auto step_k = [&](int l) {
            float ar[TM], br[TN];
#pragma unroll
            for (int i = 0; i < TM; i++) ar[i] = decode(As[cur][l][tx + i * MR]);
            if constexpr (TN % 4 == 0) {
#pragma unroll
                for (int j = 0; j < TN; j += 4) {
                    int32_t v =
                        reinterpret_cast<const int32_t *>(&Bs[cur][l][ty * 4 + (j / 4) * (NR * 4)])[0];
                    unpack_i8x4(v, br[j + 0], br[j + 1], br[j + 2], br[j + 3]);
                }
            } else {
#pragma unroll
                for (int j = 0; j < TN; j++) br[j] = float(Bs[cur][l][ty + j * NR]);
            }
#pragma unroll
            for (int j = 0; j < TN; j++)
#pragma unroll
                for (int i = 0; i < TM; i++)
                    acc[j][i] = __fadd_rn(acc[j][i], __fmul_rn(ar[i], br[j]));
        };

        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) step_k(l);
        } else {
            int kend = int(k - base);
            for (int l = 0; l < kend; l++) step_k(l);
        }

        if (has_next) {
#pragma unroll
            for (int v = v0_load; v < BK; v += V_STRIDE) {
                uint16_t val = 0;
                if (m_ok && next_base + v < k) {
                    uint32_t row = base_r + tap_kr[nxt][v];
                    uint32_t col = base_c + tap_kc[nxt][v];
                    if (row < h && col < wd)
                        val = __ldg(x + ((ic_g_off + tap_ic[nxt][v]) * h + row) * wd + col);
                }
                As[nxt][v][u_load] = val;
            }
            if (pipe_w) {
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        if (n0 + r < n)
                            store_i8x16_col(pb[it], &Bs[nxt][c16][r], B_STRIDE);
                        else {
#pragma unroll
                            for (int c = 0; c < 16; c++) Bs[nxt][c16 + c][r] = 0;
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < BN * BK; idx += NT) {
                    int r = idx / BK, c = idx % BK;
                    Bs[nxt][c][r] =
                        (n0 + r < n && next_base + c < k) ? wg[(n0 + r) * k + next_base + c] : 0;
                }
            }
            if (ch + 2 < n_chunks && tid < BK) {
                advance_tap();
                tap_ic[cur][tid] = t_ic;
                tap_kr[cur][tid] = t_kr;
                tap_kc[cur][tid] = t_kc;
            }
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int j = 0; j < TN; j++) {
        size_t col =
            (TN % 4 == 0) ? (n0 + ty * 4 + (j / 4) * (NR * 4) + (j & 3)) : (n0 + ty + j * NR);
        if (col >= n) continue;
        size_t ch = g * n + col;
#pragma unroll
        for (int i = 0; i < TM; i++) {
            size_t row = m0 + tx + i * MR;
            if (row >= m) continue;
            ep.store(y, ch * m + row, affine(acc[j][i], ch), ch);
        }
    }
}

__global__ void reduce_exact_smem(Array x, Array y, size_t n, operation op, float eps,
                                  const float *__restrict__ weight,
                                  const float *__restrict__ bias) {
    extern __shared__ float smem[];
    reduce_smem_impl<false>(x, y, smem, n, op, eps, weight, bias);
}

// 100% bit-exact fused ADD(a, b) -> add_out + RMSNORM/LAYERNORM(add_out) -> norm_out.
// Safe when add_out aliases a or b (in-place ADD) and when any operand/output is RETURN.
__global__ void fused_add_reduce_exact_smem(Array a, Array b, Array add_out, Array norm_out,
                                            size_t n, operation op, float eps,
                                            const float *__restrict__ weight,
                                            const float *__restrict__ bias) {
    extern __shared__ float smem[];
    fused_add_reduce_smem_impl<false>(a, b, add_out, norm_out, smem, n, op, eps, weight, bias);
}

__global__ void reduce_exact_chunked(Array x, Array y, size_t n, operation op, float eps,
                                     const float *weight, const float *bias) {
    __shared__ float buf[1024];
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x;
    bool layer = (op == LAYERNORM);
    size_t start = row * n;

    float mean = 0.0f;
    if (op != RMSNORM) {
        float acc = 0.0f;
        for (size_t base = 0; base < n; base += 1024) {
            size_t len = (base + 1024 <= n) ? 1024 : (n - base);
            for (size_t j = lane; j < len; j += 32) buf[j] = x.read(start + base + j);
            __syncwarp();
            if (lane == 0) {
                for (size_t j = 0; j < len; j++) acc = __fadd_rn(acc, buf[j]);
            }
            __syncwarp();
        }
        if (lane == 0) mean = __fdiv_rn(acc, float(n));
        mean = __shfl_sync(0xffffffff, mean, 0);
        if (op == GLOBAL_AVG) {
            if (lane == 0) y.write(row, mean);
            return;
        }
    }

    float sum = 0.0f;
    for (size_t base = 0; base < n; base += 1024) {
        size_t len = (base + 1024 <= n) ? 1024 : (n - base);
        for (size_t j = lane; j < len; j += 32) {
            float v = x.read(start + base + j);
            if (layer) v = __fsub_rn(v, mean);
            buf[j] = v;
        }
        __syncwarp();
        if (lane == 0) {
            for (size_t j = 0; j < len; j++) {
                float v = buf[j];
                sum = __fadd_rn(sum, __fmul_rn(v, v));
            }
        }
        __syncwarp();
    }

    float rms = 0.0f, inv = 0.0f;
    if (lane == 0) {
        rms = sqrtf(__fadd_rn(__fdiv_rn(sum, float(n)), eps));
        inv = __fdiv_rn(1.0f, rms);
    }
    rms = __shfl_sync(0xffffffff, rms, 0);
    inv = __shfl_sync(0xffffffff, inv, 0);

    bool f32_div = layer && (x.type == F32);
    for (size_t j = lane; j < n; j += 32) {
        float v = x.read(start + j);
        if (layer) v = __fsub_rn(v, mean);
        v = f32_div ? __fdiv_rn(v, rms) : __fmul_rn(v, inv);
        if (weight) v = __fmul_rn(v, weight[j]);
        if (bias) v = __fadd_rn(v, bias[j]);
        y.write(start + j, v);
    }
}

// Specialized BF16/RETURN exact Attention:
// 1. Q @ K^T * scale + causal/mask -> float scores[h, t, s]
template <int BM, int BN, int BK, int TM, int TN>
__global__ void exact_attn_qk_bf16(Array q, Array k, float *__restrict__ scores, size_t t, size_t s,
                                   size_t d, size_t groups, float scale, bool causal,
                                   const uint8_t *__restrict__ mask, MaskStrides mask_st) {
    constexpr int MR = BM / TM, NR = BN / TN, NT = MR * NR;
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];

    unsigned tid = threadIdx.x;
    unsigned ty = tid / NR;
    unsigned tx = tid % NR;
    size_t tiles_n = (s + BN - 1) / BN;
    size_t tiles_m = (t + BM - 1) / BM;
    size_t head = size_t(blockIdx.x) / (tiles_m * tiles_n);
    size_t rem_b = size_t(blockIdx.x) % (tiles_m * tiles_n);
    size_t m0 = (rem_b / tiles_n) * BM;
    size_t n0 = (rem_b % tiles_n) * BN;
    size_t kv_head = head / groups;

    size_t q_off = head * t * d;
    size_t k_off = kv_head * s * d;
    const uint16_t *qh = q.type == BF16 ? (static_cast<const uint16_t *>(q.data) + q_off) : nullptr;
    const uint16_t *kh = k.type == BF16 ? (static_cast<const uint16_t *>(k.data) + k_off) : nullptr;
    bool q_vec = qh && (((uintptr_t)qh & 15) == 0) && ((d & 7) == 0);
    bool k_vec = kh && (((uintptr_t)kh & 15) == 0) && ((d & 7) == 0);

    float acc[TM][TN]{};
    for (size_t base = 0; base < d; base += BK) {
        bool full_k = (base + BK <= d);
        if (q_vec && full_k) {
            constexpr int VEC_K = BK / 8;
            constexpr int TOTAL_V = BM * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx / VEC_K, c8 = (idx % VEC_K) * 8;
                if (m0 + r < t) {
                    uint4 v = reinterpret_cast<const uint4 *>(qh + (m0 + r) * d + base + c8)[0];
                    unpack_bf16x8_col(v, &As[c8][r], BM + 4);
                } else {
#pragma unroll
                    for (int c = 0; c < 8; c++) As[c8 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                As[c][r] =
                    (m0 + r < t && base + c < d) ? q.read(q_off + (m0 + r) * d + base + c) : 0.0f;
            }
        }
        if (k_vec && full_k) {
            constexpr int VEC_K = BK / 8;
            constexpr int TOTAL_V = BN * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx / VEC_K, c8 = (idx % VEC_K) * 8;
                if (n0 + r < s) {
                    uint4 v = reinterpret_cast<const uint4 *>(kh + (n0 + r) * d + base + c8)[0];
                    unpack_bf16x8_col(v, &Bs[c8][r], BN + 4);
                } else {
#pragma unroll
                    for (int c = 0; c < 8; c++) Bs[c8 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                Bs[c][r] =
                    (n0 + r < s && base + c < d) ? k.read(k_off + (n0 + r) * d + base + c) : 0.0f;
            }
        }
        __syncthreads();

        auto step_k = [&](int l) {
            float ar[TM], br[TN];
            if constexpr (TM % 4 == 0) {
#pragma unroll
                for (int i = 0; i < TM; i += 4) {
                    float4 v = reinterpret_cast<const float4 *>(&As[l][ty * 4 + (i / 4) * (MR * 4)])[0];
                    ar[i + 0] = v.x; ar[i + 1] = v.y; ar[i + 2] = v.z; ar[i + 3] = v.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < TM; i++) ar[i] = As[l][ty + i * MR];
            }
#pragma unroll
            for (int j = 0; j < TN; j++) br[j] = Bs[l][tx + j * NR];
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++)
                    acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(ar[i], br[j]));
        };

        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) step_k(l);
        } else {
            int kend = int(d - base);
            for (int l = 0; l < kend; l++) step_k(l);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; i++) {
        size_t row =
            (TM % 4 == 0) ? (m0 + ty * 4 + (i / 4) * (MR * 4) + (i & 3)) : (m0 + ty + i * MR);
        if (row >= t) continue;
        size_t row_id = head * t + row;
#pragma unroll
        for (int j = 0; j < TN; j++) {
            size_t col = n0 + tx + j * NR;
            if (col >= s) continue;
            float z = __fmul_rn(acc[i][j], scale);
            if ((causal && col > row) || (mask && !__ldg(mask + mask_st(head, row, col))))
                z = __fadd_rn(z, -INFINITY);
            scores[row_id * s + col] = z;
        }
    }
}

// 2. Shared-memory exact softmax for BF16 LUT: writes uint16_t BF16 probs in-place into scores[row*s].
__global__ void exact_softmax_bf16(float *scores, float *inv, size_t s, const uint16_t *lut) {
    extern __shared__ float smem[];
    size_t row = blockIdx.x;
    float *a = scores + row * s;
    uint16_t *p_out = reinterpret_cast<uint16_t *>(a);
    unsigned lane = threadIdx.x;

    float peak = -INFINITY;
    for (size_t j = lane; j < s; j += 32) {
        float z = a[j];
        smem[j] = z;
        if (z > peak || isnan(z)) peak = z;
    }
    for (int d = 16; d; d >>= 1) {
        float z = __shfl_xor_sync(0xffffffff, peak, d);
        if (z > peak || isnan(z)) peak = z;
    }
    if (peak == -INFINITY) {
        if (!lane) inv[row] = -1.0f;
        return;
    }
    for (size_t j = lane; j < s; j += 32) {
        uint16_t eb = __ldg(lut + encode(__fsub_rn(smem[j], peak)));
        smem[j] = decode(eb);
        p_out[j] = eb;
    }
    __syncwarp();
    if (!lane) {
        float sum = 0.0f;
        size_t j = 0;
        for (; j + 4 <= s; j += 4) {
            float4 v = reinterpret_cast<const float4 *>(smem + j)[0];
            sum = __fadd_rn(sum, v.x);
            sum = __fadd_rn(sum, v.y);
            sum = __fadd_rn(sum, v.z);
            sum = __fadd_rn(sum, v.w);
        }
        for (; j < s; j++) sum = __fadd_rn(sum, smem[j]);
        inv[row] = __fdiv_rn(1.0f, sum);
    }
}

// 3. P(BF16 in-place at scores + row*s) @ V(BF16|RETURN) -> y
template <int BM, int BN, int BK, int TM, int TN>
__global__ void exact_attn_pv_bf16(const float *__restrict__ scores, const float *__restrict__ inv,
                                   Array v, Array y, size_t h, size_t t, size_t dv, size_t s,
                                   size_t groups, bool perm_out) {
    constexpr int MR = BM / TM, NR = BN / TN, NT = MR * NR;
    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];
    __shared__ uint8_t row_ok[BM];

    unsigned tid = threadIdx.x;
    unsigned ty = tid / NR;
    unsigned tx = tid % NR;
    size_t tiles_n = (dv + BN - 1) / BN;
    size_t tiles_m = (t + BM - 1) / BM;
    size_t head = size_t(blockIdx.x) / (tiles_m * tiles_n);
    size_t rem_b = size_t(blockIdx.x) % (tiles_m * tiles_n);
    size_t m0 = (rem_b / tiles_n) * BM;
    size_t n0 = (rem_b % tiles_n) * BN;
    size_t kv_head = head / groups;

    if (tid < BM) row_ok[tid] = (m0 + tid < t && inv[head * t + m0 + tid] >= 0.0f) ? 1 : 0;
    __syncthreads();

    size_t v_off = kv_head * s * dv;
    const uint16_t *vh = v.type == BF16 ? (static_cast<const uint16_t *>(v.data) + v_off) : nullptr;
    bool v_vec = vh && (((uintptr_t)vh & 15) == 0) && ((dv & 7) == 0) && ((n0 & 7) == 0);
    bool p_vec = (((uintptr_t)scores & 15) == 0) && ((s & 3) == 0);

    float acc[TM][TN]{};
    for (size_t base = 0; base < s; base += BK) {
        bool full_k = (base + BK <= s);
        if (p_vec && full_k) {
            constexpr int VEC_K = BK / 8, TOTAL_V = BM * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx / VEC_K, c8 = (idx % VEC_K) * 8;
                if (row_ok[r]) {
                    const uint16_t *prow =
                        reinterpret_cast<const uint16_t *>(scores + (head * t + m0 + r) * s);
                    uint4 pv = __ldg(reinterpret_cast<const uint4 *>(prow + base + c8));
                    unpack_bf16x8_col(pv, &As[c8][r], BM + 4);
                } else {
#pragma unroll
                    for (int c = 0; c < 8; c++) As[c8 + c][r] = 0.0f;
                }
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                float val = 0.0f;
                if (row_ok[r] && base + c < s) {
                    const uint16_t *prow =
                        reinterpret_cast<const uint16_t *>(scores + (head * t + m0 + r) * s);
                    val = decode(__ldg(prow + base + c));
                }
                As[c][r] = val;
            }
        }
        if (v_vec && n0 + BN <= dv) {
            constexpr int VEC_N = BN / 8, TOTAL_V = BK * VEC_N;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int c = idx / VEC_N, r8 = (idx % VEC_N) * 8;
                if (base + c < s) {
                    uint4 vv = __ldg(reinterpret_cast<const uint4 *>(vh + (base + c) * dv + n0 + r8));
                    Bs[c][r8 + 0] = __uint_as_float((vv.x & 0xffffu) << 16);
                    Bs[c][r8 + 1] = __uint_as_float(vv.x & 0xffff0000u);
                    Bs[c][r8 + 2] = __uint_as_float((vv.y & 0xffffu) << 16);
                    Bs[c][r8 + 3] = __uint_as_float(vv.y & 0xffff0000u);
                    Bs[c][r8 + 4] = __uint_as_float((vv.z & 0xffffu) << 16);
                    Bs[c][r8 + 5] = __uint_as_float(vv.z & 0xffff0000u);
                    Bs[c][r8 + 6] = __uint_as_float((vv.w & 0xffffu) << 16);
                    Bs[c][r8 + 7] = __uint_as_float(vv.w & 0xffff0000u);
                } else {
#pragma unroll
                    for (int j = 0; j < 8; j++) Bs[c][r8 + j] = 0.0f;
                }
            }
        } else {
            for (int idx = tid; idx < BK * BN; idx += NT) {
                int c = idx / BN, r = idx % BN;
                Bs[c][r] = (base + c < s && n0 + r < dv) ? v.read(v_off + (base + c) * dv + n0 + r)
                                                         : 0.0f;
            }
        }
        __syncthreads();

        auto step_k = [&](int l) {
            float ar[TM], br[TN];
            if constexpr (TM % 4 == 0) {
#pragma unroll
                for (int i = 0; i < TM; i += 4) {
                    float4 v4 = reinterpret_cast<const float4 *>(&As[l][ty * 4 + (i / 4) * (MR * 4)])[0];
                    ar[i + 0] = v4.x; ar[i + 1] = v4.y; ar[i + 2] = v4.z; ar[i + 3] = v4.w;
                }
            } else {
#pragma unroll
                for (int i = 0; i < TM; i++) ar[i] = As[l][ty + i * MR];
            }
#pragma unroll
            for (int j = 0; j < TN; j++) br[j] = Bs[l][tx + j * NR];
#pragma unroll
            for (int i = 0; i < TM; i++)
#pragma unroll
                for (int j = 0; j < TN; j++)
                    acc[i][j] = __fadd_rn(acc[i][j], __fmul_rn(ar[i], br[j]));
        };

        if (full_k) {
#pragma unroll 4
            for (int l = 0; l < BK; l++) step_k(l);
        } else {
            int kend = int(s - base);
            for (int l = 0; l < kend; l++) step_k(l);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < TM; i++) {
        size_t row =
            (TM % 4 == 0) ? (m0 + ty * 4 + (i / 4) * (MR * 4) + (i & 3)) : (m0 + ty + i * MR);
        if (row >= t) continue;
        size_t row_id = head * t + row;
        size_t out_row = perm_out ? (row * h + head) : row_id;
        float inv_r = inv[row_id];
#pragma unroll
        for (int j = 0; j < TN; j++) {
            size_t col = n0 + tx + j * NR;
            if (col >= dv) continue;
            float z = (inv_r < 0.0f) ? 0.0f : __fmul_rn(acc[i][j], inv_r);
            y.write(out_row * dv + col, z);
        }
    }
}

void exact_attention_impl(const Call &c, bool perm_out) {
    const tensor &q = c.arg(0), &k = c.arg(1), &v = c.arg(2);
    size_t h = q.dim[1], t = q.dim[2], s = k.dim[2], d = q.dim[3], dv = v.dim[3];
    if (is_bf16_backed(q.type) && is_bf16_backed(k.type) && is_bf16_backed(v.type) && c.lut &&
        s <= 2048) {
        tensor scores = q;
        scores.data = c.scratch;
        scores.type = F32;
        scores.dim[3] = s;
        scores.count = h * t * s;
        auto a = static_cast<float *>(scores.data), inv = a + scores.count;
        auto bits = c.s.n == 4 ? static_cast<uint8_t *>(c.arg(3).data) : nullptr;
        MaskStrides mstrides = c.s.n == 4 ? MaskStrides(c.arg(3)) : MaskStrides();

        size_t g_qk_lg = h * ((t + 63) / 64) * ((s + 63) / 64);
        size_t g_qk_med = h * ((t + 31) / 32) * ((s + 63) / 64);
        if (g_qk_lg >= 164 && t >= 128 && s >= 128 && g_qk_lg <= INT32_MAX) {
            exact_attn_qk_bf16<64, 64, 32, 8, 4><<<unsigned(g_qk_lg), 128, 0, c.stream>>>(
                q, k, a, t, s, d, c.s.groups, c.s.scale, c.s.causal, bits, mstrides);
        } else if (g_qk_med >= 80 && g_qk_med <= INT32_MAX) {
            exact_attn_qk_bf16<32, 64, 32, 4, 4><<<unsigned(g_qk_med), 128, 0, c.stream>>>(
                q, k, a, t, s, d, c.s.groups, c.s.scale, c.s.causal, bits, mstrides);
        } else {
            size_t g_qk_sm = h * ((t + 15) / 16) * ((s + 31) / 32);
            if (g_qk_sm > INT32_MAX) throw cudaErrorInvalidConfiguration;
            exact_attn_qk_bf16<16, 32, 32, 2, 4><<<unsigned(g_qk_sm), 64, 0, c.stream>>>(
                q, k, a, t, s, d, c.s.groups, c.s.scale, c.s.causal, bits, mstrides);
        }

        exact_softmax_bf16<<<unsigned(h * t), 32, s * sizeof(float), c.stream>>>(a, inv, s, c.lut);

        size_t g_pv_lg = h * ((t + 63) / 64) * ((dv + 63) / 64);
        size_t g_pv_med = h * ((t + 31) / 32) * ((dv + 63) / 64);
        size_t g_pv_sm = h * ((t + 15) / 16) * ((dv + 31) / 32);
        if (g_pv_lg >= 164 && t >= 128 && g_pv_lg <= INT32_MAX) {
            exact_attn_pv_bf16<64, 64, 32, 8, 4><<<unsigned(g_pv_lg), 128, 0, c.stream>>>(
                a, inv, v, c.y, h, t, dv, s, c.s.groups, perm_out);
        } else if (g_pv_med >= 80 && g_pv_med <= INT32_MAX) {
            exact_attn_pv_bf16<32, 64, 32, 4, 4><<<unsigned(g_pv_med), 128, 0, c.stream>>>(
                a, inv, v, c.y, h, t, dv, s, c.s.groups, perm_out);
        } else if (g_pv_sm >= 160 && g_pv_sm <= INT32_MAX) {
            exact_attn_pv_bf16<16, 32, 32, 2, 4><<<unsigned(g_pv_sm), 64, 0, c.stream>>>(
                a, inv, v, c.y, h, t, dv, s, c.s.groups, perm_out);
        } else {
            size_t g_pv_xs = h * ((t + 15) / 16) * ((dv + 15) / 16);
            if (g_pv_xs > INT32_MAX) throw cudaErrorInvalidConfiguration;
            exact_attn_pv_bf16<16, 16, 32, 2, 2><<<unsigned(g_pv_xs), 64, 0, c.stream>>>(
                a, inv, v, c.y, h, t, dv, s, c.s.groups, perm_out);
        }
        return;
    }
    attention_generic<false>(c);
}

template <bool IsQ4>
bool dispatch_exact_linear_bf16(const Call &c, const tensor &x, const tensor &w, const tensor &y,
                                size_t m, size_t n, size_t k) {
    const auto *xp = static_cast<const uint16_t *>(x.data);
    ExactWeight ew{w.data, w.scale, w.q4_scale, static_cast<const float *>(c.s.bias.data)};
    UnaryEpilogue uep = c.ep.unary();
    if (m == 1) {
        size_t grid = (n + 31) / 32;
        if (grid > INT32_MAX) throw cudaErrorInvalidConfiguration;
        exact_gemv_bf16<IsQ4><<<unsigned(grid), 32, 0, c.stream>>>(xp, ew, y, n, k, uep);
        return true;
    }
    size_t g_lg = ((m + 63) / 64) * ((n + 127) / 128);
    size_t g_64 = ((m + 63) / 64) * ((n + 63) / 64);
    size_t g_med = ((m + 31) / 32) * ((n + 63) / 64);
    if (g_lg >= 164 && g_lg <= INT32_MAX) {
        exact_gemm_bf16<IsQ4, 64, 128, 4, 8>
            <<<unsigned(g_lg), 256, 0, c.stream>>>(xp, ew, y, m, n, k, uep);
        return true;
    }
    if (g_64 >= 80 && g_64 <= INT32_MAX) {
        exact_gemm_bf16<IsQ4, 64, 64, 8, 4>
            <<<unsigned(g_64), 128, 0, c.stream>>>(xp, ew, y, m, n, k, uep);
        return true;
    }
    if (g_med >= 80 && g_med <= INT32_MAX) {
        exact_gemm_bf16<IsQ4, 32, 64, 4, 4>
            <<<unsigned(g_med), 128, 0, c.stream>>>(xp, ew, y, m, n, k, uep);
        return true;
    }
    size_t g_w8x16 = ((m + 7) / 8) * ((n + 15) / 16);
    if (g_w8x16 >= 240 && g_w8x16 <= INT32_MAX) {
        exact_gemm_warp_bf16<IsQ4, 8, 16, 2, 2>
            <<<unsigned(g_w8x16), 32, 0, c.stream>>>(xp, ew, y, m, n, k, uep);
        return true;
    }
    size_t g_w4x8 = ((m + 3) / 4) * ((n + 7) / 8);
    if (g_w4x8 >= 200 && g_w4x8 <= INT32_MAX) {
        exact_gemm_warp4x8_bf16<IsQ4>
            <<<unsigned(g_w4x8), 32, 0, c.stream>>>(xp, ew, y, m, n, k, uep);
        return true;
    }
    size_t g_w4 = ((m + 3) / 4) * ((n + 15) / 16);
    if (g_w4 <= INT32_MAX) {
        exact_gemm_warp_bf16<IsQ4, 4, 16, 1, 2>
            <<<unsigned(g_w4), 32, 0, c.stream>>>(xp, ew, y, m, n, k, uep);
        return true;
    }
    return false;
}

void exact_math_ops(const Call &c) {
    const step &s = c.s;
    const tensor &x = c.arg(0), &y = c.y, &w = s.weight;
    if (s.op == LINEAR) {
        size_t n = w.dim[0], k = w.dim[1], m = y.count / n;
        if (w.type == Q4) {
            if (x.type == BF16 && k > 0 && dispatch_exact_linear_bf16<true>(c, x, w, y, m, n, k))
                return;
            launch_linear_q4_generic<false>(c, x, w, y, m, n, k);
            return;
        }
        if (x.type == BF16 && w.type == Q8 && dispatch_exact_linear_bf16<false>(c, x, w, y, m, n, k))
            return;
        product_generic<false, Dense>(c, x, w, y, m, n, k);
    } else if (s.op == CONV) {
        size_t m = y.dim[2] * y.dim[3], n = w.dim[0] / s.groups, k = w.count / w.dim[0];
        Window win(c);
        if (x.type == BF16 && w.type == Q8) {
            const auto *xp = static_cast<const uint16_t *>(x.data);
            const auto *wp = static_cast<const int8_t *>(w.data);
            Affine aff(s);
            if (s.groups == 1 && win.is_1x1_direct(s)) {
                size_t g_med = ((m + 31) / 32) * ((n + 63) / 64);
                size_t g_sm = ((m + 15) / 16) * ((n + 31) / 32);
                if (g_med >= 80 && g_med <= INT32_MAX) {
                    exact_conv1x1_bf16_q8<32, 64, 4, 4>
                        <<<unsigned(g_med), 128, 0, c.stream>>>(xp, wp, y, m, n, k, aff, c.ep);
                    return;
                }
                if (g_sm >= 80 && g_sm <= INT32_MAX) {
                    exact_conv1x1_bf16_q8<16, 32, 2, 4>
                        <<<unsigned(g_sm), 64, 0, c.stream>>>(xp, wp, y, m, n, k, aff, c.ep);
                    return;
                }
                size_t g_xs = ((m + 15) / 16) * ((n + 15) / 16);
                if (g_xs <= INT32_MAX) {
                    exact_conv1x1_bf16_q8<16, 16, 2, 2>
                        <<<unsigned(g_xs), 64, 0, c.stream>>>(xp, wp, y, m, n, k, aff, c.ep);
                    return;
                }
            }
            if (win.fast32 && k <= 0x7fffffffULL) {
                size_t g_lg = ((m + 63) / 64) * ((n + 63) / 64) * s.groups;
                size_t g_med = ((m + 31) / 32) * ((n + 63) / 64) * s.groups;
                size_t g_sm = ((m + 31) / 32) * ((n + 31) / 32) * s.groups;
                if (g_lg >= 164 && g_lg <= INT32_MAX) {
                    exact_conv_bf16_q8<64, 64, 4, 8><<<unsigned(g_lg), 128, 0, c.stream>>>(
                        xp, wp, y, m, n, k, win, aff, c.ep, s.groups);
                    return;
                }
                if (g_med >= 72 && g_med <= INT32_MAX) {
                    exact_conv_bf16_q8<32, 64, 4, 4><<<unsigned(g_med), 128, 0, c.stream>>>(
                        xp, wp, y, m, n, k, win, aff, c.ep, s.groups);
                    return;
                }
                if (g_sm <= INT32_MAX) {
                    exact_conv_bf16_q8<32, 32, 4, 4><<<unsigned(g_sm), 64, 0, c.stream>>>(
                        xp, wp, y, m, n, k, win, aff, c.ep, s.groups);
                    return;
                }
            }
        }
        product_generic<false, Image>(c, x, w, y, m, n, k, s.groups);
    } else if (s.op == DEPTHWISE || s.op == POOL) {
        launch_windows<false>(c);
    } else if (s.op == ATTENTION) {
        exact_attention_impl(c, false);
    } else {
        size_t n = s.op == GLOBAL_AVG ? x.dim[2] * x.dim[3] : x.dim[x.rank - 1];
        size_t rows = x.count / n;
        if (rows > INT32_MAX) throw cudaErrorInvalidConfiguration;
        if (n <= 4096) {
            reduce_exact_smem<<<unsigned(rows), 32, n * sizeof(float), c.stream>>>(
                x, y, n, s.op, s.eps, static_cast<float *>(w.data),
                static_cast<float *>(s.bias.data));
        } else {
            reduce_exact_chunked<<<unsigned(rows), 32, 0, c.stream>>>(
                x, y, n, s.op, s.eps, static_cast<float *>(w.data),
                static_cast<float *>(s.bias.data));
        }
    }
}

// 100% bit-exact fused Permute(0,2,1,3) + RoPE (supports BF16 & RETURN inputs/output!).
__global__ void fused_perm_rope_bf16(Array x, Array cos_p, Array sin_p, Array y, uint32_t H,
                                     uint32_t T, uint32_t D, FastDiv fd_D, FastDiv fd_T) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = H * T * D;
    if (idx >= total) return;
    uint32_t c, row = fd_D.divmod(idx, c);
    uint32_t t, h = fd_T.divmod(row, t);
    uint32_t half = D >> 1;
    size_t in_base = (size_t(t) * H + h) * D;
    uint16_t xb = read_bf16_bits(x, in_base + c);
    uint16_t xpair = (c < half) ? bf16_neg(read_bf16_bits(x, in_base + c + half))
                                : read_bf16_bits(x, in_base + c - half);
    uint16_t cb = read_bf16_bits(cos_p, size_t(t) * D + c);
    uint16_t sb = read_bf16_bits(sin_p, size_t(t) * D + c);
    uint16_t m1 = encode(__fmul_rn(decode(xb), decode(cb)));
    uint16_t m2 = encode(__fmul_rn(decode(xpair), decode(sb)));
    y.write(idx, __fadd_rn(decode(m1), decode(m2)));
}

// 100% bit-exact fused SwiGLU: silu(gate) * up (4 BF16s per thread when aligned!).
__global__ void fused_silu_mul_bf16_vec4(const uint16_t *gate, const uint16_t *up, uint16_t *y,
                                         size_t n, const uint16_t *__restrict__ lut) {
    size_t i4 = index1d();
    size_t base = i4 * 4;
    if (base + 4 <= n) {
        uint2 vg = reinterpret_cast<const uint2 *>(gate)[i4];
        uint2 vu = reinterpret_cast<const uint2 *>(up)[i4];
        auto f = [&](uint16_t gb, uint16_t ub) -> uint16_t {
            uint16_t sb = __ldg(lut + gb);
            return encode(__fmul_rn(decode(sb), decode(ub)));
        };
        uint16_t r0 = f(vg.x & 0xffffu, vu.x & 0xffffu);
        uint16_t r1 = f(vg.x >> 16, vu.x >> 16);
        uint16_t r2 = f(vg.y & 0xffffu, vu.y & 0xffffu);
        uint16_t r3 = f(vg.y >> 16, vu.y >> 16);
        reinterpret_cast<uint2 *>(y)[i4] = uint2{pack_bf16x2(r0, r1), pack_bf16x2(r2, r3)};
    } else {
        for (size_t i = base; i < n; i++) {
            uint16_t sb = __ldg(lut + gate[i]);
            y[i] = encode(__fmul_rn(decode(sb), decode(up[i])));
        }
    }
}

__global__ void fused_silu_mul_bf16_scalar(const uint16_t *gate, const uint16_t *up, uint16_t *y,
                                           size_t n, const uint16_t *__restrict__ lut) {
    size_t i = index1d();
    if (i >= n) return;
    uint16_t sb = __ldg(lut + gate[i]);
    y[i] = encode(__fmul_rn(decode(sb), decode(up[i])));
}
} // namespace

void launch_fused_perm_rope(cudaStream_t stream, const tensor &x, const tensor &cos_t,
                            const tensor &sin_t, const tensor &y) {
    uint32_t T = uint32_t(x.dim[1]), H = uint32_t(x.dim[2]), D = uint32_t(x.dim[3]);
    uint32_t total = H * T * D;
    fused_perm_rope_bf16<<<blocks(total), 256, 0, stream>>>(x, cos_t, sin_t, y, H, T, D,
                                                            FastDiv(D), FastDiv(T));
}

void launch_fused_silu_mul(cudaStream_t stream, const tensor &gate, const tensor &up,
                           const tensor &y, const uint16_t *silu_lut) {
    if (!y.count) return;
    if ((((uintptr_t)gate.data & 7) == 0) && (((uintptr_t)up.data & 7) == 0) &&
        (((uintptr_t)y.data & 7) == 0)) {
        size_t n4 = (y.count + 3) / 4;
        fused_silu_mul_bf16_vec4<<<blocks(n4), 256, 0, stream>>>(
            static_cast<const uint16_t *>(gate.data), static_cast<const uint16_t *>(up.data),
            static_cast<uint16_t *>(y.data), y.count, silu_lut);
    } else {
        fused_silu_mul_bf16_scalar<<<blocks(y.count), 256, 0, stream>>>(
            static_cast<const uint16_t *>(gate.data), static_cast<const uint16_t *>(up.data),
            static_cast<uint16_t *>(y.data), y.count, silu_lut);
    }
}

void launch_fused_add_norm_exact(cudaStream_t stream, const tensor &a, const tensor &b,
                                 const tensor &add_out, const tensor &norm_out,
                                 const step &norm_s) {
    if (!norm_out.count) return;
    size_t n = norm_out.dim[norm_out.rank - 1];
    size_t rows = norm_out.count / n;
    if (rows > INT32_MAX) throw cudaErrorInvalidConfiguration;
    fused_add_reduce_exact_smem<<<unsigned(rows), 32, n * sizeof(float), stream>>>(
        a, b, add_out, norm_out, n, norm_s.op, norm_s.eps,
        static_cast<const float *>(norm_s.weight.data),
        static_cast<const float *>(norm_s.bias.data));
}

void launch_fused_attn_perm_exact(const Call &c) { exact_attention_impl(c, true); }

void convert(cudaStream_t stream, const tensor &t, void *io, bool input) {
    if (!t.count) return;
    if (t.type == BF16 || t.type == RETURN)
        convert_float<<<blocks(t.count), 256, 0, stream>>>(t, static_cast<float *>(io), t.count,
                                                           input);
    else
        copy(input ? t.data : io, input ? io : t.data, t.count * width(t.type), stream);
}

void launch_exact(const Call &c) {
    const step &s = c.s;
    const tensor &x = c.arg(0), &y = c.y;
    if (s.op == GATHER || s.op == UPDATE) return indexed(c);
    if (!y.count) return;
    if (s.op >= LINEAR) return exact_math_ops(c);
    auto stream = c.stream;
    if (s.op == RESHAPE) {
        convert(stream, y, x.data, true);
    } else if (s.op == PERMUTE) {
        size_t w = width(y.type);
        if (x.type == y.type && y.rank == 4 && s.axes[0] == 0 && s.axes[1] == 2 && s.axes[2] == 1 &&
            s.axes[3] == 3 && x.dim[0] == 1 && ((y.dim[3] * w) & 15) == 0 &&
            (((uintptr_t)x.data & 15) == 0) && (((uintptr_t)y.data & 15) == 0) &&
            (y.count * w / 16) <= 0x7fffffffULL) {
            uint32_t A = uint32_t(x.dim[1]), B = uint32_t(x.dim[2]), C4 = uint32_t(y.dim[3] * w / 16);
            uint32_t total = A * B * C4;
            permute_0213_u4<<<blocks(total), 256, 0, stream>>>(
                static_cast<const uint4 *>(x.data), static_cast<uint4 *>(y.data), A, B, C4,
                FastDiv(C4), FastDiv(A));
            return;
        }
        if (x.type == y.type && y.rank >= 2 && s.axes[y.rank - 1] == x.rank - 1 &&
            ((y.dim[y.rank - 1] * w) & 15) == 0 && (((uintptr_t)x.data & 15) == 0) &&
            (((uintptr_t)y.data & 15) == 0) && (y.count * w / 16) <= 0x7fffffffULL) {
            tensor ox = x, oy = y;
            ox.rank--;
            oy.rank--;
            size_t inner_el = y.dim[y.rank - 1];
            ox.count /= inner_el;
            oy.count /= inner_el;
            uint32_t inner4 = uint32_t(inner_el * w / 16);
            size_t n4 = y.count * w / 16;
            permute_u4<<<blocks(n4), 256, 0, stream>>>(
                static_cast<const uint4 *>(x.data), static_cast<uint4 *>(y.data), n4, inner4,
                FastDiv(inner4), Map(ox, oy, s.axes));
            return;
        }
        permute<<<blocks(y.count), 256, 0, stream>>>(x, y, y.count, Map(x, y, s.axes));
    } else if (s.op == SLICE) {
        size_t n = velta_inner_stride(&x, s.axis),
               span = n * (x.rank == y.rank ? y.dim[s.axis] : 1);
        size_t src_stride = n * x.dim[s.axis], start = n * s.start;
        size_t w = width(y.type);
        if (x.type == y.type && ((span * w) & 15) == 0 && ((src_stride * w) & 15) == 0 &&
            ((start * w) & 15) == 0 && (((uintptr_t)x.data & 15) == 0) &&
            (((uintptr_t)y.data & 15) == 0) && (y.count * w / 16) <= 0x7fffffffULL) {
            uint32_t n4 = uint32_t(y.count * w / 16);
            uint32_t span4 = uint32_t(span * w / 16);
            move_rows_u4<<<blocks(n4), 256, 0, stream>>>(
                static_cast<const uint4 *>(x.data), static_cast<uint4 *>(y.data), n4,
                uint32_t(src_stride * w / 16), span4, uint32_t(start * w / 16), 0, FastDiv(span4));
            return;
        }
        bool fast32 = y.count <= 0x7fffffffULL && span > 0 && span <= 0x7fffffffULL;
        move_rows<<<blocks(y.count), 256, 0, stream>>>(
            x, y, y.count, span, src_stride, span, start, 0,
            fast32 ? FastDiv(uint32_t(span)) : FastDiv(), fast32);
    } else if (s.op == CONCAT) {
        size_t n = velta_inner_stride(&y, s.axis);
        if (s.n == 2) {
            const tensor &a = c.arg(0), &b = c.arg(1);
            size_t span_a = n * a.dim[s.axis], span_b = n * b.dim[s.axis];
            size_t dst_stride = n * y.dim[s.axis];
            size_t w = width(y.type);
            if (a.type == y.type && b.type == y.type && ((span_a * w) & 15) == 0 &&
                ((span_b * w) & 15) == 0 && (((uintptr_t)a.data & 15) == 0) &&
                (((uintptr_t)b.data & 15) == 0) && (((uintptr_t)y.data & 15) == 0) &&
                (y.count * w / 16) <= 0x7fffffffULL) {
                uint32_t total4 = uint32_t(y.count * w / 16);
                uint32_t sa4 = uint32_t(span_a * w / 16), sb4 = uint32_t(span_b * w / 16);
                concat2_u4<<<blocks(total4), 256, 0, stream>>>(
                    static_cast<const uint4 *>(a.data), static_cast<const uint4 *>(b.data),
                    static_cast<uint4 *>(y.data), total4, sa4, sb4, FastDiv(sa4 + sb4));
                return;
            }
            bool fast32 = y.count <= 0x7fffffffULL && dst_stride > 0 && dst_stride <= 0x7fffffffULL;
            concat2_generic<<<blocks(y.count), 256, 0, stream>>>(
                a, b, y, y.count, span_a, span_b, dst_stride,
                fast32 ? FastDiv(uint32_t(dst_stride)) : FastDiv(), fast32);
            return;
        }
        size_t pos = 0;
        for (size_t j = 0; j < s.n; j++) {
            const tensor &a = c.arg(j);
            size_t span = n * a.dim[s.axis];
            if (a.count) {
                bool fast32 = a.count <= 0x7fffffffULL && span > 0 && span <= 0x7fffffffULL;
                move_rows<<<blocks(a.count), 256, 0, stream>>>(
                    a, y, a.count, span, span, n * y.dim[s.axis], 0, pos,
                    fast32 ? FastDiv(uint32_t(span)) : FastDiv(), fast32);
            }
            pos += span;
        }
    } else {
        if (x.type == BF16 && y.type == BF16 && (((uintptr_t)x.data & 7) == 0) &&
            (((uintptr_t)y.data & 7) == 0)) {
            size_t n4 = (y.count + 3) / 4;
            if (s.op == RELU) {
                element_bf16_unary_vec4<0><<<blocks(n4), 256, 0, stream>>>(
                    static_cast<const uint16_t *>(x.data), static_cast<uint16_t *>(y.data), y.count,
                    nullptr);
                return;
            }
            if (s.op == RELU6) {
                element_bf16_unary_vec4<1><<<blocks(n4), 256, 0, stream>>>(
                    static_cast<const uint16_t *>(x.data), static_cast<uint16_t *>(y.data), y.count,
                    nullptr);
                return;
            }
            if (s.op == NEG) {
                element_bf16_unary_vec4<2><<<blocks(n4), 256, 0, stream>>>(
                    static_cast<const uint16_t *>(x.data), static_cast<uint16_t *>(y.data), y.count,
                    nullptr);
                return;
            }
            if (c.lut) {
                element_bf16_unary_vec4<3><<<blocks(n4), 256, 0, stream>>>(
                    static_cast<const uint16_t *>(x.data), static_cast<uint16_t *>(y.data), y.count,
                    c.lut);
                return;
            }
            if ((s.op == ADD || s.op == MUL) && c.arg(1).type == BF16 &&
                x.count == y.count && c.arg(1).count == y.count &&
                (((uintptr_t)c.arg(1).data & 7) == 0)) {
                if (s.op == ADD)
                    element_bf16_bin_vec4<true><<<blocks(n4), 256, 0, stream>>>(
                        static_cast<const uint16_t *>(x.data),
                        static_cast<const uint16_t *>(c.arg(1).data),
                        static_cast<uint16_t *>(y.data), y.count, c.ep);
                else
                    element_bf16_bin_vec4<false><<<blocks(n4), 256, 0, stream>>>(
                        static_cast<const uint16_t *>(x.data),
                        static_cast<const uint16_t *>(c.arg(1).data),
                        static_cast<uint16_t *>(y.data), y.count, Epilogue{});
                return;
            }
        }
        const tensor &b = s.n == 2 ? c.arg(1) : x;
        element<<<blocks(y.count), 256, 0, stream>>>(s.op, x, b, y, y.count, Map(x, y), Map(b, y),
                                                     c.lut, c.ep);
    }
}
