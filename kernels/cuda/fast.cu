#include "math.cuh"
#include <cuda_bf16.h>

namespace {
// ============================================================================
// Ampere (sm_86 / sm_87) BF16 Tensor Core & bit-exact int8/int4 unpack primitives
// ============================================================================
__device__ __forceinline__ uint32_t smem_u32addr(const void *ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

// 4-line bit-exact int8x2 -> bf16x2 (0-bit error over all [-128, 127], C4).
__device__ __forceinline__ uint32_t i8x2_to_bf16x2_fast(uint32_t pair) {
    uint32_t u = (pair & 0x007f007fu) | 0x43004300u;
    uint32_t bias = (pair & 0x00800080u) | 0x43004300u;
    __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162 *>(&u),
                               *reinterpret_cast<const __nv_bfloat162 *>(&bias));
    return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ uint16_t i8_to_bf16(int8_t a) {
    return uint16_t(__float_as_uint(float(a)) >> 16);
}

__device__ __forceinline__ uint16_t i4_to_bf16(const uint8_t *row, size_t k) {
    return uint16_t(__float_as_uint(unpack_i4_at(row, k)) >> 16);
}

// Bit-mask Q4 nibble pair -> bf16x2 ([-8, 7] via (nib & 0xF) | 0x4300 minus 0x4308, C8).
__device__ __forceinline__ uint32_t i4x2_to_bf16x2(uint32_t pair_xor8) {
    uint32_t u = (pair_xor8 & 0x000f000fu) | 0x43004300u;
    const uint32_t bias_u = 0x43084308u; // bf16(136.0) x 2
    __nv_bfloat162 v = __hsub2(*reinterpret_cast<const __nv_bfloat162 *>(&u),
                               *reinterpret_cast<const __nv_bfloat162 *>(&bias_u));
    return *reinterpret_cast<const uint32_t *>(&v);
}

__device__ __forceinline__ uint4 unpack_i4x8_bf16(uint32_t w) {
    uint32_t x = w ^ 0x88888888u;
    uint32_t hi = x >> 4;
    uint4 out;
    out.x = i4x2_to_bf16x2(__byte_perm(x, hi, 0x0400));
    out.y = i4x2_to_bf16x2(__byte_perm(x, hi, 0x0501));
    out.z = i4x2_to_bf16x2(__byte_perm(x, hi, 0x0602));
    out.w = i4x2_to_bf16x2(__byte_perm(x, hi, 0x0703));
    return out;
}

__device__ __forceinline__ void store_i4x16_as_bf16(uint16_t *dst, uint2 v) {
    uint4 *d = reinterpret_cast<uint4 *>(dst);
    d[0] = unpack_i4x8_bf16(v.x);
    d[1] = unpack_i4x8_bf16(v.y);
}

__device__ __forceinline__ void store_i8x16_as_bf16(uint16_t *dst, int4 v) {
    uint4 out;
    out.x = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.x), 0, 0x4140));
    out.y = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.x), 0, 0x4342));
    out.z = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.y), 0, 0x4140));
    out.w = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.y), 0, 0x4342));
    reinterpret_cast<uint4 *>(dst)[0] = out;
    out.x = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.z), 0, 0x4140));
    out.y = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.z), 0, 0x4342));
    out.z = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.w), 0, 0x4140));
    out.w = i8x2_to_bf16x2_fast(__byte_perm(uint32_t(v.w), 0, 0x4342));
    reinterpret_cast<uint4 *>(dst)[1] = out;
}

__device__ __forceinline__ void cp_async_cg_16(void *smem_ptr, const void *gmem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(addr), "l"(gmem_ptr));
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3,
                                            const void *smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t &r0, uint32_t &r1, uint32_t &r2,
                                                  uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = smem_u32addr(smem_ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float &d0, float &d1, float &d2, float &d3,
                                                  uint32_t a0, uint32_t a1, uint32_t a2,
                                                  uint32_t a3, uint32_t b0, uint32_t b1, float c0,
                                                  float c1, float c2, float c3) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c0), "f"(c1), "f"(c2),
                   "f"(c3));
}

__device__ __forceinline__ float dot_bf16x8(uint4 xv, const float *wf, float s) {
    s = __fmaf_rn(__uint_as_float((xv.x & 0xffffu) << 16), wf[0], s);
    s = __fmaf_rn(__uint_as_float(xv.x & 0xffff0000u), wf[1], s);
    s = __fmaf_rn(__uint_as_float((xv.y & 0xffffu) << 16), wf[2], s);
    s = __fmaf_rn(__uint_as_float(xv.y & 0xffff0000u), wf[3], s);
    s = __fmaf_rn(__uint_as_float((xv.z & 0xffffu) << 16), wf[4], s);
    s = __fmaf_rn(__uint_as_float(xv.z & 0xffff0000u), wf[5], s);
    s = __fmaf_rn(__uint_as_float((xv.w & 0xffffu) << 16), wf[6], s);
    s = __fmaf_rn(__uint_as_float(xv.w & 0xffff0000u), wf[7], s);
    return s;
}

template <int BM, int BN, int WM, int WN, int STRIDE, int MMA_M, int MMA_N>
__device__ __forceinline__ void mma_tile_bk32(const uint16_t (&As)[BM][STRIDE],
                                              const uint16_t (&Bs)[BN][STRIDE],
                                              float (&acc)[MMA_M][MMA_N][4], unsigned wm,
                                              unsigned wn, unsigned lane, bool reset = false) {
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
#pragma unroll
    for (int ks = 0; ks < 2; ks++) {
        int k0 = ks * 16;
        bool z = reset && (ks == 0);
        uint32_t ra[MMA_M][4];
#pragma unroll
        for (int mi = 0; mi < MMA_M; mi++) {
            int r = wm * WARP_M + mi * 16 + (lane & 15);
            int c = k0 + ((lane >> 4) << 3);
            ldmatrix_x4(ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], &As[r][c]);
        }
#pragma unroll
        for (int nj = 0; nj < MMA_N; nj += 2) {
            int r = wn * WARP_N + nj * 8 + (lane & 15);
            int c = k0 + ((lane >> 4) << 3);
            uint32_t b00, b10, b01, b11;
            ldmatrix_x4(b00, b10, b01, b11, &Bs[r][c]);
#pragma unroll
            for (int mi = 0; mi < MMA_M; mi++) {
                float c00 = z ? 0.0f : acc[mi][nj][0];
                float c01 = z ? 0.0f : acc[mi][nj][1];
                float c02 = z ? 0.0f : acc[mi][nj][2];
                float c03 = z ? 0.0f : acc[mi][nj][3];
                float c10 = z ? 0.0f : acc[mi][nj + 1][0];
                float c11 = z ? 0.0f : acc[mi][nj + 1][1];
                float c12 = z ? 0.0f : acc[mi][nj + 1][2];
                float c13 = z ? 0.0f : acc[mi][nj + 1][3];
                mma_m16n8k16_bf16(acc[mi][nj][0], acc[mi][nj][1], acc[mi][nj][2], acc[mi][nj][3],
                                  ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3], b00, b01, c00, c01,
                                  c02, c03);
                mma_m16n8k16_bf16(acc[mi][nj + 1][0], acc[mi][nj + 1][1], acc[mi][nj + 1][2],
                                  acc[mi][nj + 1][3], ra[mi][0], ra[mi][1], ra[mi][2], ra[mi][3],
                                  b10, b11, c10, c11, c12, c13);
            }
        }
    }
}

// ============================================================================
// Vectorized Warp-Cooperative GEMV / Small-M (M <= 8) for BF16 x (Q8 | Q4)
// ============================================================================
__global__ void gemv_generic(Array x, Array w, Array y, size_t n, size_t k, Affine affine,
                             UnaryEpilogue ep) {
    size_t col = size_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (col >= n) return;
    unsigned lane = threadIdx.x % 32;
    float sum = 0;
    for (size_t j = lane; j < k; j += 32) sum = mac<true>(x.read(j), w.read(col * k + j), sum);
    sum = warp_sum(sum);
    if (!lane) ep.store(y, col, affine(sum, col));
}

__global__ void gemv_bf16_q8_vec(const uint16_t *__restrict__ x, const int8_t *__restrict__ w,
                                 Array y, size_t m, size_t n, size_t k, Affine affine,
                                 UnaryEpilogue ep) {
    size_t col = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (col >= n) return;
    unsigned lane = threadIdx.x & 31;
    const int8_t *wrow = w + col * k;
    bool vec16 = (((uintptr_t)x & 15) == 0) && (((uintptr_t)wrow & 15) == 0) && ((k & 15) == 0);

    float acc[8]{};
    if (vec16) {
        size_t k16 = k >> 4;
        const int4 *w4 = reinterpret_cast<const int4 *>(wrow);
        for (size_t j = lane; j < k16; j += 32) {
            int4 wv = __ldg(w4 + j);
            float wf[16];
            unpack_i8x16_col(wv, wf, 1);
            for (size_t r = 0; r < m; r++) {
                const uint4 *x4 = reinterpret_cast<const uint4 *>(x + r * k + (j << 4));
                acc[r] = dot_bf16x8(x4[1], wf + 8, dot_bf16x8(x4[0], wf, acc[r]));
            }
        }
    } else {
        for (size_t j = lane; j < k; j += 32) {
            float wv = float(wrow[j]);
            for (size_t r = 0; r < m; r++) acc[r] = __fmaf_rn(decode(x[r * k + j]), wv, acc[r]);
        }
    }
    for (size_t r = 0; r < m; r++) {
        float s = warp_sum(acc[r]);
        if (!lane) ep.store(y, r * n + col, affine(s, col));
    }
}

__global__ void gemv_bf16_q4_vec(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w,
                                 const uint16_t *__restrict__ q4_scale, Array y,
                                 const float *__restrict__ bias, UnaryEpilogue ep, size_t m,
                                 size_t n, size_t k) {
    size_t col = size_t(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (col >= n) return;
    unsigned lane = threadIdx.x & 31;
    size_t stride = dev_q4_stride(k);
    size_t n_groups = dev_q4_groups(k);
    const uint8_t *wrow = w + col * stride;
    const uint16_t *srow = q4_scale + col * n_groups;
    bool vec32 = (((uintptr_t)x & 15) == 0) && (((uintptr_t)wrow & 15) == 0) && ((k & 31) == 0);

    float acc[8]{};
    if (vec32) {
        size_t k32 = k >> 5;
        const uint4 *w4 = reinterpret_cast<const uint4 *>(wrow);
        for (size_t h = lane; h < k32; h += 32) {
            uint4 wv = __ldg(w4 + h);
            float sc = decode(__ldg(srow + (h >> 1)));
            float wf[32];
            unpack_i4x8(wv.x, wf[0], wf[1], wf[2], wf[3], wf[4], wf[5], wf[6], wf[7]);
            unpack_i4x8(wv.y, wf[8], wf[9], wf[10], wf[11], wf[12], wf[13], wf[14], wf[15]);
            unpack_i4x8(wv.z, wf[16], wf[17], wf[18], wf[19], wf[20], wf[21], wf[22], wf[23]);
            unpack_i4x8(wv.w, wf[24], wf[25], wf[26], wf[27], wf[28], wf[29], wf[30], wf[31]);
            size_t base = h << 5;
            for (size_t r = 0; r < m; r++) {
                const uint4 *x4 = reinterpret_cast<const uint4 *>(x + r * k + base);
                float p = dot_bf16x8(x4[0], wf, 0.0f);
                p = dot_bf16x8(x4[1], wf + 8, p);
                p = dot_bf16x8(x4[2], wf + 16, p);
                p = dot_bf16x8(x4[3], wf + 24, p);
                acc[r] = __fmaf_rn(p, sc, acc[r]);
            }
        }
    } else {
        for (size_t g = lane; g < n_groups; g += 32) {
            size_t k0 = g * Q4_GROUP;
            size_t kend = k0 + Q4_GROUP < k ? k0 + Q4_GROUP : k;
            float sc = decode(__ldg(srow + g));
            float p[8]{};
            for (size_t j = k0; j < kend; j++) {
                float wv = unpack_i4_at(wrow, j);
                for (size_t r = 0; r < m; r++) p[r] = __fmaf_rn(decode(x[r * k + j]), wv, p[r]);
            }
            for (size_t r = 0; r < m; r++) acc[r] = __fmaf_rn(p[r], sc, acc[r]);
        }
    }
    for (size_t r = 0; r < m; r++) {
        float s = warp_sum(acc[r]);
        if (!lane) ep.store(y, r * n + col, bias ? __fadd_rn(s, bias[col]) : s);
    }
}

// ============================================================================
// Split-K Reduction Epilogue (deterministic, zero atomics, FastDiv, Epilogue)
// ============================================================================
template <bool TransposeOut>
__global__ void splitk_reduce(const float *__restrict__ partials, Array y, size_t m, size_t n,
                              int sk, Affine affine, Epilogue ep, FastDiv fd, bool fast32) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = m * n;
    if (idx >= total) return;
    float sum = 0.0f;
    for (int s = 0; s < sk; s++) sum += partials[size_t(s) * total + idx];
    size_t col;
    if (fast32) {
        if constexpr (TransposeOut) {
            col = fd.div(uint32_t(idx));
        } else {
            uint32_t rem;
            fd.divmod(uint32_t(idx), rem);
            col = rem;
        }
    } else {
        col = TransposeOut ? (idx / m) : (idx % n);
    }
    ep.store(y, idx, affine(sum, col), col);
}

template <bool TransposeOut>
void launch_splitk_reduce(cudaStream_t stream, const float *partials, Array y, size_t m, size_t n,
                          int sk, Affine affine, Epilogue ep) {
    size_t total = m * n;
    size_t div = TransposeOut ? m : n;
    bool fast32 = total <= 0x7fffffffULL && div > 0 && div <= 0x7fffffffULL;
    splitk_reduce<TransposeOut><<<blocks(total), 256, 0, stream>>>(
        partials, y, m, n, sk, affine, ep, fast32 ? FastDiv(uint32_t(div)) : FastDiv(), fast32);
}

// ============================================================================
// BF16 Tensor Core GEMM (BF16 x Q8 -> FP32 acc -> BF16/RETURN + UnaryEpilogue)
// ============================================================================
template <int BM, int BN, int WM, int WN>
__global__ void tc_gemm_bf16_q8(const uint16_t *__restrict__ x, const int8_t *__restrict__ w,
                                Array y, float *__restrict__ partials, size_t m, size_t n, size_t k,
                                int split_k, Affine affine, UnaryEpilogue ep) {
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int MMA_M = WARP_M / 16;
    constexpr int MMA_N = WARP_N / 8;
    static_assert(MMA_N % 2 == 0, "MMA_N must be even");

    __shared__ uint16_t As[2][BM][STRIDE];
    __shared__ uint16_t Bs[2][BN][STRIDE];

    unsigned tid = threadIdx.x;
    unsigned wid = tid >> 5;
    unsigned lane = tid & 31;
    unsigned wm = wid / WN;
    unsigned wn = wid % WN;

    size_t tiles_n = (n + BN - 1) / BN;
    size_t m0 = (size_t(blockIdx.x) / tiles_n) * BM;
    size_t n0 = (size_t(blockIdx.x) % tiles_n) * BN;

    size_t total_chunks = (k + BK - 1) / BK;
    size_t chunks_per_sk = (total_chunks + split_k - 1) / split_k;
    size_t c_start = size_t(blockIdx.y) * chunks_per_sk;
    size_t c_end = c_start + chunks_per_sk;
    if (c_end > total_chunks) c_end = total_chunks;

    bool x_vec = (((uintptr_t)x & 15) == 0) && ((k & 7) == 0);
    bool w_vec = (((uintptr_t)w & 15) == 0) && ((k & 15) == 0);

    float acc[MMA_M][MMA_N][4]{};

    auto load_tile = [&](int buf, size_t base) {
        bool full_k = (base + BK <= k);
        if (x_vec && full_k) {
            constexpr int VEC_K = BK / 8, TOTAL_V = BM * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx / VEC_K, c8 = (idx % VEC_K) * 8;
                uint4 v = (m0 + r < m)
                              ? __ldg(reinterpret_cast<const uint4 *>(x + (m0 + r) * k + base + c8))
                              : uint4{0, 0, 0, 0};
                reinterpret_cast<uint4 *>(&As[buf][r][c8])[0] = v;
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                As[buf][r][c] = (m0 + r < m && base + c < k) ? x[(m0 + r) * k + base + c] : 0;
            }
        }
        if (w_vec && full_k) {
            constexpr int VEC_K = BK / 16, TOTAL_V = BN * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    int4 v = __ldg(reinterpret_cast<const int4 *>(w + (n0 + r) * k + base + c16));
                    store_i8x16_as_bf16(&Bs[buf][r][c16], v);
                } else {
                    reinterpret_cast<uint4 *>(&Bs[buf][r][c16])[0] = uint4{0, 0, 0, 0};
                    reinterpret_cast<uint4 *>(&Bs[buf][r][c16 + 8])[0] = uint4{0, 0, 0, 0};
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                Bs[buf][r][c] =
                    (n0 + r < n && base + c < k) ? i8_to_bf16(w[(n0 + r) * k + base + c]) : 0;
            }
        }
    };

    if (c_start < c_end) {
        load_tile(0, c_start * BK);
        __syncthreads();
    }

    constexpr int A_VEC_K = BK / 8, A_TOTAL_V = BM * A_VEC_K, NA = (A_TOTAL_V + NT - 1) / NT;
    constexpr int B_VEC_K = BK / 16, B_TOTAL_V = BN * B_VEC_K, NB = (B_TOTAL_V + NT - 1) / NT;

    int cur = 0;
    for (size_t ch = c_start; ch < c_end; ch++) {
        int nxt = cur ^ 1;
        bool has_next = (ch + 1 < c_end);
        size_t next_base = (ch + 1) * BK;
        bool pipe_next = has_next && x_vec && w_vec && (next_base + BK <= k);

        uint4 pa[NA];
        int4 pb[NB];
        if (pipe_next) {
#pragma unroll
            for (int it = 0; it < NA; it++) {
                int idx = tid + it * NT;
                if (idx < A_TOTAL_V) {
                    int r = idx / A_VEC_K, c8 = (idx % A_VEC_K) * 8;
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
                    pb[it] = (n0 + r < n) ? __ldg(reinterpret_cast<const int4 *>(
                                                w + (n0 + r) * k + next_base + c16))
                                          : int4{0, 0, 0, 0};
                }
            }
        }

        mma_tile_bk32<BM, BN, WM, WN, STRIDE, MMA_M, MMA_N>(As[cur], Bs[cur], acc, wm, wn, lane);

        if (pipe_next) {
#pragma unroll
            for (int it = 0; it < NA; it++) {
                int idx = tid + it * NT;
                if (idx < A_TOTAL_V) {
                    int r = idx / A_VEC_K, c8 = (idx % A_VEC_K) * 8;
                    reinterpret_cast<uint4 *>(&As[nxt][r][c8])[0] = pa[it];
                }
            }
#pragma unroll
            for (int it = 0; it < NB; it++) {
                int idx = tid + it * NT;
                if (idx < B_TOTAL_V) {
                    int r = idx >> 1, c16 = (idx & 1) << 4;
                    if (n0 + r < n) {
                        store_i8x16_as_bf16(&Bs[nxt][r][c16], pb[it]);
                    } else {
                        reinterpret_cast<uint4 *>(&Bs[nxt][r][c16])[0] = uint4{0, 0, 0, 0};
                        reinterpret_cast<uint4 *>(&Bs[nxt][r][c16 + 8])[0] = uint4{0, 0, 0, 0};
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
    }

    unsigned g_id = lane >> 2, t_in_g = lane & 3;
    float *part_dst = partials ? (partials + size_t(blockIdx.y) * m * n) : nullptr;
#pragma unroll
    for (int mi = 0; mi < MMA_M; mi++) {
        size_t r0 = m0 + wm * WARP_M + mi * 16 + g_id, r1 = r0 + 8;
#pragma unroll
        for (int nj = 0; nj < MMA_N; nj++) {
            size_t c0 = n0 + wn * WARP_N + nj * 8 + t_in_g * 2, c1 = c0 + 1;
            if (part_dst) {
                if (r0 < m) {
                    if (c0 < n) part_dst[r0 * n + c0] = acc[mi][nj][0];
                    if (c1 < n) part_dst[r0 * n + c1] = acc[mi][nj][1];
                }
                if (r1 < m) {
                    if (c0 < n) part_dst[r1 * n + c0] = acc[mi][nj][2];
                    if (c1 < n) part_dst[r1 * n + c1] = acc[mi][nj][3];
                }
            } else {
                if (r0 < m) {
                    if (c0 < n) ep.store(y, r0 * n + c0, affine(acc[mi][nj][0], c0));
                    if (c1 < n) ep.store(y, r0 * n + c1, affine(acc[mi][nj][1], c1));
                }
                if (r1 < m) {
                    if (c0 < n) ep.store(y, r1 * n + c0, affine(acc[mi][nj][2], c0));
                    if (c1 < n) ep.store(y, r1 * n + c1, affine(acc[mi][nj][3], c1));
                }
            }
        }
    }
}

// ============================================================================
// BF16 Tensor Core GEMM for Q4 (<= 128 REG, 0 spills, coalesced Sc[2][BN], C8)
// ============================================================================
template <int BM, int BN, int WM, int WN>
__global__ void __launch_bounds__(WM * WN * 32, 512 / (WM * WN * 32))
tc_gemm_bf16_q4(const uint16_t *__restrict__ x, const uint8_t *__restrict__ w,
                const uint16_t *__restrict__ q4_scale, Array y, float *__restrict__ partials,
                const float *__restrict__ bias, UnaryEpilogue ep, size_t m, size_t n, size_t k,
                int split_k) {
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int MMA_M = WARP_M / 16;
    constexpr int MMA_N = WARP_N / 8;
    static_assert(MMA_N % 2 == 0, "MMA_N must be even");

    __shared__ uint16_t As[2][BM][STRIDE];
    __shared__ uint16_t Bs[2][BN][STRIDE];
    __shared__ float Sc[2][BN];

    unsigned tid = threadIdx.x;
    unsigned wid = tid >> 5;
    unsigned lane = tid & 31;
    unsigned wm = wid / WN;
    unsigned wn = wid % WN;

    size_t tiles_n = (n + BN - 1) / BN;
    size_t m0 = (size_t(blockIdx.x) / tiles_n) * BM;
    size_t n0 = (size_t(blockIdx.x) % tiles_n) * BN;

    size_t stride = dev_q4_stride(k);
    size_t total_groups = dev_q4_groups(k);
    size_t groups_per_sk = (total_groups + split_k - 1) / split_k;
    size_t g_start = size_t(blockIdx.y) * groups_per_sk;
    size_t g_end = g_start + groups_per_sk;
    if (g_end > total_groups) g_end = total_groups;

    size_t total_chunks = (k + BK - 1) / BK;
    size_t c_start = g_start * 2;
    size_t c_end = g_end * 2;
    if (c_end > total_chunks) c_end = total_chunks;

    bool x_vec = (((uintptr_t)x & 15) == 0) && ((k & 7) == 0);
    bool w_vec = (((uintptr_t)w & 7) == 0) && ((stride & 7) == 0);

    auto load_scales = [&](int sbuf, size_t g) {
        for (int idx = tid; idx < BN; idx += NT)
            Sc[sbuf][idx] =
                (n0 + idx < n) ? decode(__ldg(q4_scale + (n0 + idx) * total_groups + g)) : 0.0f;
    };

    auto load_tile = [&](int buf, size_t base) {
        bool full_k = (base + BK <= k);
        if (x_vec && full_k) {
            constexpr int VEC_K = BK / 8, TOTAL_V = BM * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx / VEC_K, c8 = (idx % VEC_K) * 8;
                uint4 v = (m0 + r < m)
                              ? __ldg(reinterpret_cast<const uint4 *>(x + (m0 + r) * k + base + c8))
                              : uint4{0, 0, 0, 0};
                reinterpret_cast<uint4 *>(&As[buf][r][c8])[0] = v;
            }
        } else {
            for (int idx = tid; idx < BM * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                As[buf][r][c] = (m0 + r < m && base + c < k) ? x[(m0 + r) * k + base + c] : 0;
            }
        }
        if (w_vec && full_k) {
            constexpr int VEC_K = BK / 16, TOTAL_V = BN * VEC_K;
#pragma unroll
            for (int idx = tid; idx < TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    uint2 v = __ldg(reinterpret_cast<const uint2 *>(w + (n0 + r) * stride +
                                                                    ((base + c16) >> 1)));
                    store_i4x16_as_bf16(&Bs[buf][r][c16], v);
                } else {
                    uint4 *d = reinterpret_cast<uint4 *>(&Bs[buf][r][c16]);
                    d[0] = uint4{0, 0, 0, 0};
                    d[1] = uint4{0, 0, 0, 0};
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                Bs[buf][r][c] = (n0 + r < n && base + c < k)
                                    ? i4_to_bf16(w + (n0 + r) * stride, base + c)
                                    : 0;
            }
        }
    };

    float acc[MMA_M][MMA_N][4]{};
    float pacc[MMA_M][MMA_N][4];
    if (c_start < c_end) {
        load_tile(0, c_start * BK);
        load_scales(0, g_start);
        __syncthreads();
    }

    constexpr int A_VEC_K = BK / 8, A_TOTAL_V = BM * A_VEC_K;
    constexpr int B_VEC_K = BK / 16, B_TOTAL_V = BN * B_VEC_K, NB = (B_TOTAL_V + NT - 1) / NT;

    unsigned t_in_g = lane & 3;
    int cur = 0;
    for (size_t ch = c_start; ch < c_end; ch++) {
        int nxt = cur ^ 1;
        bool has_next = (ch + 1 < c_end);
        size_t next_base = (ch + 1) * BK;
        bool pipe_next = has_next && x_vec && w_vec && (next_base + BK <= k);

        uint2 pb[NB];
        if (pipe_next) {
#pragma unroll
            for (int idx = tid; idx < A_TOTAL_V; idx += NT) {
                int r = idx / A_VEC_K, c8 = (idx % A_VEC_K) * 8;
                if (m0 + r < m)
                    cp_async_cg_16(&As[nxt][r][c8], x + (m0 + r) * k + next_base + c8);
                else
                    reinterpret_cast<uint4 *>(&As[nxt][r][c8])[0] = uint4{0, 0, 0, 0};
            }
            cp_async_commit();
#pragma unroll
            for (int it = 0; it < NB; it++) {
                int idx = tid + it * NT;
                if (idx < B_TOTAL_V) {
                    int r = idx >> 1, c16 = (idx & 1) << 4;
                    pb[it] = (n0 + r < n) ? __ldg(reinterpret_cast<const uint2 *>(
                                                w + (n0 + r) * stride + ((next_base + c16) >> 1)))
                                          : uint2{0, 0};
                }
            }
        }

        mma_tile_bk32<BM, BN, WM, WN, STRIDE, MMA_M, MMA_N>(As[cur], Bs[cur], pacc, wm, wn, lane,
                                                            (ch & 1u) == 0u);

        if ((ch & 1u) == 1u || !has_next) {
            int cur_sc = int(((ch >> 1) - g_start) & 1u);
            if (has_next) load_scales(cur_sc ^ 1, (ch >> 1) + 1);
#pragma unroll
            for (int nj = 0; nj < MMA_N; nj++) {
                int c0 = wn * WARP_N + nj * 8 + t_in_g * 2;
                float sc0 = Sc[cur_sc][c0];
                float sc1 = Sc[cur_sc][c0 + 1];
#pragma unroll
                for (int mi = 0; mi < MMA_M; mi++) {
                    acc[mi][nj][0] = __fmaf_rn(pacc[mi][nj][0], sc0, acc[mi][nj][0]);
                    acc[mi][nj][1] = __fmaf_rn(pacc[mi][nj][1], sc1, acc[mi][nj][1]);
                    acc[mi][nj][2] = __fmaf_rn(pacc[mi][nj][2], sc0, acc[mi][nj][2]);
                    acc[mi][nj][3] = __fmaf_rn(pacc[mi][nj][3], sc1, acc[mi][nj][3]);
                }
            }
        }

        if (pipe_next) {
#pragma unroll
            for (int it = 0; it < NB; it++) {
                int idx = tid + it * NT;
                if (idx < B_TOTAL_V) {
                    int r = idx >> 1, c16 = (idx & 1) << 4;
                    if (n0 + r < n) {
                        store_i4x16_as_bf16(&Bs[nxt][r][c16], pb[it]);
                    } else {
                        uint4 *d = reinterpret_cast<uint4 *>(&Bs[nxt][r][c16]);
                        d[0] = uint4{0, 0, 0, 0};
                        d[1] = uint4{0, 0, 0, 0};
                    }
                }
            }
            cp_async_wait();
        } else if (has_next) {
            load_tile(nxt, next_base);
        }
        if (has_next) {
            __syncthreads();
            cur = nxt;
        }
    }

    unsigned g_id = lane >> 2;
    float *part_dst = partials ? (partials + size_t(blockIdx.y) * m * n) : nullptr;
#pragma unroll
    for (int mi = 0; mi < MMA_M; mi++) {
        size_t r0 = m0 + wm * WARP_M + mi * 16 + g_id, r1 = r0 + 8;
#pragma unroll
        for (int nj = 0; nj < MMA_N; nj++) {
            size_t c0 = n0 + wn * WARP_N + nj * 8 + t_in_g * 2, c1 = c0 + 1;
            if (part_dst) {
                if (r0 < m) {
                    if (c0 < n) part_dst[r0 * n + c0] = acc[mi][nj][0];
                    if (c1 < n) part_dst[r0 * n + c1] = acc[mi][nj][1];
                }
                if (r1 < m) {
                    if (c0 < n) part_dst[r1 * n + c0] = acc[mi][nj][2];
                    if (c1 < n) part_dst[r1 * n + c1] = acc[mi][nj][3];
                }
            } else {
                if (r0 < m) {
                    if (c0 < n)
                        ep.store(y, r0 * n + c0,
                                 bias ? __fadd_rn(acc[mi][nj][0], bias[c0]) : acc[mi][nj][0]);
                    if (c1 < n)
                        ep.store(y, r0 * n + c1,
                                 bias ? __fadd_rn(acc[mi][nj][1], bias[c1]) : acc[mi][nj][1]);
                }
                if (r1 < m) {
                    if (c0 < n)
                        ep.store(y, r1 * n + c0,
                                 bias ? __fadd_rn(acc[mi][nj][2], bias[c0]) : acc[mi][nj][2]);
                    if (c1 < n)
                        ep.store(y, r1 * n + c1,
                                 bias ? __fadd_rn(acc[mi][nj][3], bias[c1]) : acc[mi][nj][3]);
                }
            }
        }
    }
}

// ============================================================================
// Shared Coalesced NCHW Output Epilogue Staging (C3)
// ============================================================================
template <int BM, int BN, int WM, int WN, int MMA_M, int MMA_N>
__device__ __forceinline__ void
stage_nchw_store(float (&out_smem)[BN][BM + 1], const float (&acc)[MMA_M][MMA_N][4], Array y,
                 float *__restrict__ part_dst, size_t g, size_t m0, size_t n0, size_t m, size_t n,
                 Affine affine, Epilogue ep, unsigned tid, unsigned wm, unsigned wn,
                 unsigned lane) {
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    unsigned g_id = lane >> 2, t_in_g = lane & 3;
#pragma unroll
    for (int mi = 0; mi < MMA_M; mi++) {
        int r0 = wm * WARP_M + mi * 16 + g_id, r1 = r0 + 8;
#pragma unroll
        for (int nj = 0; nj < MMA_N; nj++) {
            int c0 = wn * WARP_N + nj * 8 + t_in_g * 2;
            out_smem[c0][r0] = acc[mi][nj][0];
            out_smem[c0 + 1][r0] = acc[mi][nj][1];
            out_smem[c0][r1] = acc[mi][nj][2];
            out_smem[c0 + 1][r1] = acc[mi][nj][3];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < BN * BM; idx += NT) {
        int c_loc = idx / BM, r_loc = idx % BM;
        size_t col = n0 + c_loc, row = m0 + r_loc;
        if (col < n && row < m) {
            float v = out_smem[c_loc][r_loc];
            size_t ch = g * n + col;
            if (part_dst)
                part_dst[ch * m + row] = v;
            else
                ep.store(y, ch * m + row, affine(v, ch), ch);
        }
    }
}

// ============================================================================
// Pipelined 1-Sync + Coalesced-Store BF16 Tensor Core 1x1 Direct Conv2d (C3)
// ============================================================================
template <int BM, int BN, int WM, int WN>
__global__ void tc_conv1x1_bf16_q8(const uint16_t *__restrict__ x, const int8_t *__restrict__ w,
                                   Array y, float *__restrict__ partials, size_t m, size_t n,
                                   size_t k, int split_k, Affine affine, Epilogue ep) {
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int MMA_M = WARP_M / 16;
    constexpr int MMA_N = WARP_N / 8;
    constexpr int A_ITERS = (BK * BM + NT - 1) / NT;
    constexpr int B_TOTAL_V = BN * (BK / 16);
    constexpr int NB = (B_TOTAL_V + NT - 1) / NT;
    static_assert(MMA_N % 2 == 0, "MMA_N must be even");

    __shared__ union {
        struct {
            uint16_t As[2][BM][STRIDE];
            uint16_t Bs[2][BN][STRIDE];
        } kv;
        float out[BN][BM + 1];
    } smem;

    unsigned tid = threadIdx.x;
    unsigned wid = tid >> 5;
    unsigned lane = tid & 31;
    unsigned wm = wid / WN;
    unsigned wn = wid % WN;

    size_t tiles_m = (m + BM - 1) / BM;
    size_t n0 = (size_t(blockIdx.x) / tiles_m) * BN;
    size_t m0 = (size_t(blockIdx.x) % tiles_m) * BM;

    size_t total_chunks = (k + BK - 1) / BK;
    size_t chunks_per_sk = (total_chunks + split_k - 1) / split_k;
    size_t c_start = size_t(blockIdx.y) * chunks_per_sk;
    size_t c_end = c_start + chunks_per_sk;
    if (c_end > total_chunks) c_end = total_chunks;
    bool w_vec = (((uintptr_t)w & 15) == 0) && ((k & 15) == 0);

    auto load_tile = [&](int buf, size_t base) {
        bool full_k = (base + BK <= k);
#pragma unroll
        for (int idx = tid; idx < BK * BM; idx += NT) {
            int c = idx / BM, r = idx % BM;
            smem.kv.As[buf][r][c] =
                (base + c < k && m0 + r < m) ? __ldg(x + (base + c) * m + m0 + r) : 0;
        }
        if (w_vec && full_k) {
#pragma unroll
            for (int idx = tid; idx < B_TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    int4 v = __ldg(reinterpret_cast<const int4 *>(w + (n0 + r) * k + base + c16));
                    store_i8x16_as_bf16(&smem.kv.Bs[buf][r][c16], v);
                } else {
                    reinterpret_cast<uint4 *>(&smem.kv.Bs[buf][r][c16])[0] = uint4{0, 0, 0, 0};
                    reinterpret_cast<uint4 *>(&smem.kv.Bs[buf][r][c16 + 8])[0] = uint4{0, 0, 0, 0};
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                smem.kv.Bs[buf][r][c] =
                    (n0 + r < n && base + c < k) ? i8_to_bf16(w[(n0 + r) * k + base + c]) : 0;
            }
        }
    };

    float acc[MMA_M][MMA_N][4]{};
    if (c_start < c_end) {
        load_tile(0, c_start * BK);
        __syncthreads();
    }

    int cur = 0;
    for (size_t ch = c_start; ch < c_end; ch++) {
        int nxt = cur ^ 1;
        bool has_next = (ch + 1 < c_end);
        size_t next_base = (ch + 1) * BK;
        bool pipe_w = has_next && w_vec && (next_base + BK <= k);

        uint16_t pa[A_ITERS];
        int4 pb[NB];
        if (has_next) {
#pragma unroll
            for (int it = 0; it < A_ITERS; it++) {
                int idx = tid + it * NT;
                if (idx < BK * BM) {
                    int c = idx / BM, r = idx % BM;
                    pa[it] = (next_base + c < k && m0 + r < m)
                                 ? __ldg(x + (next_base + c) * m + m0 + r)
                                 : 0;
                }
            }
            if (pipe_w) {
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        pb[it] = (n0 + r < n) ? __ldg(reinterpret_cast<const int4 *>(
                                                    w + (n0 + r) * k + next_base + c16))
                                              : int4{0, 0, 0, 0};
                    }
                }
            }
        }

        mma_tile_bk32<BM, BN, WM, WN, STRIDE, MMA_M, MMA_N>(smem.kv.As[cur], smem.kv.Bs[cur], acc,
                                                            wm, wn, lane);

        if (has_next) {
#pragma unroll
            for (int it = 0; it < A_ITERS; it++) {
                int idx = tid + it * NT;
                if (idx < BK * BM) {
                    int c = idx / BM, r = idx % BM;
                    smem.kv.As[nxt][r][c] = pa[it];
                }
            }
            if (pipe_w) {
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        if (n0 + r < n) {
                            store_i8x16_as_bf16(&smem.kv.Bs[nxt][r][c16], pb[it]);
                        } else {
                            reinterpret_cast<uint4 *>(&smem.kv.Bs[nxt][r][c16])[0] =
                                uint4{0, 0, 0, 0};
                            reinterpret_cast<uint4 *>(&smem.kv.Bs[nxt][r][c16 + 8])[0] =
                                uint4{0, 0, 0, 0};
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < BN * BK; idx += NT) {
                    int r = idx / BK, c = idx % BK;
                    smem.kv.Bs[nxt][r][c] = (n0 + r < n && next_base + c < k)
                                                ? i8_to_bf16(w[(n0 + r) * k + next_base + c])
                                                : 0;
                }
            }
        }
        __syncthreads();
        cur = nxt;
    }

    float *part_dst = partials ? (partials + size_t(blockIdx.y) * m * n) : nullptr;
    stage_nchw_store<BM, BN, WM, WN, MMA_M, MMA_N>(smem.out, acc, y, part_dst, 0, m0, n0, m, n,
                                                   affine, ep, tid, wm, wn, lane);
}

// ============================================================================
// Pipelined 1-Sync, Incremental-Tap, Coalesced-Store BF16 TC Implicit-GEMM Conv2d (C3)
// ============================================================================
template <int BM, int BN, int WM, int WN>
__global__ void tc_conv_bf16_q8(const uint16_t *__restrict__ x, const int8_t *__restrict__ w,
                                Array y, float *__restrict__ partials, size_t m, size_t n, size_t k,
                                int split_k, Window win, Affine affine, Epilogue ep,
                                size_t groups) {
    constexpr int BK = 32;
    constexpr int STRIDE = BK + 8;
    constexpr int NT = WM * WN * 32;
    constexpr int WARP_M = BM / WM;
    constexpr int WARP_N = BN / WN;
    constexpr int MMA_M = WARP_M / 16;
    constexpr int MMA_N = WARP_N / 8;
    constexpr int V_STRIDE = NT / BM;
    constexpr int A_ITERS = BK / V_STRIDE;
    constexpr int B_TOTAL_V = BN * (BK / 16);
    constexpr int NB = (B_TOTAL_V + NT - 1) / NT;
    static_assert(MMA_N % 2 == 0 && NT >= BM && NT % BM == 0 && NT >= BK && BK % V_STRIDE == 0,
                  "Tile constraint");

    __shared__ union {
        struct {
            uint16_t As[2][BM][STRIDE];
            uint16_t Bs[2][BN][STRIDE];
        } kv;
        float out[BN][BM + 1];
    } smem;
    __shared__ size_t tap_ic_off[2][BK];
    __shared__ uint32_t tap_kr[2][BK], tap_kc[2][BK];

    unsigned tid = threadIdx.x;
    unsigned wid = tid >> 5;
    unsigned lane = tid & 31;
    unsigned wm = wid / WN;
    unsigned wn = wid % WN;

    size_t tiles_m = (m + BM - 1) / BM;
    size_t tiles_n = (n + BN - 1) / BN;
    size_t g = size_t(blockIdx.x) / (tiles_m * tiles_n);
    size_t rem_b = size_t(blockIdx.x) % (tiles_m * tiles_n);
    size_t n0 = (rem_b / tiles_m) * BN;
    size_t m0 = (rem_b % tiles_m) * BM;

    size_t total_chunks = (k + BK - 1) / BK;
    size_t chunks_per_sk = (total_chunks + split_k - 1) / split_k;
    size_t c_start = size_t(blockIdx.y) * chunks_per_sk;
    size_t c_end = c_start + chunks_per_sk;
    if (c_end > total_chunks) c_end = total_chunks;

    unsigned u_load = tid % BM;
    unsigned v0_load = tid / BM;
    size_t m_load = m0 + u_load;
    bool m_ok = m_load < m;
    uint32_t base_r = 0, base_c = 0;
    if (m_ok) {
        uint32_t ox, oy = win.fd_ow.divmod(uint32_t(m_load), ox);
        base_r = oy * uint32_t(win.sh) - uint32_t(win.ph);
        base_c = ox * uint32_t(win.sw) - uint32_t(win.pw);
    }
    uint32_t h = uint32_t(win.h), wd = uint32_t(win.w);
    size_t hw = size_t(h) * wd;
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

    float acc[MMA_M][MMA_N][4]{};
    if (c_start < c_end) {
        if (tid < BK) {
            size_t tap0 = c_start * BK + tid;
            if (tap0 < k) {
                uint32_t rem;
                t_ic = win.fd_khkw.divmod(uint32_t(tap0), rem);
                t_kr = win.fd_kw.divmod(rem, t_kc);
                tap_ic_off[0][tid] = (ic_g_off + t_ic) * hw;
                tap_kr[0][tid] = t_kr;
                tap_kc[0][tid] = t_kc;
                if (c_start + 1 < c_end) {
                    advance_tap();
                    tap_ic_off[1][tid] = (ic_g_off + t_ic) * hw;
                    tap_kr[1][tid] = t_kr;
                    tap_kc[1][tid] = t_kc;
                }
            }
        }
        __syncthreads();
        size_t base0 = c_start * BK;
        bool full0 = (base0 + BK <= k);
#pragma unroll
        for (int it = 0; it < A_ITERS; it++) {
            int v = v0_load + it * V_STRIDE;
            uint16_t val = 0;
            if (m_ok && base0 + v < k) {
                uint32_t row = base_r + tap_kr[0][v];
                uint32_t col = base_c + tap_kc[0][v];
                if (row < h && col < wd)
                    val = __ldg(x + tap_ic_off[0][v] + size_t(row) * wd + col);
            }
            smem.kv.As[0][u_load][v] = val;
        }
        if (w_vec && full0) {
#pragma unroll
            for (int idx = tid; idx < B_TOTAL_V; idx += NT) {
                int r = idx >> 1, c16 = (idx & 1) << 4;
                if (n0 + r < n) {
                    int4 v = __ldg(reinterpret_cast<const int4 *>(wg + (n0 + r) * k + base0 + c16));
                    store_i8x16_as_bf16(&smem.kv.Bs[0][r][c16], v);
                } else {
                    reinterpret_cast<uint4 *>(&smem.kv.Bs[0][r][c16])[0] = uint4{0, 0, 0, 0};
                    reinterpret_cast<uint4 *>(&smem.kv.Bs[0][r][c16 + 8])[0] = uint4{0, 0, 0, 0};
                }
            }
        } else {
            for (int idx = tid; idx < BN * BK; idx += NT) {
                int r = idx / BK, c = idx % BK;
                smem.kv.Bs[0][r][c] =
                    (n0 + r < n && base0 + c < k) ? i8_to_bf16(wg[(n0 + r) * k + base0 + c]) : 0;
            }
        }
        __syncthreads();
    }

    int cur = 0;
    for (size_t ch = c_start; ch < c_end; ch++) {
        int nxt = cur ^ 1;
        bool has_next = (ch + 1 < c_end);
        size_t next_base = (ch + 1) * BK;
        bool pipe_w = has_next && w_vec && (next_base + BK <= k);

        uint16_t pa[A_ITERS];
        int4 pb[NB];
        if (has_next) {
#pragma unroll
            for (int it = 0; it < A_ITERS; it++) {
                int v = v0_load + it * V_STRIDE;
                uint16_t val = 0;
                if (m_ok && next_base + v < k) {
                    uint32_t row = base_r + tap_kr[nxt][v];
                    uint32_t col = base_c + tap_kc[nxt][v];
                    if (row < h && col < wd)
                        val = __ldg(x + tap_ic_off[nxt][v] + size_t(row) * wd + col);
                }
                pa[it] = val;
            }
            if (pipe_w) {
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        pb[it] = (n0 + r < n) ? __ldg(reinterpret_cast<const int4 *>(
                                                    wg + (n0 + r) * k + next_base + c16))
                                              : int4{0, 0, 0, 0};
                    }
                }
            }
        }

        mma_tile_bk32<BM, BN, WM, WN, STRIDE, MMA_M, MMA_N>(smem.kv.As[cur], smem.kv.Bs[cur], acc,
                                                            wm, wn, lane);

        if (has_next) {
#pragma unroll
            for (int it = 0; it < A_ITERS; it++)
                smem.kv.As[nxt][u_load][v0_load + it * V_STRIDE] = pa[it];
            if (pipe_w) {
#pragma unroll
                for (int it = 0; it < NB; it++) {
                    int idx = tid + it * NT;
                    if (idx < B_TOTAL_V) {
                        int r = idx >> 1, c16 = (idx & 1) << 4;
                        if (n0 + r < n) {
                            store_i8x16_as_bf16(&smem.kv.Bs[nxt][r][c16], pb[it]);
                        } else {
                            reinterpret_cast<uint4 *>(&smem.kv.Bs[nxt][r][c16])[0] =
                                uint4{0, 0, 0, 0};
                            reinterpret_cast<uint4 *>(&smem.kv.Bs[nxt][r][c16 + 8])[0] =
                                uint4{0, 0, 0, 0};
                        }
                    }
                }
            } else {
                for (int idx = tid; idx < BN * BK; idx += NT) {
                    int r = idx / BK, c = idx % BK;
                    smem.kv.Bs[nxt][r][c] = (n0 + r < n && next_base + c < k)
                                                ? i8_to_bf16(wg[(n0 + r) * k + next_base + c])
                                                : 0;
                }
            }
            if (ch + 2 < c_end && tid < BK) {
                advance_tap();
                tap_ic_off[cur][tid] = (ic_g_off + t_ic) * hw;
                tap_kr[cur][tid] = t_kr;
                tap_kc[cur][tid] = t_kc;
            }
        }
        __syncthreads();
        cur = nxt;
    }

    float *part_dst = partials ? (partials + size_t(blockIdx.y) * groups * n * m) : nullptr;
    stage_nchw_store<BM, BN, WM, WN, MMA_M, MMA_N>(smem.out, acc, y, part_dst, g, m0, n0, m, n,
                                                   affine, ep, tid, wm, wn, lane);
}

// ============================================================================
// 1-Pass Online-Softmax FlashAttention-2 with Split-K & RETURN Support (C2, C6)
// - Single pass over K/V (loads K once!), P stays in m16n8k16 registers
// - 32-col batched softmax + hardware cvt.rn.bf16x2.f32 for dv <= 64
// - <= 128 REG, 0 spills across all instantiations
// ============================================================================
__device__ __forceinline__ float fmax_nan(float a, float b) {
    return (b > a || isnan(b)) ? b : a;
}

// Cold-path fallback when an early FlashAttention tile overflows its unnormalized
// fp32 accumulator before a later tile rescales it. Uses the already-known final row
// max in fp64 so finite inputs never turn into inf * 0 = NaN while preserving real NaN/Inf.
__device__ __noinline__ float flash_fallback_elem(
    Array q, Array k, Array v, size_t head, size_t kv_head, size_t qi, size_t col, size_t t,
    size_t s, size_t d, size_t dv, float scale, bool causal, const uint8_t *__restrict__ mask,
    MaskStrides mask_st, float m_max) {
    size_t s_limit = causal ? (qi + 1 < s ? qi + 1 : s) : s;
    size_t q_row = (head * t + qi) * d;
    size_t k_head = kv_head * s * d;
    size_t v_head = kv_head * s * dv;
    double num = 0.0, den = 0.0;
    for (size_t j = 0; j < s_limit; j++) {
        if (mask && !__ldg(mask + mask_st(head, qi, j))) continue;
        float dot = 0.0f;
        for (size_t i = 0; i < d; i++)
            dot = __fmaf_rn(q.read(q_row + i), k.read(k_head + j * d + i), dot);
        double w = exp(double(dot * scale) - double(m_max));
        den += w;
        num += w * double(v.read(v_head + j * dv + col));
    }
    return float(num / den);
}

__device__ __forceinline__ uint32_t cvt_f2_bf16x2(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t *>(&v);
}

// Bound register pressure from the cold path. Wider tiles need 64 accumulators
// per thread and can use the larger budget without spilling on Ampere.
template <int Br, int Bc, int MAX_DV8, bool SplitWarps>
__global__ void __maxnreg__(MAX_DV8 > 8 ? 128 : 112)
flash_attn_fa2_bf16(Array q, Array k, Array v, Array y, size_t h, size_t t, size_t s, size_t d,
                    size_t dv, size_t groups, float scale, bool causal,
                    const uint8_t *__restrict__ mask, MaskStrides mask_st, bool perm_out,
                    int split_k, float *__restrict__ part_o, float *__restrict__ part_m,
                    float *__restrict__ part_l) {
    extern __shared__ uint16_t flash_smem[];
    constexpr int NW = SplitWarps ? 4 : (Br / 16);
    constexpr int NT = NW * 32;
    constexpr int NB16 = SplitWarps ? 1 : (Bc / 16);
    constexpr bool BATCH32 = (!SplitWarps && Bc >= 32 && MAX_DV8 <= 8);
    static_assert(!SplitWarps || (Br == 16 && Bc == 64), "SplitWarps uses Br=16, Bc=64");

    uint32_t d_pad = uint32_t((d + 15) & ~size_t(15));
    uint32_t dv_pad = uint32_t((dv + 15) & ~size_t(15));
    uint32_t d_stride = d_pad + 8;
    uint32_t v_stride = dv_pad + 8;

    uint16_t *Qs = flash_smem;
    uint16_t *Ks = Qs + uint32_t(Br) * d_stride;
    uint16_t *Vs = Ks + uint32_t(Bc) * d_stride;
    __shared__ float red_m[SplitWarps ? 4 : 1][SplitWarps ? 16 : 1];
    __shared__ float red_l[SplitWarps ? 4 : 1][SplitWarps ? 16 : 1];

    unsigned tid = threadIdx.x;
    unsigned wid = tid >> 5;
    unsigned lane = tid & 31;
    unsigned g_id = lane >> 2;
    unsigned t_in_g = lane & 3;

    size_t tiles_t = (t + Br - 1) / Br;
    size_t head = size_t(blockIdx.x) / tiles_t;
    size_t q0 = (size_t(blockIdx.x) % tiles_t) * Br;
    size_t kv_head = head / groups;

    size_t q_off = head * t * d;
    size_t k_off = kv_head * s * d;
    size_t v_off = kv_head * s * dv;

    auto blk_sync = [&]() {
        if constexpr (NW == 1) __syncwarp();
        else __syncthreads();
    };

    auto load_mat = [&](uint16_t *dst, uint32_t dst_stride, Array src, size_t src_off,
                        uint32_t rows_b, size_t base, size_t limit, uint32_t dim,
                        uint32_t dim_pad) {
        if (src.type == BF16) {
            const uint16_t *sp = static_cast<const uint16_t *>(src.data) + src_off;
            if (dim == dim_pad && (((uintptr_t)sp & 15) == 0) && ((dim & 7) == 0)) {
                uint32_t d8 = dim_pad >> 3;
                uint32_t total_v = rows_b * d8;
                for (uint32_t idx = tid; idx < total_v; idx += NT) {
                    uint32_t r = idx / d8, c8 = (idx % d8) << 3;
                    uint4 val = (base + r < limit)
                                    ? __ldg(reinterpret_cast<const uint4 *>(
                                          sp + (base + r) * dim + c8))
                                    : uint4{0, 0, 0, 0};
                    reinterpret_cast<uint4 *>(&dst[r * dst_stride + c8])[0] = val;
                }
                return;
            }
            for (uint32_t idx = tid; idx < rows_b * dim_pad; idx += NT) {
                uint32_t r = idx / dim_pad, c = idx % dim_pad;
                dst[r * dst_stride + c] =
                    (base + r < limit && c < dim) ? __ldg(sp + (base + r) * dim + c) : 0;
            }
        } else {
            const float *sp = static_cast<const float *>(src.data) + src_off;
            for (uint32_t idx = tid; idx < rows_b * dim_pad; idx += NT) {
                uint32_t r = idx / dim_pad, c = idx % dim_pad;
                dst[r * dst_stride + c] =
                    (base + r < limit && c < dim) ? encode(__ldg(sp + (base + r) * dim + c)) : 0;
            }
        }
    };

    load_mat(Qs, d_stride, q, q_off, Br, q0, t, uint32_t(d), d_pad);

    size_t s_limit = causal ? (q0 + Br < s ? q0 + Br : s) : s;
    size_t total_tiles = (s_limit + Bc - 1) / Bc;
    size_t tiles_per_sk = (total_tiles + split_k - 1) / split_k;
    size_t t_start = size_t(blockIdx.y) * tiles_per_sk;
    size_t t_end = t_start + tiles_per_sk;
    if (t_end > total_tiles) t_end = total_tiles;

    unsigned q_row_base = SplitWarps ? 0u : (wid * 16u);
    size_t qi0 = q0 + q_row_base + g_id;
    size_t qi1 = qi0 + 8;
    float m0 = -INFINITY, m1 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f;
    float O[MAX_DV8][4]{};
    uint32_t num_dv8 = dv_pad >> 3;

    auto mask_score = [&](size_t qi, size_t col, float val) -> float {
        if (qi >= t || col >= s_limit) return -INFINITY;
        float z = val * scale;
        if ((causal && col > qi) || (mask && !__ldg(mask + mask_st(head, qi, col))))
            z += -INFINITY;
        return z;
    };
    auto rmax4 = [](float pk) {
        pk = fmax_nan(pk, __shfl_xor_sync(0xffffffff, pk, 2));
        pk = fmax_nan(pk, __shfl_xor_sync(0xffffffff, pk, 1));
        return pk;
    };
    auto rescale_factor = [](float mo, float mn) -> float {
        if (isnan(mn)) return NAN;
        if (mo == mn) return 1.0f;
        if (mo == -INFINITY) return 0.0f;
        return __expf(mo - mn);
    };
    auto to_p_f = [](float z, float pk, float &sm) -> float {
        if (pk == -INFINITY || z == -INFINITY) return 0.0f;
        float e = __expf(z - pk);
        sm += e;
        return e;
    };

    for (size_t tile = t_start; tile < t_end; tile++) {
        size_t base = tile * Bc;
        load_mat(Ks, d_stride, k, k_off, Bc, base, s_limit, uint32_t(d), d_pad);
        load_mat(Vs, v_stride, v, v_off, Bc, base, s_limit, uint32_t(dv), dv_pad);
        blk_sync();

        if constexpr (BATCH32) {
            for (int nb_i = 0; nb_i < NB16; nb_i += 2) {
                size_t col_base = base + size_t(nb_i) * 16;
                if (col_base >= s_limit) break;
                bool has_hi = (col_base + 16 < s_limit);
                float s0[4]{}, s1[4]{}, s2[4]{}, s3[4]{};
                for (uint32_t k0 = 0; k0 < d_pad; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    ldmatrix_x4(a0, a1, a2, a3,
                                &Qs[(q_row_base + (lane & 15)) * d_stride + k0 + ((lane >> 4) << 3)]);
                    ldmatrix_x4(b00, b10, b01, b11,
                                &Ks[(nb_i * 16 + (lane & 15)) * d_stride + k0 + ((lane >> 4) << 3)]);
                    mma_m16n8k16_bf16(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b00, b01, s0[0],
                                      s0[1], s0[2], s0[3]);
                    mma_m16n8k16_bf16(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, b10, b11, s1[0],
                                      s1[1], s1[2], s1[3]);
                    if (has_hi) {
                        ldmatrix_x4(b00, b10, b01, b11,
                                    &Ks[((nb_i + 1) * 16 + (lane & 15)) * d_stride + k0 +
                                        ((lane >> 4) << 3)]);
                        mma_m16n8k16_bf16(s2[0], s2[1], s2[2], s2[3], a0, a1, a2, a3, b00, b01,
                                          s2[0], s2[1], s2[2], s2[3]);
                        mma_m16n8k16_bf16(s3[0], s3[1], s3[2], s3[3], a0, a1, a2, a3, b10, b11,
                                          s3[0], s3[1], s3[2], s3[3]);
                    }
                }
                size_t c0 = col_base + t_in_g * 2;
                float z00 = mask_score(qi0, c0, s0[0]), z01 = mask_score(qi0, c0 + 1, s0[1]);
                float z02 = mask_score(qi0, c0 + 8, s1[0]), z03 = mask_score(qi0, c0 + 9, s1[1]);
                float z04 = mask_score(qi0, c0 + 16, s2[0]), z05 = mask_score(qi0, c0 + 17, s2[1]);
                float z06 = mask_score(qi0, c0 + 24, s3[0]), z07 = mask_score(qi0, c0 + 25, s3[1]);

                float z10 = mask_score(qi1, c0, s0[2]), z11 = mask_score(qi1, c0 + 1, s0[3]);
                float z12 = mask_score(qi1, c0 + 8, s1[2]), z13 = mask_score(qi1, c0 + 9, s1[3]);
                float z14 = mask_score(qi1, c0 + 16, s2[2]), z15 = mask_score(qi1, c0 + 17, s2[3]);
                float z16 = mask_score(qi1, c0 + 24, s3[2]), z17 = mask_score(qi1, c0 + 25, s3[3]);

                float mx0 = fmax_nan(fmax_nan(fmax_nan(z00, z01), fmax_nan(z02, z03)),
                                     fmax_nan(fmax_nan(z04, z05), fmax_nan(z06, z07)));
                float mx1 = fmax_nan(fmax_nan(fmax_nan(z10, z11), fmax_nan(z12, z13)),
                                     fmax_nan(fmax_nan(z14, z15), fmax_nan(z16, z17)));
                float mn0 = fmax_nan(m0, rmax4(mx0)), mn1 = fmax_nan(m1, rmax4(mx1));

                float a0 = rescale_factor(m0, mn0), a1 = rescale_factor(m1, mn1);
                if (a0 != 1.0f) {
                    l0 *= a0;
#pragma unroll
                    for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
                        if (uint32_t(dv8) >= num_dv8) break;
                        O[dv8][0] *= a0;
                        O[dv8][1] *= a0;
                    }
                }
                if (a1 != 1.0f) {
                    l1 *= a1;
#pragma unroll
                    for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
                        if (uint32_t(dv8) >= num_dv8) break;
                        O[dv8][2] *= a1;
                        O[dv8][3] *= a1;
                    }
                }
                m0 = mn0;
                m1 = mn1;

                uint32_t pa0 = cvt_f2_bf16x2(to_p_f(z00, m0, l0), to_p_f(z01, m0, l0));
                uint32_t pa1 = cvt_f2_bf16x2(to_p_f(z10, m1, l1), to_p_f(z11, m1, l1));
                uint32_t pa2 = cvt_f2_bf16x2(to_p_f(z02, m0, l0), to_p_f(z03, m0, l0));
                uint32_t pa3 = cvt_f2_bf16x2(to_p_f(z12, m1, l1), to_p_f(z13, m1, l1));
                uint32_t pb0 = 0, pb1 = 0, pb2 = 0, pb3 = 0;
                if (has_hi) {
                    pb0 = cvt_f2_bf16x2(to_p_f(z04, m0, l0), to_p_f(z05, m0, l0));
                    pb1 = cvt_f2_bf16x2(to_p_f(z14, m1, l1), to_p_f(z15, m1, l1));
                    pb2 = cvt_f2_bf16x2(to_p_f(z06, m0, l0), to_p_f(z07, m0, l0));
                    pb3 = cvt_f2_bf16x2(to_p_f(z16, m1, l1), to_p_f(z17, m1, l1));
                }

#pragma unroll
                for (int dv8 = 0; dv8 < MAX_DV8; dv8 += 2) {
                    if (uint32_t(dv8) >= num_dv8) break;
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4_trans(b00, b01, b10, b11,
                                      &Vs[(nb_i * 16 + (lane & 15)) * v_stride + dv8 * 8 +
                                          ((lane >> 4) << 3)]);
                    mma_m16n8k16_bf16(O[dv8][0], O[dv8][1], O[dv8][2], O[dv8][3], pa0, pa1, pa2,
                                      pa3, b00, b01, O[dv8][0], O[dv8][1], O[dv8][2], O[dv8][3]);
                    mma_m16n8k16_bf16(O[dv8 + 1][0], O[dv8 + 1][1], O[dv8 + 1][2], O[dv8 + 1][3],
                                      pa0, pa1, pa2, pa3, b10, b11, O[dv8 + 1][0], O[dv8 + 1][1],
                                      O[dv8 + 1][2], O[dv8 + 1][3]);
                    if (has_hi) {
                        ldmatrix_x4_trans(b00, b01, b10, b11,
                                          &Vs[((nb_i + 1) * 16 + (lane & 15)) * v_stride + dv8 * 8 +
                                              ((lane >> 4) << 3)]);
                        mma_m16n8k16_bf16(O[dv8][0], O[dv8][1], O[dv8][2], O[dv8][3], pb0, pb1, pb2,
                                          pb3, b00, b01, O[dv8][0], O[dv8][1], O[dv8][2],
                                          O[dv8][3]);
                        mma_m16n8k16_bf16(O[dv8 + 1][0], O[dv8 + 1][1], O[dv8 + 1][2],
                                          O[dv8 + 1][3], pb0, pb1, pb2, pb3, b10, b11,
                                          O[dv8 + 1][0], O[dv8 + 1][1], O[dv8 + 1][2],
                                          O[dv8 + 1][3]);
                    }
                }
            }
        } else {
#pragma unroll 1
            for (int nb_i = 0; nb_i < NB16; nb_i++) {
                int nb = SplitWarps ? int(wid) : nb_i;
                size_t col_base = base + size_t(nb) * 16;
                if (col_base >= s_limit) break;
                float s0[4]{}, s1[4]{};
                for (uint32_t k0 = 0; k0 < d_pad; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b00, b10, b01, b11;
                    ldmatrix_x4(a0, a1, a2, a3,
                                &Qs[(q_row_base + (lane & 15)) * d_stride + k0 + ((lane >> 4) << 3)]);
                    ldmatrix_x4(b00, b10, b01, b11,
                                &Ks[(nb * 16 + (lane & 15)) * d_stride + k0 + ((lane >> 4) << 3)]);
                    mma_m16n8k16_bf16(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b00, b01, s0[0],
                                      s0[1], s0[2], s0[3]);
                    mma_m16n8k16_bf16(s1[0], s1[1], s1[2], s1[3], a0, a1, a2, a3, b10, b11, s1[0],
                                      s1[1], s1[2], s1[3]);
                }

                size_t c0 = col_base + t_in_g * 2;
                float z00 = mask_score(qi0, c0, s0[0]), z01 = mask_score(qi0, c0 + 1, s0[1]);
                float z02 = mask_score(qi0, c0 + 8, s1[0]), z03 = mask_score(qi0, c0 + 9, s1[1]);
                float z10 = mask_score(qi1, c0, s0[2]), z11 = mask_score(qi1, c0 + 1, s0[3]);
                float z12 = mask_score(qi1, c0 + 8, s1[2]), z13 = mask_score(qi1, c0 + 9, s1[3]);

                float mt0 = rmax4(fmax_nan(fmax_nan(z00, z01), fmax_nan(z02, z03)));
                float mt1 = rmax4(fmax_nan(fmax_nan(z10, z11), fmax_nan(z12, z13)));
                float mn0 = fmax_nan(m0, mt0), mn1 = fmax_nan(m1, mt1);

                float a0 = rescale_factor(m0, mn0);
                float a1 = rescale_factor(m1, mn1);
                if (a0 != 1.0f) {
                    l0 *= a0;
#pragma unroll
                    for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
                        if (uint32_t(dv8) >= num_dv8) break;
                        O[dv8][0] *= a0;
                        O[dv8][1] *= a0;
                    }
                }
                if (a1 != 1.0f) {
                    l1 *= a1;
#pragma unroll
                    for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
                        if (uint32_t(dv8) >= num_dv8) break;
                        O[dv8][2] *= a1;
                        O[dv8][3] *= a1;
                    }
                }
                m0 = mn0;
                m1 = mn1;

                uint32_t pa0 = cvt_f2_bf16x2(to_p_f(z00, m0, l0), to_p_f(z01, m0, l0));
                uint32_t pa1 = cvt_f2_bf16x2(to_p_f(z10, m1, l1), to_p_f(z11, m1, l1));
                uint32_t pa2 = cvt_f2_bf16x2(to_p_f(z02, m0, l0), to_p_f(z03, m0, l0));
                uint32_t pa3 = cvt_f2_bf16x2(to_p_f(z12, m1, l1), to_p_f(z13, m1, l1));

#pragma unroll
                for (int dv8 = 0; dv8 < MAX_DV8; dv8 += 2) {
                    if (uint32_t(dv8) >= num_dv8) break;
                    uint32_t b00, b01, b10, b11;
                    ldmatrix_x4_trans(b00, b01, b10, b11,
                                      &Vs[(nb * 16 + (lane & 15)) * v_stride + dv8 * 8 +
                                          ((lane >> 4) << 3)]);
                    mma_m16n8k16_bf16(O[dv8][0], O[dv8][1], O[dv8][2], O[dv8][3], pa0, pa1, pa2,
                                      pa3, b00, b01, O[dv8][0], O[dv8][1], O[dv8][2], O[dv8][3]);
                    mma_m16n8k16_bf16(O[dv8 + 1][0], O[dv8 + 1][1], O[dv8 + 1][2], O[dv8 + 1][3],
                                      pa0, pa1, pa2, pa3, b10, b11, O[dv8 + 1][0], O[dv8 + 1][1],
                                      O[dv8 + 1][2], O[dv8 + 1][3]);
                }
            }
        }
        if (tile + 1 < t_end) blk_sync();
    }

    l0 += __shfl_xor_sync(0xffffffff, l0, 2);
    l0 += __shfl_xor_sync(0xffffffff, l0, 1);
    l1 += __shfl_xor_sync(0xffffffff, l1, 2);
    l1 += __shfl_xor_sync(0xffffffff, l1, 1);

    if constexpr (SplitWarps) {
        __syncthreads();
        if (t_in_g == 0) {
            red_m[wid][g_id] = m0;
            red_m[wid][g_id + 8] = m1;
            red_l[wid][g_id] = l0;
            red_l[wid][g_id + 8] = l1;
        }
        float *red_O = reinterpret_cast<float *>(flash_smem);
        size_t o_warp_stride = 16 * dv_pad;
#pragma unroll
        for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
            if (size_t(dv8) >= num_dv8) break;
            size_t c0 = size_t(dv8) * 8 + t_in_g * 2;
            red_O[wid * o_warp_stride + g_id * dv_pad + c0] = O[dv8][0];
            red_O[wid * o_warp_stride + g_id * dv_pad + c0 + 1] = O[dv8][1];
            red_O[wid * o_warp_stride + (g_id + 8) * dv_pad + c0] = O[dv8][2];
            red_O[wid * o_warp_stride + (g_id + 8) * dv_pad + c0 + 1] = O[dv8][3];
        }
        __syncthreads();
        for (unsigned idx = tid; idx < 16 * unsigned(dv); idx += NT) {
            unsigned r = idx / unsigned(dv), c = idx % unsigned(dv);
            if (q0 + r >= t) continue;
            float m_max = -INFINITY;
#pragma unroll
            for (int w = 0; w < 4; w++) m_max = fmax_nan(m_max, red_m[w][r]);
            float out_v = 0.0f;
            if (isnan(m_max)) {
                out_v = NAN;
            } else if (m_max != -INFINITY) {
                float num = 0.0f, den = 0.0f;
#pragma unroll
                for (int w = 0; w < 4; w++) {
                    float mk = red_m[w][r];
                    if (mk != -INFINITY) {
                        float wf = (mk == m_max) ? 1.0f : __expf(mk - m_max);
                        num = __fmaf_rn(red_O[w * o_warp_stride + r * dv_pad + c], wf, num);
                        den = __fmaf_rn(red_l[w][r], wf, den);
                    }
                }
                out_v = num / den;
                if (!isfinite(out_v))
                    out_v = flash_fallback_elem(q, k, v, head, kv_head, q0 + r, c, t, s, d, dv,
                                                scale, causal, mask, mask_st, m_max);
            }
            size_t out_row = perm_out ? ((q0 + r) * h + head) : (head * t + q0 + r);
            y.write(out_row * dv + c, out_v);
        }
        return;
    }

    if (part_o) {
        size_t sk_row_off = (size_t(blockIdx.y) * h + head) * t;
        if (t_in_g == 0) {
            if (qi0 < t) { part_m[sk_row_off + qi0] = m0; part_l[sk_row_off + qi0] = l0; }
            if (qi1 < t) { part_m[sk_row_off + qi1] = m1; part_l[sk_row_off + qi1] = l1; }
        }
#pragma unroll
        for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
            if (size_t(dv8) >= num_dv8) break;
            size_t c0 = size_t(dv8) * 8 + t_in_g * 2;
            if (qi0 < t) {
                part_o[(sk_row_off + qi0) * dv_pad + c0] = O[dv8][0];
                part_o[(sk_row_off + qi0) * dv_pad + c0 + 1] = O[dv8][1];
            }
            if (qi1 < t) {
                part_o[(sk_row_off + qi1) * dv_pad + c0] = O[dv8][2];
                part_o[(sk_row_off + qi1) * dv_pad + c0 + 1] = O[dv8][3];
            }
        }
        return;
    }

    float inv0 = (m0 == -INFINITY) ? 0.0f : (isnan(m0) ? NAN : (1.0f / l0));
    float inv1 = (m1 == -INFINITY) ? 0.0f : (isnan(m1) ? NAN : (1.0f / l1));
    // Defer recovery until after the unrolled stores to free the accumulators.
    // Each group of four bits identifies two columns in each of two rows.
    static_assert(4 * MAX_DV8 <= 64);
    unsigned long long bad = 0;
    auto write_out = [&](size_t qi, size_t col, float acc, float inv, float m_fin, int bit) {
        float out_v = (m_fin == -INFINITY) ? 0.0f : (acc * inv);
        if (!isfinite(out_v)) bad |= 1ull << bit;
        size_t row_id = perm_out ? (qi * h + head) : (head * t + qi);
        y.write(row_id * dv + col, out_v);
    };
#pragma unroll
    for (int dv8 = 0; dv8 < MAX_DV8; dv8++) {
        if (size_t(dv8) >= num_dv8) break;
        size_t c0 = size_t(dv8) * 8 + t_in_g * 2, c1 = c0 + 1;
        if (qi0 < t) {
            if (c0 < dv) write_out(qi0, c0, O[dv8][0], inv0, m0, 4 * dv8);
            if (c1 < dv) write_out(qi0, c1, O[dv8][1], inv0, m0, 4 * dv8 + 1);
        }
        if (qi1 < t) {
            if (c0 < dv) write_out(qi1, c0, O[dv8][2], inv1, m1, 4 * dv8 + 2);
            if (c1 < dv) write_out(qi1, c1, O[dv8][3], inv1, m1, 4 * dv8 + 3);
        }
    }
    while (bad) {
        unsigned bit = __ffsll(bad) - 1;
        bad &= bad - 1;
        size_t qi = (bit & 2) ? qi1 : qi0;
        float m_fin = (bit & 2) ? m1 : m0;
        if (isnan(m_fin)) continue;
        size_t col = (bit / 4) * 8 + t_in_g * 2 + (bit & 1);
        size_t row_id = perm_out ? (qi * h + head) : (head * t + qi);
        y.write(row_id * dv + col, flash_fallback_elem(q, k, v, head, kv_head, qi, col, t, s, d,
                                                       dv, scale, causal, mask, mask_st, m_fin));
    }
}

__global__ void flash_splitk_reduce(const float *__restrict__ part_o,
                                    const float *__restrict__ part_m,
                                    const float *__restrict__ part_l, Array q, Array k, Array v,
                                    Array y, size_t h, size_t t, size_t s, size_t d, size_t dv,
                                    size_t dv_pad, size_t groups, float scale, bool causal,
                                    const uint8_t *__restrict__ mask, MaskStrides mask_st,
                                    int split_k, bool perm_out) {
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = h * t * dv;
    if (idx >= total) return;
    size_t col = idx % dv;
    size_t row = idx / dv;
    size_t qi = row % t;
    size_t head = row / t;
    size_t ht = h * t;

    float m_max = -INFINITY;
    for (int sk = 0; sk < split_k; sk++) m_max = fmax_nan(m_max, part_m[size_t(sk) * ht + row]);

    float out_v = 0.0f;
    if (isnan(m_max)) {
        out_v = NAN;
    } else if (m_max != -INFINITY) {
        float num = 0.0f, den = 0.0f;
        for (int sk = 0; sk < split_k; sk++) {
            size_t r_sk = size_t(sk) * ht + row;
            float mk = part_m[r_sk];
            if (mk != -INFINITY) {
                float w = (mk == m_max) ? 1.0f : __expf(mk - m_max);
                num = __fmaf_rn(part_o[r_sk * dv_pad + col], w, num);
                den = __fmaf_rn(part_l[r_sk], w, den);
            }
        }
        out_v = num / den;
        if (!isfinite(out_v))
            out_v = flash_fallback_elem(q, k, v, head, head / groups, qi, col, t, s, d, dv, scale,
                                        causal, mask, mask_st, m_max);
    }
    size_t out_row = perm_out ? (qi * h + head) : row;
    y.write(out_row * dv + col, out_v);
}

// ============================================================================
// Fast Shared-Memory Warp-Per-Block Norm & Aliasing-Safe Fused ADD+Norm (C1)
// ============================================================================
__global__ void reduce_fast_smem(Array x, Array y, size_t n, operation op, float eps,
                                 const float *__restrict__ weight, const float *__restrict__ bias) {
    extern __shared__ float smem[];
    reduce_smem_impl<true>(x, y, smem, n, op, eps, weight, bias);
}

// Fused ADD(a, b) -> add_out + RMSNORM/LAYERNORM(add_out) -> norm_out (aliasing-safe, BF16|RETURN).
__global__ void fused_add_reduce_fast_smem(Array a, Array b, Array add_out, Array norm_out,
                                           size_t n, operation op, float eps,
                                           const float *__restrict__ weight,
                                           const float *__restrict__ bias) {
    extern __shared__ float smem[];
    fused_add_reduce_smem_impl<true>(a, b, add_out, norm_out, smem, n, op, eps, weight, bias);
}

inline int choose_splitk(size_t grid, size_t max_grid, size_t k_units, size_t min_k_units,
                         size_t target_blocks, int max_sk, size_t min_units_per_sk,
                         size_t out_elems, const Call &c) {
    if (grid >= max_grid || k_units < min_k_units || !c.scratch || !out_elems) return 1;
    int want = int((target_blocks + grid - 1) / grid);
    if (want > max_sk) want = max_sk;
    if (min_units_per_sk && size_t(want) > k_units / min_units_per_sk)
        want = int(k_units / min_units_per_sk);
    while (want > 1 && size_t(want) * out_elems * sizeof(float) > c.scratch_bytes) want--;
    return want >= 2 ? want : 1;
}

void fast_linear(const Call &c) {
    const tensor &x = c.arg(0), &y = c.y, &w = c.s.weight;
    size_t n = w.dim[0], k = w.dim[1], m = y.count / n;
    Affine aff(c.s);
    UnaryEpilogue uep = c.ep.unary();

    if (w.type == Q4) {
        if (x.type != BF16 || k == 0) {
            launch_linear_q4_generic<true>(c, x, w, y, m, n, k);
            return;
        }
        const auto *xp = static_cast<const uint16_t *>(x.data);
        const auto *wp = static_cast<const uint8_t *>(w.data);
        const auto *bp = static_cast<const float *>(c.s.bias.data);
        if (m <= 8) {
            size_t grid = (n + 3) / 4;
            if (grid > INT32_MAX) throw cudaErrorInvalidConfiguration;
            gemv_bf16_q4_vec<<<unsigned(grid), 128, 0, c.stream>>>(xp, wp, w.q4_scale, y, bp, uep,
                                                                   m, n, k);
            return;
        }
        size_t n_groups = q4_groups(k);
        size_t g_64x128 = ((m + 63) / 64) * ((n + 127) / 128);
        size_t g_64x64 = ((m + 63) / 64) * ((n + 63) / 64);
        size_t g_64x32 = ((m + 63) / 64) * ((n + 31) / 32);

        if (g_64x128 >= 164 && g_64x128 <= INT32_MAX) {
            tc_gemm_bf16_q4<64, 128, 2, 4><<<dim3(unsigned(g_64x128), 1), 256, 0, c.stream>>>(
                xp, wp, w.q4_scale, y, nullptr, bp, uep, m, n, k, 1);
            return;
        }
        if (g_64x64 >= 80 && m >= 128 && g_64x64 <= INT32_MAX) {
            tc_gemm_bf16_q4<64, 64, 2, 2><<<dim3(unsigned(g_64x64), 1), 128, 0, c.stream>>>(
                xp, wp, w.q4_scale, y, nullptr, bp, uep, m, n, k, 1);
            return;
        }
        if (g_64x32 >= 80 && m > 64 && g_64x32 <= INT32_MAX) {
            int sk = choose_splitk(g_64x32, 120, n_groups, 8, 240, 2, 4, m * n, c);
            float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
            tc_gemm_bf16_q4<64, 32, 2, 2>
                <<<dim3(unsigned(g_64x32), unsigned(sk)), 128, 0, c.stream>>>(
                    xp, wp, w.q4_scale, y, part, bp, uep, m, n, k, sk);
            if (sk > 1) launch_splitk_reduce<false>(c.stream, part, y, m, n, sk, aff, c.ep);
            return;
        }
        size_t g_32x32 = ((m + 31) / 32) * ((n + 31) / 32);
        if (m > 24 && g_32x32 <= INT32_MAX) {
            int sk = choose_splitk(g_32x32, 80, n_groups, 4, 144, 6, 2, m * n, c);
            float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
            tc_gemm_bf16_q4<32, 32, 2, 2>
                <<<dim3(unsigned(g_32x32), unsigned(sk)), 128, 0, c.stream>>>(
                    xp, wp, w.q4_scale, y, part, bp, uep, m, n, k, sk);
            if (sk > 1) launch_splitk_reduce<false>(c.stream, part, y, m, n, sk, aff, c.ep);
            return;
        }
        size_t g_16x32 = ((m + 15) / 16) * ((n + 31) / 32);
        if (g_16x32 <= INT32_MAX) {
            int sk = choose_splitk(g_16x32, 100, n_groups, 4, 164, 6, 2, m * n, c);
            float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
            tc_gemm_bf16_q4<16, 32, 1, 2>
                <<<dim3(unsigned(g_16x32), unsigned(sk)), 64, 0, c.stream>>>(
                    xp, wp, w.q4_scale, y, part, bp, uep, m, n, k, sk);
            if (sk > 1) launch_splitk_reduce<false>(c.stream, part, y, m, n, sk, aff, c.ep);
            return;
        }
        launch_linear_q4_generic<true>(c, x, w, y, m, n, k);
        return;
    }

    if (m <= 8 && x.type == BF16 && w.type == Q8) {
        size_t grid = (n + 3) / 4;
        if (grid > INT32_MAX) throw cudaErrorInvalidConfiguration;
        gemv_bf16_q8_vec<<<unsigned(grid), 128, 0, c.stream>>>(
            static_cast<const uint16_t *>(x.data), static_cast<const int8_t *>(w.data), y, m, n, k,
            aff, uep);
        return;
    }
    if (m == 1) {
        gemv_generic<<<unsigned((n + 7) / 8), 256, 0, c.stream>>>(x, w, y, n, k, aff, uep);
        return;
    }
    if (x.type == BF16 && w.type == Q8) {
        const auto *xp = static_cast<const uint16_t *>(x.data);
        const auto *wp = static_cast<const int8_t *>(w.data);

        size_t g_64x128 = ((m + 63) / 64) * ((n + 127) / 128);
        size_t g_64x64 = ((m + 63) / 64) * ((n + 63) / 64);
        size_t g_64x32 = ((m + 63) / 64) * ((n + 31) / 32);

        if (g_64x128 >= 164 && g_64x128 <= INT32_MAX) {
            tc_gemm_bf16_q8<64, 128, 2, 4><<<dim3(unsigned(g_64x128), 1), 256, 0, c.stream>>>(
                xp, wp, y, nullptr, m, n, k, 1, aff, uep);
            return;
        }
        if (g_64x64 >= 80 && m >= 128 && g_64x64 <= INT32_MAX) {
            tc_gemm_bf16_q8<64, 64, 2, 2><<<dim3(unsigned(g_64x64), 1), 128, 0, c.stream>>>(
                xp, wp, y, nullptr, m, n, k, 1, aff, uep);
            return;
        }
        size_t chunks = (k + 31) / 32;
        if (g_64x32 >= 80 && m > 64 && g_64x32 <= INT32_MAX) {
            int sk = choose_splitk(g_64x32, 120, chunks, 16, 240, 2, 8, m * n, c);
            float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
            tc_gemm_bf16_q8<64, 32, 2, 2>
                <<<dim3(unsigned(g_64x32), unsigned(sk)), 128, 0, c.stream>>>(
                    xp, wp, y, part, m, n, k, sk, aff, uep);
            if (sk > 1) launch_splitk_reduce<false>(c.stream, part, y, m, n, sk, aff, c.ep);
            return;
        }
        size_t g_32x32 = ((m + 31) / 32) * ((n + 31) / 32);
        if (m > 24 && g_32x32 <= INT32_MAX) {
            int sk = choose_splitk(g_32x32, 80, chunks, 8, 144, 6, 2, m * n, c);
            float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
            tc_gemm_bf16_q8<32, 32, 2, 2>
                <<<dim3(unsigned(g_32x32), unsigned(sk)), 128, 0, c.stream>>>(
                    xp, wp, y, part, m, n, k, sk, aff, uep);
            if (sk > 1) launch_splitk_reduce<false>(c.stream, part, y, m, n, sk, aff, c.ep);
            return;
        }
        size_t g_16x32 = ((m + 15) / 16) * ((n + 31) / 32);
        if (g_16x32 <= INT32_MAX) {
            int sk = choose_splitk(g_16x32, 80, chunks, 8, 128, 8, 2, m * n, c);
            float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
            tc_gemm_bf16_q8<16, 32, 1, 2>
                <<<dim3(unsigned(g_16x32), unsigned(sk)), 64, 0, c.stream>>>(
                    xp, wp, y, part, m, n, k, sk, aff, uep);
            if (sk > 1) launch_splitk_reduce<false>(c.stream, part, y, m, n, sk, aff, c.ep);
            return;
        }
    }
    product_generic<true, Dense>(c, x, w, y, m, n, k);
}

void fast_conv(const Call &c) {
    const step &s = c.s;
    const tensor &x = c.arg(0), &y = c.y, &w = s.weight;
    size_t m = y.dim[2] * y.dim[3], n = w.dim[0] / s.groups, k = w.count / w.dim[0];
    Window win(c);
    Affine aff(s);

    if (x.type == BF16 && w.type == Q8) {
        const auto *xp = static_cast<const uint16_t *>(x.data);
        const auto *wp = static_cast<const int8_t *>(w.data);
        if (s.groups == 1 && win.is_1x1_direct(s)) {
            size_t g_32x64 = ((m + 31) / 32) * ((n + 63) / 64);
            size_t g_16x32 = ((m + 15) / 16) * ((n + 31) / 32);
            if (g_32x64 >= 80 && g_32x64 <= INT32_MAX) {
                tc_conv1x1_bf16_q8<32, 64, 2, 2><<<dim3(unsigned(g_32x64), 1), 128, 0, c.stream>>>(
                    xp, wp, y, nullptr, m, n, k, 1, aff, c.ep);
                return;
            }
            if (g_16x32 <= INT32_MAX) {
                int sk = choose_splitk(g_16x32, 80, (k + 31) / 32, 6, 128, 8, 2, m * n, c);
                float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
                tc_conv1x1_bf16_q8<16, 32, 1, 2>
                    <<<dim3(unsigned(g_16x32), unsigned(sk)), 64, 0, c.stream>>>(
                        xp, wp, y, part, m, n, k, sk, aff, c.ep);
                if (sk > 1) launch_splitk_reduce<true>(c.stream, part, y, m, n, sk, aff, c.ep);
                return;
            }
        }
        if (win.fast32 && k <= 0x7fffffffULL) {
            size_t g_64x64 = ((m + 63) / 64) * ((n + 63) / 64) * s.groups;
            size_t g_32x64 = ((m + 31) / 32) * ((n + 63) / 64) * s.groups;
            size_t total_out = s.groups * n * m;
            size_t chunks = (k + 31) / 32;
            if (g_64x64 >= 16 && g_64x64 <= INT32_MAX) {
                int sk = choose_splitk(g_64x64, 120, chunks, 16, 164, 4, 4, total_out, c);
                if (g_64x64 * sk >= 80) {
                    float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
                    tc_conv_bf16_q8<64, 64, 2, 4>
                        <<<dim3(unsigned(g_64x64), unsigned(sk)), 256, 0, c.stream>>>(
                            xp, wp, y, part, m, n, k, sk, win, aff, c.ep, s.groups);
                    if (sk > 1)
                        launch_splitk_reduce<true>(c.stream, part, y, m, s.groups * n, sk, aff,
                                                   c.ep);
                    return;
                }
            }
            if (g_32x64 <= INT32_MAX) {
                int sk = choose_splitk(g_32x64, 80, chunks, 16, 164, 4, 0, total_out, c);
                float *part = sk > 1 ? static_cast<float *>(c.scratch) : nullptr;
                tc_conv_bf16_q8<32, 64, 2, 2>
                    <<<dim3(unsigned(g_32x64), unsigned(sk)), 128, 0, c.stream>>>(
                        xp, wp, y, part, m, n, k, sk, win, aff, c.ep, s.groups);
                if (sk > 1)
                    launch_splitk_reduce<true>(c.stream, part, y, m, s.groups * n, sk, aff, c.ep);
                return;
            }
        }
    }
    product_generic<true, Image>(c, x, w, y, m, n, k, s.groups);
}

void fast_attention_impl(const Call &c, bool perm_out) {
    const tensor &q = c.arg(0), &k = c.arg(1), &v = c.arg(2);
    size_t h = q.dim[1], t = q.dim[2], s = k.dim[2], d = q.dim[3], dv = v.dim[3];
    if (can_flash(q, k, v, c.lut)) {
        size_t d_pad = (d + 15) & ~size_t(15);
        size_t dv_pad = (dv + 15) & ~size_t(15);
        size_t d_stride = d_pad + 8;
        size_t v_stride = dv_pad + 8;

        MaskStrides mstrides = c.s.n == 4 ? MaskStrides(c.arg(3)) : MaskStrides();
        auto bits = c.s.n == 4 ? static_cast<uint8_t *>(c.arg(3).data) : nullptr;

        size_t g64 = h * ((t + 63) / 64);
        size_t g32 = h * ((t + 31) / 32);
        size_t g16 = h * ((t + 15) / 16);

        int sk = flash_splitk_count(h, t, s);
        size_t ht = h * t;
        size_t need = size_t(sk) * ht * (dv_pad + 2) * sizeof(float);
        if (sk > 1 && (!c.scratch || need > c.scratch_bytes)) sk = 1;

        auto smem_for = [&](size_t br, size_t bc) {
            return (br * d_stride + bc * (d_stride + v_stride)) * sizeof(uint16_t);
        };

        if (sk > 1 && g16 <= INT32_MAX) {
            float *part_o = static_cast<float *>(c.scratch);
            float *part_m = part_o + size_t(sk) * ht * dv_pad;
            float *part_l = part_m + size_t(sk) * ht;
            size_t smem = smem_for(16, 32);
            if (dv <= 64) {
                flash_attn_fa2_bf16<16, 32, 8, false>
                    <<<dim3(unsigned(g16), unsigned(sk)), 32, smem, c.stream>>>(
                        q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits,
                        mstrides, perm_out, sk, part_o, part_m, part_l);
            } else {
                flash_attn_fa2_bf16<16, 32, 16, false>
                    <<<dim3(unsigned(g16), unsigned(sk)), 32, smem, c.stream>>>(
                        q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits,
                        mstrides, perm_out, sk, part_o, part_m, part_l);
            }
            flash_splitk_reduce<<<blocks(ht * dv), 256, 0, c.stream>>>(
                part_o, part_m, part_l, q, k, v, c.y, h, t, s, d, dv, dv_pad, c.s.groups,
                c.s.scale, c.s.causal, bits, mstrides, sk, perm_out);
            return;
        }

        if (dv <= 64) {
            if (g64 >= 64 && g64 <= INT32_MAX) {
                size_t smem32 = smem_for(64, 32);
                if (smem32 <= 48 * 1024) {
                    flash_attn_fa2_bf16<64, 32, 8, false><<<unsigned(g64), 128, smem32, c.stream>>>(
                        q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits,
                        mstrides, perm_out, 1, nullptr, nullptr, nullptr);
                    return;
                }
            }
            if (s >= 64 && g16 <= INT32_MAX) {
                size_t kv_smem = smem_for(16, 64);
                size_t o_smem = 4 * 16 * dv_pad * sizeof(float);
                size_t smem = kv_smem > o_smem ? kv_smem : o_smem;
                if (smem <= 48 * 1024) {
                    flash_attn_fa2_bf16<16, 64, 8, true><<<unsigned(g16), 128, smem, c.stream>>>(
                        q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits,
                        mstrides, perm_out, 1, nullptr, nullptr, nullptr);
                    return;
                }
            }
            if (g32 >= 60 && g32 <= INT32_MAX) {
                size_t smem = smem_for(32, 32);
                flash_attn_fa2_bf16<32, 32, 8, false><<<unsigned(g32), 64, smem, c.stream>>>(
                    q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits, mstrides,
                    perm_out, 1, nullptr, nullptr, nullptr);
                return;
            }
            if (g16 <= INT32_MAX) {
                size_t smem = smem_for(16, 32);
                flash_attn_fa2_bf16<16, 32, 8, false><<<unsigned(g16), 32, smem, c.stream>>>(
                    q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits, mstrides,
                    perm_out, 1, nullptr, nullptr, nullptr);
                return;
            }
        } else {
            if (g64 >= 80 && g64 <= INT32_MAX && smem_for(64, 32) <= 48 * 1024) {
                flash_attn_fa2_bf16<64, 32, 16, false>
                    <<<unsigned(g64), 128, smem_for(64, 32), c.stream>>>(
                        q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits,
                        mstrides, perm_out, 1, nullptr, nullptr, nullptr);
                return;
            }
            if (g32 <= INT32_MAX) {
                flash_attn_fa2_bf16<32, 32, 16, false>
                    <<<unsigned(g32), 64, smem_for(32, 32), c.stream>>>(
                        q, k, v, c.y, h, t, s, d, dv, c.s.groups, c.s.scale, c.s.causal, bits,
                        mstrides, perm_out, 1, nullptr, nullptr, nullptr);
                return;
            }
        }
    }
    attention_generic<true>(c);
}
} // namespace

void launch_fused_add_norm_fast(cudaStream_t stream, const tensor &a, const tensor &b,
                                const tensor &add_out, const tensor &norm_out, const step &norm_s) {
    if (!norm_out.count) return;
    size_t n = norm_out.dim[norm_out.rank - 1];
    size_t rows = norm_out.count / n;
    if (rows > INT32_MAX) throw cudaErrorInvalidConfiguration;
    fused_add_reduce_fast_smem<<<unsigned(rows), 32, n * sizeof(float), stream>>>(
        a, b, add_out, norm_out, n, norm_s.op, norm_s.eps,
        static_cast<const float *>(norm_s.weight.data),
        static_cast<const float *>(norm_s.bias.data));
}

void launch_fused_attn_perm_fast(const Call &c) { fast_attention_impl(c, true); }

void launch_fast(const Call &c) {
    if (c.s.op < LINEAR || c.s.op == POOL) return launch_exact(c);
    if (!c.y.count) return;
    const step &s = c.s;
    if (s.op == LINEAR) {
        fast_linear(c);
    } else if (s.op == CONV) {
        fast_conv(c);
    } else if (s.op == DEPTHWISE) {
        launch_windows<true>(c);
    } else if (s.op == ATTENTION) {
        fast_attention_impl(c, false);
    } else {
        const tensor &x = c.arg(0);
        size_t n = s.op == GLOBAL_AVG ? x.dim[2] * x.dim[3] : x.dim[x.rank - 1];
        size_t rows = x.count / n;
        if (n <= 4096 && rows <= INT32_MAX) {
            reduce_fast_smem<<<unsigned(rows), 32, n * sizeof(float), c.stream>>>(
                x, c.y, n, s.op, s.eps, static_cast<float *>(s.weight.data),
                static_cast<float *>(s.bias.data));
        } else {
            reduce_warp<true><<<blocks(rows * 32), 256, 0, c.stream>>>(
                x, c.y, rows, n, s.op, s.eps, static_cast<float *>(s.weight.data),
                static_cast<float *>(s.bias.data));
        }
    }
}
