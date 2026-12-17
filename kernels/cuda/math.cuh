#pragma once
#include "device.cuh"

namespace {
template <bool Fast> __device__ __forceinline__ float mac(float a, float b, float sum) {
    if constexpr (Fast) return __fmaf_rn(a, b, sum);
    return __fadd_rn(sum, __fmul_rn(a, b));
}

__device__ __forceinline__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffff, x, d);
    return x;
}

__device__ __forceinline__ void unpack_i8x4(int32_t p, float &f0, float &f1, float &f2, float &f3) {
    f0 = float(int8_t(p & 0xff));
    f1 = float(int8_t((p >> 8) & 0xff));
    f2 = float(int8_t((p >> 16) & 0xff));
    f3 = float(int8_t(p >> 24));
}

__device__ __forceinline__ void unpack_i4x8(uint32_t p, float &f0, float &f1, float &f2, float &f3,
                                            float &f4, float &f5, float &f6, float &f7) {
    uint32_t x = p ^ 0x88888888u;
    f0 = __fsub_rn(__uint_as_float(0x4b000000u | (x & 15u)), 8388616.0f);
    f1 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 4) & 15u)), 8388616.0f);
    f2 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 8) & 15u)), 8388616.0f);
    f3 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 12) & 15u)), 8388616.0f);
    f4 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 16) & 15u)), 8388616.0f);
    f5 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 20) & 15u)), 8388616.0f);
    f6 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 24) & 15u)), 8388616.0f);
    f7 = __fsub_rn(__uint_as_float(0x4b000000u | ((x >> 28) & 15u)), 8388616.0f);
}

__device__ __forceinline__ float unpack_i4_at(const uint8_t *row, size_t k) {
    uint32_t b = row[k >> 1];
    uint32_t nib = (k & 1u) ? (b >> 4) : (b & 15u);
    return float(int(nib ^ 8u) - 8);
}

__device__ __forceinline__ void unpack_bf16x8_col(uint4 v, float *dst, int stride) {
    dst[0 * stride] = __uint_as_float((v.x & 0xffffu) << 16);
    dst[1 * stride] = __uint_as_float(v.x & 0xffff0000u);
    dst[2 * stride] = __uint_as_float((v.y & 0xffffu) << 16);
    dst[3 * stride] = __uint_as_float(v.y & 0xffff0000u);
    dst[4 * stride] = __uint_as_float((v.z & 0xffffu) << 16);
    dst[5 * stride] = __uint_as_float(v.z & 0xffff0000u);
    dst[6 * stride] = __uint_as_float((v.w & 0xffffu) << 16);
    dst[7 * stride] = __uint_as_float(v.w & 0xffff0000u);
}

__device__ __forceinline__ void unpack_i8x16_col(int4 v, float *dst, int stride) {
    unpack_i8x4(v.x, dst[0 * stride], dst[1 * stride], dst[2 * stride], dst[3 * stride]);
    unpack_i8x4(v.y, dst[4 * stride], dst[5 * stride], dst[6 * stride], dst[7 * stride]);
    unpack_i8x4(v.z, dst[8 * stride], dst[9 * stride], dst[10 * stride], dst[11 * stride]);
    unpack_i8x4(v.w, dst[12 * stride], dst[13 * stride], dst[14 * stride], dst[15 * stride]);
}

__device__ __forceinline__ void unpack_i4x16_col(uint2 v, float *dst, int stride) {
    unpack_i4x8(v.x, dst[0 * stride], dst[1 * stride], dst[2 * stride], dst[3 * stride],
                dst[4 * stride], dst[5 * stride], dst[6 * stride], dst[7 * stride]);
    unpack_i4x8(v.y, dst[8 * stride], dst[9 * stride], dst[10 * stride], dst[11 * stride],
                dst[12 * stride], dst[13 * stride], dst[14 * stride], dst[15 * stride]);
}

struct Window {
    size_t h, w, oh, ow, kh, kw, sh, sw, ph, pw;
    FastDiv fd_ow, fd_kw, fd_khkw;
    bool fast32;
    Window(const Call &c)
        : h(c.arg(0).dim[2]), w(c.arg(0).dim[3]), oh(c.y.dim[2]), ow(c.y.dim[3]),
          kh(c.s.kernel[0]), kw(c.s.kernel[1]), sh(c.s.stride[0]), sw(c.s.stride[1]),
          ph(c.s.padding[0]), pw(c.s.padding[2]), fast32(false) {
        // Bound the last tap before subtracting padding. Negative coordinates
        // then wrap above the largest valid input index in unsigned arithmetic.
        if (velta_conv_fits_i32(h, oh, kh, sh, ph) && velta_conv_fits_i32(w, ow, kw, sw, pw) &&
            oh <= INT32_MAX / ow && kh <= INT32_MAX / kw) {
            fd_ow = FastDiv(uint32_t(ow));
            fd_kw = FastDiv(uint32_t(kw));
            fd_khkw = FastDiv(uint32_t(kh * kw));
            fast32 = true;
        }
    }

    bool is_1x1_direct(const step &s) const {
        return kh == 1 && kw == 1 && sh == 1 && sw == 1 && h == oh && w == ow &&
               (s.padding[0] | s.padding[1] | s.padding[2] | s.padding[3]) == 0;
    }

    __device__ __forceinline__ float pixel(Array x, size_t m, size_t tap, float pad = 0) const {
        if (fast32 && tap <= 0x7fffffffULL) {
            uint32_t ox, oy = fd_ow.divmod(uint32_t(m), ox);
            uint32_t rem, ic = fd_khkw.divmod(uint32_t(tap), rem);
            uint32_t kc, kr = fd_kw.divmod(rem, kc);
            uint32_t row = oy * uint32_t(sh) + kr - uint32_t(ph);
            uint32_t col = ox * uint32_t(sw) + kc - uint32_t(pw);
            return row < uint32_t(h) && col < uint32_t(w)
                       ? x.read((size_t(ic) * h + row) * w + col)
                       : pad;
        }
        size_t row = m / ow * sh + tap / kw % kh - ph;
        size_t col = m % ow * sw + tap % kw - pw;
        return row < h && col < w ? x.read((tap / (kh * kw) * h + row) * w + col) : pad;
    }
};

struct Affine {
    const float *scale, *bias;
    Affine(const step &s) : scale(s.weight.scale), bias(static_cast<float *>(s.bias.data)) {}
    __device__ __forceinline__ float operator()(float v, size_t j) const {
        if (scale) v = __fmul_rn(v, scale[j]);
        return bias ? __fadd_rn(v, bias[j]) : v;
    }
};

template <bool Fast>
__global__ void windows_1d(Array x, Array w, Array y, Window win, Affine affine, Epilogue ep,
                           size_t n, size_t spatial, bool pool) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    size_t ch = i / spatial, area = win.kh * win.kw;
    float sum = pool ? -INFINITY : 0;
    for (size_t j = ch * area; j < (ch + 1) * area; j++) {
        float v = win.pixel(x, i % spatial, j, pool ? -INFINITY : 0);
        if (pool) {
            if (v > sum || isnan(v)) sum = v;
        } else
            sum = mac<Fast>(v, w.read(j), sum);
    }
    if (pool) y.write(i, sum);
    else ep.store(y, i, affine(sum, ch), ch);
}

template <bool Fast>
__global__ void windows_2d(Array x, Array w, Array y, Window win, Affine affine, Epilogue ep,
                           bool pool) {
    uint32_t ox = blockIdx.x * 16u + threadIdx.x;
    uint32_t oy = blockIdx.y * 16u + threadIdx.y;
    uint32_t ch = blockIdx.z;
    if (ox >= win.ow || oy >= win.oh) return;
    uint32_t h = uint32_t(win.h), wd = uint32_t(win.w);
    uint32_t base_r = oy * uint32_t(win.sh) - uint32_t(win.ph);
    uint32_t base_c = ox * uint32_t(win.sw) - uint32_t(win.pw);
    size_t ch_in_off = size_t(ch) * h * wd;
    size_t out_idx = (size_t(ch) * win.oh + oy) * win.ow + ox;
    if (!pool && win.kh == 3 && win.kw == 3 && x.type == BF16 && w.type == Q8) {
        const uint16_t *xp = static_cast<const uint16_t *>(x.data) + ch_in_off;
        const int8_t *wp = static_cast<const int8_t *>(w.data) + size_t(ch) * 9;
        float sum = 0.0f;
#pragma unroll
        for (uint32_t kr = 0; kr < 3; kr++) {
            uint32_t row = base_r + kr;
            bool r_ok = row < h;
#pragma unroll
            for (uint32_t kc = 0; kc < 3; kc++) {
                uint32_t col = base_c + kc;
                float v = (r_ok && col < wd) ? decode(xp[size_t(row) * wd + col]) : 0.0f;
                sum = mac<Fast>(v, float(wp[kr * 3 + kc]), sum);
            }
        }
        ep.store(y, out_idx, affine(sum, ch), ch);
        return;
    }
    if (pool && win.kh == 3 && win.kw == 3 && x.type == BF16) {
        const uint16_t *xp = static_cast<const uint16_t *>(x.data) + ch_in_off;
        float sum = -INFINITY;
#pragma unroll
        for (uint32_t kr = 0; kr < 3; kr++) {
            uint32_t row = base_r + kr;
            if (row >= h) continue;
            const uint16_t *xrow = xp + size_t(row) * wd;
#pragma unroll
            for (uint32_t kc = 0; kc < 3; kc++) {
                uint32_t col = base_c + kc;
                if (col < wd) {
                    float v = decode(xrow[col]);
                    if (v > sum || isnan(v)) sum = v;
                }
            }
        }
        y.write(out_idx, sum);
        return;
    }
    float sum = pool ? -INFINITY : 0.0f;
    size_t wi = size_t(ch) * win.kh * win.kw;
    for (uint32_t kr = 0; kr < win.kh; kr++) {
        uint32_t row = base_r + kr;
        bool r_ok = row < h;
        for (uint32_t kc = 0; kc < win.kw; kc++, wi++) {
            uint32_t col = base_c + kc;
            bool ok = r_ok && col < wd;
            float v = ok ? x.read(ch_in_off + size_t(row) * wd + col) : (pool ? -INFINITY : 0.0f);
            if (pool) {
                if (ok && (v > sum || isnan(v))) sum = v;
            } else {
                sum = mac<Fast>(v, w.read(wi), sum);
            }
        }
    }
    if (pool) y.write(out_idx, sum);
    else ep.store(y, out_idx, affine(sum, ch), ch);
}

template <bool Fast> void launch_windows(const Call &c) {
    const step &s = c.s;
    const tensor &x = c.arg(0), &y = c.y, &w = s.weight;
    Window win(c);
    if (win.fast32 && y.dim[1] <= 65535 && win.oh <= 16 * 65535) {
        dim3 block(16, 16);
        dim3 grid(unsigned((win.ow + 15) / 16), unsigned((win.oh + 15) / 16), unsigned(y.dim[1]));
        windows_2d<Fast><<<grid, block, 0, c.stream>>>(x, w, y, win, Affine(s), c.ep, s.op == POOL);
    } else {
        windows_1d<Fast><<<blocks(y.count), 256, 0, c.stream>>>(
            x, w, y, win, Affine(s), c.ep, y.count, y.dim[2] * y.dim[3], s.op == POOL);
    }
}

enum Product { Dense, Image, Scores, Values };

// Generic tiled GEMM fallback (used for F32, RETURN inputs, etc.)
template <bool Fast, Product Kind, int Tile>
__global__ void tiled(Array x, Array w, Array y, size_t m, size_t n, size_t k, Window win,
                      Affine affine, Epilogue ep, size_t groups, const float *inv) {
    constexpr int R = Tile / 16;
    __shared__ float a[16][Tile + 1], b[16][Tile + 1];
    unsigned tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    unsigned tiles_n = (n + Tile - 1) / Tile, tiles_m = (m + Tile - 1) / Tile;
    size_t batch = blockIdx.x / (tiles_n * tiles_m);
    size_t m0 = size_t(blockIdx.x / tiles_n % tiles_m) * Tile;
    size_t n0 = size_t(blockIdx.x % tiles_n) * Tile;
    size_t rhs = batch / groups;
    float acc[R][R]{};
    for (size_t base = 0; base < k; base += 16) {
#pragma unroll
        for (int j = 0; j < R; j++) {
            unsigned r = ty + j * 16, u = tid % Tile, v = tid / Tile + j * (256 / Tile);
            if constexpr (Kind == Image)
                a[v][u] =
                    m0 + u < m && base + v < k ? win.pixel(x, m0 + u, batch * k + base + v) : 0;
            else
                a[tx][r] = m0 + r < m && base + tx < k
                               ? x.read(((batch * m + m0 + r) * k) + base + tx)
                               : 0;
            if constexpr (Kind == Values)
                b[v][u] =
                    n0 + u < n && base + v < k ? w.read((rhs * k + base + v) * n + n0 + u) : 0;
            else
                b[tx][r] =
                    n0 + r < n && base + tx < k ? w.read(((rhs * n + n0 + r) * k) + base + tx) : 0;
        }
        __syncthreads();
        int kend = (base + 16 <= k) ? 16 : int(k - base);
        if (kend == 16) {
#pragma unroll 4
            for (int l = 0; l < 16; l++) {
#pragma unroll
                for (int i = 0; i < R; i++)
#pragma unroll
                    for (int j = 0; j < R; j++)
                        acc[i][j] = mac<Fast>(a[l][ty + i * 16], b[l][tx + j * 16], acc[i][j]);
            }
        } else {
            for (int l = 0; l < kend; l++) {
#pragma unroll
                for (int i = 0; i < R; i++)
#pragma unroll
                    for (int j = 0; j < R; j++)
                        acc[i][j] = mac<Fast>(a[l][ty + i * 16], b[l][tx + j * 16], acc[i][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < R; i++) {
        size_t row = m0 + ty + i * 16;
        if (row >= m) continue;
#pragma unroll
        for (int j = 0; j < R; j++) {
            size_t col = n0 + tx + j * 16;
            if (col >= n) continue;
            size_t r = batch * m + row;
            float z = acc[i][j];
            if constexpr (Kind == Image) {
                size_t ch = batch * n + col;
                ep.store(y, ch * m + row, affine(z, ch), ch);
            } else if constexpr (Kind == Dense) {
                ep.store(y, r * n + col, affine(z, col), col);
            } else {
                if constexpr (Kind == Values) z = inv[r] == 0 ? 0 : __fmul_rn(z, inv[r]);
                y.write(r * n + col, z);
            }
        }
    }
}

template <bool Fast>
__global__ void linear_q4_generic(Array x, const uint8_t *__restrict__ w,
                                  const uint16_t *__restrict__ q4_scale, Array y,
                                  const float *__restrict__ bias, Epilogue ep, size_t m, size_t n,
                                  size_t k) {
    constexpr int Tile = 32;
    constexpr int R = Tile / 16;
    __shared__ float a[16][Tile + 1], b[16][Tile + 1], sc[2][Tile];
    unsigned tid = threadIdx.x, tx = tid % 16, ty = tid / 16;
    unsigned tiles_n = (n + Tile - 1) / Tile;
    size_t m0 = size_t(blockIdx.x / tiles_n) * Tile;
    size_t n0 = size_t(blockIdx.x % tiles_n) * Tile;
    size_t stride = dev_q4_stride(k);
    size_t n_groups = dev_q4_groups(k);

    float total[R][R]{};
    for (size_t g = 0; g < n_groups; g++) {
        int sb = int(g & 1);
        size_t g_base = g * Q4_GROUP;
        size_t g_end = g_base + Q4_GROUP < k ? g_base + Q4_GROUP : k;
        if (tid < Tile) {
            sc[sb][tid] =
                (n0 + tid < n) ? decode(__ldg(q4_scale + (n0 + tid) * n_groups + g)) : 0.0f;
        }
        float partial[R][R]{};
        for (size_t base = g_base; base < g_end; base += 16) {
#pragma unroll
            for (int j = 0; j < R; j++) {
                unsigned r = ty + j * 16;
                a[tx][r] = (m0 + r < m && base + tx < g_end)
                               ? x.read((m0 + r) * k + base + tx)
                               : 0.0f;
                b[tx][r] = (n0 + r < n && base + tx < g_end)
                               ? unpack_i4_at(w + (n0 + r) * stride, base + tx)
                               : 0.0f;
            }
            __syncthreads();
            int kend = (base + 16 <= g_end) ? 16 : int(g_end - base);
            for (int l = 0; l < kend; l++) {
#pragma unroll
                for (int i = 0; i < R; i++)
#pragma unroll
                    for (int j = 0; j < R; j++)
                        partial[i][j] = mac<Fast>(a[l][ty + i * 16], b[l][tx + j * 16], partial[i][j]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int i = 0; i < R; i++)
#pragma unroll
            for (int j = 0; j < R; j++)
                total[i][j] = mac<Fast>(partial[i][j], sc[sb][tx + j * 16], total[i][j]);
    }
#pragma unroll
    for (int i = 0; i < R; i++) {
        size_t row = m0 + ty + i * 16;
        if (row >= m) continue;
#pragma unroll
        for (int j = 0; j < R; j++) {
            size_t col = n0 + tx + j * 16;
            if (col >= n) continue;
            float z = bias ? __fadd_rn(total[i][j], bias[col]) : total[i][j];
            ep.store(y, row * n + col, z, col);
        }
    }
}

template <bool Fast>
void launch_linear_q4_generic(const Call &c, const tensor &x, const tensor &w, const tensor &y,
                              size_t m, size_t n, size_t k) {
    size_t grid = ((m + 31) / 32) * ((n + 31) / 32);
    if (grid > INT32_MAX) throw cudaErrorInvalidConfiguration;
    linear_q4_generic<Fast><<<unsigned(grid), 256, 0, c.stream>>>(
        x, static_cast<const uint8_t *>(w.data), w.q4_scale, y,
        static_cast<const float *>(c.s.bias.data), c.ep, m, n, k);
}

template <bool Fast, Product Kind>
void product_generic(const Call &c, const tensor &x, const tensor &w, const tensor &y, size_t m,
                     size_t n, size_t k, size_t batches = 1, size_t groups = 1,
                     const float *inv = nullptr) {
    size_t grid = ((m + 63) / 64) * ((n + 63) / 64) * batches;
    if (grid > INT32_MAX) throw cudaErrorInvalidConfiguration;
    Epilogue ep = (Kind == Dense || Kind == Image) ? c.ep : Epilogue{};
    if (grid < 128) {
        grid = ((m + 31) / 32) * ((n + 31) / 32) * batches;
        if (grid > INT32_MAX) throw cudaErrorInvalidConfiguration;
        tiled<Fast, Kind, 32><<<unsigned(grid), 256, 0, c.stream>>>(
            x, w, y, m, n, k, Window(c), Affine(c.s), ep, groups, inv);
    } else {
        tiled<Fast, Kind, 64><<<unsigned(grid), 256, 0, c.stream>>>(
            x, w, y, m, n, k, Window(c), Affine(c.s), ep, groups, inv);
    }
}

// Generic warp softmax (with smem acceleration for exact sum when n <= 2048).
template <bool Fast>
__global__ void softmax_generic(float *scores, float *inv, size_t n, size_t t, float scale,
                                bool causal, const uint8_t *mask, Map index, const uint16_t *lut) {
    extern __shared__ float smem[];
    size_t row = blockIdx.x;
    float *a = scores + row * n;
    unsigned lane = threadIdx.x;
    bool use_smem = (n <= 2048);
    float peak = -INFINITY;
    for (size_t j = lane; j < n; j += 32) {
        float z = __fmul_rn(a[j], scale);
        if ((causal && j > row % t) || (mask && !mask[index(row * n + j)])) z += -INFINITY;
        if (use_smem) smem[j] = z;
        else a[j] = z;
        if (z > peak || isnan(z)) peak = z;
    }
    for (int d = 16; d; d >>= 1) {
        float z = __shfl_xor_sync(0xffffffff, peak, d);
        if (z > peak || isnan(z)) peak = z;
    }
    float sum = 0;
    for (size_t j = lane; j < n; j += 32) {
        float z = (use_smem ? smem[j] : a[j]) - peak;
        float e = peak == -INFINITY ? 0 : lut ? decode(lut[encode(z)]) : expf(z);
        if (use_smem) smem[j] = e;
        a[j] = e;
        if constexpr (Fast) sum += e;
    }
    if constexpr (Fast)
        sum = warp_sum(sum);
    else {
        __syncwarp();
        if (!lane) {
            if (use_smem)
                for (size_t j = 0; j < n; j++) sum = __fadd_rn(sum, smem[j]);
            else
                for (size_t j = 0; j < n; j++) sum = __fadd_rn(sum, a[j]);
        }
        sum = __shfl_sync(0xffffffff, sum, 0);
    }
    if (!lut && peak != -INFINITY)
        for (size_t j = lane; j < n; j += 32) a[j] /= sum;
    if (!lane) inv[row] = !lut ? 1 : peak == -INFINITY ? 0 : 1 / sum;
}

template <bool Fast> void attention_generic(const Call &c) {
    const tensor &q = c.arg(0), &k = c.arg(1), &v = c.arg(2);
    size_t h = q.dim[1], t = q.dim[2], n = k.dim[2], d = q.dim[3], dv = v.dim[3];
    tensor scores = q;
    scores.data = c.scratch;
    scores.type = F32;
    scores.dim[3] = n;
    scores.count = h * t * n;
    auto a = static_cast<float *>(scores.data), inv = a + scores.count;
    const tensor &mask = c.s.n == 4 ? c.arg(3) : scores;
    auto bits = c.s.n == 4 ? static_cast<uint8_t *>(mask.data) : nullptr;
    product_generic<Fast, Scores>(c, q, k, scores, t, n, d, h, c.s.groups);
    size_t smem = n <= 2048 ? n * sizeof(float) : 0;
    softmax_generic<Fast><<<unsigned(h * t), 32, smem, c.stream>>>(
        a, inv, n, t, c.s.scale, c.s.causal, bits, Map(mask, scores), c.lut);
    product_generic<Fast, Values>(c, scores, v, c.y, t, dv, n, h, c.s.groups, inv);
}

template <bool Fast>
__global__ void reduce_warp(Array x, Array y, size_t rows, size_t n, operation op, float eps,
                            const float *weight, const float *bias) {
    size_t row = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    unsigned lane = threadIdx.x % 32;
    bool layer = op == LAYERNORM;
    size_t start = row * n;
    float mean = 0;
    if (op != RMSNORM) {
        for (size_t j = lane; j < n; j += 32) mean += x.read(start + j);
        mean = warp_sum(mean);
        mean /= float(n);
    }
    if (op == GLOBAL_AVG) {
        if (!lane) y.write(row, mean);
        return;
    }
    float sum = 0;
    for (size_t j = lane; j < n; j += 32) {
        float v = x.read(start + j);
        if (layer) v -= mean;
        sum = mac<Fast>(v, v, sum);
    }
    sum = warp_sum(sum);
    float rms = sqrtf(sum / float(n) + eps), inv = 1 / rms;
    for (size_t j = lane; j < n; j += 32) {
        float v = x.read(start + j);
        if (layer) v -= mean;
        v = layer && x.type == F32 ? v / rms : v * inv;
        if (weight) v *= weight[j];
        if (bias) v += bias[j];
        y.write(start + j, v);
    }
}

__device__ __forceinline__ float smem_exact_sum(const float *smem, size_t n) {
    float acc = 0.0f;
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float4 v = reinterpret_cast<const float4 *>(smem + j)[0];
        acc = __fadd_rn(acc, v.x);
        acc = __fadd_rn(acc, v.y);
        acc = __fadd_rn(acc, v.z);
        acc = __fadd_rn(acc, v.w);
    }
    for (; j < n; j++) acc = __fadd_rn(acc, smem[j]);
    return acc;
}

__device__ __forceinline__ float smem_exact_sum_sq(const float *smem, size_t n) {
    float sum = 0.0f;
    size_t j = 0;
    for (; j + 4 <= n; j += 4) {
        float4 v = reinterpret_cast<const float4 *>(smem + j)[0];
        float s0 = __fmul_rn(v.x, v.x);
        float s1 = __fmul_rn(v.y, v.y);
        float s2 = __fmul_rn(v.z, v.z);
        float s3 = __fmul_rn(v.w, v.w);
        sum = __fadd_rn(sum, s0);
        sum = __fadd_rn(sum, s1);
        sum = __fadd_rn(sum, s2);
        sum = __fadd_rn(sum, s3);
    }
    for (; j < n; j++) {
        float v = smem[j];
        sum = __fadd_rn(sum, __fmul_rn(v, v));
    }
    return sum;
}

template <bool Fast>
__device__ __forceinline__ void smem_load_add(Array a, Array b, Array add_out, float *smem,
                                              size_t start, size_t n, unsigned lane, bool layer,
                                              float &mean, float &sq) {
    if (a.type == BF16 && b.type == BF16 && add_out.type == BF16) {
        const uint16_t *ap = static_cast<const uint16_t *>(a.data) + start;
        const uint16_t *bp = static_cast<const uint16_t *>(b.data) + start;
        uint16_t *sp = static_cast<uint16_t *>(add_out.data) + start;
        if (((n & 7) == 0) && (((uintptr_t)ap & 15) == 0) && (((uintptr_t)bp & 15) == 0) &&
            (((uintptr_t)sp & 15) == 0)) {
            size_t n8 = n >> 3;
            const uint4 *a4 = reinterpret_cast<const uint4 *>(ap);
            const uint4 *b4 = reinterpret_cast<const uint4 *>(bp);
            uint4 *s4 = reinterpret_cast<uint4 *>(sp);
            for (size_t j = lane; j < n8; j += 32) {
                uint4 va = a4[j], vb = b4[j];
                auto add2 = [](uint32_t ua, uint32_t ub, float &f0, float &f1) -> uint32_t {
                    uint16_t s0 = encode(__fadd_rn(__uint_as_float((ua & 0xffffu) << 16),
                                                   __uint_as_float((ub & 0xffffu) << 16)));
                    uint16_t s1 = encode(__fadd_rn(__uint_as_float(ua & 0xffff0000u),
                                                   __uint_as_float(ub & 0xffff0000u)));
                    f0 = decode(s0);
                    f1 = decode(s1);
                    return pack_bf16x2(s0, s1);
                };
                float f[8];
                uint4 vs;
                vs.x = add2(va.x, vb.x, f[0], f[1]);
                vs.y = add2(va.y, vb.y, f[2], f[3]);
                vs.z = add2(va.z, vb.z, f[4], f[5]);
                vs.w = add2(va.w, vb.w, f[6], f[7]);
                s4[j] = vs;
                size_t base = j << 3;
                reinterpret_cast<float4 *>(smem + base)[0] = float4{f[0], f[1], f[2], f[3]};
                reinterpret_cast<float4 *>(smem + base + 4)[0] = float4{f[4], f[5], f[6], f[7]};
                if constexpr (Fast) {
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        mean += f[i];
                        if (!layer) sq = __fmaf_rn(f[i], f[i], sq);
                    }
                }
            }
        } else {
            for (size_t j = lane; j < n; j += 32) {
                uint16_t sb = encode(__fadd_rn(decode(ap[j]), decode(bp[j])));
                sp[j] = sb;
                float v = decode(sb);
                smem[j] = v;
                if constexpr (Fast) {
                    mean += v;
                    if (!layer) sq = __fmaf_rn(v, v, sq);
                }
            }
        }
    } else {
        for (size_t j = lane; j < n; j += 32) {
            float sum_f = __fadd_rn(a.read(start + j), b.read(start + j));
            add_out.write(start + j, sum_f);
            float v = decode(encode(sum_f));
            smem[j] = v;
            if constexpr (Fast) {
                mean += v;
                if (!layer) sq = __fmaf_rn(v, v, sq);
            }
        }
    }
    __syncwarp();
}

template <bool Fast>
__device__ __forceinline__ void smem_norm_store(Array y, const float *smem, size_t start, size_t n,
                                                unsigned lane, float rms, float inv, bool f32_div,
                                                const float *__restrict__ weight,
                                                const float *__restrict__ bias) {
    if (!f32_div && y.type == BF16 && ((n & 7) == 0)) {
        uint16_t *yp = static_cast<uint16_t *>(y.data) + start;
        if ((((uintptr_t)yp & 15) == 0) && (!weight || (((uintptr_t)weight & 15) == 0)) &&
            (!bias || (((uintptr_t)bias & 15) == 0))) {
            size_t n8 = n >> 3;
            uint4 *y4 = reinterpret_cast<uint4 *>(yp);
            const float4 *w4 = reinterpret_cast<const float4 *>(weight);
            const float4 *b4 = reinterpret_cast<const float4 *>(bias);
            for (size_t j = lane; j < n8; j += 32) {
                size_t base = j << 3;
                float4 va = reinterpret_cast<const float4 *>(smem + base)[0];
                float4 vb = reinterpret_cast<const float4 *>(smem + base + 4)[0];
                float v[8];
                if constexpr (Fast) {
                    v[0] = va.x * inv; v[1] = va.y * inv; v[2] = va.z * inv; v[3] = va.w * inv;
                    v[4] = vb.x * inv; v[5] = vb.y * inv; v[6] = vb.z * inv; v[7] = vb.w * inv;
                } else {
                    v[0] = __fmul_rn(va.x, inv); v[1] = __fmul_rn(va.y, inv);
                    v[2] = __fmul_rn(va.z, inv); v[3] = __fmul_rn(va.w, inv);
                    v[4] = __fmul_rn(vb.x, inv); v[5] = __fmul_rn(vb.y, inv);
                    v[6] = __fmul_rn(vb.z, inv); v[7] = __fmul_rn(vb.w, inv);
                }
                if (w4) {
                    float4 wa = __ldg(w4 + j * 2), wb = __ldg(w4 + j * 2 + 1);
                    if constexpr (Fast) {
                        v[0] *= wa.x; v[1] *= wa.y; v[2] *= wa.z; v[3] *= wa.w;
                        v[4] *= wb.x; v[5] *= wb.y; v[6] *= wb.z; v[7] *= wb.w;
                    } else {
                        v[0] = __fmul_rn(v[0], wa.x); v[1] = __fmul_rn(v[1], wa.y);
                        v[2] = __fmul_rn(v[2], wa.z); v[3] = __fmul_rn(v[3], wa.w);
                        v[4] = __fmul_rn(v[4], wb.x); v[5] = __fmul_rn(v[5], wb.y);
                        v[6] = __fmul_rn(v[6], wb.z); v[7] = __fmul_rn(v[7], wb.w);
                    }
                }
                if (b4) {
                    float4 ba = __ldg(b4 + j * 2), bb = __ldg(b4 + j * 2 + 1);
                    if constexpr (Fast) {
                        v[0] += ba.x; v[1] += ba.y; v[2] += ba.z; v[3] += ba.w;
                        v[4] += bb.x; v[5] += bb.y; v[6] += bb.z; v[7] += bb.w;
                    } else {
                        v[0] = __fadd_rn(v[0], ba.x); v[1] = __fadd_rn(v[1], ba.y);
                        v[2] = __fadd_rn(v[2], ba.z); v[3] = __fadd_rn(v[3], ba.w);
                        v[4] = __fadd_rn(v[4], bb.x); v[5] = __fadd_rn(v[5], bb.y);
                        v[6] = __fadd_rn(v[6], bb.z); v[7] = __fadd_rn(v[7], bb.w);
                    }
                }
                y4[j] = uint4{pack_bf16x2(encode(v[0]), encode(v[1])),
                              pack_bf16x2(encode(v[2]), encode(v[3])),
                              pack_bf16x2(encode(v[4]), encode(v[5])),
                              pack_bf16x2(encode(v[6]), encode(v[7]))};
            }
            return;
        }
    }
    for (size_t j = lane; j < n; j += 32) {
        float v = smem[j];
        if constexpr (Fast) {
            v = f32_div ? (v / rms) : (v * inv);
            if (weight) v *= __ldg(weight + j);
            if (bias) v += __ldg(bias + j);
        } else {
            v = f32_div ? __fdiv_rn(v, rms) : __fmul_rn(v, inv);
            if (weight) v = __fmul_rn(v, __ldg(weight + j));
            if (bias) v = __fadd_rn(v, __ldg(bias + j));
        }
        y.write(start + j, v);
    }
}

template <bool Fast>
__device__ __forceinline__ void reduce_smem_impl(Array x, Array y, float *smem, size_t n,
                                                 operation op, float eps,
                                                 const float *__restrict__ weight,
                                                 const float *__restrict__ bias) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x;
    bool layer = (op == LAYERNORM);
    size_t start = row * n;

    float mean = 0.0f, sq = 0.0f;
    if (x.type == BF16) {
        const uint16_t *xp = static_cast<const uint16_t *>(x.data) + start;
        if ((((uintptr_t)xp & 15) == 0) && ((n & 7) == 0)) {
            size_t n8 = n >> 3;
            const uint4 *x4 = reinterpret_cast<const uint4 *>(xp);
            for (size_t j = lane; j < n8; j += 32) {
                uint4 v = __ldg(x4 + j);
                float f[8];
                unpack_bf16x8_col(v, f, 1);
                size_t base = j << 3;
#pragma unroll
                for (int i = 0; i < 8; i++) {
                    smem[base + i] = f[i];
                    if constexpr (Fast) {
                        mean += f[i];
                        if (!layer) sq = __fmaf_rn(f[i], f[i], sq);
                    }
                }
            }
        } else {
            for (size_t j = lane; j < n; j += 32) {
                float v = decode(__ldg(xp + j));
                smem[j] = v;
                if constexpr (Fast) {
                    mean += v;
                    if (!layer) sq = __fmaf_rn(v, v, sq);
                }
            }
        }
    } else {
        for (size_t j = lane; j < n; j += 32) {
            float v = x.read(start + j);
            smem[j] = v;
            if constexpr (Fast) {
                mean += v;
                if (!layer) sq = __fmaf_rn(v, v, sq);
            }
        }
    }
    __syncwarp();

    float rms = 0.0f, inv = 0.0f;
    if constexpr (Fast) {
        if (op != RMSNORM) {
            mean = warp_sum(mean) / float(n);
            if (op == GLOBAL_AVG) {
                if (!lane) y.write(row, mean);
                return;
            }
            sq = 0.0f;
            for (size_t j = lane; j < n; j += 32) {
                float c = smem[j] - mean;
                smem[j] = c;
                sq = __fmaf_rn(c, c, sq);
            }
            __syncwarp();
        }
        sq = warp_sum(sq);
        rms = sqrtf(sq / float(n) + eps);
        inv = 1.0f / rms;
    } else {
        if (op != RMSNORM) {
            if (lane == 0) mean = __fdiv_rn(smem_exact_sum(smem, n), float(n));
            mean = __shfl_sync(0xffffffff, mean, 0);
            if (op == GLOBAL_AVG) {
                if (lane == 0) y.write(row, mean);
                return;
            }
        }
        if (layer) {
            for (size_t j = lane; j < n; j += 32) smem[j] = __fsub_rn(smem[j], mean);
            __syncwarp();
        }
        if (lane == 0) {
            float sum = smem_exact_sum_sq(smem, n);
            rms = sqrtf(__fadd_rn(__fdiv_rn(sum, float(n)), eps));
            inv = __fdiv_rn(1.0f, rms);
        }
        rms = __shfl_sync(0xffffffff, rms, 0);
        inv = __shfl_sync(0xffffffff, inv, 0);
    }

    smem_norm_store<Fast>(y, smem, start, n, lane, rms, inv, layer && (x.type == F32), weight,
                          bias);
}

template <bool Fast>
__device__ __forceinline__ void
fused_add_reduce_smem_impl(Array a, Array b, Array add_out, Array norm_out, float *smem, size_t n,
                           operation op, float eps, const float *__restrict__ weight,
                           const float *__restrict__ bias) {
    size_t row = blockIdx.x;
    unsigned lane = threadIdx.x;
    bool layer = (op == LAYERNORM);
    size_t start = row * n;

    float mean = 0.0f, sq = 0.0f;
    smem_load_add<Fast>(a, b, add_out, smem, start, n, lane, layer, mean, sq);

    float inv = 0.0f;
    if constexpr (Fast) {
        if (layer) {
            mean = warp_sum(mean) / float(n);
            sq = 0.0f;
            for (size_t j = lane; j < n; j += 32) {
                float c = smem[j] - mean;
                smem[j] = c;
                sq = __fmaf_rn(c, c, sq);
            }
            __syncwarp();
        }
        sq = warp_sum(sq);
        inv = 1.0f / sqrtf(sq / float(n) + eps);
    } else {
        if (layer) {
            if (lane == 0) mean = __fdiv_rn(smem_exact_sum(smem, n), float(n));
            mean = __shfl_sync(0xffffffff, mean, 0);
            for (size_t j = lane; j < n; j += 32) smem[j] = __fsub_rn(smem[j], mean);
            __syncwarp();
        }
        if (lane == 0) {
            float sum = smem_exact_sum_sq(smem, n);
            float rms = sqrtf(__fadd_rn(__fdiv_rn(sum, float(n)), eps));
            inv = __fdiv_rn(1.0f, rms);
        }
        inv = __shfl_sync(0xffffffff, inv, 0);
    }

    smem_norm_store<Fast>(norm_out, smem, start, n, lane, 1.0f, inv, false, weight, bias);
}

template <bool Fast> void math_ops_generic(const Call &c) {
    const step &s = c.s;
    const tensor &x = c.arg(0), &y = c.y, &w = s.weight;
    if (s.op == LINEAR) {
        size_t n = w.dim[0], k = w.dim[1], m = y.count / n;
        product_generic<Fast, Dense>(c, x, w, y, m, n, k);
    } else if (s.op == CONV) {
        product_generic<Fast, Image>(c, x, w, y, y.dim[2] * y.dim[3], w.dim[0] / s.groups,
                                     w.count / w.dim[0], s.groups);
    } else if (s.op == DEPTHWISE || s.op == POOL) {
        launch_windows<Fast>(c);
    } else if (s.op == ATTENTION) {
        attention_generic<Fast>(c);
    } else {
        size_t n = s.op == GLOBAL_AVG ? x.dim[2] * x.dim[3] : x.dim[x.rank - 1];
        size_t rows = x.count / n;
        reduce_warp<Fast><<<blocks(rows * 32), 256, 0, c.stream>>>(
            x, y, rows, n, s.op, s.eps, static_cast<float *>(w.data),
            static_cast<float *>(s.bias.data));
    }
}
} // namespace
