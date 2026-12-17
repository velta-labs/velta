// Kernel arguments shared by backend.mm (C++) and shaders.metal (MSL). The host
// fills pointers with GPU addresses and passes each struct by value. Keep 64-bit
// fields first so both compilers produce the same layout.
#ifndef VELTA_METAL_ABI_HPP
#define VELTA_METAL_ABI_HPP

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define PTR(T) device T *
#else
#include <stdint.h>
#define PTR(T) uint64_t
#endif

// Storage codes match `storage` in runtime/kernels.h.
enum { T_F32 = 0, T_I32 = 1, T_BOOL = 2, T_BF16 = 3, T_Q8 = 4, T_RETURN = 5, T_Q4 = 6 };
enum { U_RELU = 0, U_RELU6, U_SILU, U_MISH, U_TANH, U_GELU, U_GELU_TANH, U_LUT, U_NEG };
enum { B_ADD = 0, B_MUL = 1, B_LE = 2 };
enum { M_COPY1 = 0, M_COPY2 = 1, M_COPY4 = 2, M_ROUND = 3 }; // M_ROUND: fp32 to BF16
enum { R_LAYER = 0, R_RMS = 1, R_AVG = 2 };
enum { ATT_TG = 4096 }; // longest score row kept in threadgroup memory
enum { M_Q4_GROUP = 64 }; // must match Q4_GROUP in runtime/kernels.h

// Epilogue bit flags for fused projections (fast mode).
enum {
    EP_SCALE = 1u << 0,
    EP_BIAS = 1u << 1,
    EP_RES_ADD = 1u << 2,
    EP_ACT = 1u << 3,
    EP_ACT_LUT = 1u << 4,
    EP_BF16 = 1u << 5,
    EP_RELU = 1u << 6,
};

struct Status {
#ifdef __METAL_VERSION__
    atomic_uint error;
#else
    uint32_t error;
#endif
    uint32_t step;
};

struct MoveArgs {
    PTR(uchar) x;
    PTR(uchar) y;
    uint32_t count, mode, rank, xbase, ybase, pad;
    uint32_t dim[8], xs[8], ys[8];
};

struct UnaryArgs {
    PTR(uchar) x;
    PTR(uchar) y;
    PTR(ushort) lut;
    uint32_t count, xtype, ytype, op;
};

struct BinaryArgs {
    PTR(uchar) a;
    PTR(uchar) b;
    PTR(uchar) y;
    uint32_t count, atype, btype, ytype, op, rank, aflat, bflat;
    uint32_t dim[8], as[8], bs[8];
};

struct RopeArgs {
    PTR(uchar) x;
    PTR(uchar) cos;
    PTR(uchar) sin;
    PTR(uchar) y;
    uint32_t count, H, T, D, xtype, ctype, stype, ytype;
    uint32_t ch, ct, cd, sh, st, sd;
};

struct GatherArgs {
    PTR(uchar) x;
    PTR(int) ids;
    PTR(uchar) y;
    PTR(float) scale;
    PTR(Status) status;
    uint32_t count, rows, n, xtype, step, pad;
};

struct CheckArgs {
    PTR(int) ids;
    PTR(uint) seen;
    PTR(Status) status;
    uint32_t count, limit, step, pad;
};

struct ScatterArgs {
    PTR(uchar) src;
    PTR(int) ids;
    PTR(uchar) y;
    PTR(Status) status;
    uint32_t total, n, nids, limit, mode, pad;
};

// Linear (conv == 0) or grouped convolution as an implicit GEMM. Rows m are
// tokens or output pixels, columns n output channels within group z, and k
// runs over input features or (channel, kernel row, kernel column).
struct GemmArgs {
    PTR(uchar) x;
    PTR(uchar) w;
    PTR(float) scale;
    PTR(ushort) qscale;
    PTR(float) bias;
    PTR(uchar) y;
    PTR(uchar) ep_scale;
    PTR(uchar) ep_bias;
    PTR(uchar) ep_res;
    PTR(ushort) ep_lut;
    uint64_t sh, sw, ph, pw;
    uint32_t M, N, K, xtype, wtype, ytype, ym, yn;
    uint32_t conv, wide, H, W, OW, kh, kw, xg;
    uint32_t ep_flags, ep_scale_type, ep_bias_type, ep_res_type, ep_act_op, ep_pad;
};

struct WindowArgs {
    PTR(uchar) x;
    PTR(uchar) w;
    PTR(float) scale;
    PTR(float) bias;
    PTR(uchar) y;
    uint64_t sh, sw, ph, pw;
    uint32_t count, H, W, OH, OW, kh, kw, pool, xtype, wtype, ytype, wide;
};

struct ReduceArgs {
    PTR(uchar) x;
    PTR(uchar) b_in;
    PTR(uchar) sum_out;
    PTR(float) w;
    PTR(float) b;
    PTR(uchar) y;
    uint32_t rows, n, xtype, btype, sum_type, ytype, op, divide;
    float eps, nf;
};

struct AttnArgs {
    PTR(uchar) q;
    PTR(uchar) k;
    PTR(uchar) v;
    PTR(uchar) mask;
    PTR(uchar) y;
    PTR(ushort) lut;
    PTR(float) scratch;
    uint32_t H, T, S, D, DV, groups, qtype, ktype, vtype, ytype, causal, has_mask;
    uint32_t mh, mt, ms, R; // R query rows per threadgroup
    float scale;
    uint32_t perm_out; // write (1, T, H, DV) when set, else (1, H, T, DV)
};

#undef PTR
#endif
