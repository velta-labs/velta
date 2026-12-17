// Velta Metal kernels. backend.mm prepends abi.hpp and compiles this source twice:
// exact (VELTA_FAST=0, safe math, no contraction) and fast (VELTA_FAST=1, relaxed
// math). See docs/arithmetic.md for the rules the exact library implements.
#include <metal_stdlib>
using namespace metal;

#if !VELTA_FAST
#pragma METAL fp contract(off)
#endif

constant uint EXP = 0x7f800000u;
constant uint QNAN = 0x7fc00000u;
constant uint NEG_INF = 0xff800000u;

inline uint fbits(float x) { return as_type<uint>(x); }
inline float fval(uint u) { return as_type<float>(u); }
inline bool is_nan(float x) { return (fbits(x) & 0x7fffffffu) > EXP; }
inline bool is_finite_f(float x) { return (fbits(x) & EXP) != EXP; }
inline float negf(float x) { return fval(fbits(x) ^ 0x80000000u); }

// Rule 2: NaN becomes 0x7fc0, otherwise round to nearest even at bit 16.
inline ushort encode(float x) {
    uint u = fbits(x);
    if ((u & 0x7fffffffu) > EXP) return 0x7fc0;
    return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
inline float decode(ushort b) { return fval(uint(b) << 16); }

// Ordered comparisons on bits. The GPU flushes subnormal operands of float compares.
inline int order(float x) {
    uint u = fbits(x);
    return (u & 0x80000000u) ? -int(u & 0x7fffffffu) : int(u);
}
inline bool fgt(float a, float b) { return !is_nan(a) && !is_nan(b) && order(a) > order(b); }
inline bool fle(float a, float b) { return !is_nan(a) && !is_nan(b) && order(a) <= order(b); }

// ---------------------------------------------------------------------------
// IEEE binary32 in integer arithmetic with gradual underflow. Apple GPUs flush
// subnormal operands and results, and sqrt is not correctly rounded, so the
// exact library falls back to these whenever the hardware result could differ.

inline ulong shift_round(ulong q, int sh) {
    if (sh <= 0) return q << uint(-sh);
    if (sh >= 64) return 0;
    ulong rest = q & ((ulong(1) << uint(sh)) - 1), mid = ulong(1) << uint(sh - 1);
    q >>= uint(sh);
    if (rest > mid || (rest == mid && (q & 1))) q++;
    return q;
}

inline float pack(uint sign, ulong q, int e2) {
    if (!q) return fval(sign);
    int top = 63 - int(clz(q));
    int e = top + e2 + 127;
    if (e >= 255) return fval(sign | EXP);
    if (e >= 1) {
        ulong m = shift_round(q, top - 23);
        if (m >> 24) {
            m >>= 1;
            if (++e >= 255) return fval(sign | EXP);
        }
        return fval(sign | (uint(e) << 23) | (uint(m) & 0x7fffffu));
    }
    return fval(sign | uint(shift_round(q, -149 - e2)));
}

inline uint unpack(uint u, thread int &e) {
    uint exp = (u >> 23) & 0xffu, m = u & 0x7fffffu;
    if (exp) {
        e = int(exp);
        return m | 0x800000u;
    }
    int s = int(clz(m)) - 8;
    e = 1 - s;
    return m << uint(s);
}

float soft_mul(float a, float b) {
    uint ua = fbits(a), ub = fbits(b), sign = (ua ^ ub) & 0x80000000u;
    uint aa = ua & 0x7fffffffu, ab = ub & 0x7fffffffu;
    if (aa > EXP || ab > EXP) return fval(QNAN);
    if (aa == EXP || ab == EXP) return aa && ab ? fval(sign | EXP) : fval(QNAN);
    if (!aa || !ab) return fval(sign);
    int ea, eb;
    ulong q = ulong(unpack(aa, ea)) * ulong(unpack(ab, eb));
    return pack(sign, q, ea + eb - 300);
}

float soft_add(float a, float b) {
    uint ua = fbits(a), ub = fbits(b);
    uint aa = ua & 0x7fffffffu, ab = ub & 0x7fffffffu;
    if (aa > EXP || ab > EXP) return fval(QNAN);
    if (aa == EXP) return ab == EXP && ((ua ^ ub) >> 31) ? fval(QNAN) : a;
    if (ab == EXP) return b;
    if (!aa && !ab) return fval(ua & ub);
    if (!aa) return b;
    if (!ab) return a;
    if (aa < ab) {
        uint t = ua;
        ua = ub;
        ub = t;
        t = aa;
        aa = ab;
        ab = t;
    }
    int ea, eb;
    ulong big = ulong(unpack(aa, ea)) << 30, small = ulong(unpack(ab, eb)) << 30;
    int d = ea - eb;
    if (d >= 63)
        small = 1;
    else if (d > 0) {
        ulong lost = small & ((ulong(1) << uint(d)) - 1);
        small = (small >> uint(d)) | (lost ? 1 : 0);
    }
    ulong sum;
    if ((ua ^ ub) >> 31) {
        sum = big - small;
        if (!sum) return 0.0f;
    } else
        sum = big + small;
    return pack(ua & 0x80000000u, sum, ea - 180);
}

float soft_div(float a, float b) {
    uint ua = fbits(a), ub = fbits(b), sign = (ua ^ ub) & 0x80000000u;
    uint aa = ua & 0x7fffffffu, ab = ub & 0x7fffffffu;
    if (aa > EXP || ab > EXP || (aa == EXP && ab == EXP) || (!aa && !ab)) return fval(QNAN);
    if (aa == EXP || !ab) return fval(sign | EXP);
    if (!aa || ab == EXP) return fval(sign);
    int ea, eb;
    ulong num = ulong(unpack(aa, ea)) << 40, den = unpack(ab, eb);
    ulong q = num / den;
    q |= (num - q * den) ? 1 : 0;
    return pack(sign, q, ea - eb - 40);
}

float soft_sqrt(float a) {
    uint u = fbits(a);
    if ((u & 0x7fffffffu) > EXP || (u > 0x80000000u)) return fval(QNAN);
    if (!(u & 0x7fffffffu) || u == EXP) return a;
    int e;
    ulong s = unpack(u, e);
    e -= 150;
    if (e & 1) {
        s <<= 1;
        e -= 1;
    }
    ulong n = s << 30, root = 0, bit = ulong(1) << 54;
    while (bit > n) bit >>= 2;
    while (bit) {
        if (n >= root + bit) {
            n -= root + bit;
            root = (root >> 1) + bit;
        } else
            root >>= 1;
        bit >>= 2;
    }
    return pack(0, root | (n ? 1 : 0), (e - 30) / 2);
}

#if VELTA_FAST
inline float xadd(float a, float b) { return a + b; }
inline float xmul(float a, float b) { return a * b; }
inline float xmac(float s, float a, float b) { return fma(a, b, s); }
inline float xdiv(float a, float b) { return a / b; }
inline float xsqrt(float a) { return sqrt(a); }
#else
inline bool subnormal(uint u) { return !(u & EXP) && (u << 1); }

inline float xmul(float a, float b) {
    float r = a * b;
    uint ua = fbits(a), ub = fbits(b), ur = fbits(r);
    if (subnormal(ua) || subnormal(ub) || (!(ur & 0x7f000000u) && (ua << 1) && (ub << 1)))
        r = soft_mul(a, b);
    return r;
}

inline float xadd(float a, float b) {
    float r = a + b;
    uint ua = fbits(a), ub = fbits(b), ur = fbits(r);
    if (subnormal(ua) || subnormal(ub) || (!(ur & EXP) && ((ua | ub) << 1))) r = soft_add(a, b);
    return r;
}

inline float xmac(float s, float a, float b) {
    float p = a * b, r = s + p;
    uint m = min(min(fbits(a) & EXP, fbits(b) & EXP),
                 min(min(fbits(s) & EXP, fbits(p) & 0x7f000000u), fbits(r) & EXP));
    return m ? r : xadd(s, xmul(a, b));
}
inline float xdiv(float a, float b) { return soft_div(a, b); }
inline float xsqrt(float a) { return soft_sqrt(a); }
#endif

// ---------------------------------------------------------------------------
// Typed access. RETURN holds fp32 results that every reader rounds to BF16.

inline float readf(const device uchar *p, uint type, uint i) {
    if (type == T_BF16) return decode(((const device ushort *)p)[i]);
    float x = fval(((const device uint *)p)[i]);
    return type == T_RETURN ? decode(encode(x)) : x;
}

inline ushort readbits(const device uchar *p, uint type, uint i) {
    return type == T_BF16 ? ((const device ushort *)p)[i] : encode(fval(((const device uint *)p)[i]));
}

inline void writef(device uchar *p, uint type, uint i, float v) {
    if (type == T_BF16)
        ((device ushort *)p)[i] = encode(v);
    else
        ((device uint *)p)[i] = fbits(v);
}

inline void report(device Status *s, uint code, uint step) {
    uint expected = 0;
    while (!atomic_compare_exchange_weak_explicit(&s->error, &expected, code, memory_order_relaxed,
                                                  memory_order_relaxed))
        if (expected) return;
    s->step = step;
}

// ---------------------------------------------------------------------------
// Movement: y[map_y(i)] = x[map_x(i)] over a shape of up to eight dimensions.

kernel void k_move(constant MoveArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                   uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < a.count; i += grid) {
        uint xo = a.xbase, yo = a.ybase, r = i;
        if (!a.rank) {
            xo += i;
            yo += i;
        }
        for (uint j = a.rank; j--;) {
            uint c = r % a.dim[j];
            r /= a.dim[j];
            xo += c * a.xs[j];
            yo += c * a.ys[j];
        }
        if (a.mode == M_COPY1)
            a.y[yo] = a.x[xo];
        else if (a.mode == M_COPY2)
            ((device ushort *)a.y)[yo] = ((const device ushort *)a.x)[xo];
        else if (a.mode == M_COPY4)
            ((device uint *)a.y)[yo] = ((const device uint *)a.x)[xo];
        else
            ((device ushort *)a.y)[yo] = encode(fval(((const device uint *)a.x)[xo]));
    }
}

// ---------------------------------------------------------------------------
// Elementwise operations & fused RoPE.

inline float erf_approx(float x) {
    float ax = fabs(x), t = 1.0f / (1.0f + 0.3275911f * ax);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t - 0.284496736f) * t +
                  0.254829592f) * t;
    return copysign(1.0f - poly * precise::exp(-ax * ax), x);
}

inline float log1p_approx(float u) {
    float w = 1.0f + u;
    return w == 1.0f ? u : precise::log(w) * (u / (w - 1.0f));
}

inline float unary_f32(uint op, float x) {
    bool neg = (fbits(x) & 0x80000000u) && (fbits(x) << 1) && !is_nan(x);
    switch (op) {
    case U_RELU:
        return neg ? 0.0f : x;
    case U_RELU6:
        return neg ? 0.0f : fgt(x, 6.0f) ? 6.0f : x;
    case U_SILU:
        return x / (1.0f + precise::exp(-x));
    case U_MISH:
        return x * precise::tanh(fgt(x, 20.0f) ? x : log1p_approx(precise::exp(x)));
    case U_TANH:
        return precise::tanh(x);
    case U_GELU:
        return x * (0.5f + 0.5f * erf_approx(x * 0.70710678118654752f));
    case U_GELU_TANH: {
        float z = clamp(x, -8.0f, 8.0f);
        return x * (0.5f + 0.5f * precise::tanh(0.7978845608f * z * (1.0f + 0.044715f * z * z)));
    }
    default:
        return negf(x);
    }
}

kernel void k_unary(constant UnaryArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                    uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < a.count; i += grid) {
        if (a.op == U_LUT)
            ((device ushort *)a.y)[i] = a.lut[readbits(a.x, a.xtype, i)];
        else
            writef(a.y, a.ytype, i, unary_f32(a.op, readf(a.x, a.xtype, i)));
    }
}

kernel void k_binary(constant BinaryArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                     uint grid [[threads_per_grid]]) {
    for (uint i = gid; i < a.count; i += grid) {
        uint l = i, r = i;
        if (!a.aflat || !a.bflat) {
            uint rest = i, li = 0, ri = 0;
            for (uint j = a.rank; j--;) {
                uint c = rest % a.dim[j];
                rest /= a.dim[j];
                li += c * a.as[j];
                ri += c * a.bs[j];
            }
            if (!a.aflat) l = li;
            if (!a.bflat) r = ri;
        }
        if (a.op == B_LE) {
            bool v;
            if (a.atype == T_I32)
                v = ((const device int *)a.a)[l] <= ((const device int *)a.b)[r];
            else if (a.atype == T_BOOL)
                v = (a.a[l] != 0) <= (a.b[r] != 0);
            else
                v = fle(readf(a.a, a.atype, l), readf(a.b, a.btype, r));
            a.y[i] = v;
        } else {
            float x = readf(a.a, a.atype, l), y = readf(a.b, a.btype, r);
            writef(a.y, a.ytype, i, a.op == B_ADD ? xadd(x, y) : xmul(x, y));
        }
    }
}

#if VELTA_FAST
// Fused RoPE: y = x * cos + rotate_half(x) * sin over shape (1, H, T, D).
kernel void k_rope(constant RopeArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                   uint grid [[threads_per_grid]]) {
    uint half_d = a.D >> 1;
    for (uint i = gid; i < a.count; i += grid) {
        uint d = i % a.D;
        uint row = i / a.D;
        uint t = row % a.T;
        uint h = row / a.T;
        uint base = row * a.D;
        float xv = readf(a.x, a.xtype, base + d);
        float cv = readf(a.cos, a.ctype, h * a.ch + t * a.ct + d * a.cd);
        float sv = readf(a.sin, a.stype, h * a.sh + t * a.st + d * a.sd);
        float rx = d < half_d ? negf(readf(a.x, a.xtype, base + d + half_d))
                              : readf(a.x, a.xtype, base + d - half_d);
        float p1 = xv * cv, p2 = rx * sv;
        if (a.xtype != T_F32) {
            p1 = decode(encode(p1));
            p2 = decode(encode(p2));
        }
        writef(a.y, a.ytype, base + d, p1 + p2);
    }
}
#endif

// ---------------------------------------------------------------------------
// Gather and in-place update.

kernel void k_gather(constant GatherArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                     uint grid [[threads_per_grid]]) {
    uint n = max(a.n, 1u), total = a.count * n;
    for (uint i = gid; i < total; i += grid) {
        uint e = i / n, j = i % n;
        int index = a.ids[e];
        if (index < 0 || uint(index) >= a.rows) {
            if (!j) report(a.status, 1, a.step);
            continue;
        }
        if (!a.n) continue;
        uint src = uint(index) * a.n + j;
        if (a.xtype == T_Q8)
            ((device ushort *)a.y)[i] =
                encode(xmul(float(((const device char *)a.x)[src]), a.scale[index]));
        else if (a.xtype == T_BF16)
            ((device ushort *)a.y)[i] = ((const device ushort *)a.x)[src];
        else if (a.xtype == T_BOOL)
            a.y[i] = a.x[src];
        else
            ((device uint *)a.y)[i] = ((const device uint *)a.x)[src];
    }
}

kernel void k_check(constant CheckArgs &a [[buffer(0)]], uint tid [[thread_index_in_threadgroup]],
                    uint size [[threads_per_threadgroup]]) {
    threadgroup atomic_uint bad;
    if (!tid) atomic_store_explicit(&bad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < a.count; i += size)
        if (a.ids[i] < 0 || uint(a.ids[i]) >= a.limit)
            atomic_store_explicit(&bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (atomic_load_explicit(&bad, memory_order_relaxed)) {
        if (!tid) report(a.status, 1, a.step);
        return;
    }
    device atomic_uint *seen = (device atomic_uint *)a.seen;
    for (uint i = tid; i < a.count; i += size)
        atomic_store_explicit(seen + a.ids[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_device);
    for (uint i = tid; i < a.count; i += size)
        if (atomic_fetch_add_explicit(seen + a.ids[i], 1u, memory_order_relaxed))
            atomic_store_explicit(&bad, 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    if (!tid && atomic_load_explicit(&bad, memory_order_relaxed)) report(a.status, 2, a.step);
}

kernel void k_scatter(constant ScatterArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                      uint grid [[threads_per_grid]]) {
    if (atomic_load_explicit(&a.status->error, memory_order_relaxed)) return;
    for (uint i = gid; i < a.total; i += grid) {
        uint c = i % a.n, t = i / a.n, j = t % a.nids, row = t / a.nids;
        int index = a.ids[j];
        if (index < 0 || uint(index) >= a.limit) continue;
        uint dst = (row * a.limit + uint(index)) * a.n + c;
        if (a.mode == M_COPY2)
            ((device ushort *)a.y)[dst] = ((const device ushort *)a.src)[i];
        else if (a.mode == M_COPY4)
            ((device uint *)a.y)[dst] = ((const device uint *)a.src)[i];
        else
            ((device ushort *)a.y)[dst] = encode(fval(((const device uint *)a.src)[i]));
    }
}

// ---------------------------------------------------------------------------
// Exact subnormal screen.

inline bool tiny(float x) { return (fbits(x) & 0x7fffffffu) - 1u < 0x25ffffffu; }

#if VELTA_FAST
#define MAC(s, a, b, checked) fma(a, b, s)
#else
#define MAC(s, a, b, checked) ((checked) ? xmac(s, a, b) : (s) + (a) * (b))
#endif

// ---------------------------------------------------------------------------
// Projections: Linear and implicit-GEMM Conv2d.

#define BK 32

inline long window_coord(uint o, uint tap, ulong stride, ulong pad, uint limit, uint wide) {
    if (wide) {
        long c = long(o) * long(stride) + long(tap) - long(pad);
        return c >= 0 && c < long(limit) ? c : -1;
    }
    int c = int(o * uint(stride) + tap) - int(pad);
    return c >= 0 && c < int(limit) ? long(c) : -1;
}

inline float gemm_x(constant GemmArgs &a, uint m, uint k, uint g) {
    if (!a.conv) return readf(a.x, a.xtype, m * a.K + k);
    uint area = a.kh * a.kw, c = k / area, t = k % area;
    long row = window_coord(m / a.OW, t / a.kw, a.sh, a.ph, a.H, a.wide);
    long col = window_coord(m % a.OW, t % a.kw, a.sw, a.pw, a.W, a.wide);
    if (row < 0 || col < 0) return 0.0f;
    return readf(a.x, a.xtype, g * a.xg + (c * a.H + uint(row)) * a.W + uint(col));
}

inline float gemm_w(constant GemmArgs &a, uint n, uint k) {
    if (a.wtype == T_Q4) {
        uint byte = a.w[n * ((a.K + 1) / 2) + k / 2];
        uint bits = (k & 1) ? byte >> 4 : byte & 15u;
        return float(int(bits ^ 8u) - 8);
    }
    if (a.wtype == T_Q8) return float(((const device char *)a.w)[n * a.K + k]);
    return fval(((const device uint *)a.w)[n * a.K + k]);
}

// Fast channel/tap decomposition with special cases for 1x1 and 3x3 kernels.
inline void conv_tap(uint k, uint area, uint kw, thread uint &ch, thread uint &kr, thread uint &kq) {
    if (area == 1u) {
        ch = k;
        kr = 0;
        kq = 0;
    } else if (area == 9u && kw == 3u) {
        ch = k / 9u;
        uint tap = k - ch * 9u;
        kr = tap / 3u;
        kq = tap - kr * 3u;
    } else {
        ch = k / area;
        uint tap = k - ch * area;
        kr = tap / kw;
        kq = tap - kr * kw;
    }
}

#if VELTA_FAST
inline float round_bf16(float v) { return decode(encode(v)); }

inline float relu_f32(float x) {
    bool neg = (fbits(x) & 0x80000000u) && (fbits(x) << 1) && !is_nan(x);
    return neg ? 0.0f : x;
}

inline float apply_epilogue_base(constant GemmArgs &a, float v, uint ch) {
    if (a.scale) v *= a.scale[ch];
    if (a.bias) v += a.bias[ch];
    return v;
}

inline float apply_epilogue_relu(constant GemmArgs &a, float v, uint ch, uint idx) {
    if (a.scale) v *= a.scale[ch];
    if (a.bias) v += a.bias[ch];
    if (a.ep_flags) {
        bool bf = (a.ep_flags & EP_BF16) != 0u;
        if (a.ep_flags & EP_SCALE) {
            if (bf) v = round_bf16(v);
            v *= readf(a.ep_scale, a.ep_scale_type, ch);
        }
        if (a.ep_flags & EP_BIAS) {
            if (bf) v = round_bf16(v);
            v += readf(a.ep_bias, a.ep_bias_type, ch);
        }
        if (a.ep_flags & EP_RES_ADD) {
            if (bf) v = round_bf16(v);
            v += readf(a.ep_res, a.ep_res_type, idx);
        }
        if (a.ep_flags & EP_RELU) {
            if (bf) v = round_bf16(v);
            v = relu_f32(v);
        }
    }
    return v;
}

inline float apply_epilogue(constant GemmArgs &a, float v, uint ch, uint idx) {
    v = apply_epilogue_relu(a, v, ch, idx);
    if (a.ep_flags & EP_ACT) {
        if (a.ep_flags & EP_ACT_LUT)
            v = decode(a.ep_lut[encode(v)]);
        else {
            if (a.ep_flags & EP_BF16) v = round_bf16(v);
            v = unary_f32(a.ep_act_op, v);
        }
    }
    return v;
}
#endif

// Small-M exact (and fast conv M<=4) projection: 4 x 128 tile.
template <int BM, int BN, int TM, int TN>
kernel void k_gemm(constant GemmArgs &a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                   uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CT = BN / TN, NT = (BM / TM) * CT;
    threadgroup float xs[BK][BM], ws[BK][BN];
    threadgroup atomic_uint risky;
    uint g = group.z, m0 = group.x * BM, n0 = group.y * BN;
    uint tx = tid % CT, ty = tid / CT;
    uint nbase = g * a.N;
    bool q4 = a.wtype == T_Q4;
    uint groups = (a.K + uint(M_Q4_GROUP) - 1u) / uint(M_Q4_GROUP);
    float acc[TM][TN], part[TM][TN];
    for (int i = 0; i < TM; i++)
        for (int j = 0; j < TN; j++) acc[i][j] = part[i][j] = 0.0f;
    if (!tid) atomic_store_explicit(&risky, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < a.K; k0 += BK) {
        bool mine = false;
        for (int e = int(tid); e < BM * BK; e += NT) {
            uint k = k0 + uint(e % BK), m = m0 + uint(e / BK);
            float v = m < a.M && k < a.K ? gemm_x(a, m, k, g) : 0.0f;
            mine |= tiny(v);
            xs[e % BK][e / BK] = v;
        }
        for (int e = int(tid); e < BN * BK; e += NT) {
            uint k = k0 + uint(e % BK), n = n0 + uint(e / BK);
            float v = n < a.N && k < a.K ? gemm_w(a, nbase + n, k) : 0.0f;
            mine |= tiny(v);
            ws[e % BK][e / BK] = v;
        }
        if (mine) atomic_store_explicit(&risky, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool checked = atomic_load_explicit(&risky, memory_order_relaxed);
        (void)checked;
        int kmax = int(min(uint(BK), a.K - k0));
        for (int kk = 0; kk < kmax; kk++) {
            float xv[TM], wv[TN];
            for (int i = 0; i < TM; i++) xv[i] = xs[kk][ty * TM + i];
            for (int j = 0; j < TN; j++) wv[j] = ws[kk][tx * TN + j];
            for (int i = 0; i < TM; i++)
                for (int j = 0; j < TN; j++) part[i][j] = MAC(part[i][j], xv[i], wv[j], checked);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q4 && ((k0 + BK) % uint(M_Q4_GROUP) == 0 || k0 + BK >= a.K)) {
            uint q = k0 / uint(M_Q4_GROUP);
            for (int j = 0; j < TN; j++) {
                uint n = n0 + tx * TN + uint(j);
                float s = n < a.N ? decode(a.qscale[(nbase + n) * groups + q]) : 0.0f;
                for (int i = 0; i < TM; i++) {
                    acc[i][j] = xadd(acc[i][j], xmul(part[i][j], s));
                    part[i][j] = 0.0f;
                }
            }
        }
    }
    for (int j = 0; j < TN; j++) {
        uint n = n0 + tx * TN + uint(j);
        if (n >= a.N) continue;
        for (int i = 0; i < TM; i++) {
            uint m = m0 + ty * TM + uint(i);
            if (m >= a.M) continue;
            float v = q4 ? acc[i][j] : part[i][j];
            uint idx = m * a.ym + (nbase + n) * a.yn;
#if VELTA_FAST
            v = apply_epilogue(a, v, nbase + n, idx);
#else
            if (a.scale) v = xmul(v, a.scale[nbase + n]);
            if (a.bias) v = xadd(v, a.bias[nbase + n]);
#endif
            writef(a.y, a.ytype, idx, v);
        }
    }
}

template [[host_name("k_gemm_4x128")]] kernel void k_gemm<4, 128, 4, 1>(constant GemmArgs &,
                                                                         uint3, uint);
#undef BK

// Main exact tile: 64 x 64 outputs, 256 threads of 4 x 4 held in float4 rows.
// EBK=16 keeps threadgroup memory at 8.7 KB (3x occupancy per core). Conv2d
// maps lanes along pixels (pm = tid % 64) for coalesced NCHW loads; Linear
// uses vectorized 4-wide loads. Accumulation remains strictly ascending in k.
#define EBK 16
#define XLD 68
inline void row_mac_checked(thread float4 &acc, float x, float4 w) {
    acc = float4(xmac(acc.x, x, w.x), xmac(acc.y, x, w.y), xmac(acc.z, x, w.z), xmac(acc.w, x, w.w));
}

inline float4 row_q4(float4 acc, float4 part, float4 s) {
    return float4(xadd(acc.x, xmul(part.x, s.x)), xadd(acc.y, xmul(part.y, s.y)),
                  xadd(acc.z, xmul(part.z, s.z)), xadd(acc.w, xmul(part.w, s.w)));
}

kernel void k_gemm_64(constant GemmArgs &a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float xs[EBK * XLD], ws[EBK * XLD]; // [k][m] and [k][n]
    threadgroup atomic_uint risky;
    uint g = group.z, m0 = group.x * 64, n0 = group.y * 64, nbase = g * a.N;
    uint tx = tid % 16, ty = tid / 16;
    bool q4 = a.wtype == T_Q4;
    uint groups = (a.K + uint(M_Q4_GROUP) - 1u) / uint(M_Q4_GROUP);
    float4 p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
    float4 t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;

    // Conv2d pixel coordinates: 64 lanes across m, 4 threads across k (coalesced along W).
    uint pm = tid & 63u, dk0 = tid >> 6u;
    uint m_px = m0 + pm;
    bool direct = a.conv && !a.wide;
    int py0 = 0, px0 = 0;
    if (direct && m_px < a.M) {
        py0 = int((m_px / a.OW) * uint(a.sh)) - int(a.ph);
        px0 = int((m_px % a.OW) * uint(a.sw)) - int(a.pw);
    }
    uint area = a.kh * a.kw, hw = a.H * a.W;

    // Linear & W vectorized staging: 4 groups of 4 elements per row (EBK=16), 64 rows -> 1 row/tid!
    uint col4 = (tid & 3u) * 4u, row_v = tid >> 2u;
    bool x_vec4 = !a.conv && ((a.K & 3u) == 0u) &&
                  ((a.xtype == T_BF16 && ((ulong(a.x) & 7u) == 0u)) ||
                   (a.xtype == T_F32 && ((ulong(a.x) & 15u) == 0u)));
    bool x_vec2 = !a.conv && ((a.K & 3u) == 0u) && a.xtype == T_BF16 && ((ulong(a.x) & 3u) == 0u);
    bool w_vec = (a.K & 3u) == 0u;

    if (!tid) atomic_store_explicit(&risky, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0; k0 < a.K; k0 += EBK) {
        bool mine = false;
        // Stage X tile [k][m]
        if (a.conv) {
            uint ch = 0, kr = 0, kq = 0;
            if (direct && k0 + dk0 < a.K) conv_tap(k0 + dk0, area, a.kw, ch, kr, kq);
            for (uint dk = dk0; dk < EBK; dk += 4u) {
                uint k = k0 + dk;
                float v = 0.0f;
                if (m_px < a.M && k < a.K) {
                    if (direct) {
                        int row = py0 + int(kr), col = px0 + int(kq);
                        if (uint(row) < a.H && uint(col) < a.W)
                            v = readf(a.x, a.xtype, g * a.xg + ch * hw + uint(row) * a.W + uint(col));
                    } else {
                        v = gemm_x(a, m_px, k, g);
                    }
                }
                mine |= tiny(v);
                xs[dk * XLD + pm] = v;
                if (direct && dk + 4u < EBK) {
                    if (area == 1u) {
                        ch += 4u;
                    } else {
                        kq += 4u;
                        while (kq >= a.kw) {
                            kq -= a.kw;
                            if (++kr >= a.kh) {
                                kr = 0;
                                ch++;
                            }
                        }
                    }
                }
            }
        } else {
            uint m = m0 + row_v, k = k0 + col4;
            float4 xv = 0.0f;
            if (x_vec4 && m < a.M && k + 4u <= a.K) {
                if (a.xtype == T_BF16) {
                    ushort4 u = ((const device ushort4 *)a.x)[(m * a.K + k) >> 2];
                    xv = float4(decode(u.x), decode(u.y), decode(u.z), decode(u.w));
                } else {
                    xv = ((const device float4 *)a.x)[(m * a.K + k) >> 2];
                }
            } else if (x_vec2 && m < a.M && k + 4u <= a.K) {
                uint p2 = (m * a.K + k) >> 1;
                ushort2 u0 = ((const device ushort2 *)a.x)[p2];
                ushort2 u1 = ((const device ushort2 *)a.x)[p2 + 1u];
                xv = float4(decode(u0.x), decode(u0.y), decode(u1.x), decode(u1.y));
            } else if (m < a.M) {
                if (k + 0u < a.K) xv.x = readf(a.x, a.xtype, m * a.K + k + 0u);
                if (k + 1u < a.K) xv.y = readf(a.x, a.xtype, m * a.K + k + 1u);
                if (k + 2u < a.K) xv.z = readf(a.x, a.xtype, m * a.K + k + 2u);
                if (k + 3u < a.K) xv.w = readf(a.x, a.xtype, m * a.K + k + 3u);
            }
            mine |= tiny(xv.x) || tiny(xv.y) || tiny(xv.z) || tiny(xv.w);
            xs[(col4 + 0u) * XLD + row_v] = xv.x;
            xs[(col4 + 1u) * XLD + row_v] = xv.y;
            xs[(col4 + 2u) * XLD + row_v] = xv.z;
            xs[(col4 + 3u) * XLD + row_v] = xv.w;
        }
        // Stage W tile [k][n]
        {
            uint n = n0 + row_v, k = k0 + col4;
            float4 wv = 0.0f;
            if (w_vec && n < a.N && k + 4u <= a.K) {
                uint wn = nbase + n;
                if (a.wtype == T_Q8) {
                    char4 c4 = ((const device char4 *)a.w)[(wn * a.K + k) >> 2];
                    wv = float4(c4);
                } else if (a.wtype == T_Q4) {
                    uint q4s = a.K >> 1;
                    uchar2 b2 = ((const device uchar2 *)a.w)[(wn * q4s + (k >> 1)) >> 1];
                    wv = float4(float(int((b2.x & 15u) ^ 8u) - 8), float(int((b2.x >> 4) ^ 8u) - 8),
                                float(int((b2.y & 15u) ^ 8u) - 8), float(int((b2.y >> 4) ^ 8u) - 8));
                } else {
                    wv = ((const device float4 *)a.w)[(wn * a.K + k) >> 2];
                }
            } else if (n < a.N) {
                if (k + 0u < a.K) wv.x = gemm_w(a, nbase + n, k + 0u);
                if (k + 1u < a.K) wv.y = gemm_w(a, nbase + n, k + 1u);
                if (k + 2u < a.K) wv.z = gemm_w(a, nbase + n, k + 2u);
                if (k + 3u < a.K) wv.w = gemm_w(a, nbase + n, k + 3u);
            }
            mine |= tiny(wv.x) || tiny(wv.y) || tiny(wv.z) || tiny(wv.w);
            ws[(col4 + 0u) * XLD + row_v] = wv.x;
            ws[(col4 + 1u) * XLD + row_v] = wv.y;
            ws[(col4 + 2u) * XLD + row_v] = wv.z;
            ws[(col4 + 3u) * XLD + row_v] = wv.w;
        }

        if (mine) atomic_store_explicit(&risky, 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        bool checked = atomic_load_explicit(&risky, memory_order_relaxed);
        uint kmax = min(uint(EBK), a.K - k0);
        if (!checked && kmax == EBK) {
            #pragma unroll
            for (uint kk = 0; kk < EBK; kk++) {
                float4 x = *(const threadgroup float4 *)(xs + kk * XLD + ty * 4);
                float4 w = *(const threadgroup float4 *)(ws + kk * XLD + tx * 4);
                p0 = p0 + x.x * w;
                p1 = p1 + x.y * w;
                p2 = p2 + x.z * w;
                p3 = p3 + x.w * w;
            }
        } else if (!checked) {
            for (uint kk = 0; kk < kmax; kk++) {
                float4 x = *(const threadgroup float4 *)(xs + kk * XLD + ty * 4);
                float4 w = *(const threadgroup float4 *)(ws + kk * XLD + tx * 4);
                p0 = p0 + x.x * w;
                p1 = p1 + x.y * w;
                p2 = p2 + x.z * w;
                p3 = p3 + x.w * w;
            }
        } else {
            for (uint kk = 0; kk < kmax; kk++) {
                float4 x = *(const threadgroup float4 *)(xs + kk * XLD + ty * 4);
                float4 w = *(const threadgroup float4 *)(ws + kk * XLD + tx * 4);
                row_mac_checked(p0, x.x, w);
                row_mac_checked(p1, x.y, w);
                row_mac_checked(p2, x.z, w);
                row_mac_checked(p3, x.w, w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (q4 && ((k0 + EBK) % uint(M_Q4_GROUP) == 0 || k0 + EBK >= a.K)) {
            float sc[4];
            for (uint j = 0; j < 4; j++) {
                uint n = n0 + tx * 4 + j;
                sc[j] =
                    n < a.N ? decode(a.qscale[(nbase + n) * groups + k0 / uint(M_Q4_GROUP)]) : 0.0f;
            }
            float4 s4 = float4(sc[0], sc[1], sc[2], sc[3]);
            t0 = row_q4(t0, p0, s4);
            t1 = row_q4(t1, p1, s4);
            t2 = row_q4(t2, p2, s4);
            t3 = row_q4(t3, p3, s4);
            p0 = p1 = p2 = p3 = 0.0f;
        }
    }
    if (q4) {
        p0 = t0;
        p1 = t1;
        p2 = t2;
        p3 = t3;
    }
    float4 rows[4] = {p0, p1, p2, p3};
    for (uint i = 0; i < 4; i++) {
        uint m = m0 + ty * 4 + i;
        if (m >= a.M) continue;
        for (uint j = 0; j < 4; j++) {
            uint n = n0 + tx * 4 + j;
            if (n >= a.N) continue;
            float v = rows[i][j];
            if (a.scale) v = xmul(v, a.scale[nbase + n]);
            if (a.bias) v = xadd(v, a.bias[nbase + n]);
            writef(a.y, a.ytype, m * a.ym + (nbase + n) * a.yn, v);
        }
    }
}
#undef EBK
#undef XLD

#if VELTA_FAST
constant float Q4_F32[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  5.0f,  6.0f,  7.0f,
    -8.0f, -7.0f, -6.0f, -5.0f, -4.0f, -3.0f, -2.0f, -1.0f,
};

// ---------------------------------------------------------------------------
// Fast SIMD-cooperative decode GEMV (M <= 4, Linear).
// 4 SIMD groups per threadgroup (128 threads), 1 output channel per SIMD group.
// All 32 lanes split K with vectorized char4 / uchar / float4 loads + simd_sum.

static inline float4 gemv_load_x4(constant GemmArgs &a, bool x_vec, uint m, uint k) {
    if (x_vec) {
        if (a.xtype == T_BF16) {
            ushort4 u = ((const device ushort4 *)a.x)[(m * a.K + k) >> 2];
            return float4(decode(u.x), decode(u.y), decode(u.z), decode(u.w));
        }
        return ((const device float4 *)a.x)[(m * a.K + k) >> 2];
    }
    return float4(readf(a.x, a.xtype, m * a.K + k), readf(a.x, a.xtype, m * a.K + k + 1u),
                  readf(a.x, a.xtype, m * a.K + k + 2u), readf(a.x, a.xtype, m * a.K + k + 3u));
}

// Retry one row in group order so opposite contributions can cancel before overflow.
static inline float gemv_q4_ordered(constant GemmArgs &a, const device uchar *wrow,
                                    uint n, uint m, uint groups, uint lane) {
    float acc = 0.0f;
    for (uint g = 0; g < groups; g++) {
        uint base = g * uint(M_Q4_GROUP);
        float part = 0.0f;
        for (uint j = lane; j < uint(M_Q4_GROUP) && base + j < a.K; j += 32u) {
            uint k = base + j;
            uchar byte = wrow[k >> 1];
            float w = Q4_F32[(k & 1u) ? (byte >> 4) : (byte & 15u)];
            part = fma(readf(a.x, a.xtype, m * a.K + k), w, part);
        }
        acc += simd_sum(part) * decode(a.qscale[n * groups + g]);
    }
    return acc;
}

kernel void k_gemv(constant GemmArgs &a [[buffer(0)]], uint3 group [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
    uint n = group.x * 4u + sg;
    if (n >= a.N) return;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    uint M = a.M;
    bool x_vec = ((a.K & 3u) == 0u) &&
                 ((a.xtype == T_BF16 && ((ulong(a.x) & 7u) == 0u)) ||
                  (a.xtype == T_F32 && ((ulong(a.x) & 15u) == 0u)));

    if (a.wtype == T_Q4) {
        // 8 lanes per group-64 (4 groups per SIMD step): vectorized uchar4 + ushort4 loads,
        // 3-step 8-lane shuffle sums each group before applying its scale.
        uint groups = (a.K + uint(M_Q4_GROUP) - 1u) / uint(M_Q4_GROUP), q4s = (a.K + 1u) / 2u;
        const device uchar *wrow = a.w + ulong(n) * q4s;
        bool q4_vec = x_vec && ((a.K & 7u) == 0u) && ((ulong(a.w) & 3u) == 0u);
        uint sub = lane & 7u, grp_off = lane >> 3;
        for (uint g4 = 0; g4 < groups; g4 += 4u) {
            uint g = g4 + grp_off;
            uint k = g * uint(M_Q4_GROUP) + sub * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (g < groups && k < a.K) {
                if (q4_vec && k + 8u <= a.K) {
                    uchar4 b4 = ((const device uchar4 *)wrow)[k >> 3];
                    float4 wlo = float4(Q4_F32[b4.x & 15u], Q4_F32[b4.x >> 4],
                                        Q4_F32[b4.y & 15u], Q4_F32[b4.y >> 4]);
                    float4 whi = float4(Q4_F32[b4.z & 15u], Q4_F32[b4.z >> 4],
                                        Q4_F32[b4.w & 15u], Q4_F32[b4.w >> 4]);
                    d0 = dot(gemv_load_x4(a, true, 0u, k), wlo) +
                         dot(gemv_load_x4(a, true, 0u, k + 4u), whi);
                    if (M > 1u)
                        d1 = dot(gemv_load_x4(a, true, 1u, k), wlo) +
                             dot(gemv_load_x4(a, true, 1u, k + 4u), whi);
                    if (M > 2u)
                        d2 = dot(gemv_load_x4(a, true, 2u, k), wlo) +
                             dot(gemv_load_x4(a, true, 2u, k + 4u), whi);
                    if (M > 3u)
                        d3 = dot(gemv_load_x4(a, true, 3u, k), wlo) +
                             dot(gemv_load_x4(a, true, 3u, k + 4u), whi);
                } else {
                    for (uint j = 0; j < 8u && k + j < a.K; j++) {
                        uint kj = k + j;
                        uchar byte = wrow[kj >> 1];
                        float wv = Q4_F32[(kj & 1u) ? (byte >> 4) : (byte & 15u)];
                        d0 = fma(readf(a.x, a.xtype, kj), wv, d0);
                        if (M > 1u) d1 = fma(readf(a.x, a.xtype, a.K + kj), wv, d1);
                        if (M > 2u) d2 = fma(readf(a.x, a.xtype, 2u * a.K + kj), wv, d2);
                        if (M > 3u) d3 = fma(readf(a.x, a.xtype, 3u * a.K + kj), wv, d3);
                    }
                }
            }
            d0 += simd_shuffle_xor(d0, 4u);
            d0 += simd_shuffle_xor(d0, 2u);
            d0 += simd_shuffle_xor(d0, 1u);
            if (M > 1u) {
                d1 += simd_shuffle_xor(d1, 4u);
                d1 += simd_shuffle_xor(d1, 2u);
                d1 += simd_shuffle_xor(d1, 1u);
            }
            if (M > 2u) {
                d2 += simd_shuffle_xor(d2, 4u);
                d2 += simd_shuffle_xor(d2, 2u);
                d2 += simd_shuffle_xor(d2, 1u);
            }
            if (M > 3u) {
                d3 += simd_shuffle_xor(d3, 4u);
                d3 += simd_shuffle_xor(d3, 2u);
                d3 += simd_shuffle_xor(d3, 1u);
            }
            if (sub == 0u && g < groups) {
                float sc = decode(a.qscale[n * groups + g]);
                acc0 = fma(d0, sc, acc0);
                if (M > 1u) acc1 = fma(d1, sc, acc1);
                if (M > 2u) acc2 = fma(d2, sc, acc2);
                if (M > 3u) acc3 = fma(d3, sc, acc3);
            }
        }
        acc0 = simd_sum(acc0);
        if (M > 1u) acc1 = simd_sum(acc1);
        if (M > 2u) acc2 = simd_sum(acc2);
        if (M > 3u) acc3 = simd_sum(acc3);
        // simd_sum broadcasts the result, so all lanes take the same branch.
        bool bad = !isfinite(acc0) || (M > 1u && !isfinite(acc1)) ||
                   (M > 2u && !isfinite(acc2)) || (M > 3u && !isfinite(acc3));
        if (bad) {
            acc0 = gemv_q4_ordered(a, wrow, n, 0u, groups, lane);
            if (M > 1u) acc1 = gemv_q4_ordered(a, wrow, n, 1u, groups, lane);
            if (M > 2u) acc2 = gemv_q4_ordered(a, wrow, n, 2u, groups, lane);
            if (M > 3u) acc3 = gemv_q4_ordered(a, wrow, n, 3u, groups, lane);
        }
    } else if (a.wtype == T_Q8 && (a.K & 3u) == 0u) {
        const device char4 *wrow = (const device char4 *)(a.w + ulong(n) * a.K);
        uint k4n = a.K >> 2;
        for (uint k4 = lane; k4 < k4n; k4 += 32u) {
            float4 wf = float4(wrow[k4]);
            uint k = k4 << 2;
            acc0 += dot(gemv_load_x4(a, x_vec, 0u, k), wf);
            if (M > 1u) acc1 += dot(gemv_load_x4(a, x_vec, 1u, k), wf);
            if (M > 2u) acc2 += dot(gemv_load_x4(a, x_vec, 2u, k), wf);
            if (M > 3u) acc3 += dot(gemv_load_x4(a, x_vec, 3u, k), wf);
        }
        acc0 = simd_sum(acc0);
        if (M > 1u) acc1 = simd_sum(acc1);
        if (M > 2u) acc2 = simd_sum(acc2);
        if (M > 3u) acc3 = simd_sum(acc3);
    } else if (a.wtype == T_F32 && (a.K & 3u) == 0u) {
        const device float4 *wrow = (const device float4 *)(a.w + ulong(n) * a.K * 4u);
        uint k4n = a.K >> 2;
        for (uint k4 = lane; k4 < k4n; k4 += 32u) {
            float4 wf = wrow[k4];
            uint k = k4 << 2;
            acc0 += dot(gemv_load_x4(a, x_vec, 0u, k), wf);
            if (M > 1u) acc1 += dot(gemv_load_x4(a, x_vec, 1u, k), wf);
            if (M > 2u) acc2 += dot(gemv_load_x4(a, x_vec, 2u, k), wf);
            if (M > 3u) acc3 += dot(gemv_load_x4(a, x_vec, 3u, k), wf);
        }
        acc0 = simd_sum(acc0);
        if (M > 1u) acc1 = simd_sum(acc1);
        if (M > 2u) acc2 = simd_sum(acc2);
        if (M > 3u) acc3 = simd_sum(acc3);
    } else {
        for (uint k = lane; k < a.K; k += 32u) {
            float w = gemm_w(a, n, k);
            acc0 = fma(readf(a.x, a.xtype, k), w, acc0);
            if (M > 1u) acc1 = fma(readf(a.x, a.xtype, a.K + k), w, acc1);
            if (M > 2u) acc2 = fma(readf(a.x, a.xtype, 2u * a.K + k), w, acc2);
            if (M > 3u) acc3 = fma(readf(a.x, a.xtype, 3u * a.K + k), w, acc3);
        }
        acc0 = simd_sum(acc0);
        if (M > 1u) acc1 = simd_sum(acc1);
        if (M > 2u) acc2 = simd_sum(acc2);
        if (M > 3u) acc3 = simd_sum(acc3);
    }

    if (lane == 0u) {
        float vals[4] = {acc0, acc1, acc2, acc3};
        for (uint m = 0; m < M; m++) {
            uint idx = m * a.ym + n * a.yn;
            writef(a.y, a.ytype, idx, apply_epilogue(a, vals[m], n, idx));
        }
    }
}

// ---------------------------------------------------------------------------
// Fast projections on SIMD-group matrices, specialized for Linear vs Conv2d.
// Linear uses LD=32 (bfloat, 8 KB smem, 11.4 TFLOP/s on M5) or BK=16/LD=20
// (float, 10.2 KB smem, 11.3 TFLOP/s), with direct-from-register epilogue.
// Conv2d stages X in [k][m] layout (xs[dk * 68 + pm]) for coalesced NCHW loads
// and zero bank conflicts on write, with padded OSTR=68 half-tile epilogue.

#if VELTA_BFLOAT
constant ushort Q4_BF16[16] = {
    0x0000, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40a0, 0x40c0, 0x40e0,
    0xc100, 0xc0e0, 0xc0c0, 0xc0a0, 0xc080, 0xc040, 0xc000, 0xbf80,
};
inline bfloat bf_from_bits(ushort u) { return as_type<bfloat>(u); }
inline bfloat bf_from_int(float x) { return as_type<bfloat>(ushort(fbits(x) >> 16)); }
#endif

template <typename T> inline T to_tile(float x) { return T(x); }
#if VELTA_BFLOAT
template <> inline bfloat to_tile<bfloat>(float x) { return as_type<bfloat>(encode(x)); }
#endif

template <typename T> inline T load_tile_x(const device uchar *p, uint type, uint i) {
    return to_tile<T>(readf(p, type, i));
}
#if VELTA_BFLOAT
template <> inline bfloat load_tile_x<bfloat>(const device uchar *p, uint type, uint i) {
    if (type == T_BF16) return bf_from_bits(((const device ushort *)p)[i]);
    return as_type<bfloat>(encode(fval(((const device uint *)p)[i])));
}
#endif

template <typename T> inline T load_tile_i(float x) { return T(x); }
#if VELTA_BFLOAT
template <> inline bfloat load_tile_i<bfloat>(float x) { return bf_from_int(x); }
#endif

template <typename T> inline T load_q4_nib(uint nib) { return T(Q4_F32[nib]); }
#if VELTA_BFLOAT
template <> inline bfloat load_q4_nib<bfloat>(uint nib) { return bf_from_bits(Q4_BF16[nib]); }
#endif

inline bool can_vec_bf16(const device uchar *p, uint type, uint stride) {
    return (stride & 3u) == 0u &&
           ((type == T_BF16 && ((ulong(p) & 3u) == 0u)) ||
            (type == T_F32 && ((ulong(p) & 15u) == 0u)));
}

template <typename T, int BM, int TBK, int TLD, int NT>
inline void stage_lin_x(constant GemmArgs &a, threadgroup T *xs, uint m0, uint k0, uint tid,
                        bool x_vec) {
    constexpr uint K4 = uint(TBK) / 4u;
    uint col4 = (tid % K4) * 4u, r0 = tid / K4;
    constexpr uint rstep = uint(NT) / K4;
    for (uint r = r0; r < uint(BM); r += rstep) {
        uint m = m0 + r, k = k0 + col4;
        if (x_vec && m < a.M && k + 4u <= a.K) {
            if (a.xtype == T_BF16) {
                uint p2 = (m * a.K + k) >> 1;
                ushort2 u0 = ((const device ushort2 *)a.x)[p2];
                ushort2 u1 = ((const device ushort2 *)a.x)[p2 + 1u];
#if VELTA_BFLOAT
                if (sizeof(T) == 2) {
                    *(threadgroup ushort4 *)(xs + r * uint(TLD) + col4) =
                        ushort4(u0.x, u0.y, u1.x, u1.y);
                } else
#endif
                {
                    xs[r * uint(TLD) + col4 + 0u] = to_tile<T>(decode(u0.x));
                    xs[r * uint(TLD) + col4 + 1u] = to_tile<T>(decode(u0.y));
                    xs[r * uint(TLD) + col4 + 2u] = to_tile<T>(decode(u1.x));
                    xs[r * uint(TLD) + col4 + 3u] = to_tile<T>(decode(u1.y));
                }
            } else {
                float4 f4 = ((const device float4 *)a.x)[(m * a.K + k) >> 2];
                xs[r * uint(TLD) + col4 + 0u] = to_tile<T>(f4.x);
                xs[r * uint(TLD) + col4 + 1u] = to_tile<T>(f4.y);
                xs[r * uint(TLD) + col4 + 2u] = to_tile<T>(f4.z);
                xs[r * uint(TLD) + col4 + 3u] = to_tile<T>(f4.w);
            }
        } else {
            for (uint j = 0; j < 4u; j++)
                xs[r * uint(TLD) + col4 + j] =
                    (m < a.M && k + j < a.K) ? load_tile_x<T>(a.x, a.xtype, m * a.K + k + j)
                                             : T(0.0f);
        }
    }
}

template <typename T, bool Q4, int BN, int TBK, int TLD, int NT>
inline void stage_w(constant GemmArgs &a, threadgroup T *ws, uint n0, uint nbase, uint k0, uint tid,
                    bool w_vec) {
    constexpr uint K4 = uint(TBK) / 4u;
    uint col4 = (tid % K4) * 4u, r0 = tid / K4;
    constexpr uint rstep = uint(NT) / K4;
    for (uint r = r0; r < uint(BN); r += rstep) {
        uint n = n0 + r, k = k0 + col4;
        if (w_vec && n < a.N && k + 4u <= a.K) {
            uint wn = nbase + n;
            if (Q4) {
                uint q4s = a.K >> 1;
                uchar2 b2 = ((const device uchar2 *)a.w)[(wn * q4s + (k >> 1)) >> 1];
                ws[r * uint(TLD) + col4 + 0u] = load_q4_nib<T>(b2.x & 15u);
                ws[r * uint(TLD) + col4 + 1u] = load_q4_nib<T>(b2.x >> 4);
                ws[r * uint(TLD) + col4 + 2u] = load_q4_nib<T>(b2.y & 15u);
                ws[r * uint(TLD) + col4 + 3u] = load_q4_nib<T>(b2.y >> 4);
            } else if (a.wtype == T_Q8) {
                char4 c4 = ((const device char4 *)a.w)[(wn * a.K + k) >> 2];
                ws[r * uint(TLD) + col4 + 0u] = load_tile_i<T>(float(c4.x));
                ws[r * uint(TLD) + col4 + 1u] = load_tile_i<T>(float(c4.y));
                ws[r * uint(TLD) + col4 + 2u] = load_tile_i<T>(float(c4.z));
                ws[r * uint(TLD) + col4 + 3u] = load_tile_i<T>(float(c4.w));
            } else {
                float4 f4 = ((const device float4 *)a.w)[(wn * a.K + k) >> 2];
                ws[r * uint(TLD) + col4 + 0u] = to_tile<T>(f4.x);
                ws[r * uint(TLD) + col4 + 1u] = to_tile<T>(f4.y);
                ws[r * uint(TLD) + col4 + 2u] = to_tile<T>(f4.z);
                ws[r * uint(TLD) + col4 + 3u] = to_tile<T>(f4.w);
            }
        } else {
            for (uint j = 0; j < 4u; j++)
                ws[r * uint(TLD) + col4 + j] =
                    (n < a.N && k + j < a.K) ? to_tile<T>(gemm_w(a, nbase + n, k + j)) : T(0.0f);
        }
    }
}

#define ZERO(i, j) simdgroup_float8x8 c##i##j = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define ZERO4(i) ZERO(i, 0) ZERO(i, 1) ZERO(i, 2) ZERO(i, 3)
#define TOTAL(i, j) simdgroup_float8x8 t##i##j = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#define TOTAL4(i) TOTAL(i, 0) TOTAL(i, 1) TOTAL(i, 2) TOTAL(i, 3)
#define MAC8(i, j) simdgroup_multiply_accumulate(c##i##j, x##i, w##j, c##i##j);
#define MAC8x4(i) MAC8(i, 0) MAC8(i, 1) MAC8(i, 2) MAC8(i, 3)
#define FOLD(i, j)                                                                         \
    {                                                                                      \
        thread float2 &tv = reinterpret_cast<thread float2 &>(t##i##j.thread_elements());  \
        thread float2 &cv = reinterpret_cast<thread float2 &>(c##i##j.thread_elements());  \
        tv = fma(cv, sc[j], tv);                                                           \
        cv = 0.0f;                                                                         \
    }
#define FOLD4(i) FOLD(i, 0) FOLD(i, 1) FOLD(i, 2) FOLD(i, 3)
#define TAKE(i, j) c##i##j = t##i##j;
#define TAKE4(i) TAKE(i, 0) TAKE(i, 1) TAKE(i, 2) TAKE(i, 3)

#define WRITE_LIN_FN(i, j, EPFN)                                                                \
    {                                                                                           \
        uint mr = m_sg + (i) * 8u + fm;                                                         \
        if (mr < a.M) {                                                                         \
            thread float2 &cv = reinterpret_cast<thread float2 &>(c##i##j.thread_elements());   \
            uint nc0 = n_sg + (j) * 8u + fn;                                                    \
            if (nc0 < a.N) {                                                                    \
                uint idx0 = mr * a.ym + nc0;                                                    \
                writef(a.y, a.ytype, idx0, EPFN(a, cv.x, nc0, idx0));                           \
            }                                                                                   \
            if (nc0 + 1u < a.N) {                                                               \
                uint idx1 = mr * a.ym + nc0 + 1u;                                               \
                writef(a.y, a.ytype, idx1, EPFN(a, cv.y, nc0 + 1u, idx1));                      \
            }                                                                                   \
        }                                                                                       \
    }
#define WRITE_LIN4_FN(i, EPFN) \
    WRITE_LIN_FN(i, 0, EPFN) WRITE_LIN_FN(i, 1, EPFN) WRITE_LIN_FN(i, 2, EPFN) WRITE_LIN_FN(i, 3, EPFN)

inline float ep_plain(constant GemmArgs &a, float v, uint ch, uint) {
    return apply_epilogue_base(a, v, ch);
}

// Lean 64 x 64 Linear MMA (non-Q4: 4 SGs of 32 x 32, 128 threads).
// Templated on HAS_EP so the hot plain-linear path has zero epilogue register bloat.
template <typename T, int TBK, int TLD, bool HAS_EP>
kernel void k_mma_lin64(constant GemmArgs &a [[buffer(0)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup T xs[64 * TLD];
    alignas(16) threadgroup T ws[64 * TLD];
    uint m0 = group.x * 64u, n0 = group.y * 64u;
    uint sm = sg >> 1, sn = sg & 1u;
    uint fm = ((lane >> 4) << 2) | ((lane & 7u) >> 1);
    uint fn = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    bool x_vec = can_vec_bf16(a.x, a.xtype, a.K);
    bool w_vec = (a.K & 3u) == 0u;

    ZERO4(0) ZERO4(1) ZERO4(2) ZERO4(3)
    const threadgroup T *xp = xs + sm * 32u * uint(TLD), *wp = ws + sn * 32u * uint(TLD);

    for (uint k0 = 0; k0 < a.K; k0 += uint(TBK)) {
        stage_lin_x<T, 64, TBK, TLD, 128>(a, xs, m0, k0, tid, x_vec);
        stage_w<T, false, 64, TBK, TLD, 128>(a, ws, n0, 0u, k0, tid, w_vec);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < uint(TBK); kk += 8u) {
            simdgroup_matrix<T, 8, 8> x0, x1, x2, x3, w0, w1, w2, w3;
            simdgroup_load(x0, xp + 0u * uint(TLD) + kk, uint(TLD));
            simdgroup_load(x1, xp + 8u * uint(TLD) + kk, uint(TLD));
            simdgroup_load(x2, xp + 16u * uint(TLD) + kk, uint(TLD));
            simdgroup_load(x3, xp + 24u * uint(TLD) + kk, uint(TLD));
            simdgroup_load(w0, wp + 0u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            simdgroup_load(w1, wp + 8u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            simdgroup_load(w2, wp + 16u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            simdgroup_load(w3, wp + 24u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            MAC8x4(0) MAC8x4(1) MAC8x4(2) MAC8x4(3)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint m_sg = m0 + sm * 32u, n_sg = n0 + sn * 32u;
    if (HAS_EP) {
        WRITE_LIN4_FN(0, apply_epilogue)
        WRITE_LIN4_FN(1, apply_epilogue)
        WRITE_LIN4_FN(2, apply_epilogue)
        WRITE_LIN4_FN(3, apply_epilogue)
    } else {
        WRITE_LIN4_FN(0, ep_plain)
        WRITE_LIN4_FN(1, ep_plain)
        WRITE_LIN4_FN(2, ep_plain)
        WRITE_LIN4_FN(3, ep_plain)
    }
}

// Lean 16 x 32 per-SG Linear MMA: supports (64x32, 128t) for M=33..64 / small grid
// (reads W only ONCE for M<=64!) and (64x64, 256t) for Q4 with zero register spills.
template <typename T, bool Q4, int BM, int BN, int TBK, int TLD, bool HAS_EP>
kernel void k_mma_lin_sub(constant GemmArgs &a [[buffer(0)]],
                          uint3 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    constexpr int SM = BM / 16, SN = BN / 32, NT = SM * SN * 32;
    alignas(16) threadgroup T xs[BM * TLD];
    alignas(16) threadgroup T ws[BN * TLD];
    threadgroup float sc_smem[Q4 ? BN : 1];
    uint m0 = group.x * uint(BM), n0 = group.y * uint(BN);
    uint sm = sg / uint(SN), sn = sg % uint(SN),
         groups = (a.K + uint(M_Q4_GROUP) - 1u) / uint(M_Q4_GROUP);
    uint fm = ((lane >> 4) << 2) | ((lane & 7u) >> 1);
    uint fn = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    bool x_vec = can_vec_bf16(a.x, a.xtype, a.K);
    bool w_vec = (a.K & 3u) == 0u;

    ZERO4(0) ZERO4(1)
    TOTAL4(0) TOTAL4(1)
    const threadgroup T *xp = xs + sm * 16u * uint(TLD), *wp = ws + sn * 32u * uint(TLD);

    for (uint k0 = 0; k0 < a.K; k0 += uint(TBK)) {
        bool do_fold = Q4 && ((k0 + uint(TBK)) % uint(M_Q4_GROUP) == 0u || k0 + uint(TBK) >= a.K);
        stage_lin_x<T, BM, TBK, TLD, NT>(a, xs, m0, k0, tid, x_vec);
        stage_w<T, Q4, BN, TBK, TLD, NT>(a, ws, n0, 0u, k0, tid, w_vec);
        if (do_fold && tid < uint(BN)) {
            uint n = n0 + tid;
            sc_smem[tid] = n < a.N ? decode(a.qscale[n * groups + k0 / uint(M_Q4_GROUP)]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < uint(TBK); kk += 8u) {
            simdgroup_matrix<T, 8, 8> x0, x1, w0, w1, w2, w3;
            simdgroup_load(x0, xp + 0u * uint(TLD) + kk, uint(TLD));
            simdgroup_load(x1, xp + 8u * uint(TLD) + kk, uint(TLD));
            simdgroup_load(w0, wp + 0u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            simdgroup_load(w1, wp + 8u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            simdgroup_load(w2, wp + 16u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            simdgroup_load(w3, wp + 24u * uint(TLD) + kk, uint(TLD), ulong2(0, 0), true);
            MAC8x4(0) MAC8x4(1)
        }
        if (do_fold) {
            float2 sc[4];
            for (uint j = 0; j < 4u; j++) {
                uint off = sn * 32u + j * 8u + fn;
                sc[j] = float2(sc_smem[off], sc_smem[off + 1u]);
            }
            FOLD4(0) FOLD4(1)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (Q4) {
        TAKE4(0) TAKE4(1)
    }
    uint m_sg = m0 + sm * 16u, n_sg = n0 + sn * 32u;
    if (HAS_EP) {
        WRITE_LIN4_FN(0, apply_epilogue)
        WRITE_LIN4_FN(1, apply_epilogue)
    } else {
        WRITE_LIN4_FN(0, ep_plain)
        WRITE_LIN4_FN(1, ep_plain)
    }
}

// Lean 64 x 64 Conv2d MMA (4 SGs of 32 x 32, 128 threads):
// Stages X coalesced along pixel lanes (pm = tid & 63) into [m][k] for direct
// non-transposed simdgroup_load, with padded OSTR=68 half-tile epilogue.
template <typename T, int TBK, int WLD>
kernel void k_mma_conv64(constant GemmArgs &a [[buffer(0)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint OSTR = 68u;
    constexpr uint XW_BYTES = 2u * 64u * uint(WLD) * sizeof(T);
    constexpr uint OUT_BYTES = 32u * OSTR * sizeof(float);
    constexpr uint SMEM_BYTES = XW_BYTES > OUT_BYTES ? XW_BYTES : OUT_BYTES;
    alignas(16) threadgroup uchar smem_raw[SMEM_BYTES];
    threadgroup T *xs = (threadgroup T *)smem_raw;
    threadgroup T *ws = xs + 64u * uint(WLD);

    uint g = group.z, m0 = group.x * 64u, n0 = group.y * 64u, nbase = g * a.N;
    uint sm = sg >> 1, sn = sg & 1u;
    uint pm = tid & 63u, dk0 = tid >> 6u;
    uint m_px = m0 + pm;
    bool direct = !a.wide;
    int py0 = 0, px0 = 0;
    if (direct && m_px < a.M) {
        py0 = int((m_px / a.OW) * uint(a.sh)) - int(a.ph);
        px0 = int((m_px % a.OW) * uint(a.sw)) - int(a.pw);
    }
    uint area = a.kh * a.kw, hw = a.H * a.W;
    bool is_3x3 = direct && a.kh == 3u && a.kw == 3u;
    bool w_vec = (a.K & 3u) == 0u;

    ZERO4(0) ZERO4(1) ZERO4(2) ZERO4(3)
    const threadgroup T *xp = xs + sm * 32u * uint(WLD), *wp = ws + sn * 32u * uint(WLD);

    for (uint k0 = 0; k0 < a.K; k0 += uint(TBK)) {
        uint ch = 0, kr = 0, kq = 0;
        if (direct && k0 + dk0 < a.K) conv_tap(k0 + dk0, area, a.kw, ch, kr, kq);
        for (uint dk = dk0; dk < uint(TBK); dk += 2u) {
            uint k = k0 + dk;
            T val = T(0.0f);
            if (m_px < a.M && k < a.K) {
                if (direct) {
                    int row = py0 + int(kr), col = px0 + int(kq);
                    if (uint(row) < a.H && uint(col) < a.W)
                        val = load_tile_x<T>(a.x, a.xtype,
                                             g * a.xg + ch * hw + uint(row) * a.W + uint(col));
                } else {
                    val = to_tile<T>(gemm_x(a, m_px, k, g));
                }
            }
            xs[pm * uint(WLD) + dk] = val;
            if (direct && dk + 2u < uint(TBK)) {
                if (is_3x3) {
                    kq += 2u;
                    if (kq >= 3u) {
                        kq -= 3u;
                        if (++kr == 3u) {
                            kr = 0u;
                            ch++;
                        }
                    }
                } else if (area == 1u) {
                    ch += 2u;
                } else {
                    kq += 2u;
                    while (kq >= a.kw) {
                        kq -= a.kw;
                        if (++kr >= a.kh) {
                            kr = 0u;
                            ch++;
                        }
                    }
                }
            }
        }
        stage_w<T, false, 64, TBK, WLD, 128>(a, ws, n0, nbase, k0, tid, w_vec);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < uint(TBK); kk += 8u) {
            simdgroup_matrix<T, 8, 8> x0, x1, x2, x3, w0, w1, w2, w3;
            simdgroup_load(x0, xp + 0u * uint(WLD) + kk, uint(WLD));
            simdgroup_load(x1, xp + 8u * uint(WLD) + kk, uint(WLD));
            simdgroup_load(x2, xp + 16u * uint(WLD) + kk, uint(WLD));
            simdgroup_load(x3, xp + 24u * uint(WLD) + kk, uint(WLD));
            simdgroup_load(w0, wp + 0u * uint(WLD) + kk, uint(WLD), ulong2(0, 0), true);
            simdgroup_load(w1, wp + 8u * uint(WLD) + kk, uint(WLD), ulong2(0, 0), true);
            simdgroup_load(w2, wp + 16u * uint(WLD) + kk, uint(WLD), ulong2(0, 0), true);
            simdgroup_load(w3, wp + 24u * uint(WLD) + kk, uint(WLD), ulong2(0, 0), true);
            MAC8x4(0) MAC8x4(1) MAC8x4(2) MAC8x4(3)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *out_buf = (threadgroup float *)smem_raw;
    for (uint half_m = 0; half_m < 2u; half_m++) {
        if (sm == half_m) {
            threadgroup float *out = out_buf + sn * 32u;
            simdgroup_store(c00, out + 0u * OSTR + 0u, OSTR);
            simdgroup_store(c01, out + 0u * OSTR + 8u, OSTR);
            simdgroup_store(c02, out + 0u * OSTR + 16u, OSTR);
            simdgroup_store(c03, out + 0u * OSTR + 24u, OSTR);
            simdgroup_store(c10, out + 8u * OSTR + 0u, OSTR);
            simdgroup_store(c11, out + 8u * OSTR + 8u, OSTR);
            simdgroup_store(c12, out + 8u * OSTR + 16u, OSTR);
            simdgroup_store(c13, out + 8u * OSTR + 24u, OSTR);
            simdgroup_store(c20, out + 16u * OSTR + 0u, OSTR);
            simdgroup_store(c21, out + 16u * OSTR + 8u, OSTR);
            simdgroup_store(c22, out + 16u * OSTR + 16u, OSTR);
            simdgroup_store(c23, out + 16u * OSTR + 24u, OSTR);
            simdgroup_store(c30, out + 24u * OSTR + 0u, OSTR);
            simdgroup_store(c31, out + 24u * OSTR + 8u, OSTR);
            simdgroup_store(c32, out + 24u * OSTR + 16u, OSTR);
            simdgroup_store(c33, out + 24u * OSTR + 24u, OSTR);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint mh0 = m0 + half_m * 32u;
        for (uint e = tid; e < 32u * 64u; e += 128u) {
            uint m = e & 31u, n = e >> 5u;
            if (mh0 + m >= a.M || n0 + n >= a.N) continue;
            uint ch = nbase + n0 + n;
            uint idx = (mh0 + m) + ch * a.yn;
            writef(a.y, a.ytype, idx,
                   (a.ep_flags & EP_ACT) ? apply_epilogue(a, out_buf[m * OSTR + n], ch, idx)
                                         : apply_epilogue_relu(a, out_buf[m * OSTR + n], ch, idx));
        }
        if (half_m == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

#undef ZERO
#undef ZERO4
#undef TOTAL
#undef TOTAL4
#undef MAC8
#undef MAC8x4
#undef FOLD
#undef FOLD4
#undef TAKE
#undef TAKE4
#undef WRITE_LIN_FN
#undef WRITE_LIN4_FN

template [[host_name("k_mma_lin_f32")]] kernel void k_mma_lin64<float, 16, 20, false>(
    constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin_ep_f32")]] kernel void k_mma_lin64<float, 16, 20, true>(
    constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin_q4_f32")]] kernel void
k_mma_lin_sub<float, true, 64, 64, 16, 20, false>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin_q4_ep_f32")]] kernel void
k_mma_lin_sub<float, true, 64, 64, 16, 20, true>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_f32")]] kernel void
k_mma_lin_sub<float, false, 64, 32, 16, 20, false>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_ep_f32")]] kernel void
k_mma_lin_sub<float, false, 64, 32, 16, 20, true>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_q4_f32")]] kernel void
k_mma_lin_sub<float, true, 64, 32, 16, 20, false>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_q4_ep_f32")]] kernel void
k_mma_lin_sub<float, true, 64, 32, 16, 20, true>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_conv_f32")]] kernel void k_mma_conv64<float, 16, 20>(
    constant GemmArgs &, uint3, uint, uint);

#if VELTA_BFLOAT
template [[host_name("k_mma_lin_bf")]] kernel void k_mma_lin64<bfloat, 32, 32, false>(
    constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin_ep_bf")]] kernel void k_mma_lin64<bfloat, 32, 32, true>(
    constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin_q4_bf")]] kernel void
k_mma_lin_sub<bfloat, true, 64, 64, 32, 32, false>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin_q4_ep_bf")]] kernel void
k_mma_lin_sub<bfloat, true, 64, 64, 32, 32, true>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_bf")]] kernel void
k_mma_lin_sub<bfloat, false, 64, 32, 32, 32, false>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_ep_bf")]] kernel void
k_mma_lin_sub<bfloat, false, 64, 32, 32, 32, true>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_q4_bf")]] kernel void
k_mma_lin_sub<bfloat, true, 64, 32, 32, 32, false>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_lin64x32_q4_ep_bf")]] kernel void
k_mma_lin_sub<bfloat, true, 64, 32, 32, 32, true>(constant GemmArgs &, uint3, uint, uint, uint);
template [[host_name("k_mma_conv_bf")]] kernel void k_mma_conv64<bfloat, 32, 32>(
    constant GemmArgs &, uint3, uint, uint);
#endif
#endif

// ---------------------------------------------------------------------------
// Depthwise convolution and max pooling, one output per thread.

inline float window_sum(constant WindowArgs &a, uint c, uint oy, uint ox, bool checked,
                        thread bool &risky) {
    uint base = c * a.H * a.W, wi = c * a.kh * a.kw;
    float sum = a.pool ? fval(NEG_INF) : 0.0f;
    for (uint r = 0; r < a.kh; r++) {
        long row = window_coord(oy, r, a.sh, a.ph, a.H, a.wide);
        for (uint q = 0; q < a.kw; q++, wi++) {
            long col = window_coord(ox, q, a.sw, a.pw, a.W, a.wide);
            bool valid = row >= 0 && col >= 0;
            float v = valid ? readf(a.x, a.xtype, base + uint(row) * a.W + uint(col)) : 0.0f;
            if (a.pool) {
                if (valid && (fgt(v, sum) || is_nan(v))) sum = v;
            } else {
                float w = a.wtype == T_Q8 ? float(((const device char *)a.w)[wi])
                                          : fval(((const device uint *)a.w)[wi]);
                risky |= tiny(v) || tiny(w);
                sum = MAC(sum, v, w, checked);
            }
        }
    }
    return sum;
}

kernel void k_window(constant WindowArgs &a [[buffer(0)]], uint gid [[thread_position_in_grid]],
                     uint grid [[threads_per_grid]]) {
    uint area = a.OH * a.OW;
    for (uint i = gid; i < a.count; i += grid) {
        uint c = i / area, p = i % area, oy = p / a.OW, ox = p % a.OW;
        bool risky = false;
        float sum = window_sum(a, c, oy, ox, false, risky);
#if !VELTA_FAST
        if (risky) sum = window_sum(a, c, oy, ox, true, risky);
#endif
        if (!a.pool) {
            if (a.scale) sum = xmul(sum, a.scale[c]);
            if (a.bias) sum = xadd(sum, a.bias[c]);
        }
        writef(a.y, a.ytype, i, sum);
    }
}

// ---------------------------------------------------------------------------
// Threadgroup reductions over 32-wide SIMD groups.

inline float group_sum(float v, threadgroup float *red, uint tid, uint size) {
    v = simd_sum(v);
    if (tid % 32 == 0) red[tid / 32] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        for (uint i = 0; i < (size + 31) / 32; i++) s += red[i];
        red[32] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = red[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float group_sum_max(float v, thread uint &top, threadgroup float *red,
                           threadgroup uint *peak, uint tid, uint size) {
    v = simd_sum(v);
    top = simd_max(top);
    if (tid % 32 == 0) {
        red[tid / 32] = v;
        peak[tid / 32] = top;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float s = 0.0f;
        uint t = 0;
        for (uint i = 0; i < (size + 31) / 32; i++) {
            s += red[i];
            t = max(t, peak[i]);
        }
        red[32] = s;
        peak[32] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = red[32];
    top = peak[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float max_nan(float a, float b) { return is_nan(b) || fgt(b, a) ? b : a; }

// ---------------------------------------------------------------------------
// LayerNorm, RMSNorm and global average pooling.
// Fast mode: 1 threadgroup (256 threads) per row, with optional fused residual add.
// Exact mode: 8 SIMD groups (256 threads) process 8 rows in parallel, each SIMD
// group collaboratively staging 32-element chunks so lane 0 sums in strict order.

#if VELTA_FAST
#define SMALL 0x2f800000u // 2^-32
inline float pow2(int e) { return fval(uint(e + 127) << 23); }

inline float scaled(float x, int sh) {
    uint u = fbits(x);
    if (u & EXP) return x * pow2(sh);
    float r = float(u & 0x7fffffu) * pow2(sh - 149);
    return (u >> 31) ? -r : r;
}

inline float scaled_eps(float eps, int e) {
    uint u = fbits(eps), exp = u >> 23;
    if (!exp) return 0.0f;
    return exp + uint(e) >= 255u ? fval(EXP) : fval(((exp + uint(e)) << 23) | (u & 0x7fffffu));
}

inline float reduce_load(constant ReduceArgs &a, uint idx, bool do_write) {
    float v = readf(a.x, a.xtype, idx);
    if (a.b_in) {
        v += readf(a.b_in, a.btype, idx);
        if (do_write && a.sum_out) writef(a.sum_out, a.sum_type, idx, v);
        if (a.sum_type == T_BF16 || a.sum_type == T_RETURN) v = decode(encode(v));
    }
    return v;
}

kernel void k_reduce(constant ReduceArgs &a [[buffer(0)]], uint row [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint size [[threads_per_threadgroup]]) {
    threadgroup float red[33];
    threadgroup uint peak[33];
    uint start = row * a.n;
    bool layer = a.op == R_LAYER;
    float mean = 0.0f, rms, inv;
    int sh = 0;
    uint top = 0;
    bool wrote_sum = false;
    if (a.op != R_RMS) {
        float s = 0.0f;
        for (uint i = tid; i < a.n; i += size) {
            float v = reduce_load(a, start + i, true);
            s += v;
            top = max(top, fbits(v) & 0x7fffffffu);
        }
        wrote_sum = a.sum_out != 0;
        mean = group_sum_max(s, top, red, peak, tid, size) / a.nf;
    }
    if (a.op == R_AVG) {
        if (!tid) writef(a.y, a.ytype, row, mean);
        return;
    }
    float s = 0.0f;
    for (uint i = tid; i < a.n; i += size) {
        float v = reduce_load(a, start + i, !wrote_sum);
        top = max(top, fbits(v) & 0x7fffffffu);
        if (layer) v -= mean;
        s = fma(v, v, s);
    }
    s = group_sum_max(s, top, red, peak, tid, size);
    float var = s / a.nf, eps = a.eps;
    if (top && top < SMALL) {
        uint e = top >> 23;
        int k = e ? 127 - int(e) : 126;
        float big = scaled_eps(a.eps, 2 * k);
        if (fbits(big) != EXP) {
            sh = k;
            eps = big;
            if (layer) {
                float t = 0.0f;
                for (uint i = tid; i < a.n; i += size)
                    t += scaled(reduce_load(a, start + i, false), sh);
                mean = group_sum(t, red, tid, size) / a.nf;
            }
            float up = pow2(149 - 2 * k), down = pow2(2 * k - 149);
            s = 0.0f;
            for (uint i = tid; i < a.n; i += size) {
                float v = scaled(reduce_load(a, start + i, false), sh);
                if (layer) v -= mean;
                s += rint(v * v * up) * down;
            }
            var = rint(group_sum(s, red, tid, size) / a.nf * up) * down;
        }
    }
    rms = sqrt(var + eps);
    inv = 1.0f / rms;
    for (uint i = tid; i < a.n; i += size) {
        float v = reduce_load(a, start + i, false);
        if (sh) v = scaled(v, sh);
        if (layer) v -= mean;
        v = layer && a.divide ? v / rms : v * inv;
        if (a.w) v *= a.w[i];
        if (a.b) v += a.b[i];
        writef(a.y, a.ytype, start + i, v);
    }
}
#else
// Exact mode: 8 SIMD groups handle 8 rows concurrently, 32-lane coalesced staging.
inline float ordered_sum_sg(constant ReduceArgs &a, uint start, float mean, bool square,
                            threadgroup float *buf, uint lane) {
    float sum = 0.0f;
    bool center = square && a.op == R_LAYER;
    bool checked = false;
    for (uint c0 = 0; c0 < a.n; c0 += 32u) {
        uint len = min(32u, a.n - c0);
        float v = 0.0f;
        bool mine = false;
        if (lane < len) {
            v = readf(a.x, a.xtype, start + c0 + lane);
            if (center) v = xadd(v, negf(mean));
            mine = tiny(v);
            buf[lane] = v;
        }
        checked |= simd_any(mine);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (!lane) {
            if (square) {
                if (checked)
                    for (uint i = 0; i < len; i++) sum = xmac(sum, buf[i], buf[i]);
                else
                    for (uint i = 0; i < len; i++) sum = sum + buf[i] * buf[i];
            } else if (checked) {
                for (uint i = 0; i < len; i++) sum = xadd(sum, buf[i]);
            } else {
                for (uint i = 0; i < len; i++) sum += buf[i];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    return sum;
}

kernel void k_reduce(constant ReduceArgs &a [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[8][32];
    uint row = group * 8u + sg;
    if (row >= a.rows) return;
    uint start = row * a.n;
    bool layer = a.op == R_LAYER;
    float mean = 0.0f;
    if (a.op != R_RMS) {
        float sum = ordered_sum_sg(a, start, 0.0f, false, buf[sg], lane);
        mean = simd_broadcast(lane == 0u ? xdiv(sum, a.nf) : 0.0f, 0);
    }
    if (a.op == R_AVG) {
        if (!lane) writef(a.y, a.ytype, row, mean);
        return;
    }
    float sum = ordered_sum_sg(a, start, mean, true, buf[sg], lane);
    float rms = 0.0f, inv = 0.0f;
    if (!lane) {
        rms = xsqrt(xadd(xdiv(sum, a.nf), a.eps));
        inv = xdiv(1.0f, rms);
    }
    rms = simd_broadcast(rms, 0);
    inv = simd_broadcast(inv, 0);
    for (uint i = lane; i < a.n; i += 32u) {
        float v = readf(a.x, a.xtype, start + i);
        if (layer) v = xadd(v, negf(mean));
        v = layer && a.divide ? xdiv(v, rms) : xmul(v, inv);
        if (a.w) v = xmul(v, a.w[i]);
        if (a.b) v = xadd(v, a.b[i]);
        writef(a.y, a.ytype, start + i, v);
    }
}
#endif
#undef SMALL

// ---------------------------------------------------------------------------
// Attention.
// Fast mode: tiled MMA FlashAttention with register online softmax and cold-path
// overflow/NaN fallback (for D <= 128 && DV <= 128), plus general k_attention.
// Exact mode: optimized k_attention caching K/V across R query rows in strict order.

#define QMAX 1024
#define RMAX 16

inline float score_row(constant AttnArgs &a, const threadgroup float *qs, uint qo, uint ko,
                       bool checked, thread bool &risky) {
    float dot = 0.0f;
    bool staged = a.R * a.D <= QMAX;
    for (uint d = 0; d < a.D; d++) {
        float x = staged ? qs[d] : readf(a.q, a.qtype, qo + d), y = readf(a.k, a.ktype, ko + d);
        risky |= tiny(x) || tiny(y);
        dot = MAC(dot, x, y, checked);
    }
    return dot;
}

template <typename P>
float weighted_row(constant AttnArgs &a, P e, uint vo, bool checked, thread bool &risky) {
    float dot = 0.0f;
    for (uint j = 0; j < a.S; j++) {
        float x = e[j], y = readf(a.v, a.vtype, vo + j * a.DV);
        risky |= tiny(x) || tiny(y);
        dot = MAC(dot, x, y, checked);
    }
    return dot;
}

template <typename P>
void attention_rows(constant AttnArgs &a, P sc, threadgroup float *qs, threadgroup float *stat,
                    threadgroup atomic_uint *risky_e, uint group, uint tid, uint size, uint lane,
                    uint sg) {
    constexpr mem_flags both = mem_flags::mem_threadgroup | mem_flags::mem_device;
    uint tiles = (a.T + a.R - 1) / a.R, h = group / tiles, q0 = (group % tiles) * a.R;
    uint rows = min(a.R, a.T - q0), kvh = h / a.groups, sgs = size / 32;
    uint ko = kvh * a.S * a.D, vo = kvh * a.S * a.DV, first = h * a.T + q0;
    bool staged = a.R * a.D <= QMAX;
    if (staged)
        for (uint i = tid; i < rows * a.D; i += size) qs[i] = readf(a.q, a.qtype, first * a.D + i);
    if (!tid) atomic_store_explicit(risky_e, 0u, memory_order_relaxed);
    threadgroup_barrier(both);

    // Scores: load each k[j][d] once and reuse across all R query rows in strict order!
    if (staged) {
        for (uint j = tid; j < a.S; j += size) {
            float dots[RMAX];
            for (uint r = 0; r < rows; r++) dots[r] = 0.0f;
            bool risky = false;
            uint kj = ko + j * a.D;
            for (uint d = 0; d < a.D; d++) {
                float kv = readf(a.k, a.ktype, kj + d);
                risky |= tiny(kv);
                for (uint r = 0; r < rows; r++) {
                    float qv = qs[r * a.D + d];
                    risky |= tiny(qv);
                    dots[r] = MAC(dots[r], qv, kv, false);
                }
            }
            for (uint r = 0; r < rows; r++) {
                float dot = dots[r];
#if !VELTA_FAST
                if (risky) dot = score_row(a, qs + r * a.D, (first + r) * a.D, kj, true, risky);
#endif
                float z = xmul(dot, a.scale);
                uint qi = q0 + r;
                if ((a.causal && j > qi) ||
                    (a.has_mask && !a.mask[h * a.mh + qi * a.mt + j * a.ms]))
                    z = xadd(z, fval(NEG_INF));
                sc[r * a.S + j] = z;
            }
        }
    } else {
        for (uint j = tid; j < a.S; j += size)
            for (uint r = 0; r < rows; r++) {
                uint qo = (first + r) * a.D;
                bool risky = false;
                float dot = score_row(a, qs, qo, ko + j * a.D, false, risky);
#if !VELTA_FAST
                if (risky) dot = score_row(a, qs, qo, ko + j * a.D, true, risky);
#endif
                float z = xmul(dot, a.scale);
                uint qi = q0 + r;
                if ((a.causal && j > qi) ||
                    (a.has_mask && !a.mask[h * a.mh + qi * a.mt + j * a.ms]))
                    z = xadd(z, fval(NEG_INF));
                sc[r * a.S + j] = z;
            }
    }
    threadgroup_barrier(both);

    for (uint r = sg; r < rows; r += sgs) {
        float peak = fval(NEG_INF);
        for (uint j = lane; j < a.S; j += 32) peak = max_nan(peak, sc[r * a.S + j]);
        for (ushort d = 16; d; d >>= 1) peak = max_nan(peak, fval(simd_shuffle_xor(fbits(peak), d)));
        if (!lane) stat[r] = peak;
    }
    threadgroup_barrier(both);

    bool tiny_e = false;
    for (uint i = tid; i < rows * a.S; i += size) {
        float peak = stat[i / a.S];
        float z = xadd(sc[i], negf(peak));
        float e = a.lut ? decode(a.lut[encode(z)]) : precise::exp(z);
        sc[i] = e;
        tiny_e |= tiny(e);
    }
    if (tiny_e) atomic_store_explicit(risky_e, 1u, memory_order_relaxed);
    threadgroup_barrier(both);

    bool checked = atomic_load_explicit(risky_e, memory_order_relaxed);
    (void)checked;
    for (uint r = sg; r < rows; r += sgs) {
#if VELTA_FAST
        float z = 0.0f;
        for (uint j = lane; j < a.S; j += 32) z += sc[r * a.S + j];
        z = simd_sum(z);
#else
        float z = 0.0f;
        if (!lane) {
            if (checked)
                for (uint j = 0; j < a.S; j++) z = xadd(z, sc[r * a.S + j]);
            else
                for (uint j = 0; j < a.S; j++) z += sc[r * a.S + j];
        }
#endif
        if (!lane) stat[RMAX + r] = a.lut ? xdiv(1.0f, z) : z;
    }
    threadgroup_barrier(both);
    if (!a.lut) {
        for (uint i = tid; i < rows * a.S; i += size) {
            uint r = i / a.S;
            sc[i] = fbits(stat[r]) == NEG_INF ? 0.0f : xdiv(sc[i], stat[RMAX + r]);
        }
        threadgroup_barrier(both);
    }

    // Keep full 256-thread parallelism across rows * DV in exact attention.
    for (uint i = tid; i < rows * a.DV; i += size) {
        uint r = i / a.DV, d = i % a.DV, qi = q0 + r;
        uint out = a.perm_out ? (qi * a.H + h) * a.DV + d : (first + r) * a.DV + d;
        if (a.lut && fbits(stat[r]) == NEG_INF) {
            writef(a.y, a.ytype, out, 0.0f);
            continue;
        }
        bool risky = false;
        float dot = weighted_row(a, sc + r * a.S, vo + d, false, risky);
#if !VELTA_FAST
        if (risky) dot = weighted_row(a, sc + r * a.S, vo + d, true, risky);
#endif
        writef(a.y, a.ytype, out, a.lut ? xmul(dot, stat[RMAX + r]) : dot);
    }
}

kernel void k_attention(constant AttnArgs &a [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint size [[threads_per_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float sc[ATT_TG], qs[QMAX], stat[2 * RMAX];
    threadgroup atomic_uint risky;
    if (a.S * a.R <= ATT_TG)
        attention_rows(a, &sc[0], qs, stat, &risky, group, tid, size, lane, sg);
    else
        attention_rows(a, a.scratch + ulong(group) * a.S, qs, stat, &risky, group, tid, size, lane,
                       sg);
}
#undef QMAX
#undef RMAX
#undef MAC

#if VELTA_FAST
// Cold-path fallback when an early FlashAttention tile overflows finite V (e.g.
// V ~ 2^125) before a later larger score shifts m_row, or propagates NaN.
// Normalizes each weight by the row denominator before multiplying V so neither
// huge V (~2^125) nor tiny V (~2^-120) overflows or underflows, while keeping
// 0 * NaN / 0 * Inf = NaN.
inline float flash_fallback_elem(constant AttnArgs &a, uint h, uint kvh, uint qi, uint col,
                                 float m_max) {
    uint qo = (h * a.T + qi) * a.D;
    uint ko = kvh * a.S * a.D;
    uint vo = kvh * a.S * a.DV;
    float den = 0.0f;
    for (uint j = 0; j < a.S; j++) {
        float dot = 0.0f;
        for (uint d = 0; d < a.D; d++)
            dot = fma(readf(a.q, a.qtype, qo + d), readf(a.k, a.ktype, ko + j * a.D + d), dot);
        float z = dot * a.scale;
        if ((a.causal && j > qi) || (a.has_mask && !a.mask[h * a.mh + qi * a.mt + j * a.ms]))
            z = z + fval(NEG_INF);
        float w = a.lut ? decode(a.lut[encode(z - m_max)]) : precise::exp(z - m_max);
        den += w;
    }
    float num = 0.0f;
    for (uint j = 0; j < a.S; j++) {
        float dot = 0.0f;
        for (uint d = 0; d < a.D; d++)
            dot = fma(readf(a.q, a.qtype, qo + d), readf(a.k, a.ktype, ko + j * a.D + d), dot);
        float z = dot * a.scale;
        if ((a.causal && j > qi) || (a.has_mask && !a.mask[h * a.mh + qi * a.mt + j * a.ms]))
            z = z + fval(NEG_INF);
        float w = a.lut ? decode(a.lut[encode(z - m_max)]) : precise::exp(z - m_max);
        num = fma(w / den, readf(a.v, a.vtype, vo + j * a.DV + col), num);
    }
    return num;
}

// Helper macros for named simdgroup_float8x8 output accumulators (avoids 17x array penalty).
#define FA_ZERO_O8                                                                   \
    simdgroup_float8x8 o0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o4 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o5 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o6 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);         \
    simdgroup_float8x8 o7 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#define FA_SCALE_ONE(o)                                                              \
    {                                                                                \
        thread float2 &ov = reinterpret_cast<thread float2 &>(o.thread_elements());  \
        ov = reset_o ? float2(is_nan(ov.x) ? ov.x : 0.0f, is_nan(ov.y) ? ov.y : 0.0f)\
                     : ov * alpha;                                                   \
    }

#define FA_WRITE_ONE(o, idx)                                                                      \
    if ((idx) * 8u < a.DV) {                                                                      \
        thread float2 &ov = reinterpret_cast<thread float2 &>(o.thread_elements());               \
        uint c0 = (idx) * 8u + fn;                                                                \
        if (c0 < a.DV) {                                                                          \
            float val;                                                                            \
            if (fbits(m_row) == NEG_INF)                                                          \
                val = a.lut ? 0.0f : ov.x;                                                        \
            else if (is_nan(m_row))                                                               \
                val = fval(QNAN);                                                                 \
            else {                                                                                \
                val = ov.x * inv_l;                                                               \
                if (!is_finite_f(val) && is_finite_f(m_row))                                      \
                    val = flash_fallback_elem(a, h, kvh, qi, c0, m_row);                          \
            }                                                                                     \
            uint out = a.perm_out ? (qi * a.H + h) * a.DV + c0 : (h * a.T + qi) * a.DV + c0;     \
            writef(a.y, a.ytype, out, val);                                                       \
        }                                                                                         \
        if (c0 + 1u < a.DV) {                                                                     \
            float val;                                                                            \
            if (fbits(m_row) == NEG_INF)                                                          \
                val = a.lut ? 0.0f : ov.y;                                                        \
            else if (is_nan(m_row))                                                               \
                val = fval(QNAN);                                                                 \
            else {                                                                                \
                val = ov.y * inv_l;                                                               \
                if (!is_finite_f(val) && is_finite_f(m_row))                                      \
                    val = flash_fallback_elem(a, h, kvh, qi, c0 + 1u, m_row);                     \
            }                                                                                     \
            uint out = a.perm_out ? (qi * a.H + h) * a.DV + c0 + 1u                               \
                                  : (h * a.T + qi) * a.DV + c0 + 1u;                              \
            writef(a.y, a.ytype, out, val);                                                       \
        }                                                                                         \
    }

// Vectorized 2D tile loader for FlashAttention Q, K, V [ROWS][WIDTH].
template <typename T, int ROWS, int WIDTH>
inline void stage_fa(const device uchar *src, uint type, uint base, uint r0, uint r_lim, uint cols,
                     threadgroup T *dst, uint tid, bool vec) {
    constexpr uint C4 = uint(WIDTH) / 4u;
    uint d4 = (tid % C4) * 4u, rr0 = tid / C4;
    constexpr uint rstep = 128u / C4;
    for (uint r = rr0; r < uint(ROWS); r += rstep) {
        uint row = r0 + r;
        if (vec && row < r_lim && d4 + 4u <= cols) {
            if (type == T_BF16) {
                uint p2 = (base + row * cols + d4) >> 1;
                ushort2 u0 = ((const device ushort2 *)src)[p2];
                ushort2 u1 = ((const device ushort2 *)src)[p2 + 1u];
#if VELTA_BFLOAT
                if (sizeof(T) == 2) {
                    *(threadgroup ushort4 *)(dst + r * uint(WIDTH) + d4) =
                        ushort4(u0.x, u0.y, u1.x, u1.y);
                } else
#endif
                {
                    dst[r * uint(WIDTH) + d4 + 0u] = to_tile<T>(decode(u0.x));
                    dst[r * uint(WIDTH) + d4 + 1u] = to_tile<T>(decode(u0.y));
                    dst[r * uint(WIDTH) + d4 + 2u] = to_tile<T>(decode(u1.x));
                    dst[r * uint(WIDTH) + d4 + 3u] = to_tile<T>(decode(u1.y));
                }
            } else {
                float4 f4 = ((const device float4 *)src)[(base + row * cols + d4) >> 2];
                dst[r * uint(WIDTH) + d4 + 0u] = to_tile<T>(f4.x);
                dst[r * uint(WIDTH) + d4 + 1u] = to_tile<T>(f4.y);
                dst[r * uint(WIDTH) + d4 + 2u] = to_tile<T>(f4.z);
                dst[r * uint(WIDTH) + d4 + 3u] = to_tile<T>(f4.w);
            }
        } else {
            for (uint j = 0; j < 4u; j++)
                dst[r * uint(WIDTH) + d4 + j] =
                    (row < r_lim && d4 + j < cols)
                        ? load_tile_x<T>(src, type, base + row * cols + d4 + j)
                        : T(0.0f);
        }
    }
}

#define FA_PV_ONE_BUF(o, idx, vbuf, ldv)                                             \
    if ((idx) * 8u < a.DV) {                                                         \
        simdgroup_matrix<T, 8, 8> vm;                                                \
        simdgroup_load(vm, (vbuf) + t * (ldv) + (idx) * 8u, (ldv));                  \
        simdgroup_multiply_accumulate(o, pm, vm, o);                                 \
    }

template <typename T, int BC>
inline float fa_softmax_tile(constant AttnArgs &a, thread float2 *z, uint k0, uint h, uint qi,
                             uint fm, uint fn, bool use_lut, threadgroup T *ps_sg,
                             thread float &m_row, thread float &l_row, thread bool &reset_o) {
    constexpr uint NB = uint(BC) / 8u;
    float m_loc = fval(NEG_INF);
    for (uint t = 0; t < NB; t++) {
        uint j0 = k0 + t * 8u + fn;
        if (j0 < a.S && qi < a.T) {
            float v = z[t].x * a.scale;
            if ((a.causal && j0 > qi) ||
                (a.has_mask && !a.mask[h * a.mh + qi * a.mt + j0 * a.ms]))
                v = v + fval(NEG_INF);
            z[t].x = v;
            m_loc = max_nan(m_loc, v);
        } else {
            z[t].x = fval(NEG_INF);
        }
        uint j1 = j0 + 1u;
        if (j1 < a.S && qi < a.T) {
            float v = z[t].y * a.scale;
            if ((a.causal && j1 > qi) ||
                (a.has_mask && !a.mask[h * a.mh + qi * a.mt + j1 * a.ms]))
                v = v + fval(NEG_INF);
            z[t].y = v;
            m_loc = max_nan(m_loc, v);
        } else {
            z[t].y = fval(NEG_INF);
        }
    }
    m_loc = max_nan(m_loc, fval(simd_shuffle_xor(fbits(m_loc), 1)));
    m_loc = max_nan(m_loc, fval(simd_shuffle_xor(fbits(m_loc), 8)));
    float m_new = max_nan(m_row, m_loc);
    reset_o = fbits(m_row) == NEG_INF;
    float alpha = reset_o ? 0.0f : (fbits(m_new) == NEG_INF ? 0.0f : precise::exp(m_row - m_new));

    float l_loc = 0.0f;
    for (uint t = 0; t < NB; t++) {
        float p0 = (fbits(m_new) == NEG_INF)
                       ? 0.0f
                       : (use_lut ? decode(a.lut[encode(z[t].x - m_new)])
                                  : precise::exp(z[t].x - m_new));
        float p1 = (fbits(m_new) == NEG_INF)
                       ? 0.0f
                       : (use_lut ? decode(a.lut[encode(z[t].y - m_new)])
                                  : precise::exp(z[t].y - m_new));
        uint j0 = k0 + t * 8u + fn;
        if (j0 >= a.S) p0 = 0.0f;
        if (j0 + 1u >= a.S) p1 = 0.0f;
        l_loc += p0 + p1;
        ps_sg[fm * uint(BC) + t * 8u + fn] = to_tile<T>(p0);
        ps_sg[fm * uint(BC) + t * 8u + fn + 1u] = to_tile<T>(p1);
    }
    l_loc += simd_shuffle_xor(l_loc, 1);
    l_loc += simd_shuffle_xor(l_loc, 8);
    l_row = reset_o ? l_loc : fma(l_row, alpha, l_loc);
    m_row = m_new;
    return alpha;
}

// Tiled MMA FlashAttention for D <= 64, DV <= 64 (Br=32, 4 SGs of 8 query rows).
// Separate ks and vs buffers (14.3 KB total for bfloat, 2 TGs/core) cut barriers
// per tile from 3 to 2; hardware exp avoids 128 KB LUT cache thrashing on internal BF16.
template <typename T, int BC>
kernel void k_flash_64(constant AttnArgs &a [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LDQ = 64, LDK = 64, LDV = 64;
    constexpr uint NB = uint(BC) / 8u;
    alignas(16) threadgroup T qs[32 * LDQ];
    alignas(16) threadgroup T ks[BC * LDK];
    alignas(16) threadgroup T vs[BC * LDV];
    alignas(16) threadgroup T ps[4][8 * BC];

    uint tiles = (a.T + 31u) / 32u, h = group / tiles, q0 = (group % tiles) * 32u;
    uint kvh = h / a.groups;
    uint fm = ((lane >> 4) << 2) | ((lane & 7u) >> 1);
    uint fn = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    uint qi = q0 + sg * 8u + fm;

    bool q_vec = can_vec_bf16(a.q, a.qtype, a.D);
    bool k_vec = can_vec_bf16(a.k, a.ktype, a.D);
    bool v_vec = can_vec_bf16(a.v, a.vtype, a.DV);
    bool use_lut = a.lut && (a.ytype == T_RETURN || a.S <= uint(BC));

    uint qbase = h * a.T * a.D;
    stage_fa<T, 32, 64>(a.q, a.qtype, qbase, q0, a.T, a.D, qs, tid, q_vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FA_ZERO_O8
    float m_row = fval(NEG_INF), l_row = 0.0f;
    const threadgroup T *qp = qs + sg * 8u * LDQ;
    threadgroup T *ps_sg = ps[sg];
    uint kbase = kvh * a.S * a.D, vbase = kvh * a.S * a.DV;

    for (uint k0 = 0; k0 < a.S; k0 += uint(BC)) {
        stage_fa<T, BC, 64>(a.k, a.ktype, kbase, k0, a.S, a.D, ks, tid, k_vec);
        stage_fa<T, BC, 64>(a.v, a.vtype, vbase, k0, a.S, a.DV, vs, tid, v_vec);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < a.D; d0 += 8u) {
            simdgroup_matrix<T, 8, 8> qm, km;
            simdgroup_load(qm, qp + d0, LDQ);
            simdgroup_load(km, ks + 0u * LDK + d0, LDK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm, km, s0);
            if (NB > 1u) {
                simdgroup_load(km, ks + 8u * LDK + d0, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s1, qm, km, s1);
            }
            if (NB > 2u) {
                simdgroup_load(km, ks + 16u * LDK + d0, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s2, qm, km, s2);
            }
            if (NB > 3u) {
                simdgroup_load(km, ks + 24u * LDK + d0, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s3, qm, km, s3);
            }
        }

        float2 z[4];
        z[0] = reinterpret_cast<thread float2 &>(s0.thread_elements());
        z[1] = reinterpret_cast<thread float2 &>(s1.thread_elements());
        z[2] = reinterpret_cast<thread float2 &>(s2.thread_elements());
        z[3] = reinterpret_cast<thread float2 &>(s3.thread_elements());

        bool reset_o;
        float alpha = fa_softmax_tile<T, BC>(a, z, k0, h, qi, fm, fn, use_lut, ps_sg, m_row, l_row,
                                             reset_o);

        FA_SCALE_ONE(o0) FA_SCALE_ONE(o1) FA_SCALE_ONE(o2) FA_SCALE_ONE(o3)
        FA_SCALE_ONE(o4) FA_SCALE_ONE(o5) FA_SCALE_ONE(o6) FA_SCALE_ONE(o7)

        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < uint(BC); t += 8u) {
            simdgroup_matrix<T, 8, 8> pm;
            simdgroup_load(pm, ps_sg + t, uint(BC));
            FA_PV_ONE_BUF(o0, 0u, vs, LDV) FA_PV_ONE_BUF(o1, 1u, vs, LDV)
            FA_PV_ONE_BUF(o2, 2u, vs, LDV) FA_PV_ONE_BUF(o3, 3u, vs, LDV)
            FA_PV_ONE_BUF(o4, 4u, vs, LDV) FA_PV_ONE_BUF(o5, 5u, vs, LDV)
            FA_PV_ONE_BUF(o6, 6u, vs, LDV) FA_PV_ONE_BUF(o7, 7u, vs, LDV)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi < a.T) {
        float inv_l = 1.0f / l_row;
        FA_WRITE_ONE(o0, 0u) FA_WRITE_ONE(o1, 1u) FA_WRITE_ONE(o2, 2u) FA_WRITE_ONE(o3, 3u)
        FA_WRITE_ONE(o4, 4u) FA_WRITE_ONE(o5, 5u) FA_WRITE_ONE(o6, 6u) FA_WRITE_ONE(o7, 7u)
    }
}

// Tiled MMA FlashAttention for D <= 128, DV <= 128 (Br=32, Bc=16 or 8).
template <typename T, int BC>
kernel void k_flash_128(constant AttnArgs &a [[buffer(0)]], uint group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LDQ = 128, LDK = 128, LDV = 128;
    constexpr uint NB = uint(BC) / 8u;
    alignas(16) threadgroup T qs[32 * LDQ];
    alignas(16) threadgroup T kvs[BC * LDK];
    alignas(16) threadgroup T ps[4][8 * BC];

    uint tiles = (a.T + 31u) / 32u, h = group / tiles, q0 = (group % tiles) * 32u;
    uint kvh = h / a.groups;
    uint fm = ((lane >> 4) << 2) | ((lane & 7u) >> 1);
    uint fn = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    uint qi = q0 + sg * 8u + fm;

    bool q_vec = can_vec_bf16(a.q, a.qtype, a.D);
    bool k_vec = can_vec_bf16(a.k, a.ktype, a.D);
    bool v_vec = can_vec_bf16(a.v, a.vtype, a.DV);
    bool use_lut = a.lut && (a.ytype == T_RETURN || a.S <= uint(BC));

    uint qbase = h * a.T * a.D;
    stage_fa<T, 32, 128>(a.q, a.qtype, qbase, q0, a.T, a.D, qs, tid, q_vec);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FA_ZERO_O8
    simdgroup_float8x8 o8 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o9 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o14 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 o15 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    float m_row = fval(NEG_INF), l_row = 0.0f;
    const threadgroup T *qp = qs + sg * 8u * LDQ;
    threadgroup T *ps_sg = ps[sg];
    uint kbase = kvh * a.S * a.D, vbase = kvh * a.S * a.DV;

    for (uint k0 = 0; k0 < a.S; k0 += uint(BC)) {
        stage_fa<T, BC, 128>(a.k, a.ktype, kbase, k0, a.S, a.D, kvs, tid, k_vec);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < a.D; d0 += 8u) {
            simdgroup_matrix<T, 8, 8> qm, km;
            simdgroup_load(qm, qp + d0, LDQ);
            simdgroup_load(km, kvs + 0u * LDK + d0, LDK, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, qm, km, s0);
            if (NB > 1u) {
                simdgroup_load(km, kvs + 8u * LDK + d0, LDK, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s1, qm, km, s1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        stage_fa<T, BC, 128>(a.v, a.vtype, vbase, k0, a.S, a.DV, kvs, tid, v_vec);

        float2 z[2];
        z[0] = reinterpret_cast<thread float2 &>(s0.thread_elements());
        z[1] = reinterpret_cast<thread float2 &>(s1.thread_elements());

        bool reset_o;
        float alpha = fa_softmax_tile<T, BC>(a, z, k0, h, qi, fm, fn, use_lut, ps_sg, m_row, l_row,
                                             reset_o);

        FA_SCALE_ONE(o0) FA_SCALE_ONE(o1) FA_SCALE_ONE(o2) FA_SCALE_ONE(o3)
        FA_SCALE_ONE(o4) FA_SCALE_ONE(o5) FA_SCALE_ONE(o6) FA_SCALE_ONE(o7)
        FA_SCALE_ONE(o8) FA_SCALE_ONE(o9) FA_SCALE_ONE(o10) FA_SCALE_ONE(o11)
        FA_SCALE_ONE(o12) FA_SCALE_ONE(o13) FA_SCALE_ONE(o14) FA_SCALE_ONE(o15)

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0; t < uint(BC); t += 8u) {
            simdgroup_matrix<T, 8, 8> pm;
            simdgroup_load(pm, ps_sg + t, uint(BC));
            FA_PV_ONE_BUF(o0, 0u, kvs, LDV) FA_PV_ONE_BUF(o1, 1u, kvs, LDV)
            FA_PV_ONE_BUF(o2, 2u, kvs, LDV) FA_PV_ONE_BUF(o3, 3u, kvs, LDV)
            FA_PV_ONE_BUF(o4, 4u, kvs, LDV) FA_PV_ONE_BUF(o5, 5u, kvs, LDV)
            FA_PV_ONE_BUF(o6, 6u, kvs, LDV) FA_PV_ONE_BUF(o7, 7u, kvs, LDV)
            FA_PV_ONE_BUF(o8, 8u, kvs, LDV) FA_PV_ONE_BUF(o9, 9u, kvs, LDV)
            FA_PV_ONE_BUF(o10, 10u, kvs, LDV) FA_PV_ONE_BUF(o11, 11u, kvs, LDV)
            FA_PV_ONE_BUF(o12, 12u, kvs, LDV) FA_PV_ONE_BUF(o13, 13u, kvs, LDV)
            FA_PV_ONE_BUF(o14, 14u, kvs, LDV) FA_PV_ONE_BUF(o15, 15u, kvs, LDV)
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (qi < a.T) {
        float inv_l = 1.0f / l_row;
        FA_WRITE_ONE(o0, 0u) FA_WRITE_ONE(o1, 1u) FA_WRITE_ONE(o2, 2u) FA_WRITE_ONE(o3, 3u)
        FA_WRITE_ONE(o4, 4u) FA_WRITE_ONE(o5, 5u) FA_WRITE_ONE(o6, 6u) FA_WRITE_ONE(o7, 7u)
        FA_WRITE_ONE(o8, 8u) FA_WRITE_ONE(o9, 9u) FA_WRITE_ONE(o10, 10u) FA_WRITE_ONE(o11, 11u)
        FA_WRITE_ONE(o12, 12u) FA_WRITE_ONE(o13, 13u) FA_WRITE_ONE(o14, 14u) FA_WRITE_ONE(o15, 15u)
    }
}

#undef FA_ZERO_O8
#undef FA_SCALE_ONE
#undef FA_WRITE_ONE
#undef FA_PV_ONE_BUF

template [[host_name("k_flash_f32_64")]] kernel void k_flash_64<float, 16>(
    constant AttnArgs &, uint, uint, uint, uint);
template [[host_name("k_flash_f32_128")]] kernel void k_flash_128<float, 8>(
    constant AttnArgs &, uint, uint, uint, uint);
#if VELTA_BFLOAT
template [[host_name("k_flash_bf_64")]] kernel void k_flash_64<bfloat, 32>(
    constant AttnArgs &, uint, uint, uint, uint);
template [[host_name("k_flash_bf_128")]] kernel void k_flash_128<bfloat, 16>(
    constant AttnArgs &, uint, uint, uint, uint);
#endif

// Startup probe verifying Apple SIMD-group 8x8 matrix thread_elements() mapping.
kernel void k_probe_mma_layout(device uint *ok [[buffer(0)]],
                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float src[64];
    src[lane] = float(lane);
    src[lane + 32u] = float(lane + 32u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 m;
    simdgroup_load(m, src, 8);
    float2 e = reinterpret_cast<thread float2 &>(m.thread_elements());
    uint fm = ((lane >> 4) << 2) | ((lane & 7u) >> 1);
    uint fn = ((lane & 8u) >> 1) | ((lane & 1u) << 1);
    ok[lane] = (uint(e.x) == fm * 8u + fn && uint(e.y) == fm * 8u + fn + 1u) ? 1u : 0u;
}
#endif
