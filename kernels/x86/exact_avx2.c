// AVX2 kernels for x86_64.
//
// Exact mode multiplies, rounds, then adds each product term in ascending order (no FMA),
// matching docs/arithmetic.md bit-for-bit. Build with -ffp-contract=off -mavx2 (no -mfma):
// disassembly of exact_avx2.o must contain zero vfmadd/vfmsub/vfnmadd/vfnmsub instructions.
// fast_avx2.c includes this file with VELTA_X86_FAST defined to enable FMA, horizontal GEMV,
// scoped FTZ+DAZ, and fast AVX2 transcendentals.

#include "common.h"

#define GEMM_MC_MAX 204
#define GEMM_KC 256
#define GEMM_NP_MAX 8

#ifdef VELTA_X86_FAST
#define X86_MADD(a, b, acc) _mm256_fmadd_ps((a), (b), (acc))
#define X86_REGISTER velta_x86_register_fast
#else
#define X86_MADD(a, b, acc) _mm256_add_ps((acc), _mm256_mul_ps((a), (b)))
#define X86_REGISTER velta_x86_register_exact
#endif

#ifdef VELTA_X86_FAST
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}
#endif

static inline void x86_decode_slice(const tensor *x, size_t offset, float *dst, size_t n) {
    size_t i = 0;
    if (x->type == F32) {
        memcpy(dst, (const float *)x->data + offset, n * sizeof(float));
        return;
    }
    if (x->type == BF16) {
        const uint16_t *src = (const uint16_t *)x->data + offset;
        for (; i + 16 <= n; i += 16) {
            _mm256_storeu_ps(dst + i, x86_decode_avx2(_mm_loadu_si128((const __m128i *)(src + i))));
            _mm256_storeu_ps(dst + i + 8,
                             x86_decode_avx2(_mm_loadu_si128((const __m128i *)(src + i + 8))));
        }
        for (; i + 8 <= n; i += 8)
            _mm256_storeu_ps(dst + i, x86_decode_avx2(_mm_loadu_si128((const __m128i *)(src + i))));
        for (; i < n; i++) dst[i] = velta_decode(src[i]);
        return;
    }
    const float *src = (const float *)x->data + offset;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(dst + i, x86_decode_avx2(x86_encode_avx2(_mm256_loadu_ps(src + i))));
    for (; i < n; i++) dst[i] = velta_decode(velta_encode(src[i]));
}

// Reuse each worker's largest temporary buffers across steps and runs.
static inline void *x86_worker_buffer(const kernel_call *c, int slot, size_t count,
                                      size_t width, int *oom) {
    int tid = 0;
#ifdef _OPENMP
    tid = omp_get_thread_num();
#endif
    size_t bytes;
    void *p = velta_mul_size(count, width, &bytes)
                  ? velta_reserve(&c->workers[tid].slot[slot], bytes)
                  : NULL;
    if (!p) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
        *oom = 1;
    }
    return p;
}

// Depthwise and pool need one extra padding row and room for stride-2 vector loads.
static inline bool x86_row_buffer_size(const step *s, size_t W, size_t ow, size_t *w_pad,
                                       size_t *bytes) {
    size_t width, need = 0, slots, count;
    if (!velta_add_size(W, s->padding[2], &width) ||
        !velta_add_size(width, s->padding[3], &width))
        return false;
    if (ow && (!velta_mul_size(ow - 1, s->stride[1], &need) ||
               !velta_add_size(need, s->kernel[1], &need)))
        return false;
    return velta_add_size(width < need ? need : width, 32, w_pad) &&
           velta_add_size(s->kernel[0], 1, &slots) &&
           velta_mul_size(slots, *w_pad, &count) && velta_mul_size(count, sizeof(float), bytes);
}

static inline __m256 x86_load_stride2_8(const float *p) {
    __m256 lo = _mm256_loadu_ps(p);
    __m256 hi = _mm256_loadu_ps(p + 8);
    __m256 even = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
    return _mm256_castsi256_ps(_mm256_permute4x64_epi64(_mm256_castps_si256(even), 0xD8));
}

static inline __attribute__((always_inline)) void
x86_transpose_8x8_i8_to_f32(const int8_t *w0, const int8_t *w1, const int8_t *w2, const int8_t *w3,
                            const int8_t *w4, const int8_t *w5, const int8_t *w6, const int8_t *w7,
                            __m256 out[8]) {
    __m128i r0 = _mm_loadl_epi64((const __m128i *)w0);
    __m128i r1 = _mm_loadl_epi64((const __m128i *)w1);
    __m128i r2 = _mm_loadl_epi64((const __m128i *)w2);
    __m128i r3 = _mm_loadl_epi64((const __m128i *)w3);
    __m128i r4 = _mm_loadl_epi64((const __m128i *)w4);
    __m128i r5 = _mm_loadl_epi64((const __m128i *)w5);
    __m128i r6 = _mm_loadl_epi64((const __m128i *)w6);
    __m128i r7 = _mm_loadl_epi64((const __m128i *)w7);

    __m128i t0 = _mm_unpacklo_epi8(r0, r1), t1 = _mm_unpacklo_epi8(r2, r3);
    __m128i t2 = _mm_unpacklo_epi8(r4, r5), t3 = _mm_unpacklo_epi8(r6, r7);
    __m128i u0 = _mm_unpacklo_epi16(t0, t1), u1 = _mm_unpackhi_epi16(t0, t1);
    __m128i u2 = _mm_unpacklo_epi16(t2, t3), u3 = _mm_unpackhi_epi16(t2, t3);
    __m128i c01 = _mm_unpacklo_epi32(u0, u2), c23 = _mm_unpackhi_epi32(u0, u2);
    __m128i c45 = _mm_unpacklo_epi32(u1, u3), c67 = _mm_unpackhi_epi32(u1, u3);

    out[0] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c01));
    out[1] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c01, 8)));
    out[2] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c23));
    out[3] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c23, 8)));
    out[4] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c45));
    out[5] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c45, 8)));
    out[6] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(c67));
    out[7] = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(c67, 8)));
}

#include "avx2_gemm.inc"
#include "avx2_conv.inc"
#include "avx2_reduce.inc"
#include "avx2_attn.inc"
#ifndef VELTA_X86_FAST
#include "avx2_exact_only.inc"
#endif

// ---------------------------------------------------------------------------
// Registration
// ---------------------------------------------------------------------------

void X86_REGISTER(velta_kernels *out, velta_arithmetic arithmetic) {
    out->run[LINEAR] = x86_linear;
    out->run[CONV] = x86_conv;
    out->run[DEPTHWISE] = x86_depthwise;
    out->run[ATTENTION] = x86_attention;
    out->run[GLOBAL_AVG] = x86_reduce;
    out->run[LAYERNORM] = x86_reduce;
    out->run[RMSNORM] = x86_reduce;
#ifdef VELTA_X86_FAST
    if (arithmetic == VELTA_ARITH_FLOAT32) {
        out->run[SILU] = x86_fast_unary_trans;
        out->run[TANH] = x86_fast_unary_trans;
        out->run[GELU_TANH] = x86_fast_unary_trans;
    }
#else
    (void)arithmetic;
    out->encode = x86_encode_array;
    out->decode = x86_decode_result;
    out->run[POOL] = x86_exact_pool;
    out->run[RELU] = x86_exact_unary_bf16_fast;
    out->run[RELU6] = x86_exact_unary_bf16_fast;
    out->run[SILU] = x86_exact_unary_bf16_fast;
    out->run[MISH] = x86_exact_unary_bf16_fast;
    out->run[TANH] = x86_exact_unary_bf16_fast;
    out->run[GELU] = x86_exact_unary_bf16_fast;
    out->run[GELU_TANH] = x86_exact_unary_bf16_fast;
    out->run[NEG] = x86_exact_unary_bf16_fast;
    out->run[ADD] = x86_exact_binary;
    out->run[MUL] = x86_exact_binary;
    out->run[LE] = x86_exact_binary;
    out->run[PERMUTE] = x86_exact_permute;
    out->run[GATHER] = x86_exact_gather;
#endif
}

#ifdef VELTA_X86_FAST
const char *velta_x86_fast_linear(const kernel_call *c) { return x86_linear(c); }
const char *velta_x86_fast_conv(const kernel_call *c) { return x86_conv(c); }
#endif
