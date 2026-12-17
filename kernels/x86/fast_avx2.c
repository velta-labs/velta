// Fast mode: AVX2+FMA kernels compiled from exact_avx2.c with FMA, horizontal GEMV,
// scoped FTZ+DAZ, and fast AVX2 transcendentals enabled.
// Results stay within float32 tolerance of the reference but are not bit-exact.
#define VELTA_X86_FAST
#include "exact_avx2.c"
