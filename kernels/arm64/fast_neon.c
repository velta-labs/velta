// Fast mode: the exact NEON kernels with every product fused into its sum (vfmaq_f32).
// Results stay within float32 tolerance of the reference but are not bit-exact.
#define VELTA_ARM64_FAST
#include "exact_neon.c"
