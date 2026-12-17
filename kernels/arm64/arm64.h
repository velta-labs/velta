#ifndef VELTA_KERNELS_ARM64_H
#define VELTA_KERNELS_ARM64_H

#include "../../runtime/kernels.h"

void velta_arm64_register_exact(velta_kernels *out, velta_arithmetic arithmetic);
void velta_arm64_register_fast(velta_kernels *out, velta_arithmetic arithmetic);
const char *velta_arm64_fast_linear(const kernel_call *c);
const char *velta_arm64_fast_conv(const kernel_call *c);
#ifdef VELTA_HAVE_ARM64_SDOT
void velta_arm64_register_fast_sdot(velta_kernels *out, velta_arithmetic arithmetic);
#endif

#endif
