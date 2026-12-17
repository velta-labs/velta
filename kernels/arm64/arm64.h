#ifndef VELTA_KERNELS_ARM64_H
#define VELTA_KERNELS_ARM64_H

#include "../../runtime/kernels.h"

void velta_arm64_register_exact(velta_kernels *out, velta_arithmetic arithmetic);
void velta_arm64_register_fast(velta_kernels *out, velta_arithmetic arithmetic);

#endif
