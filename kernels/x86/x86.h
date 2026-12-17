#ifndef VELTA_KERNELS_X86_H
#define VELTA_KERNELS_X86_H

#include "../../runtime/kernels.h"

void velta_x86_register_exact(velta_kernels *out, velta_arithmetic arithmetic);
void velta_x86_register_fast(velta_kernels *out, velta_arithmetic arithmetic);
void velta_x86_register_fast_vnni(velta_kernels *out, velta_arithmetic arithmetic);

const char *velta_x86_fast_linear(const kernel_call *c);
const char *velta_x86_fast_conv(const kernel_call *c);

#endif
