#include "kernels.h"
#include "sha256.h"
#include <stdlib.h>

#if defined(VELTA_HAVE_X86_KERNELS) && defined(__x86_64__)
#include "../kernels/x86/x86.h"
#include <cpuid.h>
#elif defined(VELTA_HAVE_ARM64_KERNELS) && defined(__aarch64__)
#include "../kernels/arm64/arm64.h"
#ifdef __linux__
#include <sys/auxv.h>
#ifndef HWCAP_ASIMD
#define HWCAP_ASIMD (1 << 1)
#endif
#ifndef HWCAP_ASIMDDP
#define HWCAP_ASIMDDP (1 << 20)
#endif
#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif
#endif

static bool optimized(void) {
    const char *disable = getenv("VELTA_NO_KERNELS");
    if (disable && disable[0] && disable[0] != '0') return false;
#if defined(VELTA_HAVE_X86_KERNELS) && defined(__x86_64__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2");
#elif defined(VELTA_HAVE_ARM64_KERNELS) && defined(__aarch64__)
#ifdef __linux__
    return getauxval(AT_HWCAP) & HWCAP_ASIMD;
#else
    return true; // Apple Silicon always has NEON
#endif
#else
    return false;
#endif
}

#if defined(VELTA_HAVE_X86_KERNELS) && defined(__x86_64__) && defined(VELTA_HAVE_X86_VNNI)
static bool has_avx_vnni(void) {
    unsigned a = 0, b = 0, c = 0, d = 0;
    if (!__builtin_cpu_supports("avx2") || !__builtin_cpu_supports("fma")) return false;
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d) || a < 1) return false;
    if (!__get_cpuid_count(7, 1, &a, &b, &c, &d)) return false;
    return (a & (1u << 4)) != 0;
}

static bool vnni_enabled(void) {
    const char *env = getenv("VELTA_VNNI");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return has_avx_vnni();
}
#endif

#if defined(VELTA_HAVE_ARM64_KERNELS) && defined(__aarch64__) && defined(VELTA_HAVE_ARM64_SDOT)
static bool has_arm64_dotprod(void) {
#ifdef __linux__
    return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__APPLE__)
    int val = 0;
    size_t len = sizeof(val);
    if (sysctlbyname("hw.optional.arm.FEAT_DotProd", &val, &len, NULL, 0) == 0 && val != 0)
        return true;
    return false;
#else
    return false;
#endif
}

static bool sdot_enabled(void) {
    const char *env = getenv("VELTA_SDOT");
    if (env && env[0] == '0' && env[1] == '\0') return false;
    return has_arm64_dotprod();
}
#endif

const char *velta_cpu_features(void) {
    if (!optimized()) return "portable reference";
#if defined(VELTA_HAVE_X86_KERNELS) && defined(__x86_64__)
    bool fma = __builtin_cpu_supports("fma");
    bool sha = velta_has_sha_ni();
#ifdef VELTA_HAVE_X86_VNNI
    if (fma && vnni_enabled())
        return sha ? "x86 AVX2/FMA/AVX-VNNI/SHA-NI" : "x86 AVX2/FMA/AVX-VNNI";
#endif
    if (fma) return sha ? "x86 AVX2/FMA/SHA-NI" : "x86 AVX2/FMA";
    return sha ? "x86 AVX2/SHA-NI" : "x86 AVX2";
#elif defined(VELTA_HAVE_ARM64_KERNELS) && defined(__aarch64__)
#ifdef VELTA_HAVE_ARM64_SDOT
    if (sdot_enabled()) return "ARM64 NEON/DotProd";
#endif
    return "ARM64 NEON";
#else
    return "portable reference";
#endif
}

// Start with a complete portable implementation. Override supported entries here.
// Mixed models keep all overrides. Each LINEAR checks its own weight storage.
void velta_select_kernels(velta_kernels *out, velta_arithmetic arithmetic, velta_mode mode) {
    *out = velta_reference;
    if (!optimized()) return;
#if defined(VELTA_HAVE_X86_KERNELS) && defined(__x86_64__)
    velta_x86_register_exact(out, arithmetic);
    if (mode == VELTA_MODE_FAST && __builtin_cpu_supports("fma")) {
        velta_x86_register_fast(out, arithmetic);
#ifdef VELTA_HAVE_X86_VNNI
        if (vnni_enabled()) velta_x86_register_fast_vnni(out, arithmetic);
#endif
    }
#elif defined(VELTA_HAVE_ARM64_KERNELS) && defined(__aarch64__)
    velta_arm64_register_exact(out, arithmetic);
    if (mode == VELTA_MODE_FAST) {
        velta_arm64_register_fast(out, arithmetic);
#ifdef VELTA_HAVE_ARM64_SDOT
        if (sdot_enabled()) velta_arm64_register_fast_sdot(out, arithmetic);
#endif
    }
#else
    (void)arithmetic;
    (void)mode;
#endif
}
