#ifndef VELTA_H
#define VELTA_H

#include <stddef.h>
#include <stdint.h>

#ifndef VELTA_API
#if defined(_WIN32)
#ifdef VELTA_BUILD
#define VELTA_API __declspec(dllexport)
#else
#define VELTA_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) || defined(__clang__)
#define VELTA_API __attribute__((visibility("default")))
#else
#define VELTA_API
#endif
#endif

#define VELTA_VERSION "0.1.0"
#define VELTA_FORMAT_VERSION 1u

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    VELTA_OK = 0,
    VELTA_ERR_INVALID_ARG = -1,
    VELTA_ERR_FORMAT = -2,
    VELTA_ERR_CHECKSUM = -3,
    VELTA_ERR_IO = -4,
    VELTA_ERR_OOM = -5,
    VELTA_ERR_BACKEND = -6,
    VELTA_ERR_RUNTIME = -7
} velta_status;

typedef enum {
    VELTA_ARITH_FLOAT32 = 0,
    VELTA_ARITH_BF16_INT8 = 1,
    VELTA_ARITH_BF16_INT4 = 2
} velta_arithmetic;
typedef enum { VELTA_DTYPE_F32 = 0, VELTA_DTYPE_I32 = 1, VELTA_DTYPE_BOOL = 2 } velta_dtype;
typedef enum { VELTA_MODE_EXACT = 0, VELTA_MODE_FAST = 1 } velta_mode;
typedef enum { VELTA_DEVICE_CPU = 0, VELTA_DEVICE_CUDA = 1, VELTA_DEVICE_METAL = 2 } velta_device;

typedef struct {
    int32_t dtype; // VELTA_DTYPE_*
    size_t ndim, shape[8], nbytes;
} velta_tensor_info;

typedef struct velta_program velta_program;
typedef struct velta_ctx velta_ctx;

typedef struct {
    size_t struct_size; // sizeof(velta_ctx_options)
    int threads;        // 0 selects the default (1)
    int32_t mode;       // VELTA_MODE_*
    int32_t device;     // VELTA_DEVICE_*
} velta_ctx_options;

static inline velta_ctx_options velta_ctx_options_default(void) {
    velta_ctx_options o = {sizeof(velta_ctx_options), 1, VELTA_MODE_EXACT, VELTA_DEVICE_CPU};
    return o;
}

VELTA_API const char *velta_version(void);
VELTA_API uint32_t velta_format_version(void);
// Borrowed 65536-entry table for relu, relu6, silu, mish, tanh, gelu, gelu_tanh or exp.
// Returns NULL for a missing or unknown name.
VELTA_API const uint16_t *velta_bf16_lut_by_name(const char *name);
// CPU kernels enabled for this build, processor and VELTA_NO_KERNELS setting.
VELTA_API const char *velta_cpu_features(void);

// velta_load copies the parameters once, so data may be released after it returns.
VELTA_API velta_program *velta_load(const uint8_t *data, size_t size, char *err, size_t err_cap);
// velta_load_view reads parameters in place. Keep data alive and unchanged until
// velta_free. Aligned little-endian parameters are read without copying.
VELTA_API velta_program *velta_load_view(const uint8_t *data, size_t size, char *err, size_t err_cap);
// velta_load_file maps a regular file read-only, else reads it whole. Do not modify or
// truncate a mapped file until velta_free.
VELTA_API velta_program *velta_load_file(const char *path, char *err, size_t err_cap);
VELTA_API void velta_free(velta_program *prog);

VELTA_API velta_arithmetic velta_program_arithmetic(const velta_program *prog);
VELTA_API size_t velta_program_num_inputs(const velta_program *prog);
VELTA_API size_t velta_program_num_outputs(const velta_program *prog);
VELTA_API velta_tensor_info velta_program_input_info(const velta_program *prog, size_t idx);
VELTA_API velta_tensor_info velta_program_output_info(const velta_program *prog, size_t idx);
// Borrowed UTF-8 strings valid until velta_free. NULL if absent or out of range.
VELTA_API const char *velta_program_input_name(const velta_program *prog, size_t idx);
VELTA_API const char *velta_program_output_name(const velta_program *prog, size_t idx);
VELTA_API const char *velta_program_metadata_json(const velta_program *prog);
VELTA_API size_t velta_program_arena_bytes(const velta_program *prog);
VELTA_API size_t velta_program_parameter_bytes(const velta_program *prog);
VELTA_API size_t velta_program_num_steps(const velta_program *prog);

// Keep prog alive until all its contexts are freed. Use one context per concurrent call.
// Pass NULL for single-threaded exact CPU execution.
VELTA_API velta_ctx *velta_ctx_create(const velta_program *prog, const velta_ctx_options *opts,
                                     char *err, size_t err_cap);
VELTA_API void velta_ctx_free(velta_ctx *ctx);
// Pass contiguous, native-endian buffers of the sizes above. Outputs must be distinct
// from inputs. Returns VELTA_OK or a negative error code. Errors are copied to err if supplied.
VELTA_API velta_status velta_run(velta_ctx *ctx, const void *const *inputs, void *const *outputs,
                                 char *err, size_t err_cap);

#ifdef __cplusplus
}
#endif
#endif
