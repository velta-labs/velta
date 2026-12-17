#ifndef VELTA_BACKEND_H
#define VELTA_BACKEND_H
#include "internal.h"

// Make hashes the shared headers. Standalone builds must use matching headers.
#ifndef VELTA_BACKEND_ABI
#define VELTA_BACKEND_ABI 0x56454c5441414249ULL
#endif

typedef const uint16_t *(*velta_lut_fn)(operation);
typedef struct {
    size_t struct_size;
    uint64_t abi_version;
    velta_device device;
    void *(*create)(const velta_program *, velta_mode, velta_lut_fn, char *, size_t);
    int (*run)(void *, const void *const *, void *const *, char *, size_t);
    void (*destroy)(void *);
} velta_backend;

const velta_backend *velta_backend_open(velta_device device, void **handle,
                                        char *err, size_t cap);
void velta_backend_close(void *handle);
#endif
