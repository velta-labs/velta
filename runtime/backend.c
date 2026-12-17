#define _GNU_SOURCE
#include "backend.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(__unix__) || defined(__APPLE__)
#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

typedef struct {
    const char *env, *name, *dev_path;
} plugin;

static const plugin plugins[] = {
    [VELTA_DEVICE_CUDA] = {"VELTA_CUDA_LIB", "libvelta_cuda.so",
                           "../kernels/cuda/libvelta_cuda.so"},
    [VELTA_DEVICE_METAL] = {"VELTA_METAL_LIB", "libvelta_metal.dylib",
                            "../kernels/metal/libvelta_metal.dylib"},
};

static void *open_plugin(const plugin *spec) {
    const char *path = getenv(spec->env);
    if (path && *path) return dlopen(path, RTLD_NOW | RTLD_LOCAL);

    // Resolve relative to this library (or the standalone executable). Never
    // search the caller's working directory for an executable plugin.
    static const char anchor;
    Dl_info info;
    char file[PATH_MAX];
    if (!dladdr(&anchor, &info) || !realpath(info.dli_fname, file)) return NULL;
    char *base = strrchr(file, '/');
    if (!base) return NULL;
    base++;
    size_t left = sizeof file - (base - file);
    const char *name = spec->name;
    if (strlen(name) >= left) return NULL;
    strcpy(base, name);
    if (access(file, F_OK)) {
        name = spec->dev_path;
        if (strlen(name) >= left) return NULL;
        strcpy(base, name);
    }
    return dlopen(file, RTLD_NOW | RTLD_LOCAL);
}

const velta_backend *velta_backend_open(velta_device device, void **handle,
                                        char *err, size_t cap) {
    if ((unsigned)device >= sizeof plugins / sizeof *plugins || !plugins[device].name) {
        if (err && cap) snprintf(err, cap, "Invalid execution options");
        return NULL;
    }
    const plugin *spec = &plugins[device];
    *handle = open_plugin(spec);
    if (!*handle) {
        const char *why = dlerror();
        if (err && cap)
            snprintf(err, cap, "Cannot load %s. Set %s to the plugin path. %s",
                     spec->name, spec->env, why ? why : "Cannot locate runtime");
        return NULL;
    }
    const velta_backend *api = dlsym(*handle, "velta_backend_init");
    if (!api || api->struct_size != sizeof *api || api->abi_version != VELTA_BACKEND_ABI ||
        api->device != device || !api->create || !api->run || !api->destroy) {
        if (err && cap)
            snprintf(err, cap, "%s plugin ABI mismatch. Rebuild for ABI 0x%016llx",
                     spec->name, (unsigned long long)VELTA_BACKEND_ABI);
        dlclose(*handle);
        *handle = NULL;
        return NULL;
    }
    return api;
}

void velta_backend_close(void *handle) {
    if (handle) dlclose(handle);
}
#else
const velta_backend *velta_backend_open(velta_device device, void **handle,
                                        char *err, size_t cap) {
    (void)device;
    (void)handle;
    if (err && cap) snprintf(err, cap, "Device plugins require dlopen on this platform");
    return NULL;
}
void velta_backend_close(void *handle) { (void)handle; }
#endif
