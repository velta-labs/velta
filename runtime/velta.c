#define _POSIX_C_SOURCE 200809L
#include "backend.h"
#include "sha256.h"
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__unix__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define VELTA_MMAP
#endif

struct velta_ctx {
    const velta_program *p;
    int threads;
    velta_kernels kernels;
    tensor *values;
    const tensor **args;
    void *arena, *scratch;
    velta_buf aux;
    velta_worker *workers;
    const velta_backend *backend;
    void *handle, *state;
};

const char *velta_version(void) { return VELTA_VERSION; }
uint32_t velta_format_version(void) { return VELTA_FORMAT_VERSION; }

const uint16_t *velta_bf16_lut_by_name(const char *name) {
    if (!name) return NULL;
    if (!strcmp(name, "exp")) return velta_bf16_lut(ATTENTION);
    for (operation op = RELU; op <= GELU_TANH; op++)
        if (!strcmp(name, velta_op_names[op])) return velta_bf16_lut(op);
    return NULL;
}

static void fail(char *err, size_t cap, const char *message) {
    if (err && cap) snprintf(err, cap, "%s", message);
}

void velta_free(velta_program *p) {
    if (!p) return;
    if (p->steps)
        for (size_t i = p->inputs; i < p->count; i++) free(p->steps[i - p->inputs].ids);
    free(p->steps);
    free(p->values);
    free(p->results);
    if (p->input_names)
        for (size_t i = 0; i < p->inputs; i++) free(p->input_names[i]);
    if (p->output_names)
        for (size_t i = 0; i < p->outputs; i++) free(p->output_names[i]);
    free(p->input_names);
    free(p->output_names);
    free(p->metadata);
    free(p->payload);
    while (p->owned) {
        chunk *next = p->owned->next;
        free(p->owned);
        p->owned = next;
    }
#ifdef VELTA_MMAP
    if (p->map) munmap(p->map, p->map_size);
#endif
    free(p);
}

static velta_program *load(const uint8_t *data, size_t size, bool copy, char *err, size_t cap) {
    uint8_t digest[32];
    // Magic, version 1 and zero flags in little-endian byte order.
    static const uint8_t prefix[16] = {0x89, 'V', 'E', 'L', 'T', 'A', '\r', '\n', VELTA_FORMAT_VERSION};
    if (!data || size < 56 || memcmp(data, prefix, sizeof prefix)) {
        fail(err, cap, "Expected a Velta program, version 1");
        return NULL;
    }
    size -= 32;
    velta_sha256(data, size, digest);
    if (memcmp(digest, data + size, 32)) {
        fail(err, cap, "Velta program checksum mismatch");
        return NULL;
    }
    velta_program *p = calloc(1, sizeof *p);
    if (!p) {
        fail(err, cap, "Cannot allocate program");
        return NULL;
    }
    if (!velta_parse(p, data, size, copy, err, cap)) {
        velta_free(p);
        return NULL;
    }
    return p;
}

velta_program *velta_load(const uint8_t *data, size_t size, char *err, size_t cap) {
    return load(data, size, true, err, cap);
}

velta_program *velta_load_view(const uint8_t *data, size_t size, char *err, size_t cap) {
    return load(data, size, false, err, cap);
}

// Read a stream whole. The caller frees the buffer.
static uint8_t *read_all(FILE *file, size_t *size) {
    uint8_t *data = NULL;
    size_t n = 0, capacity = 0;
    for (;;) {
        if (n == capacity) {
            uint8_t *grown = capacity > SIZE_MAX / 2 ? NULL : realloc(data, capacity * 2 + 4096);
            if (!grown) break;
            data = grown;
            capacity = capacity * 2 + 4096;
        }
        size_t got = fread(data + n, 1, capacity - n, file);
        n += got;
        if (!got) break;
    }
    if (n == capacity || ferror(file)) {
        free(data);
        return NULL;
    }
    *size = n;
    return data;
}

velta_program *velta_load_file(const char *path, char *err, size_t cap) {
#ifdef VELTA_MMAP
    // Map regular files read-only. Parameters stay in the page cache.
    int fd = path ? open(path, O_RDONLY) : -1;
    struct stat st;
    void *map = MAP_FAILED;
    if (fd >= 0 && !fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
        (uintmax_t)st.st_size <= SIZE_MAX)
        map = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (fd >= 0) close(fd);
    if (map != MAP_FAILED) {
        velta_program *p = velta_load_view(map, st.st_size, err, cap);
        if (p) {
            p->map = map;
            p->map_size = st.st_size;
        } else
            munmap(map, st.st_size);
        return p;
    }
#endif
    // Otherwise the program keeps the one buffer read from the stream.
    FILE *file = path ? fopen(path, "rb") : NULL;
    size_t size = 0;
    if (!file) {
        fail(err, cap, "Cannot open Velta file");
        return NULL;
    }
    uint8_t *data = read_all(file, &size);
    fclose(file);
    if (!data) {
        fail(err, cap, "Cannot read Velta file");
        return NULL;
    }
    velta_program *p = velta_load_view(data, size, err, cap);
    if (p)
        p->payload = data;
    else
        free(data);
    return p;
}

velta_arithmetic velta_program_arithmetic(const velta_program *p) { return p->arithmetic; }
size_t velta_program_num_inputs(const velta_program *p) { return p->inputs; }
size_t velta_program_num_outputs(const velta_program *p) { return p->outputs; }
size_t velta_program_num_steps(const velta_program *p) { return p->count - p->inputs; }
size_t velta_program_arena_bytes(const velta_program *p) { return p->arena; }
size_t velta_program_parameter_bytes(const velta_program *p) { return p->parameters; }

const char *velta_program_input_name(const velta_program *p, size_t i) {
    return i < p->inputs ? p->input_names[i] : NULL;
}
const char *velta_program_output_name(const velta_program *p, size_t i) {
    return i < p->outputs ? p->output_names[i] : NULL;
}
const char *velta_program_metadata_json(const velta_program *p) { return p->metadata; }

static velta_tensor_info info(const tensor *t) {
    velta_tensor_info result = {0};
    result.dtype = t->type == BOOL  ? VELTA_DTYPE_BOOL
                   : t->type == I32 ? VELTA_DTYPE_I32
                                    : VELTA_DTYPE_F32;
    result.ndim = t->rank;
    memcpy(result.shape, t->dim, t->rank * sizeof(size_t));
    result.nbytes = t->count * (t->type == BOOL ? 1 : 4);
    return result;
}

velta_tensor_info velta_program_input_info(const velta_program *p, size_t i) {
    return i < p->inputs ? info(&p->values[i].t) : (velta_tensor_info){0};
}
velta_tensor_info velta_program_output_info(const velta_program *p, size_t i) {
    return i < p->outputs ? info(&p->values[p->results[i]].t) : (velta_tensor_info){0};
}

void velta_ctx_free(velta_ctx *c) {
    if (!c) return;
    if (c->state) c->backend->destroy(c->state);
    velta_backend_close(c->handle);
    free(c->arena);
    free(c->scratch);
    free(c->aux.data);
    for (int i = 0; i < c->threads; i++)
        for (size_t j = 0; j < VELTA_WORKER_SLOTS; j++) free(c->workers[i].slot[j].data);
    free(c->workers);
    free(c->values);
    free(c->args);
    free(c);
}

velta_ctx *velta_ctx_create(const velta_program *p, const velta_ctx_options *opts,
                            char *err, size_t cap) {
    const velta_ctx_options defaults = velta_ctx_options_default();
    if (!opts) opts = &defaults;
    if (!p || opts->struct_size != sizeof *opts || opts->threads < 0 ||
        (opts->mode != VELTA_MODE_EXACT && opts->mode != VELTA_MODE_FAST) ||
        (opts->device != VELTA_DEVICE_CPU && opts->device != VELTA_DEVICE_CUDA &&
         opts->device != VELTA_DEVICE_METAL)) {
        fail(err, cap, "Invalid execution options");
        return NULL;
    }
    int threads = opts->threads ? opts->threads : 1;
    velta_mode mode = opts->mode;
    velta_device device = opts->device;
#ifndef _OPENMP
    threads = 1;
#endif
    velta_ctx *c = calloc(1, sizeof *c);
    if (!c) goto oom;
    c->p = p;
    if (device != VELTA_DEVICE_CPU) {
        c->backend = velta_backend_open(device, &c->handle, err, cap);
        if (c->backend)
            c->state = c->backend->create(p, mode, velta_bf16_lut, err, cap);
        if (c->state) return c;
        velta_ctx_free(c);
        return NULL;
    }
    if (p->scores > PTRDIFF_MAX / sizeof(float) / threads) goto oom;
    size_t scratch = p->scores * threads * sizeof(float);
    if (scratch < p->workspace) scratch = p->workspace;
    c->arena = malloc(p->arena ? p->arena : 1);
    c->scratch = malloc(scratch ? scratch : 1);
    c->values = calloc(p->count, sizeof(tensor));
    size_t max_args = 1;
    for (size_t i = 0; i < p->count - p->inputs; i++)
        if (max_args < p->steps[i].n) max_args = p->steps[i].n;
    c->args = calloc(max_args, sizeof(tensor *));
    if (!c->arena || !c->scratch || !c->values || !c->args) goto oom;
    c->workers = calloc(threads, sizeof *c->workers);
    if (!c->workers) goto oom;
    c->threads = threads;
    velta_select_kernels(&c->kernels, p->arithmetic, mode);
    for (size_t i = 0; i < p->count; i++) {
        c->values[i] = p->values[i].t;
        if (!c->values[i].data) c->values[i].data = (uint8_t *)c->arena + p->values[i].offset;
    }
    return c;
oom:
    velta_ctx_free(c);
    fail(err, cap, "Cannot allocate execution context");
    return NULL;
}

static velta_status invalid_arg(char *err, size_t cap, const char *message) {
    fail(err, cap, message);
    return VELTA_ERR_INVALID_ARG;
}

velta_status velta_run(velta_ctx *c, const void *const *inputs, void *const *outputs, char *err,
                       size_t cap) {
    if (!c || !inputs || !outputs) return invalid_arg(err, cap, "Missing execution buffers");
    const velta_program *p = c->p;
    for (size_t i = 0; i < p->inputs; i++)
        if (!inputs[i]) return invalid_arg(err, cap, "Missing input");
    for (size_t j = 0; j < p->outputs; j++) {
        if (!outputs[j]) return invalid_arg(err, cap, "Missing output");
        uintptr_t dst = (uintptr_t)outputs[j];
        size_t n = velta_program_output_info(p, j).nbytes;
        for (size_t i = 0; i < p->inputs; i++) {
            uintptr_t src = (uintptr_t)inputs[i];
            size_t m = velta_program_input_info(p, i).nbytes;
            if (m && n && (src <= dst ? dst - src < m : src - dst < n))
                return invalid_arg(err, cap, "Output overlaps an input");
        }
    }
    if (c->backend)
        return c->backend->run(c->state, inputs, outputs, err, cap) ? VELTA_ERR_BACKEND : VELTA_OK;
    volatile float tiny = FLT_TRUE_MIN;
    if (p->arithmetic && tiny * 2 == 0) {
        fail(err, cap, "BF16 requires gradual underflow");
        return VELTA_ERR_RUNTIME;
    }
    for (size_t i = 0; i < p->inputs; i++) {
        tensor *t = c->values + i;
        if (t->type == BF16)
            c->kernels.encode(t->count, inputs[i], t->data, c->threads);
        else
            memcpy(t->data, inputs[i], t->count * width(t->type));
    }
    for (size_t i = p->inputs; i < p->count; i++) {
        const step *s = p->steps + i - p->inputs;
        if (s->op == PARAM || (s->op == RESHAPE && p->values[i].root != i)) continue;
        for (size_t j = 0; j < s->n; j++) c->args[j] = c->values + s->ids[j];
        kernel_call call = {s, c->args, c->values + i, c->scratch, &c->aux,
                            c->workers, NULL, c->threads};
        if (p->arithmetic && velta_op_has_bf16_lut(s->op))
            call.table = c->kernels.lut(s->op);
        const char *message = c->kernels.run[s->op](&call);
        if (message) {
            if (err && cap) snprintf(err, cap, "step %zu %s", i - p->inputs, message);
            return VELTA_ERR_RUNTIME;
        }
    }
    for (size_t j = 0; j < p->outputs; j++)
        c->kernels.decode(c->values + p->results[j], outputs[j], c->threads);
    return VELTA_OK;
}
