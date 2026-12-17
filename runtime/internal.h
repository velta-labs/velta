#ifndef VELTA_INTERNAL_H
#define VELTA_INTERNAL_H
#include "kernels.h"
#include <stddef.h>

typedef struct {
    tensor t;
    size_t root, end, offset; // end is a value index, 0 means never read
    bool output;
} value;

// Storage for unaligned or byte-swapped parameters.
typedef struct chunk {
    struct chunk *next;
    max_align_t data[];
} chunk;

struct velta_program {
    velta_arithmetic arithmetic;
    size_t inputs, outputs, count, *results;
    value *values;
    step *steps;
    size_t arena, parameters, workspace, scores;
    uint8_t *payload; // copied parameters or a file read into memory
    chunk *owned;
    void *map; // read-only file mapping
    size_t map_size;
    char **input_names, **output_names, *metadata;
};

static inline bool elements(tensor *t) {
    size_t n = 1;
    bool empty = false;
    for (size_t i = 0; i < t->rank; i++) {
        if (!t->dim[i])
            empty = true;
        else if (t->dim[i] > PTRDIFF_MAX / 4 / n)
            return false;
        else
            n *= t->dim[i];
    }
    t->count = empty ? 0 : n;
    return t->rank != 0;
}

// Called after elements() has checked the logical shape and its products.
static inline bool q4_sizes(const tensor *t, size_t *bytes, size_t *scales) {
    if (t->rank != 2 || !t->dim[1]) return false;
    *bytes = t->dim[0] * q4_stride(t->dim[1]);
    *scales = t->dim[0] * q4_groups(t->dim[1]);
    return true;
}

extern const char *const velta_op_names[OP_COUNT];

// Copy parameters into payload, or point into data and convert only where needed.
bool velta_parse(velta_program *p, const uint8_t *data, size_t size, bool copy,
                 char *err, size_t err_cap);
bool velta_infer(velta_program *p, size_t i);
bool velta_plan(velta_program *p);
#endif
