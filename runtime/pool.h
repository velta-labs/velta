#ifndef VELTA_POOL_H
#define VELTA_POOL_H

#include <stddef.h>

typedef void (*velta_work_fn)(size_t start, size_t end, int tid, void *arg);
void velta_parallel_for(int threads, size_t count, velta_work_fn fn, void *arg);

#endif
