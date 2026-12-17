// Zero-dependency C11 + POSIX pthread worker pool for Velta CPU kernels.
//
// Persistent worker threads are spawned lazily up to min(threads, VELTA_POOL_MAX).
// The calling thread runs tid=0 immediately while workers execute tid=1..n-1.
// Each worker has its own generation slot so partial dispatches (n < spawned+1)
// never wake or race with idle workers. Workers spin briefly between consecutive
// layers of one velta_run() for sub-microsecond dispatch, then park on
// pthread_cond_wait (0% idle CPU). Concurrent velta_run() calls from multiple
// user threads never block each other: the first caller owns the pool via
// trylock and concurrent callers run serially.

#if !defined(__APPLE__) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "pool.h"
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>

enum {
    VELTA_POOL_MAX = 64,
    VELTA_SPIN_ITERS = 4000,
};

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(__i386__)
    __asm__ volatile("pause" ::: "memory");
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#endif
}

typedef struct {
    _Alignas(64) atomic_uint gen;
    atomic_int sleeping;
    int tid;
} worker_slot;

typedef struct {
    pthread_mutex_t dispatch_mu;
    pthread_mutex_t wake_mu;
    pthread_cond_t wake_cv;

    atomic_int remaining;
    atomic_bool stop;

    velta_work_fn fn;
    void *arg;
    size_t count;
    int active;

    int spawned; // number of live worker threads (tids 1..spawned)
    pthread_t threads[VELTA_POOL_MAX - 1];
    worker_slot slots[VELTA_POOL_MAX]; // slot 0 unused; workers use slots[1..VELTA_POOL_MAX-1]
} velta_pool;

static velta_pool g_pool = {
    .dispatch_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_mu = PTHREAD_MUTEX_INITIALIZER,
    .wake_cv = PTHREAD_COND_INITIALIZER,
};

static pthread_once_t g_atfork_once = PTHREAD_ONCE_INIT;

static void pool_after_fork(void) {
    // In a forked child, worker threads no longer exist; reset pool cleanly.
    pthread_mutex_init(&g_pool.dispatch_mu, NULL);
    pthread_mutex_init(&g_pool.wake_mu, NULL);
    pthread_cond_init(&g_pool.wake_cv, NULL);
    atomic_store_explicit(&g_pool.remaining, 0, memory_order_relaxed);
    atomic_store_explicit(&g_pool.stop, false, memory_order_relaxed);
    g_pool.fn = NULL;
    g_pool.arg = NULL;
    g_pool.count = 0;
    g_pool.active = 0;
    g_pool.spawned = 0;
    for (int i = 0; i < VELTA_POOL_MAX; i++) {
        atomic_store_explicit(&g_pool.slots[i].gen, 0, memory_order_relaxed);
        atomic_store_explicit(&g_pool.slots[i].sleeping, 0, memory_order_relaxed);
        g_pool.slots[i].tid = 0;
    }
}

static void register_atfork(void) { (void)pthread_atfork(NULL, NULL, pool_after_fork); }

static inline void slice_range(size_t count, int n_active, int tid, size_t *start, size_t *end) {
    size_t base = count / (size_t)n_active;
    size_t rem = count % (size_t)n_active;
    size_t t = (size_t)tid;
    *start = t * base + (t < rem ? t : rem);
    *end = *start + base + (t < rem ? 1 : 0);
}

static void *worker_main(void *arg) {
    worker_slot *slot = (worker_slot *)arg;
    int tid = slot->tid;
    unsigned seen = 0;

    for (;;) {
        unsigned cur = atomic_load_explicit(&slot->gen, memory_order_acquire);
        if (cur == seen) {
            for (int spin = 0; spin < VELTA_SPIN_ITERS; spin++) {
                if (atomic_load_explicit(&g_pool.stop, memory_order_acquire)) return NULL;
                cur = atomic_load_explicit(&slot->gen, memory_order_acquire);
                if (cur != seen) break;
                cpu_relax();
            }
        }
        if (cur == seen) {
            pthread_mutex_lock(&g_pool.wake_mu);
            atomic_store_explicit(&slot->sleeping, 1, memory_order_seq_cst);
            for (;;) {
                if (atomic_load_explicit(&g_pool.stop, memory_order_seq_cst)) {
                    atomic_store_explicit(&slot->sleeping, 0, memory_order_relaxed);
                    pthread_mutex_unlock(&g_pool.wake_mu);
                    return NULL;
                }
                cur = atomic_load_explicit(&slot->gen, memory_order_seq_cst);
                if (cur != seen) break;
                pthread_cond_wait(&g_pool.wake_cv, &g_pool.wake_mu);
            }
            atomic_store_explicit(&slot->sleeping, 0, memory_order_relaxed);
            pthread_mutex_unlock(&g_pool.wake_mu);
        }
        if (atomic_load_explicit(&g_pool.stop, memory_order_acquire)) return NULL;
        seen = cur;

        size_t start, end;
        slice_range(g_pool.count, g_pool.active, tid, &start, &end);
        g_pool.fn(start, end, tid, g_pool.arg);
        atomic_fetch_sub_explicit(&g_pool.remaining, 1, memory_order_release);
    }
}

void velta_parallel_for(int threads, size_t count, velta_work_fn fn, void *arg) {
    if (!count) return;
    if (threads <= 1 || count == 1) {
        fn(0, count, 0, arg);
        return;
    }
    if (pthread_mutex_trylock(&g_pool.dispatch_mu) != 0) {
        fn(0, count, 0, arg);
        return;
    }
    pthread_once(&g_atfork_once, register_atfork);

    int n = threads;
    if (n > VELTA_POOL_MAX) n = VELTA_POOL_MAX;
    if ((size_t)n > count) n = (int)count;

    while (g_pool.spawned < n - 1) {
        int tid = g_pool.spawned + 1;
        worker_slot *slot = &g_pool.slots[tid];
        atomic_store_explicit(&slot->gen, 0, memory_order_relaxed);
        atomic_store_explicit(&slot->sleeping, 0, memory_order_relaxed);
        slot->tid = tid;
        if (pthread_create(&g_pool.threads[g_pool.spawned], NULL, worker_main, slot) != 0) {
            n = g_pool.spawned + 1;
            break;
        }
        g_pool.spawned++;
    }
    if (n <= 1) {
        pthread_mutex_unlock(&g_pool.dispatch_mu);
        fn(0, count, 0, arg);
        return;
    }

    g_pool.fn = fn;
    g_pool.arg = arg;
    g_pool.count = count;
    g_pool.active = n;
    atomic_store_explicit(&g_pool.remaining, n - 1, memory_order_relaxed);

    bool need_wake = false;
    for (int t = 1; t < n; t++) {
        atomic_fetch_add_explicit(&g_pool.slots[t].gen, 1, memory_order_seq_cst);
        if (atomic_load_explicit(&g_pool.slots[t].sleeping, memory_order_seq_cst))
            need_wake = true;
    }
    if (need_wake) {
        pthread_mutex_lock(&g_pool.wake_mu);
        pthread_cond_broadcast(&g_pool.wake_cv);
        pthread_mutex_unlock(&g_pool.wake_mu);
    }

    size_t start0, end0;
    slice_range(count, n, 0, &start0, &end0);
    fn(start0, end0, 0, arg);

    for (int spin = 0; atomic_load_explicit(&g_pool.remaining, memory_order_acquire) > 0; spin++) {
        if (spin < 1024)
            cpu_relax();
        else
            sched_yield();
    }

    pthread_mutex_unlock(&g_pool.dispatch_mu);
}

__attribute__((destructor)) static void velta_pool_shutdown(void) {
    if (!g_pool.spawned) return;
    pthread_mutex_lock(&g_pool.wake_mu);
    atomic_store_explicit(&g_pool.stop, true, memory_order_seq_cst);
    pthread_cond_broadcast(&g_pool.wake_cv);
    pthread_mutex_unlock(&g_pool.wake_mu);
    for (int i = 0; i < g_pool.spawned; i++) pthread_join(g_pool.threads[i], NULL);
    g_pool.spawned = 0;
}
