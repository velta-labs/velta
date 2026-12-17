// velta-run: inspect, run and benchmark a .velta file with only the C runtime.
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE // clock_gettime, getrusage and link beside strict C11
#elif !defined(_WIN32)
#define _XOPEN_SOURCE 700 // clock_gettime, getrusage, link, open(O_EXCL)
#endif

#include "sha256.h"
#include "velta.h"
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

static const char USAGE[] =
    "usage: velta-run info MODEL\n"
    "       velta-run bench MODEL [--device cpu|cuda|metal] [--mode exact|fast]\n"
    "                       [--threads T] [--samples N] [--warmup N]\n"
    "       velta-run run MODEL IN... -o OUT [-o OUT...] [--overwrite]\n"
    "                     [--device cpu|cuda|metal] [--mode exact|fast] [--threads T]\n"
    "       velta-run --help | --version\n"
    "\n"
    "info   print dtypes, shapes, names, metadata and sizes\n"
    "bench  time calls on deterministic synthetic inputs (default: 30 samples\n"
    "       after 3 warmup calls). Inputs start at zero. Cache updates\n"
    "       that require unique indices use 0, 1, ..., n - 1.\n"
    "run    read one raw tensor file per input and write one per output\n"
    "\n"
    "Raw tensor files hold exactly the tensor's bytes: native-endian, C-order,\n"
    "no header. They are not the NPZ archives of the Python CLI (velta run).\n"
    "run refuses to replace an existing output unless --overwrite is given.\n";

static double now_ms(void) {
    struct timespec t;
#if defined(CLOCK_MONOTONIC)
    // Monotonic: immune to wall-clock adjustments during a benchmark.
    if (clock_gettime(CLOCK_MONOTONIC, &t) == 0) return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
#endif
    timespec_get(&t, TIME_UTC);
    return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

// Peak resident set size in MiB, or -1 if unknown.
static double peak_mib(void) {
#if defined(_WIN32)
    return -1;
#else
    struct rusage usage;
    if (getrusage(RUSAGE_SELF, &usage)) return -1;
#if defined(__APPLE__)
    return usage.ru_maxrss / 1048576.0; // bytes on macOS
#else
    return usage.ru_maxrss / 1024.0; // KiB on Linux and the BSDs
#endif
#endif
}

static void describe(const char *kind, size_t index, velta_tensor_info t, const char *name) {
    const char *types[] = {"float32", "int32", "bool"};
    const char *type = t.dtype >= 0 && t.dtype < 3 ? types[t.dtype] : "unknown";
    printf("%s %zu %s [", kind, index, type);
    for (size_t i = 0; i < t.ndim; i++) printf("%s%zu", i ? ", " : "", t.shape[i]);
    printf("]");
    if (name) printf(" \"%s\"", name);
    puts("");
}

static void print_metadata(const velta_program *p) {
    const char *meta = velta_program_metadata_json(p);
    if (!meta) {
        puts("metadata none");
        return;
    }
    size_t n = strlen(meta), cap = 240;
    printf("metadata %zu bytes %.*s%s\n", n, (int)(n > cap ? cap : n), meta, n > cap ? "..." : "");
}

static void print_digest(const char *label, const void *data, size_t size) {
    uint8_t digest[32];
    velta_sha256(data, size, digest);
    printf("%sSHA-256 ", label);
    for (int i = 0; i < 32; i++) printf("%02x", digest[i]);
    puts("");
}

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double percentile(const double *times, int n, double q) {
    double pos = q * (n - 1);
    int i = (int)pos;
    return i + 1 < n ? times[i] + (pos - i) * (times[i + 1] - times[i]) : times[i];
}

static int bench(velta_program *p, const velta_ctx_options *opts, int samples, int warmup,
                 double cold) {
    char err[256] = "Out of memory";
    int status = 1;
    size_t ni = velta_program_num_inputs(p), no = velta_program_num_outputs(p);
    const void **inputs = calloc(ni ? ni : 1, sizeof(void *));
    void **outputs = calloc(no ? no : 1, sizeof(void *));
    double *times = calloc(samples, sizeof(double));
    size_t total = 0;
    uint8_t *out = NULL;
    velta_ctx *ctx = NULL;
    if (!inputs || !outputs || !times) goto done;
    for (size_t i = 0; i < ni; i++) {
        velta_tensor_info t = velta_program_input_info(p, i);
        void *x = calloc(t.nbytes ? t.nbytes : 1, 1);
        if (!x) goto done;
        inputs[i] = x;
    }
    for (size_t i = 0; i < no; i++) {
        size_t n = velta_program_output_info(p, i).nbytes;
        if (n > SIZE_MAX - total) goto done;
        total += n;
    }
    out = malloc(total ? total : 1);
    if (!out) goto done;
    size_t pos = 0;
    for (size_t i = 0; i < no; i++) {
        outputs[i] = out + pos;
        pos += velta_program_output_info(p, i).nbytes;
    }
    ctx = velta_ctx_create(p, opts, err, sizeof err);
    if (!ctx) goto done;
    // Start with zero int32 inputs (safe for embeddings with small vocabularies).
    // If a KV-cache update rejects duplicate zero indices, promote only the int32
    // inputs whose consecutive 0..n-1 indices advance past that step.
    if (velta_run(ctx, inputs, outputs, err, sizeof err)) {
        if (strstr(err, "duplicate update indices")) {
            for (size_t i = 0; i < ni; i++) {
                velta_tensor_info t = velta_program_input_info(p, i);
                if (t.dtype != VELTA_DTYPE_I32 || t.nbytes <= sizeof(int32_t)) continue;
                char prev[sizeof err];
                memcpy(prev, err, sizeof err);
                int32_t *buf = (int32_t *)inputs[i];
                size_t count = t.nbytes / sizeof(int32_t);
                for (size_t j = 0; j < count; j++)
                    buf[j] = (int32_t)(j <= INT32_MAX ? j : INT32_MAX);
                if (!velta_run(ctx, inputs, outputs, err, sizeof err)) break;
                if (!strstr(err, "duplicate update indices") || !strcmp(err, prev)) {
                    memset(buf, 0, t.nbytes);
                    memcpy(err, prev, sizeof err);
                }
            }
            if (velta_run(ctx, inputs, outputs, err, sizeof err)) goto done;
        } else {
            goto done;
        }
    }
    for (int i = 1; i < warmup; i++)
        if (velta_run(ctx, inputs, outputs, err, sizeof err)) goto done;
    for (int i = 0; i < samples; i++) {
        double start = now_ms();
        if (velta_run(ctx, inputs, outputs, err, sizeof err)) goto done;
        times[i] = now_ms() - start;
    }
    qsort(times, samples, sizeof(double), compare);
    const char *devices[] = {"cpu", "cuda", "metal"};
    printf("device %s | mode %s | threads %d\n", devices[opts->device],
           opts->mode == VELTA_MODE_FAST ? "fast" : "exact",
           opts->device == VELTA_DEVICE_CPU ? (opts->threads ? opts->threads : 1) : 0);
    printf("samples %d | warmup %d\n", samples, warmup);
    printf("cold-load ms %.6f\nmedian ms %.6f\np95 ms %.6f\np99 ms %.6f\n", cold,
           percentile(times, samples, .5), percentile(times, samples, .95),
           percentile(times, samples, .99));
    double rss = peak_mib();
    if (rss >= 0)
        printf("peak RSS MiB %.2f\n", rss);
    else
        puts("peak RSS MiB unavailable");
    print_digest("output ", out, total);
    status = 0;
done:
    if (status) fprintf(stderr, "%s\n", err);
    velta_ctx_free(ctx);
    if (inputs)
        for (size_t i = 0; i < ni; i++) free((void *)inputs[i]);
    free(out);
    free(inputs);
    free(outputs);
    free(times);
    return status;
}

// Read a raw tensor file holding exactly n bytes.
static int read_exact(const char *path, void *data, size_t n, char *err, size_t cap) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        snprintf(err, cap, "Cannot open %s", path);
        return 1;
    }
    size_t got = fread(data, 1, n, f);
    int extra = fgetc(f), bad = ferror(f);
    fclose(f);
    if (bad || got != n || extra != EOF) {
        snprintf(err, cap, "Expected %s to hold exactly %zu bytes", path, n);
        return 1;
    }
    return 0;
}

static int exists_error(const char *path, char *err, size_t cap) {
    snprintf(err, cap, "Output %s exists; pass --overwrite to replace it", path);
    return 1;
}

#if defined(_WIN32)
static int write_all(const char *path, const void *data, size_t n, int overwrite, char *err,
                     size_t cap) {
    FILE *f = fopen(path, overwrite ? "wb" : "wbx");
    if (!f && !overwrite && errno == EEXIST) return exists_error(path, err, cap);
    int bad = !f || fwrite(data, 1, n, f) != n;
    if (f && fclose(f)) bad = 1;
    if (bad) snprintf(err, cap, "Cannot write %s", path);
    return bad;
}
#else
static int write_fd(int fd, const void *data, size_t n) {
    const uint8_t *p = data;
    while (n) {
        ssize_t got = write(fd, p, n);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return 1;
        p += got;
        n -= (size_t)got;
    }
    return 0;
}

// Publish a complete file: write a temporary file beside the target, then link it
// in (fails if the target exists) or, with overwrite, rename it over the target so
// a reader mapping the old file never sees it truncated. Other targets such as
// /dev/null are written in place with overwrite.
static int write_all(const char *path, const void *data, size_t n, int overwrite, char *err,
                     size_t cap) {
    static unsigned counter;
    struct stat st;
    int existed = stat(path, &st) == 0;
    if (existed) {
        if (!overwrite) return exists_error(path, err, cap);
        if (!S_ISREG(st.st_mode)) {
            int fd = open(path, O_WRONLY | O_TRUNC);
            int bad = fd < 0 || write_fd(fd, data, n);
            if (fd >= 0 && close(fd)) bad = 1;
            if (bad) snprintf(err, cap, "Cannot write %s", path);
            return bad;
        }
    }
    size_t len = strlen(path) + 64;
    char *tmp = malloc(len);
    if (!tmp) {
        snprintf(err, cap, "Out of memory");
        return 1;
    }
    int fd = -1;
    mode_t create_mode = existed ? 0600 : 0666;
    for (int tries = 0; fd < 0 && tries < 100; tries++) {
        snprintf(tmp, len, "%s.%ld.%u.tmp", path, (long)getpid(), counter++);
        fd = open(tmp, O_WRONLY | O_CREAT | O_EXCL, create_mode);
        if (fd < 0 && errno != EEXIST) break;
    }
    int bad = fd < 0 || (existed && fchmod(fd, st.st_mode & 0777) != 0) || write_fd(fd, data, n);
    if (fd >= 0 && close(fd)) bad = 1;
    if (!bad) {
        if (overwrite) {
            bad = rename(tmp, path) != 0;
        } else if (link(tmp, path) != 0) {
            if (errno == EEXIST) {
                unlink(tmp);
                free(tmp);
                return exists_error(path, err, cap);
            }
            if (errno == EPERM || errno == EOPNOTSUPP || errno == ENOSYS || errno == EMLINK) {
                // Filesystems without hard links: exclusive create, cleaning up on failure.
                int out = open(path, O_WRONLY | O_CREAT | O_EXCL, 0666);
                if (out < 0 && errno == EEXIST) {
                    unlink(tmp);
                    free(tmp);
                    return exists_error(path, err, cap);
                }
                bad = out < 0 || write_fd(out, data, n);
                if (out >= 0 && close(out)) bad = 1;
                if (bad && out >= 0) unlink(path);
            } else {
                bad = 1;
            }
        }
    }
    if (fd >= 0) unlink(tmp); // after rename this is a harmless ENOENT
    free(tmp);
    if (bad) snprintf(err, cap, "Cannot write %s", path);
    return bad;
}
#endif

static int run(velta_program *p, const velta_ctx_options *opts, char **in, size_t ni,
               char **out, size_t no, int overwrite) {
    char err[512] = "Out of memory";
    int status = 1;
    velta_ctx *ctx = NULL;
    size_t want_i = velta_program_num_inputs(p), want_o = velta_program_num_outputs(p);
    const void **xs = calloc(ni ? ni : 1, sizeof(void *));
    void **ys = calloc(no ? no : 1, sizeof(void *));
    if (!xs || !ys) goto done;
    if (ni != want_i || no != want_o) {
        snprintf(err, sizeof err, "Expected %zu inputs and %zu outputs, got %zu and %zu", want_i,
                 want_o, ni, no);
        goto done;
    }
    // Refuse to clobber before doing any work. Publishing checks again atomically.
    for (size_t i = 0; i < no && !overwrite; i++) {
#if defined(_WIN32)
        FILE *f = fopen(out[i], "rb");
        if (f) {
            fclose(f);
            exists_error(out[i], err, sizeof err);
            goto done;
        }
#else
        struct stat st;
        if (lstat(out[i], &st) == 0) {
            exists_error(out[i], err, sizeof err);
            goto done;
        }
#endif
    }
    for (size_t i = 0; i < ni; i++) {
        size_t n = velta_program_input_info(p, i).nbytes;
        void *x = malloc(n ? n : 1);
        xs[i] = x;
        if (!x || read_exact(in[i], x, n, err, sizeof err)) goto done;
    }
    for (size_t i = 0; i < no; i++) {
        size_t n = velta_program_output_info(p, i).nbytes;
        if (!(ys[i] = malloc(n ? n : 1))) goto done;
    }
    ctx = velta_ctx_create(p, opts, err, sizeof err);
    double start = now_ms();
    if (!ctx || velta_run(ctx, xs, ys, err, sizeof err)) goto done;
    printf("run ms %.6f\n", now_ms() - start);
    for (size_t i = 0; i < no; i++) {
        size_t n = velta_program_output_info(p, i).nbytes;
        if (write_all(out[i], ys[i], n, overwrite, err, sizeof err)) goto done;
        char label[32];
        snprintf(label, sizeof label, "output %zu ", i);
        print_digest(label, ys[i], n);
    }
    status = 0;
done:
    if (status) fprintf(stderr, "%s\n", err);
    velta_ctx_free(ctx);
    for (size_t i = 0; xs && i < ni; i++) free((void *)xs[i]);
    for (size_t i = 0; ys && i < no; i++) free(ys[i]);
    free(xs);
    free(ys);
    return status;
}

static void info(const velta_program *p) {
    const char *names[] = {"float32", "bf16-int8", "bf16-int4"};
    int arith = velta_program_arithmetic(p);
    printf("arithmetic %s\n", arith >= 0 && arith < 3 ? names[arith] : "unknown");
    for (size_t i = 0; i < velta_program_num_inputs(p); i++)
        describe("input", i, velta_program_input_info(p, i), velta_program_input_name(p, i));
    for (size_t i = 0; i < velta_program_num_outputs(p); i++)
        describe("output", i, velta_program_output_info(p, i), velta_program_output_name(p, i));
    printf("steps %zu\nparameter bytes %zu\narena bytes %zu\n", velta_program_num_steps(p),
           velta_program_parameter_bytes(p), velta_program_arena_bytes(p));
    print_metadata(p);
}

static int parse_count(const char *arg, int min, int *value) {
    char *end;
    errno = 0;
    long n = strtol(arg, &end, 10);
    if (!*arg || *end || errno || n < min || n > INT_MAX) return 1;
    *value = (int)n;
    return 0;
}

int main(int argc, char **argv) {
    // Help and version win anywhere, so `velta-run run --help` never opens "--help".
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) {
            fputs(USAGE, stdout);
            return 0;
        }
        if (!strcmp(argv[i], "--version")) {
            printf("velta-run %s (libvelta %s, format v%u)\n", VELTA_VERSION, velta_version(),
                   (unsigned)velta_format_version());
            return 0;
        }
    }
    int samples = 30, warmup = 3, overwrite = 0;
    velta_ctx_options opts = velta_ctx_options_default();
    if (argc < 3) goto usage;
    const char *command = argv[1];
    int is_run = !strcmp(command, "run"), is_bench = !strcmp(command, "bench");
    if (!is_run && !is_bench && (strcmp(command, "info") || argc != 3)) goto usage;
    // Positional inputs and -o outputs for run. Each list has fewer than argc entries.
    char **in = calloc(argc, sizeof(char *)), **out = calloc(argc, sizeof(char *));
    size_t ni = 0, no = 0;
    if (!in || !out) {
        fputs("Out of memory\n", stderr);
        free(in);
        free(out);
        return 1;
    }
    for (int i = 3; i < argc; i++) {
        const char *flag = argv[i];
        if (flag[0] != '-' && is_run) {
            in[ni++] = argv[i];
            continue;
        }
        if (!strcmp(flag, "--overwrite") && is_run) {
            overwrite = 1;
            continue;
        }
        if (++i == argc) goto bad;
        const char *arg = argv[i];
        if (!strcmp(flag, "-o") && is_run) {
            if (arg[0] == '-' && arg[1] != '\0') goto bad;
            out[no++] = argv[i];
        } else if (!strcmp(flag, "--device")) {
            if (!strcmp(arg, "cpu"))
                opts.device = VELTA_DEVICE_CPU;
            else if (!strcmp(arg, "cuda"))
                opts.device = VELTA_DEVICE_CUDA;
            else if (!strcmp(arg, "metal"))
                opts.device = VELTA_DEVICE_METAL;
            else
                goto bad;
        } else if (!strcmp(flag, "--mode")) {
            if (!strcmp(arg, "exact"))
                opts.mode = VELTA_MODE_EXACT;
            else if (!strcmp(arg, "fast"))
                opts.mode = VELTA_MODE_FAST;
            else
                goto bad;
        } else if (!strcmp(flag, "--threads")) {
            if (parse_count(arg, 1, &opts.threads)) goto bad;
        } else if (!strcmp(flag, "--samples") && is_bench) {
            if (parse_count(arg, 1, &samples)) goto bad;
        } else if (!strcmp(flag, "--warmup") && is_bench) {
            if (parse_count(arg, 0, &warmup)) goto bad;
        } else {
            goto bad;
        }
    }
    if (is_run && !no) goto bad;
    char err[256];
    double start = now_ms();
    velta_program *p = velta_load_file(argv[2], err, sizeof err);
    int status = 1;
    if (!p) {
        fprintf(stderr, "%s\n", err);
    } else if (is_run) {
        printf("load ms %.6f\n", now_ms() - start);
        status = run(p, &opts, in, ni, out, no, overwrite);
    } else if (is_bench) {
        status = bench(p, &opts, samples, warmup, now_ms() - start);
    } else {
        info(p);
        status = 0;
    }
    velta_free(p);
    free(in);
    free(out);
    return status;
bad:
    free(in);
    free(out);
usage:
    fputs(USAGE, stderr);
    return 2;
}
