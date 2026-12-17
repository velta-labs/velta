#include "internal.h"
#include "sha256.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char err[128];
static _Alignas(64) uint8_t data[2048];

// Write header, parameters and digest to data. Returns the size.
static size_t pack(const char *json, const void *params, size_t bytes) {
    uint64_t len = strlen(json);
    size_t n = (24 + len + 63) & ~(size_t)63;
    assert(n + 32 + bytes <= sizeof data);
    memset(data, 0, n);
    memcpy(data, "\x89VELTA\r\n\1", 9);
    for (int i = 0; i < 8; i++) data[16 + i] = (uint8_t)(len >> (8 * i));
    memcpy(data + 24, json, len);
    if (bytes) memcpy(data + n, params, bytes);
    n += bytes;
    velta_sha256(data, n, data + n);
    return n + 32;
}

static velta_program *load(const char *json) {
    return velta_load(data, pack(json, NULL, 0), err, sizeof err);
}

static bool inside(const void *p, const void *base, size_t n) {
    const uint8_t *x = p, *start = base;
    return x >= start && x < start + n;
}

static velta_ctx *cpu(const velta_program *p, int threads, velta_mode mode) {
    velta_ctx_options opts = velta_ctx_options_default();
    opts.threads = threads;
    opts.mode = mode;
    return velta_ctx_create(p, &opts, err, sizeof err);
}

static void run(velta_program *p, int threads, velta_mode mode, const float *x, float *y) {
    velta_ctx *ctx = cpu(p, threads, mode);
    const void *inputs[] = {x};
    void *outputs[] = {y};
    assert(ctx && !velta_run(ctx, inputs, outputs, err, sizeof err));
    velta_ctx_free(ctx);
}

// A dot product with int8 weights, a float32 scale and bias, then ReLU.
#define F4(shape)                                                                                  \
    "{\"arithmetic\":\"float32\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":" shape                   \
    "}],\"outputs\":[{\"value\":1}],"
#define SIMPLE(step) "\"tensors\":[],\"steps\":[{" step "}]}"
#define WEIGHT(shape, bytes)                                                                       \
    "\"tensors\":[{\"dtype\":\"f4\",\"shape\":" shape ",\"offset\":0,\"nbytes\":" bytes "}],"
static const char *dot =
    "{\"arithmetic\":\"bf16-int8\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":[1,3]}],"
    "\"outputs\":[{\"value\":2}],\"tensors\":[{\"dtype\":\"q8\",\"shape\":[1,3],\"offset\":0,"
    "\"nbytes\":3,\"scale_offset\":64,\"scale_nbytes\":4},"
    "{\"dtype\":\"f4\",\"shape\":[1],\"offset\":128,\"nbytes\":4}],"
    "\"steps\":[{\"op\":\"linear\",\"in\":[0],\"weight\":0,\"bias\":1},{\"op\":\"relu\",\"in\":[1]}"
    "]}";
static const uint8_t dot_params[132] = {4, 0xfe, 1, [66] = 0x80, 0x3e, [131] = 0x3f};

static void views(void) {
    const float x[] = {1, 1, 1}, wide[] = {1, 10};
    float y[2];
    size_t n = pack(dot, dot_params, sizeof dot_params);
    // Contexts for each mode and thread count share one program over the buffer.
    velta_program *p = velta_load_view(data, n, err, sizeof err);
    assert(p && !p->owned && !p->payload && inside(p->steps[0].weight.data, data, n));
    assert(inside(p->steps[0].weight.scale, data, n) && inside(p->steps[0].bias.data, data, n));
    velta_ctx *a = cpu(p, 1, VELTA_MODE_EXACT);
    velta_ctx *b = cpu(p, 4, VELTA_MODE_FAST);
    const void *inputs[] = {x};
    void *outputs[] = {y};
    assert(a && b && !velta_run(b, inputs, outputs, err, sizeof err) && y[0] == 1.25f);
    y[0] = 0;
    assert(!velta_run(a, inputs, outputs, err, sizeof err) && y[0] == 1.25f);
    velta_ctx_free(a);
    velta_ctx_free(b);
    velta_free(p);

    // An unaligned buffer copies only multi-byte parameters; 1-byte codes stay in place.
    static uint8_t shifted[sizeof data + 1];
    memcpy(shifted + 1, data, n);
    p = velta_load_view(shifted + 1, n, err, sizeof err);
    assert(p && p->owned && inside(p->steps[0].weight.data, shifted, n + 1));
    assert(!inside(p->steps[0].weight.scale, shifted, n + 1) &&
           !inside(p->steps[0].bias.data, shifted, n + 1));
    run(p, 2, VELTA_MODE_EXACT, x, y);
    assert(y[0] == 1.25f);
    velta_free(p);

    // Padding, checksum and truncation are checked like velta_load.
    data[n - 32 - 9] = 1;
    assert(!velta_load_view(data, n, err, sizeof err) && strstr(err, "checksum"));
    velta_sha256(data, n - 32, data + n - 32);
    assert(!velta_load_view(data, n, err, sizeof err));
    assert(!strcmp(err, "tensor 1: invalid offset, length or padding"));
    assert(!velta_load_view(data, n - 1, err, sizeof err) && strstr(err, "checksum"));

    // Float32 matrices stay in the original buffer in logical row order.
    const float matrix[] = {1, 2, 3, 4};
    n = pack(F4("[1,2]")
                 WEIGHT("[2,2]", "16") "\"steps\":[{\"op\":\"linear\",\"in\":[0],\"weight\":0}]}",
             matrix, sizeof matrix);
    p = velta_load_view(data, n, err, sizeof err);
    assert(p && !p->owned && !p->payload &&
           p->steps[0].weight.data == data + n - 32 - sizeof matrix);
    run(p, 1, VELTA_MODE_EXACT, wide, y);
    assert(y[0] == 21 && y[1] == 43);
    velta_free(p);
}

static void q4(void) {
    const char *json =
        "{\"arithmetic\":\"bf16-int4\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":[1,65]}],"
        "\"outputs\":[{\"value\":1}],\"tensors\":[{\"dtype\":\"q4s64\",\"shape\":[1,65],"
        "\"offset\":0,\"nbytes\":33,\"scale_offset\":64,\"scale_nbytes\":4}],"
        "\"steps\":[{\"op\":\"linear\",\"in\":[0],\"weight\":0}]}";
    uint8_t params[68] = {0x78, [32] = 0xf, [64] = 0x80, 0x3f, 0, 0x40};
    size_t n = pack(json, params, sizeof params);
    velta_program *p = velta_load_view(data, n, err, sizeof err);
    assert(p && !p->owned && !p->payload && p->parameters == 37);
    assert(p->arithmetic == VELTA_ARITH_BF16_INT4 && p->steps[0].weight.type == Q4);
    assert(p->steps[0].weight.data == data + n - 100);
    assert((const uint8_t *)p->steps[0].weight.q4_scale == data + n - 36);
    float x[65] = {1, 2, [64] = 4}, y;
    run(p, 1, VELTA_MODE_EXACT, x, &y);
    assert(y == -2);
    run(p, 1, VELTA_MODE_FAST, x, &y);
    assert(y == -2);
    velta_free(p);
    params[32] = 0x10;
    assert(!velta_load(data, pack(json, params, sizeof params), err, sizeof err));
    params[32] = 0;
    params[65] = 0x7f;
    assert(!velta_load(data, pack(json, params, sizeof params), err, sizeof err));
}

// This reduction exceeds the optimized CPU kernels' stack buffers.
static void warm_runs(void) {
    velta_program *p = load(F4("[1,8,64,128]") SIMPLE("\"op\":\"global_avg\",\"in\":[0]"));
    assert(p);
    static float x[8 * 64 * 128];
    float y[8];
    const void *inputs[] = {x};
    void *outputs[] = {y};
    for (int mode = VELTA_MODE_EXACT; mode <= VELTA_MODE_FAST; mode++) {
        velta_ctx *ctx = cpu(p, 2, mode);
        assert(ctx);
        for (int i = 0; i < 3; i++) {
            x[0] = 8192.0f * i;
            assert(!velta_run(ctx, inputs, outputs, err, sizeof err));
            assert(y[0] == i && y[7] == 0);
        }
        velta_ctx_free(ctx);
    }
    velta_free(p);
}

static void files(void) {
    const char *path = "smoke.velta";
    const float x[] = {1, 1, 1};
    float y[1];
    size_t n = pack(dot, dot_params, sizeof dot_params);
    FILE *f = fopen(path, "wb");
    assert(f && fwrite(data, 1, n, f) == n && !fclose(f));
    velta_program *p = velta_load_file(path, err, sizeof err);
    assert(p && !p->payload && !p->owned);
    run(p, 1, VELTA_MODE_EXACT, x, y);
    assert(y[0] == 1.25f);
    velta_free(p);
    for (size_t size = n - 1;; size = 0) {
        f = fopen(path, "wb");
        assert(f && fwrite(data, 1, size, f) == size && !fclose(f));
        assert(!velta_load_file(path, err, sizeof err));
        if (!size) break;
        assert(strstr(err, "checksum"));
    }
    assert(strstr(err, "version 1")); // An empty file is read, not mapped.
    assert(!remove(path) && !velta_load_file(path, err, sizeof err) && strstr(err, "open"));
    assert(!velta_load_file(NULL, err, sizeof err));
}

// The dispatched SHA-256 matches FIPS 180-2 and the portable code at every padding boundary.
static void hashes(void) {
    static const uint8_t abc[32] = {0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea,
                                    0x41, 0x41, 0x40, 0xde, 0x5d, 0xae, 0x22, 0x23,
                                    0xb0, 0x03, 0x61, 0xa3, 0x96, 0x17, 0x7a, 0x9c,
                                    0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00, 0x15, 0xad};
    static const uint8_t two[32] = {0x24, 0x8d, 0x6a, 0x61, 0xd2, 0x06, 0x38, 0xb8,
                                    0xe5, 0xc0, 0x26, 0x93, 0x0c, 0x3e, 0x60, 0x39,
                                    0xa3, 0x3c, 0xe4, 0x59, 0x64, 0xff, 0x21, 0x67,
                                    0xf6, 0xec, 0xed, 0xd4, 0x19, 0xdb, 0x06, 0xc1};
    const char *msg = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
    uint8_t a[32], b[32];
    velta_sha256((const uint8_t *)msg, 3, a);
    assert(!memcmp(a, abc, 32));
    velta_sha256((const uint8_t *)msg, 56, a);
    assert(!memcmp(a, two, 32));
    size_t n = (1 << 20) + 1, sizes[] = {0, 1, 55, 56, 63, 64, 65, 127, 128, 1 << 20};
    uint8_t *buf = malloc(n);
    assert(buf);
    for (size_t i = 0; i < n; i++) buf[i] = (uint8_t)((i * 2654435761u) >> 13);
    for (size_t i = 0; i < sizeof sizes / sizeof *sizes; i++)
        for (size_t shift = 0; shift < 2; shift++) { // Also read from an odd address.
            velta_sha256(buf + shift, sizes[i], a);
            velta_sha256_portable(buf + shift, sizes[i], b);
            assert(!memcmp(a, b, 32));
        }
    free(buf);
}

// The first program loads. Each later variant is rejected by the loader or planner.
static void expect(const char *const *programs, size_t count, const void *params, size_t bytes) {
    for (size_t i = 0; i < count; i++) {
        velta_program *p = velta_load(data, pack(programs[i], params, bytes), err, sizeof err);
        if (!p == !i) fprintf(stderr, "unexpected result: %s\n", programs[i]);
        assert(!p == !!i && (p || !strncmp(err, "step ", 5)));
        velta_free(p);
    }
}
#define EXPECT(params, bytes, ...)                                                                 \
    do {                                                                                           \
        const char *const list[] = {__VA_ARGS__};                                                  \
        expect(list, sizeof list / sizeof *list, params, bytes);                                   \
    } while (0)
#define CONV(weight, bytes, groups)                                                                \
    WEIGHT(weight, bytes)                                                                          \
    "\"steps\":[{\"op\":\"conv2d\",\"in\":[0],\"weight\":0,\"stride\":[1,1],\"groups\":" groups    \
    "}]}"
#define POOL(kernel, padding)                                                                      \
    SIMPLE("\"op\":\"max_pool2d\",\"in\":[0],\"kernel\":" kernel                                   \
           ",\"stride\":[1,1],\"padding\":" padding)
#define UPDATE_JSON(length, axis)                                                                  \
    "{\"arithmetic\":\"bf16-int8\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":[1,2]},"                \
    "{\"dtype\":\"i4\",\"shape\":[" length                                                         \
    "]}],\"outputs\":[{\"value\":2}]," SIMPLE("\"op\":\"update\",\"in\":[0,1,0],\"axis\":" axis)
#define ATTEND(mask, options)                                                                      \
    "{\"arithmetic\":\"float32\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":[1,1,2,4]},"              \
    "{\"dtype\":\"b1\",\"shape\":" mask                                                            \
    "}],\"outputs\":[{\"value\":2}]," SIMPLE("\"op\":\"attention\",\"in\":[0,0,0,1]" options)

static const float two[] = {0.5f, -2.0f}, six[] = {1, 2, 3, 4, 5, 6};

static void annotations(void) {
    const char *json =
        "{\"meta\": { \"note\": \"a\\/b\", \"test\":1.00E+1 },\n"
        "\"inputs\":[{\"name\":\"\\u03bb\\ud83d\\ude80\",\"dtype\":\"f4\",\"shape\":[1,2]}],"
        "\"outputs\":[{\"name\":\"\\\"\\\\\\b\\f\\n\\r\\t\",\"value\":0},{\"value\":0}],"
        "\"arithmetic\":\"float32\",\"tensors\":[],\"steps\":[]}";
    velta_program *p = load(json);
    memset(data, 0, sizeof data);
    assert(p && !strcmp(velta_program_input_name(p, 0), "λ🚀"));
    assert(!strcmp(velta_program_output_name(p, 0), "\"\\\b\f\n\r\t"));
    assert(!velta_program_output_name(p, 1) && !velta_program_output_name(p, 2));
    assert(!velta_program_input_name(p, 1));
    assert(!strcmp(velta_program_metadata_json(p), "{ \"note\": \"a\\/b\", \"test\":1.00E+1 }"));
    velta_free(p);
}

static void rejections(void) {
    char deep[1025];
    memset(deep, '[', 512);
    memset(deep + 512, ']', 512);
    deep[1024] = 0;
    assert(!load(deep) && !strcmp(err, "Invalid header JSON"));
    EXPECT(NULL, 0, F4("[1,1,4,4]") POOL("[2,2]", "[1,0,1,0]"),
           F4("[1,1,4,4]") POOL("[2,2]", "[2,0,0,0]"), F4("[1,1,4,4]") POOL("[3,3]", "[0,0,0,2]"));
    EXPECT(two, sizeof two, F4("[1,2,2,2]") CONV("[2,1,1,1]", "8", "2"),
           F4("[1,3,2,2]") CONV("[2,1,1,1]", "8", "2"),
           F4("[1,2,2,2]") CONV("[2,1,1,1]", "8", "4"));
    EXPECT(six, sizeof six, F4("[1,2,2,2]") CONV("[6,1,1,1]", "24", "2"),
           F4("[1,4,2,2]") CONV("[3,2,1,1]", "24", "2"));
#define TIED(dtype)                                                                                \
    "{\"arithmetic\":\"float32\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":[1,3]}],"                 \
    "\"outputs\":[{\"value\":2},{\"value\":3}],\"tensors\":[{\"dtype\":\"" dtype                   \
    "\",\"shape\":[3],\"offset\":0,\"nbytes\":12},"                                                \
    "{\"dtype\":\"f4\",\"shape\":[3,3],\"offset\":64,\"nbytes\":36}],\"steps\":[{\"op\":"          \
    "\"param\",\"tensor\":0,\"in\":[]},"                                                           \
    "{\"op\":\"le\",\"in\":[1,1]},{\"op\":\"linear\",\"in\":[0],\"weight\":1,\"bias\":0}]}"
    static const float tied[25] = {1, 2, 3};
    EXPECT(tied, sizeof tied, TIED("f4"), TIED("i4"));
#define PERM(axes) F4("[1,2,3]") SIMPLE("\"op\":\"permute\",\"in\":[0],\"axes\":" axes)
    EXPECT(NULL, 0, PERM("[0,2,1]"), PERM("[1,0,2]"), PERM("[0,1,1]"), PERM("[0,1,3]"));
#define SLICE_JSON(args) F4("[1,2,3]") SIMPLE("\"op\":\"slice\",\"in\":[0],\"axis\":" args)
    EXPECT(NULL, 0, SLICE_JSON("1,\"index\":0"), SLICE_JSON("0,\"index\":0"),
           SLICE_JSON("0,\"start\":0,\"stop\":1"),
           SLICE_JSON("1,\"index\":0,\"start\":null,\"stop\":1"));
#define JOIN(axis) F4("[1,1,3]") SIMPLE("\"op\":\"concat\",\"in\":[0,0],\"axis\":" axis)
    EXPECT(NULL, 0, JOIN("2"), JOIN("0"));
    EXPECT(NULL, 0, UPDATE_JSON("2", "1"), UPDATE_JSON("1", "0"));
#define RESHAPE_JSON(shape, dims) F4(shape) SIMPLE("\"op\":\"reshape\",\"in\":[0],\"shape\":" dims)
    EXPECT(NULL, 0, RESHAPE_JSON("[1,0,2]", "[1,-1]"), RESHAPE_JSON("[1,0,2]", "[1,0,-1]"),
           RESHAPE_JSON("[1,2]", "[-1,-1]"));
    EXPECT(NULL, 0, ATTEND("[1,1,2,2]", ""), ATTEND("[1,1,2,3]", ""), ATTEND("[1,2,2,2]", ""),
           ATTEND("[1,1,2,2]", ",\"causal\":true"),
           ATTEND("[1,1,2,2]", ",\"scale_bits\":2143289344"));
    EXPECT(NULL, 0, ATTEND("[1,2]", ""), ATTEND("[3,2]", ""));
}

// Deterministic xorshift64* so every run mutates the same bytes.
static uint64_t seed = 0x9e3779b97f4a7c15u;
static size_t pick(size_t n) {
    seed ^= seed >> 12;
    seed ^= seed << 25;
    seed ^= seed >> 27;
    return n ? (size_t)((seed * 0x2545f4914f6cdd1du) >> 32) % n : 0;
}

// Run a mutant that loaded, with zero inputs, in both modes. Skip large shapes.
static bool exercise(const velta_program *p) {
    enum { CAP = 1 << 16, MAX = 8 };
    size_t ni = velta_program_num_inputs(p), no = velta_program_num_outputs(p);
    if (ni > MAX || no > MAX || velta_program_arena_bytes(p) > CAP) return false;
    void *in[MAX] = {0}, *out[MAX] = {0};
    bool ok = true;
    for (size_t i = 0; i < ni + no; i++) {
        velta_tensor_info t =
            i < ni ? velta_program_input_info(p, i) : velta_program_output_info(p, i - ni);
        ok = ok && t.nbytes <= CAP;
        void *buf = ok ? calloc(1, t.nbytes ? t.nbytes : 1) : NULL;
        ok = ok && buf;
        if (i < ni)
            in[i] = buf;
        else
            out[i - ni] = buf;
    }
    for (int mode = VELTA_MODE_EXACT; ok && mode <= VELTA_MODE_FAST; mode++) {
        velta_ctx *ctx = cpu(p, 1, (velta_mode)mode);
        if (ctx) velta_run(ctx, (const void *const *)in, out, err, sizeof err);
        velta_ctx_free(ctx);
    }
    for (size_t i = 0; i < MAX; i++) {
        free(in[i]);
        free(out[i]);
    }
    return ok;
}

// Flip bits, overwrite bytes, edit header digits and truncate valid files, then reseal the
// SHA-256 digest so every mutant reaches the parser and planner.
static void mutations(void) {
    static const uint8_t table[136] = {
        1,    2, 3, 4, 5,    6, [66] = 0x80, 0x3f, 0, 0, 0x80, 0x3f, 0, 0, 0x80, 0x3f, [130] = 0x80,
        0x3f, 0, 0, 0, 0x40,
    };
    const struct {
        const char *json;
        const void *params;
        size_t bytes;
    } seeds[] = {
        {dot, dot_params, sizeof dot_params},
        {F4("[1,2,2,2]") CONV("[6,1,1,1]", "24", "2"), six, sizeof six},
        {F4("[1,1,4,4]") POOL("[2,2]", "[1,0,1,0]"), NULL, 0},
        {ATTEND("[1,2]", ",\"scale_bits\":1056964608"), NULL, 0},
        {UPDATE_JSON("2", "1"), NULL, 0},
        {"{\"arithmetic\":\"float32\",\"inputs\":[{\"dtype\":\"f4\",\"shape\":[1,2,3]}],"
         "\"outputs\":[{\"value\":3},{\"value\":4}],\"steps\":[{\"op\":\"permute\",\"axes\":[0,2,1]"
         ",\"in\":[0]},"
         "{\"op\":\"reshape\",\"shape\":[1,-1],\"in\":[1]},{\"op\":\"slice\",\"axis\":1,\"start\":"
         "0,\"stop\":2,\"in\":[2]},"
         "{\"op\":\"concat\",\"axis\":1,\"in\":[3,3]}],\"tensors\":[]}",
         NULL, 0},
        {"{\"arithmetic\":\"bf16-int8\",\"inputs\":[{\"dtype\":\"i4\",\"shape\":[1]}],"
         "\"outputs\":[{\"value\":2},{\"value\":3}],\"steps\":[{\"op\":\"param\",\"tensor\":0,"
         "\"in\":[]},"
         "{\"op\":\"gather\",\"in\":[1,0]},{\"op\":\"layernorm\",\"eps_bits\":925353388,\"weight\":"
         "1,\"in\":[2]}],"
         "\"tensors\":[{\"dtype\":\"q8\",\"shape\":[3,2],\"offset\":0,\"nbytes\":6,\"scale_"
         "offset\":64,\"scale_nbytes\":12},"
         "{\"dtype\":\"f4\",\"shape\":[2],\"offset\":128,\"nbytes\":8}]}",
         table, sizeof table},
    };
    static const char tokens[] = "[]{}\",:-.0123456789eEtfn \n";
    static _Alignas(16) uint8_t buf[sizeof data];
    enum { SEEDS = sizeof seeds / sizeof *seeds, COUNT = 1200 };
    size_t loaded = 0, ran = 0;
    for (size_t k = 0; k < COUNT; k++) {
        size_t s = k % SEEDS, n = pack(seeds[s].json, seeds[s].params, seeds[s].bytes) - 32;
        if (k < SEEDS) { // Each seed is a valid program.
            velta_program *p = velta_load(data, n + 32, err, sizeof err);
            assert(p && exercise(p));
            velta_free(p);
        }
        memcpy(buf, data, n);
        size_t header = 24 + strlen(seeds[s].json);
        for (size_t edits = 1 + pick(3); edits--;) {
            size_t i = pick(n), at = 24 + pick(header - 24);
            switch (pick(6)) {
            case 0:
                buf[i] ^= (uint8_t)(1u << pick(8));
                break;
            case 1:
                buf[i] = (uint8_t)pick(256);
                break;
            case 2:
                buf[at] = (uint8_t)tokens[pick(sizeof tokens - 1)];
                break;
            case 3: // Change one header digit, keeping the header length.
                for (size_t j = 0; j < header - 24; j++, at = at + 1 < header ? at + 1 : 24)
                    if (buf[at] >= '0' && buf[at] <= '9') {
                        buf[at] = (uint8_t)('0' + pick(10));
                        break;
                    }
                break;
            case 4: { // Swap two header bytes.
                size_t b = 24 + pick(header - 24);
                uint8_t t = buf[at];
                buf[at] = buf[b];
                buf[b] = t;
                break;
            }
            default:
                n = pick(n + 1);
                break; // Truncate, possibly into the header.
            }
            if (n <= header) break;
        }
        velta_sha256(buf, n, buf + n);
        for (int view = 0; view < 2; view++) {
            velta_program *p = (view ? velta_load_view : velta_load)(buf, n + 32, err, sizeof err);
            if (!p) continue;
            loaded++;
            ran += exercise(p);
            velta_free(p);
        }
    }
    printf("mutations: %d files, %zu loads accepted, %zu run\n", COUNT, loaded, ran);
    assert(loaded && ran);
}

static void check_options(const velta_program *p) {
    velta_ctx_options opts = velta_ctx_options_default();
    assert(opts.struct_size == sizeof opts && opts.threads == 1 &&
           opts.mode == VELTA_MODE_EXACT && opts.device == VELTA_DEVICE_CPU);
    for (int i = 0; i < 4; i++) {
        velta_ctx_options bad = opts;
        if (i == 0) bad.struct_size--;
        if (i == 1) bad.threads = -1;
        if (i == 2) bad.mode = 99;
        if (i == 3) bad.device = 99;
        assert(!velta_ctx_create(p, &bad, err, sizeof err));
        assert(!strcmp(err, "Invalid execution options"));
    }
    opts.threads = 0;
    velta_ctx *ctx = velta_ctx_create(p, &opts, err, sizeof err);
    assert(ctx);
    velta_ctx_free(ctx);
#ifdef __linux__
    opts.device = VELTA_DEVICE_METAL;
    assert(!velta_ctx_create(p, &opts, err, sizeof err));
    assert(strstr(err, "libvelta_metal.dylib"));
#endif
}

int main(void) {
    assert(!strcmp(velta_version(), "0.1.0") && velta_format_version() == 1);
    assert(velta_bf16_lut_by_name("relu") == velta_bf16_lut(RELU));
    assert(velta_bf16_lut_by_name("exp") == velta_bf16_lut(ATTENTION));
    assert(!velta_bf16_lut_by_name("attention") && !velta_bf16_lut_by_name(NULL));
    velta_free(NULL);
    velta_ctx_free(NULL);
    assert(!velta_load(NULL, 0, NULL, 0));
    assert(!velta_load_view(NULL, 0, NULL, 0));
    size_t size = pack(dot, dot_params, sizeof dot_params);
    data[size - 1] ^= 1;
    assert(!velta_load(data, size, err, sizeof err) && strstr(err, "checksum"));
    assert(!load("[]") && !strcmp(err, "Invalid header fields"));
    assert(!load(F4("[1,2]") SIMPLE("\"op\":\"relu\",\"in\":[1]")));
    assert(!strcmp(err, "step 0: invalid inputs"));
    assert(!load(F4("[1,2]") SIMPLE("\"op\":\"linear\",\"weight\":0,\"in\":[0]")));
    assert(!strcmp(err, "step 0 (linear): invalid fields"));
    assert(!load(F4("[1,2]") SIMPLE("\"op\":\"param\",\"tensor\":0,\"in\":[]")));
    assert(!load(F4("[1,9223372036854775807]") SIMPLE("\"op\":\"relu\",\"in\":[0]")));
    assert(!load(F4("[1,2]") SIMPLE("\"op\":\"relu\",\"op\":\"relu\",\"in\":[0]")));
    velta_program *p = load(UPDATE_JSON("2", "1"));
    assert(p && !velta_program_input_name(p, 0) && !velta_program_metadata_json(p));
    assert(p && velta_program_arena_bytes(p) == 12);
    check_options(p);
    velta_ctx *ctx = velta_ctx_create(p, NULL, err, sizeof err);
    assert(ctx);
    float x[] = {1, 2}, y[2];
    int32_t ids[] = {1, 0};
    const void *inputs[] = {x, ids};
    void *outputs[] = {y};
    assert(!velta_run(ctx, inputs, outputs, err, sizeof err));
    assert(x[0] == 1 && x[1] == 2 && y[0] == 2 && y[1] == 1);
    ids[1] = 1;
    assert(velta_run(ctx, inputs, outputs, err, sizeof err) == VELTA_ERR_RUNTIME);
    assert(strstr(err, "duplicate"));
    ids[1] = -1;
    assert(velta_run(ctx, inputs, outputs, err, sizeof err) && strstr(err, "bounds"));
    ids[1] = 0;
    outputs[0] = x;
    assert(velta_run(ctx, inputs, outputs, err, sizeof err) == VELTA_ERR_INVALID_ARG);
    assert(strstr(err, "overlap"));
    velta_ctx_free(ctx);
    velta_free(p);
    annotations();
    views();
    rejections();
    q4();
    files();
    warm_runs();
    hashes();
    mutations();
    puts("PASS native loader, views, files, execution, aliasing, error paths and SHA-256");
}
