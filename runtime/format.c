// Format v1. Each token's next pointer skips its subtree. Strings are decoded
// into a separate buffer so metadata can be copied directly from the file.
#include "internal.h"
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct token {
    char kind;
    const char *text;
    size_t n;
    struct token *next;
    int64_t integer;
} token;

static bool is(const token *x, const char *s) {
    return x && x->kind == '"' && x->n == strlen(s) && !memcmp(x->text, s, x->n);
}

typedef struct {
    const char *s, *end;
    char *decoded;
} parser;

static void space(parser *p) {
    while (p->s < p->end && (*p->s == ' ' || *p->s == '\t' || *p->s == '\r' || *p->s == '\n'))
        p->s++;
}

static bool take(parser *p, char c) {
    if (p->s == p->end || *p->s != c) return false;
    p->s++;
    return true;
}

static bool hex4(parser *p, unsigned *out) {
    unsigned n = 0;
    for (int i = 0; i < 4; i++) {
        if (p->s == p->end) return false;
        char c = *p->s++;
        if (c >= '0' && c <= '9')
            n = n * 16 + c - '0';
        else if (c >= 'a' && c <= 'f')
            n = n * 16 + c - 'a' + 10;
        else if (c >= 'A' && c <= 'F')
            n = n * 16 + c - 'A' + 10;
        else
            return false;
    }
    *out = n;
    return true;
}

static bool string(parser *p, token *t) {
    if (!take(p, '"')) return false;
    t->kind = '"';
    t->text = p->decoded;
    while (p->s < p->end) {
        unsigned c = (unsigned char)*p->s++;
        if (c == '"') {
            t->n = p->decoded - t->text;
            return true;
        }
        if (c < 32) return false;
        if (c == '\\') {
            if (p->s == p->end) return false;
            if (!take(p, 'u')) {
                const char escapes[] = "\"\\/bfnrt";
                const char *q = memchr(escapes, *p->s++, sizeof escapes - 1);
                if (!q) return false;
                c = "\"\\/\b\f\n\r\t"[q - escapes];
            } else {
                if (!hex4(p, &c)) return false;
                if (c >= 0xd800 && c <= 0xdbff) {
                    unsigned low;
                    if (!take(p, '\\') || !take(p, 'u') || !hex4(p, &low) || low < 0xdc00 ||
                        low > 0xdfff)
                        return false;
                    c = 0x10000 + ((c - 0xd800) << 10) + low - 0xdc00;
                }
            }
        } else if (c >= 0x80) {
            // Decode raw UTF-8 as well, rejecting overlong sequences.
            if (c < 0xc2 || c > 0xf4) return false;
            int extra = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
            c &= 0x3f >> extra;
            for (int i = 0; i < extra; i++) {
                if (p->s == p->end || (*p->s & 0xc0) != 0x80) return false;
                c = (c << 6) | (*p->s++ & 63);
            }
            if ((extra == 2 && c < 0x800) || (extra == 3 && c < 0x10000)) return false;
        }
        if ((c >= 0xd800 && c <= 0xdfff) || c > 0x10ffff) return false;
        if (c < 128)
            *p->decoded++ = (char)c;
        else {
            if (c >= 0x10000) *p->decoded++ = (char)(0xf0 | (c >> 18));
            if (c >= 0x800) *p->decoded++ = (char)((c >= 0x10000 ? 0x80 : 0xe0) | ((c >> 12) & 63));
            *p->decoded++ = (char)((c >= 0x800 ? 0x80 : 0xc0) | ((c >> 6) & 63));
            *p->decoded++ = (char)(0x80 | (c & 63));
        }
    }
    return false;
}

static bool digit(parser *p) { return p->s < p->end && *p->s >= '0' && *p->s <= '9'; }

// Decimal fractions, exponents and integers outside int64 are metadata only.
enum { MAX_NUMBER_CHARS = 64 };

static bool number(parser *p, token *t) {
    const char *start = p->s;
    bool negative = take(p, '-');
    if (!digit(p)) return false;
    uint64_t n = 0, limit = (uint64_t)INT64_MAX + negative;
    bool fits = true;
    if (!take(p, '0')) {
        while (digit(p)) {
            unsigned d = *p->s++ - '0';
            if (n > (limit - d) / 10) fits = false;
            n = n * 10 + d;
        }
    }
    t->kind = 'f';
    if (take(p, '.')) {
        if (!digit(p)) return false;
        while (digit(p)) p->s++;
    } else if (p->s == p->end || (*p->s != 'e' && *p->s != 'E')) {
        if ((size_t)(p->s - start) > MAX_NUMBER_CHARS) return false;
        if (!fits) return true;
        if (negative && !n) return false;
        t->kind = 'i';
        t->integer = negative ? -(int64_t)(n - 1) - 1 : (int64_t)n;
        return true;
    }
    if (take(p, 'e') || take(p, 'E')) {
        if (!take(p, '+')) take(p, '-');
        if (!digit(p)) return false;
        while (digit(p)) p->s++;
    }
    size_t len = (size_t)(p->s - start);
    if (len > MAX_NUMBER_CHARS) return false;
    char buf[MAX_NUMBER_CHARS + 1];
    memcpy(buf, start, len);
    buf[len] = 0;
    return isfinite(strtod(buf, NULL));
}

static int cmp_key(const void *a, const void *b) {
    const token *x = *(const token *const *)a, *y = *(const token *const *)b;
    if (x->n != y->n) return x->n < y->n ? -1 : 1;
    return x->n ? memcmp(x->text, y->text, x->n) : 0;
}

static bool unique_keys(const token *obj) {
    if (obj->n <= 16) {
        for (const token *a = obj + 1; a < obj->next; a = a[1].next)
            for (const token *b = a[1].next; b < obj->next; b = b[1].next)
                if (a->n == b->n && !memcmp(a->text, b->text, a->n)) return false;
        return true;
    }
    const token **keys = malloc(obj->n * sizeof *keys);
    if (!keys) return false;
    size_t i = 0;
    for (const token *k = obj + 1; k < obj->next; k = k[1].next) keys[i++] = k;
    qsort(keys, i, sizeof *keys, cmp_key);
    bool ok = true;
    for (size_t j = 1; j < i && ok; j++)
        if (!cmp_key(keys + j - 1, keys + j)) ok = false;
    free(keys);
    return ok;
}

static bool parse(parser *p, token *t, int depth) {
    space(p);
    if (p->s == p->end) return false;
    t->next = t + 1;
    t->kind = *p->s;
    if (t->kind == '[' || t->kind == '{') {
        if (depth >= 16) return false;
        t->text = p->s++;
        char close = t->kind == '[' ? ']' : '}';
        space(p);
        if (!take(p, close)) {
            for (;;) {
                if (close == '}') {
                    token *key = t->next;
                    space(p);
                    if (!string(p, key)) return false;
                    t->next++;
                    space(p);
                    if (!take(p, ':')) return false;
                }
                if (!parse(p, t->next, depth + 1)) return false;
                t->next = t->next->next;
                t->n++;
                space(p);
                if (take(p, close)) break;
                if (!take(p, ',')) return false;
            }
            if (close == '}' && !unique_keys(t)) return false;
        }
        t->integer = p->s - t->text; // raw span, including braces
        return true;
    }
    if (t->kind == '"') return string(p, t);
    if (t->kind == 't' || t->kind == 'f' || t->kind == 'n') {
        const char *word = t->kind == 't' ? "true" : t->kind == 'f' ? "false" : "null";
        while (*word)
            if (!take(p, *word++)) return false;
        t->integer = t->kind == 't';
        if (t->kind != 'n') t->kind = 'b';
        return true;
    }
    return number(p, t);
}

static token *field(token *obj, const char *key) {
    if (obj && obj->kind == '{')
        for (token *k = obj + 1; k < obj->next; k = k[1].next)
            if (is(k, key)) return k + 1;
    return NULL;
}

static bool natural(token *x, size_t *out) {
    if (!x || x->kind != 'i' || x->integer < 0 || (uint64_t)x->integer > PTRDIFF_MAX / 4)
        return false;
    *out = x->integer;
    return true;
}

static bool dims(token *x, size_t *out, size_t n) {
    if (!x || x->kind != '[' || x->n != n) return false;
    for (size_t i = 0; i < n; i++)
        if (!natural(x + 1 + i, out + i)) return false;
    return true;
}

static bool shape(token *x, tensor *t) {
    if (!x || !x->n || x->n > 8) return false;
    t->rank = x->n;
    return dims(x, t->dim, t->rank) && elements(t);
}

typedef struct {
    velta_program *p;
    const uint8_t *src;
    size_t pos, size, n;
    tensor *arrays;
    bool *used;
    bool copy;
    char *err;
    size_t err_cap;
} reader;

// A more general failure in the caller must preserve the original diagnostic.
static bool set_err(reader *r, const char *fmt, ...) {
    if (r->err && r->err_cap) {
        va_list args;
        va_start(args, fmt);
        vsnprintf(r->err, r->err_cap, fmt, args);
        va_end(args);
        r->err_cap = 0;
    }
    return false;
}

static uint8_t *own(velta_program *p, size_t bytes) {
    chunk *c = malloc(sizeof *c + (bytes ? bytes : 1));
    if (!c) return NULL;
    c->next = p->owned;
    p->owned = c;
    return (uint8_t *)c->data;
}

// Every descriptor must name exactly the next aligned blob.
static void *array(reader *r, token *offset, token *length, storage type, size_t n) {
    size_t pos, bytes, w = width(type), pad = -r->pos & 63;
    if (!natural(offset, &pos) || !natural(length, &bytes) || bytes != n * w ||
        pad > r->size - r->pos || pos != r->pos + pad || bytes > r->size - pos)
        return NULL;
    for (size_t i = r->pos; i < pos; i++)
        if (r->src[i]) return NULL;
    const uint8_t *src = r->src + pos;
    const uint16_t one = 1;
    bool reverse = !*(const uint8_t *)&one && w > 1;
    uint8_t *dst = (uint8_t *)src;
    if (r->copy)
        dst = r->p->payload + pos;
    else if (reverse || (uintptr_t)src % w)
        dst = own(r->p, bytes);
    if (!dst) {
        set_err(r, "Cannot allocate tensor data");
        return NULL;
    }
    if (reverse) {
        for (size_t i = 0; i < bytes; i += w)
            for (size_t b = 0; b < w; b++) dst[i + b] = src[i + w - 1 - b];
    } else if (dst != src)
        memcpy(dst, src, bytes);
    r->pos = pos + bytes;
    r->p->parameters += bytes;
    return dst;
}

static bool descriptor(reader *r, token *obj, size_t index) {
    tensor *t = r->arrays + index;
    token *d = field(obj, "dtype");
    if (!shape(field(obj, "shape"), t)) return false;
    if (is(d, "f4"))
        t->type = F32;
    else if (is(d, "u2"))
        t->type = BF16;
    else if (is(d, "i4"))
        t->type = I32;
    else if (is(d, "b1"))
        t->type = BOOL;
    else if (is(d, "q8") && (t->rank == 2 || t->rank == 4))
        t->type = Q8;
    else if (is(d, "q4s64"))
        t->type = Q4;
    else
        return false;
    bool q4 = t->type == Q4, quant = q4 || t->type == Q8;
    if (obj->n != (quant ? 6u : 4u)) return false;
    size_t count = t->count, scales = t->dim[0];
    if (q4 && !q4_sizes(t, &count, &scales)) return false;
    t->data = array(r, field(obj, "offset"), field(obj, "nbytes"), q4 ? Q8 : t->type, count);
    if (!t->data) return set_err(r, "tensor %zu: invalid offset, length or padding", index);
    if (t->type == BOOL)
        for (size_t i = 0; i < count; i++)
            if (((const uint8_t *)t->data)[i] > 1)
                return set_err(r, "tensor %zu: invalid boolean value", index);
    if (!quant) return true;
    void *scale =
        array(r, field(obj, "scale_offset"), field(obj, "scale_nbytes"), q4 ? BF16 : F32, scales);
    if (!scale) return set_err(r, "tensor %zu: invalid offset, length or padding", index);
    if (q4) {
        t->q4_scale = scale;
        size_t k = t->dim[1];
        if (k % 2)
            for (size_t i = 0; i < t->dim[0]; i++)
                if (((const uint8_t *)t->data)[(i + 1) * q4_stride(k) - 1] & 0xf0) return false;
        for (size_t i = 0; i < scales; i++)
            if ((t->q4_scale[i] & 0x7f80) == 0x7f80) return false;
    } else
        t->scale = scale;
    return true;
}

static bool reference(reader *r, token *x, tensor *t) {
    size_t id;
    if (!natural(x, &id) || id >= r->n) return false;
    r->used[id] = true;
    *t = r->arrays[id];
    return true;
}

static bool vector(reader *r, token *x, tensor *t, size_t features) {
    return !x || (reference(r, x, t) && t->type == F32 && t->rank == 1 && t->count == features);
}

static bool bits(token *x, float *out) {
    if (!x || x->kind != 'i' || x->integer < 0 || x->integer > UINT32_MAX) return false;
    uint32_t u = (uint32_t)x->integer;
    memcpy(out, &u, sizeof u);
    return isfinite(*out);
}

static bool reshape(token *x, tensor *out, size_t count) {
    if (!x || x->kind != '[' || !x->n || x->n > 8) return false;
    out->rank = x->n;
    size_t infer = SIZE_MAX;
    for (size_t i = 0; i < x->n; i++) {
        token *d = x + 1 + i;
        if (d->kind == 'i' && d->integer == -1 && infer == SIZE_MAX) {
            infer = i;
            out->dim[i] = 1;
        } else if (!natural(d, &out->dim[i]))
            return false;
    }
    if (!elements(out)) return false;
    if (infer != SIZE_MAX) {
        if (!out->count) return false;
        out->dim[infer] = count / out->count;
    }
    return elements(out) && out->count == count;
}

static size_t bound(int64_t index, int64_t n) {
    if (index < 0) index += n;
    return index < 0 ? 0 : index > n ? n : index;
}

const char *const velta_op_names[OP_COUNT] = {
#define VELTA_OP(name, wire) wire,
#include "ops.def"
#undef VELTA_OP
};

static bool operation_fields(reader *r, token *o, step *s, tensor *y) {
    token *op = field(o, "op");
    s->op = PARAM;
    while (s->op < OP_COUNT && !is(op, velta_op_names[s->op])) s->op++;
    if (s->op == OP_COUNT || s->op == DEPTHWISE) return false;
    const bool bf = r->p->arithmetic != VELTA_ARITH_FLOAT32;
    if (s->op == PARAM) {
        if (o->n != 3 || !reference(r, field(o, "tensor"), y)) return false;
        return y->type == BOOL || y->type == I32 ||
               (bf ? y->type == BF16 || y->type == Q8 : y->type == F32);
    }
    if (!s->n) return false;
    tensor x = r->p->values[s->ids[0]].t;
    token *w = field(o, "weight"), *b = field(o, "bias"), *p = field(o, "padding");
    token *stride = field(o, "stride"), *groups = field(o, "groups");
    switch (s->op) {
    case RESHAPE:
        return o->n == 3 && reshape(field(o, "shape"), y, x.count);
    case PERMUTE:
        return o->n == 3 && dims(field(o, "axes"), s->axes, x.rank);
    case CONCAT:
    case UPDATE:
        return o->n == 3 && natural(field(o, "axis"), &s->axis);
    case SLICE: {
        if (!natural(field(o, "axis"), &s->axis) || !s->axis || s->axis >= x.rank) return false;
        int64_t n = x.dim[s->axis];
        token *idx = field(o, "index"), *lo = field(o, "start"), *hi = field(o, "stop");
        *y = x;
        y->data = NULL;
        if (idx) {
            if (o->n != 4 || idx->kind != 'i' || idx->integer < -n || idx->integer >= n)
                return false;
            s->start = bound(idx->integer, n);
            y->rank--;
            for (size_t i = s->axis; i < y->rank; i++) y->dim[i] = x.dim[i + 1];
        } else {
            if (o->n != 5 || !lo || !hi || (lo->kind != 'i' && lo->kind != 'n') ||
                (hi->kind != 'i' && hi->kind != 'n'))
                return false;
            s->start = bound(lo->integer, n);
            size_t stop = hi->kind == 'n' ? (size_t)n : bound(hi->integer, n);
            y->dim[s->axis] = stop > s->start ? stop - s->start : 0;
        }
        return true;
    }
    case ATTENTION: {
        token *scale = field(o, "scale_bits"), *c = field(o, "causal"), *g = field(o, "gqa");
        if (o->n != 2u + !!scale + !!c + !!g || (c && c->kind != 'b') || (g && g->kind != 'b') ||
            x.rank != 4 || !x.dim[3])
            return false;
        s->causal = c && c->integer;
        s->groups = g && g->integer;
        if (scale && scale->kind != 'n') return bits(scale, &s->scale);
        s->scale = 1.0 / sqrt((double)x.dim[3]);
        return true;
    }
    case LAYERNORM:
    case RMSNORM: {
        size_t features = x.dim[x.rank - 1];
        return features && o->n == 3u + !!w + !!b && !(s->op == RMSNORM && b) &&
               bits(field(o, "eps_bits"), &s->eps) && s->eps >= 0 &&
               vector(r, w, &s->weight, features) && vector(r, b, &s->bias, features);
    }
    case LINEAR:
    case CONV:
    case POOL:
        break;
    default:
        return o->n == 2;
    }
    if (s->op != LINEAR) {
        if (p && !dims(p, s->padding, 4)) return false;
        if (!dims(stride, s->stride, 2) || !s->stride[0] || !s->stride[1]) return false;
    }
    if (s->op == POOL) {
        if (o->n != 4u + !!p || !dims(field(o, "kernel"), s->kernel, 2)) return false;
        for (int i = 0; i < 2; i++)
            if (!s->kernel[i] || s->kernel[i] > INT32_MAX || s->stride[i] > INT32_MAX ||
                s->padding[2 * i] > s->kernel[i] / 2 || s->padding[2 * i + 1] > s->kernel[i] / 2)
                return false;
        return true;
    }
    bool conv = s->op == CONV;
    s->groups = 1;
    if (o->n != 3u + !!b + (conv ? 1u + !!p + !!groups : 0u) ||
        (groups && (!natural(groups, &s->groups) || !s->groups)) || !reference(r, w, &s->weight) ||
        s->weight.rank != (conv ? 4u : 2u))
        return false;
    if (s->weight.type != (bf ? Q8 : F32) &&
        (conv || s->weight.type != Q4 || r->p->arithmetic != VELTA_ARITH_BF16_INT4))
        return false;
    if (conv) memcpy(s->kernel, s->weight.dim + 2, sizeof s->kernel);
    return vector(r, b, &s->bias, s->weight.dim[0]);
}

static char *copy_text(const char *s, size_t n) {
    char *result = malloc(n + 1);
    if (result) {
        memcpy(result, s, n);
        result[n] = 0;
    }
    return result;
}

static bool named(token *obj, size_t required, char **out) {
    token *name = field(obj, "name");
    if (obj->kind != '{' || obj->n != required + !!name) return false;
    if (!name) return true;
    if (name->kind != '"' || !name->n || memchr(name->text, 0, name->n)) return false;
    *out = copy_text(name->text, name->n);
    return *out != NULL;
}

static bool graph(reader *r, token *root) {
    token *arith = field(root, "arithmetic"), *specs = field(root, "inputs");
    token *outputs = field(root, "outputs"), *steps = field(root, "steps");
    token *arrays = field(root, "tensors"), *tuple = field(root, "return_tuple"),
          *meta = field(root, "meta");
    if (root->n != 5u + !!tuple + !!meta || !specs || specs->kind != '[' || !specs->n || !outputs ||
        outputs->kind != '[' || !outputs->n || !steps || steps->kind != '[' || !arrays ||
        arrays->kind != '[' || (tuple && (outputs->n != 1 || tuple->kind != 'b')))
        return set_err(r, "Invalid header fields");
    velta_program *p = r->p;
    if (is(arith, "bf16-int8"))
        p->arithmetic = VELTA_ARITH_BF16_INT8;
    else if (is(arith, "bf16-int4"))
        p->arithmetic = VELTA_ARITH_BF16_INT4;
    else if (!is(arith, "float32"))
        return set_err(r, "Invalid arithmetic");
    if (meta) {
        if (meta->kind != '{') return set_err(r, "Invalid metadata");
        p->metadata = copy_text(meta->text, meta->integer);
        if (!p->metadata) return set_err(r, "Cannot allocate metadata");
    }
    p->inputs = specs->n;
    p->outputs = outputs->n;
    p->count = p->inputs + steps->n;
    p->values = calloc(p->count, sizeof(value));
    p->steps = calloc(steps->n + 1, sizeof(step));
    p->results = calloc(p->outputs, sizeof(size_t));
    p->input_names = calloc(p->inputs, sizeof(char *));
    p->output_names = calloc(p->outputs, sizeof(char *));
    r->n = arrays->n;
    r->used = calloc(r->n + 1, sizeof(bool));
    r->arrays = calloc(r->n + 1, sizeof(tensor));
    if (!p->values || !p->steps || !p->results || !r->arrays || !r->used ||
        !p->input_names || !p->output_names)
        return set_err(r, "Cannot allocate program tables");
    token *a = arrays + 1;
    for (size_t i = 0; i < r->n; i++, a = a->next)
        if (!descriptor(r, a, i)) return set_err(r, "tensor %zu: invalid descriptor", i);
    if (r->pos != r->size) return set_err(r, "Unexpected parameter bytes");
    a = specs + 1;
    for (size_t i = 0; i < p->inputs; i++, a = a->next) {
        tensor *t = &p->values[i].t;
        if (!named(a, 2, &p->input_names[i]) || !shape(field(a, "shape"), t))
            return set_err(r, "input %zu: invalid descriptor", i);
        token *d = field(a, "dtype");
        if (is(d, "f4"))
            t->type = p->arithmetic ? BF16 : F32;
        else if (is(d, "i4"))
            t->type = I32;
        else if (is(d, "b1"))
            t->type = BOOL;
        else
            return set_err(r, "input %zu: invalid descriptor", i);
    }
    a = outputs + 1;
    for (size_t j = 0; j < p->outputs; j++, a = a->next) {
        if (!named(a, 1, &p->output_names[j]) || !natural(field(a, "value"), &p->results[j]) ||
            p->results[j] >= p->count)
            return set_err(r, "output %zu: invalid descriptor", j);
        p->values[p->results[j]].output = true;
    }
    a = steps + 1;
    for (size_t i = p->inputs; i < p->count; i++, a = a->next) {
        size_t index = i - p->inputs;
        token *ids = field(a, "in");
        if (!ids || ids->kind != '[') return set_err(r, "step %zu: invalid inputs", index);
        step *s = &p->steps[index];
        s->n = ids->n;
        if (s->n) {
            s->ids = calloc(s->n, sizeof(size_t));
            if (!s->ids) return set_err(r, "step %zu: cannot allocate inputs", index);
            if (!dims(ids, s->ids, s->n)) return set_err(r, "step %zu: invalid inputs", index);
            for (size_t j = 0; j < s->n; j++) {
                if (s->ids[j] >= i) return set_err(r, "step %zu: invalid inputs", index);
                p->values[s->ids[j]].end = i;
            }
        }
        if (!operation_fields(r, a, s, &p->values[i].t))
            return set_err(r, "step %zu (%s): invalid fields", index,
                           s->op == OP_COUNT ? "unknown" : velta_op_names[s->op]);
        if (!velta_infer(p, i))
            return set_err(r, "step %zu: shape or dtype inference failed", index);
    }
    for (size_t i = 0; i < r->n; i++)
        if (!r->used[i]) return set_err(r, "tensor %zu: unused", i);
    return velta_plan(p) || set_err(r, "Arena planning failed");
}

bool velta_parse(velta_program *p, const uint8_t *data, size_t size, bool copy,
                 char *err, size_t err_cap) {
    reader r = {.p = p, .copy = copy, .err = err, .err_cap = err_cap};
    const char *framing = "Invalid header length or padding";
    if (size < 24 || size > PTRDIFF_MAX) return set_err(&r, framing);
    uint64_t length = 0;
    for (int i = 0; i < 8; i++) length |= (uint64_t)data[16 + i] << (8 * i);
    if (!length || length > size - 24) return set_err(&r, framing);
    size_t offset = (24 + (size_t)length + 63) & ~(size_t)63;
    if (offset > size) return set_err(&r, framing);
    for (size_t i = 24 + length; i < offset; i++)
        if (data[i]) return set_err(&r, framing);
    const char *start = (const char *)data + 24, *end = start + length;
    // Each container starts at most one first child, then one per comma or colon.
    // Ignore characters inside strings so long metadata strings never inflate tokens.
    size_t capacity = 1;
    bool in_str = false;
    for (const char *s = start; s < end; s++) {
        if (in_str) {
            if (*s == '\\' && s + 1 < end)
                s++;
            else if (*s == '"')
                in_str = false;
        } else if (*s == '"') {
            in_str = true;
        } else if (*s == '[' || *s == '{' || *s == ',' || *s == ':') {
            capacity++;
        }
    }
    token *tokens = calloc(capacity, sizeof(token));
    char *strings = malloc(length);
    parser json = {start, end, strings};
    r.src = data + offset;
    r.size = size - offset;
    bool ok = false;
    if (!tokens || !strings)
        set_err(&r, "Cannot allocate header");
    else {
        bool parsed = parse(&json, tokens, 0);
        space(&json);
        if (!parsed || json.s != end)
            set_err(&r, "Invalid header JSON");
        else if (copy && !(p->payload = malloc(r.size ? r.size : 1)))
            set_err(&r, "Cannot allocate parameter data");
        else
            ok = graph(&r, tokens);
    }
    free(r.used);
    free(r.arrays);
    free(strings);
    free(tokens);
    return ok;
}
