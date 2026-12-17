#include "internal.h"
#include <stdlib.h>
#include <string.h>

static bool external(const tensor *x) {
    if (x->type == BOOL) return x->rank <= 4 && (x->rank != 4 || x->dim[0] == 1);
    if (x->type == Q8 || x->type == Q4) return false;
    if (x->type == I32 && x->rank == 1) return true;
    if (x->type != I32 && x->rank == 3 && x->dim[1] == 1) return true;
    return x->rank >= 2 && x->dim[0] == 1;
}

static bool same(const tensor *x, const tensor *y) {
    return x->rank == y->rank && !memcmp(x->dim, y->dim, x->rank * sizeof(size_t));
}

static bool broadcast(tensor *y, const tensor *a, const tensor *b) {
    y->rank = a->rank > b->rank ? a->rank : b->rank;
    for (size_t i = 1; i <= y->rank; i++) {
        size_t m = i <= a->rank ? a->dim[a->rank - i] : 1;
        size_t n = i <= b->rank ? b->dim[b->rank - i] : 1;
        if (m != n && m != 1 && n != 1) return false;
        y->dim[y->rank - i] = m == 1 ? n : m;
    }
    return elements(y);
}

static bool image(step *s, tensor *y) {
    if (y->rank != 4 || !y->count || y->dim[0] != 1) return false;
    if (s->op == GLOBAL_AVG) {
        y->dim[2] = y->dim[3] = 1;
        return true;
    }
    tensor padded = *y;
    for (int i = 0; i < 2; i++) {
        padded.dim[i + 2] += s->padding[i * 2] + s->padding[i * 2 + 1];
        size_t n = padded.dim[i + 2];
        if (!s->kernel[i] || n < s->kernel[i]) return false;
        y->dim[i + 2] = (n - s->kernel[i]) / s->stride[i] + 1;
    }
    if (!elements(&padded)) return false;
    if (s->op == CONV) {
        size_t c = y->dim[1], n = s->weight.dim[0];
        if (!n || n % s->groups || c % s->groups || c / s->groups != s->weight.dim[1]) return false;
        if (s->groups == c && c == n) s->op = DEPTHWISE;
        y->dim[1] = n;
    }
    return true;
}

static bool attention_shape(velta_program *p, step *s, tensor *y) {
    tensor *k = &p->values[s->ids[1]].t, *v = &p->values[s->ids[2]].t;
    if (y->rank != 4 || k->rank != 4 || v->rank != 4 || !y->count || !k->count || !v->count ||
        y->dim[0] != 1 || k->dim[0] != 1 || memcmp(k->dim, v->dim, 3 * sizeof(size_t)) ||
        y->dim[3] != k->dim[3] || y->dim[1] % k->dim[1] || (!s->groups && y->dim[1] != k->dim[1]) ||
        (s->causal && (s->n == 4 || y->dim[2] != k->dim[2])))
        return false;
    s->groups = y->dim[1] / k->dim[1];
    tensor scores = *y, aligned;
    scores.dim[3] = k->dim[2];
    if (!elements(&scores)) return false;
    if (s->n == 4 &&
        (!broadcast(&aligned, &scores, &p->values[s->ids[3]].t) || !same(&aligned, &scores)))
        return false;
    if (p->scores < k->dim[2]) p->scores = k->dim[2];
    y->dim[3] = v->dim[3];
    return true;
}

bool velta_infer(velta_program *p, size_t i) {
    step *s = &p->steps[i - p->inputs];
    tensor *y = &p->values[i].t;
    operation op = s->op;
    if (op == PARAM) return !s->n;
    size_t arity = op == ATTENTION || op == UPDATE                      ? 3
                   : op == ADD || op == MUL || op == LE || op == GATHER ? 2
                                                                        : 1;
    if (op == CONCAT ? s->n < 2 : s->n != arity && !(op == ATTENTION && s->n == 4)) return false;
    tensor *x = &p->values[s->ids[0]].t;
    tensor *b = s->n > 1 ? &p->values[s->ids[1]].t : NULL;
    storage base = p->arithmetic ? BF16 : F32;
    if (op != RESHAPE && op != SLICE) *y = *x;
    y->data = NULL;
    y->scale = NULL;
    y->q4_scale = NULL;
    y->type = base;
    if (op == RESHAPE) {
        if (x->type == Q8) return false;
        y->data = x->data;
        y->type = x->type == RETURN ? BF16 : x->type;
    } else if (op == GATHER) {
        if (!x->data || x->rank != 2 || b->type != I32 || b->rank >= 8) return false;
        y->type = x->type == Q8 ? BF16 : x->type;
        memcpy(y->dim, b->dim, b->rank * sizeof(size_t));
        y->dim[b->rank] = x->dim[1];
        y->rank = b->rank + 1;
    } else if (op == LE) {
        storage a = x->type == RETURN ? BF16 : x->type;
        if (a == Q8 || a != (b->type == RETURN ? BF16 : b->type) || !broadcast(y, x, b))
            return false;
        y->type = BOOL;
    } else {
        for (size_t j = 0; j < s->n; j++) {
            storage t = p->values[s->ids[j]].t.type;
            storage expected = base;
            if (op == UPDATE && j == 1) expected = I32;
            if (op == ATTENTION && j == 3) expected = BOOL;
            if ((t == RETURN ? BF16 : t) != expected) return false;
        }
        size_t axis = s->axis;
        switch (op) {
        case ADD:
        case MUL:
            if (!broadcast(y, x, b)) return false;
            break;
        case LINEAR:
            if (x->dim[x->rank - 1] != s->weight.dim[1]) return false;
            y->dim[y->rank - 1] = s->weight.dim[0];
            break;
        case CONV:
        case POOL:
        case GLOBAL_AVG:
            if (!image(s, y)) return false;
            break;
        case ATTENTION:
            if (!attention_shape(p, s, y)) return false;
            break;
        case PERMUTE: {
            unsigned seen = 0;
            if (s->axes[0]) return false;
            for (size_t j = 0; j < x->rank; j++) {
                size_t k = s->axes[j];
                if (k >= x->rank || (seen & (1u << k))) return false;
                seen |= 1u << k;
                y->dim[j] = x->dim[k];
            }
            break;
        }
        case CONCAT:
            if (!axis || axis >= x->rank) return false;
            for (size_t j = 1; j < s->n; j++) {
                tensor t = p->values[s->ids[j]].t;
                size_t n = t.dim[axis];
                t.dim[axis] = x->dim[axis];
                if (!same(&t, x) || n > PTRDIFF_MAX / 4 - y->dim[axis]) return false;
                y->dim[axis] += n;
            }
            break;
        case UPDATE: {
            if (x->data || !axis || axis >= x->rank || b->rank != 1) return false;
            tensor rows = *x;
            rows.dim[axis] = b->count;
            if (!same(&rows, &p->values[s->ids[2]].t)) return false;
            break;
        }
        default:
            break;
        }
    }
    bool computes = op == ADD || op == MUL || op == NEG || op == LINEAR || op == CONV ||
                    op == GLOBAL_AVG || op == LAYERNORM || op == RMSNORM || op == ATTENTION;
    if (base == BF16 && computes && p->values[i].output) y->type = RETURN;
    return elements(y) && (y->type == I32 || y->type == BOOL || external(y));
}

// Extend each root through the last read of every alias. A returned fp32
// result lives to the end, so no internal reader can overwrite it.
static bool lifetimes(velta_program *p) {
    value *v = p->values;
    for (size_t i = 0; i < p->count; i++) {
        if ((i < p->inputs || v[i].output) && !external(&v[i].t)) return false;
        v[i].root = i;
        if (v[i].output) v[i].end = p->count;
        if (i < p->inputs) continue;
        if (!v[i].end) return false;
        step *s = &p->steps[i - p->inputs];
        bool view = s->op == RESHAPE && v[s->ids[0]].t.type != RETURN;
        bool update = s->op == UPDATE;
        if (v[i].t.type == RETURN || (!view && !update && !(s->op >= RELU && s->op <= NEG)))
            continue;
        for (size_t j = 0; j < s->n; j++) {
            value *x = v + s->ids[j], *root = v + x->root;
            if (update && j) break;
            if (!view && (root->t.data || root->end > i || !same(&x->t, &v[i].t))) continue;
            v[i].root = x->root;
            if (root->end < v[i].end) root->end = v[i].end;
            break;
        }
        if (update) {
            value *src = v + s->ids[2];
            size_t size = v[i].t.dim[s->axis];
            if (v[i].root == src->root && src->t.count * width(src->t.type) > size)
                size = src->t.count * width(src->t.type);
            if (size > p->workspace) p->workspace = size;
        }
    }
    return true;
}

typedef struct {
    size_t start, stop, end;
} span;

bool velta_plan(velta_program *p) {
    if (!lifetimes(p)) return false;
    span *live = calloc(p->count, sizeof(span));
    if (!live) return false;
    size_t n = 0;
    for (size_t i = 0; i < p->count; i++) {
        value *v = p->values + i;
        if (v->root != i) {
            v->offset = p->values[v->root].offset;
            continue;
        }
        if (v->t.data || !v->t.count) continue;
        size_t w = width(v->t.type), size = v->t.count * w;
        size_t start = 0, kept = 0, pos = 0;
        for (size_t j = 0; j < n; j++) {
            span a = live[j];
            if (i >= p->inputs && a.end < i) continue;
            // Once a gap fits, finish pruning expired spans without moving the cursor.
            if (pos == kept && start + size > a.start) {
                start = (a.stop + w - 1) & ~(w - 1);
                pos++;
            }
            live[kept++] = a;
        }
        if (start + size > PTRDIFF_MAX) {
            free(live);
            return false;
        }
        memmove(live + pos + 1, live + pos, (kept - pos) * sizeof(span));
        live[pos] = (span){start, start + size, v->end};
        n = kept + 1;
        v->offset = start;
        if (p->arena < start + size) p->arena = start + size;
    }
    free(live);
    return true;
}
