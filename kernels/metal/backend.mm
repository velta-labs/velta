// Apple Metal plugin. The CPU planner already assigned every value an arena
// offset, so this backend keeps that layout in one shared buffer, encodes all
// steps of a run into one command buffer and inserts a barrier only where a
// dispatch touches memory an earlier unbarriered dispatch writes or reads.
// Objective-C defines BOOL, so read the runtime headers first under another name.
#define BOOL VELTA_BOOL
#include "backend.h"
#undef BOOL
#include "abi.hpp"

static_assert(int(T_F32) == F32 && int(T_I32) == I32 && int(T_BOOL) == VELTA_BOOL);
static_assert(int(T_BF16) == BF16 && int(T_Q8) == Q8 && int(T_RETURN) == RETURN && int(T_Q4) == Q4);
static_assert(U_RELU == 0 && RELU + int(U_RELU) == RELU);
static_assert(RELU + int(U_RELU6) == RELU6 && RELU + int(U_SILU) == SILU);
static_assert(RELU + int(U_MISH) == MISH && RELU + int(U_TANH) == TANH);
static_assert(RELU + int(U_GELU) == GELU && RELU + int(U_GELU_TANH) == GELU_TANH);
static_assert(Q4_GROUP == M_Q4_GROUP && M_Q4_GROUP == 64);

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
const char abi_source[] = {
#embed "abi.hpp"
    , 0};
const char shader_source[] = {
#embed "shaders.metal"
    , 0};
#pragma clang diagnostic pop

struct Failure {
    std::string message;
};

[[noreturn]] void fail(const std::string &message) { throw Failure{message}; }

// Process-wide device, the two libraries and their pipelines, built on first use.
struct Shared {
    std::mutex lock;
    id<MTLDevice> device;
    bool bfloat_mma = false;
    bool mma_layout_probed = false;
    bool mma_layout_ok = false;
    id<MTLLibrary> library[2];
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipes[2];

    id<MTLDevice> get_device() {
        std::lock_guard<std::mutex> guard(lock);
        if (!device) {
            device = MTLCreateSystemDefaultDevice();
            if (device) bfloat_mma = [device supportsFamily:MTLGPUFamilyApple9];
        }
        if (!device) fail("no Metal device");
        return device;
    }

    bool has_bfloat() {
        std::lock_guard<std::mutex> guard(lock);
        return bfloat_mma;
    }

    bool has_mma_layout(id<MTLCommandQueue> queue) {
        {
            std::lock_guard<std::mutex> guard(lock);
            if (mma_layout_probed) return mma_layout_ok;
        }
        id<MTLComputePipelineState> pipe = pipeline(true, "k_probe_mma_layout");
        bool ok = false;
        @autoreleasepool {
            id<MTLBuffer> buf = [device newBufferWithLength:32 * sizeof(uint32_t)
                                                    options:MTLResourceStorageModeShared];
            if (buf) {
                memset(buf.contents, 0, 32 * sizeof(uint32_t));
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = cb ? [cb computeCommandEncoder] : nil;
                if (enc) {
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:buf offset:0 atIndex:0];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [enc endEncoding];
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status == MTLCommandBufferStatusCompleted) {
                        const auto *res = static_cast<const uint32_t *>(buf.contents);
                        ok = true;
                        for (size_t k = 0; k < 32; k++)
                            if (res[k] != 1u) ok = false;
                    }
                }
            }
        }
        std::lock_guard<std::mutex> guard(lock);
        mma_layout_ok = ok;
        mma_layout_probed = true;
        return mma_layout_ok;
    }

    id<MTLComputePipelineState> pipeline(bool fast, const char *name) {
        std::lock_guard<std::mutex> guard(lock);
        auto found = pipes[fast].find(name);
        if (found != pipes[fast].end()) return found->second;
        NSError *error = nil;
        if (!library[fast]) {
            MTLCompileOptions *options = [MTLCompileOptions new];
            // Exact: no reassociation or contraction. Fast: FMA and reassociation,
            // but infinities and NaNs keep IEEE meaning (masks, max pooling).
            options.mathMode = fast ? MTLMathModeRelaxed : MTLMathModeSafe;
            options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
            options.preprocessorMacros = @{
                @"VELTA_FAST" : @(fast ? 1 : 0),
                @"VELTA_BFLOAT" : @(bfloat_mma ? 1 : 0),
            };
            NSString *source = [NSString stringWithFormat:@"%s\n%s", abi_source, shader_source];
            library[fast] = [device newLibraryWithSource:source options:options error:&error];
            if (!library[fast])
                fail(std::string("cannot compile kernels: ") +
                     (error ? error.localizedDescription.UTF8String : "unknown error"));
        }
        id<MTLFunction> function =
            [library[fast] newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!function) fail(std::string("missing kernel ") + name);
        id<MTLComputePipelineState> pipe =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (!pipe)
            fail(std::string("cannot build kernel ") + name + ": " +
                 (error ? error.localizedDescription.UTF8String : "unknown error"));
        // SIMD-group matrices and the 32-lane reductions assume 32-wide SIMD groups.
        if (pipe.threadExecutionWidth != 32)
            fail(std::string("kernel ") + name + " needs 32-wide SIMD groups, the device runs " +
                 std::to_string(pipe.threadExecutionWidth));
        pipes[fast][name] = pipe;
        return pipe;
    }
};

Shared &shared() {
    static Shared instance;
    return instance;
}

struct Range {
    size_t start, stop;
    bool overlaps(const Range &o) const { return start < o.stop && o.start < stop; }
};

struct Dispatch {
    id<MTLComputePipelineState> pipe;
    alignas(8) uint8_t args[256];
    size_t size;
    MTLSize groups, threads;
    bool barrier;
};

struct Port {
    size_t offset, bytes, count;
    storage type;
    const void *host; // a frozen value returned directly, else nullptr
};

uint32_t u32(size_t n) {
    if (n > INT32_MAX) fail("tensor too large for the Metal backend");
    return uint32_t(n);
}

// Merge adjacent axes that both stride arrays walk contiguously and drop unit
// axes, so kernels decompose fewer coordinates. Returns the new rank.
size_t coalesce(size_t rank, size_t *dim, size_t *s1, size_t *s2) {
    size_t out = 0;
    for (size_t j = 0; j < rank; j++) {
        if (dim[j] == 1) continue;
        if (out && s1[out - 1] == s1[j] * dim[j] && s2[out - 1] == s2[j] * dim[j]) {
            dim[out - 1] *= dim[j];
            s1[out - 1] = s1[j];
            s2[out - 1] = s2[j];
        } else {
            dim[out] = dim[j];
            s1[out] = s1[j];
            s2[out] = s2[j];
            out++;
        }
    }
    return out;
}

uint32_t move_mode(storage from) {
    if (from == RETURN) return M_ROUND;
    size_t w = width(from);
    return w == 1 ? M_COPY1 : w == 2 ? M_COPY2 : M_COPY4;
}

bool is_per_channel(const tensor &param, const tensor &target, bool conv) {
    if (!param.data || !param.count) return false;
    if (conv) {
        if (target.rank != 4 || param.count != target.dim[1]) return false;
        if (param.rank > 4) return false;
        size_t lead = 4 - param.rank;
        for (size_t a = 0; a < param.rank; a++) {
            size_t want = (a + lead == 1) ? target.dim[1] : 1;
            if (param.dim[a] != want) return false;
        }
        return true;
    }
    if (target.rank < 1) return false;
    size_t n = target.dim[target.rank - 1];
    if (param.count != n || param.rank > target.rank) return false;
    return param.dim[param.rank - 1] == n;
}

bool rope_strides(const tensor &src, size_t H, size_t T, size_t D, uint32_t &sh, uint32_t &st,
                  uint32_t &sd) {
    if (src.rank > 4 || !src.count) return false;
    size_t dims[4] = {1, H, T, D};
    size_t out[4] = {0, 0, 0, 0};
    for (size_t ax = 0; ax < 4; ax++) {
        long at = long(ax) + long(src.rank) - 4;
        if (at < 0 || src.dim[at] == 1) {
            out[ax] = 0;
        } else if (src.dim[at] == dims[ax]) {
            out[ax] = velta_inner_stride(&src, size_t(at));
        } else {
            return false;
        }
    }
    sh = u32(out[1]);
    st = u32(out[2]);
    sd = u32(out[3]);
    return true;
}

struct Context {
    const velta_program *p = nullptr;
    bool fast = false;
    bool has_bfloat = false;
    bool has_mma_layout = false;
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLBuffer> work, params;
    size_t arena = 0, scratch = 0, status = 0;
    std::unordered_map<const void *, size_t> param_offset;
    std::vector<Dispatch> dispatches;
    std::vector<Port> inputs, outputs;
    std::vector<Range> pending_reads, pending_writes;
    std::vector<size_t> uses;
    std::vector<bool> skipped;
    velta_lut_fn lut_fn = nullptr;

    // ---- memory ----

    void upload(const velta_lut_fn lut) {
        std::unordered_map<const void *, size_t> sizes;
        std::vector<const void *> order;
        auto note = [&](const void *data, size_t bytes) {
            if (!data) return;
            auto found = sizes.find(data);
            if (found == sizes.end()) {
                order.push_back(data);
                sizes[data] = bytes;
            } else
                found->second = std::max(found->second, bytes);
        };
        for (size_t i = 0; i < p->count; i++) {
            const tensor &t = p->values[i].t;
            if (!t.data) continue;
            note(t.data, t.count * width(t.type));
            if (t.type == Q8 && t.scale) note(t.scale, t.dim[0] * sizeof(float));
        }
        for (size_t i = p->inputs; i < p->count; i++) {
            const step &s = p->steps[i - p->inputs];
            const tensor &w = s.weight;
            if (w.type == Q4 && w.data) {
                note(w.data, w.dim[0] * q4_stride(w.dim[1]));
                note(w.q4_scale, w.dim[0] * q4_groups(w.dim[1]) * sizeof(uint16_t));
            } else if (w.data) {
                note(w.data, w.count * width(w.type));
                if (w.scale) note(w.scale, w.dim[0] * sizeof(float));
            }
            if (s.bias.data) note(s.bias.data, s.bias.count * sizeof(float));
            if (p->arithmetic && velta_op_has_bf16_lut(s.op))
                note(lut(s.op), 65536 * sizeof(uint16_t));
        }
        size_t total = 0;
        for (const void *data : order) {
            param_offset[data] = total;
            total = (total + sizes[data] + 255) & ~size_t(255);
        }
        params = [device newBufferWithLength:std::max<size_t>(total, 16)
                                     options:MTLResourceStorageModeShared |
                                             MTLResourceHazardTrackingModeUntracked];
        if (!params) fail("cannot allocate parameters");
        auto *base = static_cast<uint8_t *>(params.contents);
        for (const void *data : order)
            if (sizes[data]) memcpy(base + param_offset[data], data, sizes[data]);
    }

    uint64_t param(const void *data) const {
        if (!data) return 0;
        auto found = param_offset.find(data);
        if (found == param_offset.end()) fail("unregistered parameter");
        return params.gpuAddress + found->second;
    }

    uint64_t address(size_t id) const {
        const value &v = p->values[id];
        return v.t.data ? param(v.t.data) : work.gpuAddress + v.offset;
    }

    bool same_storage(size_t a, size_t b) const {
        const value &x = p->values[a], &y = p->values[b];
        return x.t.data || y.t.data ? x.t.data == y.t.data : x.offset == y.offset;
    }

    Range range(size_t id) const {
        const value &v = p->values[id];
        if (v.t.data || !v.t.count) return {0, 0};
        return {v.offset, v.offset + v.t.count * width(v.t.type)};
    }

    bool is_single_use(size_t id) const { return !p->values[id].output && uses[id] == 1; }

    size_t next_active(size_t after) const {
        for (size_t k = after + 1; k < p->count; k++) {
            const step &s = p->steps[k - p->inputs];
            if (s.op == PARAM) continue;
            return k;
        }
        return p->count;
    }

    // ---- dispatch list ----

    bool has_hazard(const std::vector<Range> &reads, const std::vector<Range> &writes) const {
        bool conflict = false;
        for (const Range &w : writes) {
            if (w.stop <= w.start) continue;
            for (const Range &r : pending_reads) conflict |= w.overlaps(r);
            for (const Range &o : pending_writes) conflict |= w.overlaps(o);
        }
        for (const Range &r : reads) {
            if (r.stop <= r.start) continue;
            for (const Range &o : pending_writes) conflict |= r.overlaps(o);
        }
        return conflict;
    }

    template <typename Args>
    void emit_raw(const char *name, const Args &args, MTLSize groups, MTLSize threads,
                  bool barrier) {
        static_assert(sizeof(Args) <= sizeof(Dispatch::args), "kernel arguments too large");
        Dispatch d{};
        d.pipe = shared().pipeline(fast, name);
        if (threads.width * threads.height * threads.depth > d.pipe.maxTotalThreadsPerThreadgroup)
            fail(std::string("kernel ") + name + " cannot run " + std::to_string(threads.width) +
                 " threads per group");
        memcpy(d.args, &args, sizeof args);
        d.size = sizeof args;
        d.groups = groups;
        d.threads = threads;
        d.barrier = barrier;
        dispatches.push_back(d);
    }

    template <typename Args>
    void emit(const char *name, const Args &args, MTLSize groups, MTLSize threads,
              std::vector<Range> reads, std::vector<Range> writes) {
        auto empty = [](const Range &r) { return r.stop <= r.start; };
        reads.erase(std::remove_if(reads.begin(), reads.end(), empty), reads.end());
        writes.erase(std::remove_if(writes.begin(), writes.end(), empty), writes.end());
        bool conflict = has_hazard(reads, writes);
        if (conflict) {
            pending_reads.clear();
            pending_writes.clear();
        }
        pending_reads.insert(pending_reads.end(), reads.begin(), reads.end());
        pending_writes.insert(pending_writes.end(), writes.begin(), writes.end());
        emit_raw(name, args, groups, threads, conflict);
    }

    template <typename Args>
    void emit_flat(const char *name, const Args &args, size_t work_items, std::vector<Range> reads,
                   std::vector<Range> writes) {
        size_t groups = std::min<size_t>((work_items + 255) / 256, 65535);
        emit(name, args, MTLSizeMake(std::max<size_t>(groups, 1), 1, 1), MTLSizeMake(256, 1, 1),
             std::move(reads), std::move(writes));
    }

    MoveArgs make_move(uint64_t x, uint64_t y, storage from, size_t count, size_t rank,
                       const size_t *dim, const size_t *xs, const size_t *ys, size_t xbase,
                       size_t ybase) {
        MoveArgs a{};
        a.x = x;
        a.y = y;
        a.count = u32(count);
        a.mode = move_mode(from);
        a.xbase = u32(xbase);
        a.ybase = u32(ybase);
        size_t d[8], sx[8], sy[8];
        for (size_t j = 0; j < rank; j++) {
            d[j] = dim[j];
            sx[j] = xs[j];
            sy[j] = ys[j];
        }
        rank = coalesce(rank, d, sx, sy);
        if (rank == 1 && sx[0] == 1 && sy[0] == 1) rank = 0;
        a.rank = uint32_t(rank);
        for (size_t j = 0; j < rank; j++) {
            a.dim[j] = u32(d[j]);
            a.xs[j] = u32(sx[j]);
            a.ys[j] = u32(sy[j]);
        }
        return a;
    }

    void move(uint64_t x, uint64_t y, storage from, size_t count, size_t rank,
              const size_t *dim, const size_t *xs, const size_t *ys, size_t xbase, size_t ybase,
              std::vector<Range> reads, std::vector<Range> writes) {
        if (!count) return;
        MoveArgs a = make_move(x, y, from, count, rank, dim, xs, ys, xbase, ybase);
        emit_flat("k_move", a, count, std::move(reads), std::move(writes));
    }

    // ---- steps ----

    void movement(const step &s, size_t i) {
        const tensor &y = p->values[i].t;
        if (!y.count) return;
        Range out = range(i);
        if (s.op == RESHAPE) {
            const tensor &x = p->values[s.ids[0]].t;
            move(address(s.ids[0]), address(i), x.type, y.count, 0, nullptr, nullptr, nullptr, 0,
                 0, {range(s.ids[0])}, {out});
        } else if (s.op == PERMUTE) {
            const tensor &x = p->values[s.ids[0]].t;
            size_t xs[8], ys[8];
            for (size_t j = 0; j < y.rank; j++) {
                xs[j] = velta_inner_stride(&x, s.axes[j]);
                ys[j] = velta_inner_stride(&y, j);
            }
            move(address(s.ids[0]), address(i), x.type, y.count, y.rank, y.dim, xs, ys, 0, 0,
                 {range(s.ids[0])}, {out});
        } else if (s.op == SLICE) {
            const tensor &x = p->values[s.ids[0]].t;
            size_t n = velta_inner_stride(&x, s.axis),
                   len = n * (x.rank == y.rank ? y.dim[s.axis] : 1);
            size_t dim[2] = {y.count / len, len}, xs[2] = {x.dim[s.axis] * n, 1},
                   ys[2] = {len, 1};
            move(address(s.ids[0]), address(i), x.type, y.count, 2, dim, xs, ys, s.start * n, 0,
                 {range(s.ids[0])}, {out});
        } else { // CONCAT: slices write disjoint elements of y, so run them concurrently!
            size_t n = velta_inner_stride(&y, s.axis), offset = 0;
            bool disjoint = true;
            std::vector<Range> all_reads;
            for (size_t j = 0; j < s.n; j++) {
                if (same_storage(s.ids[j], i)) disjoint = false;
                Range r = range(s.ids[j]);
                if (r.stop > r.start) all_reads.push_back(r);
            }
            if (!disjoint) {
                for (size_t j = 0; j < s.n; j++) {
                    const tensor &a = p->values[s.ids[j]].t;
                    size_t len = n * a.dim[s.axis];
                    if (a.count) {
                        size_t dim[2] = {a.count / len, len}, xs[2] = {len, 1},
                               ys[2] = {n * y.dim[s.axis], 1};
                        move(address(s.ids[j]), address(i), a.type, a.count, 2, dim, xs, ys, 0,
                             offset, {range(s.ids[j])}, {out});
                    }
                    offset += len;
                }
                return;
            }
            std::vector<Range> all_writes;
            if (out.stop > out.start) all_writes.push_back(out);
            bool conflict = has_hazard(all_reads, all_writes);
            bool emitted = false;
            for (size_t j = 0; j < s.n; j++) {
                const tensor &a = p->values[s.ids[j]].t;
                size_t len = n * a.dim[s.axis];
                if (a.count) {
                    size_t dim[2] = {a.count / len, len}, xs[2] = {len, 1},
                           ys[2] = {n * y.dim[s.axis], 1};
                    MoveArgs ma = make_move(address(s.ids[j]), address(i), a.type, a.count, 2, dim,
                                            xs, ys, 0, offset);
                    size_t groups = std::min<size_t>((a.count + 255) / 256, 65535);
                    emit_raw("k_move", ma, MTLSizeMake(std::max<size_t>(groups, 1), 1, 1),
                             MTLSizeMake(256, 1, 1), !emitted && conflict);
                    emitted = true;
                }
                offset += len;
            }
            if (emitted) {
                if (conflict) {
                    pending_reads.clear();
                    pending_writes.clear();
                }
                pending_reads.insert(pending_reads.end(), all_reads.begin(), all_reads.end());
                pending_writes.insert(pending_writes.end(), all_writes.begin(), all_writes.end());
            }
        }
    }

    void gather(const step &s, size_t i) {
        const tensor &x = p->values[s.ids[0]].t, &ids = p->values[s.ids[1]].t;
        if (!ids.count) return;
        GatherArgs a{};
        a.x = address(s.ids[0]);
        a.ids = address(s.ids[1]);
        a.y = address(i);
        a.scale = param(x.scale);
        a.status = work.gpuAddress + status;
        a.count = u32(ids.count);
        a.rows = u32(x.dim[0]);
        a.n = u32(x.dim[1]);
        a.xtype = x.type;
        a.step = u32(i - p->inputs);
        Range st{status, status + sizeof(Status)};
        emit_flat("k_gather", a, ids.count * std::max<size_t>(x.dim[1], 1), {range(s.ids[1])},
                  {range(i), st});
    }

    void update(const step &s, size_t i) {
        const tensor &x = p->values[s.ids[0]].t, &ids = p->values[s.ids[1]].t,
                     &src = p->values[s.ids[2]].t, &y = p->values[i].t;
        size_t limit = y.dim[s.axis];
        Range st{status, status + sizeof(Status)};
        Range seen{scratch, scratch + limit * sizeof(uint32_t)};
        size_t copy_at = scratch + ((limit * sizeof(uint32_t) + 255) & ~size_t(255));
        if (ids.count) {
            CheckArgs a{};
            a.ids = address(s.ids[1]);
            a.seen = work.gpuAddress + scratch;
            a.status = work.gpuAddress + status;
            a.count = u32(ids.count);
            a.limit = u32(limit);
            a.step = u32(i - p->inputs);
            emit("k_check", a, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1), {range(s.ids[1])},
                 {seen, st});
        }
        uint64_t yaddr = address(i);
        if (address(s.ids[0]) != yaddr)
            move(address(s.ids[0]), yaddr, x.type, x.count, 0, nullptr, nullptr, nullptr, 0, 0,
                 {range(s.ids[0])}, {range(i)});
        if (!src.count) return;
        uint64_t from = address(s.ids[2]);
        Range src_range = range(s.ids[2]);
        if (same_storage(s.ids[2], i)) {
            Range copy{copy_at, copy_at + src.count * width(src.type)};
            move(from, work.gpuAddress + copy_at, src.type == RETURN ? F32 : src.type, src.count,
                 0, nullptr, nullptr, nullptr, 0, 0, {src_range}, {copy});
            from = work.gpuAddress + copy_at;
            src_range = copy;
        }
        ScatterArgs a{};
        a.src = from;
        a.ids = address(s.ids[1]);
        a.y = yaddr;
        a.status = work.gpuAddress + status;
        a.total = u32(src.count);
        a.n = u32(velta_inner_stride(&y, s.axis));
        a.nids = u32(ids.count);
        a.limit = u32(limit);
        a.mode = src.type == RETURN ? M_ROUND : width(y.type) == 2 ? M_COPY2 : M_COPY4;
        emit_flat("k_scatter", a, src.count, {src_range, range(s.ids[1]), st}, {range(i)});
    }

    // Try fusing the 7-step RoPE pattern:
    //   m1 = mul(x, cos); s1 = slice(x, D/2..D); ng = neg(s1);
    //   s2 = slice(x, 0..D/2); cc = concat(ng, s2); m2 = mul(cc, sin); y = add(m1, m2).
    bool try_fuse_rope(size_t i0) {
        if (!fast) return false;
        const step &s0 = p->steps[i0 - p->inputs];
        if (s0.op != MUL || !is_single_use(i0)) return false;
        size_t i1 = next_active(i0);
        if (i1 >= p->count) return false;
        const step &s1 = p->steps[i1 - p->inputs];
        if (s1.op != SLICE || !is_single_use(i1)) return false;
        size_t x_id = s1.ids[0];
        if (s0.ids[0] != x_id && s0.ids[1] != x_id) return false;
        size_t cos_id = (s0.ids[0] == x_id) ? s0.ids[1] : s0.ids[0];
        if (cos_id >= i0) return false;
        const tensor &x = p->values[x_id].t;
        if (x.rank != 4 || x.dim[0] != 1 || !x.count || (x.dim[3] & 1) || !x.dim[3]) return false;
        size_t H = x.dim[1], T = x.dim[2], D = x.dim[3], half = D / 2;
        if (s1.axis != 3 || s1.start != half || p->values[i1].t.rank != 4 ||
            p->values[i1].t.dim[3] != half)
            return false;

        size_t i2 = next_active(i1);
        if (i2 >= p->count) return false;
        const step &s2 = p->steps[i2 - p->inputs];
        if (s2.op != NEG || s2.ids[0] != i1 || !is_single_use(i2)) return false;

        size_t i3 = next_active(i2);
        if (i3 >= p->count) return false;
        const step &s3 = p->steps[i3 - p->inputs];
        if (s3.op != SLICE || s3.ids[0] != x_id || !is_single_use(i3) || s3.axis != 3 ||
            s3.start != 0 || p->values[i3].t.rank != 4 || p->values[i3].t.dim[3] != half)
            return false;

        size_t i4 = next_active(i3);
        if (i4 >= p->count) return false;
        const step &s4 = p->steps[i4 - p->inputs];
        if (s4.op != CONCAT || s4.n != 2 || s4.axis != 3 || s4.ids[0] != i2 || s4.ids[1] != i3 ||
            !is_single_use(i4))
            return false;

        size_t i5 = next_active(i4);
        if (i5 >= p->count) return false;
        const step &s5 = p->steps[i5 - p->inputs];
        if (s5.op != MUL || !is_single_use(i5) || (s5.ids[0] != i4 && s5.ids[1] != i4))
            return false;
        size_t sin_id = (s5.ids[0] == i4) ? s5.ids[1] : s5.ids[0];
        if (sin_id >= i0) return false;

        size_t i6 = next_active(i5);
        if (i6 >= p->count) return false;
        const step &s6 = p->steps[i6 - p->inputs];
        if (s6.op != ADD || !((s6.ids[0] == i0 && s6.ids[1] == i5) ||
                              (s6.ids[0] == i5 && s6.ids[1] == i0)))
            return false;

        uint32_t ch, ct, cd, sh, st, sd;
        if (!rope_strides(p->values[cos_id].t, H, T, D, ch, ct, cd) ||
            !rope_strides(p->values[sin_id].t, H, T, D, sh, st, sd))
            return false;

        Range rx = range(x_id), rc = range(cos_id), rs = range(sin_id), ry = range(i6);
        if (ry.overlaps(rx) || ry.overlaps(rc) || ry.overlaps(rs)) return false;

        RopeArgs a{};
        a.x = address(x_id);
        a.cos = address(cos_id);
        a.sin = address(sin_id);
        a.y = address(i6);
        a.count = u32(x.count);
        a.H = u32(H);
        a.T = u32(T);
        a.D = u32(D);
        a.xtype = x.type;
        a.ctype = p->values[cos_id].t.type;
        a.stype = p->values[sin_id].t.type;
        a.ytype = p->values[i6].t.type;
        a.ch = ch;
        a.ct = ct;
        a.cd = cd;
        a.sh = sh;
        a.st = st;
        a.sd = sd;
        emit_flat("k_rope", a, x.count, {rx, rc, rs}, {ry});
        skipped[i1] = skipped[i2] = skipped[i3] = skipped[i4] = skipped[i5] = skipped[i6] = true;
        return true;
    }

    // Try fusing flat ADD + LAYERNORM/RMSNORM (fast mode).
    bool try_fuse_add_norm(const step &s, size_t i) {
        if (!fast || s.op != ADD) return false;
        const tensor &y = p->values[i].t, &a = p->values[s.ids[0]].t, &b = p->values[s.ids[1]].t;
        if (!y.count || a.count != y.count || b.count != y.count) return false;
        size_t next = next_active(i);
        if (next >= p->count) return false;
        const step &ns = p->steps[next - p->inputs];
        if ((ns.op != LAYERNORM && ns.op != RMSNORM) || ns.ids[0] != i) return false;
        const tensor &ny = p->values[next].t;
        size_t n = y.dim[y.rank - 1];
        if (!n) return false;

        bool need_sum = !is_single_use(i);
        Range ra = range(s.ids[0]), rb = range(s.ids[1]), rsum = range(i), rny = range(next);
        if (rny.overlaps(ra) || rny.overlaps(rb)) return false;
        if (need_sum && (rny.overlaps(rsum) || rsum.overlaps(ra) || rsum.overlaps(rb)))
            return false;

        ReduceArgs r{};
        r.x = address(s.ids[0]);
        r.b_in = address(s.ids[1]);
        r.sum_out = need_sum ? address(i) : 0;
        r.w = param(ns.weight.data);
        r.b = param(ns.bias.data);
        r.y = address(next);
        r.rows = u32(y.count / n);
        r.n = u32(n);
        r.xtype = a.type;
        r.btype = b.type;
        r.sum_type = y.type;
        r.ytype = ny.type;
        r.op = ns.op == LAYERNORM ? R_LAYER : R_RMS;
        r.divide = y.type == F32;
        r.eps = ns.eps;
        r.nf = float(n);
        std::vector<Range> writes{rny};
        if (need_sum) writes.push_back(rsum);
        emit("k_reduce", r, MTLSizeMake(r.rows, 1, 1), MTLSizeMake(256, 1, 1), {ra, rb},
             std::move(writes));
        skipped[next] = true;
        return true;
    }

    void elementwise(const step &s, size_t i, const uint16_t *table) {
        const tensor &y = p->values[i].t;
        if (!y.count) return;
        if (s.n == 2 && s.op == MUL && try_fuse_rope(i)) return;
        if (s.n == 2 && s.op == ADD && try_fuse_add_norm(s, i)) return;
        const tensor &x = p->values[s.ids[0]].t;
        if (s.n == 1) {
            UnaryArgs a{};
            a.x = address(s.ids[0]);
            a.y = address(i);
            a.count = u32(y.count);
            a.xtype = x.type;
            a.ytype = y.type;
            if (table) {
                a.op = U_LUT;
                a.lut = param(table);
            } else {
                a.op = s.op == NEG ? uint32_t(U_NEG) : uint32_t(s.op - RELU);
            }
            emit_flat("k_unary", a, y.count, {range(s.ids[0])}, {range(i)});
            return;
        }
        const tensor &b = p->values[s.ids[1]].t;
        BinaryArgs a{};
        a.a = address(s.ids[0]);
        a.b = address(s.ids[1]);
        a.y = address(i);
        a.count = u32(y.count);
        a.atype = x.type;
        a.btype = b.type;
        a.ytype = y.type;
        a.op = s.op == ADD ? B_ADD : s.op == MUL ? B_MUL : B_LE;
        a.aflat = x.count == y.count;
        a.bflat = b.count == y.count;
        size_t d[8], sa[8], sb[8];
        for (size_t j = 0; j < y.rank; j++) {
            d[j] = y.dim[j];
            auto stride = [&](const tensor &t) -> size_t {
                size_t lead = y.rank - t.rank;
                if (j < lead || t.dim[j - lead] == 1) return 0;
                return velta_inner_stride(&t, j - lead);
            };
            sa[j] = stride(x);
            sb[j] = stride(b);
        }
        size_t rank = coalesce(y.rank, d, sa, sb);
        a.rank = uint32_t(rank);
        for (size_t j = 0; j < rank; j++) {
            a.dim[j] = u32(d[j]);
            a.as[j] = u32(sa[j]);
            a.bs[j] = u32(sb[j]);
        }
        emit_flat("k_binary", a, y.count, {range(s.ids[0]), range(s.ids[1])}, {range(i)});
    }

    void projection(const step &s, size_t i) {
        const tensor &y = p->values[i].t, &x = p->values[s.ids[0]].t, &w = s.weight;
        if (!y.count) return;
        GemmArgs a{};
        a.x = address(s.ids[0]);
        a.w = param(w.data);
        a.scale = param(w.scale);
        a.qscale = param(w.q4_scale);
        a.bias = param(s.bias.data);
        a.y = address(i);
        a.xtype = x.type;
        a.wtype = w.type;
        a.ytype = y.type;
        size_t groups = 1;
        if (s.op == LINEAR) {
            a.N = u32(w.dim[0]);
            a.K = u32(w.dim[1]);
            a.M = u32(y.count / w.dim[0]);
            a.ym = a.N;
            a.yn = 1;
        } else {
            groups = s.groups;
            size_t area = y.dim[2] * y.dim[3];
            a.N = u32(w.dim[0] / groups);
            a.K = u32(w.dim[1] * s.kernel[0] * s.kernel[1]);
            a.M = u32(area);
            a.ym = 1;
            a.yn = u32(area);
            a.conv = 1;
            a.H = u32(x.dim[2]);
            a.W = u32(x.dim[3]);
            a.OW = u32(y.dim[3]);
            a.kh = u32(s.kernel[0]);
            a.kw = u32(s.kernel[1]);
            a.xg = u32(w.dim[1] * x.dim[2] * x.dim[3]);
            a.sh = s.stride[0];
            a.sw = s.stride[1];
            a.ph = s.padding[0];
            a.pw = s.padding[2];
            a.wide =
                !velta_conv_fits_i32(x.dim[2], y.dim[2], s.kernel[0], s.stride[0], s.padding[0]) ||
                !velta_conv_fits_i32(x.dim[3], y.dim[3], s.kernel[1], s.stride[1], s.padding[2]);
        }

        // Fast-mode epilogue fusion: per-channel MUL/ADD (BatchNorm), flat residual ADD,
        // and unary activation (ReLU, SiLU, GELU_TANH, etc.) on contiguous single-use chains.
        size_t cur = i;
        size_t res_id = SIZE_MAX;
        Range rx = range(s.ids[0]);
        std::vector<Range> reads{rx};
        if (fast && (a.conv || a.M <= 4 || has_mma_layout)) {
            auto dest_safe = [&](size_t cand, size_t opt_res) -> bool {
                Range rc = range(cand);
                if (rc.overlaps(rx)) return false;
                if (opt_res != SIZE_MAX) {
                    Range rr = range(opt_res);
                    if (rc.overlaps(rr) &&
                        (!same_storage(cand, opt_res) ||
                         width(p->values[cand].t.type) != width(p->values[opt_res].t.type)))
                        return false;
                }
                return true;
            };
            while (is_single_use(cur)) {
                size_t next = next_active(cur);
                if (next >= p->count) break;
                const step &ns = p->steps[next - p->inputs];
                bool fused = false;
                if (ns.op == MUL &&
                    !(a.ep_flags & (EP_SCALE | EP_BIAS | EP_RES_ADD | EP_ACT | EP_RELU)) &&
                    (ns.ids[0] == cur || ns.ids[1] == cur)) {
                    size_t other = (ns.ids[0] == cur) ? ns.ids[1] : ns.ids[0];
                    if (other < next &&
                        is_per_channel(p->values[other].t, p->values[cur].t, a.conv != 0) &&
                        dest_safe(next, res_id)) {
                        a.ep_flags |= EP_SCALE;
                        a.ep_scale = address(other);
                        a.ep_scale_type = p->values[other].t.type;
                        fused = true;
                    }
                } else if (ns.op == ADD && !(a.ep_flags & (EP_RES_ADD | EP_ACT | EP_RELU)) &&
                           (ns.ids[0] == cur || ns.ids[1] == cur)) {
                    size_t other = (ns.ids[0] == cur) ? ns.ids[1] : ns.ids[0];
                    if (other < next && !(a.ep_flags & EP_BIAS) &&
                        is_per_channel(p->values[other].t, p->values[cur].t, a.conv != 0) &&
                        dest_safe(next, res_id)) {
                        a.ep_flags |= EP_BIAS;
                        a.ep_bias = address(other);
                        a.ep_bias_type = p->values[other].t.type;
                        fused = true;
                    } else if (other < i &&
                               p->values[other].t.count == p->values[cur].t.count &&
                               p->values[next].t.count == p->values[cur].t.count &&
                               dest_safe(next, other)) {
                        a.ep_flags |= EP_RES_ADD;
                        a.ep_res = address(other);
                        a.ep_res_type = p->values[other].t.type;
                        res_id = other;
                        reads.push_back(range(other));
                        fused = true;
                    }
                } else if (ns.op >= RELU && ns.op <= GELU_TANH &&
                           !(a.ep_flags & (EP_ACT | EP_RELU)) && ns.ids[0] == cur &&
                           dest_safe(next, res_id)) {
                    if (ns.op == RELU) {
                        a.ep_flags |= EP_RELU;
                    } else {
                        a.ep_flags |= EP_ACT;
                        a.ep_act_op = ns.op - RELU;
                        if (p->arithmetic && ns.op != RELU6) {
                            a.ep_flags |= EP_ACT_LUT;
                            a.ep_lut = param(lut_fn(ns.op));
                        }
                    }
                    fused = true;
                }
                if (!fused) break;
                skipped[next] = true;
                cur = next;
            }
            if (cur != i) {
                if (p->arithmetic) a.ep_flags |= EP_BF16;
                a.y = address(cur);
                a.ytype = p->values[cur].t.type;
            }
        }

        Range out = range(cur);
        bool small = a.M <= 4;
        if (small && fast && !a.conv) {
            MTLSize grid = MTLSizeMake((a.N + 3) / 4, 1, 1);
            emit("k_gemv", a, grid, MTLSizeMake(128, 1, 1), std::move(reads), {out});
            return;
        }
        if (small) {
            MTLSize grid = MTLSizeMake((a.M + 3) / 4, (a.N + 127) / 128, groups);
            emit("k_gemm_4x128", a, grid, MTLSizeMake(128, 1, 1), std::move(reads), {out});
            return;
        }
        if (!fast || (!a.conv && !has_mma_layout)) {
            MTLSize grid = MTLSizeMake((a.M + 63) / 64, (a.N + 63) / 64, groups);
            emit("k_gemm_64", a, grid, MTLSizeMake(256, 1, 1), std::move(reads), {out});
            return;
        }
        bool use_bf = has_bfloat && a.xtype != T_F32 && a.wtype != T_F32;
        if (a.conv) {
            MTLSize grid = MTLSizeMake((a.M + 63) / 64, (a.N + 63) / 64, groups);
            emit(use_bf ? "k_mma_conv_bf" : "k_mma_conv_f32", a, grid, MTLSizeMake(128, 1, 1),
                 std::move(reads), {out});
            return;
        }
        bool q4 = w.type == Q4;
        bool has_ep = a.ep_flags != 0;
        size_t g64 = size_t((a.M + 63) / 64) * size_t((a.N + 63) / 64);
        if (g64 < 32) {
            MTLSize grid = MTLSizeMake((a.M + 63) / 64, (a.N + 31) / 32, 1);
            const char *kname =
                q4 ? (has_ep ? (use_bf ? "k_mma_lin64x32_q4_ep_bf" : "k_mma_lin64x32_q4_ep_f32")
                             : (use_bf ? "k_mma_lin64x32_q4_bf" : "k_mma_lin64x32_q4_f32"))
                   : (has_ep ? (use_bf ? "k_mma_lin64x32_ep_bf" : "k_mma_lin64x32_ep_f32")
                             : (use_bf ? "k_mma_lin64x32_bf" : "k_mma_lin64x32_f32"));
            emit(kname, a, grid, MTLSizeMake(128, 1, 1), std::move(reads), {out});
        } else {
            MTLSize grid = MTLSizeMake((a.M + 63) / 64, (a.N + 63) / 64, 1);
            const char *kname =
                q4 ? (has_ep ? (use_bf ? "k_mma_lin_q4_ep_bf" : "k_mma_lin_q4_ep_f32")
                             : (use_bf ? "k_mma_lin_q4_bf" : "k_mma_lin_q4_f32"))
                   : (has_ep ? (use_bf ? "k_mma_lin_ep_bf" : "k_mma_lin_ep_f32")
                             : (use_bf ? "k_mma_lin_bf" : "k_mma_lin_f32"));
            emit(kname, a, grid, MTLSizeMake(q4 ? 256 : 128, 1, 1), std::move(reads), {out});
        }
    }

    void window(const step &s, size_t i) {
        const tensor &y = p->values[i].t, &x = p->values[s.ids[0]].t;
        WindowArgs a{};
        a.x = address(s.ids[0]);
        a.w = param(s.weight.data);
        a.scale = param(s.weight.scale);
        a.bias = param(s.bias.data);
        a.y = address(i);
        a.count = u32(y.count);
        a.H = u32(x.dim[2]);
        a.W = u32(x.dim[3]);
        a.OH = u32(y.dim[2]);
        a.OW = u32(y.dim[3]);
        a.kh = u32(s.kernel[0]);
        a.kw = u32(s.kernel[1]);
        a.sh = s.stride[0];
        a.sw = s.stride[1];
        a.ph = s.padding[0];
        a.pw = s.padding[2];
        a.pool = s.op == POOL;
        a.xtype = x.type;
        a.wtype = s.weight.type;
        a.ytype = y.type;
        a.wide =
            !velta_conv_fits_i32(x.dim[2], y.dim[2], s.kernel[0], s.stride[0], s.padding[0]) ||
            !velta_conv_fits_i32(x.dim[3], y.dim[3], s.kernel[1], s.stride[1], s.padding[2]);
        emit_flat("k_window", a, y.count, {range(s.ids[0])}, {range(i)});
    }

    void reduce(const step &s, size_t i) {
        const tensor &x = p->values[s.ids[0]].t, &y = p->values[i].t;
        bool avg = s.op == GLOBAL_AVG;
        size_t n = avg ? x.dim[2] * x.dim[3] : x.dim[x.rank - 1];
        if (!x.count || !n) return;
        ReduceArgs a{};
        a.x = address(s.ids[0]);
        a.w = param(s.weight.data);
        a.b = param(s.bias.data);
        a.y = address(i);
        a.rows = u32(x.count / n);
        a.n = u32(n);
        a.xtype = x.type;
        a.ytype = y.type;
        a.op = avg ? R_AVG : s.op == LAYERNORM ? R_LAYER : R_RMS;
        a.divide = x.type == F32;
        a.eps = s.eps;
        a.nf = float(n);
        size_t groups = fast ? size_t(a.rows) : size_t((a.rows + 7) / 8);
        emit("k_reduce", a, MTLSizeMake(groups, 1, 1), MTLSizeMake(256, 1, 1),
             {range(s.ids[0])}, {range(i)});
    }

    uint32_t flash_bc(const step &s) const {
        const tensor &q = p->values[s.ids[0]].t, &k = p->values[s.ids[1]].t,
                     &v = p->values[s.ids[2]].t;
        bool use_bf = has_bfloat && q.type != F32 && k.type != F32 && v.type != F32;
        return (q.dim[3] <= 64 && v.dim[3] <= 64) ? (use_bf ? 32u : 16u) : (use_bf ? 16u : 8u);
    }

    bool use_flash(const step &s, size_t i) const {
        if (!fast || !has_mma_layout) return false;
        const tensor &q = p->values[s.ids[0]].t, &k = p->values[s.ids[1]].t,
                     &v = p->values[s.ids[2]].t, &y = p->values[i].t;
        if (q.dim[2] == 0 || k.dim[2] == 0 || q.dim[3] > 128 || v.dim[3] > 128) return false;
        // When a BF16 program returns raw fp32 attention outputs directly (RETURN)
        // across multiple KV tiles (S > BC), the reference BF16 exp LUT introduces up
        // to 0.4% quantization noise that differs from online-softmax rescaling beyond rtol=1e-3.
        if (p->arithmetic && y.type == RETURN && k.dim[2] > flash_bc(s)) return false;
        return true;
    }

    void attention(const step &s, size_t i, const uint16_t *table) {
        const tensor &q = p->values[s.ids[0]].t, &k = p->values[s.ids[1]].t,
                     &v = p->values[s.ids[2]].t, &y = p->values[i].t;
        AttnArgs a{};
        a.q = address(s.ids[0]);
        a.k = address(s.ids[1]);
        a.v = address(s.ids[2]);
        a.y = address(i);
        a.lut = param(table);
        a.H = u32(q.dim[1]);
        a.T = u32(q.dim[2]);
        a.D = u32(q.dim[3]);
        a.S = u32(k.dim[2]);
        a.DV = u32(v.dim[3]);
        a.groups = u32(s.groups);
        a.qtype = q.type;
        a.ktype = k.type;
        a.vtype = v.type;
        a.ytype = y.type;
        a.causal = s.causal;
        a.scale = s.scale;
        std::vector<Range> reads{range(s.ids[0]), range(s.ids[1]), range(s.ids[2])};
        if (s.n == 4) {
            const tensor &mask = p->values[s.ids[3]].t;
            a.mask = address(s.ids[3]);
            a.has_mask = 1;
            size_t mh, mt, ms;
            velta_mask_strides_4d(&mask, &mh, &mt, &ms);
            a.mh = u32(mh);
            a.mt = u32(mt);
            a.ms = u32(ms);
            reads.push_back(range(s.ids[3]));
        }

        // Fuse trailing Permute(0, 2, 1, 3) into attention writeback in fast mode.
        size_t out_id = i;
        if (fast && is_single_use(i)) {
            size_t next = next_active(i);
            if (next < p->count) {
                const step &ns = p->steps[next - p->inputs];
                if (ns.op == PERMUTE && ns.ids[0] == i && p->values[next].t.rank == 4 &&
                    ns.axes[0] == 0 && ns.axes[1] == 2 && ns.axes[2] == 1 && ns.axes[3] == 3) {
                    Range rnext = range(next);
                    bool safe = true;
                    for (const Range &r : reads)
                        if (rnext.overlaps(r)) safe = false;
                    if (safe) {
                        a.perm_out = 1;
                        a.y = address(next);
                        a.ytype = p->values[next].t.type;
                        out_id = next;
                        skipped[next] = true;
                    }
                }
            }
        }

        if (use_flash(s, i)) {
            bool use_bf = has_bfloat && q.type != F32 && k.type != F32 && v.type != F32;
            const char *kname = (a.D <= 64 && a.DV <= 64)
                                    ? (use_bf ? "k_flash_bf_64" : "k_flash_f32_64")
                                    : (use_bf ? "k_flash_bf_128" : "k_flash_f32_128");
            size_t groups = size_t(a.H) * size_t((a.T + 31) / 32);
            emit(kname, a, MTLSizeMake(groups, 1, 1), MTLSizeMake(128, 1, 1), std::move(reads),
                 {range(out_id)});
            return;
        }

        size_t rows = q.dim[1] * q.dim[2], tile = 16;
        while (tile > 1 && (tile * k.dim[2] > ATT_TG || tile / 2 >= q.dim[2])) tile /= 2;
        a.R = uint32_t(tile);
        std::vector<Range> writes{range(out_id)};
        if (k.dim[2] > ATT_TG) {
            a.scratch = work.gpuAddress + scratch;
            writes.push_back({scratch, scratch + rows * k.dim[2] * sizeof(float)});
        }
        size_t groups = q.dim[1] * ((q.dim[2] + tile - 1) / tile);
        emit("k_attention", a, MTLSizeMake(groups, 1, 1), MTLSizeMake(256, 1, 1),
             std::move(reads), std::move(writes));
    }

    // ---- build ----

    void build(const velta_program &prog, velta_mode mode, velta_lut_fn lut) {
        p = &prog;
        fast = mode == VELTA_MODE_FAST;
        lut_fn = lut;
        device = shared().get_device();
        has_bfloat = shared().has_bfloat();
        queue = [device newCommandQueue];
        if (!queue) fail("cannot create command queue");
        has_mma_layout = fast && shared().has_mma_layout(queue);
        for (size_t i = 0; i < p->count; i++) {
            const tensor &t = p->values[i].t;
            u32(t.count);
            if (i >= p->inputs) {
                const step &s = p->steps[i - p->inputs];
                u32(s.weight.count);
            }
        }
        upload(lut);

        uses.assign(p->count, 0);
        skipped.assign(p->count, false);
        for (size_t i = p->inputs; i < p->count; i++) {
            const step &s = p->steps[i - p->inputs];
            if (s.op == PARAM) continue;
            for (size_t j = 0; j < s.n; j++) uses[s.ids[j]]++;
        }

        size_t need = 0;
        for (size_t i = p->inputs; i < p->count; i++) {
            const step &s = p->steps[i - p->inputs];
            if (s.op == UPDATE) {
                const tensor &y = p->values[i].t, &src = p->values[s.ids[2]].t;
                size_t seen = (y.dim[s.axis] * sizeof(uint32_t) + 255) & ~size_t(255);
                bool alias = src.count && same_storage(s.ids[2], i);
                need = std::max(need, seen + (alias ? src.count * width(src.type) : 0));
            } else if (s.op == ATTENTION && !use_flash(s, i)) {
                const tensor &q = p->values[s.ids[0]].t, &k = p->values[s.ids[1]].t;
                if (k.dim[2] > ATT_TG)
                    need = std::max(need, q.dim[1] * q.dim[2] * k.dim[2] * sizeof(float));
            }
        }
        arena = (p->arena + 255) & ~size_t(255);
        scratch = arena;
        status = scratch + ((need + 255) & ~size_t(255));
        size_t total = status + 256;
        if (total > device.maxBufferLength) fail("program exceeds the Metal buffer limit");
        work = [device newBufferWithLength:total
                                   options:MTLResourceStorageModeShared |
                                           MTLResourceHazardTrackingModeUntracked];
        if (!work) fail("cannot allocate working memory");
        memset(work.contents, 0, total);

        for (size_t i = 0; i < p->inputs; i++) {
            const tensor &t = p->values[i].t;
            inputs.push_back({p->values[i].offset, t.count * width(t.type), t.count, t.type,
                              nullptr});
        }
        for (size_t j = 0; j < p->outputs; j++) {
            const value &v = p->values[p->results[j]];
            outputs.push_back(
                {v.offset, v.t.count * width(v.t.type), v.t.count, v.t.type, v.t.data});
        }

        for (size_t i = p->inputs; i < p->count; i++) {
            if (skipped[i]) continue;
            const step &s = p->steps[i - p->inputs];
            if (s.op == PARAM || (s.op == RESHAPE && p->values[i].root != i)) continue;
            const uint16_t *table = nullptr;
            if (p->arithmetic && velta_op_has_bf16_lut(s.op))
                table = lut(s.op);
            switch (s.op) {
            case RESHAPE:
            case PERMUTE:
            case SLICE:
            case CONCAT:
                movement(s, i);
                break;
            case GATHER:
                gather(s, i);
                break;
            case UPDATE:
                update(s, i);
                break;
            case LINEAR:
            case CONV:
                projection(s, i);
                break;
            case DEPTHWISE:
            case POOL:
                window(s, i);
                break;
            case GLOBAL_AVG:
            case LAYERNORM:
            case RMSNORM:
                reduce(s, i);
                break;
            case ATTENTION:
                attention(s, i, table);
                break;
            default:
                elementwise(s, i, table);
                break;
            }
        }
    }

    // ---- run ----

    int run(const void *const *xs, void *const *ys, char *err, size_t cap) {
        auto *base = static_cast<uint8_t *>(work.contents);
        for (size_t i = 0; i < inputs.size(); i++) {
            const Port &in = inputs[i];
            if (!in.count) continue;
            if (in.type == BF16)
                velta_encode_bytes(xs[i], reinterpret_cast<uint16_t *>(base + in.offset), in.count);
            else
                memcpy(base + in.offset, xs[i], in.bytes);
        }
        auto *st = reinterpret_cast<Status *>(base + status);
        st->error = 0;
        st->step = 0;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
            if (!cb) {
                if (err && cap) snprintf(err, cap, "Metal: cannot create a command buffer");
                return -1;
            }
            id<MTLComputeCommandEncoder> enc =
                [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) {
                if (err && cap) snprintf(err, cap, "Metal: cannot create a compute encoder");
                return -1;
            }
            [enc useResource:work usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [enc useResource:params usage:MTLResourceUsageRead];
            id<MTLComputePipelineState> current = nil;
            for (const Dispatch &d : dispatches) {
                if (d.barrier) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (d.pipe != current) {
                    [enc setComputePipelineState:d.pipe];
                    current = d.pipe;
                }
                [enc setBytes:d.args length:d.size atIndex:0];
                [enc dispatchThreadgroups:d.groups threadsPerThreadgroup:d.threads];
            }
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                NSError *error = cb.error;
                if (err && cap)
                    snprintf(err, cap, "Metal: %s",
                             error ? error.localizedDescription.UTF8String
                                   : "command buffer failed");
                return -1;
            }
        }
        if (st->error) {
            if (err && cap)
                snprintf(err, cap, "step %u %s", st->step, velta_status_error(int(st->error)));
            return -1;
        }
        for (size_t j = 0; j < outputs.size(); j++) {
            const Port &out = outputs[j];
            if (!out.count) continue;
            const uint8_t *src = out.host ? static_cast<const uint8_t *>(out.host)
                                          : base + out.offset;
            if (out.type == BF16)
                velta_decode_bytes(reinterpret_cast<const uint16_t *>(src), ys[j], out.count);
            else if (out.type == RETURN)
                velta_canonicalize_f32_bytes(src, ys[j], out.count);
            else
                memcpy(ys[j], src, out.bytes);
        }
        return 0;
    }
};

void *create(const velta_program *p, velta_mode mode, velta_lut_fn lut, char *err, size_t cap) {
    @autoreleasepool {
        Context *c = nullptr;
        try {
            c = new Context;
            c->build(*p, mode, lut);
            return c;
        } catch (const Failure &f) {
            if (err && cap) snprintf(err, cap, "Metal: %s", f.message.c_str());
        } catch (...) {
            if (err && cap) snprintf(err, cap, "Metal: cannot allocate execution context");
        }
        delete c;
        return nullptr;
    }
}

int run(void *state, const void *const *xs, void *const *ys, char *err, size_t cap) {
    return static_cast<Context *>(state)->run(xs, ys, err, cap);
}

void destroy(void *state) {
    @autoreleasepool {
        delete static_cast<Context *>(state);
    }
}
} // namespace

extern "C" __attribute__((visibility("default")))
const velta_backend velta_backend_init = {
    sizeof(velta_backend), VELTA_BACKEND_ABI, VELTA_DEVICE_METAL, create, run, destroy};
