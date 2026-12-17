#include "device.cuh"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) throw result;
}

int fail(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "CUDA: %s", msg);
    return -1;
}

struct Buffer {
    size_t offset, bytes, count;
    storage type;
};

struct CopySpan {
    const uint8_t *src;
    uint8_t *dst;
    size_t bytes;
};

__global__ void copy_spans(const CopySpan *__restrict__ spans, int n_spans) {
    int s = blockIdx.y;
    if (s >= n_spans) return;
    CopySpan sp = spans[s];
    size_t n16 = sp.bytes >> 4;
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if ((((uintptr_t)sp.src & 15) == 0) && (((uintptr_t)sp.dst & 15) == 0)) {
        const uint4 *s4 = reinterpret_cast<const uint4 *>(sp.src);
        uint4 *d4 = reinterpret_cast<uint4 *>(sp.dst);
        for (size_t k = i; k < n16; k += size_t(gridDim.x) * blockDim.x) d4[k] = s4[k];
        for (size_t k = (n16 << 4) + i; k < sp.bytes; k += size_t(gridDim.x) * blockDim.x)
            sp.dst[k] = sp.src[k];
    } else {
        for (size_t k = i; k < sp.bytes; k += size_t(gridDim.x) * blockDim.x) sp.dst[k] = sp.src[k];
    }
}

struct Range {
    size_t start, stop;
    bool overlaps(const Range &o) const { return start < o.stop && o.start < stop; }
};

struct StreamGuard {
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> events;
    ~StreamGuard() {
        for (cudaEvent_t e : events) cudaEventDestroy(e);
        for (cudaStream_t s : streams) cudaStreamDestroy(s);
    }
};

struct ExecUnit {
    enum Kind { Single, FusedPermRope, FusedSiluMul, FusedAddNorm, FusedAttnPerm } kind = Single;
    size_t step_idx = 0; // primary step index in steps[]
    size_t out_id = 0;
    size_t out2_id = 0;  // secondary output (e.g. norm_out for FusedAddNorm)
    size_t in_ids[3]{};
    int n_in = 0;
    EpilogueOp ep_op = EP_NONE;
    const uint16_t *ep_lut = nullptr;
    size_t bn_scale_id = SIZE_MAX;
    size_t bn_bias_id = SIZE_MAX;
};

struct Context {
    cudaStream_t stream{};
    cudaGraphExec_t graph{};
    uint8_t *host{}, *io{}, *arena{};
    CopySpan *out_spans{};
    size_t in_bytes{};  // contiguous arena prefix copied H2D directly from host
    size_t split{};     // host offset of Status + outputs (in io, Status starts at 0)
    size_t out_total{}; // bytes of Status + outputs in io and host
    std::vector<Buffer> inputs, outputs;
    std::unordered_map<const void *, void *> params;

    ~Context() {
        if (stream) cudaStreamSynchronize(stream);
        if (graph) cudaGraphExecDestroy(graph);
        if (stream) cudaStreamDestroy(stream);
        for (auto &p : params) cudaFree(p.second);
        if (out_spans) cudaFree(out_spans);
        if (arena) cudaFree(arena);
        if (io) cudaFree(io);
        if (host) cudaFreeHost(host);
    }

    void *upload(const void *src, size_t bytes) {
        if (!bytes || !src) return nullptr;
        void *&ptr = params[src];
        if (!ptr) {
            check(cudaMalloc(&ptr, bytes));
            check(cudaMemcpyAsync(ptr, src, bytes, cudaMemcpyHostToDevice, stream));
        }
        return ptr;
    }

    void upload(tensor &t) {
        if (t.type == Q4) {
            size_t code_bytes = t.dim[0] * q4_stride(t.dim[1]);
            size_t scale_bytes = t.dim[0] * q4_groups(t.dim[1]) * sizeof(uint16_t);
            t.data = upload(t.data, code_bytes);
            if (t.q4_scale)
                t.q4_scale = static_cast<const uint16_t *>(upload(t.q4_scale, scale_bytes));
            return;
        }
        t.data = upload(t.data, t.count * width(t.type));
        if (t.scale) t.scale = static_cast<float *>(upload(t.scale, t.dim[0] * sizeof(float)));
    }

    void build(const velta_program &p, velta_mode mode, velta_lut_fn lut) {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

        std::vector<tensor> values(p.count);
        std::vector<step> steps(p.steps, p.steps + (p.count - p.inputs));
        const uint16_t *tables[OP_COUNT]{};
        // Use the same dispatch decision for allocation, fusion and scheduling.
        auto flash = [&](const step &s) {
            return mode == VELTA_MODE_FAST && s.op == ATTENTION &&
                   can_flash(p.values[s.ids[0]].t, p.values[s.ids[1]].t, p.values[s.ids[2]].t,
                             tables[ATTENTION]);
        };
        size_t shared_scratch = p.workspace;
        size_t splitk_scratch = 0;
        for (size_t i = 0; i < steps.size(); i++) {
            step &s = steps[i];
            upload(s.weight);
            upload(s.bias);
            if (p.arithmetic && !tables[s.op] && velta_op_has_bf16_lut(s.op))
                tables[s.op] = static_cast<uint16_t *>(upload(lut(s.op), 65536 * sizeof(uint16_t)));
            if (s.op == ATTENTION && !flash(s)) {
                const auto &q = p.values[s.ids[0]].t, &k = p.values[s.ids[1]].t;
                size_t rows = q.dim[1] * q.dim[2];
                if (rows > INT32_MAX) throw cudaErrorInvalidConfiguration;
                shared_scratch = std::max(shared_scratch, rows * (k.dim[2] + 1) * sizeof(float));
            }
            if (s.op == ATTENTION && flash(s)) {
                const auto &q = p.values[s.ids[0]].t, &kt = p.values[s.ids[1]].t,
                           &v = p.values[s.ids[2]].t;
                int sk = flash_splitk_count(q.dim[1], q.dim[2], kt.dim[2]);
                if (sk > 1) {
                    size_t dv_pad = (v.dim[3] + 15) & ~size_t(15);
                    size_t need = size_t(sk) * q.dim[1] * q.dim[2] * (dv_pad + 2) * sizeof(float);
                    splitk_scratch = std::max(splitk_scratch, need);
                }
            }
            if (mode == VELTA_MODE_FAST && (s.op == LINEAR || s.op == CONV)) {
                size_t out_n = p.values[p.inputs + i].t.count;
                if (out_n > 0 && out_n <= 524288) {
                    size_t max_sk = out_n <= 131072 ? 6 : 4;
                    splitk_scratch = std::max(splitk_scratch, out_n * max_sk * sizeof(float));
                }
            }
        }
        shared_scratch = (shared_scratch + 15) & ~size_t(15);
        splitk_scratch = (splitk_scratch + 15) & ~size_t(15);

        // Build list of active step indices (skip PARAM and view RESHAPE).
        std::vector<size_t> active;
        active.reserve(steps.size());
        for (size_t i = 0; i < steps.size(); i++) {
            size_t id = p.inputs + i;
            if (steps[i].op == PARAM || (steps[i].op == RESHAPE && p.values[id].root != id))
                continue;
            active.push_back(i);
        }

        // A view is a consumer even though it launches no kernel. Counting its
        // edge also protects chains of views ending in a read or a program result.
        std::vector<size_t> use_count(p.count);
        for (const step &s : steps)
            for (size_t j = 0; j < s.n; j++) use_count[s.ids[j]]++;
        for (size_t j = 0; j < p.outputs; j++) use_count[p.results[j]]++;

        // Captured inputs must remain live through the fused launch.
        std::vector<size_t> eff_end(p.count);
        for (size_t i = 0; i < p.count; i++) eff_end[i] = p.values[i].end;
        std::vector<bool> dead_val(p.count, false);
        auto extend_life = [&](size_t id, size_t until) {
            size_t r = p.values[id].root;
            if (eff_end[r] < until) eff_end[r] = until;
        };

        // Peephole fusion pass (100% bit-exact in both exact and fast modes):
        // 1. Permute(0,2,1,3) + RoPE (8 active steps -> 1 kernel)
        // 2. ADD + RMSNORM/LAYERNORM (dual output -> 1 kernel)
        // 3. ATTENTION + PERMUTE(0,2,1,3) -> 1 kernel
        // 4. SwiGLU: SILU(gate) + MUL(..., up) -> 1 kernel
        std::vector<ExecUnit> units;
        units.reserve(active.size());
        std::unordered_map<size_t, std::pair<size_t, size_t>> silu_fusions;

        for (size_t k = 0; k < active.size(); k++) {
            // 1. 8-step Permute(0,2,1,3) + RoPE pattern
            if (k + 7 < active.size()) {
                size_t si[8];
                size_t id[8];
                for (int j = 0; j < 8; j++) {
                    si[j] = active[k + j];
                    id[j] = p.inputs + si[j];
                }
                const step &s0 = steps[si[0]], &s1 = steps[si[1]], &s2 = steps[si[2]],
                           &s3 = steps[si[3]], &s4 = steps[si[4]], &s5 = steps[si[5]],
                           &s6 = steps[si[6]], &s7 = steps[si[7]];
                if (s0.op == PERMUTE && s1.op == MUL && s2.op == SLICE && s3.op == NEG &&
                    s4.op == SLICE && s5.op == CONCAT && s6.op == MUL && s7.op == ADD &&
                    s5.n == 2 && !silu_fusions.count(k + 1) && !silu_fusions.count(k + 6)) {
                    const size_t x_id = s0.ids[0];
                    const tensor &x = p.values[x_id].t;
                    const size_t t = x.dim[1], h = x.dim[2], d = x.dim[3], half = d / 2;
                    auto shape = [&](size_t j, size_t width) {
                        const tensor &a = p.values[id[j]].t;
                        bool ok_type = (j == 7) ? is_bf16_backed(a.type) : (a.type == BF16);
                        return ok_type && a.rank == 4 && a.dim[0] == 1 && a.dim[1] == h &&
                               a.dim[2] == t && a.dim[3] == width;
                    };
                    auto factor = [&](const step &mul, size_t operand) {
                        size_t other = mul.ids[mul.ids[0] == operand ? 1 : 0];
                        if (mul.ids[0] != operand && mul.ids[1] != operand) return SIZE_MAX;
                        // The kernel indexes both tables by (token, channel) only.
                        const tensor &a = p.values[other].t;
                        if (!is_bf16_backed(a.type) || a.rank < 2 || a.rank > 4 ||
                            a.dim[a.rank - 2] != t || a.dim[a.rank - 1] != d ||
                            a.count != t * d)
                            return SIZE_MAX;
                        return other;
                    };
                    size_t cos_id = factor(s1, id[0]), sin_id = factor(s6, id[5]);
                    bool ok = is_bf16_backed(x.type) && x.rank == 4 && x.dim[0] == 1 &&
                              x.count && x.count <= INT32_MAX && !(d & 1) &&
                              s0.axes[0] == 0 && s0.axes[1] == 2 && s0.axes[2] == 1 &&
                              s0.axes[3] == 3 && cos_id != SIZE_MAX && sin_id != SIZE_MAX &&
                              s2.ids[0] == id[0] && s2.axis == 3 && s2.start == half &&
                              s3.ids[0] == id[2] && s4.ids[0] == id[0] && s4.axis == 3 &&
                              s4.start == 0 && s5.axis == 3 && s5.ids[0] == id[3] &&
                              s5.ids[1] == id[4] &&
                              ((s7.ids[0] == id[1] && s7.ids[1] == id[6]) ||
                               (s7.ids[0] == id[6] && s7.ids[1] == id[1]));
                    for (int j = 0; j < 8 && ok; j++) {
                        // NEG, MUL and ADD may reuse internal storage. No write
                        // may alias a captured input, including a table view.
                        size_t root = p.values[id[j]].root;
                        ok = shape(j, j >= 2 && j <= 4 ? half : d) &&
                             (j == 7 || use_count[id[j]] == (j == 0 ? 3u : 1u)) &&
                             root != p.values[x_id].root && root != p.values[cos_id].root &&
                             root != p.values[sin_id].root;
                    }
                    if (ok) {
                        ExecUnit u;
                        u.kind = ExecUnit::FusedPermRope;
                        u.step_idx = si[7];
                        u.out_id = id[7];
                        u.in_ids[0] = x_id;
                        u.in_ids[1] = cos_id;
                        u.in_ids[2] = sin_id;
                        u.n_in = 3;
                        units.push_back(u);
                        for (size_t input : u.in_ids) extend_life(input, id[7]);
                        for (int j = 0; j < 7; j++) dead_val[id[j]] = true;
                        k += 7;
                        continue;
                    }
                }
            }

            // 2. ACT FrozenBatchNorm2d: CONV -> MUL(1,C,1,1) -> ADD(1,C,1,1) [-> RELU/RELU6]
            if (k + 2 < active.size()) {
                size_t si0 = active[k], si1 = active[k + 1], si2 = active[k + 2];
                size_t id0 = p.inputs + si0, id1 = p.inputs + si1, id2 = p.inputs + si2;
                const step &s0 = steps[si0], &s1 = steps[si1], &s2 = steps[si2];
                if (s0.op == CONV && s1.op == MUL && s2.op == ADD && !silu_fusions.count(k + 1) &&
                    !p.values[id0].output && use_count[id0] == 1 && p.values[id0].t.type == BF16 &&
                    !p.values[id1].output && use_count[id1] == 1 && p.values[id1].t.type == BF16 &&
                    p.values[id0].t.rank == 4 && p.values[id0].t.dim[0] == 1 &&
                    p.values[id0].t.count > 0 && is_bf16_backed(p.values[id2].t.type)) {
                    size_t c_dim = p.values[id0].t.dim[1];
                    auto is_ch_vec = [&](size_t tid) {
                        const tensor &t = p.values[tid].t;
                        return t.type == BF16 && t.count == c_dim &&
                               ((t.rank == 4 && t.dim[0] == 1 && t.dim[1] == c_dim &&
                                 t.dim[2] == 1 && t.dim[3] == 1) ||
                                (t.rank == 3 && t.dim[0] == c_dim && t.dim[1] == 1 &&
                                 t.dim[2] == 1));
                    };
                    size_t scale_id = (s1.ids[0] == id0)   ? s1.ids[1]
                                      : (s1.ids[1] == id0) ? s1.ids[0]
                                                           : SIZE_MAX;
                    size_t bias_id = (s2.ids[0] == id1)   ? s2.ids[1]
                                     : (s2.ids[1] == id1) ? s2.ids[0]
                                                          : SIZE_MAX;
                    if (scale_id != SIZE_MAX && scale_id != id0 && bias_id != SIZE_MAX &&
                        bias_id != id1 && is_ch_vec(scale_id) && is_ch_vec(bias_id) &&
                        p.values[id2].t.rank == 4 &&
                        !memcmp(p.values[id2].t.dim, p.values[id0].t.dim, 4 * sizeof(size_t))) {
                        size_t out_id = id2;
                        EpilogueOp ep_op = EP_NONE;
                        size_t advance = 2;
                        if (k + 3 < active.size()) {
                            size_t si3 = active[k + 3];
                            size_t id3 = p.inputs + si3;
                            const step &s3 = steps[si3];
                            if ((s3.op == RELU || s3.op == RELU6) && s3.ids[0] == id2 &&
                                !p.values[id2].output && use_count[id2] == 1 &&
                                p.values[id2].t.type == BF16 && p.values[id3].t.type == BF16 &&
                                p.values[id3].t.rank == 4 &&
                                !memcmp(p.values[id3].t.dim, p.values[id0].t.dim,
                                        4 * sizeof(size_t))) {
                                out_id = id3;
                                ep_op = (s3.op == RELU) ? EP_RELU : EP_RELU6;
                                advance = 3;
                            }
                        }
                        size_t out_root = p.values[out_id].root;
                        if (out_root != p.values[s0.ids[0]].root &&
                            out_root != p.values[scale_id].root &&
                            out_root != p.values[bias_id].root) {
                            ExecUnit u;
                            u.kind = ExecUnit::Single;
                            u.step_idx = si0;
                            u.out_id = out_id;
                            u.ep_op = ep_op;
                            u.bn_scale_id = scale_id;
                            u.bn_bias_id = bias_id;
                            units.push_back(u);
                            extend_life(s0.ids[0], out_id);
                            extend_life(scale_id, out_id);
                            extend_life(bias_id, out_id);
                            dead_val[id0] = true;
                            dead_val[id1] = true;
                            if (advance == 3) dead_val[id2] = true;
                            k += advance;
                            continue;
                        }
                    }
                }
            }

            // 3, 4 & 5. Adjacent ADD+NORM, ATTENTION+PERMUTE(0,2,1,3), or Epilogue fusion
            if (k + 1 < active.size()) {
                size_t si0 = active[k], si1 = active[k + 1];
                size_t id0 = p.inputs + si0, id1 = p.inputs + si1;
                const step &s0 = steps[si0], &s1 = steps[si1];
                // ADD+Norm emits both values, so views and other readers of the sum
                // remain valid even when plan.c marked ADD in-place on an operand.
                if (s0.op == ADD && (s1.op == RMSNORM || s1.op == LAYERNORM) && s1.ids[0] == id0) {
                    size_t a_id = s0.ids[0], b_id = s0.ids[1];
                    size_t r_a = p.values[a_id].root, r_b = p.values[b_id].root;
                    size_t r_s = p.values[id0].root, r_n = p.values[id1].root;
                    const tensor &at = p.values[a_id].t, &bt = p.values[b_id].t,
                                 &st = p.values[id0].t, &nt = p.values[id1].t;
                    if (r_n == id1 && r_n != r_s && r_n != r_a && r_n != r_b &&
                        (r_s == id0 || r_s == r_a || r_s == r_b) &&
                        is_bf16_backed(at.type) && is_bf16_backed(bt.type) &&
                        is_bf16_backed(st.type) && is_bf16_backed(nt.type) &&
                        st.count > 0 && at.count == st.count && bt.count == st.count &&
                        nt.count == st.count && nt.rank >= 1) {
                        size_t n_dim = nt.dim[nt.rank - 1];
                        size_t rows = nt.count / n_dim;
                        if (n_dim > 0 && n_dim <= 4096 && rows <= INT32_MAX) {
                            ExecUnit u;
                            u.kind = ExecUnit::FusedAddNorm;
                            u.step_idx = si1;
                            u.out_id = id0;
                            u.out2_id = id1;
                            u.in_ids[0] = a_id;
                            u.in_ids[1] = b_id;
                            u.n_in = 2;
                            units.push_back(u);
                            extend_life(a_id, id1);
                            extend_life(b_id, id1);
                            extend_life(id0, id1);
                            k++;
                            continue;
                        }
                    }
                }
                if (s0.op == ATTENTION && s1.op == PERMUTE && s1.ids[0] == id0 &&
                    tables[ATTENTION] && !p.values[id0].output && p.values[id0].end == id1 &&
                    p.values[id0].root == id0 && p.values[id1].root == id1 &&
                    use_count[id0] == 1 && s1.axes[0] == 0 && s1.axes[1] == 2 &&
                    s1.axes[2] == 1 && s1.axes[3] == 3) {
                    const tensor &q = p.values[s0.ids[0]].t, &kt = p.values[s0.ids[1]].t,
                                 &v = p.values[s0.ids[2]].t, &at = p.values[id0].t,
                                 &pt = p.values[id1].t;
                    bool mode_ok = mode == VELTA_MODE_FAST ? flash(s0) : kt.dim[2] <= 2048;
                    if (mode_ok && is_bf16_backed(q.type) && is_bf16_backed(kt.type) &&
                        is_bf16_backed(v.type) && at.type == BF16 && pt.type == BF16 &&
                        at.rank == 4 && at.dim[0] == 1 && at.count > 0) {
                        ExecUnit u;
                        u.kind = ExecUnit::FusedAttnPerm;
                        u.step_idx = si0;
                        u.out_id = id1;
                        units.push_back(u);
                        for (size_t j = 0; j < s0.n; j++) extend_life(s0.ids[j], id1);
                        dead_val[id0] = true;
                        k++;
                        continue;
                    }
                }
                EpilogueOp ep_op = s1.op == RELU        ? EP_RELU
                                   : s1.op == RELU6     ? EP_RELU6
                                   : s1.op == GELU      ? EP_GELU
                                   : s1.op == GELU_TANH ? EP_GELU_TANH
                                                        : EP_NONE;
                bool prod_ok =
                    s0.op == CONV || s0.op == DEPTHWISE || s0.op == LINEAR || s0.op == ADD;
                if (ep_op != EP_NONE && prod_ok && s1.ids[0] == id0 && !p.values[id0].output &&
                    use_count[id0] == 1 && p.values[id0].t.type == BF16 &&
                    p.values[id1].t.type == BF16 && p.values[id1].t.count > 0 &&
                    p.values[id1].t.rank == p.values[id0].t.rank &&
                    !memcmp(p.values[id1].t.dim, p.values[id0].t.dim,
                            p.values[id0].t.rank * sizeof(size_t)) &&
                    ((ep_op != EP_GELU && ep_op != EP_GELU_TANH) || tables[s1.op] != nullptr)) {
                    size_t out_root = p.values[id1].root;
                    bool alias_ok = true;
                    if (s0.op == ADD) {
                        for (size_t j = 0; j < 2; j++) {
                            if (out_root == p.values[s0.ids[j]].root &&
                                p.values[s0.ids[j]].t.count != p.values[id1].t.count)
                                alias_ok = false;
                        }
                    } else {
                        alias_ok = out_root != p.values[s0.ids[0]].root;
                    }
                    if (alias_ok) {
                        ExecUnit u;
                        u.kind = ExecUnit::Single;
                        u.step_idx = si0;
                        u.out_id = id1;
                        u.ep_op = ep_op;
                        u.ep_lut = tables[s1.op];
                        units.push_back(u);
                        for (size_t j = 0; j < s0.n; j++) extend_life(s0.ids[j], id1);
                        dead_val[id0] = true;
                        k++;
                        continue;
                    }
                }
            }

            // 4. SILU -> later MUL fusion (SwiGLU: silu(gate) * up)
            size_t si0 = active[k];
            size_t id0 = p.inputs + si0;
            if (steps[si0].op == SILU && tables[SILU] && use_count[id0] == 1 &&
                p.values[id0].t.type == BF16) {
                size_t gate_id = steps[si0].ids[0];
                size_t gate_root = p.values[gate_id].root;
                if (p.values[gate_id].t.type == BF16 &&
                    p.values[gate_id].t.count == p.values[id0].t.count) {
                    bool fused = false;
                    for (size_t k2 = k + 1; k2 < active.size() && k2 <= k + 8; k2++) {
                        size_t si2 = active[k2];
                        size_t id2 = p.inputs + si2;
                        const step &s2 = steps[si2];
                        if (s2.op == MUL && (s2.ids[0] == id0 || s2.ids[1] == id0)) {
                            size_t up_id = (s2.ids[0] == id0) ? s2.ids[1] : s2.ids[0];
                            if (up_id != id0 && p.values[up_id].t.type == BF16 &&
                                p.values[id2].t.type == BF16 &&
                                p.values[up_id].t.count == p.values[id2].t.count &&
                                p.values[gate_id].t.count == p.values[id2].t.count &&
                                silu_fusions.find(k2) == silu_fusions.end()) {
                                silu_fusions[k2] = {gate_id, up_id};
                                extend_life(gate_id, id2);
                                extend_life(up_id, id2);
                                dead_val[id0] = true;
                                fused = true;
                            }
                            break;
                        }
                        // Every active step writes its result, including in-place
                        // elementwise operations and updates through a view.
                        if (p.values[id2].root == gate_root) break;
                    }
                    if (fused) continue;
                }
            }

            auto it = silu_fusions.find(k);
            if (it != silu_fusions.end()) {
                ExecUnit u;
                u.kind = ExecUnit::FusedSiluMul;
                u.step_idx = si0;
                u.out_id = id0;
                u.in_ids[0] = it->second.first;
                u.in_ids[1] = it->second.second;
                u.n_in = 2;
                units.push_back(u);
                continue;
            }

            ExecUnit u;
            u.kind = ExecUnit::Single;
            u.step_idx = si0;
            u.out_id = id0;
            units.push_back(u);
        }

        // Eliminating a producer does not eliminate its storage if a surviving
        // value (including an in-place MUL or a returned view) still uses it.
        for (size_t i = 0; i < p.count; i++)
            if (!dead_val[i]) dead_val[p.values[i].root] = false;

        // Pack arena with 16-byte alignment using effective post-fusion lifetimes.
        // Inputs [0 .. p.inputs) are packed first and contiguously into arena[0 .. in_bytes).
        struct Span {
            size_t start, stop, end;
        };
        std::vector<Span> live;
        std::vector<size_t> offsets(p.count, 0);
        size_t arena_bytes = 0;
        in_bytes = 0;
        inputs.reserve(p.inputs);
        for (size_t i = 0; i < p.count; i++) {
            const value &v = p.values[i];
            if (dead_val[i]) {
                if (i < p.inputs) inputs.push_back(Buffer{0, 0, 0, v.t.type});
                continue;
            }
            if (v.root != i) {
                offsets[i] = offsets[v.root];
                if (i < p.inputs) inputs.push_back(Buffer{offsets[i], 0, 0, v.t.type});
                continue;
            }
            if (v.t.data || !v.t.count) {
                if (i < p.inputs) inputs.push_back(Buffer{0, 0, 0, v.t.type});
                continue;
            }
            size_t sz = v.t.count * width(v.t.type);
            size_t start = 0, kept = 0, pos = 0;
            for (size_t j = 0; j < live.size(); j++) {
                Span a = live[j];
                if (i >= p.inputs && a.end < i) continue;
                if (pos == kept && start + sz > a.start) {
                    start = (a.stop + 15) & ~size_t(15);
                    pos++;
                }
                live[kept++] = a;
            }
            live.resize(kept);
            if (sz > PTRDIFF_MAX || start > PTRDIFF_MAX - sz) throw cudaErrorMemoryAllocation;
            live.insert(live.begin() + pos, Span{start, start + sz, eff_end[i]});
            offsets[i] = start;
            if (arena_bytes < start + sz) arena_bytes = start + sz;
            if (i < p.inputs) {
                inputs.push_back(Buffer{start, sz, v.t.count, v.t.type});
                if (in_bytes < start + sz) in_bytes = start + sz;
            }
        }
        split = (in_bytes + 15) & ~size_t(15);
        out_total = sizeof(Status);
        outputs.reserve(p.outputs);
        for (size_t j = 0; j < p.outputs; j++) {
            const tensor &t = p.values[p.results[j]].t;
            size_t bytes = t.count * width(t.type);
            if (out_total > PTRDIFF_MAX - 15 || bytes > PTRDIFF_MAX - out_total - 15)
                throw cudaErrorMemoryAllocation;
            out_total = (out_total + 15) & ~size_t(15);
            outputs.push_back(Buffer{out_total, bytes, t.count, t.type});
            out_total += bytes;
        }
        if (split > PTRDIFF_MAX - out_total) throw cudaErrorMemoryAllocation;
        check(cudaMallocHost(&host, std::max(size_t(1), split + out_total)));
        memset(host, 0, split + out_total);
        check(cudaMalloc(&io, std::max(size_t(1), out_total)));

        constexpr int NUM_STREAMS = 4;
        size_t offset = (arena_bytes + 15) & ~size_t(15);
        size_t total_scratch = shared_scratch + size_t(NUM_STREAMS) * splitk_scratch;
        if (total_scratch > SIZE_MAX - offset) throw cudaErrorMemoryAllocation;
        check(cudaMalloc(&arena, std::max(size_t(1), offset + total_scratch)));
        for (size_t i = 0; i < p.count; i++) {
            values[i] = p.values[i].t;
            if (values[i].data)
                upload(values[i]);
            else if (!dead_val[i])
                values[i].data = arena + offsets[i];
        }
        std::vector<CopySpan> h_spans;
        size_t max_span_bytes = 0;
        for (size_t j = 0; j < outputs.size(); j++) {
            if (!outputs[j].bytes) continue;
            const auto *src = static_cast<const uint8_t *>(values[p.results[j]].data);
            h_spans.push_back(CopySpan{src, io + outputs[j].offset, outputs[j].bytes});
            if (outputs[j].bytes > max_span_bytes) max_span_bytes = outputs[j].bytes;
        }
        if (h_spans.size() > 4 && h_spans.size() <= 65535) {
            check(cudaMalloc(&out_spans, h_spans.size() * sizeof(CopySpan)));
            check(cudaMemcpyAsync(out_spans, h_spans.data(), h_spans.size() * sizeof(CopySpan),
                                  cudaMemcpyHostToDevice, stream));
        }
        check(cudaStreamSynchronize(stream));

        // Helper: check arena byte range of a value id (empty if param or 0-size).
        auto val_range = [&](size_t id) -> Range {
            if (p.values[id].t.data || !values[id].count || dead_val[id]) return {0, 0};
            size_t st = offsets[id];
            return {st, st + values[id].count * width(values[id].type)};
        };

        // Capture multi-stream CUDA Graph DAG (4 streams, exact RAW/WAR/WAW + scratch/status).
        StreamGuard guard;
        guard.streams.reserve(NUM_STREAMS - 1);
        guard.events.reserve(units.size() + NUM_STREAMS); // fork, unit events, joins
        std::array<cudaStream_t, NUM_STREAMS> streams{};
        streams[0] = stream;
        for (int k = 1; k < NUM_STREAMS; k++) {
            check(cudaStreamCreateWithFlags(&streams[k], cudaStreamNonBlocking));
            guard.streams.push_back(streams[k]);
        }

        auto make_event = [&]() -> cudaEvent_t {
            cudaEvent_t e{};
            check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            guard.events.push_back(e);
            return e;
        };

        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        cudaGraph_t captured{};
        try {
            auto status = reinterpret_cast<Status *>(io);
            check(cudaMemsetAsync(status, 0, sizeof(Status), stream));
            if (in_bytes)
                check(cudaMemcpyAsync(arena, host, in_bytes, cudaMemcpyHostToDevice, stream));

            // Fork streams[1..3] from stream[0]
            cudaEvent_t fork_ev = make_event();
            check(cudaEventRecord(fork_ev, streams[0]));
            for (int k = 1; k < NUM_STREAMS; k++) check(cudaStreamWaitEvent(streams[k], fork_ev, 0));

            struct NodeInfo {
                int stream_id;
                cudaEvent_t done_ev;
                Range write;
                Range write2;
                std::vector<Range> reads;
                bool uses_shared_scratch;
                bool uses_status;
            };
            std::vector<NodeInfo> nodes;
            nodes.reserve(units.size());
            int last_stream = 0;
            int rr_stream = 0;

            for (size_t ui = 0; ui < units.size(); ui++) {
                const ExecUnit &u = units[ui];
                const step &s = steps[u.step_idx];
                NodeInfo cur{};
                cur.write = val_range(u.out_id);
                cur.write2 = (u.kind == ExecUnit::FusedAddNorm) ? val_range(u.out2_id) : Range{0, 0};
                if (u.kind == ExecUnit::Single || u.kind == ExecUnit::FusedAttnPerm) {
                    cur.reads.reserve(s.n + 2);
                    for (size_t j = 0; j < s.n; j++) {
                        Range r = val_range(s.ids[j]);
                        if (r.stop > r.start) cur.reads.push_back(r);
                    }
                    if (u.bn_scale_id != SIZE_MAX) {
                        Range rs = val_range(u.bn_scale_id), rb = val_range(u.bn_bias_id);
                        if (rs.stop > rs.start) cur.reads.push_back(rs);
                        if (rb.stop > rb.start) cur.reads.push_back(rb);
                    }
                    cur.uses_shared_scratch = s.op == UPDATE || (s.op == ATTENTION && !flash(s));
                    cur.uses_status = (s.op == GATHER || s.op == UPDATE);
                } else {
                    for (int j = 0; j < u.n_in; j++) {
                        Range r = val_range(u.in_ids[j]);
                        if (r.stop > r.start) cur.reads.push_back(r);
                    }
                    cur.uses_shared_scratch = false;
                    cur.uses_status = false;
                }

                auto conflicts = [&](const NodeInfo &a, const NodeInfo &b) -> bool {
                    if (a.uses_shared_scratch && b.uses_shared_scratch) return true;
                    if (a.uses_status && b.uses_status) return true;
                    Range aws[2] = {a.write, a.write2};
                    Range bws[2] = {b.write, b.write2};
                    for (int ia = 0; ia < 2; ia++) {
                        if (aws[ia].stop <= aws[ia].start) continue;
                        for (int ib = 0; ib < 2; ib++) {
                            if (bws[ib].stop > bws[ib].start && aws[ia].overlaps(bws[ib]))
                                return true;
                        }
                        for (const Range &br : b.reads)
                            if (aws[ia].overlaps(br)) return true;
                    }
                    for (int ib = 0; ib < 2; ib++) {
                        if (bws[ib].stop <= bws[ib].start) continue;
                        for (const Range &ar : a.reads)
                            if (bws[ib].overlaps(ar)) return true;
                    }
                    return false;
                };

                int dep[NUM_STREAMS];
                for (int k = 0; k < NUM_STREAMS; k++) dep[k] = -1;
                int found = 0;
                for (int idx = int(nodes.size()) - 1; idx >= 0 && found < NUM_STREAMS; idx--) {
                    int k = nodes[idx].stream_id;
                    if (dep[k] != -1) continue;
                    if (conflicts(nodes[idx], cur)) {
                        dep[k] = idx;
                        found++;
                    }
                }

                // Choose stream: if independent of last_stream, pick another stream to overlap!
                int st = last_stream;
                if (dep[last_stream] == -1 && !nodes.empty()) {
                    // Prefer a stream we already depend on (other than last_stream), else round-robin
                    int pick = -1;
                    for (int k = 0; k < NUM_STREAMS; k++) {
                        if (k != last_stream && dep[k] != -1) {
                            if (pick == -1 || dep[k] > dep[pick]) pick = k;
                        }
                    }
                    if (pick == -1) {
                        rr_stream = (rr_stream + 1) % NUM_STREAMS;
                        if (rr_stream == last_stream) rr_stream = (rr_stream + 1) % NUM_STREAMS;
                        pick = rr_stream;
                    }
                    st = pick;
                } else {
                    // Dependent on last_stream (or first node): pick stream with latest dependency
                    int best = last_stream;
                    for (int k = 0; k < NUM_STREAMS; k++) {
                        if (dep[k] > dep[best]) best = k;
                    }
                    st = best;
                }

                for (int k = 0; k < NUM_STREAMS; k++) {
                    if (k != st && dep[k] != -1)
                        check(cudaStreamWaitEvent(streams[st], nodes[dep[k]].done_ev, 0));
                }

                cudaStream_t cur_stream = streams[st];
                if (u.kind == ExecUnit::FusedPermRope) {
                    launch_fused_perm_rope(cur_stream, values[u.in_ids[0]], values[u.in_ids[1]],
                                           values[u.in_ids[2]], values[u.out_id]);
                } else if (u.kind == ExecUnit::FusedSiluMul) {
                    launch_fused_silu_mul(cur_stream, values[u.in_ids[0]], values[u.in_ids[1]],
                                          values[u.out_id], tables[SILU]);
                } else if (u.kind == ExecUnit::FusedAddNorm) {
                    if (mode == VELTA_MODE_FAST)
                        launch_fused_add_norm_fast(cur_stream, values[u.in_ids[0]],
                                                   values[u.in_ids[1]], values[u.out_id],
                                                   values[u.out2_id], s);
                    else
                        launch_fused_add_norm_exact(cur_stream, values[u.in_ids[0]],
                                                    values[u.in_ids[1]], values[u.out_id],
                                                    values[u.out2_id], s);
                } else if (u.kind == ExecUnit::FusedAttnPerm) {
                    bool use_splitk = flash(s);
                    void *scr = use_splitk
                                    ? (arena + offset + shared_scratch + size_t(st) * splitk_scratch)
                                    : (arena + offset);
                    size_t scr_bytes = use_splitk ? splitk_scratch : shared_scratch;
                    Call c{cur_stream, s, values.data(), values[u.out_id], tables[s.op],
                           scr, scr_bytes, status, u.step_idx};
                    if (mode == VELTA_MODE_FAST)
                        launch_fused_attn_perm_fast(c);
                    else
                        launch_fused_attn_perm_exact(c);
                } else {
                    bool use_splitk =
                        (mode == VELTA_MODE_FAST && (s.op == LINEAR || s.op == CONV)) || flash(s);
                    void *scr = use_splitk
                                    ? (arena + offset + shared_scratch + size_t(st) * splitk_scratch)
                                    : (arena + offset);
                    size_t scr_bytes = use_splitk ? splitk_scratch : shared_scratch;
                    Epilogue ep{};
                    ep.op = u.ep_op;
                    ep.lut = u.ep_lut;
                    if (u.bn_scale_id != SIZE_MAX) {
                        ep.bn_scale = static_cast<const uint16_t *>(values[u.bn_scale_id].data);
                        ep.bn_bias = static_cast<const uint16_t *>(values[u.bn_bias_id].data);
                    }
                    Call c{cur_stream, s, values.data(), values[u.out_id], tables[s.op], scr,
                           scr_bytes, status, u.step_idx, ep};
                    if (mode == VELTA_MODE_FAST)
                        launch_fast(c);
                    else
                        launch_exact(c);
                }
                check(cudaGetLastError());

                cur.stream_id = st;
                cur.done_ev = make_event();
                check(cudaEventRecord(cur.done_ev, cur_stream));
                nodes.push_back(std::move(cur));
                last_stream = st;
            }

            // Join all forked streams back into streams[0] before output conversion & D2H copy.
            for (int k = 1; k < NUM_STREAMS; k++) {
                cudaEvent_t join_ev = make_event();
                check(cudaEventRecord(join_ev, streams[k]));
                check(cudaStreamWaitEvent(streams[0], join_ev, 0));
            }

            if (out_spans) {
                unsigned gx = unsigned(std::min<size_t>(64, ((max_span_bytes >> 4) + 255) / 256));
                if (gx == 0) gx = 1;
                copy_spans<<<dim3(gx, unsigned(h_spans.size())), 256, 0, stream>>>(
                    out_spans, int(h_spans.size()));
            } else {
                for (const CopySpan &sp : h_spans)
                    check(cudaMemcpyAsync(sp.dst, sp.src, sp.bytes, cudaMemcpyDeviceToDevice,
                                          stream));
            }
            check(cudaGetLastError());
            check(cudaMemcpyAsync(host + split, io, out_total, cudaMemcpyDeviceToHost, stream));
        } catch (...) {
            cudaStreamEndCapture(stream, &captured);
            if (captured) cudaGraphDestroy(captured);
            throw;
        }
        check(cudaStreamEndCapture(stream, &captured));
        cudaError_t result = cudaGraphInstantiate(&graph, captured, 0);
        cudaGraphDestroy(captured);
        check(result);
    }
};

void *create(const velta_program *p, velta_mode mode, velta_lut_fn lut, char *err, size_t cap) {
    Context *c = nullptr;
    try {
        c = new Context;
        c->build(*p, mode, lut);
        return c;
    } catch (cudaError_t e) {
        fail(err, cap, cudaGetErrorString(e));
    } catch (...) {
        fail(err, cap, "Cannot allocate execution context");
    }
    delete c;
    return nullptr;
}

int run(void *state, const void *const *xs, void *const *ys, char *err, size_t cap) {
    Context &c = *static_cast<Context *>(state);
    for (size_t i = 0; i < c.inputs.size(); i++) {
        const Buffer &b = c.inputs[i];
        if (!b.bytes) continue;
        if (b.type == BF16)
            velta_encode_bytes(xs[i], reinterpret_cast<uint16_t *>(c.host + b.offset), b.count);
        else
            memcpy(c.host + b.offset, xs[i], b.bytes);
    }
    cudaError_t result = cudaGraphLaunch(c.graph, c.stream);
    if (result == cudaSuccess) result = cudaStreamSynchronize(c.stream);
    if (result != cudaSuccess) return fail(err, cap, cudaGetErrorString(result));
    Status status;
    memcpy(&status, c.host + c.split, sizeof status);
    if (status.error) {
        if (err && cap)
            snprintf(err, cap, "step %zu %s", status.step, velta_status_error(status.error));
        return -1;
    }
    for (size_t j = 0; j < c.outputs.size(); j++) {
        const Buffer &b = c.outputs[j];
        if (!b.bytes) continue;
        const uint8_t *src = c.host + c.split + b.offset;
        if (b.type == BF16)
            velta_decode_bytes(reinterpret_cast<const uint16_t *>(src), ys[j], b.count);
        else if (b.type == RETURN)
            velta_canonicalize_f32_bytes(src, ys[j], b.count);
        else
            memcpy(ys[j], src, b.bytes);
    }
    return 0;
}

void destroy(void *state) { delete static_cast<Context *>(state); }
} // namespace

extern "C" __attribute__((visibility("default")))
const velta_backend velta_backend_init = {
    sizeof(velta_backend), VELTA_BACKEND_ABI, VELTA_DEVICE_CUDA, create, run, destroy};
