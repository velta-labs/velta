#pragma once

#include "velta.h"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace velta {

struct RunnerConfig {
    std::string model_path;
    int32_t device = VELTA_DEVICE_CPU;
    int32_t mode = VELTA_MODE_EXACT;
    int threads = 1;
    // Number of actions to consume from each predicted chunk (0 = use metadata or full chunk).
    size_t n_action_steps = 0;
    uint32_t seed = 0;
    // Maximum extra async ticks that may repeat the last action of an exhausted chunk.
    size_t max_stale_steps = 0;
};

struct ImageShape {
    size_t channels = 0;
    size_t height = 0;
    size_t width = 0;
};

struct CameraSpec {
    std::string name;
    size_t input_idx = 0;
    size_t n_obs_steps = 1;
    ImageShape shape{};
};

namespace detail {

// Extract a top-level positive integer field from a JSON object without external deps.
inline bool parse_json_uint(const char *json, const char *key, size_t *out) noexcept {
    if (!json || !key || !out) return false;
    const size_t key_len = std::strlen(key);
    const char *p = json;
    int depth = 0;
    while (*p) {
        if (*p == '{' || *p == '[') {
            ++depth;
            ++p;
            continue;
        }
        if (*p == '}' || *p == ']') {
            if (depth > 0) --depth;
            ++p;
            continue;
        }
        if (*p != '"') {
            ++p;
            continue;
        }
        const char *start = ++p;
        while (*p && *p != '"') {
            if (*p == '\\' && p[1]) p += 2;
            else ++p;
        }
        const size_t len = static_cast<size_t>(p - start);
        if (*p == '"') ++p;
        if (depth != 1 || len != key_len || std::memcmp(start, key, key_len) != 0) continue;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p != ':') continue;
        ++p;
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') ++p;
        if (*p < '1' || *p > '9') return false;
        size_t val = 0;
        while (*p >= '0' && *p <= '9') {
            const size_t d = static_cast<size_t>(*p - '0');
            if (val > (SIZE_MAX - d) / 10) return false;
            val = val * 10 + d;
            ++p;
        }
        if (*p && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r' &&
            *p != ',' && *p != '}' && *p != ']') return false;
        *out = val;
        return true;
    }
    return false;
}

inline bool finite_actions(const float *data, size_t count) noexcept {
    return std::all_of(data, data + count, [](float x) { return std::isfinite(x); });
}

// Convert HWC uint8 RGB/BGR into CHW float32 [0, 1], with zero-alloc bilinear resize if needed.
inline void convert_hwc_u8_to_chw_f32(const uint8_t *hwc, size_t src_w, size_t src_h,
                                      size_t src_stride, bool bgr, float *dst,
                                      size_t dst_w, size_t dst_h) noexcept {
    const size_t plane = dst_w * dst_h;
    constexpr float kScale = 1.0f / 255.0f;
    const size_t c0 = bgr ? 2 : 0;
    const size_t c2 = bgr ? 0 : 2;

    if (src_w == dst_w && src_h == dst_h) {
        for (size_t y = 0; y < dst_h; ++y) {
            const uint8_t *row = hwc + y * src_stride;
            const size_t dst_row = y * dst_w;
            for (size_t x = 0; x < dst_w; ++x) {
                const uint8_t *px = row + 3 * x;
                const size_t i = dst_row + x;
                dst[i] = static_cast<float>(px[c0]) * kScale;
                dst[plane + i] = static_cast<float>(px[1]) * kScale;
                dst[2 * plane + i] = static_cast<float>(px[c2]) * kScale;
            }
        }
        return;
    }

    const float scale_y = static_cast<float>(src_h) / static_cast<float>(dst_h);
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(dst_w);
    const float max_y = static_cast<float>(src_h - 1);
    const float max_x = static_cast<float>(src_w - 1);

    for (size_t dy = 0; dy < dst_h; ++dy) {
        float sy = (static_cast<float>(dy) + 0.5f) * scale_y - 0.5f;
        sy = std::clamp(sy, 0.0f, max_y);
        const size_t y0 = static_cast<size_t>(sy);
        const size_t y1 = std::min(y0 + 1, src_h - 1);
        const float wy1 = sy - static_cast<float>(y0);
        const float wy0 = 1.0f - wy1;
        const uint8_t *row0 = hwc + y0 * src_stride;
        const uint8_t *row1 = hwc + y1 * src_stride;
        const size_t dst_row = dy * dst_w;

        for (size_t dx = 0; dx < dst_w; ++dx) {
            float sx = (static_cast<float>(dx) + 0.5f) * scale_x - 0.5f;
            sx = std::clamp(sx, 0.0f, max_x);
            const size_t x0 = static_cast<size_t>(sx);
            const size_t x1 = std::min(x0 + 1, src_w - 1);
            const float wx1 = sx - static_cast<float>(x0);
            const float wx0 = 1.0f - wx1;

            const float w00 = wy0 * wx0 * kScale;
            const float w01 = wy0 * wx1 * kScale;
            const float w10 = wy1 * wx0 * kScale;
            const float w11 = wy1 * wx1 * kScale;

            const uint8_t *p00 = row0 + 3 * x0;
            const uint8_t *p01 = row0 + 3 * x1;
            const uint8_t *p10 = row1 + 3 * x0;
            const uint8_t *p11 = row1 + 3 * x1;

            const size_t i = dst_row + dx;
            dst[i] = w00 * p00[c0] + w01 * p01[c0] + w10 * p10[c0] + w11 * p11[c0];
            dst[plane + i] = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
            dst[2 * plane + i] = w00 * p00[c2] + w01 * p01[c2] + w10 * p10[c2] + w11 * p11[c2];
        }
    }
}

}  // namespace detail

// Zero-allocation real-time C++17 wrapper around a compiled .velta policy.
// Supports state-only, single-camera, multi-camera, n_obs_steps > 1 (Diffusion),
// dynamic tokens inputs, and automatic metadata n_action_steps parsing.
// All buffers are allocated once in the constructor; set_state(), set_image_hwc_u8(),
// set_tokens(), step(), and reset() perform zero heap allocations.
class PolicyRunner {
public:
    explicit PolicyRunner(const RunnerConfig &cfg)
        : program_(nullptr, &velta_free),
          ctx_(nullptr, &velta_ctx_free),
          rng_(cfg.seed) {
        char err[256] = {};
        program_.reset(velta_load_file(cfg.model_path.c_str(), err, sizeof(err)));
        if (!program_) {
            throw std::runtime_error(
                std::string("velta_load_file failed: ") + err);
        }

        velta_ctx_options opts = velta_ctx_options_default();
        opts.device = cfg.device;
        opts.mode = cfg.mode;
        opts.threads = cfg.threads > 0 ? cfg.threads : 1;
        ctx_.reset(velta_ctx_create(program_.get(), &opts, err, sizeof(err)));
        if (!ctx_) {
            throw std::runtime_error(
                std::string("velta_ctx_create failed: ") + err);
        }

        const size_t n_in = velta_program_num_inputs(program_.get());
        const size_t n_out = velta_program_num_outputs(program_.get());
        if (n_out == 0) {
            throw std::runtime_error("Model has no outputs");
        }

        in_storage_.resize(n_in);
        in_ptrs_.resize(n_in);
        in_infos_.resize(n_in);
        for (size_t i = 0; i < n_in; ++i) {
            const velta_tensor_info info = velta_program_input_info(program_.get(), i);
            in_infos_[i] = info;
            in_storage_[i].assign(info.nbytes, 0);
            in_ptrs_[i] = in_storage_[i].data();

            const char *raw_name = velta_program_input_name(program_.get(), i);
            const std::string name = raw_name ? raw_name : "";
            if (name == "observation.state") {
                state_idx_ = i;
            } else if (name.rfind("observation.images.", 0) == 0) {
                add_camera(name, i, info);
            } else if (name == "noise") {
                noise_idx_ = i;
            } else if (name == "tokens") {
                tokens_idx_ = i;
            }
        }

        // Fall back to positional inputs for unnamed compiled models.
        if (state_idx_ == kNone) {
            for (size_t i = 0; i < n_in; ++i) {
                if (velta_program_input_name(program_.get(), i)) continue;
                if (in_infos_[i].dtype == VELTA_DTYPE_F32 &&
                    (in_infos_[i].ndim == 2 || in_infos_[i].ndim == 3)) {
                    state_idx_ = i;
                    break;
                }
            }
        }
        if (cameras_.empty()) {
            for (size_t i = 0; i < n_in; ++i) {
                if (velta_program_input_name(program_.get(), i)) continue;
                if (in_infos_[i].dtype == VELTA_DTYPE_F32 &&
                    (in_infos_[i].ndim == 4 || in_infos_[i].ndim == 5)) {
                    add_camera("camera_" + std::to_string(cameras_.size()), i, in_infos_[i]);
                }
            }
        }

        for (size_t i = 0; i < n_in; ++i) {
            if (i == state_idx_ || i == noise_idx_ || i == tokens_idx_ || is_camera_input(i)) {
                continue;
            }
            const char *name = velta_program_input_name(program_.get(), i);
            throw std::runtime_error("Unsupported policy input " + std::to_string(i) +
                                     (name ? " '" + std::string(name) + "'" : " (unnamed)"));
        }

        if (state_idx_ != kNone) {
            const auto &t = in_infos_[state_idx_];
            if (t.dtype != VELTA_DTYPE_F32) {
                throw std::runtime_error("State input must be float32");
            }
            if (t.ndim == 3 && t.shape[0] == 1) {
                state_obs_steps_ = t.shape[1];
                state_dim_ = t.shape[2];
                n_obs_steps_ = std::max(n_obs_steps_, state_obs_steps_);
            } else if (t.ndim == 2 && t.shape[0] == 1) {
                state_obs_steps_ = 1;
                state_dim_ = t.shape[1];
            } else {
                state_obs_steps_ = 1;
                state_dim_ = t.nbytes / sizeof(float);
            }
            state_latest_.assign(state_dim_, 0.0f);
        }
        if (noise_idx_ != kNone && in_infos_[noise_idx_].dtype != VELTA_DTYPE_F32) {
            throw std::runtime_error("Noise input must be float32");
        }
        if (tokens_idx_ != kNone) {
            const auto &t = in_infos_[tokens_idx_];
            if (t.dtype != VELTA_DTYPE_I32) {
                throw std::runtime_error("Tokens input must be int32");
            }
            tokens_len_ = t.nbytes / sizeof(int32_t);
        }

        cam_latest_.resize(cameras_.size());
        for (size_t i = 0; i < cameras_.size(); ++i) {
            const auto &s = cameras_[i].shape;
            cam_latest_[i].assign(s.channels * s.height * s.width, 0.0f);
            n_obs_steps_ = std::max(n_obs_steps_, cameras_[i].n_obs_steps);
        }

        out_storage_.resize(n_out);
        out_ptrs_.resize(n_out);
        bool any_named_output = false;
        bool found_action_output = false;
        for (size_t i = 0; i < n_out; ++i) {
            const velta_tensor_info info = velta_program_output_info(program_.get(), i);
            out_storage_[i].assign(info.nbytes, 0);
            out_ptrs_[i] = out_storage_[i].data();
            const char *raw_name = velta_program_output_name(program_.get(), i);
            if (raw_name && raw_name[0] != '\0') {
                any_named_output = true;
                if (std::strcmp(raw_name, "action") == 0) {
                    action_out_idx_ = i;
                    found_action_output = true;
                }
            }
        }
        if (any_named_output && !found_action_output) {
            throw std::runtime_error(
                "Model outputs are named, but none is named 'action'");
        }

        const velta_tensor_info act = velta_program_output_info(program_.get(), action_out_idx_);
        if (act.dtype != VELTA_DTYPE_F32) {
            throw std::runtime_error("Action output must be float32");
        }
        if (act.ndim == 3 && act.shape[0] == 1) {
            chunk_size_ = act.shape[1];
            action_dim_ = act.shape[2];
        } else if (act.ndim == 2 && act.shape[0] == 1) {
            chunk_size_ = 1;
            action_dim_ = act.shape[1];
        } else if (act.ndim == 1) {
            chunk_size_ = 1;
            action_dim_ = act.shape[0];
        } else {
            throw std::runtime_error("Unsupported action output rank");
        }
        if (chunk_size_ == 0 || action_dim_ == 0) {
            throw std::runtime_error("Action output has zero size");
        }

        // Resolve n_action_steps: explicit override -> metadata JSON -> full chunk.
        size_t meta_steps = 0;
        if (cfg.n_action_steps > 0) {
            n_action_steps_ = std::min(cfg.n_action_steps, chunk_size_);
        } else if (detail::parse_json_uint(velta_program_metadata_json(program_.get()),
                                           "n_action_steps", &meta_steps)) {
            n_action_steps_ = std::min(meta_steps, chunk_size_);
        } else {
            n_action_steps_ = chunk_size_;
        }
        queue_pos_ = n_action_steps_;
    }

    bool has_state() const noexcept { return state_idx_ != kNone; }
    bool has_image() const noexcept { return !cameras_.empty(); }
    bool has_noise() const noexcept { return noise_idx_ != kNone; }
    bool has_tokens() const noexcept { return tokens_idx_ != kNone; }
    size_t state_dim() const noexcept { return state_dim_; }
    size_t tokens_len() const noexcept { return tokens_len_; }
    size_t num_cameras() const noexcept { return cameras_.size(); }
    const CameraSpec &camera(size_t cam_idx) const { return cameras_.at(cam_idx); }
    ImageShape image_shape(size_t cam_idx = 0) const noexcept {
        return cam_idx < cameras_.size() ? cameras_[cam_idx].shape : ImageShape{};
    }
    size_t n_obs_steps() const noexcept { return n_obs_steps_; }
    size_t chunk_size() const noexcept { return chunk_size_; }
    size_t action_dim() const noexcept { return action_dim_; }
    size_t n_action_steps() const noexcept { return n_action_steps_; }
    size_t arena_bytes() const noexcept { return velta_program_arena_bytes(program_.get()); }
    size_t parameter_bytes() const noexcept {
        return velta_program_parameter_bytes(program_.get());
    }

    // Clear the action queue and observation history on episode boundary.
    void reset() noexcept {
        queue_pos_ = n_action_steps_;
        history_initialized_ = false;
    }

    // Stage the latest single-step state vector (length == state_dim()).
    bool set_state(const float *data, size_t count) noexcept {
        if (state_idx_ == kNone || !data || count != state_dim_) return false;
        std::memcpy(state_latest_.data(), data, count * sizeof(float));
        if (state_obs_steps_ == 1) {
            std::memcpy(in_storage_[state_idx_].data(), data, count * sizeof(float));
        }
        return true;
    }

    // Stage the latest HWC uint8 RGB/BGR frame for camera cam_idx.
    // Automatically performs allocation-free bilinear resize if dimensions differ.
    bool set_image_hwc_u8(size_t cam_idx, const uint8_t *hwc, size_t width, size_t height,
                          bool bgr = false, size_t row_stride = 0) noexcept {
        if (cam_idx >= cameras_.size() || !hwc || width == 0 || height == 0) return false;
        const CameraSpec &cam = cameras_[cam_idx];
        if (cam.shape.channels != 3) return false;
        const size_t stride = row_stride ? row_stride : width * 3;
        if (stride < width * 3) return false;
        float *dst = (cam.n_obs_steps == 1)
                         ? reinterpret_cast<float *>(in_storage_[cam.input_idx].data())
                         : cam_latest_[cam_idx].data();
        detail::convert_hwc_u8_to_chw_f32(
            hwc, width, height, stride, bgr, dst, cam.shape.width, cam.shape.height);
        return true;
    }

    bool set_image_hwc_u8(const uint8_t *hwc, size_t width, size_t height,
                          bool bgr = false, size_t row_stride = 0) noexcept {
        return set_image_hwc_u8(0, hwc, width, height, bgr, row_stride);
    }

    // Copy int32 token IDs into the 'tokens' input (zero-padding any trailing slots).
    bool set_tokens(const int32_t *ids, size_t count) noexcept {
        if (tokens_idx_ == kNone || !ids || count > tokens_len_) return false;
        auto *dst = reinterpret_cast<int32_t *>(in_storage_[tokens_idx_].data());
        std::memcpy(dst, ids, count * sizeof(int32_t));
        if (count < tokens_len_) {
            std::memset(dst + count, 0, (tokens_len_ - count) * sizeof(int32_t));
        }
        return true;
    }

    // Advance the sliding observation history window for n_obs_steps > 1 policies.
    void commit_observation() noexcept {
        if (n_obs_steps_ <= 1) return;
        if (state_idx_ != kNone && state_obs_steps_ > 1) {
            auto *dst = reinterpret_cast<float *>(in_storage_[state_idx_].data());
            const size_t bytes = state_dim_ * sizeof(float);
            if (!history_initialized_) {
                for (size_t t = 0; t < state_obs_steps_; ++t) {
                    std::memcpy(dst + t * state_dim_, state_latest_.data(), bytes);
                }
            } else {
                std::memmove(dst, dst + state_dim_, (state_obs_steps_ - 1) * bytes);
                std::memcpy(dst + (state_obs_steps_ - 1) * state_dim_,
                            state_latest_.data(), bytes);
            }
        }
        for (size_t c = 0; c < cameras_.size(); ++c) {
            const CameraSpec &cam = cameras_[c];
            if (cam.n_obs_steps <= 1) continue;
            auto *dst = reinterpret_cast<float *>(in_storage_[cam.input_idx].data());
            const size_t elems = cam.shape.channels * cam.shape.height * cam.shape.width;
            const size_t bytes = elems * sizeof(float);
            if (!history_initialized_) {
                for (size_t t = 0; t < cam.n_obs_steps; ++t) {
                    std::memcpy(dst + t * elems, cam_latest_[c].data(), bytes);
                }
            } else {
                std::memmove(dst, dst + elems, (cam.n_obs_steps - 1) * bytes);
                std::memcpy(dst + (cam.n_obs_steps - 1) * elems,
                            cam_latest_[c].data(), bytes);
            }
        }
        history_initialized_ = true;
    }

    // Run one forward pass to fault pages and warm caches before starting the control timer.
    velta_status warmup(char *err = nullptr, size_t err_cap = 0) noexcept {
        if (noise_idx_ != kNone) fill_noise();
        velta_status st =
            velta_run(ctx_.get(), in_ptrs_.data(), out_ptrs_.data(), err, err_cap);
        queue_pos_ = n_action_steps_;
        history_initialized_ = false;
        return st;
    }

    // Execute one raw inference pass and return a pointer to the (chunk_size x action_dim) chunk.
    velta_status predict_chunk(const float **chunk_out, char *err = nullptr,
                               size_t err_cap = 0) noexcept {
        // A raw prediction overwrites the same buffer used by step's validated queue.
        queue_pos_ = n_action_steps_;
        if (noise_idx_ != kNone) fill_noise();
        velta_status st =
            velta_run(ctx_.get(), in_ptrs_.data(), out_ptrs_.data(), err, err_cap);
        if (st == VELTA_OK && chunk_out) {
            *chunk_out = reinterpret_cast<const float *>(out_storage_[action_out_idx_].data());
        }
        return st;
    }

    // Produce one action vector (length == action_dim()) into action_out.
    // Advances observation history on every tick and runs velta_run when the queue is empty.
    velta_status step(float *action_out, bool *ran_inference = nullptr,
                      char *err = nullptr, size_t err_cap = 0) noexcept {
        if (!action_out) return VELTA_ERR_INVALID_ARG;
        commit_observation();
        bool ran = false;
        if (queue_pos_ >= n_action_steps_) {
            const float *chunk = nullptr;
            velta_status st = predict_chunk(&chunk, err, err_cap);
            if (st != VELTA_OK) return st;
            if (!detail::finite_actions(chunk, chunk_size_ * action_dim_)) {
                return VELTA_ERR_RUNTIME;
            }
            queue_pos_ = 0;
            ran = true;
        }
        const float *chunk =
            reinterpret_cast<const float *>(out_storage_[action_out_idx_].data());
        std::memcpy(action_out, chunk + queue_pos_ * action_dim_,
                    action_dim_ * sizeof(float));
        ++queue_pos_;
        if (ran_inference) *ran_inference = ran;
        return VELTA_OK;
    }

private:
    static constexpr size_t kNone = static_cast<size_t>(-1);

    bool is_camera_input(size_t idx) const noexcept {
        for (const auto &c : cameras_) {
            if (c.input_idx == idx) return true;
        }
        return false;
    }

    void add_camera(const std::string &name, size_t idx, const velta_tensor_info &t) {
        if (t.dtype != VELTA_DTYPE_F32 || t.shape[0] != 1) {
            throw std::runtime_error(
                "Image input '" + name + "' must be float32 with batch size 1");
        }
        if ((t.ndim == 4 && t.shape[1] != 3) || (t.ndim == 5 && t.shape[2] != 3)) {
            throw std::runtime_error("Image input '" + name + "' must have three channels");
        }
        if (t.ndim == 4) {
            cameras_.push_back(
                CameraSpec{name, idx, 1, ImageShape{t.shape[1], t.shape[2], t.shape[3]}});
        } else if (t.ndim == 5) {
            cameras_.push_back(CameraSpec{
                name, idx, t.shape[1], ImageShape{t.shape[2], t.shape[3], t.shape[4]}});
        } else {
            throw std::runtime_error(
                "Image input '" + name + "' must be 4D (1,C,H,W) or 5D (1,S,C,H,W)");
        }
    }

    // Deterministic, allocation-free Box-Muller standard normal fill.
    void fill_noise_into(float *dst, size_t n) noexcept {
        constexpr float kTwoPi = 6.28318530717958647692f;
        constexpr float kInv = 1.0f / 4294967296.0f;
        size_t i = 0;
        while (i < n) {
            const float u1 = (static_cast<float>(rng_()) + 0.5f) * kInv;
            const float u2 = (static_cast<float>(rng_()) + 0.5f) * kInv;
            const float r = std::sqrt(-2.0f * std::log(u1));
            const float theta = kTwoPi * u2;
            dst[i++] = r * std::cos(theta);
            if (i < n) dst[i++] = r * std::sin(theta);
        }
    }

    void fill_noise() noexcept {
        fill_noise_into(
            reinterpret_cast<float *>(in_storage_[noise_idx_].data()),
            in_infos_[noise_idx_].nbytes / sizeof(float));
    }

    std::unique_ptr<velta_program, decltype(&velta_free)> program_;
    std::unique_ptr<velta_ctx, decltype(&velta_ctx_free)> ctx_;
    std::vector<std::vector<uint8_t>> in_storage_;
    std::vector<const void *> in_ptrs_;
    std::vector<velta_tensor_info> in_infos_;
    std::vector<std::vector<uint8_t>> out_storage_;
    std::vector<void *> out_ptrs_;

    size_t state_idx_ = kNone;
    size_t state_obs_steps_ = 1;
    std::vector<float> state_latest_;
    std::vector<CameraSpec> cameras_;
    std::vector<std::vector<float>> cam_latest_;
    size_t noise_idx_ = kNone;
    size_t tokens_idx_ = kNone;
    size_t tokens_len_ = 0;
    size_t action_out_idx_ = 0;

    size_t state_dim_ = 0;
    size_t n_obs_steps_ = 1;
    size_t chunk_size_ = 1;
    size_t action_dim_ = 0;
    size_t n_action_steps_ = 1;
    size_t queue_pos_ = 1;
    bool history_initialized_ = false;
    std::mt19937 rng_;

    friend class AsyncPolicyRunner;
};

// Non-blocking real-time policy runner with a dedicated background inference thread
// and double-buffered observation/action handoff. Sensor callbacks and the high-rate
// control timer never block on velta_run().
class AsyncPolicyRunner {
public:
    explicit AsyncPolicyRunner(const RunnerConfig &cfg)
        : runner_(cfg),
          active_chunk_(runner_.chunk_size() * runner_.action_dim(), 0.0f),
          pending_chunk_(runner_.chunk_size() * runner_.action_dim(), 0.0f),
          max_stale_steps_(cfg.max_stale_steps) {
        staged_in_.resize(runner_.in_storage_.size());
        for (size_t i = 0; i < staged_in_.size(); ++i) {
            staged_in_[i].assign(runner_.in_storage_[i].size(), 0);
        }
        worker_ = std::thread([this]() { worker_loop(); });
    }

    ~AsyncPolicyRunner() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        cv_.notify_one();
        if (worker_.joinable()) worker_.join();
    }

    AsyncPolicyRunner(const AsyncPolicyRunner &) = delete;
    AsyncPolicyRunner &operator=(const AsyncPolicyRunner &) = delete;

    const PolicyRunner &runner() const noexcept { return runner_; }

    velta_status warmup(char *err = nullptr, size_t err_cap = 0) {
        std::lock_guard<std::mutex> lock(obs_mu_);
        // The first poll transfers exclusive use of the context and PRNG to the worker.
        if (started_) return VELTA_ERR_INVALID_ARG;
        return runner_.warmup(err, err_cap);
    }

    void reset() {
        std::lock_guard<std::mutex> obs_lock(obs_mu_);
        std::lock_guard<std::mutex> lock(mu_);
        runner_.reset();
        has_active_chunk_ = false;
        has_pending_chunk_ = false;
        queue_pos_ = 0;
        stale_ticks_ = 0;
        last_status_ = VELTA_OK;
        ++epoch_;
    }

    bool set_state(const float *data, size_t count) {
        std::lock_guard<std::mutex> lock(obs_mu_);
        return runner_.set_state(data, count);
    }

    bool set_image_hwc_u8(size_t cam_idx, const uint8_t *hwc, size_t width, size_t height,
                          bool bgr = false, size_t row_stride = 0) {
        std::lock_guard<std::mutex> lock(obs_mu_);
        return runner_.set_image_hwc_u8(cam_idx, hwc, width, height, bgr, row_stride);
    }

    bool set_tokens(const int32_t *ids, size_t count) {
        std::lock_guard<std::mutex> lock(obs_mu_);
        return runner_.set_tokens(ids, count);
    }

    // Returns false while waiting, on error, or after the repeat budget is spent.
    // stale_out marks an exhausted chunk, including ticks when no repeat is allowed.
    bool poll_step(float *action_out, bool *stale_out = nullptr,
                   velta_status *last_err_out = nullptr) {
        if (!action_out) return false;
        const size_t adim = runner_.action_dim();
        const size_t nsteps = runner_.n_action_steps();

        std::lock_guard<std::mutex> obs_lock(obs_mu_);
        started_ = true;
        runner_.commit_observation();

        std::lock_guard<std::mutex> lock(mu_);
        if (has_pending_chunk_ && (!has_active_chunk_ || queue_pos_ >= nsteps)) {
            active_chunk_.swap(pending_chunk_);
            has_active_chunk_ = true;
            has_pending_chunk_ = false;
            queue_pos_ = 0;
            stale_ticks_ = 0;
        }

        const bool stale = has_active_chunk_ && queue_pos_ >= nsteps;
        bool produced = false;
        if (last_status_ == VELTA_OK && has_active_chunk_ &&
            (!stale || stale_ticks_ < max_stale_steps_)) {
            const size_t index = stale ? nsteps - 1 : queue_pos_;
            const float *src = active_chunk_.data() + index * adim;
            if (detail::finite_actions(src, adim)) {
                std::memcpy(action_out, src, adim * sizeof(float));
                if (stale) ++stale_ticks_;
                else ++queue_pos_;
                produced = true;
            } else {
                last_status_ = VELTA_ERR_RUNTIME;
                has_active_chunk_ = false;
            }
        }

        // Continue requesting fresh predictions even while output is suppressed.
        if (!busy_ && !has_pending_chunk_ && (!has_active_chunk_ || queue_pos_ >= nsteps / 2)) {
            for (size_t i = 0; i < staged_in_.size(); ++i) {
                std::memcpy(staged_in_[i].data(), runner_.in_storage_[i].data(),
                            staged_in_[i].size());
            }
            req_epoch_ = epoch_;
            busy_ = true;
            has_request_ = true;
            cv_.notify_one();
        }

        if (last_err_out) *last_err_out = last_status_;
        if (stale_out) *stale_out = stale;
        return produced;
    }

private:
    void worker_loop() {
        std::vector<const void *> worker_ptrs(runner_.in_storage_.size());
        std::vector<std::vector<uint8_t>> local_in(runner_.in_storage_.size());
        for (size_t i = 0; i < local_in.size(); ++i) {
            local_in[i].assign(runner_.in_storage_[i].size(), 0);
            worker_ptrs[i] = local_in[i].data();
        }
        const size_t chunk_floats = runner_.chunk_size() * runner_.action_dim();

        for (;;) {
            uint64_t my_epoch = 0;
            {
                std::unique_lock<std::mutex> lock(mu_);
                cv_.wait(lock, [this]() { return stop_ || has_request_; });
                if (stop_) return;
                for (size_t i = 0; i < local_in.size(); ++i) {
                    std::memcpy(local_in[i].data(), staged_in_[i].data(), local_in[i].size());
                }
                my_epoch = req_epoch_;
                has_request_ = false;
            }

            if (runner_.noise_idx_ != PolicyRunner::kNone) {
                runner_.fill_noise_into(
                    reinterpret_cast<float *>(local_in[runner_.noise_idx_].data()),
                    local_in[runner_.noise_idx_].size() / sizeof(float));
            }

            char err[256] = {};
            velta_status st = velta_run(
                runner_.ctx_.get(), worker_ptrs.data(),
                runner_.out_ptrs_.data(), err, sizeof(err));

            const float *src = reinterpret_cast<const float *>(
                runner_.out_storage_[runner_.action_out_idx_].data());
            if (st == VELTA_OK && !detail::finite_actions(src, chunk_floats)) {
                st = VELTA_ERR_RUNTIME;
            }

            std::lock_guard<std::mutex> lock(mu_);
            if (my_epoch == epoch_) {
                last_status_ = st;
                if (st == VELTA_OK) {
                    std::memcpy(pending_chunk_.data(), src, chunk_floats * sizeof(float));
                    has_pending_chunk_ = true;
                } else {
                    // A failed prefetch invalidates even the unconsumed active actions.
                    has_active_chunk_ = false;
                    has_pending_chunk_ = false;
                }
            }
            busy_ = false;
        }
    }

    PolicyRunner runner_;
    std::mutex obs_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;

    std::vector<std::vector<uint8_t>> staged_in_;
    std::vector<float> active_chunk_;
    std::vector<float> pending_chunk_;
    const size_t max_stale_steps_;
    size_t stale_ticks_ = 0;
    bool started_ = false;  // Protected by obs_mu_ for the lifetime of the runner.

    size_t queue_pos_ = 0;
    uint64_t epoch_ = 0;
    uint64_t req_epoch_ = 0;
    velta_status last_status_ = VELTA_OK;
    bool has_active_chunk_ = false;
    bool has_pending_chunk_ = false;
    bool has_request_ = false;
    bool busy_ = false;
    bool stop_ = false;
};

}  // namespace velta
