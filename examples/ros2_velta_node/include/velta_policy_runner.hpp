#pragma once

#include "velta.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace velta {

struct RunnerConfig {
    std::string model_path;
    int32_t device = VELTA_DEVICE_CPU;
    int32_t mode = VELTA_MODE_EXACT;
    int threads = 1;
    // Number of actions to consume from each predicted chunk (0 = full chunk).
    size_t n_action_steps = 0;
    uint32_t seed = 0;
};

struct ImageShape {
    size_t channels = 0;
    size_t height = 0;
    size_t width = 0;
};

struct CameraSpec {
    std::string name;
    size_t input_idx = 0;
    ImageShape shape{};
};

// Zero-allocation real-time C++17 wrapper around a compiled .velta policy.
// Supports state-only, single-camera, and multi-camera policies. All input,
// output, and PRNG buffers are allocated once in the constructor; set_state(),
// set_image_hwc_u8(), step(), and reset() perform no heap allocations.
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
            }
        }

        // Fall back to positional 2D/4D float32 inputs for unnamed compiled models.
        if (state_idx_ == kNone) {
            for (size_t i = 0; i < n_in; ++i) {
                if (is_camera_input(i) || i == noise_idx_) continue;
                if (in_infos_[i].dtype == VELTA_DTYPE_F32 && in_infos_[i].ndim == 2) {
                    state_idx_ = i;
                    break;
                }
            }
        }
        if (cameras_.empty()) {
            for (size_t i = 0; i < n_in; ++i) {
                if (i == state_idx_ || i == noise_idx_) continue;
                if (in_infos_[i].dtype == VELTA_DTYPE_F32 && in_infos_[i].ndim == 4) {
                    add_camera("camera_" + std::to_string(cameras_.size()), i, in_infos_[i]);
                }
            }
        }

        if (state_idx_ != kNone) {
            const auto &t = in_infos_[state_idx_];
            if (t.dtype != VELTA_DTYPE_F32) {
                throw std::runtime_error("State input must be float32");
            }
            state_dim_ = t.nbytes / sizeof(float);
        }
        if (noise_idx_ != kNone && in_infos_[noise_idx_].dtype != VELTA_DTYPE_F32) {
            throw std::runtime_error("Noise input must be float32");
        }

        out_storage_.resize(n_out);
        out_ptrs_.resize(n_out);
        for (size_t i = 0; i < n_out; ++i) {
            const velta_tensor_info info = velta_program_output_info(program_.get(), i);
            out_storage_[i].assign(info.nbytes, 0);
            out_ptrs_[i] = out_storage_[i].data();
            const char *raw_name = velta_program_output_name(program_.get(), i);
            if (raw_name && std::strcmp(raw_name, "action") == 0) {
                action_out_idx_ = i;
            }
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

        n_action_steps_ = (cfg.n_action_steps == 0 || cfg.n_action_steps > chunk_size_)
                              ? chunk_size_
                              : cfg.n_action_steps;
    }

    bool has_state() const noexcept { return state_idx_ != kNone; }
    bool has_image() const noexcept { return !cameras_.empty(); }
    bool has_noise() const noexcept { return noise_idx_ != kNone; }
    size_t state_dim() const noexcept { return state_dim_; }
    size_t num_cameras() const noexcept { return cameras_.size(); }
    const CameraSpec &camera(size_t cam_idx) const { return cameras_.at(cam_idx); }
    ImageShape image_shape(size_t cam_idx = 0) const noexcept {
        return cam_idx < cameras_.size() ? cameras_[cam_idx].shape : ImageShape{};
    }
    size_t chunk_size() const noexcept { return chunk_size_; }
    size_t action_dim() const noexcept { return action_dim_; }
    size_t n_action_steps() const noexcept { return n_action_steps_; }
    size_t arena_bytes() const noexcept { return velta_program_arena_bytes(program_.get()); }
    size_t parameter_bytes() const noexcept {
        return velta_program_parameter_bytes(program_.get());
    }

    // Clear the action queue on episode reset without touching allocated buffers.
    void reset() noexcept { queue_pos_ = n_action_steps_; }

    // Copy a state vector (length == state_dim()) into the pre-allocated input buffer.
    bool set_state(const float *data, size_t count) noexcept {
        if (state_idx_ == kNone || !data || count != state_dim_) return false;
        std::memcpy(in_storage_[state_idx_].data(), data, count * sizeof(float));
        return true;
    }

    // Convert HWC uint8 RGB/BGR image into camera cam_idx's pre-allocated (1, 3, H, W)
    // float32 [0, 1] buffer. row_stride is bytes per row (0 defaults to width * 3).
    bool set_image_hwc_u8(size_t cam_idx, const uint8_t *hwc, size_t width, size_t height,
                          bool bgr = false, size_t row_stride = 0) noexcept {
        if (cam_idx >= cameras_.size() || !hwc) return false;
        const CameraSpec &cam = cameras_[cam_idx];
        if (cam.shape.channels != 3 || width != cam.shape.width ||
            height != cam.shape.height) {
            return false;
        }
        const size_t stride = row_stride ? row_stride : width * 3;
        if (stride < width * 3) return false;
        float *dst = reinterpret_cast<float *>(in_storage_[cam.input_idx].data());
        const size_t plane = width * height;
        constexpr float kScale = 1.0f / 255.0f;
        const size_t c0 = bgr ? 2 : 0;
        const size_t c2 = bgr ? 0 : 2;
        for (size_t y = 0; y < height; ++y) {
            const uint8_t *row = hwc + y * stride;
            const size_t dst_row = y * width;
            for (size_t x = 0; x < width; ++x) {
                const uint8_t *px = row + 3 * x;
                const size_t i = dst_row + x;
                dst[i] = static_cast<float>(px[c0]) * kScale;
                dst[plane + i] = static_cast<float>(px[1]) * kScale;
                dst[2 * plane + i] = static_cast<float>(px[c2]) * kScale;
            }
        }
        return true;
    }

    // Single-camera convenience overload (targets camera 0).
    bool set_image_hwc_u8(const uint8_t *hwc, size_t width, size_t height,
                          bool bgr = false, size_t row_stride = 0) noexcept {
        return set_image_hwc_u8(0, hwc, width, height, bgr, row_stride);
    }

    // Run one forward pass to fault pages and warm caches before starting the control timer.
    velta_status warmup(char *err = nullptr, size_t err_cap = 0) noexcept {
        if (noise_idx_ != kNone) fill_noise();
        velta_status st =
            velta_run(ctx_.get(), in_ptrs_.data(), out_ptrs_.data(), err, err_cap);
        queue_pos_ = n_action_steps_;
        return st;
    }

    // Produce one action vector (length == action_dim()) into action_out.
    // Runs velta_run only when the action chunk queue is empty.
    velta_status step(float *action_out, bool *ran_inference = nullptr,
                      char *err = nullptr, size_t err_cap = 0) noexcept {
        if (!action_out) return VELTA_ERR_INVALID_ARG;
        bool ran = false;
        if (queue_pos_ >= n_action_steps_) {
            if (noise_idx_ != kNone) fill_noise();
            velta_status st =
                velta_run(ctx_.get(), in_ptrs_.data(), out_ptrs_.data(), err, err_cap);
            if (st != VELTA_OK) return st;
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
        if (t.dtype != VELTA_DTYPE_F32 || t.ndim != 4 || t.shape[0] != 1) {
            throw std::runtime_error(
                "Image input '" + name + "' must be float32 (1, C, H, W)");
        }
        cameras_.push_back(CameraSpec{name, idx, ImageShape{t.shape[1], t.shape[2], t.shape[3]}});
    }

    // Deterministic, allocation-free Box-Muller standard normal fill.
    void fill_noise() noexcept {
        float *dst = reinterpret_cast<float *>(in_storage_[noise_idx_].data());
        const size_t n = in_infos_[noise_idx_].nbytes / sizeof(float);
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

    std::unique_ptr<velta_program, decltype(&velta_free)> program_;
    std::unique_ptr<velta_ctx, decltype(&velta_ctx_free)> ctx_;
    std::vector<std::vector<uint8_t>> in_storage_;
    std::vector<const void *> in_ptrs_;
    std::vector<velta_tensor_info> in_infos_;
    std::vector<std::vector<uint8_t>> out_storage_;
    std::vector<void *> out_ptrs_;

    size_t state_idx_ = kNone;
    std::vector<CameraSpec> cameras_;
    size_t noise_idx_ = kNone;
    size_t action_out_idx_ = 0;

    size_t state_dim_ = 0;
    size_t chunk_size_ = 1;
    size_t action_dim_ = 0;
    size_t n_action_steps_ = 1;
    size_t queue_pos_ = 1;
    std::mt19937 rng_;
};

}  // namespace velta
