#include "velta_policy_runner.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int32_t parse_device(const std::string &name) {
    if (name == "cpu") return VELTA_DEVICE_CPU;
    if (name == "cuda") return VELTA_DEVICE_CUDA;
    if (name == "metal") return VELTA_DEVICE_METAL;
    throw std::invalid_argument("Unsupported device parameter: " + name);
}

int32_t parse_mode(const std::string &name) {
    if (name == "exact") return VELTA_MODE_EXACT;
    if (name == "fast") return VELTA_MODE_FAST;
    throw std::invalid_argument("Unsupported mode parameter: " + name);
}

std::string default_camera_topic(const std::string &input_name) {
    constexpr const char *kPrefix = "observation.images.";
    std::string suffix = input_name;
    if (suffix.rfind(kPrefix, 0) == 0) {
        suffix.erase(0, std::char_traits<char>::length(kPrefix));
    }
    return "/camera/" + suffix + "/image_raw";
}

}  // namespace

class VeltaPolicyNode : public rclcpp::Node {
public:
    VeltaPolicyNode() : Node("velta_policy_node") {
        velta::RunnerConfig cfg;
        cfg.model_path = declare_parameter<std::string>("model_path", "");
        cfg.device = parse_device(declare_parameter<std::string>("device", "cpu"));
        cfg.mode = parse_mode(declare_parameter<std::string>("mode", "exact"));
        cfg.threads = declare_parameter<int>("threads", 1);
        cfg.n_action_steps =
            static_cast<size_t>(declare_parameter<int>("n_action_steps", 0));
        cfg.seed = static_cast<uint32_t>(declare_parameter<int>("seed", 0));

        const int max_stale_steps = declare_parameter<int>("max_stale_steps", 0);
        if (max_stale_steps < 0) {
            throw std::invalid_argument("max_stale_steps must be nonnegative");
        }
        cfg.max_stale_steps = static_cast<size_t>(max_stale_steps);
        max_obs_age_ms_ = declare_parameter<double>("max_obs_age_ms", 200.0);
        if (!std::isfinite(max_obs_age_ms_)) {
            throw std::invalid_argument("max_obs_age_ms must be finite");
        }

        async_mode_ = declare_parameter<bool>("async_inference", true);
        const double rate_hz = declare_parameter<double>("rate_hz", 50.0);
        const auto state_topic =
            declare_parameter<std::string>("state_topic", "/joint_states");
        const auto image_topic =
            declare_parameter<std::string>("image_topic", "/camera/image_raw");
        const auto image_topics = declare_parameter<std::vector<std::string>>(
            "image_topics", std::vector<std::string>{});
        const auto action_topic =
            declare_parameter<std::string>("action_topic", "/velta/action");

        if (cfg.model_path.empty()) {
            throw std::invalid_argument(
                "model_path parameter is required (path to a compiled .velta policy)");
        }
        if (rate_hz <= 0.0) {
            throw std::invalid_argument("rate_hz parameter must be positive");
        }

        if (async_mode_) {
            async_runner_ = std::make_unique<velta::AsyncPolicyRunner>(cfg);
        } else {
            sync_runner_ = std::make_unique<velta::PolicyRunner>(cfg);
        }

        const auto &info = policy_info();
        if (info.has_tokens()) {
            throw std::runtime_error("Unsupported input 'tokens': the node cannot supply token IDs");
        }
        char err[256] = {};
        const velta_status st = async_mode_ ? async_runner_->warmup(err, sizeof(err))
                                            : sync_runner_->warmup(err, sizeof(err));
        if (st != VELTA_OK) {
            throw std::runtime_error(std::string("Warm-up failed: ") + err);
        }
        action_msg_.data.assign(info.action_dim(), 0.0f);
        state_scratch_.assign(info.state_dim(), 0.0f);
        image_times_.resize(info.num_cameras());

        RCLCPP_INFO(
            get_logger(),
            "Loaded %s (velta %s, %s, async=%s, params=%.2f MiB, arena=%.2f MiB, "
            "cameras=%zu, obs_steps=%zu, chunk=%zu, action_steps=%zu, action_dim=%zu)",
            cfg.model_path.c_str(), velta_version(), velta_cpu_features(),
            async_mode_ ? "true" : "false",
            static_cast<double>(info.parameter_bytes()) / (1024.0 * 1024.0),
            static_cast<double>(info.arena_bytes()) / (1024.0 * 1024.0),
            info.num_cameras(), info.n_obs_steps(), info.chunk_size(),
            info.n_action_steps(), info.action_dim());

        action_pub_ = create_publisher<std_msgs::msg::Float32MultiArray>(action_topic, 10);

        if (info.has_state()) {
            state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
                state_topic, rclcpp::SensorDataQoS(),
                [this](const sensor_msgs::msg::JointState::SharedPtr msg) {
                    on_joint_state(*msg);
                });
        }

        const size_t n_cams = info.num_cameras();
        if (!image_topics.empty() && image_topics.size() != n_cams) {
            throw std::invalid_argument(
                "image_topics length (" + std::to_string(image_topics.size()) +
                ") must match model camera count (" + std::to_string(n_cams) + ")");
        }
        image_subs_.reserve(n_cams);
        for (size_t i = 0; i < n_cams; ++i) {
            std::string topic;
            if (!image_topics.empty()) {
                topic = image_topics[i];
            } else if (n_cams == 1) {
                topic = image_topic;
            } else {
                topic = default_camera_topic(info.camera(i).name);
            }
            RCLCPP_INFO(get_logger(), "Camera %zu (%s) -> %s",
                        i, info.camera(i).name.c_str(), topic.c_str());
            image_subs_.push_back(create_subscription<sensor_msgs::msg::Image>(
                topic, rclcpp::SensorDataQoS(),
                [this, i](const sensor_msgs::msg::Image::SharedPtr msg) {
                    on_image(i, *msg);
                }));
        }

        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz));
        timer_ = create_wall_timer(period, [this]() { on_control_tick(); });
    }

private:
    using Clock = std::chrono::steady_clock;
    using ReceiptTime = std::optional<Clock::time_point>;

    const velta::PolicyRunner &policy_info() const noexcept {
        return async_mode_ ? async_runner_->runner() : *sync_runner_;
    }

    bool expired_at(const ReceiptTime &time, Clock::time_point now) const noexcept {
        return time && max_obs_age_ms_ > 0.0 &&
               now - *time > std::chrono::duration<double, std::milli>(max_obs_age_ms_);
    }

    void reset_for_gap() {
        if (async_mode_) async_runner_->reset();
        else sync_runner_->reset();
        observations_active_ = false;
    }

    void on_joint_state(const sensor_msgs::msg::JointState &msg) {
        const auto received = Clock::now();
        if (msg.position.size() < state_scratch_.size()) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "JointState has %zu positions, expected at least %zu",
                msg.position.size(), state_scratch_.size());
            return;
        }
        for (size_t i = 0; i < state_scratch_.size(); ++i) {
            if (!std::isfinite(static_cast<float>(msg.position[i]))) {
                RCLCPP_WARN_THROTTLE(
                    get_logger(), *get_clock(), 1000,
                    "JointState position[%zu] is non-finite, ignoring message", i);
                return;
            }
        }
        for (size_t i = 0; i < state_scratch_.size(); ++i) {
            state_scratch_[i] = static_cast<float>(msg.position[i]);
        }
        if (observations_active_ && expired_at(state_time_, received)) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 1000,
                "Joint state recovered after timeout gap, resetting policy queue");
            reset_for_gap();
        }
        if (async_mode_) {
            async_runner_->set_state(state_scratch_.data(), state_scratch_.size());
        } else {
            sync_runner_->set_state(state_scratch_.data(), state_scratch_.size());
        }
        state_time_ = received;
    }

    void on_image(size_t cam_idx, const sensor_msgs::msg::Image &msg) {
        const auto received = Clock::now();
        const bool is_rgb8 = (msg.encoding == "rgb8");
        const bool is_bgr8 = (msg.encoding == "bgr8");
        if (!is_rgb8 && !is_bgr8) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "Expected rgb8 or bgr8 image encoding, got '%s'",
                msg.encoding.c_str());
            return;
        }
        const size_t row_stride = msg.step ? static_cast<size_t>(msg.step)
                                           : static_cast<size_t>(msg.width) * 3;
        const size_t expected_bytes = row_stride * static_cast<size_t>(msg.height);
        if (msg.data.size() < expected_bytes) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "Camera %zu image buffer truncated (%zu < %zu bytes)",
                cam_idx, msg.data.size(), expected_bytes);
            return;
        }
        if (observations_active_ && expired_at(image_times_[cam_idx], received)) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 1000,
                "Camera %zu recovered after timeout gap, resetting policy queue", cam_idx);
            reset_for_gap();
        }
        const bool ok =
            async_mode_
                ? async_runner_->set_image_hwc_u8(
                      cam_idx, msg.data.data(), msg.width, msg.height, is_bgr8, row_stride)
                : sync_runner_->set_image_hwc_u8(
                      cam_idx, msg.data.data(), msg.width, msg.height, is_bgr8, row_stride);
        if (!ok) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "Failed to ingest camera %zu image %ux%u",
                cam_idx, msg.width, msg.height);
            return;
        }
        image_times_[cam_idx] = received;
    }

    bool observations_ready() {
        const auto now = Clock::now();
        bool ready = !policy_info().has_state() || state_time_.has_value();
        if (expired_at(state_time_, now)) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                                  "Joint state timed out, withholding actions");
            ready = false;
        }
        for (size_t i = 0; i < image_times_.size(); ++i) {
            if (!image_times_[i]) {
                ready = false;
            } else if (expired_at(image_times_[i], now)) {
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                                      "Camera %zu timed out, withholding actions", i);
                ready = false;
            }
        }
        if (!ready && observations_active_) {
            // Discard queued actions, history and in-flight results from before the gap.
            reset_for_gap();
        }
        observations_active_ = ready;
        return ready;
    }

    void on_control_tick() {
        if (!observations_ready()) return;

        char err[256] = {};
        velta_status st = VELTA_OK;
        bool stale = false;
        bool produced = true;
        if (async_mode_) {
            produced = async_runner_->poll_step(action_msg_.data.data(), &stale, &st);
        } else {
            st = sync_runner_->step(action_msg_.data.data(), nullptr, err, sizeof(err));
        }
        if (st != VELTA_OK) {
            RCLCPP_ERROR_THROTTLE(
                get_logger(), *get_clock(), 1000, "Policy inference failed (%d) %s",
                static_cast<int>(st), err);
            return;
        }
        if (!produced) {
            if (stale) {
                RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                                      "Action chunk exhausted, withholding actions");
            }
            return;
        }
        if (!velta::detail::finite_actions(action_msg_.data.data(), action_msg_.data.size())) {
            RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 1000,
                                  "Non-finite action, withholding actions");
            return;
        }
        // A synchronous inference or a delayed tick can cross the observation deadline.
        if (observations_ready()) action_pub_->publish(action_msg_);
    }

    bool async_mode_ = true;
    std::unique_ptr<velta::PolicyRunner> sync_runner_;
    std::unique_ptr<velta::AsyncPolicyRunner> async_runner_;
    std::vector<float> state_scratch_;
    std_msgs::msg::Float32MultiArray action_msg_;
    double max_obs_age_ms_ = 200.0;
    ReceiptTime state_time_;
    std::vector<ReceiptTime> image_times_;
    bool observations_active_ = false;

    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr action_pub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr state_sub_;
    std::vector<rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr> image_subs_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    try {
        rclcpp::spin(std::make_shared<VeltaPolicyNode>());
    } catch (const std::exception &ex) {
        RCLCPP_FATAL(rclcpp::get_logger("velta_policy_node"), "%s", ex.what());
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
    return 0;
}
