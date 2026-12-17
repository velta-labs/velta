#include "velta_policy_runner.hpp"

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>

#include <chrono>
#include <cstdint>
#include <memory>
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

        char err[256] = {};
        if (async_mode_) {
            async_runner_ = std::make_unique<velta::AsyncPolicyRunner>(cfg);
            if (async_runner_->warmup(err, sizeof(err)) != VELTA_OK) {
                throw std::runtime_error(std::string("Warm-up failed: ") + err);
            }
        } else {
            sync_runner_ = std::make_unique<velta::PolicyRunner>(cfg);
            if (sync_runner_->warmup(err, sizeof(err)) != VELTA_OK) {
                throw std::runtime_error(std::string("Warm-up failed: ") + err);
            }
        }

        const auto &info = policy_info();
        action_msg_.data.assign(info.action_dim(), 0.0f);
        state_scratch_.assign(info.state_dim(), 0.0f);
        has_image_msg_.assign(info.num_cameras(), 0);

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
    const velta::PolicyRunner &policy_info() const noexcept {
        return async_mode_ ? async_runner_->runner() : *sync_runner_;
    }

    void on_joint_state(const sensor_msgs::msg::JointState &msg) {
        if (msg.position.size() < state_scratch_.size()) {
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "JointState has %zu positions, expected at least %zu",
                msg.position.size(), state_scratch_.size());
            return;
        }
        for (size_t i = 0; i < state_scratch_.size(); ++i) {
            state_scratch_[i] = static_cast<float>(msg.position[i]);
        }
        if (async_mode_) {
            async_runner_->set_state(state_scratch_.data(), state_scratch_.size());
        } else {
            sync_runner_->set_state(state_scratch_.data(), state_scratch_.size());
        }
        has_state_msg_ = true;
    }

    void on_image(size_t cam_idx, const sensor_msgs::msg::Image &msg) {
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
        has_image_msg_[cam_idx] = 1;
    }

    void on_control_tick() {
        if (policy_info().has_state() && !has_state_msg_) return;
        for (uint8_t ready : has_image_msg_) {
            if (!ready) return;
        }
        if (async_mode_) {
            bool stale = false;
            velta_status st = VELTA_OK;
            if (async_runner_->poll_step(action_msg_.data.data(), &stale, &st)) {
                action_pub_->publish(action_msg_);
            }
            if (st != VELTA_OK) {
                RCLCPP_ERROR_THROTTLE(
                    get_logger(), *get_clock(), 1000,
                    "Async velta_run failed (%d)", static_cast<int>(st));
            }
            return;
        }

        char err[256] = {};
        bool ran = false;
        const velta_status st =
            sync_runner_->step(action_msg_.data.data(), &ran, err, sizeof(err));
        if (st != VELTA_OK) {
            RCLCPP_ERROR_THROTTLE(
                get_logger(), *get_clock(), 1000, "velta_run failed (%d): %s",
                static_cast<int>(st), err);
            return;
        }
        action_pub_->publish(action_msg_);
    }

    bool async_mode_ = true;
    std::unique_ptr<velta::PolicyRunner> sync_runner_;
    std::unique_ptr<velta::AsyncPolicyRunner> async_runner_;
    std::vector<float> state_scratch_;
    std_msgs::msg::Float32MultiArray action_msg_;
    bool has_state_msg_ = false;
    std::vector<uint8_t> has_image_msg_;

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
