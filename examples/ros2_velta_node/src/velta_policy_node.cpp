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

        const double rate_hz = declare_parameter<double>("rate_hz", 50.0);
        const auto state_topic =
            declare_parameter<std::string>("state_topic", "/joint_states");
        const auto image_topic =
            declare_parameter<std::string>("image_topic", "/camera/image_raw");
        const auto action_topic =
            declare_parameter<std::string>("action_topic", "/velta/action");

        if (cfg.model_path.empty()) {
            throw std::invalid_argument(
                "model_path parameter is required (path to a compiled .velta policy)");
        }
        if (rate_hz <= 0.0) {
            throw std::invalid_argument("rate_hz parameter must be positive");
        }

        runner_ = std::make_unique<velta::PolicyRunner>(cfg);

        char err[256] = {};
        if (runner_->warmup(err, sizeof(err)) != VELTA_OK) {
            throw std::runtime_error(std::string("Warm-up failed: ") + err);
        }

        // Pre-size outbound message and scratch state buffer once at startup.
        action_msg_.data.assign(runner_->action_dim(), 0.0f);
        state_scratch_.assign(runner_->state_dim(), 0.0f);

        RCLCPP_INFO(
            get_logger(),
            "Loaded %s (velta %s, %s, params=%.2f MiB, arena=%.2f MiB, chunk=%zu, action_dim=%zu)",
            cfg.model_path.c_str(), velta_version(), velta_cpu_features(),
            static_cast<double>(runner_->parameter_bytes()) / (1024.0 * 1024.0),
            static_cast<double>(runner_->arena_bytes()) / (1024.0 * 1024.0),
            runner_->chunk_size(), runner_->action_dim());

        action_pub_ = create_publisher<std_msgs::msg::Float32MultiArray>(action_topic, 10);

        if (runner_->has_state()) {
            state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
                state_topic, rclcpp::SensorDataQoS(),
                [this](const sensor_msgs::msg::JointState::SharedPtr msg) {
                    on_joint_state(*msg);
                });
        }
        if (runner_->has_image()) {
            image_sub_ = create_subscription<sensor_msgs::msg::Image>(
                image_topic, rclcpp::SensorDataQoS(),
                [this](const sensor_msgs::msg::Image::SharedPtr msg) {
                    on_image(*msg);
                });
        }

        const auto period = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::duration<double>(1.0 / rate_hz));
        timer_ = create_wall_timer(period, [this]() { on_control_tick(); });
    }

private:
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
        runner_->set_state(state_scratch_.data(), state_scratch_.size());
        has_state_msg_ = true;
    }

    void on_image(const sensor_msgs::msg::Image &msg) {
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
        if (msg.data.size() < expected_bytes ||
            !runner_->set_image_hwc_u8(msg.data.data(), msg.width, msg.height,
                                       is_bgr8, row_stride)) {
            const auto shape = runner_->image_shape();
            RCLCPP_WARN_THROTTLE(
                get_logger(), *get_clock(), 5000,
                "Image %ux%u does not match model input %zux%zu",
                msg.width, msg.height, shape.width, shape.height);
            return;
        }
        has_image_msg_ = true;
    }

    void on_control_tick() {
        if ((runner_->has_state() && !has_state_msg_) ||
            (runner_->has_image() && !has_image_msg_)) {
            return;
        }
        char err[256] = {};
        bool ran = false;
        const velta_status st =
            runner_->step(action_msg_.data.data(), &ran, err, sizeof(err));
        if (st != VELTA_OK) {
            RCLCPP_ERROR_THROTTLE(
                get_logger(), *get_clock(), 1000, "velta_run failed (%d): %s",
                static_cast<int>(st), err);
            return;
        }
        action_pub_->publish(action_msg_);
    }

    std::unique_ptr<velta::PolicyRunner> runner_;
    std::vector<float> state_scratch_;
    std_msgs::msg::Float32MultiArray action_msg_;
    bool has_state_msg_ = false;
    bool has_image_msg_ = false;

    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr action_pub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr state_sub_;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_;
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
