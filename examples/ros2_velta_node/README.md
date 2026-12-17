# ROS 2 C++ Policy Node

A minimal ROS 2 (`rclcpp`) C++17 node that loads a compiled `.velta` policy through `velta.h` and executes it in a fixed-rate control loop with zero heap allocation per tick.

## What is included

- `include/velta_policy_runner.hpp` — header-only C++17 RAII wrapper around `velta.h`. Allocates all input, output, and PRNG buffers once at startup, discovers single- and multi-camera `observation.images.*` inputs automatically, converts `rgb8`/`bgr8` frames directly into each camera's `(1, 3, H, W)` float32 buffer, and manages an action-chunk queue.
- `src/velta_policy_node.cpp` — ROS 2 node subscribing to `sensor_msgs/msg/JointState` and one or more `sensor_msgs/msg/Image` topics and publishing `std_msgs/msg/Float32MultiArray` actions.
- `CMakeLists.txt` and `package.xml` — `ament_cmake` package supporting both `find_package(Velta)` (after `make -C runtime install`) and direct in-tree builds.

## Build

1. Build or install the Velta C runtime:

```bash
make -C runtime install PREFIX=/usr/local
# Or build in-tree without installing: make -C runtime
```

2. Build the ROS 2 package from the repository root (with your ROS 2 environment sourced, e.g. Jazzy or Humble):

```bash
colcon build --paths examples/ros2_velta_node
# Or against an in-tree runtime: --cmake-args -DVELTA_PREFIX=$PWD/runtime
source install/setup.bash
```

## Run

Export any policy to a `.velta` file:

```bash
velta export lerobot ./my-checkpoint -o policy.velta --arithmetic bf16-int8
```

Launch the node (single camera):

```bash
ros2 run velta_policy_node velta_policy_node --ros-args \
  -p model_path:=$PWD/policy.velta \
  -p device:=cpu \
  -p mode:=fast \
  -p threads:=4 \
  -p rate_hz:=50.0 \
  -p n_action_steps:=25
```

Multi-camera policies (such as 2-camera ACT or 3-camera SmolVLA) subscribe to `/camera/<name>/image_raw` by default, or accept an explicit list via `image_topics`:

```bash
ros2 run velta_policy_node velta_policy_node --ros-args \
  -p model_path:=$PWD/smolvla.velta \
  -p "image_topics:=['/cam_top/image_raw','/cam_wrist/image_raw']"
```

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `model_path` | *(required)* | Path to a compiled `.velta` policy file |
| `device` | `cpu` | Execution device: `cpu`, `cuda`, or `metal` |
| `mode` | `exact` | Execution mode: `exact` or `fast` |
| `threads` | `1` | CPU worker threads |
| `rate_hz` | `50.0` | Control loop frequency in Hz |
| `n_action_steps` | `0` | Actions consumed per predicted chunk (`0` uses the full chunk) |
| `seed` | `0` | PRNG seed for policies with a `noise` input |
| `state_topic` | `/joint_states` | `sensor_msgs/msg/JointState` input topic |
| `image_topic` | `/camera/image_raw` | Single-camera `sensor_msgs/msg/Image` topic (`rgb8`/`bgr8`) |
| `image_topics` | `[]` | Explicit topic list for multi-camera policies (matches model camera order) |
| `action_topic` | `/velta/action` | `std_msgs/msg/Float32MultiArray` output topic |
