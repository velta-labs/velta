# ROS 2 C++ Policy Node

A minimal ROS 2 (`rclcpp`) C++17 node that loads a compiled `.velta` policy through `velta.h` and executes it in a fixed-rate control loop with zero heap allocation per tick.

## What is included

- `include/velta_policy_runner.hpp` — header-only C++17 RAII wrapper (`velta::PolicyRunner` and `velta::AsyncPolicyRunner`) around `velta.h`:
  - Allocates all input, output, history, and PRNG buffers once at startup.
  - Auto-reads `n_action_steps` from embedded `.velta` metadata JSON.
  - Supports single- and multi-camera policies, `n_obs_steps > 1` sliding observation windows (5D Diffusion image history + 3D state history), dynamic `int32` `tokens` inputs, and allocation-free bilinear resizing when camera resolution differs from the model input.
  - `AsyncPolicyRunner` runs `velta_run()` on a dedicated background thread with double-buffered chunk handoff and automatic prefetch so slow VLAs never stall ROS 2 sensor callbacks or high-rate control timers.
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

Export a supported policy to a `.velta` file:

```bash
velta export lerobot ./my-checkpoint -o policy.velta --arithmetic bf16-int8
```

Launch the node (async inference enabled by default):

```bash
ros2 run velta_policy_node velta_policy_node --ros-args \
  -p model_path:=$PWD/policy.velta \
  -p device:=cpu \
  -p mode:=fast \
  -p threads:=4 \
  -p rate_hz:=50.0
```

Multi-camera policies (such as 2-camera ACT or 3-camera SmolVLA) subscribe to `/camera/<name>/image_raw` by default, or accept an explicit list via `image_topics`:

```bash
ros2 run velta_policy_node velta_policy_node --ros-args \
  -p model_path:=$PWD/smolvla.velta \
  -p "image_topics:=['/cam_top/image_raw','/cam_wrist/image_raw']"
```

### Startup checks and safe stopping

The runner binds `observation.state`, three-channel `observation.images.*` cameras, generated `noise`, and `int32` `tokens`. Only unnamed inputs can use the positional state and camera fallback. Startup fails with the input index and available name for any unbound tensor, including `observation.environment_state`. The ROS 2 node also rejects `tokens` because it has no source of token IDs. Custom C++ integrations can call `set_tokens()` on the runner. Call async `warmup()` before the first `poll_step()`.

The node waits for the first valid message from every required sensor. It measures age from local receipt with a steady clock, independently for joint state and each camera. A timeout discards observation history, queued actions and outstanding predictions. Publication resumes once all required observations are fresh and a new prediction is ready.

Inference errors, non-finite actions and exhausted repeat budgets also stop publication and produce throttled error logs. **Stopping publication sends no brake or zero command.** Configure the downstream controller to stop safely if commands cease.

### Parameters

| Parameter | Default | Description |
|---|---|---|
| `model_path` | *(required)* | Path to a compiled `.velta` policy file |
| `device` | `cpu` | Execution device: `cpu`, `cuda`, or `metal` |
| `mode` | `exact` | Execution mode: `exact` or `fast` |
| `threads` | `1` | CPU worker threads |
| `async_inference` | `true` | Run `velta_run` on a background thread with double-buffered chunk handoff |
| `rate_hz` | `50.0` | Control loop frequency in Hz |
| `n_action_steps` | `0` | Actions consumed per predicted chunk (`0` uses embedded metadata or full chunk) |
| `max_obs_age_ms` | `200.0` | Maximum age in milliseconds of each required observation. Values ≤ 0 disable the timeout but still require the first message. |
| `max_stale_steps` | `0` | Maximum additional async ticks that may repeat the last action while waiting for a new chunk. Zero stops publication immediately at exhaustion. |
| `seed` | `0` | PRNG seed for policies with a `noise` input |
| `state_topic` | `/joint_states` | `sensor_msgs/msg/JointState` input topic |
| `image_topic` | `/camera/image_raw` | Single-camera `sensor_msgs/msg/Image` topic (`rgb8`/`bgr8`) |
| `image_topics` | `[]` | Explicit topic list for multi-camera policies (matches model camera order) |
| `action_topic` | `/velta/action` | `std_msgs/msg/Float32MultiArray` output topic |
