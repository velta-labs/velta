<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.png">
    <img src="docs/assets/banner-light.png" alt="Velta" width="100%">
  </picture>
</p>

<p align="center">
  <strong>Single-file inference for robots&nbsp;and&nbsp;edge&nbsp;devices.</strong>
</p>

<p align="center">
  <a href="docs/manifesto.md">Why Velta</a> &ensp;
  <a href="https://velta.sh">Website</a> &ensp;
  <a href="docs/reference.md">Reference</a> &ensp;
  <a href="docs/architecture.md">Architecture</a> &ensp;
  <a href="https://huggingface.co/velta-labs">Models</a>&nbsp;&nbsp;&nbsp;&nbsp;<a href="LICENSE">Apache&#8209;2.0</a>
</p>

<br/>

Velta compiles a PyTorch or tinygrad model into one `.velta` file and runs it with a zero-dependency C11 runtime (`libvelta`, `velta-run`) or from Python with NumPy alone. No framework at deployment time, no hand-written C++ ports, and no heap allocations inside the CPU control loop.

- **Whole robot policies in one file.** Export LeRobot ACT, Diffusion Policy, SmolVLA, PI0, and PI0.5 checkpoints—including image preprocessing, normalization, shared vision backbones, and unrolled flow/diffusion steps—into one self-describing `.velta` file.
- **Exact and fast modes on the same file.** `exact` matches the specified [BF16/INT8 arithmetic](docs/arithmetic.md) bit for bit across x86, ARM64, CUDA, and Apple Metal. `fast` enables AVX-VNNI, ARM64 DotProd (`sdot`) and NEON FMA, CUDA Tensor Cores, and Metal SIMD-group matrices.
- **Small footprint.** 8-bit weights cut parameter size ~4× (draft 4-bit cuts eligible linear layers ~8×). Multi-threading uses a built-in C11 `pthread` worker pool (no `libgomp` or `libomp` dependency), Linux CPU wheels stay under 1 MiB, macOS ARM64 wheels bundle Metal, and `velta-run` needs no Python at all.

The [v1 binary format](docs/architecture.md#the-velta-file) is in active pre-1.0 refinement (`0.1.0`). Policy files embed named inputs, outputs, and `n_action_steps` so `velta.lerobot.VeltaPolicy` can load a file without consulting the original training repo.

## Quick start

For NumPy-only deployment, grab a prebuilt wheel for Linux x86-64, Linux ARM64, macOS Apple silicon (with bundled Metal), or CUDA from [GitHub Releases (`v0.1.0`)](https://github.com/velta-labs/velta/releases/tag/v0.1.0), and try ready-to-run `.velta` robot policies from [Hugging Face](https://huggingface.co/velta-labs).

To compile models or develop from source (Python 3.10+ and [uv](https://docs.astral.sh/uv/getting-started/installation/)):

```sh
git clone https://github.com/velta-labs/velta.git
cd velta
uv venv --python 3.12
uv pip install --torch-backend=cpu -e '.[torch]'
source .venv/bin/activate
make -C runtime          # builds libvelta and velta-run
```

On Apple silicon, add `make -C kernels/metal` for Metal GPU execution. On NVIDIA GPUs (`sm_80`–`sm_90` + PTX), run `make -C kernels/cuda`.

### Compile and run from Python

```python
import torch
import velta

model = torch.nn.Sequential(torch.nn.Linear(4, 4), torch.nn.ReLU()).eval()
x = torch.ones(1, 4)

program = velta.compile(model, (x,), arithmetic="bf16-int8")
program.save("model.velta")
```

Run the saved file anywhere with only Velta and NumPy:

```python
import numpy as np
import velta

program = velta.load("model.velta")
print(program(np.ones((1, 4), np.float32)))
```

Check detected hardware and benchmark a file with generated inputs:

```sh
velta doctor
velta bench model.velta
```

Or compile, inspect, and run from the command line:

```sh
velta compile examples.linear:make_model --input 1,3 -o linear.velta
velta info linear.velta
python -c 'import numpy as np; np.savez("inputs.npz", np.ones((1, 3), "f4"))'
velta run linear.velta inputs.npz
```

Saving refuses to overwrite existing files by default; pass `overwrite=True` or `--overwrite` to replace atomically.

### Export a LeRobot policy

With Python 3.12+:

```sh
uv pip install --torch-backend=cpu -e '.[lerobot]'
velta export lerobot ./act -o act.velta --arithmetic bf16-int8
velta export lerobot HuggingFaceVLA/smolvla_libero --task "pick up the bowl" -o pick.velta
```

Export verifies outputs against LeRobot before writing the file. Pass `--calibration frames.npz` for GPTQ and `--eval heldout.npz` to measure error on your own observations. Run the resulting file with only NumPy and Velta:

```python
from velta.lerobot import VeltaPolicy

policy = VeltaPolicy("act.velta")
policy.reset()
action = policy.select_action(
    {
        "observation.images.top": frame,
        "observation.state": state,
    }
)
```

### Embed in C or C++

Build `libvelta` with `make -C runtime`, include [`runtime/velta.h`](runtime/velta.h), and reuse one context across control ticks:

```c
velta_program *p = velta_load_file("act.velta", err, sizeof err);
velta_ctx_options opts = velta_ctx_options_default();
opts.threads = 4;
velta_ctx *ctx = velta_ctx_create(p, &opts, err, sizeof err);

while (running) {
    velta_run(ctx, inputs, outputs, err, sizeof err);
}

velta_ctx_free(ctx);
velta_free(p);
```

Install headers, library, `velta.pc`, and CMake `Velta::velta` config with `make -C runtime install PREFIX=/usr/local`. See [`examples/cpp_minimal.cpp`](examples/cpp_minimal.cpp) for a standalone C++17 runner and [`examples/ros2_velta_node/`](examples/ros2_velta_node/README.md) for a buildable multi-camera ROS 2 (`rclcpp`) policy node.

## Performance

Median latency measured with standalone `velta-run bench` on single-file `bf16-int8` robot policies.

**Desktop x86-64 and NVIDIA CUDA** (Intel Core i7-12700KF, 8 threads with AVX-VNNI; NVIDIA GeForce RTX 3090; 10–30 warm runs):

| Policy | File size | CPU 8T exact | CPU 8T fast | CPU RSS | RTX 3090 exact | RTX 3090 fast |
|---|---:|---:|---:|---:|---:|---:|
| ACT | 33.4 MiB | 52.2 ms | 28.6 ms | 55.6 MiB | 8.17 ms | 2.39 ms |
| SmolVLA (10 steps) | 481.8 MiB | 936 ms | 436 ms | 514.2 MiB | 142.4 ms | 55.7 ms |

**Apple Silicon and Edge ARM64** (fanless Apple M5 MacBook Air with Metal GPU; Raspberry Pi 4 Model B, 4-core Cortex-A72, 2 GB RAM):

| Device | Policy | Exact | Fast | Notes |
|---|---|---:|---:|---|
| Apple M5 (Metal GPU) | ACT (33.4 MiB) | 44.1 ms | **18.7 ms** (53.6 Hz) | 5.9× faster than M5 CPU 8T fast (109.6 ms) |
| Apple M5 (Metal GPU) | SmolVLA 10-step (`bf16-int8`) | 1,908 ms | **337 ms** (3.0 Hz) | `bf16-int4` fast: 370 ms |
| Raspberry Pi 4 (4T CPU) | ACT (33.4 MiB) | 1,923 ms | **1,413 ms** | **50.9 MiB** peak RSS; 14.1 ms/action over a 100-step chunk |

Exact outputs match bit for bit across Linux x86-64 CPU, RTX 3090 CUDA, Apple M5 CPU, Apple M5 Metal, and Raspberry Pi 4 ARM64. See [`bench/README.md`](bench/README.md) to reproduce benchmarks and fuzz checks.

## Accuracy

Closed-loop simulation success from paired starts on an RTX 3090 using one whole-policy `.velta` file per checkpoint or instruction. INT8 uses round-to-nearest; INT4 uses GPTQ with 30 separate ACT frames or 16 recorded LIBERO frames.

| Policy | Starts | LeRobot (PyTorch) | INT8 exact | INT8 fast | INT4 exact | INT4 fast |
|---|---:|---:|---:|---:|---:|---:|
| ACT, TransferCube | 500 | 416 | 412 | 415 | 419 | 411 |
| SmolVLA, LIBERO-Spatial | 50 | 28 | 28 | 28 | 24 | 26 |

The paired INT4 rows above were measured before the quantizer switched to the full signed `[-8, 7]` nibble range, which lowered held-out numerical error; both 4-bit simulations will be rerun before finalizing `bf16-int4`.

ACT uses seeds 1000–1499 and up to 400 actions. SmolVLA uses states 0–4 across ten tasks, ten flow steps, and ten actions per chunk. With 50 starts, statistical uncertainty is wide: for INT4 exact, the −8 pp difference from LeRobot has a paired 95% bootstrap interval of −24 to +8 pp.

Earlier evaluations with preprocessing and postprocessing outside the compiled graph used the same 500 ACT starts and 15 states per task for SmolVLA:

| Policy | Starts | LeRobot (PyTorch) | Velta float32 | Velta INT8 |
|---|---:|---:|---:|---:|
| ACT, TransferCube | 500 | 416 | 416 | 421 with GPTQ, 409 without |
| SmolVLA, LIBERO-Spatial | 150 | 91 | 87 | 93 |

## Supported models and hardware

| Family | Verified models |
|---|---|
| Robot policies | [ACT](examples/act.py) (single and multi-camera), [Diffusion Policy](examples/diffusion.py), [SmolVLA](examples/smolvla.py), [PI0 / PI0.5](examples/pi0.py), [FetchReach](examples/fetch_reach.py) |
| Image classifiers | MobileNetV2, MobileNetV3, ResNet-18, RegNetX-400MF, ViT-B/16 |
| Language models | SmolLM2-135M, GPT-2, OPT-125M, Qwen2.5-0.5B |

Any static-shape PyTorch or tinygrad model built from the [supported operations](docs/reference.md#supported-operations) compiles.

| Hardware | Support |
|---|---|
| x86-64 CPUs (AVX2, FMA, AVX-VNNI) | `exact` and `fast` (INT8 & INT4), automatic AVX-VNNI dispatch |
| NVIDIA GPUs (CUDA `sm_80`–`sm_90` + PTX) | `exact` and `fast` (INT8 & INT4), verified on RTX 3090 |
| Apple silicon (macOS 15+, NEON/DotProd & Metal) | `exact` and `fast` (INT8 & INT4, `sdot` CPU & Metal GPU), verified on Apple M5 |
| Linux ARM64 CPUs (Raspberry Pi, Jetson) | NEON & DotProd (`sdot`) `exact` and `fast` (INT8 & INT4), verified on Raspberry Pi 4 |

## Documentation

- [Architecture](docs/architecture.md) — compiler pipeline, `.velta` v1 binary format, arena planner, and backend design.
- [Reference](docs/reference.md) — Python API, supported ops, CLI, LeRobot export, and C++/ROS 2 embedding.
- [BF16/INT8 arithmetic](docs/arithmetic.md) — sealed bit-exact rules for 8-bit mode.
- [BF16/INT4 arithmetic (draft)](docs/arithmetic-int4.md) — group-64 4-bit specification.
- [Benchmarks and fuzzing](bench/README.md) — correctness gates, fuzzing, and `python -m bench.report`.
- [CUDA packaging](packaging/cuda/README.md) — building the standalone `velta-cuda` wheel.
- [Contributing](CONTRIBUTING.md) — local setup, test suites, kernel rules, and adding policy adapters.
- [`examples/`](examples/) — runnable models from a single linear layer to SmolVLA and C++17.

## Roadmap

- Hardware measurements on Raspberry Pi 5 and Jetson Orin (`sm_87`).
- Full 4-bit closed-loop re-evaluation and sealing of `bf16-int4`.
- Frozen `.velta` v1 specification and PyPI wheel releases (Linux x86-64/ARM64, macOS ARM64 with Metal, Linux `velta-cuda`).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, fuzzing, and benchmarking. Before opening a pull request, run `DEV=CPU .venv/bin/python -m unittest`, `make -C runtime asan`, and `ruff check . && ruff format --check .`. Engineering conventions live in [AGENTS.md](AGENTS.md).

## License

[Apache-2.0](LICENSE)
