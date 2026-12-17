# Changelog

All notable changes to Velta are documented here.

## Unreleased

### Runtime & Kernels
- Replaced OpenMP (`libgomp` / `libomp`) with a built-in zero-dependency C11 `pthread` worker pool ([`runtime/pool.c`](runtime/pool.c)) using cache-line-aligned per-worker generation slots, spin-then-park workers, non-blocking `trylock` for concurrent contexts, and `pthread_atfork` safety. Linux `libvelta.so.1` now links only `libm` and `libc`; macOS `libvelta.1.dylib` links only `/usr/lib/libSystem.B.dylib`.
- Added ARM64 DotProd (`vdotq_s32`) fast-mode Q8 and Q4 kernels ([`kernels/arm64/fast_sdot.c`](kernels/arm64/fast_sdot.c)) with runtime `HWCAP_ASIMDDP` / `FEAT_DotProd` detection and `VELTA_SDOT` control (1.7×–3.3× faster Q8/Q4 GEMM and GEMV on Apple M5).
- Upgraded `kernels/cuda` and `packaging/cuda` to compile multi-SM fatbins (`sm_80`, `sm_86`, `sm_87`, `sm_89`, `sm_90` on `x86_64`; `sm_87`, `sm_90` on `aarch64` Jetson Orin) plus forward-compatible `compute_90` PTX (`sm_90.ptx`), with automated CI wheel building and `cuobjdump` verification.
- Optimized Metal Q4 fast kernels ([`kernels/metal/shaders.metal`](kernels/metal/shaders.metal)): 8-lane-per-group vectorized `uchar4`/`ushort4` GEMV (+18% on Apple M5, now faster than Q8) and threadgroup-staged Q4 scale loads in `k_mma_lin_sub`.
- Added `make -C runtime install PREFIX=...` installing `velta.h`, `libvelta`, `velta-run`, `velta.pc` (`pkg-config`), and relocatable `VeltaConfig.cmake` (`find_package(Velta)` exporting `Velta::velta`).

### Verification, Flight Recorder & CLI
- Added `velta.FlightRecorder` (bounded ring-buffer `.vrec` binary flight log sealed with SHA-256), `velta replay` / `velta.replay()` (0-ULP bit-exact cross-hardware incident replay), and `velta audit` / `velta.audit()` (automated CI deployment gate checking `exact` vs `fast` drift, zero-NaN health, cross-device exact bit-match, and warm latency).

### LeRobot & PyTorch Frontend
- Generalized SmolVLA export beyond LIBERO-only shapes (arbitrary camera counts/resolutions with `ResizeWithPad`/`empty_cameras`, varying VLM depths, expert width multipliers, and attention modes) and lifted the Diffusion Policy `resize_shape` restriction.
- Added `n_obs_steps > 1` sliding-window observation history queuing and automatic standard normal `noise` sampling (with optional `seed`) to `velta.lerobot.VeltaPolicy`.
- Added PyTorch ingestion for frozen `float16`/`bfloat16` checkpoints and lowering for scalar `+`/`-`/`*`/`/`, binary `sub`, `Sigmoid`, `Hardswish`, `Hardsigmoid`, `clamp`/`clip`, `Softmax`/`F.softmax`, `Conv1d`, `ConvTranspose1d`, `F.pad`, `GroupNorm`, `BatchNorm1d`, `AvgPool2d`, `F.layer_norm`, `F.group_norm`, and `F.interpolate` / `nn.Upsample` (`nearest`, `linear`, `bilinear`).

### Examples & Release Automation
- Added buildable multi-camera ROS 2 (`rclcpp`) C++17 policy node in [`examples/ros2_velta_node/`](examples/ros2_velta_node/README.md) with `AsyncPolicyRunner` (background inference thread + double-buffered chunk handoff), automatic metadata `n_action_steps` parsing, 5D `n_obs_steps > 1` observation history, zero-alloc bilinear camera resize, dynamic `tokens` support, and `find_package(Velta)` integration.
- Added tag-triggered [`.github/workflows/release.yml`](.github/workflows/release.yml) building all 5 platform wheels (`linux-x86_64`, `linux-aarch64`, `macos-arm64` with Metal, `velta-cuda` `x86_64` & `aarch64`) plus source distribution, SHA-256 checksums, GitHub Release upload, and optional PyPI Trusted Publishing.

## 0.1.0

- Initial public release of Velta: PyTorch & tinygrad compiler, `.velta` v1 single-file format, bit-exact `bf16-int8` and draft `bf16-int4` arithmetic, x86 AVX2/AVX-VNNI, ARM64 NEON, CUDA, and Apple Metal backends, LeRobot ACT / Diffusion / SmolVLA / PI0 / PI0.5 export, and `velta-run` standalone CLI.
