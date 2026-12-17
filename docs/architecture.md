# Architecture

Velta compiles a static neural network into one `.velta` file and runs it in a C11 runtime with no framework dependencies. This document covers how the compiler, binary format, planner, runtime, and backends fit together. For API signatures and CLI flags, see the [reference](reference.md).

## Pipeline

```mermaid
flowchart LR
    A["PyTorch<br/>tinygrad<br/>LeRobot policies"] --> B["velta/<br/>tracer, static planner,<br/>quantizer"]
    B --> C[".velta file<br/>JSON header + weights<br/>+ SHA-256, mapped with mmap"]
    C --> D["runtime/<br/>C11 loader, planner,<br/>scratch arena"]
    C --> E["velta/_cpu.py<br/>NumPy reference"]
    D --> F["CPU kernels<br/>x86 AVX2, FMA, AVX-VNNI<br/>ARM64 NEON, DotProd"]
    D --> G["GPU plugins<br/>NVIDIA CUDA · Apple Metal"]
    E -. "tolerance checks" .- G
    E -. "bit-exact checks<br/>bench/fuzz.py" .- F
```

1. **Trace.** A frontend runs the model on example inputs and records a flat graph of [supported operations](reference.md#supported-operations) through [`velta/_builder.py`](../velta/_builder.py). PyTorch traces with `torch.fx` ([`_torch.py`](../velta/_torch.py)); tinygrad intercepts lazy tensor ops ([`_tinygrad.py`](../velta/_tinygrad.py)). LeRobot adapters in [`velta/lerobot/`](../velta/lerobot/) wrap full policies as standard PyTorch modules before tracing.
2. **Infer and plan.** [`velta/_core.py`](../velta/_core.py) freezes parameters, validates shapes and dtypes via [`_infer.py`](../velta/_infer.py), computes value lifetimes, and lays out a single static activation buffer (the *arena*) via [`_plan.py`](../velta/_plan.py).
3. **Quantize (optional).** In `bf16-int8` and `bf16-int4` modes, [`_bf16.py`](../velta/_bf16.py) encodes weights to 8-bit or group-64 4-bit codes with scales. If calibration samples are supplied, [`_gptq.py`](../velta/_gptq.py) fits projection codes to minimize output error.
4. **Serialize.** [`_format.py`](../velta/_format.py) writes the self-contained v1 binary with a 64-byte-aligned tensor table and a trailing SHA-256 digest.
5. **Execute.** [`_program.py`](../velta/_program.py) resolves the backend (`libvelta` or pure NumPy). On native load, C verifies the SHA-256 checksum once over the `mmap` view before executing steps in order.

## Code map

| Area | Files | Responsibility |
|---|---|---|
| Frontends & IR | [`velta/_torch.py`](../velta/_torch.py), [`_tinygrad.py`](../velta/_tinygrad.py), [`_readers.py`](../velta/_readers.py), [`_builder.py`](../velta/_builder.py), [`_ir.py`](../velta/_ir.py) | Model tracing, Conv+BN folding, shared graph construction, IR types |
| Compiler & quantization | [`velta/_core.py`](../velta/_core.py), [`_infer.py`](../velta/_infer.py), [`_plan.py`](../velta/_plan.py), [`_bf16.py`](../velta/_bf16.py), [`_gptq.py`](../velta/_gptq.py) | Weight freezing, shape/dtype checking, arena layout, BF16/INT8/INT4 quantization, GPTQ |
| Runtime bridge & CLI | [`velta/_format.py`](../velta/_format.py), [`_program.py`](../velta/_program.py), [`_execution.py`](../velta/_execution.py), [`_cpu.py`](../velta/_cpu.py), [`_native.py`](../velta/_native.py), [`__main__.py`](../velta/__main__.py) | v1 serialization, option resolution, pure-NumPy oracle, `ctypes` bridge, CLI |
| Policy adapters | [`velta/lerobot/`](../velta/lerobot/) | ACT, Diffusion, SmolVLA, and PI0/PI0.5 lowering, export verification, NumPy-only `VeltaPolicy` |
| C11 runtime | [`runtime/`](../runtime/) | Public ABI ([`velta.h`](../runtime/velta.h)), op registry ([`ops.def`](../runtime/ops.def)), loader, planner, reference kernels, dispatch, plugin loader, `velta-run` |
| Kernel factory | [`kernels/`](../kernels/) | Target-specific CPU kernels (`x86`, `arm64`) and `dlopen` GPU plugins (`cuda`, `metal`) |
| Verification & demos | [`bench/`](../bench/), [`tests/`](../tests/), [`examples/`](../examples/) | Fuzzing, benchmark gates, unit tests, runnable models, and C++17 example |

### Target backends

| Target | Location | Implementation | Verified hardware |
|---|---|---|---|
| x86-64 CPU | [`kernels/x86/`](../kernels/x86/) | AVX2 (INT8, INT4, FP32), FMA, optional AVX-VNNI for fast INT8 | Intel Core i7-12700KF |
| ARM64 CPU | [`kernels/arm64/`](../kernels/arm64/) | NEON `exact` (no FMA) and `fast` (FMA + runtime DotProd `sdot` for INT8 & INT4) | Apple M5, Raspberry Pi 4 |
| NVIDIA GPU | [`kernels/cuda/`](../kernels/cuda/) | `libvelta_cuda.so` plugin (Ampere Tensor Cores, FlashAttention-2, CUDA Graphs) | RTX 3090 (`sm_80`–`sm_90` + `compute_90` PTX) |
| Apple GPU | [`kernels/metal/`](../kernels/metal/) | `libvelta_metal.dylib` plugin (embedded shaders, `simdgroup_matrix`, FlashAttention) | Apple M5 |

In [`kernels/x86/`](../kernels/x86/), `exact_avx2.c` includes five concern modules (`avx2_gemm.inc`, `avx2_conv.inc`, `avx2_attn.inc`, `avx2_reduce.inc`, `avx2_exact_only.inc`), compiled twice with `-ffp-contract=off` for `exact` and `-ffp-contract=fast` for `fast`. [`fast_vnni.c`](../kernels/x86/fast_vnni.c) adds dynamic per-group affine activation quantization when AVX-VNNI is detected at runtime.

The CPU library (`libvelta.so.1` / `libvelta.1.dylib`) depends only on `libc`, `libm`, and POSIX threads (via the built-in C11 worker pool in [`runtime/pool.c`](../runtime/pool.c)—no OpenMP runtime). Internal symbols are hidden (`-fvisibility=hidden`), and GPU libraries never link into `libvelta`. Instead, [`runtime/backend.c`](../runtime/backend.c) opens GPU plugins via `dlopen` and checks both struct size and an automatic 64-bit header hash ([`runtime/abi.mk`](../runtime/abi.mk)) before calling into them.

## The `.velta` file

A v1 file is self-contained and little-endian throughout:

1. **24-byte prefix:** 8-byte magic `\x89VELTA\r\n`, `uint32` version (`1`), `uint32` flags (`0`), and `uint64` JSON header byte length.
2. **UTF-8 JSON header:** starts at byte 24 and is padded with `0x00` bytes to the next 64-byte boundary.
3. **Tensor payload:** row-major parameter blobs, each aligned to a 64-byte boundary with `0x00` inter-blob padding and no trailing bytes after the last blob.
4. **32-byte SHA-256 trailer:** covers every preceding byte, including the prefix, header, and all padding.

The JSON header is an object with keys `arithmetic`, `inputs`, `outputs`, `tensors`, `steps`, plus optional `return_tuple` (for single-element tuple outputs) and `meta` (opaque application metadata ignored by execution).

- **Inputs and outputs** declare dtypes, shapes (for inputs), value indices (for outputs), and optional UTF-8 names (rejecting NUL bytes).
- **Tensors** describe each stored blob by dtype, logical shape, payload-relative offset, and byte length; quantized entries (`q8`, `q4s64`) also record their scale blob offset and length. Steps reference tensors by integer index, so tied embeddings and repeated flow/diffusion blocks share weights directly.
- **Steps** have a uniform object shape (`{"op", "in", ...}`) drawn from [`runtime/ops.def`](../runtime/ops.def). Float32 attributes (`eps_bits`, `scale_bits`) store IEEE-754 binary32 bit patterns as unsigned integers so files do not depend on language-specific float formatting.

Both Python and C loaders validate the SHA-256 digest, JSON syntax (unique keys, nesting ≤ 16, bounded finite numbers), tensor alignment, zero padding, exact payload coverage, shapes, and lifetimes. On little-endian hosts, `velta_load_file` maps regular files read-only (`mmap`) and reads every tensor—including 2D float32 matrices—directly in place with zero copies.

## Exact and fast modes

Both CPU and GPU backends execute the same `.velta` file in either mode, chosen at context creation rather than compile time. The NumPy reference implements `exact` only.

- **`exact`** enforces the [BF16/INT8 contract](arithmetic.md) or [draft BF16/INT4 rules](arithmetic-int4.md): fixed ascending reduction order, separate multiply and add (no FMA), canonical quiet NaN (`0x7FC0`), and gradual underflow. Outputs match bit for bit across NumPy, x86, ARM64, CUDA, and Metal.
- **`fast`** permits FMA, reordered sums, dynamic AVX-VNNI / ARM64 DotProd quantization, CUDA Tensor Cores, and Metal SIMD-group matrices. Outputs are gated by [tolerance checks](../bench/README.md) and closed-loop task success.

Float32 programs do not guarantee bit-identical results across runtimes because summation order depends on BLAS and vectorization.

CPU dispatch ([`runtime/dispatch.c`](../runtime/dispatch.c)) initializes a function-pointer table with the portable C reference kernels, then installs architecture-specific overrides detected at runtime. Set `VELTA_NO_KERNELS=1` to force the portable reference.

## Memory and the control loop

Both the Python compiler and the C loader compute each value's live interval (first write through last read) and place activations into one arena using a deterministic first-fit rule. `arena_bytes` is fixed per file and printed by `velta info`. See [memory accounting](reference.md#memory-accounting) for exact rules.

A `velta_ctx` owns the arena and reusable kernel scratch buffers. Create it once at startup and reuse it on every control tick:

```c
velta_program *p = velta_load_file("policy.velta", err, sizeof err);
velta_ctx_options opts = velta_ctx_options_default();
opts.threads = 4;
velta_ctx *ctx = velta_ctx_create(p, &opts, err, sizeof err);

while (running) {
    read_observations(inputs);
    if (velta_run(ctx, inputs, outputs, err, sizeof err)) break;
    send_action(outputs);
}

velta_ctx_free(ctx);
velta_free(p);
```

After the first call, steady-state CPU execution allocates zero heap memory. Use one context per concurrent thread. [`examples/cpp_minimal.cpp`](../examples/cpp_minimal.cpp) provides a standalone C++17 runner, and [`examples/ros2_velta_node/`](../examples/ros2_velta_node/README.md) provides a buildable multi-camera ROS 2 C++17 policy node.

On CUDA, each mode uploads weights once and replays a captured CUDA Graph on subsequent ticks. On Metal, each context copies weights once into shared unified memory and encodes an entire forward pass into one command buffer with minimal memory barriers.

## Whole policies in one file

Deploying a robot policy usually means wiring image resizing, statistics normalization, multi-camera encoders, KV caches, and iterative samplers around a neural network. Velta compiles the entire observation-to-action pipeline into one `.velta` file:

- Checkpoint input normalization and action unnormalization.
- Multi-camera vision encoders sharing a single stored backbone.
- Unrolled DDPM/DDIM denoising loops (Diffusion Policy) and Euler flow loops (SmolVLA, PI0, PI0.5).

Unrolled steps reuse the same network weights via shared tensor indices, adding only small per-step constants such as time embeddings. Because activation lifetimes expire after each step, `arena_bytes` stays flat as step count grows.

Policy adapters live in [`velta/lerobot/`](../velta/lerobot/) (`_act.py`, `_diffusion.py`, `_smolvla.py`, `_pi0.py`). Each implements a common `ExportSpec` interface ([`_adapters.py`](../velta/lerobot/_adapters.py)) returning the traceable module, sample inputs, input/output names, LeRobot reference predictor, and `velta.lerobot.v1` metadata. The shared compiler and C runtime have no policy-specific code.

## Verification gates

- **`tests/`** verifies ops, frontends, format framing, C ABI symbol exports, execution options, and policy adapters in both full and NumPy-only environments.
- **[`bench/fuzz.py`](../bench/fuzz.py)** generates random graphs and verifies bit-exact BF16 outputs in `exact` mode and tolerance bounds in `fast` and float32 modes.
- **`make -C runtime asan`** runs [`runtime/smoke.c`](../runtime/smoke.c), including a 1,200-file SHA-256-resealing binary mutation fuzzer, under AddressSanitizer and UndefinedBehaviorSanitizer.
- **[`bench/bench.py`](../bench/bench.py)** measures latency against saved baselines with strict run-identity checks and `--fail-on-regression`. See [`bench/README.md`](../bench/README.md).
