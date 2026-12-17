# Velta reference

## Compiling a model

```python
import torch
import velta

model = torch.nn.Linear(4, 4).eval()
x = torch.ones(1, 4)
program = velta.compile(model, (x,))
y = program(x)

path = program.save("model.velta")
loaded = velta.load(path)
print(loaded)
z = loaded(x.numpy())
```

Pass a nonempty tuple of dense CPU tensors matching the model's argument order. A model may return a single tensor or a nonempty flat tuple (a 1-tuple remains a 1-tuple). Compilation freezes all weights and buffers into a static graph. Compiled programs keep the original framework's tensor I/O; loaded programs take and return plain NumPy arrays.

| External dtype | Allowed input and output shapes |
|---|---|
| `float32` | Batch-first `(1, ...)` with rank ≥ 2, or sequence-first `(T, 1, E)` |
| `int32` | 1D vector or batch-first `(1, ...)`; PyTorch also accepts `int64` values within `int32` range |
| `bool` | Rank 1–4 (first dimension must be 1 for rank 4) |

Every tensor in a graph (input, output, parameter, or intermediate) has at most 8 axes.

### Inspecting and reshaping a `Program`

- **Shapes and types:** `input_shapes`, `input_dtypes`, `output_shapes`, `output_dtypes`, `num_steps`, `aliases` (plus `input_shape` / `output_shape` for single-tensor programs).
- **Execution state:** `backend` (`"native"` or `"numpy"`), `device` (`"cpu"`, `"cuda"`, `"metal"`), `mode` (`"exact"` or `"fast"`), `threads` (configured native CPU threads, else `None`).
- **Annotations:** `input_names`, `output_names`, `metadata` (read-only; see [`.velta` files and arithmetic](#velta-files-and-arithmetic)).
- **Reference execution:** `program.run_numpy(*arrays)` runs pure NumPy kernels; `program.simulate(*arrays)` runs the same kernels inside a checked single-buffer scratch arena. Both return fresh NumPy arrays.
- **Shape specialization:** `program.with_shape(*shapes)` replans for new input shapes while reusing frozen weights, preserving names and metadata. It resets execution defaults to NumPy CPU exact with no thread override (even for a GPU-loaded program); call `run_native()` or reload to run natively. Recompile if new shapes alter Python control flow or traced constants. Neither frontend allows data-dependent branching.

**PyTorch notes.** Pass a `torch.fx`-traceable `nn.Module` before `torch.compile()`. Avoid forward hooks and per-instance `forward` monkeypatches; use plain tensors or `nn.Parameter`. Compile-time shape arithmetic (indexing, unpacking, `dim()`, `//`, `*`, equality, `torch._assert`) evaluates during tracing.

## Using tinygrad

Set `DEV=CPU` before importing tinygrad. During tracing, Velta invokes the callable once on stand-in tensors (executing any Python side effects) and reads lazy weights then.

```python
from tinygrad import Tensor, nn
import velta

project = nn.Linear(4, 4)
x = Tensor.ones(1, 4)
program = velta.compile(lambda x: x + project(x).relu(), (x,))
y = program(x)
```

For single-input models, you can also pass a layer list as accepted by `x.sequential(layers)`. Use supported `nn` layers and `Tensor` methods (including `functools.partial`). Prefer `x = x + y` over `+=`. No-op casts and `contiguous()` are stripped.

## Supported operations

`F` denotes `torch.nn.functional`. Compile models in `eval()` mode. Image ops require nonempty `(1, C, H, W)` tensors, positive kernel/stride sizes, and dilation 1.

| Operation | Contract and limits |
|---|---|
| Linear | Applied on the last axis at every leading position |
| Conv2d, Conv1d, ConvTranspose1d | Zero padding; `groups` divides input and output channels (includes depthwise). PyTorch `Conv1d` and `ConvTranspose1d` lower to `(1, K)` `Conv2d` (polyphase decomposition for `ConvTranspose1d`) |
| BatchNorm1d, BatchNorm2d | Eval mode with running stats (float64 fold -> float32). `BatchNorm2d` folds into an immediately preceding `Conv2d` (branching requires separate convs); `BatchNorm1d` lowers to channel-wise affine `mul + add` on `(1, C)` or `(1, C, T)` |
| MaxPool2d, AvgPool2d | Stride defaults to kernel; padding ≤ `kernel // 2` per side; no `ceil_mode` or indices; `MaxPool2d` ignores padding and propagates NaNs; PyTorch `AvgPool2d` lowers to depthwise `Conv2d` (`count_include_pad=True` when padded, `divisor_override=None`) |
| Global average | Mean over spatial axes `(2, 3)`, optional `keepdim=True` |
| Interpolate, Upsample | PyTorch `F.interpolate` and `nn.Upsample` (`nearest`, 3D `linear`, 4D `bilinear`, `antialias=False`) lower to exact separable `Linear` maps (spatial dims ≤ 2048) |
| LayerNorm, RMSNorm, GroupNorm | Last axis for LayerNorm/RMSNorm (`nn.LayerNorm`, `F.layer_norm`); PyTorch `GroupNorm` / `F.group_norm` lower to `Reshape -> LayerNorm -> Reshape` + affine |
| ReLU, ReLU6, SiLU, Mish, Tanh, GELU, Sigmoid, Hardswish, Hardsigmoid, Clamp, Softmax | GELU supports `approximate="none"` (erf) and `"tanh"`. PyTorch `Sigmoid` lowers via `tanh`; `Hardswish`/`Hardsigmoid` lower via `relu6`; `clamp(min, max)` supports finite scalar bounds; `Softmax`/`F.softmax` (last axis, `M*S*S <= 1048576`) lowers via `Attention` |
| Dropout | Eval mode only, Python float `p` in `[0, 1]`; omitted from graph |
| `+`, `-`, `*`, `/`, unary `-` | Float tensors (including frozen constants), NumPy broadcasting; PyTorch accepts finite float/int scalars on `+`, `-`, `*`, and nonzero scalar divisors on `/` (no `alpha`) |
| `<=` | Matching `float32`, `int32`, or `bool` tensors, broadcast to `bool` |
| Reshape, flatten | At most one `-1` dim; flatten merges axes `1..-1` |
| Permute, transpose, unsqueeze, cat, pad | Batch axis stays first; `cat` joins ≥ 2 tensors on a non-batch axis; PyTorch `F.pad(..., mode="constant")` pads or crops non-batch axes |
| Indexing | Ints, unit-step slices, and `...` on non-batch axes (slices copy; ints drop an axis; no `None` or tensor indexing) |
| Embedding | Frozen `(V, E)` table maps `ids` to `(*ids.shape, E)`; every index must lie in `[0, V)`, including padding |

**PyTorch forms:**
- `Conv2d` padding: int, `(H, W)`, `"valid"`, or stride-1 `"same"` (extra pad bottom/right). Pooling & resizing: `MaxPool2d`, `F.max_pool2d`, `AvgPool2d`, `F.avg_pool2d`, `AdaptiveAvgPool2d(1)`, `F.adaptive_avg_pool2d(x, 1)`, `x.mean((2, 3))`, `F.interpolate`, `nn.Upsample`.
- Elementwise: modules, `F.*`, `torch.{relu,tanh,neg,add,mul,le}`, and tensor methods `{relu,tanh,neg,add,le}`. `nn.Identity` is omitted.
- In-place `ReLU`, `ReLU6`, `SiLU`, `Mish`, `Hardswish`, `Hardsigmoid`, `+=`, `-=`, `*=`, and `/=` require a fresh intermediate with one consumer; arithmetic updates cannot change shape.
- Movement and embedding: `reshape`, `view`, `flatten`, `permute`, `transpose`, `unsqueeze`, unchanged-shape `expand`, `torch.cat`, `nn.Embedding`, `F.embedding` (`max_norm=None`, `sparse=False`).

**tinygrad forms:**
- `nn` layers (including `nn.BatchNorm`) and tensor methods `linear`, `conv2d`, `layernorm`. Padding: int, `(H, W)`, or `(left, right, top, bottom)`. Pooling: `max_pool2d`, `mean(axis=(2, 3))`, unpadded full-image `avg_pool2d`.
- Tensor methods for activations, dropout, movement, `add`, `mul` (`swish` aliases `silu`; `gelu` defaults to `"tanh"`, and `gelu(approximate="none")` needs tinygrad 0.13–0.14). Embeddings via `nn.Embedding` or `table[ids]`.

### Attention and KV caches

`F.scaled_dot_product_attention(q, k, v)` and tinygrad `q.scaled_dot_product_attention(k, v)` map `(1, H, T, D)`, `(1, Hkv, S, D)`, `(1, Hkv, S, Dv)` to `(1, H, T, Dv)` with positive sizes, zero dropout, and scale `1/√D` (PyTorch allows a finite override). For grouped-query attention (`H != Hkv`), pass `enable_gqa=True` (`Hkv` divides `H`).

- `is_causal=True` requires `T == S` and attends to keys `≤` query index; otherwise a `bool` `attn_mask` broadcastable to `(1, H, T, S)` uses **true to include**.
- PyTorch `nn.MultiheadAttention` supports self- and cross-attention, separate `kdim`/`vdim`, sequence-first or `batch_first=True` (use output `[0]` only; `add_bias_kv`, `add_zero_attn`, and `is_causal` off). `bool` `key_padding_mask` `(1, S)` and `attn_mask` `(T, S)` or `(H, T, S)` use **true to exclude**.
- Fully masked rows output `+0` before the output projection for finite inputs (some PyTorch paths emit NaN). Zero unused cache rows so masked NaNs cannot leak.

Return updated KV caches explicitly and pass them back on the next step; calls never mutate caller buffers. Each update writes one float row per unique, in-range index along a non-batch axis:

- **PyTorch:** `cache.index_copy(axis, index, rows)` with 1D `index`, or `index_copy_` on first use of a cache input. Read variadic `*cache` once each in order with constant indices.
- **tinygrad:** `cache.scatter(axis, index.reshape(...).expand(rows.shape), rows)` with no reduction (for example on axis 2: `cache.scatter(2, index.reshape(1, 1, -1, 1).expand(rows.shape), rows)`).

## `.velta` files and arithmetic

### Saving, loading, and metadata

- `program.save(path, *, overwrite=False)` writes to a temporary file in the same directory and moves it into place atomically, returning a `pathlib.Path`. Existing files raise `FileExistsError` unless `overwrite=True` (preserving existing file permissions and leaving active `mmap` readers untouched).
- `velta.load(source, *, backend=None, mode=None, threads=None, device=None)` accepts a path (mapped read-only, same as `velta.load_file(path)`) or bytes (`bytes` are shared; `bytearray`/`memoryview` are copied for immutability).
- `program.with_metadata(metadata=..., *, input_names=..., output_names=...)` attaches or updates annotations (omitted fields stay unchanged; pass `None` to clear). `input_names` and `output_names` are tuples matching argument/result order (`None` if wholly unnamed), and `program.metadata` returns a fresh dict copy (or `None`). Annotations survive save/load, `with_shape()`, and GPTQ calibration, and are readable from C via `velta_program_input_name`, `velta_program_output_name`, and `velta_program_metadata_json`.

Velta reads only [binary format v1](architecture.md#the-velta-file) (24-byte prefix, UTF-8 JSON header, 64-byte-aligned row-major tensor payload, 32-byte SHA-256 trailer). Load trusted files only, and check `arena_bytes` before running untrusted shapes—a small file can request a large scratch arena. Loaded step paths are zero-based step indices.

### Execution options and native runtime

Omitted options choose safe defaults; explicit options are always honored or rejected, never silently ignored:

| Option | Behavior |
|---|---|
| Default (omitted) | BF16 models use `libvelta` (CPU, `exact`) if available, else NumPy. Float32 models default to NumPy (BLAS summation order differs from C). |
| `backend="native"` / `"numpy"` | Forces runtime (`VELTA_BACKEND` sets default when omitted). `numpy` rejects `mode="fast"`, non-CPU devices, and explicit `threads`. |
| `mode="exact"` / `"fast"` | `fast` requires `libvelta` and never falls back to NumPy. |
| `device="cpu"` / `"cuda"` / `"metal"` | GPU devices require `libvelta` plus the matching plugin and never fall back to NumPy. |
| `threads=N` | Positive 32-bit int; forces native CPU when `backend` is omitted. Ignored by GPU plugins. |

`program.run_native(*xs, mode=..., threads=..., device=...)` runs any program directly in `libvelta`, sharing one parameter mapping across CPU modes and thread counts. `simulate()` runs the NumPy arena and raises `ValueError` on programs configured for a GPU, `fast` mode, or explicit `threads`. Input validation errors include the input index and name (when set). Never modify or truncate a file while a `velta.load_file` program is using it.

### Building `libvelta` and wheels

Platform wheels bundle `libvelta.so.1` (`libvelta.1.dylib` on macOS) and `velta-run` in `velta/_lib/`, putting `velta-run` on `PATH`. Set `VELTA_LIB` to load an explicit library path.

- **Source checkouts:** run `make -C runtime` before using the native backend. Multi-threading uses a built-in C11 POSIX `pthread` worker pool with zero OpenMP (`libgomp`/`libomp`) dependencies.
- **Portable macOS wheels:** `VELTA_PORTABLE_WHEEL=1 uv build --wheel` builds multi-threaded `libvelta.1.dylib` plus `libvelta_metal.dylib` targeting macOS 15.0 (`MACOSX_DEPLOYMENT_TARGET=15.0`). Set `VELTA_BUILD_METAL=0` to omit Metal, or `VELTA_BUILD_NATIVE=0` for a pure-Python wheel.

### Optional GPU plugins

**NVIDIA CUDA (`libvelta_cuda.so`).** CPU builds never link CUDA. Build from source with `make -C kernels/cuda` (requires CUDA toolkit; targets `sm_80, sm_86, sm_87, sm_89, sm_90` plus forward-compatible `compute_90` PTX), or package a wheel with [`packaging/cuda`](../packaging/cuda/README.md). Python auto-discovers `libvelta_cuda.so` from an installed `velta-cuda` package, beside `libvelta`, or in `kernels/cuda/`; set `VELTA_CUDA_LIB` to override. Each CUDA mode uploads weights once and replays a CUDA Graph.

**Apple Metal (`libvelta_metal.dylib`).** On Apple silicon with macOS 15+, build with `make -C kernels/metal` (requires Apple Clang 17+ with `#embed`, included in Command Line Tools). Shaders are embedded in the dylib and compiled on first use. Discovery checks beside `libvelta` (bundled in macOS wheels) and `kernels/metal/`; set `VELTA_METAL_LIB` to override. Exact mode matches CPU bit for bit, falling back to integer soft-float where hardware subnormal flushing could change a result; fast mode uses `simdgroup_matrix` and FlashAttention.

### Arithmetic modes and GPTQ

- **`float32` (default):** compare with tolerances; summation order varies by backend and BLAS. (On QEMU 11.1.4 AArch64 `-cpu max` with NumPy 2.5.5, OpenBLAS `armv9sme` miscomputed projections; `OPENBLAS_CORETYPE=ARMV8SVE` passed.)
- **`bf16-int8`:** sealed [BF16/INT8 contract](arithmetic.md). Pure-NumPy reference requires no compiler. Control native CPU default threads with `VELTA_THREADS` (or `OMP_NUM_THREADS`, default `min(4, cpu_count)`).
- **`bf16-int4` (draft):** [mixed 4-bit/8-bit storage](arithmetic-int4.md). Linear layers with `N >= 64` and `K >= 64` (excluding tied heads) use signed 4-bit codes with BF16 group-64 scales; Conv2d, embeddings, tied heads, and smaller linears keep INT8. Vectorized Q4 kernels run on x86 AVX2, ARM64 NEON, CUDA, and Metal. Verify accuracy on your task before deploying.
- **GPTQ calibration:** in either BF16 mode, pass `calibration=[(x1,), (x2,), ...]` matching `example_inputs`. Replay collects float64 Gram matrices in bounded passes (up to 2 GiB per pass, or one larger projection alone) and quantizes columns by descending diagonal with 1% mean-diagonal damping in blocks of 64. Gathered tables and tied heads keep nearest rounding. Share the `.velta` file for exact reproducibility across BLAS builds.

## C++ and ROS 2

Install `velta.h`, `libvelta`, `velta-run`, `velta.pc` (pkg-config), and `VeltaConfig.cmake` (`find_package(Velta REQUIRED)` exporting `Velta::velta`):

```sh
make -C runtime install PREFIX=/usr/local
```

Build and run the standalone [C++17 example](../examples/cpp_minimal.cpp) with zero Python:

```sh
make -C examples
examples/cpp_minimal model.velta --mode exact --device cpu --threads 1 --samples 100
```

It allocates zeroed buffers (with consecutive indices for 1D `int32` inputs), runs one warm-up, and prints mean/max latency. Replace buffer initialization with real observations in production.

For ROS 2 (`rclcpp`), see the buildable multi-camera [`examples/ros2_velta_node/`](../examples/ros2_velta_node/README.md) package (zero heap allocation inside the control timer callback, automatic action-chunk queuing, and `find_package(Velta)` support). In custom C++ nodes, store `velta_program *`, `velta_ctx *`, buffers (sized from `velta_program_input_info` / `velta_program_output_info`), and the error buffer as class members, and warm up once in the constructor:

```cpp
// In node constructor, after loading program and allocating input/output buffers:
velta_ctx_options opts = velta_ctx_options_default();
opts.threads = 4;
ctx = velta_ctx_create(program, &opts, err, sizeof err);
if (!ctx || velta_run(ctx, inputs, outputs, err, sizeof err))
    throw std::runtime_error(err);

timer = create_wall_timer(std::chrono::milliseconds(10), [this] {
    // Fill existing input buffers in place.
    if (velta_run(ctx, inputs, outputs, err, sizeof err)) return;
    // Publish actions from output buffers.
});
```

Use one `velta_ctx` per concurrent thread. Cancel the timer before calling `velta_ctx_free(ctx)` and `velta_free(program)`.

## Command line

### Python CLI (`velta` / `python -m velta`)

- `doctor`, `info`, `run`, `bench`, `audit`, and `replay` need only NumPy; `compile` requires PyTorch (frozen `float16`/`bfloat16` checkpoints upcast losslessly to `float32`).

```sh
velta doctor
velta compile examples.linear:make_model --input 1,3 -o model.velta
velta info model.velta
velta bench model.velta --samples 10
python -c 'import numpy as np; np.savez("input.npz", np.ones((1, 3), "f4"))'
velta run model.velta input.npz -o result.npz
```

- **`doctor`** prints Velta, `libvelta`, and format versions, detected CPU kernels, `velta-run` path, optional Python packages, and per-device status (reporting plugin file presence separately from GPU driver availability). Exits 0 even when optional components are absent.
- **`compile`** imports a trusted `MODULE:ATTR` PyTorch module or zero-arg factory (with CWD first on `sys.path`), sets `eval()`, saves a new `.velta` file, and prints `info`. Specify inputs via repeated `--input SHAPE[:DTYPE]` (seeded `float32`, zero `int32`/`int64`, or true `bool`) or `--inputs FILE.npz`. Optional: `--arithmetic bf16-int8|bf16-int4` and `--calibration FILE.npz` (equal nonzero sample counts stacked on axis 0).
- **`info`** prints arithmetic, input/output dtypes, shapes, names, aliases, step/MAC counts, parameter/arena sizes, and parsed metadata.
- **`run`** writes a new NPZ archive (default `outputs.npz`, positional keys `arr_0`, `arr_1`, ...) and prints 12-hex-digit SHA-256 prefixes per output. Supports `--overwrite` and `--simulate`.
- **`bench`** generates inputs once (seed 0: standard normal floats, true masks, zero token IDs, consecutive cache-update indices), reports load time, runs `--warmup N` (default 3) and `--samples N` (default 30), and prints median/p95/p99 ms, Hz, peak RSS, and full output SHA-256 hashes.
- **`audit`** runs `exact` vs `fast` drift, zero-NaN health, cross-device CPU-vs-GPU bit-exactness, and warm latency checks (`--max-drift FLOAT`, `--json REPORT.json`); exits 1 on failure for CI gates. Also available as `velta.audit()`.
- **`replay`** replays a SHA-256-sealed `.vrec` log recorded by `velta.FlightRecorder` against a `.velta` file on any backend/device and verifies 0-ULP bit-identical output SHA-256 digests per tick (`--json REPORT.json`); exits 1 on any divergence. Also available as `velta.replay()`.

Both `run` and `bench` accept `--device cpu|cuda|metal`, `--mode exact|fast`, `--threads T`, and `--backend native|numpy` using the same option rules as `velta.load`.

### Standalone C CLI (`velta-run`)

Zero Python required. Run `velta-run --version` or `velta-run --help`.

- `velta-run info MODEL` — prints specs, names, and raw metadata JSON.
- `velta-run run MODEL IN... -o OUT [-o OUT...]` — reads/writes headerless native-endian C-order raw tensor files (one file per tensor); requires `--overwrite` to replace existing files.
- `velta-run bench MODEL [--samples N] [--warmup N]` — defaults to 30 samples and 3 warm-ups. Starts `int32` inputs at zero and promotes only cache-update inputs that require unique indices (running one verification pass even when `--warmup 0`).

Both `run` and `bench` accept `--device cpu|cuda|metal`, `--mode exact|fast`, and `--threads T`.

```sh
velta run model.velta input.npz --backend native --mode fast --threads 2 --overwrite
velta bench model.velta --device cuda --mode fast --warmup 5 --samples 100
```

### Export a LeRobot policy

Requires Python 3.12+ and `uv pip install --torch-backend=cpu -e '.[lerobot]'` from the [source checkout](../README.md#quick-start). Pass a trusted local checkpoint directory (`config.json`, weights, processors, stats) or a Hugging Face repo ID. Local exports run offline (for SmolVLA, pre-cache the referenced SmolVLM config/tokenizer; for pre-0.7.1 PI0 checkpoints, pre-cache the tokenizer named in `policy_preprocessor.json`).

```sh
velta export lerobot ./act -o act.velta --arithmetic bf16-int8 \
  --calibration frames.npz --eval other-frames.npz --samples 30 --threads 4
velta export lerobot HuggingFaceVLA/smolvla_libero -o pick.velta \
  --task "pick up the bowl" --fixed-noise 0
velta export lerobot ./pi05 -o pi05.velta --tokens 200 --arithmetic bf16-int4
```

Options: `--revision REV` (pin Hub commit/branch/tag), `--overwrite`, `--backend`, `--device`, `--mode`, `--threads`, `--max-error FLOAT`, `--no-bench`. The Python API exposes the exact same pipeline:

```python
from velta.lerobot import export

program = export(
    "./act",
    "checked.velta",
    arithmetic="bf16-int8",
    evaluation="other-frames.npz",
    samples=30,
    bench=False,
)
print(program.input_names, program.metadata)
```

Exported files carry named inputs (LeRobot feature keys, plus `noise` and `tokens` when present), output name `action`, and `velta.lerobot.v1` metadata (`policy_family`, `checkpoint`, `revision`, `chunk_size`, `n_action_steps`, `n_obs_steps`, `input_roles`, plus `task` and `fixed_noise` when frozen).

Deploy exported policies with NumPy and Velta alone via `velta.lerobot.VeltaPolicy` (never imports `torch` or `lerobot`):

```python
from velta.lerobot import VeltaPolicy

policy = VeltaPolicy(
    "act.velta"
)  # accepts device=, mode=, threads=, backend=, n_action_steps=, seed=
policy.reset()
action = policy.select_action(
    {
        "observation.images.top": frame,
        "observation.state": state,
    }
)
```

`select_action` accepts a dict of named observations (ignoring extra keys like `"task"`) or a positional sequence, returns one `(1, A)` action per call, and re-runs inference every `n_action_steps` ticks (from metadata, defaulting to the full chunk). For policies with `n_obs_steps > 1` (such as Diffusion Policy), `select_action` buffers single-step observations `(1, ...)` across ticks—replicating the initial frame after `reset()`—while still accepting pre-stacked `(1, n_obs_steps, ...)` inputs. When a file expects a `noise` input and the caller omits it, `VeltaPolicy` samples standard normal `float32` noise automatically (seeded via `seed=`). `predict_action_chunk(obs)` returns `(1, chunk_size, A)` without mutating action or observation queues. Time the drop-in loop with `python -m examples.lerobot_dropin act.velta --steps 20`.

#### Policy input layouts

All exported policies map RGB frames in `[0, 1]` and physical robot state to physical action chunks (normalization/unnormalization included):

- **ACT (single or multi-camera):** one `(1, 3, H, W)` image per camera in checkpoint order (resolutions may differ; all cameras share one backbone), state `(1, D)`, and optional `observation.environment_state` `(1, E)`.
- **Diffusion Policy:** unrolls the checkpoint's DDPM or DDIM sampler (`epsilon` or `sample` prediction; all steps share one U-Net). For `S` observation steps: one `(1, S, 3, H, W)` image per camera, state `(1, S, D)`, optional env state `(1, S, E)`, and noise—`(1, R, horizon, A)` for DDPM or `(1, horizon, A)` for DDIM (`--fixed-noise SEED` freezes noise). Both `resize_shape` and center crops are supported.
- **SmolVLA:** one `(1, 3, H, W)` image per active camera (arbitrary counts and resolutions, with `resize_imgs_with_padding` and `empty_cameras` handled automatically), state `(1, D)`, noise `(1, chunk_size, max_action_dim)` (omitted with `--fixed-noise SEED`), plus either `--task TEXT` (frozen) or `--tokens L` (final `(1, L)` int32 unpadded token IDs including trailing newline). Supports varying VLM depths, expert width multipliers, and attention modes (`cross_attn` and `self_attn`).
- **PI0 and PI0.5:** one `(1, 3, H, W)` image per active camera (all cameras share one SigLIP; non-matching resolutions are resized/padded via Linear maps inside the file), state `(1, D)` (PI0), noise `(1, chunk_size, max_action_dim)` (unless `--fixed-noise SEED`), and `--task TEXT` (PI0 only, drops the token table) or `--tokens L` (required for PI0.5, right-padded int32 IDs with pad ID `0`, `L < 256`). All Euler steps share one action expert. Relative actions, real-time chunking, and PI0.5 memory are unsupported. Calculated from shapes, a full 3-camera 224×224 PI0 stores 10.4 GB (float32), 2.6 GB (`bf16-int8`), or 1.4 GB (`bf16-int4`) with a frozen task; `--tokens` adds 0.53 GB for the 257,152-row vocabulary in BF16 modes.

#### Calibration and verification archives

Use `float32` except for token IDs. For `--calibration` and `--eval`, stack `N` samples along a new leading axis while preserving the batch axis (for example, `np.savez("frames.npz", frames[:, None], states[:, None])`). All inputs must have equal nonzero sample counts (capped at `--samples`, default 30).

In BF16 modes, `--calibration` enables GPTQ and prints a Gram-memory estimate beforehand. Export reloads the serialized bytes, compares actions against float32 LeRobot (on `--eval`, else `--calibration`, else one deterministic synthetic input), rejects non-finite outputs or errors above `--max-error`, writes atomically, and reports size, memory, resolved backend, and 5-run warm median/p95 latency. Numerical parity does not replace closed-loop task evaluation.

## Memory accounting

| `Program` field | Meaning |
|---|---|
| `macs` | Multiply-accumulates: output positions × per-group input width (including kernel area) × output channels for projections; `H × T × S × (D + Dv)` for attention regardless of masks |
| `parameter_bytes` | Frozen parameter storage, counting each shared array once |
| `peak_activation_bytes` | Maximum sum of simultaneously live activation buffers (including caches), excluding parameters and kernel temporaries |
| `arena_bytes` | Deterministic first-fit arena size in write order, element-aligned (fragmentation may exceed `peak_activation_bytes`) |
| `bytes_moved` | Sum of per-step parameter and activation reads/writes, excluding host transfers and kernel temporaries |

Inputs start live together; buffers stay live through their last read and outputs through program end. Element widths: `float32`/`int32` = 4 B, `BF16` = 2 B, `bool` = 1 B. Same-width reshapes alias storage; elementwise ops reuse the first matching scratch operand with no later read through any alias; updates reuse only their destination. Parameter declarations and views move zero bytes; `gather` counts selected rows (tied projections count the whole table); in-place updates read/write only the updated rows. Internal reshapes of returned FP32 outputs in BF16 modes require a rounded copy.

## Examples

| Command | Description |
|---|---|
| `python -m examples.linear --save linear.velta` | [Linear + ReLU](../examples/linear.py); add `--tinygrad` (with `DEV=CPU`) |
| `python -m examples.projections` | [Projection shapes and weight sharing](../examples/projections.py) |
| `DEV=CPU python -m examples.brightness` | [tinygrad BF16/INT8 rounding tie](../examples/brightness.py) |
| `python -m examples.vit` | [torchvision ViT-B/16](../examples/vit.py); optional `--weights` and `--images` NPZ (`images`, NCHW float32) |
| `python -m examples.act` | [LeRobot 0.7.1 ACT](../examples/act.py) whole policy vs LeRobot; optional checkpoint dir, `--arithmetic`, `--save FILE` |
| `python -m examples.diffusion` | [LeRobot 0.7.1 Diffusion Policy](../examples/diffusion.py) unrolled sampler vs LeRobot on paired noise |
| `python -m examples.pi0` | [LeRobot 0.7.1 PI0 / PI0.5](../examples/pi0.py) whole policy vs LeRobot; `--sizes` prints full-size parameter bytes |
| `python -m examples.smolvla CHECKPOINT OBS.npz` | [SmolVLA](../examples/smolvla.py) whole-policy export (`--save FILE`, `--fixed-noise SEED`) |
| `python -m examples.decoder DIR 1 2 3` | [PyTorch decoder prefill/generate](../examples/decoder.py) for local SmolLM2-135M, GPT-2, OPT-125M, Qwen2.5-0.5B (`--generate N`) |
| `DEV=CPU python -m examples.decoder_tinygrad DIR 1 2 3 --generate 8` | [tinygrad decoder generation](../examples/decoder_tinygrad.py) using the PyTorch loader |
| `python -m examples.fetch_reach` | [Trained FetchReach actor](../examples/fetch_reach.py) on two targets (pinned DDPG download); optional `--tinygrad` |
| `python -m examples.fetch_reach_rollout` | [50-step FetchReach rollouts](../examples/fetch_reach_rollout.py) with Gymnasium Robotics (`--tinygrad`, `--seed`, `--episodes`) |
| `make -C examples cpp_minimal` | [Standalone C++17 runner](../examples/cpp_minimal.cpp) linking `libvelta` directly |
| `colcon build --paths examples/ros2_velta_node` | [ROS 2 C++17 policy node](../examples/ros2_velta_node/README.md) with zero-allocation control loop |

On `fetch_reach_rollout --seed 539 --episodes 2`, `bf16-int8` matches PyTorch on 99/100 step flags while both reach 2/2 final goals.
