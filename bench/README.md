# Benchmarks and fuzzing

Run all commands from the repository root with Python and NumPy.

```sh
python -m bench.fuzz --quick
python -m bench.fuzz --seed 0 --trials 50
make -C runtime
python -m bench.bench --suite synthetic --threads 1,4,8 --samples 20 \
  --backend velta._native:run_exact --save before.json
python -m bench.bench --suite synthetic --threads 1,4,8 --samples 20 \
  --compare before.json --backend velta._native:run_exact --fail-on-regression
```

## Fuzzing and tolerances

Each trial in [`bench/fuzz.py`](./fuzz.py) tests `float32`, `bf16-int8`, and `bf16-int4` programs (by default across both `run_numpy` and `simulate`). Pass `--backend run_numpy`, `--backend simulate`, or `--backend module:function` for any callable `(program, *numpy_inputs)`.

The [verification gate](./_gate.py) checks shapes, dtypes, and input immutability (always exact) against the NumPy reference:

- **Exact BF16 (`bf16-int8`, `bf16-int4`):** bit-identical, including signed zeros and NaN payloads.
- **Float32 (exact and fast):** `rtol = 1e-4`, `atol = 1e-5`, matching NaN positions.
- **Fast BF16/INT8 with AVX-VNNI:** NaN, `+inf`, and `-inf` positions must match exactly. Letting `R` be the RMS of finite reference values:
  - RMS error ≤ `0.02 * R + 1e-4`
  - Every absolute error ≤ `0.02 * |ref| + 0.05 * R + 1e-4`
- **Integer and boolean outputs:** always bit-exact.

## Synthetic and default benchmarks

- The default suite runs two linear layers.
- `--suite synthetic` runs ten batch-one `bf16-int8` layers with seed 0.
- Each worker process checks its first output against a separate NumPy reference process, runs one extra warm-up, then times 30 calls (5 with `--quick`).
- Peak RSS measures process resident memory including setup. On Linux, workers pin to one logical CPU per physical core within the caller's affinity. Synthetic layers cap OpenBLAS at 1 thread to avoid startup contention; model suites use the requested thread limit for both.

Every saved timing carries an `identity` object (`backend`, `device`, `mode`, `arithmetic`, `threads`, `cpu_features`, `samples`). `--compare FILE` rejects missing workloads or mismatched identities. `--fail-on-regression` requires `--compare` and exits non-zero if median latency regresses by more than 5% (override with `--threshold PERCENT`).

[`baseline.json`](baseline.json) pairs native Velta measurements on an Intel Core i7-12700KF and RTX 3090 (Python 3.12.13, NumPy 2.5.5; 20 synthetic samples, 10 model samples) with the original 30-sample CPU rows for PyTorch, ONNX Runtime, and `vla.cpp` on the same machine. Because historical rows predate run-identity metadata, save a fresh baseline before running `--fail-on-regression`.

## Markdown tables

[`bench/report.py`](./report.py) renders `baseline.json` or any `--save` JSON file as Markdown tables:

```sh
python -m bench.report
python -m bench.report after.json --compare before.json
python -m bench.report --versus ORT --threads 4
```

- Speedup is `reference_median / row_median` (`> 1.0×` means faster).
- `--versus` defaults to `Torch` (`ORT` and `vla.cpp` are also in `baseline.json`).
- `--compare FILE` adds a `vs baseline` column only for rows with matching identities.
- GPU rows use 1 host thread and compare against the selected CPU thread count; RSS excludes GPU memory.

To time a single `.velta` file directly, use `velta bench model.velta`, `velta-run bench model.velta`, or the C++ loop (`make -C examples && examples/cpp_minimal model.velta --samples 100`).

## Model suite (optional local fixtures)

`--suite models` reads trusted local fixtures from `./.velta-bench` (override with `VELTA_BENCH_DIR` or `--data-dir DIR`). Place one `np.savez(path, *inputs)` float32 archive per model directly in that directory:

| Archive | Input arrays (batch-first float32) | Compiled BF16/INT8 plans | Fallback checkpoint under `downloads/` |
|---|---|---|---|
| `act.npz` | Normalized camera frame, robot state | `act0.bf` | `act/model.safetensors` + config |
| `smol.npz` | 2 preprocessed images, language embeddings, padded state, noise, per-step time embeddings | `smol0.bf`, `smol1.bf`, `smol2.bf` | `robo/smolvla_libero/model.safetensors` |
| `mobile.npz` | Image `(1, 3, 224, 224)` | `mobile0.bf` | `mobilenet_v2-7ebf99e0.pth` |
| `vit.npz` | Image `(1, 3, 224, 224)` | `vit0.bf` | `vit_b_16-c867db91.pth` |

Save `program.to_bytes()` beside the archives (`.fp` for float32, `.bf` for BF16/INT8; SmolVLA plans follow the vision, prefix, step order in [`examples/smolvla.py`](../examples/smolvla.py)). If compiled plans are absent but checkpoints exist under `DIR/downloads/`, the worker compiles them into a temporary directory using PyTorch/LeRobot/torchvision (nothing is downloaded). Missing fixtures, missing dependencies, or empty runs exit non-zero.

```sh
python -m bench.bench --suite models --data-dir .velta-bench --threads 4
```

To reproduce the native model timings (build `make -C kernels/cuda` first for the last two commands):

```sh
python -m bench.bench --suite models --samples 10 --engine Velta-i8 --threads 1,4,8 --backend velta._native:run_exact
python -m bench.bench --suite models --samples 10 --engine Velta-i8 --threads 8 --backend velta._native:run_fast --mode fast
python -m bench.bench --suite models --samples 10 --engine Velta-f32 --threads 8 --backend velta._native:run_exact
python -m bench.bench --suite models --samples 10 --engine Velta-i8 --threads 1 --backend velta._native:run_cuda_exact
python -m bench.bench --suite models --samples 10 --engine Velta-i8 --threads 1 --backend velta._native:run_cuda_fast --mode fast
```

For Apple Metal, use `velta._native:run_metal_exact` or `velta._native:run_metal_fast --mode fast`. On full models, `--mode fast` checks BF16/INT8 outputs with `rtol = atol = 0.05` and float32 with `0.002`. For whole single-file policy timings (without a Python loop around SmolVLA), see the [README performance table](../README.md#performance).
