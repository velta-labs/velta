# Working on Velta

Engineering conventions for contributors and coding agents working in this repository. Start with the [quick start](README.md#quick-start), [architecture](docs/architecture.md), and [reference](docs/reference.md).

## Code layout

- `velta/` — Python API, CLI, PyTorch and tinygrad frontends, static planner, v1 format serializer, pure-NumPy reference, and `ctypes` native bridge. LeRobot adapters and the NumPy-only `VeltaPolicy` live in [`velta/lerobot/`](velta/lerobot/).
- `runtime/` — zero-dependency C11 runtime, public ABI ([`velta.h`](runtime/velta.h)), op registry ([`ops.def`](runtime/ops.def)), CPU dispatch, `dlopen` plugin loader, and standalone `velta-run`. Keep GPU dependencies out of `libvelta` and keep internal symbols hidden.
- `kernels/` — optimized x86 and ARM64 CPU kernels plus optional CUDA and Metal plugins.
- `bench/` — randomized fuzzer, latency regression gate, and Markdown report generator. See [bench/README.md](bench/README.md).
- `packaging/` — standalone `velta-cuda` wheel recipe.
- `examples/` — runnable models, policy scripts, and the C++17 control loop. Never import `examples/` from `velta/`, and keep model-specific logic out of the shared planner.

## Engineering rules

- Keep edits small, readable, and covered by regression tests.
- Keep the NumPy-only runtime working (`import velta` and `from velta.lerobot import VeltaPolicy` must never import `torch` or `lerobot`).
- Run `DEV=CPU .venv/bin/python -m unittest`, `ruff check .`, and `ruff format --check .` before every commit. For C or kernel changes, also run `make -C runtime`, `make -C runtime asan`, and the relevant example.
- In `exact` mode, BF16 outputs must match the NumPy reference bit for bit; `fast` mode and float32 must pass the [tolerance checks](bench/README.md). Always fuzz modified kernels and measure against a saved baseline before claiming a speedup, reporting hardware, backend, arithmetic, thread count, and any regressions.
- Treat changes to [docs/arithmetic.md](docs/arithmetic.md), the v1 file format, and [`runtime/velta.h`](runtime/velta.h) as breaking-surface edits: update docs and compatibility tests together.

## Before opening a pull request

- Check `git diff` for stray files, local paths, credentials, generated binaries, or model weights. Keep test fixtures small and runnable offline.
- State what changed, which commands ran, and which optional checks were skipped.
- See [CONTRIBUTING.md](CONTRIBUTING.md) for environment setup and kernel/adapter checklists.
