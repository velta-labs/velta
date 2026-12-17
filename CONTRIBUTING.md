# Contributing to Velta

Bug reports, new operations, faster kernels, policy adapters, hardware measurements, and documentation fixes are welcome. Start with [docs/architecture.md](docs/architecture.md) for the code layout.

## Local setup

You need Python 3.10+, a C compiler, `make`, and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```sh
uv tool install ruff
uv venv --python 3.12
uv pip install --torch-backend=cpu -e '.[torch,tinygrad]'
source .venv/bin/activate
make -C runtime          # libvelta and velta-run
velta doctor
```

Optional components:

- **NVIDIA CUDA:** install the CUDA toolkit and run `make -C kernels/cuda`.
- **Apple Metal:** on macOS 15+ with Apple silicon, run `make -C kernels/metal`.
- **LeRobot policies (Python 3.12+):** `uv pip install --torch-backend=cpu -e '.[lerobot]'`.

See [native build options](docs/reference.md#velta-files-and-arithmetic) for portable wheel flags and CPU kernel overrides.

## Required checks

Run these before opening a pull request (CI runs them as well):

```sh
DEV=CPU python -m unittest                      # full suite
DEV=CPU python -m unittest tests.test_native    # single module
make -C runtime asan                            # C runtime under ASan + UBSan
ruff check . && ruff format --check .
```

The NumPy-only runtime path must stay working without PyTorch, tinygrad, or LeRobot installed. Verify it in a clean environment:

```sh
uv venv .venv-numpy && uv pip install -p .venv-numpy/bin/python numpy
DEV=CPU .venv-numpy/bin/python -m unittest
```

### Fuzzing

[`bench/fuzz.py`](bench/fuzz.py) generates random programs and checks any backend against the NumPy reference. In `exact` mode, BF16 outputs must match bit for bit, including signed zeros and NaN payloads.

```sh
python -m bench.fuzz --quick
python -m bench.fuzz --backend velta._native:run_exact --trials 50
python -m bench.fuzz --backend velta._native:run_fast --mode fast
python -m bench.fuzz --backend velta._native:run_cuda_exact   # requires GPU
```

### Benchmarking

Save a baseline before your change and compare afterward on the same machine, backend, and thread counts:

```sh
python -m bench.bench --suite synthetic --threads 1,4,8 --save before.json
python -m bench.bench --suite synthetic --threads 1,4,8 --save after.json \
  --compare before.json --fail-on-regression
python -m bench.report after.json --compare before.json
```

See [bench/README.md](bench/README.md) for tolerance rules and model suites.

## Two zones of the codebase

Velta separates the small core from target-specific optimization code:

**1. The core (`velta/` and `runtime/`).** Keep this code small, direct, and easy to audit. Do not add runtime dependencies: the Python package depends only on NumPy, and `libvelta` depends only on `libc`, `libm`, and POSIX threads. Keep model-specific code out of the shared planner. Any change to the [arithmetic contract](docs/arithmetic.md), v1 file format, or public C ABI ([`runtime/velta.h`](runtime/velta.h)) requires a clear rationale, tests, and updated docs.

**2. The kernel factory (`kernels/<arch>/`).** Target-specific optimizations live here and can be tuned aggressively. Each CPU kernel overrides an entry in [`runtime/dispatch.c`](runtime/dispatch.c), keeping the portable C reference as fallback. GPU backends stay isolated as `dlopen` plugins and never link into `libvelta`. Every kernel change must:

1. match exact BF16 outputs bit for bit and pass the [tolerance checks](bench/README.md) for float32 and `fast` mode,
2. pass `make -C runtime asan` (for CPU kernels) or `compute-sanitizer` (for CUDA), and
3. match or beat a saved baseline, reporting the command, hardware, thread counts, and any regressions.

## Adding a LeRobot policy adapter

Policy adapters live in [`velta/lerobot/`](velta/lerobot/). Use [`_act.py`](velta/lerobot/_act.py) and [`_diffusion.py`](velta/lerobot/_diffusion.py) as starting points:

1. Write `whole_policy(checkpoint)` returning a traceable `nn.Module` and example inputs that map raw observations to physical actions, including normalization. Unroll iterative samplers while reusing one submodule so weights are stored once.
2. Provide a reference loader/predictor running upstream LeRobot on identical inputs and noise.
3. Implement `export_spec(checkpoint, options)` returning an `ExportSpec` (module, sample inputs, names, reference predictor, `velta.lerobot.v1` metadata) and register the policy type in `FAMILIES` in [`_adapters.py`](velta/lerobot/_adapters.py). Keep runnable demo scripts in [`examples/`](examples/)—only `velta/` ships in the wheel.
4. Add offline unit tests in `tests/test_<policy>.py` using a small randomly initialized config, checking both LeRobot numerical parity and bit-exact `_native.run_exact` vs `simulate` parity (skipping cleanly when `lerobot` is not installed).
5. Document inputs, flags, and limits under [Export a LeRobot policy](docs/reference.md#export-a-lerobot-policy) and update the README table.

## Pull requests

- Keep changes focused and backed by regression tests.
- Write docs in plain, concrete English; distinguish shipped behavior from plans.
- Back performance or accuracy claims with commands others can run.
- Never commit model weights, datasets, or `.velta` artifacts.

By contributing, you agree to license your contributions under [Apache-2.0](LICENSE).
