"""Compile, export, inspect, run and benchmark Velta programs."""

import ctypes as ct
import json
import platform
import subprocess
import sys
from argparse import ArgumentParser
from hashlib import sha256
from importlib import import_module
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from time import perf_counter_ns
from typing import get_args

import numpy as np

from . import _execution, _files, _flight, _native, _npz, compile, load_file
from ._layers import Arithmetic, Reshape, Update


class Parser(ArgumentParser):
    def error(self, message):
        self.exit(2, f"velta: {message}\n")


_CUDA_PROBE = """
import ctypes as ct
driver = ct.CDLL("libcuda.so.1")
count = ct.c_int()
if driver.cuInit(0) or driver.cuDeviceGetCount(ct.byref(count)) or not count.value:
    raise SystemExit(1)
print(count.value)
"""
_METAL_PROBE = """
import ctypes as ct
metal = ct.CDLL("/System/Library/Frameworks/Metal.framework/Metal")
metal.MTLCreateSystemDefaultDevice.restype = ct.c_void_p
if not metal.MTLCreateSystemDefaultDevice():
    raise SystemExit(1)
"""


def _probe(code):
    # Keep driver initialization and any driver failures outside this process.
    try:
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-c", code],
            timeout=5,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode:
        return None
    return result.stdout.strip() or "ok"


def _gpu_available():
    """Whether the NVIDIA driver loads and reports at least one CUDA device."""
    return _probe(_CUDA_PROBE) is not None


def _metal_available():
    """Whether macOS reports a default Metal GPU."""
    return sys.platform == "darwin" and _probe(_METAL_PROBE) is not None


def doctor(args):
    def installed(name, fallback="not installed"):
        try:
            return version(name)
        except PackageNotFoundError:
            return fallback

    print(f"Velta: {installed('velta', 'source checkout')}")
    print(f"Python: {platform.python_version()}")
    print(f"Platform: {platform.system()} {platform.machine()}")
    print(f"NumPy: {np.__version__}")
    runtime = None
    try:
        lib = _native._lib()
        runtime = Path(lib._name)
        print(
            f"libvelta: {lib.velta_version().decode()} "
            f"(format v{lib.velta_format_version()}) at {runtime}"
        )
        features = getattr(lib, "velta_cpu_features", None)
        if features:
            features.restype = ct.c_char_p
        print("CPU kernels:", features().decode() if features else "unknown")
    except (RuntimeError, AttributeError, OSError) as exc:
        print("libvelta: unavailable -", str(exc).partition("\n")[0] or "load failed")
        print("CPU kernels: unavailable (NumPy reference only)")
    print("Devices (plugin = library file found on disk; GPU = hardware and driver):")
    if runtime:
        threads = _execution.Execution("native").effective_threads()
        print(f"CPU: available (libvelta, {threads} default threads)")
    else:
        print("CPU: NumPy reference only (libvelta unavailable)")
    usable = ["cpu"] if runtime else []
    for device, label, probe in (
        ("cuda", "CUDA", _gpu_available),
        ("metal", "Metal", _metal_available),
    ):
        path = _native.plugin_path(device, runtime)
        found = path.is_file()
        print(f"{label} plugin: {'found' if found else 'missing'} ({path})")
        gpu = probe()
        if device == "metal" and sys.platform != "darwin":
            detail = "unavailable (requires macOS)"
        else:
            detail = "available" if gpu else "unavailable"
        print(f"{label} GPU: {detail}")
        if runtime and found and gpu:
            usable.append(device)
    print("Usable devices:", ", ".join(usable) or "none (NumPy reference only)")
    for name in ("torch", "tinygrad", "lerobot"):
        print(f"{name}: {installed(name)}")
    cli = _native.cli_path()
    print("velta-run:", cli if cli.is_file() else "not installed")


def _name(names, i):
    return f" {names[i]!r}" if names and names[i] is not None else ""


def info(program):
    print(f"arithmetic: {program.arithmetic}")
    names = program.input_names
    for i, (dtype, shape) in enumerate(zip(program.input_dtypes, program.input_shapes)):
        print(f"input {i}: {dtype} {shape}{_name(names, i)}")
    names = program.output_names
    for i, (dtype, shape) in enumerate(
        zip(program.output_dtypes, program.output_shapes)
    ):
        print(f"output {i}: {dtype} {shape}{_name(names, i)}")
    print(f"aliases (output -> input): {program.aliases}")
    print(f"{program.num_steps} steps, {program.macs} MACs")
    for name, size in (
        ("parameters", program.parameter_bytes),
        ("arena", program.arena_bytes),
    ):
        print(f"{name}: {size} bytes ({size / 2**20:.2f} MiB)")
    meta = program.metadata
    if meta is None:
        print("metadata: none")
    else:
        text = json.dumps(meta, indent=2, ensure_ascii=False)
        print("metadata:", text.replace("\n", "\n  "))


arrays = _npz.arrays


def build(args):
    module, sep, attr = args.model.partition(":")
    if not sep or not module or not attr:
        raise ValueError("expected MODULE:ATTR")
    import torch

    sys.path.insert(0, str(Path.cwd()))
    try:
        model = getattr(import_module(module), attr)
        if not isinstance(model, torch.nn.Module):
            model = model()
    finally:
        sys.path.pop(0)
    if not isinstance(model, torch.nn.Module):
        raise TypeError("expected a torch.nn.Module or a factory returning one")

    rng = np.random.default_rng(0)

    def example(spec):
        dims, sep, dtype = spec.partition(":")
        shape = tuple(map(int, dims.split(",")))
        if not sep or dtype == "float32":
            return rng.standard_normal(shape, dtype=np.float32)
        if dtype in ("int32", "int64"):
            return np.zeros(shape, dtype)
        if dtype == "bool":
            return np.ones(shape, dtype)
        raise ValueError(f"unsupported input dtype: {dtype}")

    inputs = arrays(args.inputs) if args.inputs else map(example, args.input)
    inputs = tuple(map(torch.from_numpy, inputs))
    calibration = None
    if args.calibration:
        specs = [(x.numpy().dtype, tuple(x.shape)) for x in inputs]
        calibration = [
            tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in xs)
            for xs in _npz.samples(args.calibration, specs)
        ]
    program = compile(
        model.eval(), inputs, arithmetic=args.arithmetic, calibration=calibration
    )
    program.save(args.output)
    info(program)


def _load(args):
    return load_file(
        args.program,
        backend=args.backend,
        mode=args.mode,
        threads=args.threads,
        device=args.device,
    )


def run(args):
    if args.simulate:
        # Fail before loading: simulate() runs the NumPy arena kernels on the CPU.
        _execution.check_simulate(
            _execution.Execution(
                "native", args.device or "cpu", args.mode or "exact", args.threads
            )
        )
    program = _load(args)
    execute = program.simulate if args.simulate else program
    result = execute(*arrays(args.inputs, len(program.input_shapes)))
    outputs = result if isinstance(result, tuple) else (result,)
    buffer = BytesIO()
    np.savez(buffer, *outputs)
    _files.publish(args.output, buffer.getbuffer(), overwrite=args.overwrite)
    names = program.output_names
    for i, x in enumerate(outputs):
        digest = sha256(x.tobytes()).hexdigest()[:12]
        print(f"output {i}: {x.dtype} {x.shape}{_name(names, i)} sha256={digest}")


def _bench_inputs(program):
    rng = np.random.default_rng(0)
    # Token IDs may have a one-row vocabulary. Cache writes need distinct IDs.
    indices = set()
    n = len(program._inputs)
    for step in program._plan:
        if isinstance(step.op, Update):
            i = step.inputs[1]
            while i >= n and isinstance(program._plan[i - n].op, Reshape):
                i = program._plan[i - n].inputs[0]
            indices.add(i)
    for i, (dtype, shape) in enumerate(program._inputs):
        if dtype == "float32":
            yield rng.standard_normal(shape, dtype=np.float32)
        elif dtype == "bool":
            yield np.ones(shape, dtype=bool)
        elif i in indices:
            yield np.arange(np.prod(shape), dtype=np.int32).reshape(shape)
        else:
            yield np.zeros(shape, dtype=np.int32)


def _peak_rss():
    try:
        import resource
    except ImportError:
        return "unavailable"
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return f"{peak / (2**20 if sys.platform == 'darwin' else 1024):.2f}"


def bench(args):
    if args.samples < 1 or args.warmup < 0:
        raise ValueError("--samples must be positive and --warmup nonnegative")
    start = perf_counter_ns()
    program = _load(args)
    load_ms = (perf_counter_ns() - start) / 1e6
    inputs = tuple(_bench_inputs(program))
    for _ in range(args.warmup):
        program(*inputs)
    times = []
    for _ in range(args.samples):
        start = perf_counter_ns()
        result = program(*inputs)
        times.append((perf_counter_ns() - start) / 1e6)
    median, p95, p99 = np.percentile(times, (50, 95, 99))
    print(f"file: {args.program} ({args.program.stat().st_size / 2**20:.2f} MiB)")
    info(program)
    print(program._execution.describe())
    print(f"samples: {args.samples} | warmup: {args.warmup}")
    print(f"cold-load ms: {load_ms:.4f}")
    print(f"median ms: {median:.4f} | p95 ms: {p95:.4f} | p99 ms: {p99:.4f}")
    print(f"throughput: {1000 / median:.2f} Hz | peak RSS MiB: {_peak_rss()}")
    outputs = result if isinstance(result, tuple) else (result,)
    for i, x in enumerate(outputs):
        print(f"output {i} SHA-256: {sha256(x.tobytes()).hexdigest()}")


def audit_cmd(args):
    report = _flight.audit(
        args.program,
        inputs_path=args.inputs,
        device=args.device,
        threads=args.threads,
        samples=args.samples,
        warmup=args.warmup,
        max_drift=args.max_drift,
    )
    if args.json:
        text = json.dumps(report, indent=2) + "\n"
        _files.publish(args.json, text.encode("utf-8"), overwrite=args.overwrite)
    status = "PASS" if report["passed"] else "FAIL"
    print(f"audit: {status} | {report['arithmetic']} | device={report['device']}")
    print(f"model SHA-256: {report['model_sha256']}")
    et = report["exact_timing"]
    print(
        f"exact: median {et['median_ms']:.4f} ms | p99 {et['p99_ms']:.4f} ms ({et['hz']:.2f} Hz)"
    )
    if report["fast_timing"]:
        ft = report["fast_timing"]
        print(
            f"fast:  median {ft['median_ms']:.4f} ms | p99 {ft['p99_ms']:.4f} ms ({ft['hz']:.2f} Hz)"
        )
        print(
            f"drift (fast vs exact): max_abs={report['fast_vs_exact_max_abs_drift']:.6g} "
            f"| rms={report['fast_vs_exact_rms_drift']:.6g}"
        )
    if report["cpu_exact_bit_match"] is not None:
        print(f"CPU exact bit-match: {report['cpu_exact_bit_match']}")
    for reason in report["reasons"]:
        print(f"error: {reason}", file=sys.stderr)
    if not report["passed"]:
        raise SystemExit(1)


def replay_cmd(args):
    report = _flight.replay(
        args.log,
        args.program,
        device=args.device,
        mode=args.mode,
        threads=args.threads,
        backend=args.backend,
    )
    if args.json:
        text = json.dumps(report, indent=2) + "\n"
        _files.publish(args.json, text.encode("utf-8"), overwrite=args.overwrite)
    status = "PASS" if report["passed"] else "FAIL"
    print(
        f"replay: {status} | {report['matched_ticks']}/{report['ticks']} ticks bit-exact "
        f"({report['recorded_device']}:{report['recorded_mode']} -> "
        f"{report['replay_device']}:{report['replay_mode']})"
    )
    print(f"model SHA-256: {report['model_sha256']}")
    print(
        f"replay latency: median {report['median_replay_ms']:.4f} ms | "
        f"max {report['max_replay_ms']:.4f} ms"
    )
    if not report["passed"]:
        first = report["mismatches"][0]
        print(
            f"first divergence at tick {first['tick']}: "
            f"expected {first['expected_sha256'][0][:12]}..., "
            f"got {first['actual_sha256'][0][:12]}...",
            file=sys.stderr,
        )
        raise SystemExit(1)


def main(argv=None):
    parser = Parser(prog="velta", description=__doc__)
    commands = parser.add_subparsers(required=True)

    def execution_options(sub):
        # Omitted options resolve as in velta.load(); explicit ones are honored.
        sub.add_argument(
            "--device",
            choices=_execution.DEVICES,
            help="cpu (default), or cuda or metal through a native plugin",
        )
        sub.add_argument(
            "--mode",
            choices=_execution.MODES,
            help="exact (default) or fast; fast requires the native backend",
        )
        sub.add_argument("--threads", type=int, metavar="T", help="native CPU threads")

    def command(func, help):
        sub = commands.add_parser(func.__name__, help=help)
        sub.add_argument("program", type=Path, metavar="PROGRAM.velta")
        sub.set_defaults(func=func)
        return sub

    create = commands.add_parser("compile", help="compile a PyTorch model")
    create.add_argument("model", metavar="MODULE:ATTR")
    inputs = create.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--input", action="append", metavar="SHAPE[:DTYPE]")
    inputs.add_argument("--inputs", metavar="FILE.npz")
    create.add_argument("--arithmetic", default="float32", choices=get_args(Arithmetic))
    create.add_argument(
        "--calibration", metavar="FILE.npz", help="GPTQ samples stacked on axis 0"
    )
    create.add_argument("-o", "--output", required=True)
    export = commands.add_parser("export", help="export and verify a checkpoint")
    robot = export.add_subparsers(required=True).add_parser(
        "lerobot", help="ACT, Diffusion Policy, SmolVLA, PI0 or PI0.5"
    )
    robot.add_argument(
        "checkpoint",
        metavar="CHECKPOINT",
        help="local directory or Hugging Face repo ID",
    )
    robot.add_argument(
        "--revision", help="Hugging Face branch, tag or commit (repo IDs only)"
    )
    robot.add_argument("-o", "--output", required=True, type=Path, metavar="FILE.velta")
    robot.add_argument(
        "--overwrite", action="store_true", help="replace an existing output"
    )
    robot.add_argument("--arithmetic", choices=get_args(Arithmetic), default="float32")
    language = robot.add_mutually_exclusive_group()
    language.add_argument("--task", help="freeze this SmolVLA or PI0 instruction")
    language.add_argument(
        "--tokens",
        type=int,
        metavar="L",
        help="accept L SmolVLA, PI0 or PI0.5 token IDs at runtime",
    )
    robot.add_argument(
        "--fixed-noise",
        type=int,
        metavar="SEED",
        help="freeze SmolVLA, PI0, PI0.5 or Diffusion Policy noise",
    )
    robot.add_argument(
        "--calibration",
        type=Path,
        metavar="FILE.npz",
        help="stacked samples for GPTQ with bf16-int8 or bf16-int4",
    )
    robot.add_argument("--eval", type=Path, metavar="FILE.npz", help="held-out samples")
    robot.add_argument(
        "--samples", type=int, default=30, help="limit per archive (default: 30)"
    )
    execution_options(robot)
    robot.add_argument(
        "--backend",
        choices=_execution.BACKENDS,
        help="verify in native or numpy (default: native when available)",
    )
    robot.add_argument("--max-error", type=float, help="maximum absolute action error")
    robot.add_argument("--no-bench", action="store_true", help="skip latency timing")
    commands.add_parser(
        "doctor", help="check runtime and optional packages"
    ).set_defaults(func=doctor)
    command(info, "show inputs, outputs and program size")
    timing = command(bench, "benchmark with deterministic synthetic inputs")
    timing.add_argument(
        "--samples", type=int, default=30, metavar="N", help="timed calls (default: 30)"
    )
    timing.add_argument(
        "--warmup", type=int, default=3, metavar="N", help="untimed calls (default: 3)"
    )
    execute = command(run, "run NumPy inputs and save outputs")
    for sub in (execute, timing):
        execution_options(sub)
        sub.add_argument(
            "--backend",
            choices=_execution.BACKENDS,
            help="default: native for BF16 files when available, else numpy",
        )
    execute.add_argument(
        "--overwrite", action="store_true", help="replace an existing output"
    )
    execute.add_argument("inputs", metavar="INPUT.npz", help="arrays arr_0, arr_1, ...")
    execute.add_argument(
        "-o", "--output", default="outputs.npz", help="new file (default: outputs.npz)"
    )
    execute.add_argument(
        "--simulate",
        action="store_true",
        help="run NumPy kernels in the static arena (CPU, exact only)",
    )
    aud = commands.add_parser(
        "audit", help="verify exact/fast drift, zero-NaN health, and latency"
    )
    aud.add_argument("program", type=Path, metavar="PROGRAM.velta")
    aud.add_argument("--inputs", type=Path, metavar="INPUT.npz", help="optional inputs")
    aud.add_argument("--device", choices=_execution.DEVICES, help="cpu, cuda, or metal")
    aud.add_argument("--threads", type=int, metavar="T", help="native CPU threads")
    aud.add_argument("--samples", type=int, default=10, metavar="N")
    aud.add_argument("--warmup", type=int, default=2, metavar="N")
    aud.add_argument(
        "--max-drift", type=float, metavar="FLOAT", help="fail if max abs drift exceeds"
    )
    aud.add_argument(
        "--json", type=Path, metavar="REPORT.json", help="write JSON report"
    )
    aud.add_argument("--overwrite", action="store_true", help="replace existing report")
    aud.set_defaults(func=audit_cmd)

    rep = commands.add_parser(
        "replay", help="replay a .vrec flight log and verify bit-exact digests"
    )
    rep.add_argument("log", type=Path, metavar="FLIGHT.vrec")
    rep.add_argument("program", type=Path, metavar="PROGRAM.velta")
    execution_options(rep)
    rep.add_argument("--backend", choices=_execution.BACKENDS)
    rep.add_argument(
        "--json", type=Path, metavar="REPORT.json", help="write JSON report"
    )
    rep.add_argument("--overwrite", action="store_true", help="replace existing report")
    rep.set_defaults(func=replay_cmd)
    args = parser.parse_args(argv)
    try:
        if hasattr(args, "checkpoint"):
            if not find_spec("torch") or not find_spec("lerobot"):
                raise ImportError(
                    "LeRobot export requires pip install -e '.[lerobot]' from the Velta checkout"
                )
            from .lerobot._export import export

            export(
                args.checkpoint,
                args.output,
                arithmetic=args.arithmetic,
                task=args.task,
                tokens=args.tokens,
                fixed_noise=args.fixed_noise,
                revision=args.revision,
                calibration=args.calibration,
                evaluation=args.eval,
                samples=args.samples,
                backend=args.backend,
                device=args.device,
                mode=args.mode,
                threads=args.threads,
                max_error=args.max_error,
                bench=not args.no_bench,
                overwrite=args.overwrite,
            )
        elif hasattr(args, "model"):
            build(args)
        elif args.func is info:
            info(load_file(args.program, backend="numpy"))
        else:
            args.func(args)
    except Exception as e:
        parser.error(" ".join(str(e).splitlines()))


if __name__ == "__main__":
    main()
