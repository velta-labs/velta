"""Time verified batch-one programs in fresh processes, one per thread count and workload."""

import argparse
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def device(target):
    if target.startswith("velta._native:run_cuda_"):
        return "cuda"
    if target.startswith("velta._native:run_metal_"):
        return "metal"
    return "cpu"


def pin(threads):
    """On Linux prefer one logical CPU per core, respecting the caller's affinity."""
    if not hasattr(os, "sched_getaffinity"):
        return
    allowed = sorted(os.sched_getaffinity(0))
    cores = {}
    for cpu in allowed:
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        if path.exists():
            cores.setdefault(path.read_text(), cpu)
    cpus = list(cores.values()) if len(cores) >= threads else allowed
    os.sched_setaffinity(0, cpus[:threads])


def worker(action, name, engine, directory, dest, target, samples, mode="exact"):
    pin(int(os.environ["VELTA_THREADS"]))
    # Import after pinning so BLAS worker threads inherit the same CPU set.
    import numpy as np

    from ._gate import backend, check, check_outputs, cpu_features, vnni_active
    from ._workloads import MODELS, prepare, workload

    directory, dest = Path(directory), Path(dest)
    if action == "prepare":
        try:
            return str(prepare(name, engine, directory))
        except (FileNotFoundError, ModuleNotFoundError) as exc:
            print(f"Cannot prepare {name} {engine}: {exc}", file=sys.stderr)
            return None
    if action == "reference":
        predict = workload(name, engine, directory, backend("run_numpy"))
        np.save(dest, predict())
        return None

    predict = workload(name, engine, directory, backend(target))
    expected = np.load(dest)
    actual = predict()

    check_mode = "fast" if engine == "Velta-f32" else mode
    if mode == "fast" and name in MODELS:
        # Chained BF16 layers can flip BF16 midpoints under FMA; keep 1-op checks strict.
        tol = 5e-2 if engine == "Velta-i8" else 2e-3
        check(
            expected,
            actual,
            f"{name} {engine} {target}",
            check_mode,
            rtol=tol,
            atol=tol,
        )
        if expected.dtype == np.float32:
            diff = float(np.max(np.abs(expected - actual))) if expected.size else 0.0
            print(f"  [{name} {engine} fast max_abs_diff={diff:.6g}]", file=sys.stderr)
    elif name not in MODELS:
        check_outputs(
            predict.program,
            expected,
            actual,
            f"{name} {engine} {target}",
            check_mode,
            vnni=vnni_active(target),
        )
    else:
        check(expected, actual, f"{name} {engine} {target}", check_mode)
    del expected, actual
    predict()
    times = []
    for _ in range(int(samples)):
        start = perf_counter_ns()
        predict()
        times.append((perf_counter_ns() - start) / 1e6)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return {
        "identity": {
            "backend": target,
            "device": device(target),
            "mode": mode,
            "arithmetic": "float32" if engine == "Velta-f32" else "bf16-int8",
            "threads": int(os.environ["VELTA_THREADS"]),
            "cpu_features": cpu_features(),
            "samples": int(samples),
        },
        "median_ms": round(float(np.median(times)), 6),
        "p99_ms": round(float(np.percentile(times, 99)), 6),
        "peak_rss_mib": round(rss / (1024**2 if sys.platform == "darwin" else 1024), 2),
    }


def results(suite, threads, target, samples, mode="exact", model_engine=None):
    from ._workloads import ENGINES, MODELS, files, synthetics

    if target.startswith("velta._native:"):
        suffix = "" if device(target) == "cpu" else "-" + device(target)
    else:
        suffix = "-" + target
    if mode == "fast":
        suffix += "-fast"
    if suite == "models":
        engines = [model_engine] if model_engine else ENGINES
        jobs = [(name, engine) for name in MODELS for engine in engines]
    else:
        names = (
            ("SmolVLA/linear", "decode/linear") if suite == "quick" else synthetics()
        )
        jobs = [(name, "Velta-i8") for name in names]
    for name, engine in jobs:
        with TemporaryDirectory(dir=".", prefix=".bench-", suffix="_cache") as tmp:
            dest = Path(tmp) / "expected.npy"
            directory = tmp

            def launch(action, t):
                variables = (
                    "VELTA_THREADS",
                    "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "MKL_NUM_THREADS",
                )
                env = dict(os.environ, **dict.fromkeys(variables, str(t)))
                if suite != "models":
                    # These BF16 layers use no BLAS. Its startup pool otherwise
                    # competes with the C kernels during sub-millisecond runs.
                    env["OPENBLAS_NUM_THREADS"] = "1"
                cmd = [
                    sys.executable,
                    "-m",
                    "bench.bench",
                    "--worker",
                    action,
                    name,
                    engine,
                    directory,
                    str(dest),
                    target,
                    str(samples),
                    mode,
                ]
                return json.loads(subprocess.check_output(cmd, env=env))

            file_mib = None
            if suite == "models":
                directory = launch("prepare", threads[0])
                if not directory:
                    sys.exit(f"Missing workload: {name} {engine}")
                size = sum(
                    p.stat().st_size for p in files(Path(directory), name, engine)
                )
                file_mib = round(size / 1024**2, 2)
            for t in threads:
                # BF16 is invariant across thread counts. BLAS float32 may differ.
                if engine == "Velta-f32" or not dest.exists():
                    launch("reference", t)
                yield name, engine + suffix, str(t), file_mib, launch("time", t)


def main():
    if sys.argv[1:2] == ["--worker"]:
        print(json.dumps(worker(*sys.argv[2:])))
        return

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite", choices=("quick", "synthetic", "models"), default="quick"
    )
    parser.add_argument("--threads", default="1")
    parser.add_argument(
        "--engine",
        choices=("Velta-i8", "Velta-f32"),
        help="limit models to one arithmetic",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        help="model fixtures (default VELTA_BENCH_DIR or .velta-bench)",
    )
    parser.add_argument("--compare", type=Path, help="matching run saved with --save")
    parser.add_argument("--save", type=Path)
    parser.add_argument(
        "--backend", default="run_numpy", help="run_numpy, simulate or module:callable"
    )
    parser.add_argument(
        "--mode",
        choices=("exact", "fast"),
        default="exact",
        help="verification mode for BF16/INT8 outputs",
    )
    parser.add_argument("--samples", type=int, help="default 30, or 5 for quick")
    parser.add_argument("--fail-on-regression", action="store_true")
    parser.add_argument(
        "--threshold",
        type=float,
        default=5,
        help="allowed median latency increase in percent",
    )
    args = parser.parse_args()
    if args.data_dir is not None:
        os.environ["VELTA_BENCH_DIR"] = str(args.data_dir)
    if args.fail_on_regression and not args.compare:
        parser.error("--fail-on-regression requires --compare FILE")
    if args.backend.startswith("velta._native:run_") and not args.backend.endswith(
        "_" + args.mode
    ):
        parser.error("native backend must match --mode")
    if args.engine and args.suite != "models":
        parser.error("--engine requires --suite models")
    try:
        threads = [int(t) for t in args.threads.split(",")]
    except ValueError:
        parser.error("expected comma-separated thread counts")
    samples = args.samples
    if samples is None:
        samples = 5 if args.suite == "quick" else 30
    if min(threads) < 1 or samples < 1 or not 0 <= args.threshold < float("inf"):
        parser.error(
            "expected positive threads and samples and a nonnegative threshold"
        )

    section = "models" if args.suite == "models" else "synthetic"
    baseline = (
        json.loads(args.compare.read_text()).get(section, {}) if args.compare else {}
    )
    print(
        f"backend={args.backend} device={device(args.backend)} mode={args.mode} samples={samples}"
    )
    saved = {}
    failed = False
    print(
        f"{'Workload':<23} {'Engine':<18} {'T':>2} {'median ms':>10} {'p99 ms':>10} {'RSS MiB':>9} {'base ms':>10} {'speedup':>8}",
        flush=True,
    )
    for name, engine, t, file_mib, result in results(
        args.suite, threads, args.backend, samples, args.mode, args.engine
    ):
        rows = saved.setdefault(name, {}).setdefault(engine, {})
        if file_mib is not None:
            rows["file_mib"] = file_mib
        rows[t] = result
        previous = baseline.get(name, {}).get(engine, {}).get(t, {})
        old = previous.get("median_ms")
        if args.compare and (
            old is None or previous.get("identity") != result["identity"]
        ):
            parser.error(f"missing or incompatible baseline for {name} {engine} {t}T")
        ms = result["median_ms"]
        regressed = old is not None and ms > old * (1 + args.threshold / 100)
        failed |= regressed
        base = f"{old:.4f}" if old is not None else "-"
        ratio = f"{old / ms:.2f}x" if old is not None else "-"
        print(
            f"{name:<23} {engine:<18} {t:>2} {ms:10.4f} {result['p99_ms']:10.4f} "
            f"{result['peak_rss_mib']:9.1f} {base:>10} {ratio:>8}",
            flush=True,
        )
    if not saved:
        parser.error("no workloads ran")
    if args.save:
        args.save.write_text(json.dumps({section: saved}, indent=2) + "\n")
    if args.fail_on_regression and failed:
        sys.exit("Median latency threshold exceeded")


if __name__ == "__main__":
    main()
