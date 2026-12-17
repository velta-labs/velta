"""Export a whole LeRobot policy and verify the exact bytes that will be saved."""

from __future__ import annotations

import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np

import velta
from velta import _bf16, _execution, _files, _npz

from . import _adapters


def _gram_bytes(model, inputs):
    from velta import _gptq, _torch

    # Shared projections (e.g. the ten denoising steps) only get one Gram.
    layers, _ = _torch.capture(model, tuple(map(_torch.spec, inputs)))
    return _gptq.peak_gram_bytes(layers, len(inputs))


def _samples(path, inputs, limit):
    import torch

    if path is None:
        return []
    specs = [(x.numpy().dtype, tuple(x.shape)) for x in inputs]
    return [
        tuple(torch.from_numpy(np.ascontiguousarray(x)) for x in xs)
        for xs in _npz.samples(path, specs, limit)
    ]


def _smoke(spec):
    import torch

    from ._processors import random_inputs

    generator = torch.Generator().manual_seed(0)
    return random_inputs(spec.input_names, spec.example_inputs, generator)


def _runtime_label(execution):
    if not execution.native:
        return "NumPy reference"
    return f"libvelta ({execution.mode}) on {execution.device}"


def _verify(program, predict, observations, max_error, bench):
    errors = []
    for xs in observations:
        inputs = tuple(x.numpy() for x in xs)
        actual = program(*inputs)
        expected = predict(*xs).numpy()
        if actual.shape != expected.shape:
            raise ValueError(
                f"Action shape {actual.shape} differs from LeRobot {expected.shape}"
            )
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise ValueError("Non-finite action in Velta or LeRobot output")
        errors.append(np.abs(actual.astype(np.float64) - expected))
    maximum = np.max(errors)
    if max_error is not None and maximum > max_error:
        raise ValueError(
            f"Max absolute action error {maximum:.6g} exceeds --max-error {max_error}"
        )
    latency = "skipped"
    if bench:
        times = []
        for _ in range(5):
            start = perf_counter()
            y = program(*inputs)
            times.append((perf_counter() - start) * 1000)
            if not np.isfinite(y).all():
                raise ValueError("Non-finite action during timing")
        median, p95 = np.percentile(times, (50, 95))
        latency = f"median {median:.2f} ms, p95 {p95:.2f} ms ({len(times)} warm runs)"
    return maximum, np.mean(errors), latency


def _check(output, overwrite, threads, samples, tokens, max_error, evaluation, calib):
    if output.exists() and not overwrite:
        raise FileExistsError(f"File exists: {output}")
    for name, value in (("threads", threads), ("samples", samples), ("tokens", tokens)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f"--{name} must be positive")
    if max_error is not None and (not math.isfinite(max_error) or max_error < 0):
        raise ValueError("--max-error must be finite and nonnegative")
    if evaluation and calib and Path(evaluation).samefile(calib):
        raise ValueError(
            "--eval must be separate from --calibration for held-out evaluation"
        )


def export(
    checkpoint: str | os.PathLike,
    output: str | os.PathLike,
    *,
    arithmetic: velta.Arithmetic = "float32",
    task: str | None = None,
    tokens: int | None = None,
    fixed_noise: int | None = None,
    revision: str | None = None,
    calibration: str | os.PathLike | None = None,
    evaluation: str | os.PathLike | None = None,
    samples: int = 30,
    backend: velta.Backend | None = None,
    device: velta.Device | None = None,
    mode: velta.Mode | None = None,
    threads: int | None = None,
    max_error: float | None = None,
    bench: bool = True,
    overwrite: bool = False,
) -> velta.Program:
    """Compile a LeRobot ACT, Diffusion Policy, SmolVLA, PI0 or PI0.5 checkpoint.

    ``checkpoint`` is a local directory or a Hugging Face repo ID (optionally
    at ``revision``). The file stores input and output names and the policy
    contract (schema "velta.lerobot.v1") so VeltaPolicy needs no extra
    configuration. Before saving, the exact bytes are loaded with the resolved
    execution options and compared against LeRobot's float32 policy. Omitted
    execution options verify in libvelta (CPU, exact) when available, else in
    NumPy. Explicit mode="fast" or a GPU device requires libvelta.

    ``calibration`` and ``evaluation`` are NPZ archives (arr_0, arr_1, ...) of
    samples stacked on axis 0, in input order. Prints a report and returns the
    verified program. The file is published atomically.
    """
    import torch

    output = Path(output)
    if task is not None and tokens is not None:
        raise ValueError("Pass either task or tokens, not both")
    _check(
        output, overwrite, threads, samples, tokens, max_error, evaluation, calibration
    )
    # Reject contradictory execution options before any expensive work.
    _execution.resolve(
        arithmetic,
        backend=backend,
        device=device,
        mode=mode,
        threads=threads,
        available=lambda: False,
    )
    previous = os.getenv("VELTA_THREADS")
    torch_threads = torch.get_num_threads()
    try:
        if threads:
            os.environ["VELTA_THREADS"] = str(threads)
        torch.set_num_threads(_bf16._threads())
        with torch.no_grad():
            return _export(
                checkpoint, output, arithmetic, revision,
                _adapters.ExportOptions(task, tokens, fixed_noise),
                calibration, evaluation, samples,
                dict(backend=backend, device=device, mode=mode, threads=threads),
                max_error, bench, overwrite,
            )  # fmt: skip
    finally:
        torch.set_num_threads(torch_threads)
        if previous is None:
            os.environ.pop("VELTA_THREADS", None)
        else:
            os.environ["VELTA_THREADS"] = previous


def _export(
    name, output, arithmetic, revision, options, calibration, evaluation, limit,
    execution, max_error, bench, overwrite,
):  # fmt: skip
    checkpoint = _adapters.resolve_checkpoint(name, revision)
    spec = _adapters.adapter(checkpoint.family)(checkpoint, options)
    inputs, names = spec.example_inputs, spec.input_names
    if len(names) != len(inputs):
        raise RuntimeError("Adapter returned one name per input")
    train = _samples(calibration, inputs, limit)
    test = _samples(evaluation, inputs, limit)
    gptq = train if arithmetic != "float32" and train else None
    if gptq:
        size = _gram_bytes(spec.model, inputs)
        print(
            f"GPTQ: {len(train)} samples, estimated Gram matrices per pass "
            f"(peak): {size / 2**20:.1f} MiB",
            flush=True,
        )
    compiled = velta.compile(
        spec.model, inputs, arithmetic=arithmetic, calibration=gptq
    ).with_metadata(spec.metadata, input_names=names, output_names=spec.output_names)
    spec.model = None  # Free the traced policy before loading LeRobot's.
    shape = compiled.output_shapes[0]
    steps = shape[1] if len(shape) == 3 else 1
    if spec.metadata.get("chunk_size") != steps:
        raise RuntimeError(
            f"Metadata chunk_size {spec.metadata.get('chunk_size')} differs from "
            f"the action output {shape}"
        )
    data = compiled.to_bytes()
    del compiled
    resolved = _execution.resolve(arithmetic, prefer_native=True, **execution)
    program = velta.load(
        data,
        backend=resolved.backend,
        **(
            dict(device=resolved.device, mode=resolved.mode, threads=resolved.threads)
            if resolved.native
            else {}
        ),
    )
    if test:
        observations, label = test, "held-out"
    elif train:
        observations, label = train, "in-sample"
    else:
        observations, label = [_smoke(spec)], "not evaluated (synthetic smoke)"
    maximum, mean, latency = _verify(
        program, spec.reference_fn, observations, max_error, bench
    )
    _files.publish(output, data, overwrite=overwrite)
    _report(name, checkpoint, program, output, len(data), resolved)
    print(f"Accuracy: {label}, n={len(observations)} vs LeRobot eager float32")
    print(f"Absolute action error: max {maximum:.6g}, mean {mean:.6g}")
    print(f"Latency: {latency}")
    print("Numerical comparison only. Robot task success has not been evaluated.")
    return program


def _report(name, checkpoint, program, output, size, resolved):
    meta = program.metadata or {}
    slots = ", ".join(
        f"[{i}] {key} {dtype} {shape}"
        for i, (key, dtype, shape) in enumerate(
            zip(program.input_names, program.input_dtypes, program.input_shapes)
        )
    )
    revision = f" @ {checkpoint.revision}" if checkpoint.revision else ""
    print("Export & Verification Report")
    print(f"Checkpoint: {name}{revision}")
    print(f"Policy: {checkpoint.family} | arithmetic: {program.arithmetic}")
    print(f"Inputs: {slots}")
    print(
        f"Output: {program.output_dtypes[0]} {program.output_shapes[0]} "
        f"({program.output_names[0]})"
    )
    print(
        f"Metadata: {meta.get('schema')} | chunk_size {meta.get('chunk_size')} | "
        f"n_action_steps {meta.get('n_action_steps')} | "
        f"n_obs_steps {meta.get('n_obs_steps')}"
    )
    print(f"File: {output} ({size / 2**20:.2f} MiB)")
    print(
        f"parameter_bytes: {program.parameter_bytes} | "
        f"arena_bytes: {program.arena_bytes}"
    )
    print(f"Runtime: {_runtime_label(resolved)} | {resolved.describe()}")
