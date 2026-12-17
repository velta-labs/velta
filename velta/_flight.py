"""Deterministic flight recording, cross-hardware replay, and policy audit."""

from __future__ import annotations

import json
import struct
import zlib
from collections import deque
from hashlib import sha256
from math import isfinite, prod
from pathlib import Path
from time import perf_counter_ns, time_ns

import numpy as np

from . import _files, _native, _npz, load_file
from ._layers import Reshape, Update

_MAGIC = b"\x89VREC\r\n\x01"
_RECORD_HDR = struct.Struct("<QQQQII")
_FLAG_DEADLINE_MISS = 1 << 0
_FLAG_COMPRESSED = 1 << 1


def _model_sha256(program) -> str:
    data = program._backing if program._backing is not None else program.to_bytes()
    return sha256(data).hexdigest()


def _synthetic_inputs(program, seed: int = 0) -> tuple[np.ndarray, ...]:
    rng = np.random.default_rng(seed)
    indices = set()
    n = len(program._inputs)
    for step in program._plan:
        if isinstance(step.op, Update):
            i = step.inputs[1]
            while i >= n and isinstance(program._plan[i - n].op, Reshape):
                i = program._plan[i - n].inputs[0]
            indices.add(i)
    xs = []
    for i, (dtype, shape) in enumerate(program._inputs):
        if dtype == "float32":
            xs.append(rng.standard_normal(shape, dtype=np.float32))
        elif dtype == "bool":
            xs.append(np.ones(shape, dtype=bool))
        elif i in indices:
            xs.append(np.arange(int(np.prod(shape)), dtype=np.int32).reshape(shape))
        else:
            xs.append(np.zeros(shape, dtype=np.int32))
    return tuple(xs)


def _as_tuple(outputs) -> tuple[np.ndarray, ...]:
    return outputs if isinstance(outputs, tuple) else (outputs,)


def _normalize_inputs(program, inputs) -> tuple[np.ndarray, ...]:
    if len(inputs) != len(program._inputs):
        raise ValueError(f"Expected {len(program._inputs)} inputs, got {len(inputs)}")
    out = []
    for i, (arr, spec) in enumerate(zip(inputs, program._inputs)):
        a = np.ascontiguousarray(arr)
        if a.dtype.name != spec.dtype or a.shape != spec.shape:
            raise ValueError(
                f"Input {i} expected {spec.dtype} {spec.shape}, got {a.dtype.name} {a.shape}"
            )
        out.append(a)
    return tuple(out)


class FlightRecorder:
    """Bounded ring-buffer flight recorder for deterministic policy replay.

    Wraps a loaded Velta Program, records every tick's exact input bytes,
    wall-clock latency, deadline status, and SHA-256 output digests, and
    serializes to a SHA-256-sealed .vrec binary log for cross-hardware replay.
    """

    def __init__(
        self,
        program,
        *,
        max_records: int = 256,
        compress: bool = True,
        deadline_ms: float | None = None,
    ):
        if max_records < 1:
            raise ValueError("max_records must be positive")
        if deadline_ms is not None and deadline_ms <= 0:
            raise ValueError("deadline_ms must be positive")
        self.program = program
        self.model_sha256 = _model_sha256(program)
        self.max_records = max_records
        self.compress = compress
        self.deadline_ns = None if deadline_ms is None else int(deadline_ms * 1e6)
        self._records: deque[tuple[int, int, int, int, bytes, tuple[bytes, ...]]] = (
            deque(maxlen=max_records)
        )
        self._tick = 0
        self.deadline_misses = 0

    def __len__(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()
        self._tick = 0
        self.deadline_misses = 0

    def call(self, *inputs):
        """Record one tick. Latency and deadlines cover only the program call.

        Input normalization, output hashing and compression are outside the timer.
        """
        xs = _normalize_inputs(self.program, inputs)
        ts = time_ns()
        t0 = perf_counter_ns()
        result = self.program(*xs)
        dt = perf_counter_ns() - t0
        outs = _as_tuple(result)
        digests = tuple(
            sha256(np.ascontiguousarray(y).tobytes()).digest() for y in outs
        )
        raw = b"".join(x.tobytes() for x in xs)
        flags = 0
        if self.deadline_ns is not None and dt > self.deadline_ns:
            flags |= _FLAG_DEADLINE_MISS
            self.deadline_misses += 1
        if self.compress:
            payload = zlib.compress(raw, level=1)
            flags |= _FLAG_COMPRESSED
        else:
            payload = raw
        self._records.append((self._tick, ts, dt, flags, payload, digests))
        self._tick += 1
        return result

    __call__ = call

    def to_bytes(self) -> bytes:
        header = {
            "version": 1,
            "model_sha256": self.model_sha256,
            "arithmetic": self.program.arithmetic,
            "mode": self.program._execution.mode,
            "device": self.program._execution.device,
            "inputs": [[s.dtype, list(s.shape)] for s in self.program._inputs],
            "outputs": [
                [self.program._specs[i].dtype, list(self.program._specs[i].shape)]
                for i in self.program._outputs
            ],
        }
        hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        parts = [_MAGIC, struct.pack("<I", len(hdr_bytes)), hdr_bytes]
        for tick, ts, dt, flags, payload, digests in self._records:
            parts.append(
                _RECORD_HDR.pack(tick, ts, dt, flags, len(payload), len(digests))
            )
            parts.extend(digests)
            parts.append(payload)
        body = b"".join(parts)
        return body + sha256(body).digest()

    def save(self, path: str | Path, *, overwrite: bool = False) -> Path:
        return _files.publish(path, self.to_bytes(), overwrite=overwrite)


def _parse_log(data: bytes) -> tuple[dict, list[dict]]:
    if len(data) < len(_MAGIC) + 4 + 32:
        raise ValueError("Truncated .vrec flight log")
    body, trailer = data[:-32], data[-32:]
    if sha256(body).digest() != trailer:
        raise ValueError("Flight log SHA-256 checksum mismatch")
    if not body.startswith(_MAGIC):
        raise ValueError("Not a valid .vrec flight log (bad magic)")
    pos = len(_MAGIC)
    (hdr_len,) = struct.unpack_from("<I", body, pos)
    pos += 4
    if pos + hdr_len > len(body):
        raise ValueError("Truncated flight log header")
    header = json.loads(body[pos : pos + hdr_len].decode("utf-8"))
    if header.get("version") != 1:
        raise ValueError(f"Unsupported .vrec version: {header.get('version')}")
    pos += hdr_len
    records = []
    while pos < len(body):
        if pos + _RECORD_HDR.size > len(body):
            raise ValueError("Truncated flight log record header")
        tick, ts, dt, flags, payload_len, n_out = _RECORD_HDR.unpack_from(body, pos)
        pos += _RECORD_HDR.size
        digest_bytes = 32 * n_out
        if pos + digest_bytes + payload_len > len(body):
            raise ValueError("Truncated flight log record payload")
        digests = [body[pos + 32 * i : pos + 32 * (i + 1)].hex() for i in range(n_out)]
        pos += digest_bytes
        raw = body[pos : pos + payload_len]
        pos += payload_len
        records.append(
            {
                "tick": tick,
                "timestamp_ns": ts,
                "recorded_latency_ms": dt / 1e6,
                "deadline_miss": bool(flags & _FLAG_DEADLINE_MISS),
                "output_sha256": digests,
                "payload": raw,
                "compressed": bool(flags & _FLAG_COMPRESSED),
            }
        )
    if not records:
        raise ValueError("Flight log contains no tick records")
    return header, records


def _unpack_inputs(raw: bytes, specs, compressed: bool) -> tuple[np.ndarray, ...]:
    # Bound each tick by the loaded model's specs, never by untrusted log metadata.
    if compressed:
        expected_bytes = sum(
            prod(shape) * np.dtype(dtype).itemsize for dtype, shape in specs
        )
        decomp = zlib.decompressobj()
        try:
            raw = decomp.decompress(raw, expected_bytes + 1)
        except zlib.error as exc:
            raise ValueError("Invalid compressed flight log input payload") from exc
        if not decomp.eof or decomp.unused_data or len(raw) != expected_bytes:
            raise ValueError("Invalid compressed flight log input payload")
    xs = []
    pos = 0
    for dtype_name, shape in specs:
        dt = np.dtype(dtype_name)
        count = prod(shape)
        nbytes = count * dt.itemsize
        if pos + nbytes > len(raw):
            raise ValueError("Truncated input tensor payload in flight log")
        arr = np.frombuffer(raw, dtype=dt, count=count, offset=pos)
        xs.append(arr.reshape(tuple(shape)).copy())
        pos += nbytes
    if pos != len(raw):
        raise ValueError("Unexpected trailing bytes in flight log input payload")
    return tuple(xs)


def replay(
    log_path: str | Path,
    program,
    *,
    device=None,
    mode=None,
    threads=None,
    backend=None,
) -> dict:
    """Replay a .vrec flight log against a .velta file or Program and verify digests."""
    if isinstance(program, (str, Path)):
        program = load_file(
            program, backend=backend, mode=mode, threads=threads, device=device
        )
    elif any(value is not None for value in (device, mode, threads, backend)):
        raise ValueError(
            "Cannot pass execution overrides when replaying against an already-loaded Program"
        )
    data = Path(log_path).read_bytes()
    header, records = _parse_log(data)
    actual_sha = _model_sha256(program)
    if header["model_sha256"] != actual_sha:
        raise ValueError(
            f"Model SHA-256 mismatch: log recorded {header['model_sha256'][:16]}..., "
            f"but program is {actual_sha[:16]}..."
        )
    if header["inputs"] != [[s.dtype, list(s.shape)] for s in program._inputs]:
        raise ValueError("Flight log input specs differ from program")
    mismatches = []
    latencies_ms = []
    for rec in records:
        xs = _unpack_inputs(rec["payload"], program._inputs, rec["compressed"])
        t0 = perf_counter_ns()
        result = program(*xs)
        latencies_ms.append((perf_counter_ns() - t0) / 1e6)
        outs = _as_tuple(result)
        actual_digests = [
            sha256(np.ascontiguousarray(y).tobytes()).hexdigest() for y in outs
        ]
        if actual_digests != rec["output_sha256"]:
            mismatches.append(
                {
                    "tick": rec["tick"],
                    "expected_sha256": rec["output_sha256"],
                    "actual_sha256": actual_digests,
                }
            )
    matched = len(records) - len(mismatches)
    return {
        "passed": len(mismatches) == 0,
        "model_sha256": actual_sha,
        "arithmetic": program.arithmetic,
        "recorded_device": header["device"],
        "recorded_mode": header["mode"],
        "replay_device": program._execution.device,
        "replay_mode": program._execution.mode,
        "ticks": len(records),
        "matched_ticks": matched,
        "mismatches": mismatches,
        "median_replay_ms": float(np.median(latencies_ms)) if latencies_ms else 0.0,
        "max_replay_ms": float(max(latencies_ms)) if latencies_ms else 0.0,
    }


def _time_program(program, sample_inputs, warmup: int, samples: int) -> dict:
    for _ in range(warmup):
        program(*sample_inputs)
    times = []
    for _ in range(samples):
        t0 = perf_counter_ns()
        program(*sample_inputs)
        times.append((perf_counter_ns() - t0) / 1e6)
    p50, p95, p99 = np.percentile(times, (50, 95, 99))
    return {
        "median_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "hz": round(1000.0 / float(p50), 2) if p50 > 0 else 0.0,
    }


def audit(
    program_path: str | Path,
    *,
    inputs_path: str | Path | None = None,
    device: str | None = None,
    threads: int | None = None,
    samples: int = 10,
    warmup: int = 2,
    max_drift: float | None = None,
) -> dict:
    """Verify exact/fast numerical drift, zero-NaN health, cross-device exactness, and latency."""
    if samples < 1 or warmup < 0:
        raise ValueError("samples must be positive and warmup nonnegative")
    if max_drift is not None and (
        isinstance(max_drift, bool) or not isfinite(max_drift) or max_drift < 0.0
    ):
        raise ValueError("max_drift must be finite and non-negative")
    path = Path(program_path)
    target_device = "cpu" if device is None else device
    has_native = _native.available()
    if not has_native and target_device in ("cuda", "metal"):
        raise RuntimeError(f"{target_device.upper()} audit requires the native runtime")
    exact_backend = "native" if has_native else "numpy"
    exact_prog = load_file(
        path,
        backend=exact_backend,
        mode="exact",
        device=target_device,
        threads=threads if target_device == "cpu" else None,
    )
    model_sha = _model_sha256(exact_prog)

    if inputs_path is not None:
        raw = _npz.arrays(inputs_path, len(exact_prog._inputs))
        sample_list = [_normalize_inputs(exact_prog, raw)]
    else:
        sample_list = [_synthetic_inputs(exact_prog, seed=0)]

    exact_outs = [_as_tuple(exact_prog(*xs)) for xs in sample_list]
    non_finite = 0
    exact_digests = []
    for outs in exact_outs:
        exact_digests.append(
            [sha256(np.ascontiguousarray(y).tobytes()).hexdigest() for y in outs]
        )
        for y in outs:
            if np.issubdtype(y.dtype, np.floating):
                non_finite += int(np.size(y) - np.count_nonzero(np.isfinite(y)))

    # Cross-device bit-exactness check when auditing CUDA or Metal on BF16 models.
    cpu_exact_match: bool | None = None
    if has_native and target_device != "cpu" and exact_prog.arithmetic != "float32":
        cpu_exact = load_file(
            path, backend="native", mode="exact", device="cpu", threads=threads
        )
        cpu_exact_match = True
        for xs, target_digests in zip(sample_list, exact_digests):
            cpu_outs = _as_tuple(cpu_exact(*xs))
            cpu_digests = [
                sha256(np.ascontiguousarray(y).tobytes()).hexdigest() for y in cpu_outs
            ]
            if cpu_digests != target_digests:
                cpu_exact_match = False
                break

    exact_timing = _time_program(exact_prog, sample_list[0], warmup, samples)

    fast_timing = None
    max_abs_drift = None
    max_rms_drift = None
    fast_non_finite = 0
    fast_digests = None
    fast_outs = None
    if has_native:
        try:
            fast_prog = load_file(
                path,
                backend="native",
                mode="fast",
                device=target_device,
                threads=threads if target_device == "cpu" else None,
            )
            fast_outs = [_as_tuple(fast_prog(*xs)) for xs in sample_list]
        except (RuntimeError, ValueError):
            if max_drift is None:
                raise
    if fast_outs is not None:
        max_abs_drift = 0.0
        max_rms_drift = 0.0
        fast_digests = []
        for ex_group, fa_group in zip(exact_outs, fast_outs):
            fast_digests.append(
                [
                    sha256(np.ascontiguousarray(y).tobytes()).hexdigest()
                    for y in fa_group
                ]
            )
            for ex, fa in zip(ex_group, fa_group):
                if np.issubdtype(fa.dtype, np.floating):
                    fast_non_finite += int(
                        np.size(fa) - np.count_nonzero(np.isfinite(fa))
                    )
                    diff = np.abs(ex.astype(np.float64) - fa.astype(np.float64))
                    if diff.size:
                        max_abs_drift = max(max_abs_drift, float(np.max(diff)))
                        max_rms_drift = max(
                            max_rms_drift, float(np.sqrt(np.mean(diff * diff)))
                        )
        fast_timing = _time_program(fast_prog, sample_list[0], warmup, samples)

    reasons = []
    if non_finite > 0:
        reasons.append(f"exact mode produced {non_finite} non-finite values")
    if fast_non_finite > 0:
        reasons.append(f"fast mode produced {fast_non_finite} non-finite values")
    if cpu_exact_match is False:
        reasons.append(f"{target_device} exact outputs diverged from CPU exact")
    if max_drift is not None:
        if max_abs_drift is None:
            reasons.append("fast mode unavailable; cannot verify max_drift")
        elif not (max_abs_drift <= max_drift):
            reasons.append(
                f"fast vs exact max_abs_drift {max_abs_drift:.6g} exceeds --max-drift {max_drift:.6g}"
            )

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
        "file": str(path),
        "model_sha256": model_sha,
        "arithmetic": exact_prog.arithmetic,
        "device": target_device,
        "executed_backend": exact_prog.backend,
        "executed_device": exact_prog.device,
        "parameter_bytes": exact_prog.parameter_bytes,
        "arena_bytes": exact_prog.arena_bytes,
        "num_steps": exact_prog.num_steps,
        "exact_non_finite": non_finite,
        "fast_non_finite": fast_non_finite,
        "cpu_exact_bit_match": cpu_exact_match,
        "fast_vs_exact_max_abs_drift": max_abs_drift,
        "fast_vs_exact_rms_drift": max_rms_drift,
        "exact_timing": exact_timing,
        "fast_timing": fast_timing,
        "exact_output_sha256": exact_digests[0],
        "fast_output_sha256": fast_digests[0] if fast_digests else None,
    }
