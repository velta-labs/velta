"""One execution-options contract for load(), Program, the CLI, export and VeltaPolicy.

Omitted options pick automatic defaults. Options a caller states explicitly are
honored or rejected, never silently dropped:

* BF16 programs run in libvelta (CPU, exact) when it is available, else NumPy.
* Float32 programs run in NumPy, because libvelta sums in another order.
* mode="fast" or a GPU device requires libvelta and never falls back to NumPy.
* backend="numpy" rejects mode="fast", a non-CPU device and an explicit thread count.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, get_args

Backend = Literal["native", "numpy"]
Device = Literal["cpu", "cuda", "metal"]
Mode = Literal["exact", "fast"]

BACKENDS: tuple[str, ...] = get_args(Backend)
DEVICES: tuple[str, ...] = get_args(Device)
MODES: tuple[str, ...] = get_args(Mode)


@dataclass(frozen=True)
class Execution:
    """Resolved options. ``threads`` is the requested count (None: default)."""

    backend: Backend = "numpy"
    device: Device = "cpu"
    mode: Mode = "exact"
    threads: int | None = None

    @property
    def native(self) -> bool:
        return self.backend == "native"

    def effective_threads(self) -> int | None:
        """The CPU thread count libvelta uses, or None off the native CPU."""
        if not self.native or self.device != "cpu":
            return None
        from . import _bf16

        return self.threads or _bf16._threads()

    def describe(self) -> str:
        threads = self.effective_threads()
        return (
            f"backend: {self.backend} | device: {self.device} | "
            f"mode: {self.mode} | threads: {'n/a' if threads is None else threads}"
        )


NUMPY = Execution()


def check_backend(backend: object) -> None:
    if backend is not None and backend not in BACKENDS:
        raise ValueError("Expected backend 'native', 'numpy' or None")


def check_device(device: object) -> None:
    if device is not None and (not isinstance(device, str) or device not in DEVICES):
        raise ValueError("Expected device 'cpu', 'cuda' or 'metal'")


def check_mode(mode: object) -> None:
    if mode is not None and (not isinstance(mode, str) or mode not in MODES):
        raise ValueError("Expected mode 'exact' or 'fast'")


def check_threads(threads: object) -> None:
    if threads is not None and (type(threads) is not int or not 1 <= threads < 2**31):
        raise ValueError("Expected threads to be a positive 32-bit int or None")


def _native_available() -> bool:
    from . import _native

    return _native.available()


def resolve(
    arithmetic: str,
    *,
    backend: str | None = None,
    device: str | None = None,
    mode: str | None = None,
    threads: int | None = None,
    prefer_native: bool = False,
    available: Callable[[], bool] = _native_available,
) -> Execution:
    """Resolve caller options for a program of the given arithmetic.

    ``backend=None`` reads VELTA_BACKEND. ``prefer_native`` makes float32 also
    default to libvelta when it is available (export verifies the deployed
    runtime). ``available`` reports whether libvelta loads.
    """
    check_backend(backend)
    check_device(device)
    check_mode(mode)
    check_threads(threads)
    if backend is None:
        backend = os.getenv("VELTA_BACKEND") or None
        if backend not in (None, *BACKENDS):
            raise ValueError("Expected VELTA_BACKEND to be 'native' or 'numpy'")
    gpu = device not in (None, "cpu")
    if backend == "numpy":
        if mode == "fast":
            raise ValueError("mode='fast' requires the native backend, not numpy")
        if gpu:
            raise ValueError(f"{device.upper()} requires the native backend, not numpy")
        if threads is not None:
            raise ValueError("threads apply to the native backend, not numpy")
        return NUMPY
    if backend is None:
        if mode == "fast" or gpu or threads is not None:
            backend = "native"  # Explicit native-only requests never fall back.
        elif arithmetic != "float32" or prefer_native:
            backend = "native" if available() else "numpy"
        else:
            backend = "numpy"
    if backend == "numpy":
        return NUMPY
    return Execution("native", device or "cpu", mode or "exact", threads)


def check_simulate(execution: Execution) -> None:
    """simulate() runs the NumPy arena kernels, so it cannot honor GPU, fast or threads."""
    if execution.device != "cpu":
        raise ValueError(
            f"simulate() runs on the CPU in NumPy; it cannot use device "
            f"{execution.device!r}"
        )
    if execution.mode == "fast":
        raise ValueError("simulate() is exact; it cannot use mode='fast'")
    if execution.threads is not None:
        raise ValueError("simulate() runs in NumPy; it cannot use explicit threads")
