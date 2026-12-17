"""Frozen programs, execution and loading from bytes or a mapped file."""

import json
import mmap
import os
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Generic, TypeVar

import numpy as np

from . import _bf16, _cpu, _execution, _files, _format
from ._execution import Backend, Device, Execution, Mode
from ._ir import Arithmetic, Input, Step

_T = TypeVar("_T")
_Read = Callable[[_T], np.ndarray]


_UNSET = object()


@dataclass(frozen=True, eq=False, kw_only=True)
class _Annotations:
    input_names: tuple[str | None, ...] | None = None
    output_names: tuple[str | None, ...] | None = None
    _metadata_json: str | None = field(default=None, repr=False)


@dataclass(frozen=True, eq=False)
class Program(_Annotations, Generic[_T]):
    """Batch-one inference with static compute, storage and traffic counts."""

    _inputs: tuple[Input, ...] = field(repr=False)
    _output: int | tuple[int, ...] = field(repr=False)
    _specs: tuple[Input, ...] = field(repr=False)  # inputs, then each step
    _aliases: tuple[tuple[int, int], ...] = field(repr=False)
    _plan: tuple[Step, ...] = field(repr=False)
    _last_use: tuple[int, ...] = field(repr=False)
    _offsets: tuple[int, ...] = field(repr=False)
    _read: _Read[_T] = field(repr=False)
    _write: Callable[[np.ndarray], _T] = field(repr=False)
    arithmetic: Arithmetic
    macs: int
    parameter_bytes: int
    peak_activation_bytes: int
    bytes_moved: int
    arena_bytes: int
    # A loaded program keeps its saved buffer and resolved execution options.
    _backing: object = field(default=None, repr=False)
    _execution: Execution = field(default=_execution.NUMPY, repr=False)

    def __post_init__(self):
        for attr, names, specs in (
            ("input_names", self.input_names, self._inputs),
            ("output_names", self.output_names, self._outputs),
        ):
            if names is not None:
                if type(names) is not tuple or len(names) != len(specs):
                    raise ValueError("Expected one name per input or output")
                for name in names:
                    if name is not None:
                        if type(name) is not str or not name or "\x00" in name:
                            raise ValueError("Expected nonempty UTF-8 names")
                        name.encode()
                if all(name is None for name in names):
                    object.__setattr__(self, attr, None)

    @property
    def metadata(self) -> dict | None:
        """An independent copy of the JSON metadata, if present."""
        return None if self._metadata_json is None else json.loads(self._metadata_json)

    def with_metadata(
        self,
        metadata: object = _UNSET,
        *,
        input_names: object = _UNSET,
        output_names: object = _UNSET,
    ) -> "Program[_T]":
        """Return a program with updated annotations. Pass None to clear a field."""
        if metadata is _UNSET:
            meta_json = self._metadata_json
        elif metadata is None:
            meta_json = None
        else:
            meta_json = _format.metadata_json(metadata)
        return replace(
            self,
            input_names=self.input_names if input_names is _UNSET else input_names,
            output_names=self.output_names if output_names is _UNSET else output_names,
            _metadata_json=meta_json,
            _backing=None,
        )

    def __repr__(self) -> str:
        return (
            f"Program({self.arithmetic}, inputs={list(self.input_shapes)}, "
            f"outputs={list(self.output_shapes)}, "
            f"{self.parameter_bytes / 2**20:.1f} MiB params, "
            f"{self.arena_bytes / 2**20:.1f} MiB arena)"
        )

    @property
    def input_shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(x.shape for x in self._inputs)

    @property
    def input_dtypes(self) -> tuple[str, ...]:
        return tuple(x.dtype for x in self._inputs)

    @property
    def input_shape(self) -> tuple[int, ...]:
        if len(self._inputs) != 1:
            raise ValueError("Multiple inputs. Use input_shapes")
        return self._inputs[0].shape

    @property
    def output_shape(self) -> tuple[int, ...]:
        if len(self._outputs) != 1:
            raise ValueError("Multiple outputs. Use output_shapes")
        return self._specs[self._outputs[0]].shape

    @property
    def output_shapes(self) -> tuple[tuple[int, ...], ...]:
        return tuple(self._specs[i].shape for i in self._outputs)

    @property
    def output_dtypes(self) -> tuple[str, ...]:
        return tuple(self._specs[i].dtype for i in self._outputs)

    @property
    def num_steps(self) -> int:
        """Number of steps in the static plan."""
        return len(self._plan)

    @property
    def backend(self) -> Backend:
        """Where calls run: "native" (libvelta) or "numpy" (the reference)."""
        return self._execution.backend

    @property
    def device(self) -> Device:
        """ "cpu", "cuda" or "metal". NumPy always runs on the CPU."""
        return self._execution.device

    @property
    def mode(self) -> Mode:
        """ "exact" or "fast". NumPy is always exact."""
        return self._execution.mode

    @property
    def threads(self) -> int | None:
        """Effective libvelta CPU threads, or None for NumPy and GPU devices."""
        return self._execution.effective_threads()

    @property
    def aliases(self) -> dict[int, int]:
        """Cache output index to resident input index, independent of arena offsets."""
        return dict(self._aliases)

    @property
    def _outputs(self) -> tuple[int, ...]:
        return (self._output,) if isinstance(self._output, int) else self._output

    def _check_count(self, xs):
        if len(xs) != len(self._inputs):
            raise ValueError(f"Expected {len(self._inputs)} inputs, got {len(xs)}")

    def _input_label(self, i: int) -> str:
        name = self.input_names[i] if self.input_names else None
        return f"input {i}" if name is None else f"input {i} ({name!r})"

    def _check_input(self, i: int, a: np.ndarray) -> None:
        """Check one NumPy input against its compiled dtype and shape."""
        dtype, shape = self._inputs[i]
        if a.dtype != dtype:
            raise ValueError(
                f"Expected {dtype} dtype for {self._input_label(i)}, got {a.dtype}"
            )
        if a.shape != shape:
            raise ValueError(
                f"Expected input shape {shape} for {self._input_label(i)}, "
                f"got {a.shape}"
            )

    def _values(self, xs, read):
        self._check_count(xs)
        if self.arithmetic != "float32" and np.float32(2**-149) * np.float32(2) == 0:
            raise RuntimeError(
                f"{self.arithmetic} requires gradual underflow (disable FTZ/DAZ)"
            )
        values = []
        for i, (x, (dtype, _)) in enumerate(zip(xs, self._inputs)):
            a = read(x)
            self._check_input(i, a)
            if self.arithmetic != "float32" and dtype == "float32":
                a = _bf16.encode(a)
            values.append(a)
        return values

    def _run(self, xs, read, write, *, simulate=False):
        inputs = self._values(xs, read)
        if simulate:
            values = _cpu.run_arena(self._plan, self._offsets, self.arena_bytes, inputs)
        else:
            values = _cpu.run(self._plan, self._last_use, inputs)

        def result(x):
            # Outputs may be views of inputs, frozen parameters or the arena.
            x = _bf16.decode(x) if x.dtype == np.uint16 else x.copy()
            if self.arithmetic != "float32" and x.dtype == np.float32:
                x.view(np.uint32)[np.isnan(x)] = 0x7FC00000
            return write(x)

        if isinstance(self._output, int):
            return result(values[self._output])
        return tuple(result(values[i]) for i in self._output)

    def __call__(self, x: _T, *xs: _T) -> _T | tuple[_T, ...]:
        """Run with this program's backend, device, mode and threads."""
        execution = self._execution
        if execution.native:
            return self.run_native(
                x,
                *xs,
                mode=execution.mode,
                threads=execution.threads,
                device=execution.device,
            )
        return self._run((x, *xs), self._read, self._write)

    def with_shape(
        self, shape: tuple[int, ...], *shapes: tuple[int, ...]
    ) -> "Program[_T]":
        """Plan for new static input shapes using the same frozen parameters.

        Calls run in NumPy. run_native() would save a second parameter copy.
        """
        from ._core import build

        dims = (shape, *shapes)
        self._check_count(dims)
        if any(
            not isinstance(s, tuple) or any(type(d) is not int for d in s) for s in dims
        ):
            raise TypeError("Expected an input shape tuple of Python ints")
        specs = tuple(Input(t, tuple(s)) for t, s in zip(self.input_dtypes, dims))
        layers = ((step.path, step.op, step.inputs) for step in self._plan)
        program = build(
            layers,
            specs,
            self.arithmetic,
            self._read,
            self._write,
            output=self._output,
            frozen=True,
        )
        return replace(
            program,
            input_names=self.input_names,
            output_names=self.output_names,
            _metadata_json=self._metadata_json,
        )

    def run_numpy(
        self, x: np.ndarray, *xs: np.ndarray
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Run on NumPy inputs of the compiled shapes and dtypes."""
        return self._run((x, *xs), _read_numpy, np.asarray)

    def simulate(
        self, x: np.ndarray, *xs: np.ndarray
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Run the CPU kernels with activations in one statically allocated arena.

        Raises ValueError for a program loaded for a GPU device or fast mode.
        """
        _execution.check_simulate(self._execution)
        return self._run((x, *xs), _read_numpy, np.asarray, simulate=True)

    def run_native(
        self,
        x: np.ndarray,
        *xs: np.ndarray,
        mode: Mode = "exact",
        threads: int | None = None,
        device: Device = "cpu",
    ) -> np.ndarray | tuple[np.ndarray, ...]:
        """Run NumPy inputs in libvelta. Exact BF16 matches run_numpy bit for bit.

        Fast mode may differ within tolerance. CUDA uses a separate device
        copy of the parameters per mode and ignores the CPU thread count.
        """
        from . import _native

        _execution.check_mode(mode)
        _execution.check_device(device)
        _execution.check_threads(threads)
        return _native.run(self, (x, *xs), mode, threads, device)

    def save(self, path: str | os.PathLike, *, overwrite: bool = False) -> Path:
        """Write a new .velta file. Pass overwrite=True to replace an existing file.

        The bytes go to a temporary file in the same directory first, then
        move into place, so a program mapping the old file is never truncated.
        """
        return _files.publish(path, self.to_bytes(), overwrite=overwrite)

    def to_bytes(self) -> bytes:
        """Save this frozen program for NumPy inference with this Velta version."""
        return _format.pack(
            self.arithmetic,
            self._inputs,
            self._output,
            self._plan,
            self.input_names,
            self.output_names,
            self._metadata_json,
        )


def _read_numpy(x: np.ndarray) -> np.ndarray:
    if type(x) is not np.ndarray:
        raise TypeError("Expected a plain NumPy array")
    return x


def load(
    source: str | os.PathLike | bytes | bytearray | memoryview | None = None,
    *,
    backend: Backend | None = None,
    mode: Mode | None = None,
    threads: int | None = None,
    device: Device | None = None,
    data: bytes | None = None,
) -> Program[np.ndarray]:
    """Load a trusted file path or serialized program for NumPy inputs.

    Paths use load_file(). Bytes are shared, while bytearrays and memoryviews
    are copied to keep parameters immutable.

    Omitted options pick defaults: a BF16 program runs in libvelta (CPU, exact)
    when it is available, matching NumPy bit for bit, else in NumPy. A float32
    program runs in NumPy because libvelta sums in another order. Pass
    backend="native" (or set VELTA_BACKEND) to require libvelta, or "numpy" for
    the NumPy reference. mode="fast", device="cuda" and device="metal" always
    require libvelta (and a device plugin) and never fall back to NumPy.
    backend="numpy" rejects mode="fast", GPU devices and threads. The resolved
    choice is available as Program.backend, device, mode and threads.
    run_numpy() and simulate() always use NumPy.
    """
    if data is not None:  # Original load(data=...) keyword.
        if source is not None:
            raise TypeError("Pass only one of source or data")
        source = data
    if isinstance(source, (str, os.PathLike)):
        return load_file(
            source, backend=backend, mode=mode, threads=threads, device=device
        )
    if not isinstance(source, (bytes, bytearray, memoryview)):
        raise TypeError("Expected a Velta program as bytes or a file path")
    return _load(bytes(source), backend, mode, threads, device)


def load_file(
    path: str | os.PathLike,
    *,
    backend: Backend | None = None,
    mode: Mode | None = None,
    threads: int | None = None,
    device: Device | None = None,
) -> Program[np.ndarray]:
    """Like load(), mapping the file read-only so the program holds no copy.

    Do not modify or truncate the file while the program is alive.
    Program.save() replaces files atomically, so it is safe to use.
    """
    # Reject bad options before touching the file.
    _execution.resolve(
        "float32", backend=backend, mode=mode, threads=threads, device=device
    )
    with open(path, "rb") as file:
        try:
            data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError):  # Empty files and streams.
            data = file.read()
    return _load(data, backend, mode, threads, device)


def _load(data, backend, mode, threads, device):
    from . import _native
    from ._core import build

    # Validate every option first. Float32 never probes for libvelta.
    _execution.resolve(
        "float32", backend=backend, mode=mode, threads=threads, device=device
    )
    verified = False
    try:
        header = _format.read_header(data)
        execution = _execution.resolve(
            header.arithmetic,
            backend=backend,
            mode=mode,
            threads=threads,
            device=device,
        )
        verified = not execution.native
        arithmetic, specs, output, layers, inputs, outputs, meta = _format.unpack(
            header, verify_checksum=verified
        )
        program = build(
            layers,
            specs,
            arithmetic,
            _read_numpy,
            np.asarray,
            output=output,
            frozen=True,
        )
    except (
        TypeError,
        ValueError,
        OverflowError,
        RecursionError,
        NotImplementedError,
    ) as exc:
        if not verified:
            try:
                _format.check_checksum(data)
            except ValueError as check_exc:
                raise ValueError(f"Invalid Velta program: {check_exc}") from check_exc
        raise ValueError(f"Invalid Velta program: {exc}") from exc
    program = replace(
        program,
        input_names=inputs,
        output_names=outputs,
        _metadata_json=meta,
        _backing=data,
        _execution=execution,
    )
    if execution.native:
        try:
            _native.attach(program)  # Check the file in C now, not on the first call.
        except ValueError as exc:
            raise ValueError(f"Invalid Velta program: {exc}") from exc
    return program
