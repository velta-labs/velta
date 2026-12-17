"""Native runtime bridge. Each Python program shares one C program over one buffer."""

import ctypes as ct
import os
import subprocess
import sys
from functools import cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from weakref import WeakKeyDictionary, finalize

import numpy as np

from . import _bf16

_PACKAGE = Path(__file__).resolve().parent
_RUNTIME = _PACKAGE.parent / "runtime"
_owners = WeakKeyDictionary()
_lock = Lock()
_LIBRARY = "libvelta.1.dylib" if sys.platform == "darwin" else "libvelta.so.1"
DEVICES = {"cpu": 0, "cuda": 1, "metal": 2}
MODES = {"exact": 0, "fast": 1}


def _reset_after_fork():
    # A vanished thread may own the cache lock or any cached context's lock.
    global _lock
    _lock = Lock()
    _owners.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_after_fork)


class _Info(ct.Structure):
    _fields_ = [
        ("dtype", ct.c_int32),
        ("ndim", ct.c_size_t),
        ("shape", ct.c_size_t * 8),
        ("nbytes", ct.c_size_t),
    ]


class _Options(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_size_t),
        ("threads", ct.c_int),
        ("mode", ct.c_int32),
        ("device", ct.c_int32),
    ]


def _build(target=_LIBRARY):
    """Rebuild a target of a source checkout when any source is newer."""
    path = _RUNTIME / target
    sources = [
        *_RUNTIME.glob("*.[ch]"),
        *_RUNTIME.parent.glob("kernels/*/*.[ch]"),
        _RUNTIME / "Makefile",
        _RUNTIME / "ops.def",
        _RUNTIME / "abi.mk",
    ]
    if path.exists() and all(
        src.stat().st_mtime_ns <= path.stat().st_mtime_ns for src in sources
    ):
        return path
    for flags in ([], ["OPENMP="]):
        try:
            result = subprocess.run(
                ["make", "-C", _RUNTIME, *flags, target],
                capture_output=True,
                text=True,
            )
        except OSError as exc:
            raise RuntimeError(f"Cannot build native runtime: {exc}") from exc
        if result.returncode == 0:
            return path
    raise RuntimeError(f"Cannot build native runtime: {result.stderr}")


@cache
def _lib():
    """Load VELTA_LIB, else the library bundled in a wheel, else a prebuilt checkout."""
    if os.getenv("VELTA_LIB"):
        path = Path(os.environ["VELTA_LIB"])
    elif (_PACKAGE / "_lib" / _LIBRARY).exists():
        path = _PACKAGE / "_lib" / _LIBRARY
    elif (_RUNTIME / "Makefile").exists():
        path = _RUNTIME / _LIBRARY
        if not path.is_file():
            raise RuntimeError("Native runtime unavailable. Run make -C runtime")
    else:
        raise RuntimeError(f"Native runtime unavailable: no bundled {_LIBRARY}")
    try:
        lib = ct.CDLL(str(path))
    except OSError as exc:
        raise RuntimeError(f"Native runtime unavailable at {path}: {exc}") from exc
    ptr, size, integer = ct.c_void_p, ct.c_size_t, ct.c_int
    buffers = ct.POINTER(ptr)

    def bind(name, result, *args):
        try:
            fn = getattr(lib, "velta_" + name)
        except AttributeError as exc:
            raise RuntimeError(
                f"Incompatible native runtime at {path}: missing velta_{name}"
            ) from exc
        fn.restype, fn.argtypes = result, args

    bind("version", ct.c_char_p)
    bind("format_version", ct.c_uint32)
    bind("load_view", ptr, ptr, size, ptr, size)
    bind("free", None, ptr)
    bind("program_arithmetic", integer, ptr)
    bind("program_input_name", ct.c_char_p, ptr, size)
    bind("program_output_name", ct.c_char_p, ptr, size)
    bind("program_metadata_json", ct.c_char_p, ptr)
    bind("ctx_create", ptr, ptr, ct.POINTER(_Options), ptr, size)
    bind("ctx_free", None, ptr)
    bind("run", integer, ptr, buffers, buffers, ptr, size)
    bind("bf16_lut_by_name", ct.POINTER(ct.c_uint16), ct.c_char_p)
    for name in (
        "arena_bytes",
        "parameter_bytes",
        "num_steps",
        "num_inputs",
        "num_outputs",
    ):
        bind("program_" + name, size, ptr)
    for name in ("input_info", "output_info"):
        bind("program_" + name, _Info, ptr, size)
    return lib


def _cuda_wheel():
    """Find a bundled plugin without importing the optional Python package."""
    try:
        spec = find_spec("velta_cuda")
    except (ImportError, ValueError):
        return None
    if spec is None:
        return None
    for directory in spec.submodule_search_locations or ():
        for folder in (Path(directory), Path(directory) / "_lib"):
            path = folder / "libvelta_cuda.so"
            if path.is_file():
                return path.resolve()
    return None


def _configure_cuda():
    if not os.getenv("VELTA_CUDA_LIB"):
        path = _cuda_wheel()
        if path:
            os.environ["VELTA_CUDA_LIB"] = str(path)


def plugin_path(device, runtime):
    """Mirror the native loader's search relative to libvelta."""
    override = os.getenv(f"VELTA_{device.upper()}_LIB")
    if override:
        return Path(override)
    if device == "cuda" and (wheel := _cuda_wheel()):
        return wheel
    name = "libvelta_cuda.so" if device == "cuda" else "libvelta_metal.dylib"
    folder = runtime.resolve().parent if runtime else _RUNTIME
    path = folder / name
    return path if path.exists() else folder.parent / "kernels" / device / name


def cli_path():
    bundled = _PACKAGE / "_lib" / "velta-run"
    return bundled if bundled.exists() else _RUNTIME / "velta-run"


def exec_cli():
    """The `velta-run` command: replace Python with the bundled C runtime."""
    path = cli_path()
    if path.parent == _RUNTIME:
        if not (_RUNTIME / "Makefile").exists():
            sys.exit("velta-run: this install has no native runtime")
        if not path.is_file():
            sys.exit("velta-run: run make -C runtime first")
    if "cuda" in sys.argv:
        _configure_cuda()
    os.execv(path, ["velta-run", *sys.argv[1:]])


@cache
def available():
    """Whether libvelta loads. Cache the result for this process."""
    try:
        _lib()
    except RuntimeError:
        return False
    return True


def _free(fn, handle, *keep):
    # Arguments after the handle stay alive until the handle is freed.
    fn(handle)


class _Program:
    """A C program reading parameters in place from an immutable buffer."""

    def __init__(self, data):
        self.lib = lib = _lib()
        # A read-only view of bytes or mmap. The C program points into it.
        view = np.frombuffer(data, np.uint8)
        err = ct.create_string_buffer(256)
        self.prog = lib.velta_load_view(view.ctypes.data, view.size, err, len(err))
        if not self.prog:
            raise ValueError(err.value.decode())
        finalize(self, _free, lib.velta_free, self.prog, view)


class _Context:
    """Scratch and arena for one thread count and mode. Calls are serialized."""

    def __init__(self, program, threads, mode, device=0):
        self.program, self.prog = program, program.prog
        self.lib = lib = program.lib
        self.lock = Lock()
        err = self.err = ct.create_string_buffer(256)
        opts = _Options(ct.sizeof(_Options), threads, mode, device)
        self.ctx = lib.velta_ctx_create(self.prog, ct.byref(opts), err, len(err))
        if not self.ctx:
            raise RuntimeError(err.value.decode())
        finalize(self, _free, lib.velta_ctx_free, self.ctx)

    def run(self, xs, ys):
        def pointers(arrays):
            return (ct.c_void_p * len(arrays))(*(a.ctypes.data for a in arrays))

        with self.lock:
            if self.lib.velta_run(
                self.ctx, pointers(xs), pointers(ys), self.err, len(self.err)
            ):
                raise ValueError(self.err.value.decode())


def _check(native, program):
    """Validate buffer sizes across the ABI once, before passing raw pointers."""
    lib = native.lib
    modes = ("float32", "bf16-int8", "bf16-int4")
    if lib.velta_program_arithmetic(native.prog) != modes.index(program.arithmetic):
        raise RuntimeError("Native arithmetic differs from Python")
    for field in ("arena_bytes", "parameter_bytes"):
        if getattr(lib, "velta_program_" + field)(native.prog) != getattr(
            program, field
        ):
            raise RuntimeError(f"Native {field} differs from Python")
    for kind, specs in (
        ("input", program._inputs),
        ("output", [program._specs[i] for i in program._outputs]),
    ):
        count = getattr(lib, f"velta_program_num_{kind}s")
        info = getattr(lib, f"velta_program_{kind}_info")
        if count(native.prog) != len(specs):
            raise RuntimeError(f"Native {kind} count differs from Python")
        for i, (dtype, shape) in enumerate(specs):
            t = info(native.prog, i)
            if (
                t.dtype != ("float32", "int32", "bool").index(dtype)
                or tuple(t.shape[: t.ndim]) != shape
            ):
                raise RuntimeError(f"Native {kind} {i} differs from Python")


def attach(program):
    """Load the program's single C copy, reading its saved buffer if it has one."""
    with _lock:
        if program not in _owners:
            data = program._backing
            native = _Program(program.to_bytes() if data is None else data)
            _check(native, program)
            _owners[program] = native, {}
        return _owners[program]


def check_device(device):
    if not isinstance(device, str) or device not in DEVICES:
        raise ValueError("Expected device 'cpu', 'cuda' or 'metal'")


def _context(program, mode, threads=None, device="cpu"):
    check_device(device)
    count = (threads or _bf16._threads()) if device == "cpu" else 1
    key = count, mode, DEVICES[device]
    native, contexts = attach(program)
    with _lock:
        if key not in contexts:
            if device == "cuda":
                _configure_cuda()
            contexts[key] = _Context(native, *key)
        return contexts[key]


def run(program, inputs, mode="exact", threads=None, device="cpu"):
    """Run NumPy inputs through libvelta with the given mode and thread count."""
    if mode not in MODES:
        raise ValueError("Expected mode 'exact' or 'fast'")
    program._check_count(inputs)
    xs = []
    for i, x in enumerate(inputs):
        if type(x) is not np.ndarray:
            raise TypeError(
                f"Expected a plain NumPy array for {program._input_label(i)}"
            )
        program._check_input(i, x)
        xs.append(np.ascontiguousarray(x))
    ys = [
        np.empty(program._specs[i].shape, program._specs[i].dtype)
        for i in program._outputs
    ]
    _context(program, MODES[mode], threads, device).run(xs, ys)
    return ys[0] if isinstance(program._output, int) else tuple(ys)


def run_exact(program, *inputs):
    return run(program, inputs, "exact")


def run_fast(program, *inputs):
    return run(program, inputs, "fast")


def run_cuda_exact(program, *inputs):
    return run(program, inputs, "exact", device="cuda")


def run_cuda_fast(program, *inputs):
    return run(program, inputs, "fast", device="cuda")


def run_metal_exact(program, *inputs):
    return run(program, inputs, "exact", device="metal")


def run_metal_fast(program, *inputs):
    return run(program, inputs, "fast", device="metal")
