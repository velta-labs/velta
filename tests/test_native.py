"""Conformance of the standalone C executor, including NumPy-only installs."""

import ctypes as ct
import mmap
import os
import shutil
import signal
import stat
import subprocess
import sys
import unittest
import warnings
import weakref
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from time import monotonic, sleep
from unittest.mock import patch

import numpy as np

import velta
from bench._gate import build, check, check_outputs, check_vnni, vnni_outputs
from bench.fuzz import cases
from tests.test_program import HEADER, PARAMS, checked
from velta import _bf16, _format, _native
from velta import _layers as ops


def standalone(program, *inputs, mode="exact", threads=2):
    """Run `velta-run run` on raw tensor files and return the output arrays."""
    root = _native._RUNTIME
    subprocess.run(["make", "-C", root, "velta-run"], check=True, capture_output=True)
    specs = [program._specs[i] for i in program._outputs]
    with TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        model = tmp / "model.velta"
        model.write_bytes(program.to_bytes())
        args = [root / "velta-run", "run", model, "--mode", mode]
        for i, x in enumerate(inputs):
            np.ascontiguousarray(x).tofile(tmp / f"in{i}")
            args.append(tmp / f"in{i}")
        for i in range(len(specs)):
            args += ["-o", tmp / f"out{i}"]
        log = subprocess.run(
            [*args, "--threads", str(threads)],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        ys = [
            np.fromfile(tmp / f"out{i}", dtype).reshape(shape)
            for i, (dtype, shape) in enumerate(specs)
        ]
    for i, y in enumerate(ys):
        assert f"output {i} SHA-256 {sha256(y.tobytes()).hexdigest()}" in log, log
    assert "run ms" in log and "load ms" in log, log
    return ys[0] if isinstance(program._output, int) else tuple(ys)


@unittest.skipUnless(shutil.which("make") and shutil.which("cc"), "needs make and cc")
class TestNative(unittest.TestCase):
    @unittest.skipUnless(hasattr(os, "fork"), "needs os.fork")
    def test_fork_with_locked_context(self):
        # Warm the worker pool, then fork with both Python locks held but no
        # in-flight native call. The child must create a new context and pool.
        x = np.ones((1, 65536), dtype="f4")
        p = build("bf16-int8", (x,), [("neg", (0,))])
        expected = p.run_native(x, threads=2)
        context = _native._context(p, 0, threads=2)
        locked, release = Event(), Event()

        def hold_locks():
            with context.lock, _native._lock:
                locked.set()
                release.wait()

        worker = Thread(target=hold_locks)
        worker.start()
        try:
            self.assertTrue(locked.wait(timeout=5))
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore", category=DeprecationWarning, message=".*fork.*"
                )
                pid = os.fork()
            if pid == 0:
                try:
                    actual = p.run_native(x, threads=2)
                    ok = np.array_equal(actual, expected)
                except BaseException:
                    os._exit(1)
                os._exit(0 if ok else 2)
        finally:
            release.set()
            worker.join()

        deadline = monotonic() + 10
        while True:
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                self.assertEqual(os.waitstatus_to_exitcode(status), 0)
                break
            if monotonic() >= deadline:
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
                self.fail("Child inference deadlocked after fork")
            sleep(0.01)
        self.assertIs(_native._context(p, 0, threads=2), context)
        np.testing.assert_array_equal(p.run_native(x, threads=2), expected)

    @unittest.skipUnless(shutil.which("nm"), "needs nm")
    def test_public_symbols(self):
        path = _native._build()
        darwin = sys.platform == "darwin"
        self.assertEqual(path.name, "libvelta.1.dylib" if darwin else "libvelta.so.1")
        flags = ["-gU"] if darwin else ["-D", "--defined-only"]
        output = subprocess.check_output(["nm", *flags, path], text=True)
        symbols = {
            line.split()[-1].removeprefix("_")
            for line in output.splitlines()
            if line.strip()
        }
        self.assertEqual(
            {name for name in symbols if name.startswith("velta_")},
            {
                "velta_bf16_lut_by_name",
                "velta_cpu_features",
                "velta_ctx_create",
                "velta_ctx_free",
                "velta_format_version",
                "velta_free",
                "velta_load",
                "velta_load_file",
                "velta_load_view",
                "velta_program_arena_bytes",
                "velta_program_arithmetic",
                "velta_program_input_info",
                "velta_program_input_name",
                "velta_program_metadata_json",
                "velta_program_num_inputs",
                "velta_program_num_outputs",
                "velta_program_num_steps",
                "velta_program_output_info",
                "velta_program_output_name",
                "velta_program_parameter_bytes",
                "velta_run",
                "velta_version",
            },
        )

    def test_tables(self):
        names = ("relu", "relu6", "silu", "mish", "tanh", "gelu", "gelu_tanh", "exp")
        for name in names:
            ptr = _native._lib().velta_bf16_lut_by_name(name.encode())
            with self.subTest(name=name):
                np.testing.assert_array_equal(
                    np.ctypeslib.as_array(ptr, (65536,)), _bf16.table(name)
                )

    def test_velta_run_command(self):
        # The installed `velta-run` script replaces Python with the C runtime.
        args = ["velta-run", "info", "model.velta"]
        with patch.object(sys, "argv", args), patch.object(os, "execv") as execv:
            _native.exec_cli()
        path, argv = execv.call_args.args
        self.assertEqual((Path(path).name, argv), ("velta-run", args))
        self.assertTrue(os.access(path, os.X_OK))

    def test_relu6_negative_zero_tail(self):
        # Exercise the unaligned input encoder, one full vector and one scalar.
        x = np.ndarray((1, 17), "f4", buffer=bytearray(1 + 17 * 4), offset=1)
        x.fill(-0.0)
        p = build("bf16-int8", (x,), [("relu6", (0,))])
        for run in (_native.run_exact, _native.run_fast):
            with self.subTest(mode=run.__name__):
                np.testing.assert_array_equal(run(p, x).view("u4"), 0x80000000)

    def test_zero_width_linear(self):
        # Seed the shared accumulator with nonzero values before the empty dot.
        xs = np.ones((1, 2, 3), "f4"), np.empty((1, 2, 0), "f4")
        first = ops.QInt8(np.ones((4, 3), "i1"), np.ones(4, "f4"))
        scales = np.array([1, -1, np.inf, np.nan], "f4")
        with np.errstate(invalid="ignore"):
            for scale in (np.ones(4, "f4"), scales):
                second = ops.QInt8(np.empty((4, 0), "i1"), scale)
                for bias in (None, np.arange(1, 5, dtype="f4")):
                    nodes = [
                        (ops.Projection(first, None), (0,)),
                        (ops.Projection(second, bias), (1,)),
                    ]
                    p = build("bf16-int8", xs, nodes, (2, 3), frozen=True)
                    expected = p.run_numpy(*xs)
                    for run in (_native.run_exact, _native.run_fast):
                        with self.subTest(mode=run.__name__, scale=scale, bias=bias):
                            check(expected, run(p, *xs), "zero-width linear")

    def test_subsafe_linear(self):
        # Cross the 256-wide block boundary with both tiny and safe accumulators.
        x = np.zeros((1, 6, 257), "f4")
        x[0, :, 0] = [0, 2**-120, 2**-90, 2**-89, 2**-88, -(2**-88)]
        x[0, :, 1] = 2**-133
        x[0, :, 255] = -(127 * 2**-133)
        x[0, :, 256] = 127 * 2**-133
        for n in (16, 64):  # Locally packed and prepacked inputs.
            codes = np.full((n, 257), -128, "i1")
            codes[:, 0] = 1
            codes[1::2, 255] = 0
            weight = ops.QInt8(codes, np.ones(n, "f4"))
            nodes = [(ops.Projection(weight, None), (0,))]
            p = build("bf16-int8", (x,), nodes, frozen=True)
            check(p.run_numpy(x), _native.run_exact(p, x), f"subsafe N={n}")

    def test_quick_fuzz(self):
        rng = np.random.default_rng(0)
        with np.errstate(all="ignore"):
            for arithmetic in ("bf16-int8", "float32"):
                for program, xs in cases(rng, arithmetic):
                    label = str((arithmetic, [s.path for s in program._plan]))
                    before = tuple(x.copy() for x in xs)
                    expected = program.run_numpy(*xs)
                    actual = _native.run_exact(program, *xs)
                    # Float32 summation order and libm vary by implementation.
                    mode = "exact" if arithmetic == "bf16-int8" else "fast"
                    check(expected, actual, label, mode)
                    check(before, xs, label)
                    c = _native._context(program, 0)
                    for field in ("arena_bytes", "parameter_bytes"):
                        get = getattr(c.lib, "velta_program_" + field)
                        self.assertEqual(get(c.prog), getattr(program, field), label)

    def test_corruption(self):
        data = checked(HEADER + PARAMS)
        mask = _format._header(
            dict(
                arithmetic="float32",
                inputs=[dict(dtype="f4", shape=[1, 1])],
                outputs=[dict(value=1)],
                tensors=[dict(dtype="b1", shape=[1], offset=0, nbytes=1)],
                steps=[{"op": "param", "in": [], "tensor": 0}],
            )
        )
        for bad in (
            data[:-1],
            b"X" + data[1:],
            data[:-1] + bytes([data[-1] ^ 1]),
            checked(HEADER + PARAMS[:-1]),
            checked(HEADER + PARAMS + bytes(4)),
            checked(HEADER + PARAMS[:3] + b"X" + PARAMS[4:]),
            checked(HEADER.replace(b'"bias":1', b'"bias":0') + PARAMS),
            checked(HEADER.replace(b"relu", b"sqrt") + PARAMS),
            checked(HEADER[:-1] + b"    \n" + PARAMS),
            checked(mask + bytes([2])),
            checked(mask + bytes([1, 1, 0, 0])),
        ):
            with self.subTest(data=bad), self.assertRaises(ValueError):
                _native._Program(bad)

    def test_rank_limit(self):
        """Python and the C loader accept rank 8 and reject rank 9 alike."""
        from tests.test_dag import saved

        eight = [1, 2, 1, 1, 1, 1, 1, 1]
        x = np.array([1, -2], np.float32).reshape(eight)
        data = saved(eight, [["relu", [0]]])
        actual = _native.run_exact(velta.load(data), x)
        np.testing.assert_array_equal(actual, np.maximum(x, 0))
        for bad in (
            saved([*eight, 1], [["relu", [0]]]),
            saved(eight, [[{"op": "reshape", "shape": [*eight, 1]}, [0]]]),
        ):
            with self.subTest(data=bad[:-32]):
                with self.assertRaisesRegex(ValueError, "8 axes"):
                    velta.load(bad)
                with self.assertRaises(ValueError):
                    _native._Program(bad)

    def test_update_alias_and_recovery(self):
        x = np.arange(12, dtype="f4").reshape(1, 3, 4)[:, :, ::-1]
        before = x.copy()
        ids = np.array([2, 0, 1], "i4")
        for arith in ("float32", "bf16-int8"):
            p = build(arith, (x, ids), [(ops.Update(1), (0, 1, 0))])
            for bad, msg in ((-1, "bounds"), (3, "bounds"), (0, "duplicate")):
                with self.assertRaisesRegex(ValueError, msg):
                    _native.run_exact(p, x, np.array([bad, 0, 1], "i4"))
            check(p.run_numpy(x, ids), _native.run_exact(p, x, ids), arith)
            check(before, x, arith)

    def test_gather(self):
        ids = np.array([[2, 0]], "i4")
        table = np.arange(12, dtype="f4").reshape(3, 4)
        for arith in ("float32", "bf16-int8"):
            p = build(arith, (ids,), [(ops.Param(table), ()), ("gather", (1, 0))])
            for bad in (-1, 3):
                with self.assertRaisesRegex(ValueError, "bounds"):
                    _native.run_exact(p, np.array([[bad, 0]], "i4"))
            check(p.run_numpy(ids), _native.run_exact(p, ids), arith)
        # The C API also accepts frozen integer and mask tables.
        for dtype in ("i4", "b1"):
            t = table.astype("<" + dtype)
            header = _format._header(
                dict(
                    arithmetic="float32",
                    inputs=[dict(dtype="i4", shape=[1, 2])],
                    outputs=[dict(value=2)],
                    tensors=[
                        dict(dtype=dtype, shape=t.shape, offset=0, nbytes=t.nbytes)
                    ],
                    steps=[
                        {"op": "param", "in": [], "tensor": 0},
                        {"op": "gather", "in": [1, 0]},
                    ],
                )
            )
            c = _native._Context(_native._Program(checked(header + t.tobytes())), 1, 0)
            y = np.empty((1, 2, 4), dtype=dtype)
            c.run([ids], [y])
            check(t[ids], y, dtype)

    def test_tuple_cache_and_input_checks(self):
        x = np.array([[0.0, -0.0, 1.01, np.nan]], "f4")
        p = build("bf16-int8", (x,), [("neg", (0,))], (1,))
        expected = p.run_numpy(x)
        check(expected, _native.run_exact(p, x), "exact")
        check(expected, _native.run_fast(p, x), "fast")
        with self.assertRaises(ValueError):
            _native.run_exact(p, x.astype("f8"))
        with self.assertRaises(ValueError):
            _native.run_exact(p, x[0])
        c = _native._context(p, 0)
        self.assertIs(c, _native._context(p, 0))
        ref = weakref.ref(c)
        del c, p
        self.assertIsNone(ref())

    def test_standalone(self):
        root = _native._RUNTIME
        subprocess.run(
            ["make", "-C", root, "velta-run"], check=True, capture_output=True
        )
        cli = root / "velta-run"
        with TemporaryDirectory(dir=".") as tmp:
            file = Path(tmp) / "test.velta"
            file.write_bytes(checked(HEADER + PARAMS))
            info = subprocess.check_output([cli, "info", file], text=True)
            self.assertIn("arithmetic bf16-int8", info)
            self.assertIn("arena bytes 8", info)
            output = subprocess.check_output(
                [
                    cli,
                    "bench",
                    file,
                    "--samples",
                    "3",
                    "--threads",
                    "2",
                    "--mode",
                    "fast",
                ],
                text=True,
            )
            self.assertIn(sha256(np.float32(0.5).tobytes()).hexdigest(), output)
            for key in ("cold-load ms", "median ms", "p99 ms", "peak RSS MiB"):
                self.assertIn(key, output)
            # A pipe cannot be mapped, so the program keeps the buffer it read.
            piped = subprocess.run(
                [cli, "info", "/dev/stdin"],
                input=file.read_bytes(),
                capture_output=True,
                check=True,
            )
            self.assertEqual(piped.stdout.decode(), info)

    def test_standalone_run(self):
        x = np.array([[0.0, -0.0, 1.01, np.nan]], "f4")
        ids = np.array([1, 0], "i4")
        nodes = [("relu", (0,)), (ops.Slice(1, slice(1, 3)), (0,))]
        for arith in ("float32", "bf16-int8"):
            p = build(arith, (x, ids), nodes, (2, 3))
            for mode in ("exact", "fast"):
                with self.subTest(arith=arith, mode=mode):
                    check(p.run_numpy(x, ids), standalone(p, x, ids, mode=mode), arith)
        cli = _native._RUNTIME / "velta-run"
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "m.velta").write_bytes(p.to_bytes())
            x.tofile(tmp / "x")
            ids.tofile(tmp / "ids")
            (tmp / "short").write_bytes(ids.tobytes()[:-1])
            xs, out = [tmp / "x", tmp / "x"], ["-o", tmp / "y", "-o", tmp / "z"]
            for args, message in (
                ([tmp / "x", tmp / "short", *out], "exactly 8 bytes"),
                ([*xs, *out], "exactly 8 bytes"),
                (
                    [*xs, "-o", tmp / "y"],
                    "Expected 2 inputs and 2 outputs, got 2 and 1",
                ),
                ([*xs, tmp / "x", *out], "got 3 and 2"),
                (
                    [tmp / "x", tmp / "ids", "-o", tmp / "no/y", *out[2:]],
                    "Cannot write",
                ),
            ):
                result = subprocess.run(
                    [cli, "run", tmp / "m.velta", *args], capture_output=True, text=True
                )
                self.assertEqual(result.returncode, 1, result.stderr)
                self.assertIn(message, result.stderr)
            for args in (
                [tmp / "x"],
                [tmp / "x", "-o"],
                ["-o", tmp / "y", "--samples", "2"],
            ):
                result = subprocess.run(
                    [cli, "run", tmp / "m.velta", *args], capture_output=True
                )
                self.assertEqual(result.returncode, 2)


@unittest.skipUnless(shutil.which("make") and shutil.which("cc"), "needs make and cc")
class TestLoad(unittest.TestCase):
    data = checked(HEADER + PARAMS)
    x = np.array([[1.0, -2.0, 3.5]], "f4")

    def test_plugin_abi(self):
        # Build a stub independently of abi.mk so a stale runtime hash also fails.
        headers = ("ops.def", "velta.h", "kernels.h", "internal.h", "backend.h")
        digest = sha256(b"".join((_native._RUNTIME / h).read_bytes() for h in headers))
        abi = int(digest.hexdigest()[:16], 16)
        stub = """
#include "backend.h"
static void *create(const velta_program *p, velta_mode m, velta_lut_fn f, char *e, size_t n) {
    static int state;
    return &state;
}
static int run(void *s, const void *const *x, void *const *y, char *e, size_t n) { return 0; }
static void destroy(void *s) {}
const velta_backend velta_backend_init = {
    sizeof(velta_backend) + SIZE_DELTA, VELTA_BACKEND_ABI, VELTA_DEVICE_CUDA, create, run, destroy};
"""
        program = _native._Program(self.data)
        with TemporaryDirectory() as tmp:
            for delta, version in ((1, abi), (0, abi ^ 1), (0, abi)):
                plugin = Path(tmp) / f"stub-{delta}-{version}.so"
                subprocess.run(
                    [
                        "cc",
                        "-dynamiclib" if sys.platform == "darwin" else "-shared",
                        "-fPIC",
                        "-I",
                        _native._RUNTIME,
                        f"-DSIZE_DELTA={delta}",
                        f"-DVELTA_BACKEND_ABI=0x{version:016x}ULL",
                        "-x",
                        "c",
                        "-",
                        "-o",
                        plugin,
                    ],
                    input=stub,
                    text=True,
                    check=True,
                )
                with (
                    self.subTest(delta=delta, version=version),
                    patch.dict(os.environ, VELTA_CUDA_LIB=str(plugin)),
                ):
                    if delta or version != abi:
                        with self.assertRaisesRegex(
                            RuntimeError, f"ABI mismatch.*0x{abi:016x}"
                        ):
                            _native._Context(program, 1, 0, _native.DEVICES["cuda"])
                    else:
                        _native._Context(program, 1, 0, _native.DEVICES["cuda"])

    def test_cuda_wheel(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ),
            patch.object(_native, "find_spec") as find,
        ):
            os.environ.pop("VELTA_CUDA_LIB", None)
            find.return_value.submodule_search_locations = [tmp]
            plugin = Path(tmp) / "libvelta_cuda.so"
            plugin.touch()
            program = velta.load(self.data)
            program(self.x)
            find.assert_not_called()
            with patch.object(_native, "_Context") as create:
                program.run_native(self.x, device="cuda")
                create.assert_called_once()
            find.assert_called_once_with("velta_cuda")
            self.assertEqual(os.environ["VELTA_CUDA_LIB"], str(plugin.resolve()))
            os.environ["VELTA_CUDA_LIB"] = "custom.so"
            _native._configure_cuda()
            self.assertEqual(os.environ["VELTA_CUDA_LIB"], "custom.so")

    def test_native_checksum_once(self):
        lib = _native._lib()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.velta"
            path.write_bytes(self.data)
            for load, source, backend in (
                (velta.load, self.data, None),
                (velta.load, self.data, "native"),
                (velta.load, path, "native"),
                (velta.load_file, path, "native"),
            ):
                with (
                    self.subTest(load=load, source=type(source), backend=backend),
                    patch.object(_format, "sha256", side_effect=AssertionError),
                    patch.object(
                        lib, "velta_load_view", wraps=lib.velta_load_view
                    ) as verify,
                ):
                    p = load(source, backend=backend)
                    verify.assert_called_once()
                    p(self.x)
                    verify.assert_called_once()
            bad = self.data[:-1] + bytes([self.data[-1] ^ 1])
            path = Path(tmp) / "corrupt.velta"
            path.write_bytes(bad)
            for source in (bad, path):
                with self.assertRaisesRegex(ValueError, "checksum"):
                    velta.load(source, backend="native")

    def test_native_default(self):
        program = velta.load(self.data)
        self.assertEqual((program.backend, program.mode), ("native", "exact"))
        # The reference stays independent of libvelta.
        with patch.object(_native, "run", side_effect=AssertionError):
            expected = program.run_numpy(self.x)
            check(expected, program.simulate(self.x), "simulate")
        with patch.object(_native, "run", wraps=_native.run) as spy:
            check(expected, program(self.x), "default")
            spy.assert_called_once()
        fast = velta.load(self.data, mode="fast", threads=2)
        check(expected, fast(self.x), "fast", "fast")
        self.assertEqual(velta.load(self.data, backend="numpy").backend, "numpy")
        with patch.dict(os.environ, VELTA_BACKEND="numpy"):
            self.assertEqual(velta.load(self.data).backend, "numpy")
        with patch.object(_native, "available", return_value=False):
            program = velta.load(self.data)
            self.assertEqual(program.backend, "numpy")
            check(expected, program(self.x), "fallback")
        for bad in ({"backend": "gpu"}, {"mode": "slow"}, {"threads": 0}):
            with self.subTest(**bad), self.assertRaises(ValueError):
                velta.load(self.data, **bad)

    def test_float32_reference_default(self):
        # libvelta sums float32 in another order, so it is opt-in.
        x = np.ones((1, 2, 3), "f4")
        weight = np.arange(12, dtype="f4").reshape(4, 3) / 7
        data = build("float32", (x,), [(ops.Projection(weight, None), (0,))]).to_bytes()
        program = velta.load(data)
        self.assertEqual(program.backend, "numpy")
        native = velta.load(data, backend="native")
        self.assertEqual((native.backend, native.mode), ("native", "exact"))
        check(program(x), native(x), "float32", "fast")
        with patch.object(_native, "_lib", side_effect=RuntimeError("missing")):
            with self.assertRaisesRegex(RuntimeError, "missing"):
                velta.load(self.data, backend="native")

    def test_shared_program(self):
        program = velta.load(self.data)
        native, contexts = _native._owners[program]
        expected = program.run_numpy(self.x)
        for mode in ("exact", "fast"):
            for threads in (1, 4):
                y = program.run_native(self.x, mode=mode, threads=threads)
                check(expected, y, f"{mode} {threads}", mode)
        check(expected, _native.run_exact(program, self.x), "run_exact")
        # One C program over the saved bytes serves every mode and thread count.
        self.assertIs(_native._owners[program][0], native)
        self.assertEqual(len(contexts), 4 + (_bf16._threads() not in (1, 4)))
        self.assertTrue(all(c.program is native for c in contexts.values()))
        with self.assertRaises(ValueError):
            program.run_native(self.x, mode="slow")
        with self.assertRaisesRegex(ValueError, "input shape"):
            program(self.x[:, :2])

    def test_load_file(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.velta"
            path.write_bytes(self.data)
            program = velta.load_file(path)
            self.assertIsInstance(program._backing, mmap.mmap)
            self.assertEqual(program.to_bytes(), self.data)
            check(program.run_numpy(self.x), program(self.x), "file")
            check(
                program(self.x), velta.load_file(str(path), backend="numpy")(self.x), ""
            )
            for name, body in (("empty", b""), ("short", self.data[:-1])):
                bad = Path(tmp) / name
                bad.write_bytes(body)
                with self.subTest(name), self.assertRaises(ValueError):
                    velta.load_file(bad)
            with self.assertRaises(FileNotFoundError):
                velta.load_file(Path(tmp) / "missing.velta")

    def test_missing_metal_plugin(self):
        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, VELTA_METAL_LIB=str(Path(tmp) / "missing.dylib")),
        ):
            path = Path(tmp) / "model.velta"
            path.write_bytes(self.data)
            for load, source in ((velta.load, self.data), (velta.load_file, path)):
                program = load(source, device="metal")
                with self.assertRaisesRegex(
                    RuntimeError, r"libvelta_metal\.dylib.*VELTA_METAL_LIB"
                ):
                    program(self.x)
                check(program.run_numpy(self.x), program.run_native(self.x), "cpu")
            with self.assertRaisesRegex(ValueError, "native"):
                velta.load(self.data, backend="numpy", device="metal")
            cli = _native._build("velta-run")
            result = subprocess.run(
                [cli, "bench", path, "--device", "metal"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 1)
            self.assertIn("libvelta_metal.dylib", result.stderr)

    def test_library_override(self):
        _native._lib.cache_clear()
        try:
            with patch.dict(os.environ, VELTA_LIB="/nonexistent/libvelta.so.1"):
                with self.assertRaisesRegex(RuntimeError, "unavailable"):
                    _native._lib()
            built = str(_native._build())
            with patch.dict(os.environ, VELTA_LIB=built):
                lib = _native._lib()
                self.assertEqual(lib._name, built)
                self.assertEqual(lib.velta_version(), b"0.1.0")
                self.assertEqual(lib.velta_format_version(), 1)
        finally:
            _native._lib.cache_clear()

    def test_boundary_decode_special_values(self):
        # X1: BF16 and RETURN outputs preserve signed zeros/Infs and canonicalize all NaNs,
        # across vector, tail, unaligned buffers, and OpenMP (>65536 elements).
        special = np.array(
            [
                0x00000000,
                0x80000000,
                0x7F800000,
                0xFF800000,
                0x7FC00000,
                0x7FC12345,
                0xFFC01234,
                0x7F800001,
                0xFF800001,
                0x3F800000,
                0xBF800000,
                0x00010000,
                0x80010000,
                0x3F808000,
                0x3F818000,
                0x40C00000,
                0xC0C00000,
            ],
            dtype="u4",
        ).view("f4")
        for n in (17, 70001):
            x = np.resize(special, (1, n)).copy()
            zero = np.zeros((1, 1), "f4")
            p_bf16 = build("bf16-int8", (x,), [("gelu_tanh", (0,))])
            p_ret = build("bf16-int8", (x, zero), [("add", (0, 1))])
            with np.errstate(all="ignore"):
                for name, p, xs in (
                    ("bf16", p_bf16, (x,)),
                    ("return", p_ret, (x, zero)),
                ):
                    expected = p.run_numpy(*xs)
                    for threads in (1, 4):
                        actual = p.run_native(*xs, mode="exact", threads=threads)
                        check(expected, actual, f"{name} n={n} t={threads}")
        # Unaligned output buffer for both BF16 and RETURN outputs.
        x = special.reshape(1, 17).copy()
        p = build("bf16-int8", (x,), [("relu6", (0,))])
        c = _native._Context(_native._Program(p.to_bytes()), 2, 0)
        y = np.ndarray((1, 17), "f4", buffer=bytearray(1 + 17 * 4), offset=1)
        c.run([x], [y])
        check(p.run_numpy(x), y, "unaligned bf16 output")

    def test_depthwise_small_width_8ch(self):
        # X2: 8-channel vectorized depthwise path (W <= 14, C >= 8) across widths, channel tails,
        # strides, asymmetric padding, kernel sizes, RETURN inputs, and both arithmetics.
        rng = np.random.default_rng(3)
        configs = [
            (8, 3, 1, 3, 1, (1, 1, 1, 1)),
            (9, 4, 2, 3, 1, (1, 1, 1, 1)),
            (15, 5, 3, 3, 1, (1, 0, 2, 1)),
            (16, 6, 4, 3, 2, (1, 1, 1, 1)),
            (17, 7, 5, 3, 1, (1, 1, 1, 1)),
            (16, 7, 7, 3, 1, (1, 1, 1, 1)),
            (24, 14, 14, 3, 2, (1, 1, 1, 1)),
            (17, 8, 9, 5, 1, (2, 2, 2, 2)),
            (19, 14, 14, 3, 1, (1, 1, 1, 1)),
        ]
        for c, h, w, k, st, pad in configs:
            x = rng.standard_normal((1, c, h, w), dtype="f4")
            wt = rng.standard_normal((c, 1, k, k), dtype="f4")
            bias = rng.standard_normal(c, dtype="f4") if c % 2 else None
            dw = ops.Projection(wt, bias, (st, st), pad, c)
            for arith in ("bf16-int8", "float32"):
                p = build(arith, (x,), [(dw, (0,))])
                expected = p.run_numpy(x)
                mode = "exact" if arith == "bf16-int8" else "fast"
                check(
                    expected,
                    _native.run_exact(p, x),
                    f"dw {arith} {c}x{h}x{w}",
                    mode,
                )
                check(
                    expected,
                    _native.run_fast(p, x),
                    f"dw fast {arith} {c}x{h}x{w}",
                    "fast",
                )
        # Depthwise consuming a RETURN tensor (output of preceding add is also a graph output).
        x = rng.standard_normal((1, 17, 7, 7), dtype="f4")
        b = rng.standard_normal((1, 17, 1, 1), dtype="f4")
        dw = ops.Projection(
            rng.standard_normal((17, 1, 3, 3), dtype="f4"),
            rng.standard_normal(17, dtype="f4"),
            (1, 1),
            (1, 1, 1, 1),
            17,
        )
        p = build("bf16-int8", (x, b), [("add", (0, 1)), (dw, (2,))], (2, 3))
        expected = p.run_numpy(x, b)
        check(expected, _native.run_exact(p, x, b), "dw RETURN input exact")
        check(expected, _native.run_fast(p, x, b), "dw RETURN input fast", "fast")

    def test_conv_im2col_prepack_and_1x1_simd(self):
        # X3: conv_im2col prepack_b (m_blocks > 1, grouped + unaligned C_out) and conv_1x1
        # single-OMP + SIMD Q8 weight unpack (m_blocks > 1, non-multiple-of-6 C_out & non-16 hw).
        rng = np.random.default_rng(4)
        x3 = rng.standard_normal((1, 12, 24, 24), dtype="f4")
        w3 = rng.standard_normal((34, 6, 3, 3), dtype="f4")
        b3 = rng.standard_normal(34, dtype="f4")
        p3 = build(
            "bf16-int8",
            (x3,),
            [(ops.Projection(w3, b3, (1, 1), (1, 1, 1, 1), 2), (0,))],
        )
        exp3 = p3.run_numpy(x3)
        features = _native._lib().velta_cpu_features
        features.restype = ct.c_char_p
        feats = features()
        has_dot = b"AVX-VNNI" in feats or b"DotProd" in feats
        for threads in (1, 4):
            check(
                exp3,
                p3.run_native(x3, mode="exact", threads=threads),
                f"im2col t={threads}",
            )
            actual3 = p3.run_native(x3, mode="fast", threads=threads)
            if has_dot:
                check_vnni(exp3, actual3, f"im2col fast dot t={threads}")
            else:
                check(exp3, actual3, f"im2col fast t={threads}", "fast")
        x1 = rng.standard_normal((1, 19, 17, 19), dtype="f4")
        w1 = rng.standard_normal((14, 19, 1, 1), dtype="f4")
        b1 = rng.standard_normal(14, dtype="f4")
        p1 = build(
            "bf16-int8",
            (x1,),
            [(ops.Projection(w1, b1, (1, 1), (0, 0, 0, 0), 1), (0,))],
        )
        exp1 = p1.run_numpy(x1)
        for threads in (1, 4):
            check(
                exp1,
                p1.run_native(x1, mode="exact", threads=threads),
                f"1x1 t={threads}",
            )
            check(
                exp1,
                p1.run_native(x1, mode="fast", threads=threads),
                f"1x1 fast t={threads}",
                "fast",
            )

    def test_vnni_linear_and_conv(self):
        # AVX-VNNI G=64 asymmetric u8 LINEAR and im2col CONV edge cases,
        # NaN/Inf/extreme/tiny-span fallbacks, RETURN inputs/outputs, and VELTA_VNNI=0 parity.
        features = _native._lib().velta_cpu_features
        features.restype = ct.c_char_p
        with patch.dict(os.environ, VELTA_VNNI="0", VELTA_SDOT="0"):
            feats0 = features()
            self.assertNotIn(b"AVX-VNNI", feats0)
            self.assertNotIn(b"DotProd", feats0)
        # Runs below force VELTA_VNNI=2 / VELTA_SDOT=2 where the CPU supports them.
        with patch.dict(os.environ, VELTA_VNNI="2", VELTA_SDOT="2"):
            feats2 = features()
            vnni = b"AVX-VNNI" in feats2 or b"DotProd" in feats2

        rng = np.random.default_rng(31)

        def fresh_run(program, *xs, mode="fast", threads=2, env=None):
            # Create a fresh Program/Context so VELTA_VNNI changes take effect.
            ctx_env = env or {}
            with patch.dict(os.environ, ctx_env):
                fresh = velta.load(program.to_bytes())
                return fresh.run_native(*xs, mode=mode, threads=threads)

        with np.errstate(all="ignore"):
            # Odd M, N, K across partial/full groups (1, 3, 7, 17, 63, 64, 65, 129, 257).
            linear_shapes = [
                (1, 1, 1),
                (1, 7, 3),
                (1, 17, 63),
                (1, 33, 64),
                (1, 19, 65),
                (1, 67, 129),
                (1, 37, 257),
                (3, 1, 1),
                (3, 7, 17),
                (7, 17, 63),
                (7, 33, 64),
                (17, 19, 65),
                (13, 35, 129),
                (19, 37, 257),
            ]
            for m, n, k in linear_shapes:
                x = rng.standard_normal((1, m, k), dtype="f4")
                w = rng.standard_normal((n, k), dtype="f4")
                bias = None if (m + n) % 2 == 0 else rng.standard_normal(n, dtype="f4")
                p = build("bf16-int8", (x,), [(ops.Projection(w, bias), (0,))])
                exp = p.run_numpy(x)
                for vnni_val in ("1", "2"):
                    y = fresh_run(
                        p,
                        x,
                        threads=2,
                        env={"VELTA_VNNI": vnni_val, "VELTA_SDOT": vnni_val},
                    )
                    check_vnni(exp, y, f"vnni linear {m}x{n}x{k} v={vnni_val}")
                y_no_vnni = fresh_run(
                    p, x, threads=2, env={"VELTA_VNNI": "0", "VELTA_SDOT": "0"}
                )
                check(exp, y_no_vnni, f"no-vnni linear {m}x{n}x{k}", "fast")

            # Q4 (bf16-int4) odd shapes (exercises ARM64 sdot Q4 path).
            for m, n, k in ((1, 17, 65), (1, 33, 129), (5, 19, 65), (9, 35, 129)):
                x4 = rng.standard_normal((1, m, k), dtype="f4")
                w4 = rng.standard_normal((n, k), dtype="f4")
                b4 = rng.standard_normal(n, dtype="f4")
                p4 = build("bf16-int4", (x4,), [(ops.Projection(w4, b4), (0,))])
                exp4 = p4.run_numpy(x4)
                y4 = fresh_run(p4, x4, threads=2, env={"VELTA_SDOT": "2"})
                check_vnni(exp4, y4, f"sdot q4 linear {m}x{n}x{k}")
                y4_off = fresh_run(p4, x4, threads=2, env={"VELTA_SDOT": "0"})
                check(exp4, y4_off, f"no-sdot q4 linear {m}x{n}x{k}", "fast")

            # All-zero and constant rows in LINEAR.
            x_const = np.zeros((1, 7, 129), dtype="f4")
            x_const[0, 1] = 2.5
            x_const[0, 2] = -1.25
            x_const[0, 3] = rng.standard_normal(129).astype("f4")
            w_const = rng.standard_normal((33, 129), dtype="f4")
            b_const = rng.standard_normal(33, dtype="f4")
            p_const = build(
                "bf16-int8", (x_const,), [(ops.Projection(w_const, b_const), (0,))]
            )
            exp_const = p_const.run_numpy(x_const)
            y_const = fresh_run(
                p_const, x_const, env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"}
            )
            # Zero and constant rows have zero quantization error (scale == 0).
            check(exp_const[0, :3], y_const[0, :3], "const rows linear", "fast")
            check_vnni(exp_const, y_const, "all rows const linear")

            # Non-finite, huge-span, and tiny-subnormal-span row fallbacks across KC=512.
            for m_edge in (1, 9):
                x_edge = rng.standard_normal((1, m_edge, 600), dtype="f4")
                if m_edge == 1:
                    x_edge[0, 0, 550] = np.nan
                else:
                    x_edge[0, 0, 5] = np.nan
                    x_edge[0, 1, 520] = np.inf
                    x_edge[0, 2, 100] = -np.inf
                    x_edge[0, 3, 0] = np.float32(3.0e38)
                    x_edge[0, 3, 1] = np.float32(-3.0e38)
                    x_edge[0, 4, :] = 0.0
                    x_edge[0, 4, 70] = np.float32(1e-30)
                w_edge = rng.standard_normal((35, 600), dtype="f4")
                p_edge = build(
                    "bf16-int8", (x_edge,), [(ops.Projection(w_edge, None), (0,))]
                )
                exp_edge = p_edge.run_numpy(x_edge)
                y_edge = fresh_run(
                    p_edge,
                    x_edge,
                    threads=4,
                    env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"},
                )
                bad_rows = [0] if m_edge == 1 else [0, 1, 2, 3, 4]
                # Row 3 adds products near 3e38. The exact scalar fallback for
                # AVX-VNNI overflows a product to +inf and gets inf - inf = NaN.
                # FMA kernels (ARM64 NEON, x86 without AVX-VNNI) round once, and
                # fma(-24, -3e38, -inf) is -inf, so check row 3 only with AVX-VNNI.
                skip = [3] if m_edge == 9 and not vnni else []
                for r in bad_rows:
                    if r in skip:
                        continue
                    check(
                        exp_edge[0, r],
                        y_edge[0, r],
                        f"linear fallback m={m_edge} row={r}",
                        "fast",
                    )
                check_vnni(
                    np.delete(exp_edge, skip, 1),
                    np.delete(y_edge, skip, 1),
                    f"linear edge m={m_edge}",
                )

            # RETURN input and RETURN output for LINEAR.
            x_ret = rng.standard_normal((1, 13, 129), dtype="f4")
            z_ret = rng.standard_normal((1, 1, 129), dtype="f4")
            w_ret = rng.standard_normal((33, 129), dtype="f4")
            p_ret = build(
                "bf16-int8",
                (x_ret, z_ret),
                [("add", (0, 1)), (ops.Projection(w_ret, None), (2,))],
                (2, 3),
            )
            exp_ret = p_ret.run_numpy(x_ret, z_ret)
            y_ret = fresh_run(
                p_ret, x_ret, z_ret, env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"}
            )
            check(exp_ret[0], y_ret[0], "linear RETURN passthrough")
            check_vnni(exp_ret[1], y_ret[1], "linear RETURN input/output")

            # CONV im2col: odd shapes, groups > 1, asymmetric padding, bias=None/present,
            # RETURN input/output, and non-finite fallback across KC=512.
            conv_configs = [
                (12, 9, 11, 22, (3, 3), (1, 1), (1, 0, 2, 1), 2, None),
                (
                    9,
                    7,
                    8,
                    21,
                    (3, 3),
                    (2, 1),
                    (0, 1, 1, 2),
                    3,
                    rng.standard_normal(21, dtype="f4"),
                ),
                (
                    64,
                    6,
                    7,
                    19,
                    (3, 3),
                    (1, 1),
                    (1, 1, 1, 1),
                    1,
                    rng.standard_normal(19, dtype="f4"),
                ),
            ]
            for cin, h, w_in, cout, ksz, st, pad, grp, bias in conv_configs:
                xc = rng.standard_normal((1, cin, h, w_in), dtype="f4")
                xc[0, 0, 0, 0] = np.nan
                xc[0, cin - 1, h - 1, w_in - 1] = np.inf
                wc = rng.standard_normal((cout, cin // grp, ksz[0], ksz[1]), dtype="f4")
                op = ops.Projection(wc, bias, st, pad, grp)
                pc = build("bf16-int8", (xc,), [(op, (0,))])
                exp_c = pc.run_numpy(xc)
                yc = fresh_run(
                    pc, xc, threads=4, env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"}
                )
                check_vnni(exp_c, yc, f"vnni conv g={grp} {cin}->{cout}")
                yc_no = fresh_run(
                    pc, xc, threads=4, env={"VELTA_VNNI": "0", "VELTA_SDOT": "0"}
                )
                check(exp_c, yc_no, f"no-vnni conv g={grp}", "fast")

            # Zero-sized dims (M=0, N=0, K=0) and M=1 K>4096 (c->aux spill path).
            for m0, n0, k0 in ((0, 17, 65), (7, 0, 65), (7, 17, 0)):
                xz = np.zeros((1, m0, k0), dtype="f4")
                wz = np.zeros((n0, k0), dtype="f4")
                pz = build("bf16-int8", (xz,), [(ops.Projection(wz, None), (0,))])
                check(
                    pz.run_numpy(xz),
                    fresh_run(pz, xz, env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"}),
                    f"zero {m0}x{n0}x{k0}",
                )
            x_long = rng.standard_normal((1, 1, 4161), dtype="f4")
            w_long = rng.standard_normal((19, 4161), dtype="f4")
            p_long = build(
                "bf16-int8", (x_long,), [(ops.Projection(w_long, None), (0,))]
            )
            check_vnni(
                p_long.run_numpy(x_long),
                fresh_run(p_long, x_long, env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"}),
                "vnni m1 K=4161",
            )

            # RETURN input + RETURN output for CONV im2col.
            xr = rng.standard_normal((1, 8, 9, 11), dtype="f4")
            br = rng.standard_normal((1, 8, 1, 1), dtype="f4")
            wr = rng.standard_normal((19, 8, 3, 3), dtype="f4")
            op_r = ops.Projection(wr, None, (1, 1), (1, 0, 2, 1), 1)
            pr = build("bf16-int8", (xr, br), [("add", (0, 1)), (op_r, (2,))], (2, 3))
            exp_r = pr.run_numpy(xr, br)
            yr = fresh_run(
                pr, xr, br, threads=2, env={"VELTA_VNNI": "2", "VELTA_SDOT": "2"}
            )
            check(exp_r[0], yr[0], "conv RETURN passthrough")
            check_vnni(exp_r[1], yr[1], "conv RETURN input/output")

    def test_vnni_mixed_sign_exact_zero(self):
        # Defect #1: exact zero preservation in mixed-sign G=64 u8 quantization.
        def fresh_run(program, *xs, threads=2, vnni="2"):
            with patch.dict(os.environ, VELTA_VNNI=vnni, VELTA_SDOT=vnni):
                return velta.load(program.to_bytes()).run_native(
                    *xs, mode="fast", threads=threads
                )

        # Symmetric mixed-sign [-1, 1, 0, ...] with all-ones weights -> exact 0.0.
        for m, n, k in ((8, 16, 64), (1, 16, 65)):
            x = np.zeros((1, m, k), dtype="f4")
            x[0, :, 0] = -1.0
            x[0, :, 1] = 1.0
            w = np.ones((n, k), dtype="f4")
            p = build("bf16-int8", (x,), [(ops.Projection(w, None), (0,))])
            exp = p.run_numpy(x)
            np.testing.assert_array_equal(exp, 0.0)
            for vnni in ("1", "2"):
                y = fresh_run(p, x, vnni=vnni)
                np.testing.assert_array_equal(y, 0.0)

        # Asymmetric mixed-sign [-1, 2, 0, ...] (non-power-of-two zp=85) where weights
        # are nonzero only on the zero entries -> exact 0.0 (no FP drift).
        x_asym = np.zeros((1, 8, 64), dtype="f4")
        x_asym[0, :, 0] = -1.0
        x_asym[0, :, 1] = 2.0
        w_asym = np.ones((16, 64), dtype="f4")
        w_asym[:, :2] = 0.0
        p_asym = build("bf16-int8", (x_asym,), [(ops.Projection(w_asym, None), (0,))])
        np.testing.assert_array_equal(p_asym.run_numpy(x_asym), 0.0)
        np.testing.assert_array_equal(fresh_run(p_asym, x_asym), 0.0)

        # Sparse 3x3 conv with mixed-sign nonzeros and exact-zero outputs.
        xc = np.zeros((1, 8, 10, 10), dtype="f4")
        xc[0, 0, 4, 4] = -1.0
        xc[0, 0, 4, 5] = 1.0
        xc[0, 1, 2, 2] = -1.0
        xc[0, 1, 2, 3] = 2.0
        wc = np.zeros((16, 8, 3, 3), dtype="f4")
        wc[:, 0, :, :] = 1.0
        wc[:, 2:, :, :] = 1.0
        op = ops.Projection(wc, None, (1, 1), (1, 1, 1, 1), 1)
        pc = build("bf16-int8", (xc,), [(op, (0,))])
        exp_c = pc.run_numpy(xc)
        yc = fresh_run(pc, xc, vnni="2")
        zero_mask = exp_c == 0.0
        self.assertTrue(zero_mask.any())
        np.testing.assert_array_equal(yc[zero_mask], 0.0)

    def test_vnni_huge_value_alternating_weights(self):
        # Defect #2: huge values (2**121) with alternating +1/-1 weights must not
        # overflow SIMD lanes to NaN; ordered scalar fallback returns exact 0.
        for m in (1, 8):
            x = np.full((1, m, 64), np.float32(2.0**121), dtype="f4")
            w = np.empty((16, 64), dtype="f4")
            w[:, 0::2] = 1.0
            w[:, 1::2] = -1.0
            p = build("bf16-int8", (x,), [(ops.Projection(w, None), (0,))])
            exp = p.run_numpy(x)
            np.testing.assert_array_equal(exp, 0.0)
            for vnni in ("2", "0"):
                with patch.dict(os.environ, VELTA_VNNI=vnni, VELTA_SDOT=vnni):
                    y = velta.load(p.to_bytes()).run_native(x, mode="fast", threads=2)
                np.testing.assert_array_equal(y, 0.0)

    def test_vnni_m1_late_nan_no_alloc(self):
        # Defect #3: M=1, N=19, K=4161 finite -> finite -> NaN must not allocate
        # additional heap memory on the late NaN and must return exact IEEE NaN.
        rng = np.random.default_rng(77)
        x_fin = rng.standard_normal((1, 1, 4161), dtype="f4")
        x_nan = x_fin.copy()
        x_nan[0, 0, 500] = np.nan
        w = rng.standard_normal((19, 4161), dtype="f4")
        p = build("bf16-int8", (x_fin,), [(ops.Projection(w, None), (0,))])
        with np.errstate(all="ignore"):
            exp_fin = p.run_numpy(x_fin)
            exp_nan = p.run_numpy(x_nan)
        self.assertTrue(np.isnan(exp_nan).all())

        class _Mallinfo2(ct.Structure):
            _fields_ = [(f"f{i}", ct.c_size_t) for i in range(10)]

        libc = ct.CDLL(None)
        mallinfo2 = getattr(libc, "mallinfo2", None)
        if mallinfo2 is not None:
            mallinfo2.restype = _Mallinfo2
            mallinfo2.argtypes = []

        def heap_bytes():
            if mallinfo2 is None:
                return 0
            mi = mallinfo2()
            return mi.f7 + mi.f4  # uordblks + hblkhd

        with patch.dict(os.environ, VELTA_VNNI="2", VELTA_SDOT="2"):
            native = _native._Program(p.to_bytes())
            ctx = _native._Context(native, 1, _native.MODES["fast"])
            y = np.empty((1, 1, 19), dtype="f4")
            in_fin = (ct.c_void_p * 1)(x_fin.ctypes.data)
            in_nan = (ct.c_void_p * 1)(x_nan.ctypes.data)
            out_ptr = (ct.c_void_p * 1)(y.ctypes.data)
            err = ct.create_string_buffer(256)
            run_c = native.lib.velta_run

            # Warm run #1 (finite): allocates aux once.
            self.assertEqual(run_c(ctx.ctx, in_fin, out_ptr, err, len(err)), 0)
            check_vnni(exp_fin, y, "m1 K=4161 warm #1")

            # Warm run #2 (finite): 0 new heap allocations.
            h0 = heap_bytes()
            self.assertEqual(run_c(ctx.ctx, in_fin, out_ptr, err, len(err)), 0)
            h1 = heap_bytes()
            self.assertEqual(h1 - h0, 0)

            # Warm run #3 (late NaN): 0 new heap allocations and exact IEEE NaN.
            self.assertEqual(run_c(ctx.ctx, in_nan, out_ptr, err, len(err)), 0)
            h2 = heap_bytes()
            self.assertEqual(h2 - h1, 0)
            check(exp_nan, y, "m1 K=4161 late NaN", "fast")

    def test_vnni_gate_selectivity(self):
        # Defects #4 & #5: vnni_outputs and check_outputs relax ONLY outputs that
        # depend on a VNNI-eligible step (not 1x1, depthwise, below-threshold, or siblings).
        rng = np.random.default_rng(19)
        x_lin_big = rng.standard_normal((1, 8, 64), dtype="f4")
        x_lin_small = rng.standard_normal((1, 2, 8), dtype="f4")
        x_img1 = rng.standard_normal((1, 24, 16, 16), dtype="f4")
        x_img_dw = rng.standard_normal((1, 16, 16, 16), dtype="f4")
        x_img3 = rng.standard_normal((1, 8, 16, 16), dtype="f4")
        xs = (x_lin_big, x_lin_small, x_img1, x_img_dw, x_img3)

        nodes = [
            ("neg", (0,)),  # 5: passthrough / non-VNNI
            (
                ops.Projection(rng.standard_normal((32, 64), "f4"), None),
                (0,),
            ),  # 6: VNNI linear
            (
                ops.Projection(rng.standard_normal((4, 8), "f4"), None),
                (1,),
            ),  # 7: small linear
            (
                ops.Projection(
                    rng.standard_normal((32, 24, 1, 1), "f4"), None, (1, 1), (0,) * 4, 1
                ),
                (2,),
            ),  # 8: 1x1 conv
            (
                ops.Projection(
                    rng.standard_normal((16, 1, 3, 3), "f4"), None, (1, 1), (1,) * 4, 16
                ),
                (3,),
            ),  # 9: depthwise conv
            (
                ops.Projection(
                    rng.standard_normal((32, 8, 3, 3), "f4"), None, (1, 1), (1,) * 4, 1
                ),
                (4,),
            ),  # 10: VNNI 3x3 conv
            ("relu", (6,)),  # 11: downstream of VNNI linear
        ]
        prog = build("bf16-int8", xs, nodes, (5, 6, 7, 8, 9, 10, 11))
        self.assertEqual(
            vnni_outputs(prog, force=False),
            (False, True, False, False, False, True, True),
        )
        # Under force=True, small linear becomes VNNI, while 1x1 and depthwise remain non-VNNI.
        self.assertEqual(
            vnni_outputs(prog, force=True),
            (False, True, True, False, False, True, True),
        )
        # Non-bf16-int8 programs never use VNNI.
        prog_f32 = build("float32", xs, nodes, (5, 6, 7, 8, 9, 10, 11))
        self.assertEqual(vnni_outputs(prog_f32, force=True), (False,) * 7)

        # check_outputs rejects 1e-2 drift on non-VNNI outputs but allows small VNNI drift.
        expected = prog.run_numpy(*xs)
        noisy_vnni = list(a.copy() for a in expected)
        for idx in (1, 5, 6):
            noisy_vnni[idx] = noisy_vnni[idx] + np.float32(1e-3)
        with patch.dict(os.environ, VELTA_VNNI="1", VELTA_SDOT="1"):
            check_outputs(
                prog, expected, tuple(noisy_vnni), "selectivity ok", "fast", vnni=True
            )
            for strict_idx in (0, 2, 3, 4):
                bad = [a.copy() for a in expected]
                bad[strict_idx] = bad[strict_idx] + np.float32(1e-2)
                with (
                    self.subTest(strict_idx=strict_idx),
                    self.assertRaises(AssertionError),
                ):
                    check_outputs(
                        prog,
                        expected,
                        tuple(bad),
                        "selectivity strict",
                        "fast",
                        vnni=True,
                    )


@unittest.skipUnless(shutil.which("make") and shutil.which("cc"), "needs make and cc")
class TestVeltaRunCLI(unittest.TestCase):
    """velta-run flags that mirror the Python CLI."""

    @classmethod
    def setUpClass(cls):
        cls.cli = _native._build("velta-run")

    def velta_run(self, *args, code=0):
        result = subprocess.run(
            [self.cli, *map(str, args)], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, code, result.stderr)
        return result

    def test_help_and_version(self):
        for args in (["--help"], ["-h"], ["run", "--help"], ["info", "x", "--help"]):
            with self.subTest(args=args):
                out = self.velta_run(*args).stdout
                self.assertIn("usage: velta-run info MODEL", out)
                self.assertIn("native-endian", out)
                self.assertIn("NPZ", out)
        version = self.velta_run("--version").stdout
        lib = _native._lib()
        self.assertIn(lib.velta_version().decode(), version)
        self.assertIn(f"format v{lib.velta_format_version()}", version)
        self.assertIn("usage", self.velta_run(code=2).stderr)

    def test_info_names_and_metadata(self):
        x = np.zeros((1, 3), "f4")
        p = build("float32", (x,), [("relu", (0,))]).with_metadata(
            {"schema": "test", "n": 1},
            input_names=("observation.state",),
            output_names=("action",),
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.velta"
            p.save(path)
            out = self.velta_run("info", path).stdout
            bare = Path(tmp) / "bare.velta"
            build("float32", (x,), [("relu", (0,))]).save(bare)
            plain = self.velta_run("info", bare).stdout
        self.assertIn('input 0 float32 [1, 3] "observation.state"', out)
        self.assertIn('output 0 float32 [1, 3] "action"', out)
        self.assertIn('metadata 23 bytes {"schema":"test","n":1}', out)
        self.assertIn("input 0 float32 [1, 3]\n", plain)
        self.assertIn("metadata none", plain)

    def test_bench_reshaped_indices_and_warmup(self):
        # A (1, 3) int32 input reshaped to (3,) update indices needs 0, 1, 2.
        x = np.zeros((1, 3), "f4")
        ids = np.zeros((1, 3), "i4")
        p = build(
            "float32",
            (x, ids),
            [(ops.Reshape((3,)), (1,)), (ops.Update(1), (0, 2, 0))],
        )
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "m.velta"
            p.save(path)
            out = self.velta_run("bench", path, "--samples", 2, "--warmup", 0).stdout
            self.assertIn("samples 2 | warmup 0", out)
            for key in ("median ms", "p95 ms", "p99 ms", "peak RSS MiB"):
                self.assertIn(key, out)
            rss = float(out.split("peak RSS MiB ")[1].split()[0])
            # ru_maxrss units differ by platform; a CLI peak is MiB, not GiB or KiB.
            self.assertGreater(rss, 0.5)
            self.assertLess(rss, 4096)
            self.assertIn("samples 30 | warmup 3", self.velta_run("bench", path).stdout)
            self.velta_run("bench", path, "--warmup", -1, code=2)
            self.velta_run("bench", path, "--samples", 0, code=2)

    def test_run_refuses_to_clobber(self):
        x = np.array([[1.0, -2.0, 3.0]], "f4")
        p = build("float32", (x,), [("relu", (0,))])
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            model, src, dest = tmp / "m.velta", tmp / "x", tmp / "y"
            p.save(model)
            x.tofile(src)
            dest.write_bytes(b"keep")
            result = self.velta_run("run", model, src, "-o", dest, code=1)
            self.assertIn("--overwrite", result.stderr)
            self.assertEqual(dest.read_bytes(), b"keep")
            inode = dest.stat().st_ino
            self.velta_run("run", model, src, "-o", dest, "--overwrite")
            self.assertEqual(dest.read_bytes(), np.maximum(x, 0).tobytes())
            self.assertNotEqual(dest.stat().st_ino, inode)  # replaced by rename
            fresh = tmp / "z"
            old = os.umask(0o027)
            try:
                self.velta_run("run", model, src, "-o", fresh)
            finally:
                os.umask(old)
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o640)
            self.assertEqual(fresh.read_bytes(), np.maximum(x, 0).tobytes())
            if Path(os.devnull).exists():
                self.velta_run("run", model, src, "-o", os.devnull, "--overwrite")
            leftovers = sorted(f.name for f in tmp.iterdir())
            self.assertEqual(leftovers, ["m.velta", "x", "y", "z"])
