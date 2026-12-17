"""The execution-options contract shared by load(), Program, the CLI and export."""

import mmap
import os
import stat
import typing
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import velta
from bench._gate import build
from velta import _execution, _native
from velta._execution import Execution, resolve
from velta._layers import Projection

X = np.array([[1.0, -2.0, 3.5]], "f4")


def program(arithmetic="bf16-int8"):
    weight = np.arange(6, dtype="f4").reshape(2, 3) / 7
    return build(arithmetic, (X,), [(Projection(weight, None), (0,))])


class TestResolve(unittest.TestCase):
    def resolve(self, arithmetic, available=True, **options):
        with patch.dict(os.environ, {"VELTA_BACKEND": ""}):
            return resolve(arithmetic, available=lambda: available, **options)

    def test_defaults(self):
        native = Execution("native")
        self.assertEqual(self.resolve("bf16-int8"), native)
        self.assertEqual(self.resolve("bf16-int4", available=False), Execution())
        self.assertEqual(self.resolve("float32"), Execution())
        self.assertEqual(self.resolve("float32", prefer_native=True), native)
        self.assertEqual(self.resolve("float32", device="cpu"), Execution())
        # Explicit threads require native CPU and are never silently dropped.
        self.assertEqual(
            self.resolve("float32", threads=2), Execution("native", threads=2)
        )
        self.assertEqual(
            self.resolve("bf16-int8", threads=2), Execution("native", threads=2)
        )

    def test_explicit_native_requests_never_fall_back(self):
        for options in (
            {"mode": "fast"},
            {"device": "cuda"},
            {"device": "metal"},
            {"threads": 2},
        ):
            for arithmetic in ("float32", "bf16-int8"):
                with self.subTest(arithmetic=arithmetic, **options):
                    execution = self.resolve(arithmetic, available=False, **options)
                    self.assertEqual(execution.backend, "native")
        self.assertEqual(
            self.resolve("float32", backend="native", available=False).backend,
            "native",
        )

    def test_numpy_rejects_native_options(self):
        for options, message in (
            ({"mode": "fast"}, "fast"),
            ({"device": "cuda"}, "CUDA"),
            ({"device": "metal"}, "METAL"),
            ({"threads": 2}, "threads"),
        ):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, message):
                self.resolve("bf16-int8", backend="numpy", **options)
            with (
                self.subTest(env=True, **options),
                patch.dict(os.environ, VELTA_BACKEND="numpy"),
                self.assertRaisesRegex(ValueError, message),
            ):
                resolve("bf16-int8", **options)
        self.assertEqual(
            self.resolve("bf16-int8", backend="numpy", device="cpu", mode="exact"),
            Execution(),
        )

    def test_invalid_values(self):
        for options in (
            {"backend": "gpu"},
            {"device": "tpu"},
            {"mode": "slow"},
            {"threads": 0},
            {"threads": 2**31},
            {"threads": True},
            {"threads": 1.0},
        ):
            with self.subTest(**options), self.assertRaises(ValueError):
                self.resolve("float32", **options)
        with (
            patch.dict(os.environ, VELTA_BACKEND="gpu"),
            self.assertRaisesRegex(ValueError, "VELTA_BACKEND"),
        ):
            resolve("float32")

    def test_simulate(self):
        _execution.check_simulate(Execution("native"))
        for execution in (Execution("native", "cuda"), Execution("native", "metal")):
            with self.assertRaisesRegex(ValueError, execution.device):
                _execution.check_simulate(execution)
        with self.assertRaisesRegex(ValueError, "fast"):
            _execution.check_simulate(Execution("native", mode="fast"))
        with self.assertRaisesRegex(ValueError, "threads"):
            _execution.check_simulate(Execution("native", threads=4))

    def test_public_aliases(self):
        self.assertEqual(typing.get_args(velta.Backend), ("native", "numpy"))
        self.assertEqual(typing.get_args(velta.Device), ("cpu", "cuda", "metal"))
        self.assertEqual(typing.get_args(velta.Mode), ("exact", "fast"))
        self.assertEqual(
            typing.get_args(velta.Arithmetic), ("float32", "bf16-int8", "bf16-int4")
        )
        for name in velta.__all__:
            self.assertTrue(hasattr(velta, name), name)


class TestProgram(unittest.TestCase):
    def test_numpy_properties(self):
        p = velta.load(program().to_bytes(), backend="numpy")
        self.assertEqual(p.output_dtypes, ("float32",))
        self.assertEqual(p.num_steps, 1)
        self.assertEqual(
            (p.backend, p.device, p.mode, p.threads), ("numpy", "cpu", "exact", None)
        )
        compiled = program()
        self.assertEqual((compiled.backend, compiled.threads), ("numpy", None))
        for name in ("output_dtypes", "num_steps", "backend", "device", "mode"):
            with self.subTest(name=name), self.assertRaises(AttributeError):
                setattr(p, name, None)

    @unittest.skipUnless(_native.available(), "needs libvelta")
    def test_native_properties(self):
        data = program().to_bytes()
        p = velta.load(data, mode="fast", threads=3)
        self.assertEqual(
            (p.backend, p.device, p.mode, p.threads), ("native", "cpu", "fast", 3)
        )
        with patch.dict(os.environ, VELTA_THREADS="5"):
            self.assertEqual(velta.load(data).threads, 5)
        with self.assertRaisesRegex(ValueError, "fast"):
            p.simulate(X)
        np.testing.assert_array_equal(velta.load(data).simulate(X), p.run_numpy(X))
        # Fast mode on a float32 file is a native request, not a NumPy fallback.
        f32 = velta.load(program("float32").to_bytes(), mode="fast")
        self.assertEqual((f32.backend, f32.mode), ("native", "fast"))

    def test_gpu_never_falls_back(self):
        data = program("float32").to_bytes()
        with (
            patch.object(_native, "available", return_value=False),
            patch.object(_native, "_lib", side_effect=RuntimeError("no libvelta")),
            self.assertRaisesRegex(RuntimeError, "no libvelta"),
        ):
            velta.load(data, device="cuda")

    def test_input_errors_name_the_input(self):
        p = program("float32").with_metadata(input_names=("observation.state",))
        with self.assertRaisesRegex(
            ValueError, r"input shape \(1, 3\) for input 0 \('observation.state'\)"
        ):
            p(X[:, :2])
        with self.assertRaisesRegex(
            ValueError, r"float32 dtype for input 0 \('observation.state'\)"
        ):
            p(X.astype("f8"))
        with self.assertRaisesRegex(ValueError, r"for input 0, got"):
            program("float32").run_numpy(X[:, :1])
        if _native.available():
            with self.assertRaisesRegex(ValueError, r"input 0 \('observation"):
                p.run_native(X.astype("f8"))
            with self.assertRaisesRegex(TypeError, r"input 0 \('observation"):
                p.run_native([[1.0, 2.0, 3.0]])

    def test_atomic_save(self):
        first, second = program("float32"), program("bf16-int8")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "model.velta"
            old = os.umask(0o027)
            try:
                first.save(path)
            finally:
                os.umask(old)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o640)
            loaded = velta.load_file(path, backend="numpy")
            self.assertIsInstance(loaded._backing, mmap.mmap)
            expected = loaded(X)
            with self.assertRaises(FileExistsError) as error:
                second.save(path)
            self.assertIn(str(path), str(error.exception))
            inode = path.stat().st_ino
            second.save(path, overwrite=True)
            # The new bytes arrive by rename; the mapped program keeps the old file.
            self.assertNotEqual(path.stat().st_ino, inode)
            self.assertEqual(path.read_bytes(), second.to_bytes())
            np.testing.assert_array_equal(loaded(X), expected)
            self.assertEqual(loaded.to_bytes(), first.to_bytes())
            # Overwriting a private file preserves restrictive permissions.
            os.chmod(path, 0o600)
            old = os.umask(0o022)
            try:
                first.save(path, overwrite=True)
            finally:
                os.umask(old)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), [path.name])

    def test_save_to_device_file(self):
        if not Path(os.devnull).exists():
            self.skipTest("needs a null device")
        with self.assertRaises(FileExistsError):
            program().save(os.devnull)
        program().save(os.devnull, overwrite=True)
        self.assertTrue(stat.S_ISCHR(os.stat(os.devnull).st_mode))


if __name__ == "__main__":
    unittest.main()
