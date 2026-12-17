import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import velta
from velta import _core, _native
from velta.__main__ import main
from velta._layers import Input, Update


class TestCLI(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "test.velta"
        self.inputs = self.path.with_suffix(".npz")
        self.program = _core.build(
            [("write", Update(1), (0, 1, 2)), ("check", "le", (3, 2))],
            (Input("float32", (1, 3)), Input("int32", (1,)), Input("float32", (1, 1))),
            "float32",
            np.asarray,
            np.asarray,
            output=(4, 3),
        )
        self.path.write_bytes(self.program.to_bytes())

    def cli(self, command, *args):
        with redirect_stdout(StringIO()) as output:
            main([command, str(self.path), *map(str, args)])
        return output.getvalue()

    def test_doctor(self):
        with (
            patch.dict(os.environ, VELTA_NO_KERNELS="1"),
            redirect_stdout(StringIO()) as out,
        ):
            main(["doctor"])
        if _native.available():
            self.assertIn("CPU kernels: portable reference", out.getvalue())
        for label in (
            "Velta",
            "Python",
            "NumPy",
            "Platform",
            "libvelta",
            "CPU",
            "CUDA plugin",
            "CUDA GPU",
            "Metal plugin",
            "Metal GPU",
            "Usable devices",
            "torch",
            "tinygrad",
            "lerobot",
            "velta-run",
        ):
            self.assertIn(label + ":", out.getvalue())
        with (
            patch.object(_native, "_lib", side_effect=RuntimeError("missing")),
            patch("velta.__main__.subprocess.run", side_effect=OSError),
            redirect_stdout(StringIO()) as out,
        ):
            main(["doctor"])
        self.assertIn("libvelta: unavailable", out.getvalue())
        self.assertIn("CUDA GPU: unavailable", out.getvalue())
        self.assertIn("CPU: NumPy reference only", out.getvalue())
        self.assertIn("Usable devices: none", out.getvalue())

    @unittest.skipUnless(_native.available(), "needs libvelta")
    def test_doctor_versions(self):
        lib = _native._lib()
        with redirect_stdout(StringIO()) as out:
            main(["doctor"])
        report = out.getvalue()
        self.assertIn(
            f"libvelta: {lib.velta_version().decode()} "
            f"(format v{lib.velta_format_version()})",
            report,
        )
        self.assertRegex(report, r"Usable devices: cpu")
        self.assertIn("plugin = library file found on disk", report)

    def test_bench(self):
        flags = ("--samples", 3, "--warmup", 0)
        report = self.cli("bench", *flags, "--backend", "numpy")
        for field in (
            "backend: numpy",
            "device: cpu",
            "samples: 3",
            "warmup: 0",
            "MiB",
            "2 steps, 0 MACs",
            "cold-load ms",
            "median ms",
            "p95 ms",
            "p99 ms",
            "Hz",
            "peak RSS MiB",
        ):
            self.assertIn(field, report)
        hashes = report.splitlines()[-2:]
        for i, line in enumerate(hashes):
            self.assertRegex(line, rf"^output {i} SHA-256: [a-f0-9]{{64}}$")
        if _native.available():
            for mode in ("exact", "fast"):
                native = self.cli(
                    "bench",
                    *flags,
                    "--backend",
                    "native",
                    "--threads",
                    2,
                    "--mode",
                    mode,
                )
                self.assertIn(
                    f"backend: native | device: cpu | mode: {mode} | threads: 2", native
                )
                self.assertEqual(native.splitlines()[-2:], hashes)

    def test_bench_indices(self):
        program = _core.build(
            [("write", Update(1), (0, 1, 0))],
            (Input("float32", (1, 3)), Input("int32", (3,))),
            "float32",
            np.asarray,
            np.asarray,
        )
        program.save(self.path, overwrite=True)
        report = self.cli("bench", "--samples", 1)
        x = np.random.default_rng(0).standard_normal((1, 3), dtype=np.float32)
        self.assertIn(sha256(x.tobytes()).hexdigest(), report)

    def test_run_overwrite(self):
        np.savez(
            self.inputs,
            np.zeros((1, 3), "f4"),
            np.array([1], "i4"),
            np.ones((1, 1), "f4"),
        )
        output = self.path.parent / "out.npz"
        output.write_bytes(b"keep")
        args = ("run", self.inputs, "-o", output)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.cli(*args)
        self.assertEqual(output.read_bytes(), b"keep")
        if _native.available():
            with patch.object(_native, "run", wraps=_native.run) as spy:
                self.cli(
                    *args,
                    "--mode",
                    "fast",
                    "--threads",
                    2,
                    "--backend",
                    "native",
                    "--overwrite",
                )
            self.assertEqual(spy.call_args.args[2:], ("fast", 2, "cpu"))
            with np.load(output) as archive:
                np.testing.assert_array_equal(archive["arr_1"], [[0, 1, 0]])

    def test_info_names_and_metadata(self):
        self.program.with_metadata(
            {"schema": "velta.lerobot.v1", "chunk_size": 3},
            input_names=("cache", "index", "limit"),
            output_names=(None, "values"),
        ).save(self.path, overwrite=True)
        report = self.cli("info")
        self.assertIn("input 0: float32 (1, 3) 'cache'", report)
        self.assertIn("input 1: int32 (1,) 'index'", report)
        self.assertIn("output 0: bool (1, 3)\n", report)
        self.assertIn("output 1: float32 (1, 3) 'values'", report)
        self.assertIn('metadata: {\n    "schema": "velta.lerobot.v1",', report)
        self.assertIn('"chunk_size": 3', report)

    def test_execution_option_errors(self):
        np.savez(
            self.inputs,
            np.zeros((1, 3), "f4"),
            np.array([1], "i4"),
            np.ones((1, 1), "f4"),
        )
        out = self.path.parent / "never.npz"
        for args, message in (
            (("run", self.inputs, "-o", out, "--simulate", "--mode", "fast"), "fast"),
            (("run", self.inputs, "-o", out, "--simulate", "--device", "cuda"), "cuda"),
            (("bench", "--backend", "numpy", "--mode", "fast"), "fast"),
            (("bench", "--backend", "numpy", "--threads", 2), "threads"),
            (("bench", "--backend", "numpy", "--device", "metal"), "METAL"),
        ):
            with (
                self.subTest(args=args),
                redirect_stderr(StringIO()) as err,
                self.assertRaises(SystemExit),
            ):
                self.cli(*args)
            self.assertIn(message, err.getvalue())
        self.assertFalse(out.exists())

    def test_info(self):
        report = self.cli("info")
        self.assertIn("input 1: int32 (1,)", report)
        self.assertIn("output 0: bool (1, 3)", report)
        self.assertIn("output 1: float32 (1, 3)", report)
        self.assertIn("{1: 0}", report)
        self.assertIn("2 steps, 0 MACs", report)
        self.assertIn("parameters: 0 bytes (0.00 MiB)", report)
        self.assertIn(f"arena: {self.program.arena_bytes} bytes", report)
        self.assertIn("metadata: none", report)

    def test_run(self):
        np.savez(
            self.inputs,
            arr_2=np.array([[2]], "f4"),
            arr_1=np.array([1], "i4"),
            arr_0=np.array([[1, 0, 3]], "f4"),
        )
        for flags in ([], ["--simulate"]):
            path = self.path.parent / f"out{len(flags)}.npz"
            report = self.cli("run", self.inputs, "-o", path, *flags)
            with np.load(path) as outputs:
                np.testing.assert_array_equal(outputs["arr_0"], [[True, True, False]])
                np.testing.assert_array_equal(outputs["arr_1"], [[1, 2, 3]])
                digest = sha256(outputs["arr_1"].tobytes()).hexdigest()[:12]
                self.assertIn(f"output 1: float32 (1, 3) sha256={digest}", report)

    def test_errors(self):
        def error(message, *args):
            with (
                redirect_stderr(StringIO()) as stderr,
                self.assertRaises(SystemExit) as exit,
            ):
                self.cli(*args)
            self.assertNotEqual(exit.exception.code, 0)
            self.assertEqual(len(stderr.getvalue().splitlines()), 1)
            self.assertIn(message, stderr.getvalue())

        error("--samples", "bench", "--samples", 0)
        error("--warmup", "bench", "--warmup", -1)
        error("native", "bench", "--device", "cuda", "--backend", "numpy")
        error("No such file", "run", self.inputs)
        np.savez(self.inputs, x=np.zeros(1))
        error("arr_0", "run", self.inputs)
        np.savez(
            self.inputs,
            np.zeros((1, 2), "f4"),
            np.zeros(1, "i4"),
            np.ones((1, 1), "f4"),
        )
        error("Expected input shape", "run", self.inputs)
        self.path.write_bytes(b"VELTA\x01")
        error("version", "info")


try:
    import torch
except ImportError:
    torch = None


if torch is not None:

    class Factory(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(4, 3)
            self.dropout = torch.nn.Dropout()

        def forward(self, x, ids):
            return self.dropout(x + self.embedding(ids))

    instance = Factory()
    linear = torch.nn.Linear(16, 8)

    class Masked(torch.nn.Module):
        def forward(self, q, mask):
            return torch.nn.functional.scaled_dot_product_attention(
                q, q, q, attn_mask=mask
            )

    class Unsupported(torch.nn.Module):
        def forward(self, x):
            return torch.sin(x)


@unittest.skipIf(torch is None, "requires torch")
class TestCompileCLI(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.velta"

    def build(self, name, *args):
        with redirect_stdout(StringIO()) as output:
            main(["compile", f"{__name__}:{name}", *args, "-o", str(self.path)])
        return output.getvalue()

    def test_instance(self):
        report = self.build(
            "instance",
            "--input",
            "1,2,3",
            "--input",
            "1,2:int64",
            "--arithmetic",
            "bf16-int8",
        )
        with redirect_stdout(StringIO()) as summary:
            main(["info", str(self.path)])
        self.assertIn("arithmetic: bf16-int8", report)
        self.assertIn("input 1: int32 (1, 2)", report)
        self.assertTrue(report.startswith(summary.getvalue()))

    def test_bool_input(self):
        report = self.build("Masked", "--input", "1,1,4,8", "--input", "1,4:bool")
        self.assertIn("input 1: bool (1, 4)", report)
        q = np.random.default_rng(0).standard_normal((1, 1, 4, 8), dtype=np.float32)
        mask = np.array([[True, False, True, True]])
        expected = Masked()(torch.from_numpy(q), torch.from_numpy(mask))
        actual = velta.load_file(self.path)(q, mask)
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-5, atol=1e-6)

    def test_factory(self):
        path = self.path.with_suffix(".npz")
        np.savez(path, arr_1=np.zeros((1, 2), "i4"), arr_0=np.ones((1, 2, 3), "f4"))
        self.assertIn(
            "output 0: float32 (1, 2, 3)", self.build("Factory", "--inputs", str(path))
        )

    def test_calibration(self):
        path = self.path.with_suffix(".npz")
        x = np.random.default_rng(1).standard_normal((32, 1, 16), dtype=np.float32)
        np.savez(path, x * np.linspace(0.1, 10, 16, dtype=np.float32))
        args = "linear", "--input", "1,16", "--arithmetic", "bf16-int8"
        self.build(*args)
        rtn = self.path.read_bytes()
        self.path.unlink()
        self.build(*args, "--calibration", str(path))
        self.assertNotEqual(self.path.read_bytes(), rtn)
        self.path.unlink()
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.build("linear", "--input", "1,16", "--calibration", str(path))
        # Unequal sample counts are rejected, never truncated.
        two = self.path.with_name("two.npz")
        y = np.zeros((3, 1, 2, 3), "f4")
        ids = np.zeros((2, 1, 2), "i4")
        np.savez(two, y, ids)
        with redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            self.build(
                "Factory",
                "--input",
                "1,2,3",
                "--input",
                "1,2:int32",
                "--arithmetic",
                "bf16-int8",
                "--calibration",
                str(two),
            )
        self.assertIn("equal, nonzero sample counts", err.getvalue())
        self.assertIn("got 3, 2", err.getvalue())
        self.assertFalse(self.path.exists())

    def test_errors(self):
        def error(message, model, *args):
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                main(
                    ["compile", model, "--input", "1,2,3", *args, "-o", str(self.path)]
                )
            self.assertEqual(len(stderr.getvalue().splitlines()), 1)
            self.assertIn(message, stderr.getvalue())

        error("MODULE:ATTR", "bad")
        error("sin", f"{__name__}:Unsupported")
        self.assertFalse(self.path.exists())
        self.path.write_bytes(b"keep")
        error("File exists", f"{__name__}:Factory", "--input", "1,2:int32")
        self.assertEqual(self.path.read_bytes(), b"keep")
