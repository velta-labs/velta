"""The correctness and speed gates must work in a NumPy-only environment."""

import json
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from bench import bench, fuzz, report
from bench._gate import check


class TestFuzzGate(unittest.TestCase):
    def test_quick(self):
        result = subprocess.check_output(
            [sys.executable, "-m", "bench.fuzz", "--quick"], text=True
        )
        self.assertIn("PASS", result)

    def test_bad_backend(self):
        def broken(program, *xs):
            y = program.run_numpy(*xs)
            y.view(np.uint32).flat[0] ^= 1
            return y

        with patch("bench.fuzz.backend", return_value=broken):
            with self.assertRaisesRegex(
                AssertionError, r"seed=7 .*relu .*at .*0x80000000, got 0x80000001"
            ):
                fuzz.run(7, 1, "exact", "broken")

    def test_bit_mismatch(self):
        for dtype in (np.uint16, np.uint32):
            a = np.array([1, 0], dtype)
            b = np.array([1, 1 << (8 * a.itemsize - 1)], dtype)
            if dtype == np.uint32:
                a, b = a.view(np.float32), b.view(np.float32)
            with self.assertRaisesRegex(
                AssertionError, r"at \(1,\) expected 0x0+, got 0x80+"
            ):
                check(a, b, "signed zero")

    def test_bench(self):
        cmd = [
            sys.executable,
            "-m",
            "bench.bench",
            "--suite",
            "quick",
            "--samples",
            "2",
        ]
        with TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp) / "run.json"
            output = subprocess.check_output([*cmd, "--save", path], text=True)
            self.assertIn("speedup", output)
            data = json.loads(path.read_text())
            row = data["synthetic"]["decode/linear"]["Velta-i8-run_numpy"]["1"]
            self.assertGreater(row["median_ms"], 0)
            self.assertGreaterEqual(row["p99_ms"], row["median_ms"])
            self.assertGreater(row["peak_rss_mib"], 0)
            identity = row["identity"]
            self.assertEqual(identity["backend"], "run_numpy")
            self.assertEqual(identity["device"], "cpu")
            self.assertEqual(identity["mode"], "exact")
            self.assertEqual(identity["arithmetic"], "bf16-int8")
            self.assertEqual(identity["threads"], 1)
            self.assertEqual(identity["samples"], 2)
            self.assertTrue(identity["cpu_features"])
            for option in (["--backend", "simulate"], ["--samples", "1"]):
                incompatible = subprocess.run(
                    [*cmd, "--compare", path, *option],
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(incompatible.returncode, 0)
                self.assertIn("incompatible baseline", incompatible.stderr)
            # A near-zero baseline forces a regression regardless of CPU speed.
            row["median_ms"] = 1e-12
            path.write_text(json.dumps(data))
            result = subprocess.run(
                [*cmd, "--compare", path, "--fail-on-regression"],
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("threshold exceeded", result.stderr)

    def test_model_engine(self):
        with TemporaryDirectory(dir=".") as tmp:
            data = Path(tmp)
            (data / "act0.bf").write_bytes(bytes(1024**2))
            with (
                patch("bench._workloads.MODELS", {"ACT": ("act", "")}),
                patch(
                    "bench.bench.subprocess.check_output",
                    side_effect=[json.dumps(tmp), "null", '{"median_ms": 1}'],
                ),
            ):
                rows = list(
                    bench.results(
                        "models",
                        [1],
                        "velta._native:run_cuda_fast",
                        10,
                        "fast",
                        "Velta-i8",
                    )
                )
        self.assertEqual(
            rows, [("ACT", "Velta-i8-cuda-fast", "1", 1, {"median_ms": 1})]
        )

    def test_report(self):
        result = subprocess.check_output(
            [sys.executable, "-m", "bench.report"], text=True
        )
        self.assertIn(
            "| ACT | PyTorch | 197 | 291 | 87.1 | 55.9 | 1,136 | 1.00× |", result
        )
        self.assertIn("| SmolVLA | vla.cpp |", result)
        self.assertIn("| ACT | Velta BF16/INT8 (fast) |", result)
        self.assertIn("| ACT | Velta CUDA (exact) |", result)
        self.assertIn("| ACT | Velta CUDA (fast) |", result)
        base = json.loads(report.BASELINE.read_text())["synthetic"]["decode/linear"]
        row = dict(base["Velta-i8"]["8"])
        row["median_ms"] /= 2
        with TemporaryDirectory(dir=".") as tmp:
            path = Path(tmp) / "run.json"
            path.write_text(
                json.dumps({"synthetic": {"decode/linear": {"Velta-i8": {"8": row}}}})
            )
            out_plain = StringIO()
            with redirect_stdout(out_plain):
                report.main([str(path), "--versus", "ORT"])
            out = StringIO()
            with redirect_stdout(out):
                report.main(
                    [str(path), "--versus", "ORT", "--compare", str(report.BASELINE)]
                )
        self.assertNotIn("vs baseline", out_plain.getvalue())
        self.assertIn(
            f"| decode/linear | Velta BF16/INT8 | {report.number(row['median_ms'])} | "
            f"{report.number(row['peak_rss_mib'], 1)} | 2.00× |",
            out.getvalue(),
        )

    def test_cuda_report_uses_host_thread(self):
        models = {
            "ACT": {
                "Torch": {"1": {"median_ms": 12}, "8": {"median_ms": 4}},
                "Velta-i8-cuda": {"1": {"median_ms": 2, "peak_rss_mib": 30}},
            }
        }
        result = report.report({"models": models})
        self.assertIn("vs PyTorch (8T)", result)
        self.assertIn("| ACT | Velta CUDA (exact) | 2.00 | – | 30.0 | 2.00× |", result)
        self.assertIn("30.0 | 6.00× |", report.report({"models": models}, threads=1))
