"""Run the C++ control loop with a model built using only NumPy."""

import shutil
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from bench._gate import build
from velta import _layers as ops


@unittest.skipUnless(shutil.which("c++") and shutil.which("make"), "needs c++ and make")
class TestCpp(unittest.TestCase):
    def test_control_loop(self):
        examples = Path(__file__).resolve().parents[1] / "examples"
        subprocess.run(
            ["make", "-C", examples, "cpp_minimal"], check=True, capture_output=True
        )
        x = np.zeros((1, 3), "f4")
        ids = np.arange(3, dtype="i4")
        linear = ops.Projection(np.ones((1, 3), "f4"), np.array([1.25], "f4"))
        p = build(
            "bf16-int8", (x, ids), [(ops.Update(1), (0, 1, 0)), (linear, (2,))], (1, 3)
        )
        expected = p.run_numpy(x, ids)[1].item()
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.velta"
            model.write_bytes(p.to_bytes())
            for mode in ("exact", "fast"):
                with self.subTest(mode=mode):
                    args = [examples / "cpp_minimal", model, "--mode", mode]
                    args += ["--device", "cpu", "--threads", "2", "--samples", "5"]
                    output = subprocess.check_output(args, cwd=tmp, text=True)
                    mean, maximum, first = output.splitlines()
                    mean_ms = float(mean.removeprefix("mean ms "))
                    self.assertGreaterEqual(mean_ms, 0)
                    self.assertGreaterEqual(
                        float(maximum.removeprefix("max ms ")), mean_ms
                    )
                    self.assertEqual(
                        float(first.removeprefix("first float ")), expected
                    )
