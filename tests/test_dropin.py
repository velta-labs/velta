"""Exercise the LeRobot-style loop on serialized policies built with NumPy."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from bench._gate import build
from examples.lerobot_dropin import main
from velta.lerobot import VeltaPolicy
from velta import _layers as ops


class TestDropin(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "policy.velta"
        self.frames = np.arange(4, dtype="f4").reshape(1, 2, 2)
        self.state = np.array([[10, 20]], dtype="f4")
        self.obs = (self.frames, self.state)
        build("float32", self.obs, [("add", (0, 1))]).save(self.path)

    def test_queue_refill_and_reset(self):
        policy = VeltaPolicy(self.path, threads=1)
        changed = (self.frames, -self.state)
        np.testing.assert_array_equal(policy.select_action(self.obs), [[10, 21]])
        np.testing.assert_array_equal(
            policy.predict_action_chunk(*changed), self.frames - self.state
        )
        np.testing.assert_array_equal(policy.select_action(changed), [[12, 23]])
        np.testing.assert_array_equal(policy.select_action(changed), [[-10, -19]])
        policy.reset()
        np.testing.assert_array_equal(policy.select_action(self.obs), [[10, 21]])

    def test_single_action(self):
        build("float32", (self.state,), [("relu", (0,))]).save(
            self.path, overwrite=True
        )
        policy = VeltaPolicy(self.path)
        self.assertEqual(policy.predict_action_chunk(self.state).shape, (1, 1, 2))
        np.testing.assert_array_equal(policy.select_action((self.state,)), self.state)
        np.testing.assert_array_equal(policy.select_action((-self.state,)), [[0, 0]])

    def test_rejects_non_action_output(self):
        image = np.zeros((1, 3, 4, 4), dtype="f4")
        build("float32", (image,), [("relu", (0,))]).save(self.path, overwrite=True)
        with self.assertRaisesRegex(ValueError, "Expected actions"):
            VeltaPolicy(self.path)

    def test_demo(self):
        ids = np.array([[0, 1]], dtype="i4")
        layers = [(ops.Param(self.frames[0]), ()), ("gather", (1, 0))]
        build("float32", (ids,), layers).save(self.path, overwrite=True)
        with redirect_stdout(StringIO()) as out:
            main([str(self.path), "--steps", "5", "--mode", "exact"])
        self.assertIn("ticks 5 | median", out.getvalue())
        self.assertIn("p95", out.getvalue())
        self.assertIn("chunks 3 | ticks per chunk 2", out.getvalue())
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main([str(self.path), "--steps", "0"])
