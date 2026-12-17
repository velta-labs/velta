import unittest
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Install the torch extra")

import numpy as np
import torch
from torch import nn

import velta
from examples.linear import make_model


class TestRunNumpy(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.t = torch.tensor([[2.0, -1.0, 1.0]])
        self.x = self.t.numpy()

    def test_matches_torch_and_isolates_storage(self):
        view = np.array([[1.0, -1.0, 2.0]], dtype=np.float32)[:, ::-1]
        view.setflags(write=False)
        for model in (self.model, nn.Sequential()):
            for arithmetic in ("float32", "bf16-int8"):
                program = velta.compile(model, (self.t,), arithmetic=arithmetic)
                expected = program(self.t).numpy()
                first = program.run_numpy(self.x)
                second = program.run_numpy(view)
                for out in (first, second):
                    self.assertIs(type(out), np.ndarray)
                    self.assertEqual(out.dtype, np.float32)
                    self.assertTrue(out.flags.writeable)
                    np.testing.assert_array_equal(out, expected)
                first.fill(-9.0)
                np.testing.assert_array_equal(self.x, view)
                np.testing.assert_array_equal(second, expected)

    def test_rejects_invalid_inputs_and_keeps_call_torch_only(self):
        program = velta.compile(self.model, (self.t,))
        x = self.x
        swapped = x.astype(x.dtype.newbyteorder())
        bad_shapes = (x[0], x[:, :2], x[:, None, :], np.broadcast_to(x, (2, 3)))
        bad_dtypes = (x.astype(np.float64), x.astype(np.int32), swapped)
        for bad in bad_shapes + bad_dtypes:
            self.assertRaises(ValueError, program.run_numpy, bad)
        for bad in (self.t, x.tolist(), np.ma.array(x)):
            self.assertRaises(TypeError, program.run_numpy, bad)
        self.assertRaises(TypeError, program, x)
