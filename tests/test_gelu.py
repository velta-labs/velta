import unittest
from collections import OrderedDict
from functools import partial
from importlib.util import find_spec

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    from torch import nn

has_tinygrad = find_spec("tinygrad") is not None
if has_tinygrad:
    from tinygrad import Tensor

X = np.array([[-20, -2.5, -0.75, 0, 0.25, 1.5, 2.25, 18]], dtype=np.float32)


class TestGelu(unittest.TestCase):
    def check(self, model, wrap, eager):
        program = velta.compile(model, (wrap(X),))
        self.assertEqual((program.macs, program.parameter_bytes), (0, 0))
        for sample in (X, -X):
            x = wrap(sample)
            y = program(x)
            self.assertEqual((type(y), y.device, y.dtype), (type(x), x.device, x.dtype))
            values = y.numpy()
            np.testing.assert_allclose(values, eager(x).numpy(), rtol=1e-6, atol=1e-6)
            self.assertEqual(values.tobytes(), program.run_numpy(sample).tobytes())

    @unittest.skipUnless(has_torch, "Install the torch extra")
    def test_torch(self):
        model = nn.Sequential(nn.GELU(approximate="tanh"))
        self.check(model, torch.from_numpy, model)

    @unittest.skipUnless(has_torch, "Install the torch extra")
    def test_float32_tails(self):
        limit = torch.finfo(torch.float32).max
        x = torch.tensor([[-limit, limit, -torch.inf, torch.inf, torch.nan]])
        model = nn.Sequential(nn.GELU(approximate="tanh"))
        program = velta.compile(model, (x,))
        with np.errstate(over="raise", invalid="ignore"):
            torch.testing.assert_close(program(x), model(x), equal_nan=True)

    @unittest.skipUnless(has_torch, "Install the torch extra")
    def test_rejects_other_gelu_definitions(self):
        class Custom(nn.GELU):
            pass

        for op in (nn.GELU(approximate="invalid"), Custom(approximate="tanh")):
            model = nn.Sequential(OrderedDict(head=nn.Sequential(nn.ReLU(), op)))
            with self.assertRaisesRegex(
                NotImplementedError, rf"head\.1.*{type(op).__name__}"
            ):
                velta.compile(model, (torch.from_numpy(X),))

    @unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
    def test_tinygrad(self):
        self.check([Tensor.gelu], partial(Tensor, device="CPU"), Tensor.gelu)

    @unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
    def test_rejects_invalid_partial_gelu(self):
        layers = [Tensor.relu, partial(Tensor.gelu, approximate="fast")]
        with self.assertRaisesRegex(NotImplementedError, "Tensor.gelu"):
            velta.compile(layers, (Tensor(X, device="CPU"),))

    @unittest.skipUnless(has_torch and has_tinygrad, "Install torch and tinygrad")
    def test_bit_agreement(self):
        model = nn.Sequential(nn.GELU(approximate="tanh"))
        for mode in ("float32", "bf16-int8"):
            pt = velta.compile(model, (torch.from_numpy(X),), arithmetic=mode)
            tg = velta.compile(
                [Tensor.gelu], (Tensor(X, device="CPU"),), arithmetic=mode
            )
            self.assertEqual(pt.run_numpy(X).tobytes(), tg.run_numpy(X).tobytes())
