import unittest
from collections import OrderedDict
from functools import partial
from importlib.util import find_spec

import numpy as np

import velta
from velta._layers import Reshape

WEIGHT = np.arange(-18, 18, dtype=np.float32).reshape(3, 2, 2, 3) / 32
BIAS = np.array([1, -3, 0.1], dtype=np.float32)
HEAD = np.arange(24, dtype=np.float32).reshape(2, 12) / 32
IMAGE = np.zeros((1, 2, 3, 5), dtype=np.float32)


class TestPlan(unittest.TestCase):
    def check_plan(self, model, x, paths):
        for mode in ("float32", "bf16-int8"):
            program = velta.compile(model, (x,), arithmetic=mode)
            plan = program._plan
            self.assertIsInstance(plan, tuple)
            self.assertEqual([s.path for s in plan], paths)
            conv, relu, flat, head, tanh = plan
            self.assertEqual(
                (relu.op, flat.op, tanh.op), ("relu", Reshape((1, -1)), "tanh")
            )
            shapes = [IMAGE.shape, (1, 3, 2, 2), (1, 3, 2, 2), (1, 12), (1, 2), (1, 2)]
            self.assertEqual(program.input_shape, shapes[0])
            self.assertEqual(program.output_shape, shapes[-1])
            self.assertEqual([s.input_shape for s in plan], shapes[:-1])
            self.assertEqual([s.output_shape for s in plan], shapes[1:])
            self.assertEqual(
                [s.matrix for s in plan], [(4, 12, 3), None, None, (1, 12, 2), None]
            )
            self.assertEqual(conv.op.stride, (1, 2))
            if mode == "float32":
                self.assertTrue(conv.op.weight.flags.c_contiguous)
                self.assertTrue(head.op.weight.flags.c_contiguous)
            self.assertIsNone(head.op.stride)
            self.assertIsNone(head.op.bias)
            with self.assertRaises(AttributeError):
                conv.path = "other"
            for actual, expected in (
                (conv.op.weight, WEIGHT),
                (conv.op.bias, BIAS),
                (head.op.weight, HEAD),
            ):
                if mode == "bf16-int8" and expected.ndim > 1:
                    rows = expected.reshape(len(expected), -1)
                    scale = abs(rows).max(axis=1) / np.float32(127)
                    np.testing.assert_array_equal(actual.scale, scale)
                    self.assertFalse(actual.scale.flags.writeable)
                    actual = actual.codes
                    self.assertTrue(actual.flags.c_contiguous)
                    expected = (
                        np.rint(rows / scale[:, None])
                        .reshape(expected.shape)
                        .astype(np.int8)
                    )
                self.assertFalse(actual.flags.writeable)
                self.assertEqual(actual.dtype, expected.dtype)
                np.testing.assert_array_equal(actual, expected)

            # Four patches still fit the head, now in a single column.
            other = x.reshape(1, 2, 5, 3)
            shared = program.with_shape(other.shape)
            separate = velta.compile(model, (other,), arithmetic=mode)
            self.assertEqual(shared._plan[0].output_shape, (1, 3, 4, 1))
            self.assertIs(shared._plan[0].op.weight, conv.op.weight)
            self.assertIs(shared._plan[0].op.bias, conv.op.bias)
            self.assertIs(shared._plan[3].op.weight, head.op.weight)
            image = np.arange(-15, 15, dtype=np.float32).reshape(other.shape)
            self.assertEqual(
                shared.run_numpy(image).tobytes(), separate.run_numpy(image).tobytes()
            )
            with self.assertRaisesRegex(ValueError, f"layer {paths[3]} .*expects 12"):
                program.with_shape((1, 2, 4, 5))

    @unittest.skipUnless(find_spec("torch"), "Install the torch extra")
    def test_named_blocks(self):
        import torch
        from torch import nn

        conv = nn.Conv2d(2, 3, (2, 3), stride=(1, 2)).requires_grad_(False)
        head = nn.Linear(12, 2, bias=False).requires_grad_(False)
        conv.weight.copy_(torch.from_numpy(WEIGHT))
        conv.bias.copy_(torch.from_numpy(BIAS))
        head.weight.copy_(torch.from_numpy(HEAD))
        body = nn.Sequential(conv, nn.ReLU(), nn.Flatten())
        model = nn.Sequential(OrderedDict(body=body, head=head, out=nn.Tanh()))
        paths = ["body.0", "body.1", "body.2", "head", "out"]
        self.check_plan(model, torch.from_numpy(IMAGE), paths)

    @unittest.skipUnless(find_spec("tinygrad"), "Install the tinygrad extra")
    def test_layer_list(self):
        from tinygrad import Tensor, nn

        conv = nn.Conv2d(2, 3, (2, 3), stride=[1, 2])
        head = nn.Linear(12, 2, bias=False)
        conv.weight = Tensor(WEIGHT, device="CPU")
        conv.bias = Tensor(BIAS, device="CPU")
        head.weight = Tensor(HEAD, device="CPU")
        layers = [
            conv,
            Tensor.relu,
            partial(Tensor.flatten, start_dim=1),
            head,
            Tensor.tanh,
        ]
        self.check_plan(layers, Tensor(IMAGE, device="CPU"), ["0", "1", "2", "3", "4"])
