import unittest
from collections import OrderedDict
from importlib.util import find_spec

if find_spec("torch") is None:
    raise unittest.SkipTest("Install the torch extra")

import numpy as np
import torch
from torch import nn

import velta
from tests.test_bf16_reference import bf16_arr, ref_conv2d, ref_linear


class TestConv2d(unittest.TestCase):
    def test_pointwise_mixes_channels_and_freezes_parameters(self):
        x = torch.tensor(
            [[[[1.0, -0.5, 0.25], [2.0, 0.5, -1.5]], [[-1, 1.5, 0.75], [0, -2, 1.25]]]]
        )
        expected = torch.tensor(
            [
                [[1.75, 0, 0.125], [2.25, 1.75, 0]],
                [[0, 2, 0.5], [0, 0, 2.125]],
                [[0, 0, 0.25], [3, 0, 0]],
            ]
        ).unsqueeze(0)
        layer = nn.Conv2d(2, 3, 1, padding="same").requires_grad_(False)
        layer.weight[:, :, 0, 0].copy_(torch.tensor([[1, -0.5], [-0.5, 1.5], [2, 1]]))
        layer.bias.copy_(torch.tensor([0.25, -0.5, -1]))
        model = nn.Sequential(layer, nn.ReLU())
        torch.testing.assert_close(model(x), expected, rtol=0, atol=0)
        fresh = model(-x)
        programs = [
            velta.compile(model, (x,), arithmetic=m) for m in ("float32", "bf16-int8")
        ]

        def compact(image):
            result = ref_conv2d(image.numpy(), layer.weight.numpy(), layer.bias.numpy())
            return torch.from_numpy(np.maximum(bf16_arr(result), 0))

        rounded, rounded_fresh = compact(x), compact(-x)
        layer.weight.zero_()
        layer.bias.zero_()
        for program, size, expected, fresh in (
            (programs[0], 36, expected, fresh),
            (programs[1], 30, rounded, rounded_fresh),
        ):
            self.assertEqual((program.macs, program.parameter_bytes), (36, size))
            torch.testing.assert_close(program(x), expected, rtol=0, atol=0)
            np.testing.assert_array_equal(program.run_numpy(-x.numpy()), fresh.numpy())

    def test_mixed_axes(self):
        # Conv2d changes the channel count. Linear changes the image width.
        x = (torch.arange(24).reshape(1, 2, 3, 4) - 12) / 16
        model = nn.Sequential(
            nn.Conv2d(2, 5, 1, bias=False),
            nn.Linear(4, 2, bias=False),
            nn.Conv2d(5, 4, 1, bias=False),
        ).requires_grad_(False)
        for weight in model.parameters():
            weight.copy_((torch.arange(weight.numel()).reshape_as(weight) % 5 - 2) / 4)
        for mode, size in (("float32", 152), ("bf16-int8", 82)):
            program = velta.compile(model, (x,), arithmetic=mode)
            self.assertEqual((program.macs, program.parameter_bytes), (360, size))
            if mode == "float32":
                torch.testing.assert_close(program(x), model(x), rtol=0, atol=0)
            else:
                a, b, c = (w.numpy() for w in model.parameters())
                y = ref_linear(ref_conv2d(x.numpy(), a), b)
                np.testing.assert_array_equal(program(x).numpy(), ref_conv2d(y, c))

    def test_complete_patches_only(self):
        x = torch.arange(70).reshape(1, 2, 5, 7) / 16
        patch = (2, 3)
        layer = nn.Conv2d(2, 1, patch, stride=patch, padding="valid", bias=False)
        layer.requires_grad_(False)
        layer.weight.copy_(torch.arange(-6, 6).reshape_as(layer.weight) / 8)
        model = nn.Sequential(layer)
        for mode, size in (("float32", 48), ("bf16-int8", 16)):
            program = velta.compile(model, (x,), arithmetic=mode)
            self.assertEqual((program.macs, program.parameter_bytes), (48, size))
            other = x.contiguous(memory_format=torch.channels_last)
            expected = (
                model(x).numpy()
                if mode == "float32"
                else ref_conv2d(x.numpy(), layer.weight.numpy(), stride=patch)
            )
            for image in (x, other):
                np.testing.assert_array_equal(program(image).numpy(), expected)

    def test_strided_convolutions(self):
        x = (torch.arange(84).reshape(1, 2, 6, 7) - 42) / 16
        other = x.contiguous(memory_format=torch.channels_last)
        for kernel, stride, pixels in (
            ((3, 4), 2, 4),  # Overlap on both axes, incomplete edges.
            ((6, 5), 1, 3),  # A single output row needs several blocks.
            ((2, 1), (3, 2), 8),  # Skip input positions on both axes.
            ((1, 1), (2, 3), 9),
        ):
            layer = nn.Conv2d(2, 3, kernel, stride=stride).requires_grad_(False)
            weights = 3 * 2 * kernel[0] * kernel[1]
            layer.weight.copy_(
                (torch.arange(weights).reshape_as(layer.weight) % 7 - 3) / 16
            )
            layer.bias.copy_(torch.tensor([-0.25, 0.0, 0.25]))
            model = nn.Sequential(layer)
            rounded = ref_conv2d(
                x.numpy(), layer.weight.numpy(), layer.bias.numpy(), stride=layer.stride
            )
            for mode, size, expected in (
                ("float32", 4 * weights + 12, model(x).numpy()),
                ("bf16-int8", weights + 24, rounded),
            ):
                program = velta.compile(model, (x,), arithmetic=mode)
                self.assertEqual(program.macs, pixels * weights)
                self.assertEqual(program.parameter_bytes, size)
                for image in (x, other):
                    np.testing.assert_array_equal(
                        program.run_numpy(image.numpy()), expected
                    )

    def test_patch_alone_and_in_an_overlapping_grid(self):
        layer = nn.Conv2d(2, 3, 3, bias=False).requires_grad_(False)
        layer.weight.copy_((torch.arange(54).reshape_as(layer.weight) - 26) / 37)
        model = nn.Sequential(layer)
        image = (torch.arange(144).reshape(1, 2, 8, 9) - 72) / 53
        patch = image[:, :, 3:6, 5:8]
        for mode, tol in (("float32", 1e-6), ("bf16-int8", 0)):
            full = velta.compile(model, (image,), arithmetic=mode)
            single = full.with_shape(patch.shape)
            expected = full(image)[:, :, 3:4, 5:6]
            torch.testing.assert_close(single(patch), expected, rtol=tol, atol=tol)

    def test_rejects_unsupported_convolutions(self):
        for layer in (
            nn.Conv2d(2, 2, 1, stride=(1, 0)),
            nn.Conv2d(2, 2, 1, stride=(-1, 1)),
            nn.Conv2d(2, 2, 1, stride=(1, 1, 1)),
            nn.Conv2d(2, 2, 1, padding=1, padding_mode="reflect"),
            nn.Conv2d(2, 2, 1, padding=(0, -1)),
            nn.Conv2d(2, 2, 1, padding=(0, 0, 0, 0)),
            nn.Conv2d(2, 2, 1, dilation=(1, 2)),
        ):
            model = nn.Sequential(OrderedDict(head=nn.Sequential(nn.ReLU(), layer)))
            with self.assertRaisesRegex(NotImplementedError, r"head\.1.*Conv2d"):
                velta.compile(model, (torch.zeros(1, 2, 3, 3),))

    def test_rejects_custom_convolution(self):
        layer = nn.Conv2d(1, 1, 1, bias=False)
        layer._conv_forward = lambda x, weight, bias: -x
        x = torch.ones(1, 1, 2, 2)
        torch.testing.assert_close(layer(x), -x)
        with self.assertRaisesRegex(
            NotImplementedError, "layer 0.*Conv2d.*_conv_forward"
        ):
            velta.compile(nn.Sequential(layer), (x,))

    def test_rejects_invalid_images(self):
        model = nn.Sequential(nn.Conv2d(2, 3, 2, stride=2))
        for shape in (
            (1, 2, 3),
            (1, 2, 1, 2, 3),
            (1, 3, 2, 3),
            (1, 2, 0, 3),
            (1, 2, 3, 1),
        ):
            with (
                self.subTest(shape=shape),
                self.assertRaisesRegex(ValueError, "layer 0"),
            ):
                velta.compile(model, (torch.zeros(shape),))

    def test_zero_padding_and_groups(self):
        x = torch.linspace(-1, 1, 120).reshape(1, 4, 5, 6)
        for padding, groups, stride in [
            (1, 1, 1),
            ((2, 1), 2, 2),
            ("same", 4, 1),
            (1, 4, (1, 2)),
        ]:
            conv = nn.Conv2d(
                4, 8, (2, 4), stride, padding, groups=groups
            ).requires_grad_(False)
            conv.weight.copy_(
                torch.linspace(-0.5, 0.5, conv.weight.numel()).view_as(conv.weight)
            )
            conv.bias.zero_()
            program = velta.compile(nn.Sequential(conv), (x,))
            expected = conv(x)
            torch.testing.assert_close(program(x), expected, atol=1e-6, rtol=1e-6)
            self.assertEqual(program.macs, expected.numel() * 4 // groups * 2 * 4)
            if padding == "same":
                self.assertEqual(program._plan[0].op.padding, (0, 1, 1, 2))

    def test_bf16_depthwise_relu6(self):
        x = torch.tensor([[[[-3.0, 1, 3, 12]], [[5, -1, 7, 0]]]])
        conv = nn.Conv2d(2, 2, (1, 2), padding=(0, 1), groups=2, bias=False)
        conv.weight.detach().copy_(
            torch.tensor([[0.5, 1], [-1, 1.5]]).reshape_as(conv.weight)
        )
        program = velta.compile(
            nn.Sequential(conv, nn.ReLU6()), (x,), arithmetic="bf16-int8"
        )
        expected = ref_conv2d(
            x.numpy(), conv.weight.detach().numpy(), pad=(0, 1), groups=2
        )
        np.testing.assert_array_equal(
            program(x).numpy(), np.clip(bf16_arr(expected), 0, 6)
        )

    def test_fold_batchnorm(self):
        x = torch.linspace(-1, 1, 24).reshape(1, 2, 3, 4)
        for affine in (False, True):
            conv = nn.Conv2d(2, 2, 1, bias=affine)
            bn = nn.BatchNorm2d(2, affine=affine, eps=0.002)
            model = nn.Sequential(nn.Sequential(conv), bn).eval().requires_grad_(False)
            conv.weight.copy_(torch.tensor([0.2, -0.4, 0.7, 0.1]).view_as(conv.weight))
            bn.running_mean.copy_(torch.tensor([0.35, -0.17]))
            bn.running_var.copy_(torch.tensor([0.71, 1.32]))
            if affine:
                conv.bias.copy_(torch.tensor([0.3, 0.1]))
                bn.weight.copy_(torch.tensor([-0.65, 1.3]))
                bn.bias.copy_(torch.tensor([-0.11, 0.22]))
            program = velta.compile(model, (x,))
            torch.testing.assert_close(program(x), model(x), atol=1e-6, rtol=1e-6)
            self.assertEqual([s.path for s in program._plan], ["0.0"])
            scale = (bn.weight.double() if affine else 1) / (
                bn.running_var.double() + bn.eps
            ).sqrt()
            w = conv.weight.double() * scale[:, None, None, None]
            b = (
                (conv.bias.double() if affine else 0) - bn.running_mean.double()
            ) * scale + (bn.bias if affine else 0)
            op = program._plan[0].op
            np.testing.assert_array_equal(op.weight, w.float().numpy())
            np.testing.assert_array_equal(op.bias, b.float().numpy())
            compact = velta.compile(model, (x,), arithmetic="bf16-int8")._plan[0].op
            scale = abs(op.weight).max(axis=(1, 2, 3)) / np.float32(127)
            np.testing.assert_array_equal(compact.weight.scale, scale)
            np.testing.assert_array_equal(
                compact.weight.codes, np.rint(op.weight / scale[:, None, None, None])
            )
            np.testing.assert_array_equal(compact.bias, op.bias)

    def test_shared_weight_batchnorm(self):
        """Convs sharing a weight keep their own bias and geometry through one BN."""

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.a = nn.Conv2d(2, 3, 3, padding=1)
                self.b = nn.Conv2d(2, 3, 3, stride=2)
                self.c = nn.Conv2d(2, 3, 3, bias=False)
                self.b.weight = self.c.weight = self.a.weight
                self.bn = nn.BatchNorm2d(3)

            def forward(self, x):
                return tuple(self.bn(conv(x)) for conv in (self.a, self.b, self.c))

        torch.manual_seed(3)
        model = Model().eval().requires_grad_(False)
        model.bn.running_mean.uniform_(-1, 1)
        model.bn.running_var.uniform_(0.5, 2)
        model.bn.weight.uniform_(-2, 2)
        model.bn.bias.uniform_(-1, 1)
        x = torch.randn(1, 2, 7, 7)
        program = velta.compile(model, (x,))
        for actual, expected in zip(program(x), model(x), strict=True):
            self.assertEqual(actual.shape, expected.shape)
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)
        a, b, c = (step.op for step in program._plan)
        self.assertIs(a.weight, b.weight)
        self.assertIs(a.weight, c.weight)
        self.assertEqual(len({id(a.bias), id(b.bias), id(c.bias)}), 3)
        # One folded 3x2x3x3 weight and three folded biases.
        self.assertEqual(program.parameter_bytes, 4 * (54 + 3 * 3))

    def test_rejects_invalid_batchnorm(self):
        conv = nn.Conv2d(2, 2, 1)
        bn = nn.BatchNorm2d(2).eval()
        for layers, error in [
            ([bn], "Conv2d"),
            ([conv, nn.Dropout().eval(), bn], "Conv2d"),
            ([conv, bn, bn], "Conv2d"),
            ([conv, nn.BatchNorm2d(2)], "training"),
            ([conv, nn.BatchNorm2d(2, track_running_stats=False).eval()], "running"),
            ([conv, nn.BatchNorm2d(1).eval()], "channel"),
        ]:
            with self.assertRaisesRegex(
                (ValueError, NotImplementedError), f"BatchNorm2d.*{error}"
            ):
                velta.compile(nn.Sequential(*layers), (torch.ones(1, 2, 2, 2),))
