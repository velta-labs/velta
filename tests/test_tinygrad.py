import unittest
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import velta

has_tinygrad = find_spec("tinygrad") is not None
if has_tinygrad:
    from tinygrad import Tensor, dtypes, nn

has_torch = find_spec("torch") is not None
if has_tinygrad and has_torch:
    import torch


def linear(weight, bias=None):
    layer = nn.Linear(len(weight[0]), len(weight), bias=bias is not None)
    layer.weight = Tensor(weight, device="CPU")
    if bias is not None:
        layer.bias = Tensor(bias, device="CPU")
    return layer


def linear_pair(weight, bias=None):
    """Give both frameworks the same parameters, in native (out, in) order."""
    dims = len(weight[0]), len(weight)
    pt = torch.nn.Linear(*dims, bias=bias is not None).requires_grad_(False)
    pt.weight.copy_(torch.tensor(weight))
    if bias is not None:
        pt.bias.copy_(torch.tensor(bias))
    return pt, linear(weight, bias)


def conv_pair(weight, bias, stride):
    outputs, inputs, h, w = weight.shape
    pt = torch.nn.Conv2d(inputs, outputs, (h, w), stride=stride).requires_grad_(False)
    tg = nn.Conv2d(inputs, outputs, (h, w), stride=list(stride), padding=[0, 0, 0, 0])
    pt.weight.copy_(torch.from_numpy(weight))
    pt.bias.copy_(torch.from_numpy(bias))
    tg.weight = Tensor(weight, device="CPU")
    tg.bias = Tensor(bias, device="CPU")
    return pt, tg


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
@unittest.skipUnless(has_torch, "Install the torch extra")
class TestTorchParity(unittest.TestCase):
    def check(self, model, layers, x, macs, sizes):
        for mode, size in zip(("float32", "bf16-int8"), sizes, strict=True):
            pt = velta.compile(model, (torch.from_numpy(x),), arithmetic=mode)
            tg = velta.compile(layers, (Tensor(x, device="CPU"),), arithmetic=mode)
            self.assertEqual(pt.to_bytes(), tg.to_bytes())
            restored = velta.load(tg.to_bytes())
            for program in (pt, tg, restored):
                self.assertEqual((program.macs, program.parameter_bytes), (macs, size))

            for sample in (x, -x):
                a, b = torch.from_numpy(sample), Tensor(sample, device="CPU")
                result = tg(b)
                self.assertIsInstance(result, Tensor)
                self.assertEqual((result.device, result.dtype), ("CPU", dtypes.float32))
                values = result.numpy()
                np.testing.assert_array_equal(values, pt(a).numpy())
                np.testing.assert_array_equal(values, tg.run_numpy(sample))
                self.assertEqual(values.tobytes(), restored(sample).tobytes())
                if mode == "float32":
                    for expected in (b.sequential(layers).numpy(), model(a).numpy()):
                        np.testing.assert_allclose(values, expected, rtol=0, atol=1e-6)

    def test_save_linear_example(self):
        from tinygrad import Device

        from examples.linear import main

        if Device.DEFAULT != "CPU":
            self.skipTest("Set DEV=CPU to run the tinygrad example")
        with TemporaryDirectory() as folder, redirect_stdout(StringIO()):
            pt = Path(folder) / "torch.velta"
            tg = Path(folder) / "tinygrad.velta"
            main(["--save", str(pt)])
            main(["--tinygrad", "--save", str(tg)])
            self.assertEqual(pt.read_bytes(), tg.read_bytes())
            program = velta.load(tg.read_bytes())
            x = np.array([[2, -1, 1]], dtype=np.float32)
            np.testing.assert_array_equal(program(x), [[6, 0]])

            tg.write_bytes(b"existing file")
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main(["--save", str(tg)])
            self.assertEqual(tg.read_bytes(), b"existing file")

    def test_controller(self):
        first, hidden = linear_pair(
            [[0.42, -0.31, 0.67], [-0.53, 0.48, 0.19]], [0.13, -0.27]
        )
        last, output = linear_pair([[0.54, -0.41], [-0.33, 0.68]])
        model = torch.nn.Sequential(first, torch.nn.ReLU(), last, torch.nn.Tanh())
        layers = [hidden, Tensor.relu, output, Tensor.tanh]
        x = np.array([[1.15, -0.68, 0.43]], dtype=np.float32)
        self.check(model, layers, x, 10, (48, 34))

        model.insert(2, torch.nn.Dropout(p=0.2))
        layers.insert(2, partial(Tensor.dropout, p=0.2))
        self.check(model.eval(), layers, x, 10, (48, 34))

    def test_patch_projection(self):
        pt, tg = linear_pair(
            [
                [0.35, -0.42, 0.18, -0.61],
                [-0.27, 0.53, -0.31, 0.24],
                [0.44, 0.19, -0.58, 0.37],
            ],
            [0.11, -0.23, 0.07],
        )
        x = np.arange(-12, 12, dtype=np.float32).reshape(1, 2, 3, 4) * 0.13
        self.check(torch.nn.Sequential(pt), [tg], x, 72, (60, 36))

    def test_image_patches(self):
        weight = np.arange(-18, 18, dtype=np.float32).reshape(3, 2, 2, 3) / 40
        bias = np.array([0.14, 0.25, -0.03], dtype=np.float32)
        x = np.arange(-35, 35, dtype=np.float32).reshape(1, 2, 5, 7) / 30
        for stride, pixels in (((2, 3), 4), ((1, 2), 12)):
            pt, tg = conv_pair(weight, bias, stride)
            self.check(torch.nn.Sequential(pt), [tg], x, 36 * pixels, (156, 60))

    def test_conv_flatten_head(self):
        weight = np.arange(-12, 12, dtype=np.float32).reshape(3, 2, 2, 2) / 30
        bias = np.array([0.14, -0.07, 0.21], dtype=np.float32)
        conv, patch = conv_pair(weight, bias, (1, 1))
        # The three unequal axes (3, 2, 4) must flatten in channel-first order.
        head = ((np.arange(48, dtype=np.float32) * 7) % 19 - 9).reshape(2, 24) / 30
        output, scores = linear_pair(head, [0.11, -0.17])
        model = torch.nn.Sequential(conv, torch.nn.ReLU(), torch.nn.Flatten(), output)
        layers = [patch, Tensor.relu, partial(Tensor.flatten, start_dim=1), scores]
        x = np.arange(-15, 15, dtype=np.float32).reshape(1, 2, 3, 5) / 20
        self.check(model, layers, x, 240, (308, 112))

    def test_rejects_torch_layer_and_input(self):
        x = Tensor([[1.0]], device="CPU")
        with self.assertRaisesRegex(NotImplementedError, "tinygrad.nn.Linear instance"):
            velta.compile([torch.nn.Linear(1, 1)], (x,))
        program = velta.compile([Tensor.relu], (x,))
        self.assertRaises(TypeError, program, torch.ones(1, 1))


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
class TestTinygrad(unittest.TestCase):
    def test_linear_on_basis_vectors(self):
        # Each row selects one column of the weight. No reference matmul.
        for width in (2, 3, 8):
            basis = np.eye(width, dtype=np.float32)[None]
            weight = np.arange(16 * width, dtype=np.float32).reshape(16, width) / 16
            x = Tensor(basis, device="CPU")
            for mode in ("float32", "bf16-int8"):
                with self.subTest(width=width, arithmetic=mode):
                    if mode == "bf16-int8":
                        # A scale of 1/16 makes every entry exact.
                        weight[:, -1] = 127 / 16
                    run = velta.compile([linear(weight)], (x,), arithmetic=mode)
                    np.testing.assert_array_equal(run.run_numpy(basis), weight.T[None])

    def test_brightness_rounds_patch_means_to_even(self):
        from examples.brightness import make_model

        frame = np.full((1, 1, 4, 8), 128, dtype=np.float32)
        frame[0, 0, 0, 0] = 136
        frame[0, 0, 3, 7] = 152
        x = Tensor(frame, device="CPU")
        program = velta.compile(make_model(), (x,), arithmetic="bf16-int8")
        # The means 128.5 and 129.5 round to even.
        np.testing.assert_array_equal(program(x).numpy(), [[128, 130]])

    def test_patch_controller(self):
        patch = nn.Conv2d(1, 1, (1, 2), stride=(1, 2), bias=False)
        patch.weight = Tensor([[[[1.0, -0.5]]]], device="CPU")
        layers = [
            patch,
            Tensor.relu,
            linear([[0.5, -1.0]], [0.25]),
            Tensor.tanh,
            partial(Tensor.flatten, start_dim=1),
        ]
        x = Tensor([[[[1.0, 1.0, 1.0, 4.0], [1.0, 4.0, 2.0, 2.0]]]], device="CPU")

        # ReLU leaves rows [0.5, 0] and [0, 1]. Linear gives 0.5 and -0.75.
        expected = np.tanh(np.array([[0.5, -0.75]], dtype=np.float32))
        rounded = np.array([[0.462890625, -0.62890625]], dtype=np.float32)
        for mode, values, size in (
            ("float32", expected, 20),
            ("bf16-int8", rounded, 16),
        ):
            program = velta.compile(layers, (x,), arithmetic=mode)
            self.assertEqual((program.macs, program.parameter_bytes), (12, size))
            result = program(x)
            self.assertIsInstance(result, Tensor)
            self.assertEqual((result.device, result.dtype), ("CPU", dtypes.float32))
            np.testing.assert_array_equal(result.numpy(), values)
            np.testing.assert_array_equal(program.run_numpy(x.numpy()), values)
            if mode == "float32":
                np.testing.assert_allclose(
                    result.numpy(), x.sequential(layers).numpy(), rtol=0, atol=1e-6
                )

    def test_rejects_other_convolutions(self):
        x = Tensor.zeros(1, 2, 3, 4, device="CPU")
        for layer in (
            nn.Conv1d(2, 2, 1),
            nn.ConvTranspose2d(2, 2, 1),
            nn.Conv2d(2, 2, 1, padding=(1, -1, 0, 0)),
            nn.Conv2d(2, 2, 2, stride=True),
        ):
            # Check geometry even when tinygrad defaults to a different device.
            layer.weight = Tensor.zeros(layer.weight.shape, device="CPU")
            layer.bias = None
            with self.assertRaisesRegex(NotImplementedError, "layer 0.*Conv"):
                velta.compile([layer], (x,))

    def test_eval_dropout(self):
        from tinygrad import helpers

        x = Tensor([[0.5]], device="CPU")
        layers = [Tensor.dropout, partial(Tensor.dropout, p=1)]
        program = velta.compile(layers, (x,))
        self.assertEqual(program.to_bytes(), velta.compile([], (x,)).to_bytes())
        self.assertEqual(program(x).item(), x.sequential(layers).item())

        training = (
            helpers.Context(TRAINING=1)
            if hasattr(helpers, "TRAINING")
            else Tensor.train()
        )
        with training:
            self.assertEqual(x.dropout(1).item(), 0)
            self.assertEqual(program(x).item(), 0.5)
            for layer in [*layers, partial(Tensor.dropout, p=0)]:
                with self.assertRaisesRegex(NotImplementedError, "layer 0.*training"):
                    velta.compile([layer], (x,))

    def test_rejects_invalid_dropout(self):
        x = Tensor([[1.0]], device="CPU")
        for layer in (
            partial(Tensor.dropout, 0.5),
            partial(Tensor.dropout, rate=0.5),
            partial(Tensor.dropout, p=-0.1),
            partial(Tensor.dropout, p=np.float32(0.2)),
        ):
            with self.assertRaisesRegex((NotImplementedError, ValueError), "layer 1"):
                velta.compile([Tensor.dropout, layer], (x,))

    def test_freezes_weights_and_bias(self):
        layer = linear([[2.0]], [1.0])
        x = Tensor([[1.0]], device="CPU")
        program = velta.compile([layer], (x,))
        layer.weight.assign(0).realize()
        layer.bias.assign(0).realize()
        self.assertEqual(layer(x).item(), 0)
        self.assertEqual(program(x).item(), 3)

    def test_rejects_unsupported_layers_without_calling_them(self):
        def custom(x):
            self.fail("Called an unsupported layer")

        x = Tensor([[1.0]], device="CPU")
        for layer in (custom, Tensor.sigmoid, x.relu):
            with self.assertRaisesRegex(
                NotImplementedError, f"layer 1.*{layer.__name__}"
            ):
                velta.compile([Tensor.relu, layer], (x,))
        with self.assertRaisesRegex(NotImplementedError, "tinygrad.nn.Linear instance"):
            velta.compile([nn.Linear], (x,))

    def test_rejects_unsupported_flatten(self):
        x = Tensor.zeros(1, 2, 3, 4, device="CPU")
        for layer in (
            Tensor.flatten,
            partial(Tensor.flatten, start_dim=2),
            partial(Tensor.flatten, 1, start_dim=1),
            partial(Tensor.flatten, start_dim=1, end_dim=2),
            partial(Tensor.flatten, start_dim=1, extra=0),
        ):
            with self.assertRaisesRegex(NotImplementedError, r"(?i)layer 1.*flatten"):
                velta.compile([Tensor.relu, layer], (x,))

    def test_checks_runtime_inputs_and_parameters(self):
        x = Tensor([[1.0]], device="CPU")
        program = velta.compile([Tensor.relu], (x,))
        self.assertRaises(ValueError, program, x.reshape(1, 1, 1))
        self.assertRaises(ValueError, program, x.half())
        self.assertRaises(TypeError, program, np.ones((1, 1), dtype=np.float32))
        layer = nn.Linear(1, 1, bias=False)
        layer.weight = Tensor([[1.0]], device="PYTHON")
        with self.assertRaisesRegex(ValueError, "layer 0.*weight.*CPU"):
            velta.compile([layer], (x,))

    def test_relu_preserves_nan_and_negative_zero(self):
        x = Tensor([[float("nan"), -0.0]], device="CPU")
        values = velta.compile([Tensor.relu], (x,))(x).numpy()
        self.assertTrue(np.isnan(values[0, 0]))
        self.assertTrue(np.signbit(values[0, 1]))

    def test_conv_padding_and_groups(self):
        x = Tensor(
            np.arange(48, dtype=np.float32).reshape(1, 4, 3, 4) / 16, device="CPU"
        )
        for padding, groups in [(1, 1), ((1, 2), 2), ((1, 2, 3, 4), 4)]:
            conv = nn.Conv2d(
                4, 4, (2, 3), stride=(2, 1), padding=padding, groups=groups, bias=False
            )
            w = (
                np.arange(96 // groups, dtype=np.float32).reshape(conv.weight.shape)
                / 128
            )
            conv.weight = Tensor(w, device="CPU")
            program = velta.compile([conv], (x,))
            np.testing.assert_allclose(
                program(x).numpy(), conv(x).numpy(), rtol=1e-6, atol=1e-6
            )

    def test_activations_and_norms(self):
        x = Tensor([[[-1.0, 2.0, 8.0], [0.1, -0.2, 0.3]]], device="CPU")
        for layer in (
            Tensor.silu,
            Tensor.swish,
            Tensor.relu6,
            nn.LayerNorm(3, elementwise_affine=False),
            nn.RMSNorm(3, elementwise_affine=False),
        ):
            program = velta.compile([layer], (x,))
            np.testing.assert_allclose(
                program(x).numpy(), layer(x).numpy(), rtol=1e-6, atol=1e-6
            )
        with self.assertRaisesRegex(NotImplementedError, "layer 0.*last axis"):
            velta.compile([nn.LayerNorm((2, 3))], (x,))

    def test_batchnorm(self):
        from tinygrad import helpers

        x = Tensor([[[[1.0, -2.0]], [[3.0, 4.0]]]], device="CPU")
        conv = nn.Conv2d(2, 2, 1, groups=2, bias=False)
        conv.weight = Tensor.ones(2, 1, 1, 1, device="CPU")
        bn = nn.BatchNorm2d(2, affine=False)
        bn.running_mean = Tensor([0.1, 0.2], device="CPU")
        bn.running_var = Tensor([0.7, 1.3], device="CPU")
        layers = [conv, bn]
        program = velta.compile(layers, (x,))
        np.testing.assert_allclose(
            program(x).numpy(), x.sequential(layers).numpy(), rtol=1e-6, atol=1e-6
        )
        with self.assertRaisesRegex(NotImplementedError, "layer 0.*Conv2d"):
            velta.compile([bn], (x,))
        with self.assertRaisesRegex(ValueError, "layer 1.*running"):
            velta.compile([conv, nn.BatchNorm(2, track_running_stats=False)], (x,))
        training = (
            helpers.Context(TRAINING=1)
            if hasattr(helpers, "TRAINING")
            else Tensor.train()
        )
        with training, self.assertRaisesRegex(NotImplementedError, "layer 1.*training"):
            velta.compile(layers, (x,))

    def test_reused_batchnorm_folds_once(self):
        conv = nn.Conv2d(2, 2, 1)
        bn = nn.BatchNorm(2)
        bn.running_mean = Tensor([0.1, -0.2], device="CPU")
        bn.running_var = Tensor([0.7, 1.3], device="CPU")

        def twice(x):
            return bn(conv(bn(conv(x))))

        x = Tensor(np.linspace(-1, 1, 8, dtype="f4").reshape(1, 2, 2, 2), device="CPU")
        program = velta.compile(twice, (x,))
        np.testing.assert_allclose(
            program(x).numpy(), twice(x).numpy(), rtol=1e-6, atol=1e-6
        )
        first, second = (step.op for step in program._plan)
        self.assertIs(first.weight, second.weight)
        self.assertIs(first.bias, second.bias)
        self.assertEqual(program.parameter_bytes, 4 * (4 + 2))

    @unittest.skipUnless(has_torch, "Install the torch extra")
    def test_shared_program(self):
        pt = torch.nn
        model = (
            pt.Sequential(
                pt.Conv2d(2, 2, (2, 4), padding="same", groups=2),
                pt.BatchNorm2d(2),
                pt.SiLU(),
                pt.ReLU6(),
                pt.LayerNorm(4),
                pt.RMSNorm(4, eps=1e-6),
            )
            .eval()
            .requires_grad_(False)
        )
        layers = [
            nn.Conv2d(2, 2, (2, 4), padding=(1, 2, 0, 1), groups=2),
            nn.BatchNorm(2),
            Tensor.swish,
            Tensor.relu6,
            nn.LayerNorm(4),
            nn.RMSNorm(4),
        ]
        for src, dst in zip(model, layers, strict=True):
            for name in ("weight", "bias", "running_mean", "running_var"):
                a = getattr(src, name, None)
                if a is not None:
                    a.copy_(torch.linspace(0.2, 1.1, a.numel()).reshape_as(a))
                    setattr(dst, name, Tensor(a.numpy(), device="CPU"))
        x = np.linspace(-1, 1, 24, dtype=np.float32).reshape(1, 2, 3, 4)
        a, b = torch.from_numpy(x), Tensor(x, device="CPU")
        program = velta.compile(model, (a,))
        data = velta.compile(layers, (b,)).to_bytes()
        self.assertEqual(program.to_bytes(), data)
        result = velta.load(data)(x)
        np.testing.assert_array_equal(result, program.run_numpy(x))
        for expected in (model(a).numpy(), b.sequential(layers).numpy()):
            np.testing.assert_allclose(result, expected, rtol=2e-5, atol=2e-6)


class BasicBlock:
    def __init__(self, layers):
        self.conv = layers.Conv2d(2, 3, 3, stride=2, padding=1)
        self.bn = layers.BatchNorm2d(3, eps=0.003)
        self.out = layers.Conv2d(3, 3, 3, padding=1)
        self.skip = layers.Conv2d(2, 3, 1, stride=2)

    def __call__(self, x):
        out = self.out(self.bn(self.conv(x)).relu())
        return (out + self.skip(x)).relu()


class Classifier:
    def __init__(self, layers):
        self.stem = layers.Conv2d(2, 3, 3, padding=1)
        self.bn = layers.BatchNorm2d(3)
        self.pool = (
            (lambda x: x.max_pool2d(3, 2, padding=1))
            if layers is nn
            else layers.MaxPool2d(3, 2, 1)
        )
        self.conv = layers.Conv2d(3, 3, 3, padding=1)
        self.avg = (
            (lambda x: x.mean((2, 3), keepdim=True))
            if layers is nn
            else layers.AdaptiveAvgPool2d(1)
        )
        self.head = layers.Linear(3, 2)

    def __call__(self, x):
        x = self.pool(self.bn(self.stem(x)).relu())
        x = (self.conv(x) + x).relu()
        return self.head(self.avg(x).flatten(1))


class InvertedResidual:
    def __init__(self, layers):
        self.expand = layers.Conv2d(2, 4, 1)
        self.depthwise = layers.Conv2d(4, 4, 3, padding=1, groups=4)
        self.project = layers.Conv2d(4, 2, 1)
        self.relu6 = (lambda x: x.relu6()) if layers is nn else layers.ReLU6()

    def __call__(self, x):
        y = self.relu6(self.expand(x))
        return x + self.project(self.relu6(self.depthwise(y)))


class SwiGLU:
    def __init__(self, layers):
        self.norm = layers.RMSNorm(5, eps=1e-6)
        self.gate = layers.Linear(5, 8)
        self.up = layers.Linear(5, 8)
        self.down = layers.Linear(8, 5)
        self.silu = (lambda x: x.silu()) if layers is nn else layers.SiLU()

    def __call__(self, h):
        n = self.norm(h)
        return h + self.down(self.silu(self.gate(n)) * self.up(n))


class SharedConv:
    def __init__(self, layers):
        self.conv = layers.Conv2d(2, 2, 1)
        self.norm = layers.BatchNorm2d(2)

    def __call__(self, x):
        y = self.conv(x)
        return y + self.norm(y)


def block_input(block):
    rng = np.random.default_rng(73)
    model = block(nn)
    for layer in vars(model).values():
        for name in ("weight", "bias", "running_mean", "running_var"):
            param = getattr(layer, name, None)
            if param is not None:
                values = rng.uniform(-0.7, 0.7, param.shape).astype("f4")
                if name == "running_var":
                    values += 1
                setattr(layer, name, Tensor(values, device="CPU"))
    return model, Tensor(rng.standard_normal((1, 2, 4, 5)).astype("f4"), device="CPU")


@unittest.skipUnless(has_tinygrad, "Install the tinygrad extra")
class TestCallable(unittest.TestCase):
    def test_blocks(self):
        for block in (BasicBlock, Classifier, InvertedResidual, SwiGLU, SharedConv):
            with self.subTest(block=block):
                model, x = block_input(block)
                program = velta.compile(model, (x,))
                np.testing.assert_allclose(
                    program(x).numpy(), model(x).numpy(), atol=2e-6, rtol=1e-5
                )
                for step in program._plan:
                    self.assertRegex(step.path, r"test_tinygrad\.py:\d+")

    def test_rejects_in_place_updates(self):
        layer = linear([[1.0, 2.0], [0.5, -1.0]])

        def update(x):
            h = layer(x)
            skip = h
            h += layer(x)  # tinygrad assigns, so skip would change too
            return skip * h

        x = Tensor([[1.0, -2.0]], device="CPU")
        with self.assertRaisesRegex(NotImplementedError, r"in-place.*test_tinygrad"):
            velta.compile(update, (x,))
        norm = nn.RMSNorm(2, eps=0)
        program = velta.compile(lambda x: norm(layer(x)), (x,))
        np.testing.assert_allclose(
            program(x).numpy(), norm(layer(x)).numpy(), rtol=1e-6
        )

    def test_affine_and_unused_branch(self):
        x = Tensor([[1.0, -2.0, 3.0]], device="CPU")
        norm = nn.LayerNorm(3)
        norm.weight = Tensor([0.4, 1.2, -0.3], device="CPU")
        norm.bias = Tensor([0.2, 0.8, 0.9], device="CPU")
        unused = linear([[1.0, 2.0, 3.0]])

        def model(x):
            unused(x)
            return x.sequential([lambda y: norm(y), Tensor.dropout]).contiguous()

        program = velta.compile(model, (x,))
        self.assertEqual(program.parameter_bytes, 24)
        np.testing.assert_allclose(program(x).numpy(), model(x).numpy(), atol=1e-6)
        if has_torch:
            twin = torch.nn.LayerNorm(3).requires_grad_(False)
            twin.weight.copy_(torch.from_numpy(norm.weight.numpy().copy()))
            twin.bias.copy_(torch.from_numpy(norm.bias.numpy().copy()))
            pt = velta.compile(torch.nn.Sequential(twin), (torch.ones(1, 3),))
            self.assertEqual(program.to_bytes(), pt.to_bytes())

    def test_pooling(self):
        x = Tensor(np.arange(-48, 0, dtype="f4").reshape(1, 2, 4, 6), device="CPU")
        for model in (
            lambda x: x.max_pool2d(),
            lambda x: x.max_pool2d((2, 3), padding=(0, 1)),
            lambda x: x.max_pool2d(3, 2, 1, (1, 0, 0, 1)),
            lambda x: x.mean((2, 3)),
            lambda x: x.mean(axis=(2, 3)),
            lambda x: x.avg_pool2d(kernel_size=(4, 6)),
        ):
            program = velta.compile(model, (x,))
            np.testing.assert_allclose(program(x).numpy(), model(x).numpy())
        for op, model in (
            ("avg_pool2d", lambda x: x.avg_pool2d(2)),
            ("max_pool2d", lambda x: x.max_pool2d(ceil_mode=True)),
            ("max_pool2d", lambda x: x.max_pool2d(dilation=2)),
            ("max_pool2d", lambda x: x.max_pool2d(return_indices=True)),
        ):
            with self.assertRaisesRegex(
                NotImplementedError, rf"{op} .*test_tinygrad\.py:\d+"
            ):
                velta.compile(model, (x,))

    def test_tensor_methods(self):
        x = Tensor([[[[1.0, -2.0], [3.0, 4.0]]]], device="CPU")
        kernel = Tensor.ones(2, 1, 1, 1, device="CPU")
        weight = Tensor.ones(8, 3, device="CPU")

        def model(x):
            y = x.conv2d(kernel).contiguous()
            self.assertEqual((y.shape, y.ndim), ((1, 2, 2, 2), 4))
            self.assertEqual((y.dtype, y.device), (dtypes.float32, "CPU"))
            z = y.flatten(start_dim=1).linear(weight).cast(x.dtype)
            return z.add(z.relu()).mul(z.tanh())

        program = velta.compile(model, (x,))
        np.testing.assert_allclose(program(x).numpy(), model(x).numpy(), atol=1e-6)

    def test_rejections(self):
        x = Tensor.ones(1, 2, 3, device="CPU")
        for name, model in (
            ("sigmoid", lambda x: x.sigmoid()),
            ("mul", lambda x: x * 2),
            ("add", lambda x: x + 1),
            ("gt", lambda x: x > 0),
            ("gelu", lambda x: x.gelu(approximate="fast")),
            ("cast", lambda x: x.cast(dtypes.float16)),
            ("mul", lambda x: x.relu() * (x.square().mean(-1, True) + 0.01).rsqrt()),
            ("bool", lambda x: bool(x)),
            ("numpy", lambda x: x.numpy()),
            ("realize", lambda x: x.realize()),
            ("mean", lambda x: x.square().mean(-1, keepdim=True)),
            ("rsqrt", lambda x: (x.square().mean(-1, keepdim=True) + 0.01).rsqrt()),
            ("batchnorm", lambda y: y.batchnorm(None, None, x, x)),
            ("return", lambda x: (x, (x,))),
        ):
            line = model.__code__.co_firstlineno
            with (
                self.subTest(name=name),
                self.assertRaisesRegex(
                    NotImplementedError, rf"Tensor\.{name} .*test_tinygrad\.py:{line}\b"
                ),
            ):
                velta.compile(model, (x,))

    def test_training_batchnorm(self):
        from tinygrad import helpers

        model, x = block_input(BasicBlock)
        training = (
            helpers.Context(TRAINING=1)
            if hasattr(helpers, "TRAINING")
            else Tensor.train()
        )
        with (
            training,
            self.assertRaisesRegex(
                NotImplementedError,
                r"Tensor\.batchnorm .*test_tinygrad\.py:\d+.*training",
            ),
        ):
            velta.compile(model, (x,))


@unittest.skipUnless(has_tinygrad and has_torch, "Install both extras")
class TestBlockParity(unittest.TestCase):
    def check(self, block):
        class Twin(torch.nn.Module):
            def __init__(self):
                super().__init__()
                for name, layer in vars(block(torch.nn)).items():
                    setattr(self, name, layer)

            forward = block.__call__

        model, x = block_input(block)
        twin = Twin().eval().requires_grad_(False)
        for name, layer in twin.named_children():
            for key in ("weight", "bias", "running_mean", "running_var"):
                param = getattr(layer, key, None)
                if param is not None:
                    values = getattr(getattr(model, name), key).numpy()
                    param.copy_(torch.from_numpy(values.copy()))
        a = torch.from_numpy(x.numpy().copy())
        np.testing.assert_allclose(
            model(x).numpy(), twin(a).numpy(), atol=2e-6, rtol=1e-5
        )
        self.assertEqual(
            velta.compile(model, (x,)).to_bytes(), velta.compile(twin, (a,)).to_bytes()
        )

    def test_basic(self):
        self.check(BasicBlock)

    def test_classifier(self):
        self.check(Classifier)

    def test_inverted(self):
        self.check(InvertedResidual)

    def test_swiglu(self):
        self.check(SwiGLU)

    def test_shared_conv(self):
        self.check(SharedConv)
