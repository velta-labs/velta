import sys
import unittest
from importlib.util import find_spec
from itertools import product
from unittest.mock import patch

import numpy as np

import velta

has_torch = find_spec("torch") is not None
if has_torch:
    import torch
    import torch.nn.functional as F
    from torch import nn

    from examples.linear import BIAS, WEIGHT, make_model
    from tests.test_bf16_reference import bf16_arr, ref_linear


def compact_linear(x):
    y = ref_linear(x.numpy(), WEIGHT, BIAS)
    return torch.from_numpy(np.maximum(bf16_arr(y), 0))


class TestCompileArguments(unittest.TestCase):
    def test_requires_one_example_input(self):
        for inputs in ((), (None, None), [None], None):
            with self.assertRaisesRegex(ValueError, "example_inputs"):
                velta.compile([], inputs)

    def test_rejects_unknown_arithmetic(self):
        with self.assertRaisesRegex(ValueError, "arithmetic"):
            velta.compile([], (None,), arithmetic="typo")

    def test_missing_framework_names_the_extra(self):
        for model, package in (([], "tinygrad"), (object(), "torch")):
            with (
                patch.dict(sys.modules, {package: None}),
                self.assertRaises(ModuleNotFoundError) as caught,
            ):
                velta.compile(model, (None,))
            self.assertEqual(caught.exception.name, package)
            self.assertIn(f".[{package}]", str(caught.exception))


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestCompile(unittest.TestCase):
    def setUp(self):
        self.model = make_model()
        self.x = torch.tensor([[2.0, -1.0, 1.0]])

    def test_eval_dropout(self):
        drop = nn.Dropout(1, inplace=True)
        model = nn.Sequential(drop, self.model).eval()
        for mode in ("float32", "bf16-int8"):
            program = velta.compile(model, (self.x,), arithmetic=mode)
            plain = velta.compile(self.model, (self.x,), arithmetic=mode)
            self.assertEqual(program.to_bytes(), plain.to_bytes())
            expected = model(self.x) if mode == "float32" else compact_linear(self.x)
            self.assertTrue(torch.equal(program(self.x), expected))

        drop.train()
        self.assertTrue(torch.equal(program(self.x), plain(self.x)))
        with self.assertRaisesRegex(NotImplementedError, "layer 0.*training"):
            velta.compile(model, (self.x,))
        drop.eval()
        drop.p = float("nan")
        with self.assertRaisesRegex(ValueError, "layer 0.*probability"):
            velta.compile(model, (self.x,))

    def test_inplace_relu_on_an_intermediate(self):
        block = nn.Sequential(nn.Flatten(), nn.Dropout(), nn.ReLU(inplace=True))
        model = nn.Sequential(nn.Sequential(self.model[0]), block).eval()
        plain = nn.Sequential(self.model[0], nn.Flatten(), nn.ReLU())
        original = self.x.clone()
        for mode in ("float32", "bf16-int8"):
            program = velta.compile(model, (self.x,), arithmetic=mode)
            reference = velta.compile(plain, (self.x,), arithmetic=mode)
            self.assertEqual(program.to_bytes(), reference.to_bytes())
            expected = model(self.x) if mode == "float32" else compact_linear(self.x)
            self.assertTrue(torch.equal(program(self.x), expected))
            self.assertTrue(torch.equal(self.x, original))

    def test_inplace_relu_could_change_the_input(self):
        # Flatten copies this example but can return a view for the same shape.
        x = torch.ones(1, 2, 3).transpose(1, 2)
        relu = nn.ReLU(inplace=True)
        model = nn.Sequential(nn.Sequential(nn.Dropout(), nn.Flatten()), relu).eval()
        with self.assertRaisesRegex(NotImplementedError, "layer 1.*inplace.*input"):
            velta.compile(model, (x,))
        with self.assertRaisesRegex(NotImplementedError, r"layer 0\.0.*inplace.*input"):
            velta.compile(nn.Sequential(nn.Sequential(relu)), (self.x,))

    def test_new_shape_keeps_the_frozen_model(self):
        prompt = self.x.repeat(1, 7, 1)
        for mode in ("float32", "bf16-int8"):
            model = make_model()
            program = velta.compile(model, (prompt,), arithmetic=mode)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            token = program.with_shape(self.x.shape)
            self.assertEqual((program.macs, token.macs), (42, 6))
            self.assertEqual(token.parameter_bytes, program.parameter_bytes)
            self.assertEqual(token.arithmetic, mode)
            reference = self.model if mode == "float32" else compact_linear
            torch.testing.assert_close(token(self.x), reference(self.x))
            torch.testing.assert_close(program(prompt), reference(prompt))
            with self.assertRaises(ValueError):
                token(prompt)
            with self.assertRaises(ValueError):
                program(self.x)

    def test_checks_new_shape_before_execution(self):
        program = velta.compile(self.model, (self.x,))
        for shape in ((3,), (2, 3), (1, -1, 3), (1, 4), (1, 10**30, 3)):
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                program.with_shape(shape)
        for shape in (3, (True, 3), (1, 3.0)):
            with self.subTest(shape=shape), self.assertRaises(TypeError):
                program.with_shape(shape)
        empty = program.with_shape((1, 0, 3))
        self.assertEqual(empty(torch.empty(1, 0, 3)).shape, (1, 0, 2))
        wide = velta.compile(nn.Sequential(nn.Linear(1, 8)), (torch.ones(1, 1),))
        with self.assertRaisesRegex(ValueError, "layer 0 .*output"):
            wide.with_shape((1, sys.maxsize // 8, 1))

    def test_matches_pytorch_and_hand_calculation(self):
        run = velta.compile(self.model, (self.x,))
        other = torch.tensor([[-1.0, 2.0, 1.0]])
        for x, expected in ((self.x, [[6, 0]]), (other, [[0, 3]])):
            result = run(x)
            self.assertEqual(result.tolist(), expected)
            torch.testing.assert_close(result, self.model(x), rtol=0, atol=0)

    def test_freezes_weights_and_bias(self):
        expected = self.model(self.x)
        inputs = (torch.zeros_like(self.x),)
        run = velta.compile(self.model, inputs)
        compact = velta.compile(self.model, inputs, arithmetic="bf16-int8")
        for parameter in self.model.parameters():
            parameter.zero_()
        torch.testing.assert_close(run(self.x), expected, rtol=0, atol=0)
        torch.testing.assert_close(
            compact(self.x), compact_linear(self.x), rtol=0, atol=0
        )

    def test_empty_or_reshape_only_program_owns_its_output(self):
        x = torch.arange(6.0).reshape(1, 2, 3).requires_grad_()
        for model in (nn.Sequential(), nn.Sequential(nn.Flatten(), nn.Flatten())):
            run = velta.compile(model, (x,))
            self.assertEqual((run.macs, run.parameter_bytes), (0, 0))
            result = run(x)
            self.assertEqual(run.input_shape, x.shape)
            self.assertEqual(run.output_shape, result.shape)
            self.assertFalse(result.requires_grad)
            torch.testing.assert_close(result, model(x))
            result.zero_()
            torch.testing.assert_close(x, torch.arange(6.0).reshape_as(x))

    def test_flatten_preserves_logical_order(self):
        x = torch.arange(6.0).reshape(1, 2, 3).transpose(1, 2)
        linear = nn.Linear(6, 1, bias=False).requires_grad_(False)
        linear.weight.copy_(torch.tensor([[1.0, -1, 1, -1, 1, -1]]))
        model = nn.Sequential(nn.Flatten(), linear)
        for mode in ("float32", "bf16-int8"):
            run = velta.compile(model, (x,), arithmetic=mode)
            self.assertEqual(run(x).tolist(), [[-9.0]])

    def test_rejects_partial_or_batch_flatten(self):
        for layer in (nn.Flatten(0), nn.Flatten(2), nn.Flatten(1, 2)):
            with self.assertRaisesRegex(NotImplementedError, "layer 0.*Flatten"):
                velta.compile(nn.Sequential(layer), (torch.zeros(1, 2, 3, 4),))

    def test_nested_sequence_runs_a_shared_block_twice(self):
        linear = nn.Linear(1, 1).requires_grad_(False)
        linear.weight.fill_(-2)
        linear.bias.fill_(3)
        block = nn.Sequential(linear, nn.ReLU())
        model = nn.Sequential(block, nn.Sequential(), block)
        x = torch.tensor([[2.0]])  # The first block returns 0, the second returns 3.
        floating = velta.compile(model, (x,))
        compact = velta.compile(model, (x,), arithmetic="bf16-int8")
        for program, size in ((floating, 8), (compact, 9)):
            self.assertEqual(program.macs, 2)
            self.assertEqual(program.parameter_bytes, size)
            self.assertEqual(program(x).item(), 3.0)

    def test_shared_conv_batchnorm_folds_once(self):
        torch.manual_seed(0)
        conv, bn = nn.Conv2d(3, 8, 3, padding=1), nn.BatchNorm2d(8)
        bn.running_mean.uniform_(-1, 1)
        bn.running_var.uniform_(0.5, 2)
        block = nn.Sequential(conv, bn, nn.ReLU()).eval()

        class Twice(nn.Module):
            def __init__(self):
                super().__init__()
                self.block = block

            def forward(self, a, b):
                return self.block(a) + self.block(b)

        a, b = torch.randn(1, 3, 6, 6), torch.randn(1, 3, 6, 6)
        for arithmetic in ("float32", "bf16-int8"):
            once = velta.compile(block, (a,), arithmetic=arithmetic)
            twice = velta.compile(Twice().eval(), (a, b), arithmetic=arithmetic)
            self.assertEqual(twice.parameter_bytes, once.parameter_bytes)
            loaded = velta.load(twice.to_bytes())
            self.assertEqual(loaded.parameter_bytes, once.parameter_bytes)
            expected = block(a) + block(b)
            torch.testing.assert_close(twice(a, b), expected, atol=0.1, rtol=0.05)

    def test_fractional_values(self):
        for parameter in self.model.parameters():
            parameter.div_(3)
        x = torch.tensor([[0.2, -0.3, 1.1]], requires_grad=True)
        result = velta.compile(self.model, (x,))(x)
        self.assertFalse(result.requires_grad)
        torch.testing.assert_close(result, self.model(x))

    def test_negated_float32_view(self):
        # Conjugation can leave the sign change pending until the view is read.
        x = torch.tensor([[-2j, 1j, -1j]]).conj().imag
        run = velta.compile(self.model, (x,))
        torch.testing.assert_close(run(x), self.model(x), rtol=0, atol=0)

    def test_relu_preserves_signed_zero(self):
        model = nn.Sequential(nn.ReLU())
        x = torch.tensor([[-1.0, -0.0, 0.0, 1.0]])
        result = velta.compile(model, (x,))(x)
        self.assertEqual(result.signbit().tolist(), model(x).signbit().tolist())

    def test_linear_after_relu_without_bias(self):
        output = nn.Linear(2, 1, bias=False).requires_grad_(False)
        output.weight.fill_(-1)
        self.model.append(output)
        run = velta.compile(self.model, (self.x,))
        torch.testing.assert_close(run(self.x), self.model(self.x), rtol=0, atol=0)

    def test_tanh(self):
        model = nn.Sequential(nn.Tanh())
        x = torch.tensor([[-20.0, -0.5, 0.0, 0.5, 20.0]])
        run = velta.compile(model, (x,))
        for sample in (x, -x):
            torch.testing.assert_close(run(sample), model(sample))

    def test_linear_activation_and_traffic_counts(self):
        program = velta.compile(self.model, (self.x,))
        self.assertEqual(program.peak_activation_bytes, 12 + 8)
        self.assertEqual(program.bytes_moved, 32 + (12 + 8) + (8 + 8))

    def test_program_reports_macs_and_parameter_bytes(self):
        hidden = nn.Linear(2, 2, bias=False)
        model = nn.Sequential(nn.Linear(3, 2), nn.ReLU(), hidden, nn.Tanh(), hidden)
        program = velta.compile(model, (self.x,))
        self.assertEqual(program.arithmetic, "float32")
        self.assertEqual(program.macs, 14)
        self.assertEqual(program.parameter_bytes, 48)
        compact = velta.compile(model, (self.x,), arithmetic="bf16-int8")
        self.assertEqual(compact.arithmetic, "bf16-int8")
        self.assertEqual(compact.macs, 14)
        self.assertEqual(compact.parameter_bytes, 34)
        for name in ("arithmetic", "macs", "parameter_bytes"):
            with self.assertRaises(AttributeError):
                setattr(program, name, 0)

    def test_positions_share_weights(self):
        values = torch.arange(18, dtype=torch.float32) / 4
        grid = values.reshape(1, 3, 2, 3).movedim(1, -1)
        self.assertFalse(grid.is_contiguous())
        for x, positions in ((grid[:, 0], 3), (grid, 6), (grid[:, :0], 0)):
            original = x.clone()
            floating = velta.compile(self.model, (x,))
            compact = velta.compile(self.model, (x,), arithmetic="bf16-int8")
            for program, size, expected in (
                (floating, 32, self.model(x)),
                (compact, 22, compact_linear(x)),
            ):
                program(x).zero_()
                torch.testing.assert_close(x, original, rtol=0, atol=0)
                torch.testing.assert_close(program(x), expected, rtol=0, atol=0)
                self.assertEqual(program.macs, 6 * positions)
                self.assertEqual(program.parameter_bytes, size)
                self.assertRaises(ValueError, program, x.unsqueeze(1))

    def test_grouping_positions_preserves_results(self):
        for parameter in self.model.parameters():
            parameter.div_(3)
        rows = torch.arange(1, 22, dtype=torch.float32).reshape(1, 7, 3) / 7
        grid = rows.unsqueeze(2)
        for mode, tol in (("float32", 1e-6), ("bf16-int8", 0)):
            run = velta.compile(self.model, (rows,), arithmetic=mode)
            flat = run(rows)
            grouped = velta.compile(self.model, (grid,), arithmetic=mode)(grid)
            torch.testing.assert_close(grouped, flat.unsqueeze(2), rtol=0, atol=0)

            single = run.with_shape((1, 1, 3))
            separate = torch.cat([single(row) for row in rows.split(1, dim=1)], dim=1)
            torch.testing.assert_close(separate, flat, rtol=tol, atol=tol)

    def test_feature_stride_preserves_results(self):
        layer = nn.Linear(8, 1, bias=False).requires_grad_(False)
        layer.weight.copy_((torch.arange(8) - 4) / 7)
        values = torch.arange(48).reshape(1, 3, 16) / 13
        for x in (values[:, 0, ::2], values[:, :, ::2]):
            run = velta.compile(nn.Sequential(layer), (x,))
            torch.testing.assert_close(run(x), run(x.contiguous()), rtol=0, atol=0)

    def test_rejects_invalid_runtime_inputs(self):
        run = velta.compile(self.model, (self.x,))
        for x in (self.x[0], self.x[:, :2], self.x.expand(2, 3), self.x.double()):
            with (
                self.subTest(shape=x.shape, dtype=x.dtype),
                self.assertRaises(ValueError),
            ):
                run(x)

    def test_half_inputs_are_not_supported(self):
        run = velta.compile(self.model, (self.x,))
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                x = self.x.to(dtype)
                with self.assertRaisesRegex(ValueError, "example input.*float32"):
                    velta.compile(self.model, (x,))
                with self.assertRaisesRegex(ValueError, "input.*float32"):
                    run(x)

    def test_rejects_invalid_compile_inputs(self):
        for shape in ((), (3,), (2, 3), (2, 2, 3)):
            with self.assertRaises(ValueError):
                velta.compile(self.model, (torch.zeros(shape),))

    def test_reports_tensor_mismatches(self):
        with self.assertRaisesRegex(ValueError, "example input.*CPU.*meta"):
            velta.compile(self.model, (self.x.to("meta"),))
        run = velta.compile(self.model, (self.x,))
        with self.assertRaisesRegex(ValueError, "input.*dense.*sparse"):
            run(self.x.to_sparse())
        with self.assertRaisesRegex(ValueError, "layer 0.*weight.*float32.*float64"):
            velta.compile(self.model.double(), (self.x,))

    def test_rejects_tensor_subclasses(self):
        class NegatedLinear(torch.Tensor):
            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                result = super().__torch_function__(func, types, args, kwargs or {})
                return -result if func is nn.functional.linear else result

        x = self.x.as_subclass(NegatedLinear)
        self.assertEqual(self.model(x).tolist(), [[0.0, 3.0]])
        with self.assertRaisesRegex(TypeError, "example input.*NegatedLinear"):
            velta.compile(self.model, (x,))
        run = velta.compile(self.model, (self.x,))
        self.assertEqual(run(self.x).tolist(), [[6.0, 0.0]])
        with self.assertRaisesRegex(TypeError, "input.*NegatedLinear"):
            run(x)

        layer = self.model[0]
        layer.weight = nn.Parameter(layer.weight.as_subclass(NegatedLinear))
        self.assertEqual(self.model(self.x).tolist(), [[0.0, 3.0]])
        with self.assertRaisesRegex(TypeError, "layer 0.*weight.*NegatedLinear"):
            velta.compile(self.model, (self.x,))

    def test_checks_layer_shapes_at_compile_time(self):
        self.model.append(nn.Linear(3, 1))
        with self.assertRaisesRegex(ValueError, "layer 2.*3 features.*2"):
            velta.compile(self.model, (self.x,))

    def test_names_unsupported_layer(self):
        self.model.append(nn.ELU())
        with self.assertRaisesRegex(NotImplementedError, "layer 2.*ELU"):
            velta.compile(self.model, (self.x,))

    def test_names_unsupported_nested_layer(self):
        model = nn.Sequential()
        model.add_module("head", nn.Sequential(nn.ReLU(), nn.ELU()))
        with self.assertRaisesRegex(NotImplementedError, r"layer head\.1.*ELU"):
            velta.compile(model, (self.x,))

    def test_rejects_custom_block(self):
        class CustomBlock(nn.Sequential):
            def forward(self, x):
                return F.elu(super().forward(x))

        with self.assertRaisesRegex(NotImplementedError, "layer 0.*CustomBlock"):
            velta.compile(nn.Sequential(CustomBlock(nn.ReLU())), (self.x,))

    def test_rejects_custom_calls(self):
        for method in ("forward", "_call_impl", "_compiled_call_impl"):
            layer = nn.ReLU()
            setattr(layer, method, lambda x: -x)
            with self.assertRaisesRegex(NotImplementedError, "layer 0.*ReLU"):
                velta.compile(nn.Sequential(layer), (self.x,))

    def test_rejects_forward_hooks(self):
        for layer in (
            self.model[0],
            nn.ReLU(),
            nn.Tanh(),
            nn.Flatten(),
            nn.Dropout().eval(),
            nn.Sequential(),
        ):
            layer.register_forward_hook(lambda module, args, result: -result)
            message = f"layer 0.*{type(layer).__name__}"
            with self.assertRaisesRegex(NotImplementedError, message):
                velta.compile(nn.Sequential(layer), (self.x,))

    def test_rejects_global_hooks(self):
        with (
            nn.modules.module.register_module_forward_hook(lambda m, args, y: -y),
            self.assertRaisesRegex(NotImplementedError, "hooks"),
        ):
            velta.compile(self.model, (self.x,))


@unittest.skipUnless(has_torch, "Install the torch extra")
class TestActivationsAndNorms(unittest.TestCase):
    def test_activations(self):
        values = [
            -0.0,
            0.0,
            -1.0,
            2.0,
            6.0,
            9.0,
            -1e30,
            1e30,
            -torch.inf,
            torch.inf,
            torch.nan,
        ]
        x = torch.tensor([values])
        for kind in (nn.SiLU, nn.Mish, nn.ReLU6):
            with self.assertRaisesRegex(NotImplementedError, "inplace"):
                velta.compile(nn.Sequential(nn.Flatten(), kind(inplace=True)), (x,))
            for model in (
                nn.Sequential(kind()),
                nn.Sequential(nn.Tanh(), kind(inplace=True)),
            ):
                with np.errstate(all="raise"):
                    actual = velta.compile(model, (x,))(x)
                torch.testing.assert_close(
                    actual, model(x), equal_nan=True, atol=1e-7, rtol=1e-6
                )
                self.assertTrue(actual.signbit()[0, 0])

    def test_scalar_sub_div_sigmoid_clamp(self):
        class MathBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.sig = nn.Sigmoid()

            def forward(self, x, y):
                z = (2.0 * x + 1.0) - (y / 4.0)
                z = (0.5 - z) - 0.25
                a = self.sig(z) + torch.sigmoid(x) + F.sigmoid(y) + x.sigmoid()
                b = (
                    torch.clamp(z, min=-1.5, max=2.0)
                    + z.clamp(min=0.0)
                    + z.clamp(max=1.0)
                )
                c = z.clamp(0.0, 6.0)
                return a + b + c

        model = MathBlock().eval()
        torch.manual_seed(0)
        x = torch.randn(1, 3, 5)
        y = torch.randn(1, 3, 5)
        for arith, tol in (("float32", 1e-5), ("bf16-int8", 5e-2)):
            with self.subTest(arithmetic=arith):
                p = velta.compile(model, (x, y), arithmetic=arith)
                actual = p(x, y)
                expected = model(x, y)
                torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)

        # Clamp preserves -inf, +inf, and NaN identically to PyTorch.
        class ClampEdge(nn.Module):
            def forward(self, x):
                return x.clamp(-1.0, 2.0)

        edge = torch.tensor([[-torch.inf, -3.0, 0.0, 1.5, 9.0, torch.inf, torch.nan]])
        actual_edge = velta.compile(ClampEdge().eval(), (edge,))(edge)
        torch.testing.assert_close(
            actual_edge, ClampEdge()(edge), equal_nan=True, atol=1e-6, rtol=0
        )

        # Zero divisor or tensor division rejects cleanly.
        class ZeroDiv(nn.Module):
            def forward(self, x):
                return x / 0.0

        class TensorDiv(nn.Module):
            def forward(self, x, y):
                return x / y

        with self.assertRaises(ValueError):
            velta.compile(ZeroDiv(), (x,))
        with self.assertRaises(NotImplementedError):
            velta.compile(TensorDiv(), (x, y))

    def test_conv1d_and_groupnorm(self):
        class TemporalBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv1 = nn.Conv1d(4, 8, kernel_size=3, padding=1)
                self.gn1 = nn.GroupNorm(2, 8)
                self.dw = nn.Conv1d(8, 8, kernel_size=3, stride=2, padding=1, groups=8)
                self.gn2 = nn.GroupNorm(4, 8, affine=False)
                self.same = nn.Conv1d(8, 6, kernel_size=4, padding="same", bias=False)

            def forward(self, x):
                x = F.silu(self.gn1(self.conv1(x)))
                x = F.relu(self.gn2(self.dw(x)))
                return self.same(x)

        torch.manual_seed(1)
        model = TemporalBlock().eval()
        x = torch.randn(1, 4, 16)
        for arith, tol in (("float32", 1e-5), ("bf16-int8", 5e-2)):
            with self.subTest(arithmetic=arith):
                p = velta.compile(model, (x,), arithmetic=arith)
                torch.testing.assert_close(p(x), model(x), atol=tol, rtol=tol)

        # GroupNorm on 2D feature maps as well.
        gn2d = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1), nn.GroupNorm(2, 8)).eval()
        img = torch.randn(1, 3, 6, 6)
        p2d = velta.compile(gn2d, (img,))
        torch.testing.assert_close(p2d(img), gn2d(img), atol=1e-5, rtol=1e-5)

    def test_batchnorm1d_and_hard_activations(self):
        class MobileBlock(nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = nn.Conv1d(4, 8, 3, padding=1)
                self.bn1 = nn.BatchNorm1d(8)
                self.hs = nn.Hardswish()
                self.hsig = nn.Hardsigmoid()
                self.fc = nn.Linear(8, 6)
                self.bn2 = nn.BatchNorm1d(6, affine=False)

            def forward(self, x):
                x = self.hs(self.bn1(self.conv(x)))
                x = F.hardswish(x) + self.hsig(x) + F.hardsigmoid(x)
                return self.bn2(self.fc(x[:, :, 0]))

        torch.manual_seed(3)
        model = MobileBlock()
        # Populate non-trivial running stats before eval.
        model.train()
        _ = model(torch.randn(4, 4, 8))
        model.eval()

        x = torch.randn(1, 4, 8)
        for arith, tol in (("float32", 1e-5), ("bf16-int8", 5e-2)):
            with self.subTest(arithmetic=arith):
                p = velta.compile(model, (x,), arithmetic=arith)
                torch.testing.assert_close(p(x), model(x), atol=tol, rtol=tol)

        # Reject training mode and unsafe inplace hard activations on inputs.
        bn_train = nn.BatchNorm1d(4).train()
        with self.assertRaisesRegex(NotImplementedError, "training"):
            velta.compile(bn_train, (torch.randn(1, 4),))
        with self.assertRaisesRegex(NotImplementedError, "inplace"):
            velta.compile(nn.Hardswish(inplace=True), (torch.randn(1, 4),))

    def test_avgpool_functional_norms_and_interpolate(self):
        class VisionDecoder(nn.Module):
            def __init__(self):
                super().__init__()
                self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
                self.up = nn.Upsample(
                    scale_factor=2, mode="bilinear", align_corners=False
                )
                self.gn_w = nn.Parameter(torch.linspace(0.5, 1.5, 4))
                self.gn_b = nn.Parameter(torch.linspace(-0.2, 0.2, 4))
                self.ln_w = nn.Parameter(torch.linspace(0.8, 1.2, 5))
                self.ln_b = nn.Parameter(torch.linspace(-0.1, 0.1, 5))

            def forward(self, x, seq):
                a = self.pool(x)
                b = F.avg_pool2d(x, kernel_size=3, stride=2, padding=1)
                a = self.up(a)
                b = F.interpolate(b, size=(6, 8), mode="bilinear", align_corners=True)
                c = F.interpolate(x, size=(6, 8), mode="nearest")
                feat = F.group_norm(a + b + c, 2, self.gn_w, self.gn_b, eps=1e-5)
                seq_up = F.interpolate(
                    seq, scale_factor=1.5, mode="linear", align_corners=False
                )
                seq_ln = F.layer_norm(
                    seq_up.transpose(1, 2), (5,), self.ln_w, self.ln_b
                )
                return feat.mean((2, 3)) + seq_ln[:, 0, :4]

        torch.manual_seed(5)
        model = VisionDecoder().eval()
        img = torch.randn(1, 4, 6, 8)
        seq = torch.randn(1, 5, 4)
        for arith, tol in (("float32", 1e-5), ("bf16-int8", 5e-2)):
            with self.subTest(arithmetic=arith):
                p = velta.compile(model, (img, seq), arithmetic=arith)
                torch.testing.assert_close(
                    p(img, seq), model(img, seq), atol=tol, rtol=tol
                )

        # Reject unsupported AvgPool2d and interpolate options cleanly.
        with self.assertRaises(NotImplementedError):
            velta.compile(nn.AvgPool2d(2, ceil_mode=True), (img,))
        with self.assertRaises(NotImplementedError):
            velta.compile(
                nn.AvgPool2d(3, stride=2, padding=1, count_include_pad=False), (img,)
            )

        class Bicubic(nn.Module):
            def forward(self, x):
                return F.interpolate(
                    x, size=(8, 8), mode="bicubic", align_corners=False
                )

        with self.assertRaises(NotImplementedError):
            velta.compile(Bicubic(), (img,))

    def test_conv_transpose1d_geometries(self):
        torch.manual_seed(13)
        x = torch.randn(1, 2, 3)
        for stride in (1, 2, 3):
            for kernel, pad, out_pad, groups, bias in product(
                (1, 2, 3, 4), (0, 1), range(stride), (1, 2), (False, True)
            ):
                layer = nn.ConvTranspose1d(
                    2,
                    2,
                    kernel,
                    stride=stride,
                    padding=pad,
                    output_padding=out_pad,
                    groups=groups,
                    bias=bias,
                ).eval()
                with self.subTest(layer=layer):
                    expected = layer(x)
                    actual = velta.compile(layer, (x,), arithmetic="float32")(x)
                    self.assertEqual(actual.shape, expected.shape)
                    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_half_frozen_norms_and_embedding(self):
        class FunctionalNorms(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = nn.Parameter(torch.randn(4))
                self.register_buffer("bias", torch.randn(4))

            def forward(self, x):
                return (
                    F.layer_norm(x, (4,), self.weight, self.bias),
                    F.group_norm(x, 2, self.weight, self.bias),
                )

        torch.manual_seed(19)
        x = torch.randn(1, 4, 4)
        norm = nn.GroupNorm(2, 4).requires_grad_(False)
        norm.weight.normal_()
        norm.bias.normal_()
        for model, arg in (
            (norm.half(), x),
            (FunctionalNorms().half(), x),
            (nn.Embedding(5, 4).bfloat16(), torch.tensor([[0, 4, 2]])),
        ):
            with self.subTest(model=model):
                run = velta.compile(model.eval(), (arg,), arithmetic="float32")
                torch.testing.assert_close(
                    run(arg), model.float()(arg), atol=1e-6, rtol=1e-5
                )

    def test_half_checkpoints_pad_convtranspose1d_and_softmax(self):
        # 1. Half-precision (fp16 / bf16) frozen checkpoints upcast cleanly.
        torch.manual_seed(0)
        mlp = nn.Sequential(nn.Linear(4, 6), nn.SiLU(), nn.Linear(6, 3)).eval()
        x = torch.randn(1, 4)
        for dtype in (torch.float16, torch.bfloat16):
            half_m = nn.Sequential(nn.Linear(4, 6), nn.SiLU(), nn.Linear(6, 3)).eval()
            half_m.load_state_dict(mlp.state_dict())
            half_m = half_m.to(dtype)
            expected = half_m.float()(x)
            half_m = half_m.to(dtype)
            p = velta.compile(half_m, (x,), arithmetic="float32")
            torch.testing.assert_close(p(x), expected, atol=1e-5, rtol=1e-5)

        # 2. ConvTranspose1d (standard, grouped, output_padding), F.pad, and Softmax.
        class Decoder1D(nn.Module):
            def __init__(self):
                super().__init__()
                self.up1 = nn.ConvTranspose1d(4, 6, kernel_size=4, stride=2, padding=1)
                self.up2 = nn.ConvTranspose1d(
                    6,
                    6,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    output_padding=1,
                    groups=2,
                )
                self.sm = nn.Softmax(dim=-1)

            def forward(self, x):
                y = F.silu(self.up1(x))
                y = F.pad(y, (1, 2, 0, 0), mode="constant", value=0.25)
                y = F.pad(y, (-1, -2), mode="constant")
                y = self.up2(y)
                a = self.sm(y)
                b = F.softmax(y, dim=-1)
                return a + b

        torch.manual_seed(7)
        dec = Decoder1D().eval()
        seq = torch.randn(1, 4, 8)
        for arith, tol in (("float32", 1e-5), ("bf16-int8", 5e-2)):
            with self.subTest(arithmetic=arith):
                p = velta.compile(dec, (seq,), arithmetic=arith)
                torch.testing.assert_close(p(seq), dec(seq), atol=tol, rtol=tol)

    def test_normalization(self):
        x = torch.tensor([[[0.0, 1e-4, 2e-4], [-1.0, 2.0, 3.0]]])
        for layer in (
            nn.LayerNorm(3),
            nn.LayerNorm(3, bias=False),
            nn.LayerNorm(3, elementwise_affine=False),
            nn.RMSNorm(3),
            nn.RMSNorm(3, eps=0.003, elementwise_affine=False),
        ):
            model = nn.Sequential(layer).requires_grad_(False)
            for p in model.parameters():
                p.copy_(torch.tensor([-0.7, 1.2, 0.4]))
            expected = model(x)
            program = velta.compile(model, (x,))
            size = sum(4 * p.numel() for p in model.parameters())
            self.assertEqual(
                (program.macs, program.parameter_bytes, program.bytes_moved),
                (0, size, size + 48),
            )
            for p in model.parameters():
                p.zero_()
            torch.testing.assert_close(program(x), expected, atol=1e-6, rtol=1e-6)
            with self.assertRaisesRegex(ValueError, "layer 0"):
                program.with_shape((1, 4))

    def test_invalid_norms(self):
        x = torch.ones(1, 2, 3)
        for layer in (
            nn.LayerNorm((2, 3)),
            nn.RMSNorm((2, 3)),
            nn.LayerNorm(2, elementwise_affine=False),
            nn.RMSNorm(2),
            nn.LayerNorm(3, eps=-1.0),
        ):
            with self.assertRaisesRegex((NotImplementedError, ValueError), "layer 0"):
                velta.compile(nn.Sequential(layer), (x,))
